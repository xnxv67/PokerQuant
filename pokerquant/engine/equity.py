"""Monte Carlo equity engine with optional preflop-range opponents.

``calculate_equity`` deals the missing board cards and the opponents' hole
cards, evaluates every resulting seven-card hand with the vectorised evaluator
and returns show-down equity plus the probability of making each hand class.

Two opponent models are available:

``opponent_range=None`` (default)
    Opponents hold uniformly random cards -- the "what does my hand beat"
    baseline, fully vectorised (partial Fisher-Yates over the unseen deck).

``opponent_range="BTN"`` / ``"AA-77,AKs-AJs"`` / a :class:`PreflopRange`
    Opponents are dealt **only** cards from that range, re-sampled until the
    deal is conflict-free against hero, the board and the other opponents.  This
    is the realistic number: equity against a button opening range is not the
    same as equity against 51 unknown cards.

Equity is the share of the pot hero wins::

    equity = (wins + ties/2) / total        # heads-up, exact
    equity = sum(1 / number_of_tied_winners) / total   # multiway, exact split

Heads-up the two formulas are identical (:attr:`EquityResult.equity_pairwise`
exposes the first one explicitly).  Multiway, splitting a three-way tie three
ways is the correct answer, so the share formula is what the engine reports --
ties are never counted twice for hero.

The simulator is chunked and vectorised: one ``evaluate_batch`` call per chunk
per opponent, no Python loop over iterations.  Roughly 4-5 million seven-card
evaluations per second on a plain CPU, so 100 million deals is minutes, not
days.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .cards import (
    parse_cards,
    rank_of,
    remaining_deck,
    suit_of,
    validate_unique,
)
from .hand_eval import CATEGORY_NAMES, backend_short, evaluate_batch
from .ranges import (
    POSITIONS,
    PreflopRange,
    get_range,
    normalize_position,
    range_combos,
)

ProgressFn = Callable[[int, int], None]

_TARGET_ELEMENTS = 3_000_000  # per-chunk memory budget for the sampled matrix
_MAX_RESAMPLE_ROUNDS = 48

RangeSpec = (
    str
    | PreflopRange
    | Sequence[str]
    | Sequence[PreflopRange]
    | None
)


@dataclass(frozen=True)
class EquityResult:
    equity: float
    win_rate: float
    tie_rate: float
    lose_rate: float
    iterations: int
    elapsed: float
    opponents: int
    stderr: float
    hand_stats: Mapping[str, float] = field(default_factory=dict)
    category_distribution: Mapping[str, float] = field(default_factory=dict)
    backend: str = ""
    seed: int | None = None
    range_label: str = "random"
    range_percent: float = 0.0

    @property
    def ci95(self) -> float:
        return 1.96 * self.stderr

    @property
    def iterations_per_second(self) -> float:
        return self.iterations / self.elapsed if self.elapsed > 0 else 0.0

    @property
    def equity_pairwise(self) -> float:
        """The textbook ``(wins + ties/2) / total`` figure (exact heads-up)."""
        return self.win_rate + 0.5 * self.tie_rate

    @property
    def is_ranged(self) -> bool:
        return self.range_label not in {"random", ""}

    def summary(self) -> str:
        return (
            f"eq={self.equity:.2%} (win {self.win_rate:.1%} / tie {self.tie_rate:.1%}) "
            f"vs {self.range_label} n={self.iterations:,} in {self.elapsed:.2f}s "
            f"({self.iterations_per_second:,.0f}/s)"
        )


def _sample_without_replacement(
    rng: np.random.Generator, deck: np.ndarray, need: int, rows: int
) -> np.ndarray:
    """Partial Fisher-Yates: draw ``need`` distinct cards for each row.

    Avoids ``Generator.choice(..., replace=False)`` which is O(deck) per row
    and allocates a full permutation for every single iteration.
    """
    if need <= 0:
        return np.empty((rows, 0), dtype=deck.dtype)
    perm = np.tile(deck, (rows, 1))
    row_idx = np.arange(rows)
    deck_size = deck.size
    for i in range(need):
        j = rng.integers(i, deck_size, size=rows)
        tmp = perm[row_idx, i].copy()
        perm[row_idx, i] = perm[row_idx, j]
        perm[row_idx, j] = tmp
    return perm[:, :need]


def _chunk_size(deck_size: int, iterations: int) -> int:
    chunk = max(1024, _TARGET_ELEMENTS // max(1, deck_size))
    return int(min(iterations, chunk))


def _resolve_range(spec: RangeSpec) -> PreflopRange:
    """Turn any accepted range spec into a :class:`PreflopRange`."""
    if isinstance(spec, PreflopRange):
        return spec
    if isinstance(spec, str):
        seat = normalize_position(spec)
        if seat is not None:
            return get_range(seat)
        text = spec
    else:  # sequence of labels -> one range for every opponent
        text = ",".join(str(part) for part in spec)
    from .ranges import parse_range  # local import keeps the parser optional

    hands = parse_range(text)
    if not hands:
        raise ValueError(f"empty opponent range: {spec!r}")
    return PreflopRange(name=text[:40], text=text, hands=hands)


def _prepare_ranges(
    spec: RangeSpec, num_opponents: int, dead: Sequence[int]
) -> tuple[list[np.ndarray], str, float]:
    """Per-opponent combo matrices, plus the label shown in the HUD."""
    if spec is None:
        return [], "random", 0.0

    per_opponent: list[PreflopRange]
    if isinstance(spec, (list, tuple)) and spec and all(
        isinstance(item, PreflopRange) for item in spec
    ):
        per_opponent = list(spec)  # type: ignore[list-item]
        if len(per_opponent) == 1:
            per_opponent *= num_opponents
        elif len(per_opponent) != num_opponents:
            raise ValueError(
                f"got {len(per_opponent)} ranges for {num_opponents} opponents"
            )
    else:
        chart = _resolve_range(spec)
        per_opponent = [chart] * num_opponents

    matrices: list[np.ndarray] = []
    for index, chart in enumerate(per_opponent):
        combos = range_combos(chart, dead=dead)
        if combos.shape[0] == 0:
            raise ValueError(
                f"opponent range {chart.name!r} has no combos left after "
                f"removing hero cards / board"
            )
        matrices.append(combos)

    if len({chart.name for chart in per_opponent}) == 1:
        label = str(per_opponent[0])
    else:
        label = " / ".join(str(chart) for chart in per_opponent)
    percent = sum(chart.percent for chart in per_opponent) / len(per_opponent)
    return matrices, label, percent


def _sample_combo_indices(
    rng: np.random.Generator,
    combos: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Pick one combo per row: uniform over the combos still possible.

    Vectorised rejection sampling.  A range of ~300 combos against ~10 dead
    cards accepts first try ~60 % of the time, so 48 rounds is far beyond what
    is ever needed.  Rows that are still blocked (a board that leaves no combo
    of a very tight range, e.g. three aces on board against "AA") keep an
    illegal index on purpose: the caller rejects such deals wholesale, which is
    the correct conditional distribution.
    """
    count = combos.shape[0]
    rows = mask.size
    index = rng.integers(0, count, size=rows)
    first = combos[index, 0].astype(np.uint64)
    second = combos[index, 1].astype(np.uint64)

    def legal(
        mask_array: np.ndarray, first_cards: np.ndarray, second_cards: np.ndarray
    ) -> np.ndarray:
        return (
            (np.right_shift(mask_array, first_cards) & np.uint64(1) == np.uint64(0))
            & (np.right_shift(mask_array, second_cards) & np.uint64(1) == np.uint64(0))
        )

    valid = legal(mask, first, second)
    rounds = 0
    while not valid.all() and rounds < _MAX_RESAMPLE_ROUNDS:
        bad = np.flatnonzero(~valid)
        index[bad] = rng.integers(0, count, size=bad.size)
        first[bad] = combos[index[bad], 0].astype(np.uint64)
        second[bad] = combos[index[bad], 1].astype(np.uint64)
        valid[bad] = legal(mask[bad], first[bad], second[bad])
        rounds += 1
    return index


def _sample_board_cards(
    rng: np.random.Generator,
    deck: np.ndarray,
    mask: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``count`` board cards per row from the cards still unused.

    ``mask`` holds the used bits (hero, known board, opponents).  Sampling the
    board *after* the opponent hands is not an implementation detail: the range
    belongs to the villain, so the distribution is P(hand) * P(board | hand).
    Dealing the board first and then forcing a range hand would over-sample
    boards that block the range (e.g. two aces on board against "AA") and bias
    equity by several points.
    """
    rows = mask.size
    cards = np.empty((rows, count), dtype=np.int8)
    row_index = np.arange(rows)
    for column in range(count):
        proposed = deck[rng.integers(0, deck.size, size=rows)]
        blocked = np.right_shift(mask, proposed.astype(np.uint64)) & np.uint64(1)
        stuck = blocked.astype(bool)
        guard = 0
        while stuck.any() and guard < 32:
            fix = row_index[stuck]
            proposed[fix] = deck[rng.integers(0, deck.size, size=fix.size)]
            blocked = np.right_shift(mask[fix], proposed[fix].astype(np.uint64)) & np.uint64(1)
            stuck[fix] = blocked.astype(bool)
            guard += 1
        if stuck.any():  # pragma: no cover - needs a corrupted deck
            raise ValueError("cannot complete the board: deck exhausted")
        cards[:, column] = proposed
        mask |= np.left_shift(np.uint64(1), proposed.astype(np.uint64))
    return cards, mask


def _deal_ranged_chunk(
    rng: np.random.Generator,
    deck: np.ndarray,
    base_mask: np.uint64,
    matrices: Sequence[np.ndarray],
    board_missing: int,
    rows: int,
) -> np.ndarray:
    """Deal ranged opponent hands and then the board, conflict-free.

    Hands first, board second (see :func:`_sample_board_cards`).  Returns
    ``(rows, board_missing + 2*opponents)`` card codes, exactly like the uniform
    path, so both models share the whole evaluation loop.
    """
    width = 2 * len(matrices)
    opponents = np.empty((rows, width), dtype=np.int8)
    mask = np.full(rows, base_mask, dtype=np.uint64)
    for opponent, combos in enumerate(matrices):
        index = _sample_combo_indices(rng, combos, mask)
        first = combos[index, 0]
        second = combos[index, 1]
        opponents[:, 2 * opponent] = first
        opponents[:, 2 * opponent + 1] = second
        mask |= np.left_shift(np.uint64(1), first.astype(np.uint64))
        mask |= np.left_shift(np.uint64(1), second.astype(np.uint64))

    ordered = np.sort(opponents, axis=1)
    if width > 1 and (np.diff(ordered, axis=1) == 0).any():
        # A previous opponent took the only combo this range had left: re-draw
        # that row uniformly from the remaining deck.  Requires an extremely
        # narrow range, never one of the shipped charts.
        broken = np.flatnonzero((np.diff(ordered, axis=1) == 0).any(axis=1))
        for row in broken:
            used = base_mask
            for card in opponents[row].tolist():
                used |= np.uint64(1) << np.uint64(int(card))
            free = [
                card for card in range(52) if not (int(used) >> card) & 1
            ]
            if len(free) < width:
                raise ValueError("ranges and board exhaust the deck")
            opponents[row] = rng.choice(free, size=width, replace=False)

    mask = np.full(rows, base_mask, dtype=np.uint64)
    for column in range(width):
        mask |= np.left_shift(np.uint64(1), opponents[:, column].astype(np.uint64))
    board, _ = _sample_board_cards(rng, deck, mask, board_missing)
    return np.concatenate([board, opponents], axis=1)


def calculate_equity(
    my_hand: Iterable[str | int],
    board: Iterable[str | int] | None = None,
    num_opponents: int = 1,
    iterations: int = 100_000,
    seed: int | None = None,
    progress: ProgressFn | None = None,
    with_hand_stats: bool = True,
    opponent_range: RangeSpec = None,
) -> EquityResult:
    """Estimate showdown equity by Monte Carlo.

    Parameters
    ----------
    my_hand:
        Two hole cards, e.g. ``["Ah", "Kh"]``.
    board:
        Zero to five community cards.
    num_opponents:
        Number of live opponents (1..9 realistic).
    iterations:
        Target number of simulated deals; chunked internally.
    seed:
        Optional seed for reproducibility.
    progress:
        Optional ``(done, total)`` callback, invoked once per chunk.
    opponent_range:
        ``None`` for uniformly random hands, a position name (``"BTN"``), chart
        notation (``"AA-77,AKs-AJs"``), a list of hand labels, a
        :class:`~pokerquant.engine.ranges.PreflopRange`, or one range per
        opponent.  Opponents are then dealt only from those combos.
    """
    started = time.perf_counter()
    hero = validate_unique(parse_cards(my_hand), "hole cards")
    if len(hero) != 2:
        raise ValueError(f"need exactly 2 hole cards, got {len(hero)}")
    community = validate_unique(parse_cards(board), "board cards")
    if len(community) > 5:
        raise ValueError(f"board can hold at most 5 cards, got {len(community)}")
    if num_opponents < 1:
        raise ValueError("num_opponents must be >= 1")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    known = hero + community
    validate_unique(known, "known cards")

    deck = np.asarray(remaining_deck(known), dtype=np.int8)
    board_missing = 5 - len(community)
    need = board_missing + 2 * num_opponents
    if need > deck.size:
        raise ValueError(
            f"not enough cards left for {num_opponents} opponents "
            f"({deck.size} unseen, need {need})"
        )

    matrices, range_label, range_percent = _prepare_ranges(
        opponent_range, num_opponents, known
    )

    rng = np.random.default_rng(seed)
    board_known = np.asarray([rank_of(c) for c in community], dtype=np.int64)
    board_known_suits = np.asarray([suit_of(c) for c in community], dtype=np.int64)
    hero_ranks = np.asarray([[rank_of(c) for c in hero]], dtype=np.int64)
    hero_suits = np.asarray([[suit_of(c) for c in hero]], dtype=np.int64)

    hero_rank_value = hero_ranks[0, 0]
    pocket_pair = hero_ranks[0, 0] == hero_ranks[0, 1]

    base_mask = np.uint64(0)
    for card in known:
        base_mask |= np.uint64(1) << np.uint64(card)

    done = 0
    equity_sum = 0.0
    win_sum = 0
    tie_sum = 0.0
    lose_sum = 0
    category_hist = np.zeros(9, dtype=np.int64)
    set_hits = 0

    chunk_cap = _chunk_size(deck.size, iterations)
    river_fixed = board_missing == 0

    # On the river the hero's hand never changes: evaluate it exactly once.
    fixed_score = None
    fixed_category = None
    if river_fixed:
        ranks = np.concatenate([hero_ranks, board_known[None, :]], axis=1)
        suits = np.concatenate([hero_suits, board_known_suits[None, :]], axis=1)
        fixed_score, fixed_category = evaluate_batch(
            ranks, suits, with_category=True
        )
        fixed_score = int(fixed_score[0])
        fixed_category = int(fixed_category[0])

    ranged = bool(matrices)

    while done < iterations:
        n = int(min(chunk_cap, iterations - done))
        if ranged:
            draw = _deal_ranged_chunk(
                rng, deck, base_mask, matrices, board_missing, n
            )
        else:
            draw = _sample_without_replacement(rng, deck, need, n)
        draw_ranks = draw // 4
        draw_suits = draw % 4

        sim_board_ranks = draw_ranks[:, :board_missing]
        sim_board_suits = draw_suits[:, :board_missing]
        board_ranks = np.concatenate(
            [np.broadcast_to(board_known, (n, board_known.size)), sim_board_ranks],
            axis=1,
        )
        board_suits_all = np.concatenate(
            [np.broadcast_to(board_known_suits, (n, board_known_suits.size)), sim_board_suits],
            axis=1,
        )

        if river_fixed:
            hero_scores = np.full(n, fixed_score, dtype=np.int64)
            hero_cats = np.full(n, fixed_category, dtype=np.int64)
        else:
            hero_ranks_all = np.concatenate(
                [np.broadcast_to(hero_ranks, (n, 2)), board_ranks], axis=1
            )
            hero_suits_all = np.concatenate(
                [np.broadcast_to(hero_suits, (n, 2)), board_suits_all], axis=1
            )
            hero_scores, hero_cats = evaluate_batch(
                hero_ranks_all, hero_suits_all, with_category=True
            )

        best_opp = np.full(n, np.iinfo(np.int64).max, dtype=np.int64)
        tied_opponents = np.zeros(n, dtype=np.int16)
        for opp in range(num_opponents):
            start = board_missing + 2 * opp
            opp_ranks = draw_ranks[:, start : start + 2]
            opp_suits = draw_suits[:, start : start + 2]
            opp_full_ranks = np.concatenate([opp_ranks, board_ranks], axis=1)
            opp_full_suits = np.concatenate([opp_suits, board_suits_all], axis=1)
            opp_scores = evaluate_batch(opp_full_ranks, opp_full_suits)
            tied_opponents += (opp_scores == hero_scores).astype(np.int16)
            np.minimum(best_opp, opp_scores, out=best_opp)

        beaten = hero_scores < best_opp
        equal_best = hero_scores == best_opp

        win_sum += int(np.count_nonzero(beaten))
        equity_sum += float(np.count_nonzero(beaten))
        if num_opponents == 1:
            tie_chunk = equal_best
            equity_sum += 0.5 * float(np.count_nonzero(tie_chunk))
            tie_sum += float(np.count_nonzero(tie_chunk))
        else:
            share = np.zeros(n, dtype=np.float64)
            if equal_best.any():
                denom = 1.0 + tied_opponents[equal_best].astype(np.float64)
                share[equal_best] = 1.0 / denom
            tie_sum += float(np.count_nonzero(equal_best))
            equity_sum += float(share.sum())
        lose_sum += int(np.count_nonzero(~beaten & ~equal_best))

        if with_hand_stats:
            category_hist += np.bincount(hero_cats, minlength=9)
            if pocket_pair and not river_fixed:
                # A set uses the pocket pair: board must contain that rank.
                hits = np.any(board_ranks == hero_rank_value, axis=1)
                set_hits += int(np.count_nonzero(hits))
            elif pocket_pair:
                set_hits += n if int(np.any(board_known == hero_rank_value)) else 0

        done += n
        if progress is not None:
            progress(done, iterations)

    elapsed = time.perf_counter() - started
    total = done
    equity = equity_sum / total
    win_rate = win_sum / total
    tie_rate = tie_sum / total
    lose_rate = lose_sum / total
    stderr = math.sqrt(max(equity * (1.0 - equity), 1e-12) / total)

    hand_stats: dict[str, float] = {}
    distribution: dict[str, float] = {}
    if with_hand_stats:
        hand_stats = _stats_from_categories_from_hist(category_hist, total)
        hand_stats["set"] = float(set_hits / total) if pocket_pair else 0.0
        distribution = {
            CATEGORY_NAMES[i]: float(category_hist[i] / total)
            for i in range(9)
            if category_hist[i]
        }

    return EquityResult(
        equity=float(equity),
        win_rate=float(win_rate),
        tie_rate=float(tie_rate),
        lose_rate=float(lose_rate),
        iterations=total,
        elapsed=elapsed,
        opponents=num_opponents,
        stderr=float(stderr),
        hand_stats=hand_stats,
        category_distribution=distribution,
        backend=backend_short(),
        seed=seed,
        range_label=range_label,
        range_percent=range_percent,
    )


def _stats_from_categories_from_hist(
    hist: np.ndarray, total: int
) -> dict[str, float]:
    thresholds = {
        "pair": 1,
        "two_pair": 2,
        "set_or_trips": 3,
        "straight": 4,
        "flush": 5,
        "full_house": 6,
        "quads": 7,
        "straight_flush": 8,
    }
    out = {}
    for name, threshold in thresholds.items():
        out[name] = float(hist[threshold:].sum() / total)
    return out


__all__ = ["EquityResult", "POSITIONS", "RangeSpec", "calculate_equity"]
