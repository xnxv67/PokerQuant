"""High-speed hand evaluator used when the native ``eval7`` extension is absent.

``eval7`` ships a Cython extension that needs a C++ toolchain at install time.
On machines where that toolchain is missing (e.g. a bare CPython 3.14 on
Windows) PokerQuant falls back to this module.  It exposes the subset of the
``eval7`` API that the engine needs and keeps the *same scoring convention*:

    lower score == stronger hand, 0 == royal flush, 7461 == 7-high nothing.

Two evaluation paths are provided:

``evaluate(cards)``
    Single hand, Python-level, ``eval7``-shaped (accepts ``Card`` objects or
    strings).  Used for spot checks and by the advisor.

``evaluate_batch(ranks, suits)``
    Fully vectorised NumPy path over ``(n, 5..7)`` arrays.  This is what makes
    multi-million-iteration Monte Carlo practical without a C compiler:
    per chunk it is a ``bincount``, one matmul and a handful of lookups.

The evaluator is exact, not sampled: it packs the best five-card hand of every
input into a 7462-class comparable integer via precomputed tables built once at
import (~0.2 s).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"

CATEGORY_NAMES = (
    "high_card",
    "pair",
    "two_pair",
    "trips",
    "straight",
    "flush",
    "full_house",
    "quads",
    "straight_flush",
)

_CAT_SHIFT = 13**5
_MAX_SCORE = 9 * _CAT_SHIFT - 1


# ---------------------------------------------------------------------------
# Card
# ---------------------------------------------------------------------------
class Card:
    """Minimal ``eval7.Card`` look-alike: immutable (rank 0..12, suit 0..3)."""

    __slots__ = ("rank", "suit")

    def __init__(self, name: str) -> None:
        name = str(name).strip()
        if len(name) != 2:
            raise ValueError(f"Not a card: {name!r}")
        rank = RANKS.find(name[0].upper())
        suit = SUITS.find(name[1].lower())
        if rank < 0 or suit < 0:
            raise ValueError(f"Not a card: {name!r}")
        self.rank = rank
        self.suit = suit

    @property
    def name(self) -> str:
        return RANKS[self.rank] + SUITS[self.suit]

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Card)
            and self.rank == other.rank
            and self.suit == other.suit
        )

    def __hash__(self) -> int:
        return self.rank * 4 + self.suit


# ---------------------------------------------------------------------------
# 5-card packing helpers
# ---------------------------------------------------------------------------
def _pack(category: int, ranks: Sequence[int]) -> int:
    """Pack category + descending kickers into one comparable integer."""
    value = category * _CAT_SHIFT
    shift = 4
    for r in ranks:
        value += r * 13**shift
        shift -= 1
    return value


def _straight_high(mask: int) -> int | None:
    """Highest straight top-rank present in a 13-bit rank mask, or None."""
    for high in range(12, 3, -1):
        window = 0b11111 << (high - 4)
        if (mask & window) == window:
            return high
    # The wheel: A-2-3-4-5, five-high straight (top card is the 5).
    if (mask & 0b1111) == 0b1111 and (mask >> 12) & 1:
        return 3
    return None


def _straight_ranks(high: int) -> list[int]:
    if high == 3:  # wheel
        return [3, 2, 1, 0, 12]
    return [high, high - 1, high - 2, high - 3, high - 4]


def _top_ranks(mask: int, count: int) -> list[int]:
    out: list[int] = []
    for r in range(12, -1, -1):
        if (mask >> r) & 1:
            out.append(r)
            if len(out) == count:
                break
    return out


def _best_nonflush_strength(counts: Sequence[int]) -> int:
    """Best five-card non-flush hand given per-rank multiplicities."""
    mask = 0
    for r, c in enumerate(counts):
        if c:
            mask |= 1 << r

    ranks_desc = [r for r in range(12, -1, -1) if counts[r]]
    quads = [r for r in ranks_desc if counts[r] == 4]
    trips = [r for r in ranks_desc if counts[r] == 3]
    pairs = [r for r in ranks_desc if counts[r] == 2]

    if quads:
        q = quads[0]
        kicker = next(r for r in ranks_desc if r != q)
        return _pack(7, [q, q, q, q, kicker])

    if trips:
        t = trips[0]
        if len(trips) > 1:  # double trips -> full house
            return _pack(6, [t, t, t, trips[1], trips[1]])
        if pairs:
            return _pack(6, [t, t, t, pairs[0], pairs[0]])

    straight = _straight_high(mask)
    if straight is not None:
        return _pack(4, _straight_ranks(straight))

    if trips:
        t = trips[0]
        kickers = [r for r in ranks_desc if r != t][:2]
        return _pack(3, [t, t, t] + kickers)

    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        kicker = next(r for r in ranks_desc if r != p1 and r != p2)
        return _pack(2, [p1, p1, p2, p2, kicker])

    if pairs:
        p = pairs[0]
        kickers = [r for r in ranks_desc if r != p][:3]
        return _pack(1, [p, p] + kickers)

    return _pack(0, ranks_desc[:5])


def _flush_strength(mask: int) -> int:
    straight = _straight_high(mask)
    if straight is not None:
        return _pack(8, _straight_ranks(straight))
    return _pack(5, _top_ranks(mask, 5))


# ---------------------------------------------------------------------------
# Table construction
# ---------------------------------------------------------------------------
def _build_flush_table() -> np.ndarray:
    table = np.zeros(1 << 13, dtype=np.int64)
    for mask in range(1 << 13):
        if bin(mask).count("1") >= 5:
            table[mask] = _flush_strength(mask)
    return table


def _iter_count_vectors(total: int):
    vec = [0] * 13

    def rec(idx: int, left: int):
        if idx == 12:
            if left <= 4:
                vec[12] = left
                yield tuple(vec)
            return
        for count in range(min(4, left) + 1):
            vec[idx] = count
            yield from rec(idx + 1, left - count)

    yield from rec(0, total)


def _build_nonflush_tables() -> tuple[np.ndarray, np.ndarray]:
    keys: list[int] = []
    values: list[int] = []
    weights = [5**r for r in range(13)]
    for total in (5, 6, 7):
        for counts in _iter_count_vectors(total):
            key = sum(c * w for c, w in zip(counts, weights))
            keys.append(key)
            values.append(_best_nonflush_strength(counts))
    order = np.argsort(np.asarray(keys, dtype=np.int64))
    keys_arr = np.asarray(keys, dtype=np.int64)[order]
    values_arr = np.asarray(values, dtype=np.int64)[order]
    if len(np.unique(keys_arr)) != len(keys_arr):
        raise RuntimeError("non-flush evaluator table has duplicate keys")
    return keys_arr, values_arr


_WEIGHTS = np.asarray([5**r for r in range(13)], dtype=np.int64)
_FLUSH_TABLE = _build_flush_table()
_NONFLUSH_KEYS, _NONFLUSH_VALUES = _build_nonflush_tables()


# ---------------------------------------------------------------------------
# Public evaluation API
# ---------------------------------------------------------------------------
def _as_card(card) -> Card:
    return card if isinstance(card, Card) else Card(card)


def evaluate(cards: Iterable) -> int:
    """Evaluate 5-7 cards. Lower score is a stronger hand (eval7 convention)."""
    parsed = [_as_card(c) for c in cards]
    n = len(parsed)
    if not 5 <= n <= 7:
        raise ValueError(f"evaluate() needs 5-7 cards, got {n}")
    ranks = np.asarray([[c.rank for c in parsed]], dtype=np.int64)
    suits = np.asarray([[c.suit for c in parsed]], dtype=np.int64)
    scores, _ = evaluate_batch(ranks, suits, with_category=True)
    return int(scores[0])


def evaluate_batch(
    ranks: np.ndarray,
    suits: np.ndarray,
    with_category: bool = False,
):
    """Vectorised evaluation of ``n`` hands of 5-7 cards.

    Parameters
    ----------
    ranks, suits:
        ``(n, k)`` integer arrays with ``k`` in 5..7, ranks 0..12, suits 0..3.
    with_category:
        Also return the 0..8 hand category (0 high card .. 8 straight flush).

    Returns
    -------
    scores : ``(n,)`` int array, lower is stronger.
    categories : ``(n,)`` int array (only when ``with_category``).
    """
    ranks = np.asarray(ranks, dtype=np.int64)
    suits = np.asarray(suits, dtype=np.int64)
    if ranks.ndim == 1:
        ranks, suits = ranks[None, :], suits[None, :]
    n, k = ranks.shape
    if k < 5 or k > 7:
        raise ValueError(f"need 5-7 cards per hand, got {k}")
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return (empty, empty) if with_category else empty

    rows = np.arange(n, dtype=np.int64)
    flat = (rows[:, None] * 13 + ranks).ravel()
    counts = np.bincount(flat, minlength=n * 13).reshape(n, 13)
    hashes = counts @ _WEIGHTS

    idx = np.searchsorted(_NONFLUSH_KEYS, hashes)
    np.clip(idx, 0, _NONFLUSH_KEYS.size - 1, out=idx)
    if np.any(_NONFLUSH_KEYS[idx] != hashes):
        bad = int(np.flatnonzero(_NONFLUSH_KEYS[idx] != hashes)[0])
        raise ValueError(f"invalid hand at row {bad}")

    strength = _NONFLUSH_VALUES[idx].astype(np.int64)

    bits = np.left_shift(1, ranks)
    for suit in range(4):
        is_suit = suits == suit
        suit_counts = is_suit.sum(axis=1)
        has_flush = suit_counts >= 5
        if not has_flush.any():
            continue
        mask = np.bitwise_or.reduce(bits * is_suit, axis=1)
        flush_strength = _FLUSH_TABLE[mask[has_flush]]
        strength[has_flush] = np.maximum(strength[has_flush], flush_strength)

    scores = _MAX_SCORE - strength
    if not with_category:
        return scores
    return scores, (strength // _CAT_SHIFT).astype(np.int64)


def category_from_score(score: int) -> int:
    """Recover the 0..8 category from a score produced by this module."""
    return int((_MAX_SCORE - int(score)) // _CAT_SHIFT)


def score_to_category(scores: np.ndarray) -> np.ndarray:
    return ((_MAX_SCORE - np.asarray(scores, dtype=np.int64)) // _CAT_SHIFT).astype(
        np.int64
    )
