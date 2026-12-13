"""Preflop ranges: notation parser, combo generator and position charts.

The engine used to deal opponents *uniformly random* cards, which overstates
hero's equity in every spot where the villain actually opened or called.  This
module supplies the missing half of the model: a compact range notation
(``"AA-77,AKs-AJs,KQs,AKo-AQo"``), the exact hole-card combos behind it, and a
position chart per seat.

Notation supported (the usual solver/poker-trainer dialect)::

    AA          one pair
    AA-77       pair range, descending
    TT+         pair range, TT..AA
    AKs         one suited hand
    AKs-AJs     suited range, same top card, descending kicker
    A2s+        A2s..AKs
    AKo-AQo     offsuit range
    KK,AKs,AQo  comma separated list

Everything is expanded into :class:`HandClass` objects first and only then into
concrete two-card combos, so a chart can be printed, counted and unit-tested
without touching the simulator.

The charts below are conventional 100 bb opening/defending ranges for a 6-max
table (a documented prior, not a GTO solution).  They are plain data: edit the
strings, and the equity engine picks the change up automatically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Iterator, Sequence

import numpy as np

from .cards import RANKS, card_name, parse_card

POSITIONS: tuple[str, ...] = ("UTG", "MP", "CO", "BTN", "SB", "BB")

# ~100 bb, 6-max.  Kept readable on purpose: one glance == one range.
PREFLOP_RANGES: dict[str, str] = {
    # Tightest seat: premium pairs, big aces, KQs.
    "UTG": "AA-77,AKs-AJs,KQs,AKo-AQo",
    # Add medium pairs, suited aces and broadway offsuit.
    "MP": "AA-55,AKs-A9s,KQs-KTs,QJs,JTs,T9s,AKo-AJo,KQo",
    # Steal-capable: all pairs, suited aces, suited connectors.
    "CO": (
        "AA-22,AKs-A2s,KQs-K8s,QJs-Q9s,JTs-J8s,T9s,98s,87s,"
        "AKo-A9o,KQo-KTo,QJo"
    ),
    # Widest: the button opens almost everything playable.
    "BTN": (
        "AA-22,AKs-A2s,KQs-K9s,QJs-Q9s,JTs-J9s,T9s,98s,87s,76s,"
        "AKo-A2o,KQo-KTo,QJo,JTo"
    ),
    # Small blind: strong but linear, no trash suited hands.
    "SB": (
        "AA-22,AKs-A2s,KQs-K9s,QJs-Q9s,JTs,T9s,98s,"
        "AKo-A2o,KQo-KTo,QJo"
    ),
    # Big blind: defends wide because it already has money in.
    "BB": (
        "AA-22,AKs-A2s,KQs-K7s,QJs-Q8s,JTs-J8s,T9s-T8s,98s,87s,76s,65s,"
        "AKo-A2o,KQo-K9o,QJo-QTo,JTo"
    ),
}

IN_POSITION = frozenset({"BTN", "CO"})
# Fallback chart for an unknown villain seat (a normal mid-position opener).
DEFAULT_VILLAIN_POSITION = "MP"

_SINGLE = re.compile(r"^([2-9TJQKA])([2-9TJQKA])([SO])?$", re.IGNORECASE)


def normalize_position(value: str | None) -> str | None:
    """``"btn"`` -> ``"BTN"``; unknown seats return ``None`` instead of raising."""
    if not value:
        return None
    text = str(value).strip().upper()
    if text in POSITIONS:
        return text
    aliases = {
        "BUTTON": "BTN",
        "BTN.": "BTN",
        "SMALL BLIND": "SB",
        "BIG BLIND": "BB",
        "UTG+1": "MP",
        "UTG1": "MP",
        "HIJACK": "CO",
        "HJ": "CO",
    }
    return aliases.get(text)


def is_in_position(position: str | None) -> bool:
    return normalize_position(position) in IN_POSITION


@dataclass(frozen=True)
class HandClass:
    """One entry of a chart: ``AKs`` is (A, K, suited), ``QQ`` is (Q, Q, None)."""

    high: int
    low: int
    suited: bool | None  # None for pocket pairs

    def __post_init__(self) -> None:
        if not 0 <= self.low <= self.high <= 12:
            raise ValueError(f"bad ranks in hand class: {self.high},{self.low}")
        if self.high == self.low and self.suited is not None:
            raise ValueError("pocket pairs cannot be suited or offsuit")

    @property
    def label(self) -> str:
        pair = RANKS[self.high] + RANKS[self.low]
        if self.high == self.low:
            return pair
        return pair + ("s" if self.suited else "o")

    @property
    def combo_count(self) -> int:
        if self.high == self.low:
            return 6
        return 4 if self.suited else 12

    def combos(self) -> tuple[tuple[int, int], ...]:
        hi, lo = self.high, self.low
        if hi == lo:
            return tuple(
                (hi * 4 + a, hi * 4 + b)
                for a in range(4)
                for b in range(a + 1, 4)
            )
        if self.suited:
            return tuple((hi * 4 + s, lo * 4 + s) for s in range(4))
        return tuple((hi * 4 + a, lo * 4 + b) for a in range(4) for b in range(4) if a != b)


def _rank_index(ch: str) -> int:
    try:
        return RANKS.index(ch.upper())
    except ValueError as exc:  # pragma: no cover - guarded by the regex
        raise ValueError(f"bad rank {ch!r}") from exc


def parse_hand_class(token: str) -> HandClass:
    """Parse a single label such as ``AKs``, ``QQ`` or ``T9o``."""
    match = _SINGLE.match(token.strip())
    if not match:
        raise ValueError(f"not a hand: {token!r}")
    first, second, suffix = match.group(1), match.group(2), match.group(3)
    high, low = _rank_index(first), _rank_index(second)
    if high == low:
        if suffix:
            raise ValueError(f"pocket pair cannot have a suits suffix: {token!r}")
        return HandClass(high, low, None)
    suffix = (suffix or "").lower()
    if suffix not in {"s", "o"}:
        raise ValueError(f"suitedness is required for {token!r} (use {token}s / {token}o)")
    return HandClass(max(high, low), min(high, low), suffix == "s")


def _descending(start: int, stop: int) -> Iterator[int]:
    step = -1 if start >= stop else 1
    yield from range(start, stop + step, step)


def _expand_between(first: HandClass, last: HandClass) -> list[HandClass]:
    if first.high == first.low and last.high == last.low:
        return [
            HandClass(rank, rank, None)
            for rank in _descending(first.high, last.high)
        ]
    if first.high != last.high:
        raise ValueError(
            f"range must keep the same top card: {first.label}-{last.label}"
        )
    if first.suited != last.suited:
        raise ValueError(f"suitedness mismatch: {first.label}-{last.label}")
    return [
        HandClass(first.high, rank, first.suited)
        for rank in _descending(first.low, last.low)
    ]


def _expand_plus(base: HandClass) -> list[HandClass]:
    if base.high == base.low:
        return _expand_between(base, HandClass(12, 12, None))
    top = HandClass(base.high, base.high - 1, base.suited)
    return _expand_between(base, top)


def parse_range(text: str | Sequence[str]) -> tuple[HandClass, ...]:
    """Expand chart notation into explicit hand classes (order preserved)."""
    if isinstance(text, str):
        raw = text
    else:
        raw = ",".join(str(part) for part in text)
    raw = raw.replace(";", ",").replace(" ", "")
    if not raw.strip():
        return ()
    out: list[HandClass] = []
    seen: set[HandClass] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token or token.lower() in {"random", "any", "ato"}:
            continue
        expanded: list[HandClass]
        if token.endswith("+"):
            expanded = _expand_plus(parse_hand_class(token[:-1]))
        elif "-" in token:
            first_text, last_text = token.split("-", 1)
            expanded = _expand_between(
                parse_hand_class(first_text), parse_hand_class(last_text)
            )
        else:
            expanded = [parse_hand_class(token)]
        for hand in expanded:
            if hand not in seen:
                seen.add(hand)
                out.append(hand)
    return tuple(out)


def range_labels(text: str | Sequence[str]) -> tuple[str, ...]:
    """Explicit labels, handy for tests, docs and the HUD tooltip."""
    return tuple(hand.label for hand in parse_range(text))


def range_combos(
    text: str | Sequence[str] | "PreflopRange",
    dead: Iterable[int] = (),
) -> np.ndarray:
    """All concrete two-card combos of a range as ``(n, 2)`` card codes.

    Combos that use a ``dead`` card (hero's hand, the board) are removed: the
    simulator can only deal cards that are actually still in the deck.
    """
    if isinstance(text, PreflopRange):
        hands = text.hands
    else:
        hands = parse_range(text)
    dead_set = {parse_card(card) for card in dead} if not isinstance(dead, set) else dead
    out: list[tuple[int, int]] = []
    for hand in hands:
        for first, second in hand.combos():
            if first in dead_set or second in dead_set:
                continue
            out.append((first, second))
    return np.asarray(out, dtype=np.int8).reshape(-1, 2)


@dataclass(frozen=True)
class PreflopRange:
    """A named chart with its combos precomputed."""

    name: str
    text: str
    hands: tuple[HandClass, ...]

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(hand.label for hand in self.hands)

    @property
    def combo_count(self) -> int:
        return sum(hand.combo_count for hand in self.hands)

    @property
    def percent(self) -> float:
        """Share of all 1326 preflop combos (the number poker tools show)."""
        return self.combo_count / 1326.0

    def combos(self, dead: Iterable[int] = ()) -> np.ndarray:
        return range_combos(self, dead)

    def __len__(self) -> int:
        return self.combo_count

    def __str__(self) -> str:  # shown in the HUD status line
        return f"{self.name} {self.percent:.0%}"


@lru_cache(maxsize=64)
def get_range(position: str | None) -> PreflopRange:
    """Chart for a seat.  Unknown/``None`` -> :data:`DEFAULT_VILLAIN_POSITION`."""
    seat = normalize_position(position) or DEFAULT_VILLAIN_POSITION
    text = PREFLOP_RANGES[seat]
    return PreflopRange(name=seat, text=text, hands=parse_range(text))


def preflop_chart_table() -> list[tuple[str, str, int, float]]:
    """``(seat, text, combos, percent)`` for docs / README generation."""
    rows = []
    for seat in POSITIONS:
        chart = get_range(seat)
        rows.append((seat, chart.text, len(chart), chart.percent))
    return rows


def combo_to_names(combo: Sequence[int]) -> str:
    return " ".join(card_name(int(card)) for card in combo)


__all__ = [
    "DEFAULT_VILLAIN_POSITION",
    "HandClass",
    "IN_POSITION",
    "POSITIONS",
    "PREFLOP_RANGES",
    "PreflopRange",
    "combo_to_names",
    "get_range",
    "is_in_position",
    "normalize_position",
    "parse_hand_class",
    "parse_range",
    "preflop_chart_table",
    "range_combos",
    "range_labels",
]
