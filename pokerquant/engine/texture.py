"""Board texture: how wet is the board, and therefore how big to bet.

A dry board (``2c 7d Js``) is bet small: few draws, few hands that can call a
big size.  A wet board (``9h 8h 7h``) is bet big: flush draws, straight draws and
made hands all pay.

The metric is a small, readable heuristic with explicit weights -- not a solver
-- and it is used for exactly one decision: the bet size.  Equity itself always
comes from the Monte Carlo simulation, never from this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .cards import parse_cards, rank_of, suit_of

# Single place to tune the model.
FLUSH_WEIGHT = 0.25
STRAIGHT_WEIGHT = 0.20
CONNECTED_WEIGHT = 0.10
BROADWAY_WEIGHT = 0.05
PAIRED_WEIGHT = 0.06
BASE_WETNESS = 0.30


@dataclass(frozen=True)
class BoardTexture:
    wetness: float
    label: str
    paired: bool
    flush_draw: bool
    flush_possible: bool
    straight_draw: bool
    connected: bool
    high_card: int

    @property
    def is_dry(self) -> bool:
        return self.wetness < 0.45

    @property
    def is_wet(self) -> bool:
        return self.wetness >= 0.62

    @property
    def size_fraction(self) -> float:
        """Pot fraction the bet-size model uses for this board."""
        if self.is_wet:
            return 0.85
        if self.is_dry:
            return 0.60
        return 0.72

    def describe(self) -> str:
        bits = [self.label]
        if self.flush_draw:
            bits.append("флеш-дро")
        if self.straight_draw:
            bits.append("стрит-дро")
        if self.paired:
            bits.append("спаренный")
        return " · ".join(bits)


def _straight_potential(ranks: Sequence[int]) -> tuple[bool, bool]:
    """(straight draw present, ranks are connected) for a 3..5 card board."""
    unique = sorted(set(ranks))
    if len(unique) < 3:
        return False, False
    # An ace also plays low (A-2-3-4-5).
    if 12 in unique:
        unique = sorted(set(unique + [-1]))
    span = unique[-1] - unique[0]
    connected = span <= len(unique) + 1
    # Three ranks inside a five-card window can complete a straight.
    draw = any(
        unique[i + 2] - unique[i] <= 4 for i in range(len(unique) - 2)
    )
    return draw, connected


def board_texture(board: Iterable[str | int] | None) -> BoardTexture:
    """Classify the community cards.  Empty board -> neutral preflop texture."""
    cards = parse_cards(board)
    if len(cards) < 3:
        return BoardTexture(
            wetness=0.50,
            label="префлоп",
            paired=False,
            flush_draw=False,
            flush_possible=False,
            straight_draw=False,
            connected=False,
            high_card=12,
        )

    ranks = [rank_of(card) for card in cards]
    suits = [suit_of(card) for card in cards]
    counts = {suit: suits.count(suit) for suit in set(suits)}
    max_suit = max(counts.values())
    # Two of a suit on the flop is a draw; three is already a made flush.
    flush_draw = max_suit >= 2
    flush_possible = max_suit >= 3
    paired = len(set(ranks)) < len(ranks)
    straight_draw, connected = _straight_potential(ranks)
    high_card = max(ranks)

    wetness = BASE_WETNESS
    if flush_draw:
        wetness += FLUSH_WEIGHT + (0.08 if flush_possible else 0.0)
    if straight_draw:
        wetness += STRAIGHT_WEIGHT
    if connected:
        wetness += CONNECTED_WEIGHT
    if high_card >= 9:
        wetness += BROADWAY_WEIGHT
    if paired:
        wetness += PAIRED_WEIGHT
    wetness = max(0.05, min(0.95, wetness))

    if wetness < 0.45:
        label = "сухой"
    elif wetness < 0.62:
        label = "средний"
    else:
        label = "мокрый"

    return BoardTexture(
        wetness=round(wetness, 3),
        label=label,
        paired=paired,
        flush_draw=flush_draw,
        flush_possible=flush_possible,
        straight_draw=straight_draw,
        connected=connected,
        high_card=high_card,
    )


__all__ = ["BoardTexture", "board_texture"]
