"""Street tracking across Vision snapshots.

The Vision model reads ``street`` and ``board`` independently and can be wrong
for a single frame: a flop may be labelled "turn", the board may disappear
during an animation, or the next deal may arrive before the previous hand is
cleared.  The pipeline needs one monotonic source of truth because the street
drives ranges, board texture, sizing and EV.

``HandStateMachine`` keeps that state per hand.  The board size is
authoritative (0/3/4/5 cards -> preflop/flop/turn/river), streets never move
backwards inside one hand, and a fresh hand starts when the hero's hole cards
change or when a new deal appears after a fold.

It is deliberately pure: no Qt, no I/O, no engine imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

from ..vision.schema import TableState


class Street(IntEnum):
    """Betting street ordered from preflop to river."""

    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3

    @property
    def label(self) -> str:
        return self.name.lower()

    @classmethod
    def from_board(cls, board: Sequence[str]) -> "Street":
        """Infer the street from the number of community cards.

        ``parse_table_state`` already drops boards shorter than three cards,
        so an empty board means preflop (or an unreadable board, which the
        machine treats as preflop for a new deal and as a flicker otherwise).
        """
        count = len(board)
        if count >= 5:
            return cls.RIVER
        if count == 4:
            return cls.TURN
        if count == 3:
            return cls.FLOP
        return cls.PREFLOP


@dataclass(frozen=True)
class HandState:
    """Immutable snapshot of the current hand."""

    hand_id: int
    street: Street
    hero_cards: tuple[str, ...] = ()
    board: tuple[str, ...] = ()
    hero_folded: bool = False
    new_hand: bool = False

    @property
    def label(self) -> str:
        return self.street.label

    @property
    def complete(self) -> bool:
        """The hero is out of the hand, so no further street can be played."""
        return self.hero_folded

    @property
    def board_count(self) -> int:
        return len(self.board)

    def describe(self) -> str:
        return (
            f"hand {self.hand_id} · {self.label} · "
            f"{self.board_count} board card(s)"
        )


class HandStateMachine:
    """Track the street and the hand identity across consecutive scans.

    Board size wins over the vision ``street`` label.  A street can only move
    forward inside a hand, so a dropped board card or a one-frame label glitch
    cannot send the engine back to preflop.  Hole cards identify the deal:
    when they change, the machine starts a new hand.  After a hero fold the
    hand is complete; the next state that looks like a fresh deal resets it.
    """

    def __init__(self) -> None:
        self._current: HandState | None = None

    @property
    def current(self) -> HandState | None:
        return self._current

    def reset(self) -> None:
        """Forget the current hand (new session, table closed, manual reset)."""
        self._current = None

    def observe(self, state: TableState) -> HandState:
        cards = tuple(state.hero_cards)
        board = tuple(state.board)
        street = Street.from_board(board)
        hero_folded = _hero_folded(state)
        previous = self._current

        if previous is None:
            current = HandState(
                hand_id=1,
                street=street,
                hero_cards=cards,
                board=board,
                hero_folded=hero_folded,
                new_hand=True,
            )
            self._current = current
            return current

        if self._is_new_hand(previous, cards, board, hero_folded):
            current = HandState(
                hand_id=previous.hand_id + 1,
                street=street,
                hero_cards=cards,
                board=board,
                hero_folded=hero_folded,
                new_hand=True,
            )
        else:
            current = HandState(
                hand_id=previous.hand_id,
                street=max(previous.street, street),
                hero_cards=cards or previous.hero_cards,
                board=board,
                hero_folded=previous.hero_folded or hero_folded,
                new_hand=False,
            )
        self._current = current
        return current

    @staticmethod
    def _is_new_hand(
        previous: HandState,
        cards: tuple[str, ...],
        board: tuple[str, ...],
        hero_folded: bool,
    ) -> bool:
        # Hole cards are the strongest deal identifier: they change on every
        # new hand except for the ~0.08% case of being dealt the exact same
        # two cards twice in a row.
        if cards and previous.hero_cards and cards != previous.hero_cards:
            return True
        # Once the hero has folded, the next non-fold state is a new deal.
        if previous.hero_folded and not hero_folded:
            return True
        # A cleared board after a completed hand is also a new deal, even if
        # the same two hole cards happened to be dealt again.
        if previous.hero_folded and previous.board and not board:
            return True
        return False


def _hero_folded(state: TableState) -> bool:
    hero = state.hero
    return hero is not None and hero.action == "fold"
