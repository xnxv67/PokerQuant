"""Vision → table-state parser facade, including seat-position inference.

``pokerquant/vision/schema.py`` owns the JSON contract and the strict validator.
This module is the parser entry point named in the V2 brief: it re-exports the
contract and adds the one thing a vision model is bad at -- turning "the button
is on seat 4 and hero sits on seat 6" into ``BTN``/``CO``/``SB``.

When the model reports ``hero_position`` directly, that answer always wins.
When it reports only ``dealer_seat``, the seat order is derived from the seat
numbers (Vision numbers seats clockwise, which is how every client draws them)
and :func:`infer_position` fills the gap.  When neither is available the HUD
falls back to its manual dropdown -- no guessing, no silent default that would
change every equity number on screen.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from ..engine.ranges import normalize_position
from .schema import (
    ADVICE_PROMPT,
    PROMPT,
    VALID_ACTIONS,
    VALID_STREETS,
    PlayerState,
    TableState,
    extract_json,
    parse_table_state,
)

# Seats in order *after* the button: SB, BB, ..., CO, BTN.
POSITION_LAYOUTS: dict[int, tuple[str, ...]] = {
    2: ("SB", "BB"),
    3: ("SB", "BB", "BTN"),
    4: ("SB", "BB", "CO", "BTN"),
    5: ("SB", "BB", "MP", "CO", "BTN"),
    6: ("SB", "BB", "UTG", "MP", "CO", "BTN"),
    7: ("SB", "BB", "UTG", "UTG+1", "MP", "CO", "BTN"),
    8: ("SB", "BB", "UTG", "UTG+1", "MP", "MP+1", "CO", "BTN"),
    9: ("SB", "BB", "UTG", "UTG+1", "MP", "MP+1", "HJ", "CO", "BTN"),
}


def position_layout(players: int) -> tuple[str, ...]:
    """Seat names clockwise from the small blind for a table of ``players``."""
    players = max(2, min(9, int(players)))
    if players in POSITION_LAYOUTS:
        return POSITION_LAYOUTS[players]
    middle = max(1, players - 4)
    names = ["UTG", "UTG+1", "MP", "MP+1", "HJ"][:middle]
    return ("SB", "BB", *names, "CO", "BTN")


def infer_position(
    seats: Sequence[int],
    dealer_seat: int | None,
    hero_seat: int | None,
) -> str | None:
    """Hero's seat name from the dealer button, or ``None`` if unknowable.

    ``seats`` is the ordered list of occupied seat numbers as returned by
    Vision.  Distance from the button (0 = button itself) indexes the layout:
    distance 1 is the small blind, the last distance is the button.
    """
    if dealer_seat is None or hero_seat is None or len(seats) < 2:
        return None
    ordered = sorted({int(seat) for seat in seats})
    if dealer_seat not in ordered or hero_seat not in ordered:
        return None
    layout = position_layout(len(ordered))
    distance = (ordered.index(hero_seat) - ordered.index(dealer_seat)) % len(
        ordered
    )
    index = (distance - 1) % len(ordered)
    return normalize_position(layout[index])


def hero_position_from_state(state: TableState) -> str | None:
    """Prefer the model's explicit answer, then infer from the button."""
    explicit = normalize_position(state.hero_position)
    if explicit:
        return explicit
    hero = state.hero
    hero_seat = hero.seat if hero is not None else None
    seats = [player.seat for player in state.players]
    return infer_position(seats, state.dealer_seat, hero_seat)


def villain_position_from_state(state: TableState) -> str | None:
    explicit = normalize_position(state.villain_position)
    if explicit:
        return explicit
    aggressor = state.last_aggressor
    if aggressor is None:
        return None
    if aggressor.position:
        return normalize_position(aggressor.position)
    seats = [player.seat for player in state.players]
    return infer_position(seats, state.dealer_seat, aggressor.seat)


def parse_vision_reply(text: str) -> TableState:
    """Full pipeline: model text -> JSON -> validated :class:`TableState`."""
    return parse_table_state(extract_json(text))


def parse_payload(payload: Mapping) -> TableState:
    return parse_table_state(payload)


def positions_of(players: Iterable[PlayerState]) -> dict[int, str | None]:
    return {player.seat: normalize_position(player.position) for player in players}


__all__ = [
    "ADVICE_PROMPT",
    "POSITION_LAYOUTS",
    "PROMPT",
    "VALID_ACTIONS",
    "VALID_STREETS",
    "PlayerState",
    "TableState",
    "extract_json",
    "hero_position_from_state",
    "infer_position",
    "parse_payload",
    "parse_table_state",
    "parse_vision_reply",
    "position_layout",
    "positions_of",
    "villain_position_from_state",
]
