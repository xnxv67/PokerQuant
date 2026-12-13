"""Scripted table states for the offline demo.

These are *mock Vision payloads*: the same :class:`TableState` objects the real
GPT-4o/DeepSeek reader returns, so the whole pipeline (timing -> ranges ->
equity -> EV -> HUD) runs unchanged without an API key or a live poker client.

The hand is a coherent 6-max game with 200-chip blinds, so every number on the
HUD is an amount a player could actually type into the bet box:

    Hero (BB, 197.5 bb)   Ah Kh
    Nova (UTG) raises to 3 bb, Grim (MP) and Kite (BTN) call, Rook (SB) folds
    Flop  Qh Jh 2c   Nova bets 6.5 bb, Grim calls        -> hero: flush draw + two overs
    Turn  9h          Nova bets 18 bb after a 5.2 s tank  -> hero: nut flush
    River 4d          Nova checks after 3.8 s             -> hero: value bet

Scenario ``fold`` is the other extreme: 72o on AKQ facing a pot-sized bet.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

from ..vision.schema import PlayerState, TableState

BB = 200.0
SB = 100.0


@dataclass(frozen=True)
class MockStep:
    delay: float
    caption: str
    state: TableState

    def clone(self) -> "MockStep":
        return self


def _players(
    hero_action: str,
    hero_think: float | None,
    *,
    seats: list[tuple[int, str, float, str, float, float | None, str]],
    hero_to_act: bool,
    hero_bet: float = 0.0,
    hero_stack: float = 39_300.0,
) -> tuple[PlayerState, ...]:
    """Hero on seat 1 (BB) plus ``(seat, name, stack, action, bet, think, pos)``."""
    players = [
        PlayerState(
            seat=1,
            name="Hero",
            stack=hero_stack,
            bet=hero_bet,
            action=hero_action,
            is_hero=True,
            is_to_act=hero_to_act,
            think_time=hero_think,
            position="BB",
        )
    ]
    for seat, name, stack, action, bet, think, position in seats:
        players.append(
            PlayerState(
                seat=seat,
                name=name,
                stack=stack,
                bet=bet,
                action=action,
                is_to_act=False,
                think_time=think,
                position=position,
            )
        )
    return tuple(players)


def _table(
    *,
    hero_cards: tuple[str, ...],
    board: tuple[str, ...],
    pot: float,
    to_call: float,
    hero_stack: float,
    street: str,
    notes: str,
    confidence: float,
    hero_action: str,
    hero_think: float | None,
    hero_bet: float,
    seats: list[tuple[int, str, float, str, float, float | None, str]],
) -> TableState:
    return TableState(
        hero_cards=hero_cards,
        board=board,
        pot=pot,
        to_call=to_call,
        hero_stack=hero_stack,
        street=street,
        big_blind=BB,
        confidence=confidence,
        notes=notes,
        hero_position="BB",
        villain_position="UTG",
        dealer_seat=5,
        limpers=0,
        players=_players(
            hero_action,
            hero_think,
            hero_to_act=True,
            hero_bet=hero_bet,
            hero_stack=hero_stack,
            seats=seats,
        ),
    )


def build_flush_scenario() -> list[MockStep]:
    seats_preflop = [
        (2, "Nova", 48_000.0, "raise", 600.0, 1.2, "UTG"),
        (3, "Grim", 36_000.0, "call", 600.0, 4.8, "MP"),
        (4, "Lumen", 42_000.0, "fold", 0.0, 0.7, "CO"),
        (5, "Kite", 38_000.0, "call", 600.0, 2.1, "BTN"),
        (6, "Rook", 41_000.0, "fold", 0.0, 1.4, "SB"),
    ]
    seats_flop = [
        (2, "Nova", 47_400.0, "bet", 1_300.0, 2.4, "UTG"),
        (3, "Grim", 35_400.0, "call", 1_300.0, 4.8, "MP"),
        (4, "Lumen", 42_000.0, "fold", 0.0, 0.7, "CO"),
        (5, "Kite", 38_000.0, "fold", 0.0, 1.2, "BTN"),
        (6, "Rook", 41_000.0, "fold", 0.0, 0.9, "SB"),
    ]
    seats_turn = [
        (2, "Nova", 43_800.0, "bet", 3_600.0, 5.2, "UTG"),
        (3, "Grim", 35_400.0, "fold", 0.0, 1.1, "MP"),
        (4, "Lumen", 42_000.0, "fold", 0.0, 0.7, "CO"),
        (5, "Kite", 38_000.0, "fold", 0.0, 1.2, "BTN"),
        (6, "Rook", 41_000.0, "fold", 0.0, 0.9, "SB"),
    ]
    seats_river = [
        (2, "Nova", 43_800.0, "check", 0.0, 3.8, "UTG"),
        (3, "Grim", 35_400.0, "fold", 0.0, 1.1, "MP"),
        (4, "Lumen", 42_000.0, "fold", 0.0, 0.7, "CO"),
        (5, "Kite", 38_000.0, "fold", 0.0, 1.2, "BTN"),
        (6, "Rook", 41_000.0, "fold", 0.0, 0.9, "SB"),
    ]
    return [
        MockStep(
            delay=3.0,
            caption="Префлоп: Nova рейз 3 BB за 1.2с, Grim и Kite колл",
            state=_table(
                hero_cards=("Ah", "Kh"),
                board=(),
                pot=2_100.0,
                to_call=400.0,
                hero_stack=39_300.0,
                street="preflop",
                notes="Hero BB vs UTG open, AhKh",
                confidence=0.94,
                hero_action="none",
                hero_think=None,
                hero_bet=BB,
                seats=seats_preflop,
            ),
        ),
        MockStep(
            delay=4.0,
            caption="Флоп Q♥J♥2♣: Nova бет 1 300 (2.4с), Grim колл (4.8с)",
            state=_table(
                hero_cards=("Ah", "Kh"),
                board=("Qh", "Jh", "2c"),
                pot=5_100.0,
                to_call=1_300.0,
                hero_stack=38_900.0,
                street="flop",
                notes="flush draw + two overs",
                confidence=0.93,
                hero_action="none",
                hero_think=None,
                hero_bet=0.0,
                seats=seats_flop,
            ),
        ),
        MockStep(
            delay=5.0,
            caption="Тёрн 9♥: флеш закрылся. Nova бет 3 600 после 5.2с (танк)",
            state=_table(
                hero_cards=("Ah", "Kh"),
                board=("Qh", "Jh", "2c", "9h"),
                pot=10_000.0,
                to_call=3_600.0,
                hero_stack=37_600.0,
                street="turn",
                notes="hero: nut flush; villain tank-bet",
                confidence=0.95,
                hero_action="none",
                hero_think=None,
                hero_bet=0.0,
                seats=seats_turn,
            ),
        ),
        MockStep(
            delay=4.0,
            caption="Ривер 4♦: Nova чек после 3.8с. Решение за Hero",
            state=_table(
                hero_cards=("Ah", "Kh"),
                board=("Qh", "Jh", "2c", "9h", "4d"),
                pot=13_600.0,
                to_call=0.0,
                hero_stack=34_000.0,
                street="river",
                notes="nut flush, checked to hero",
                confidence=0.96,
                hero_action="check",
                hero_think=3.8,
                hero_bet=0.0,
                seats=seats_river,
            ),
        ),
    ]


def build_fold_scenario() -> list[MockStep]:
    seats = [
        (2, "Nova", 44_000.0, "bet", 4_000.0, 1.1, "UTG"),
        (3, "Grim", 36_000.0, "fold", 0.0, 3.9, "MP"),
        (4, "Lumen", 42_000.0, "fold", 0.0, 0.8, "CO"),
        (5, "Kite", 38_000.0, "fold", 0.0, 1.3, "BTN"),
        (6, "Rook", 41_000.0, "fold", 0.0, 0.9, "SB"),
    ]
    return [
        MockStep(
            delay=3.0,
            caption="Флоп A♠K♦Q♣: Hero 7♦2♠, Nova бет размером в банк",
            state=_table(
                hero_cards=("7d", "2s"),
                board=("As", "Kd", "Qc"),
                pot=8_000.0,
                to_call=4_000.0,
                hero_stack=32_000.0,
                street="flop",
                notes="air vs pot-sized bet",
                confidence=0.9,
                hero_action="none",
                hero_think=None,
                hero_bet=0.0,
                seats=seats,
            ),
        )
    ]


SCENARIOS = {
    "flush": build_flush_scenario,
    "fold": build_fold_scenario,
}


def load_scenario(name: str = "flush") -> list[MockStep]:
    try:
        factory = SCENARIOS[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown scenario {name!r}, choose from {sorted(SCENARIOS)}"
        ) from exc
    steps = factory()
    # Stamp capture times so the timing tracker sees an ordered log.
    now = time.time()
    stamped: list[MockStep] = []
    offset = 0.0
    for step in steps:
        offset += step.delay
        stamped.append(
            MockStep(
                delay=step.delay,
                caption=step.caption,
                state=dataclasses.replace(
                    step.state,
                    captured_at=now + offset,
                    raw={"mock": True, "caption": step.caption},
                ),
            )
        )
    return stamped
