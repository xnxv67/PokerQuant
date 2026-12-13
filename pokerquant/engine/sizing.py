"""Bet sizing: absolute chips, not "×5.2".

The multiplier headline was a nice demo and a bad instruction.  A human at the
table needs the number to type into the bet box, and that number depends on the
street, the board and the limits:

* preflop open          2.5 bb in position, 3 bb out of position
* preflop with limpers  4 bb + 1 bb per limper
* preflop facing a raise  3x the raise in position, 4x out of position
* postflop             60 % pot dry, 72 % medium, 85 % wet (75-100 % range)
* SPR < 3              shove the stack

Every amount is rounded to half a big blind, clamped to the legal raise window
and to hero's stack, so the result is always a size that can actually be
clicked -- not a theoretical pot fraction.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ev import Spot
from .ranges import is_in_position
from .texture import BoardTexture

# Sizing constants, in one place so they can be tuned without reading the code.
OPEN_BB_IN_POSITION = 2.5
OPEN_BB_OUT_OF_POSITION = 3.0
LIMPERS_BASE_BB = 4.0
LIMPERS_PER_LIMPER_BB = 1.0
THREE_BET_IP = 3.0
THREE_BET_OOP = 4.0
SPR_PUSH = 3.0


@dataclass(frozen=True)
class BetSize:
    amount: float
    bb: float
    pot_fraction: float
    reason: str
    kind: str  # open | 3bet | bet | raise | push
    all_in: bool = False

    @property
    def label(self) -> str:
        return f"{self.amount:,.0f}".replace(",", " ") if self.amount >= 1000 else f"{self.amount:g}"


def _round_to(value: float, unit: float) -> float:
    if unit <= 0:
        return value
    return round(value / unit) * unit


def _clamp(spot: Spot, target: float) -> float:
    if spot.to_call >= spot.my_stack:
        return spot.my_stack
    target = min(target, spot.my_stack)
    target = max(target, spot.min_raise_to)
    # Never propose a "raise" that is really a call.
    if target <= spot.to_call:
        target = min(spot.my_stack, spot.to_call + spot.big_blind)
    return target


def preflop_target(
    spot: Spot, *, in_position: bool, limpers: int = 0
) -> tuple[float, str]:
    """Raise-to amount in chips plus a human reason string."""
    bb = spot.big_blind or 1.0
    if spot.to_call > bb * 1.01:  # facing a raise -> 3-bet sizing
        multiplier = THREE_BET_IP if in_position else THREE_BET_OOP
        target = spot.to_call * multiplier
        reason = f"3-бет {multiplier:.0f}× ставки ({target / bb:.1f} BB)"
        return _clamp(spot, _round_to(target, bb * 0.5)), reason

    limpers = max(0, limpers)
    if limpers:
        size_bb = LIMPERS_BASE_BB + limpers * LIMPERS_PER_LIMPER_BB
        reason = (
            f"опен {size_bb:.0f} BB (4 BB + {limpers} за лимперов)"
            if limpers > 1
            else f"опен {size_bb:.0f} BB (4 BB + 1 за лимпера)"
        )
    else:
        size_bb = OPEN_BB_IN_POSITION if in_position else OPEN_BB_OUT_OF_POSITION
        reason = f"опен {size_bb:.1f} BB"
    target = max(size_bb * bb, spot.to_call + spot.big_blind)
    return _clamp(spot, _round_to(target, bb * 0.5)), reason


def postflop_target(
    spot: Spot, texture: BoardTexture, *, in_position: bool
) -> tuple[float, str]:
    """Bet/raise-to amount in chips for the current street."""
    fraction = texture.size_fraction
    if spot.to_call <= 0:
        target = spot.pot * fraction
        verb = "бет"
    else:
        target = spot.to_call + fraction * (spot.pot + spot.to_call)
        verb = "рейз"
    # Out of position, keep the size at the top of the band: fewer streets.
    if not in_position and fraction < 0.85:
        target *= 1.06
    reason = f"{verb} {fraction:.0%} банка ({texture.label} борд)"
    return _clamp(spot, _round_to(target, (spot.big_blind or 1.0) * 0.5)), reason


def push_target(spot: Spot) -> tuple[float, str]:
    spr = spot.spr
    return spot.my_stack, f"пуш на стек (SPR {spr:.1f})"


def plan(
    spot: Spot,
    *,
    street: str,
    texture: BoardTexture,
    position: str | None,
    limpers: int = 0,
) -> BetSize:
    """The single recommended size for a raise on this street."""
    in_position = is_in_position(position)
    if spot.spr < SPR_PUSH or spot.to_call >= spot.my_stack:
        amount, reason = push_target(spot)
        kind, all_in = "push", True
    elif street == "preflop":
        amount, reason = preflop_target(spot, in_position=in_position, limpers=limpers)
        kind = "3bet" if spot.to_call > (spot.big_blind or 1.0) * 1.01 else "open"
        all_in = amount >= spot.my_stack - 1e-9
    else:
        amount, reason = postflop_target(spot, texture, in_position=in_position)
        kind = "bet" if spot.to_call <= 0 else "raise"
        all_in = amount >= spot.my_stack - 1e-9

    bb = spot.big_blind or 1.0
    return BetSize(
        amount=round(amount, 2),
        bb=amount / bb if bb else amount,
        pot_fraction=amount / spot.pot if spot.pot > 0 else 0.0,
        reason=reason,
        kind=kind,
        all_in=all_in,
    )


__all__ = [
    "BetSize",
    "OPEN_BB_IN_POSITION",
    "OPEN_BB_OUT_OF_POSITION",
    "SPR_PUSH",
    "plan",
    "postflop_target",
    "preflop_target",
    "push_target",
]
