"""Expected-value math for fold / call / raise decisions.

All amounts are in the same unit (chips, dollars or big blinds -- the engine
never assumes which).  ``pot`` is the pot *including* the opponents' current
street bet, ``to_call`` is what hero must add to continue.

The call/raise formulas are the standard all-in-equity approximations: they
compare the chips hero risks now against the pot hero can win, so they are
exact for a shove and a deliberate *floor* for deeper spots (no implied odds,
no future streets).  That is the honest way to use them: they tell you whether
calling is already profitable on pure pot odds, not whether a multi-street line
is.

    EV(fold) = 0
    EV(call) = eq * pot - (1 - eq) * to_call
    EV(raise, size R, fold equity f)
        = f * pot + (1 - f) * [ eq * (pot + R - to_call) - (1 - eq) * R ]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

ActionName = Literal["fold", "call", "raise"]


@dataclass(frozen=True)
class Spot:
    pot: float
    to_call: float
    my_stack: float
    num_opponents: int = 1
    big_blind: float = 1.0
    street: str = "flop"

    def __post_init__(self) -> None:
        if self.pot < 0 or self.to_call < 0 or self.my_stack <= 0:
            raise ValueError("pot/to_call must be >= 0 and my_stack > 0")
        if self.num_opponents < 1:
            raise ValueError("num_opponents must be >= 1")

    @property
    def pot_odds(self) -> float:
        return self.to_call / (self.pot + self.to_call) if self.to_call > 0 else 0.0

    @property
    def spr(self) -> float:
        return self.my_stack / self.pot if self.pot > 0 else float("inf")

    @property
    def min_raise_to(self) -> float:
        """Smallest legal raise-to amount, in street-investment terms."""
        if self.to_call <= 0:
            return max(self.big_blind, self.pot * 0.5)
        return min(self.my_stack, self.to_call * 2.0)


@dataclass(frozen=True)
class ActionEV:
    action: ActionName
    ev: float
    raise_to: float | None = None
    fold_equity: float = 0.0

    @property
    def label(self) -> str:
        if self.action == "raise" and self.raise_to is not None:
            return f"raise to {self.raise_to:g}"
        return self.action


def pot_odds(to_call: float, pot: float) -> float:
    """Fraction of the final pot hero must put in -> required equity."""
    if to_call <= 0:
        return 0.0
    return to_call / (pot + to_call)


def ev_fold() -> float:
    return 0.0


def ev_call(equity: float, pot: float, to_call: float) -> float:
    """EV of calling. ``pot`` includes the opponents' current bet.

    Cash flow: hero pays ``to_call``; if hero wins the final pot hero nets the
    pot minus the returned call, i.e. exactly ``pot``.  Losing costs
    ``to_call``.  Break-even equity therefore equals the pot odds
    ``to_call / (pot + to_call)``.
    """
    equity = min(max(equity, 0.0), 1.0)
    return equity * pot - (1.0 - equity) * to_call


def ev_raise(
    equity: float,
    pot: float,
    to_call: float,
    raise_to: float,
    fold_equity: float = 0.0,
) -> float:
    """EV of putting ``raise_to`` chips in on this street.

    ``raise_to`` is hero's *total* street investment (i.e. includes the call
    portion).  ``fold_equity`` is the probability every opponent folds.
    """
    equity = min(max(equity, 0.0), 1.0)
    fold_equity = min(max(fold_equity, 0.0), 1.0)
    if raise_to <= to_call:
        raise ValueError("raise_to must exceed to_call")
    called_ev = equity * (pot + raise_to - to_call) - (1.0 - equity) * raise_to
    return fold_equity * pot + (1.0 - fold_equity) * called_ev


def default_raise_sizes(spot: Spot) -> tuple[float, ...]:
    """Raise-to amounts as fractions of the pot-after-call, legal and capped."""
    base = spot.pot + spot.to_call
    sizes = []
    for fraction in (0.5, 0.66, 1.0):
        target = spot.to_call + fraction * base
        target = min(target, spot.my_stack)
        target = max(target, spot.min_raise_to)
        if target < spot.my_stack:
            sizes.append(round(target, 2))
        else:
            sizes.append(round(spot.my_stack, 2))
    # Keep the smallest legal raise even in tiny pots.
    sizes.append(round(min(spot.my_stack, spot.min_raise_to), 2))
    unique = sorted({s for s in sizes if s > spot.to_call})
    return tuple(unique)


def evaluate_actions(
    equity: float,
    spot: Spot,
    fold_equity: float = 0.0,
    sizes: Iterable[float] | None = None,
) -> list[ActionEV]:
    """EV table for fold / call / every candidate raise size, best first."""
    options: list[ActionEV] = [ActionEV("fold", ev_fold())]
    if spot.to_call > 0:
        options.append(ActionEV("call", ev_call(equity, spot.pot, spot.to_call)))

    candidate_sizes = tuple(sizes) if sizes is not None else default_raise_sizes(spot)
    seen: set[float] = set()
    for size in candidate_sizes:
        if size <= spot.to_call or size in seen:
            continue
        seen.add(size)
        options.append(
            ActionEV(
                "raise",
                ev_raise(equity, spot.pot, spot.to_call, size, fold_equity),
                raise_to=float(size),
                fold_equity=fold_equity,
            )
        )
    if not any(option.action == "raise" for option in options):
        # No room to raise (stack equals the call): keep it explicit.
        pass
    return sorted(options, key=lambda option: option.ev, reverse=True)


def break_even_equity(spot: Spot) -> float:
    """Equity at which calling is exactly EV-neutral."""
    return spot.pot_odds
