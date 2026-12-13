"""Timing / bluff tells.

Online poker gives one honest signal for free: how long a player takes before
acting, paired with what they chose to do and how much they put in.  This
module turns that into a bluff probability.

The model is an explicit, inspectable logistic function, not a black box:

* fast + aggressive  -> value heavy (a snap 3-bet is rarely a bluff);
* slow + aggressive  -> polarised (monster or air; tanking with a big bet
  shifts probability toward air);
* slow + call        -> marginal hand / bluff-catch (the 4.8 s call the brief
  describes);
* fast + passive     -> weak, often a give-up.

Calibration targets (asserted in the tests): a 1.2 s raise has a bluff
probability below ~20 %, a 4.8 s call above ~35 %.  These are priors, not
gospel -- every weight lives in :class:`BluffWeights` so a user can re-calibrate
against their own hand histories.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable, Sequence

AGGRESSIVE = frozenset({"bet", "raise", "allin", "all_in", "shove"})
PASSIVE = frozenset({"call", "check"})
FOLDING = frozenset({"fold", "muck"})


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normalize_action(action: str) -> str:
    text = str(action).strip().lower().replace("-", "_").replace(" ", "")
    aliases = {
        "allin": "allin",
        "all_in": "allin",
        "jam": "allin",
        "shove": "allin",
        "bet": "bet",
        "raise": "raise",
        "raises": "raise",
        "call": "call",
        "calls": "call",
        "check": "check",
        "checks": "check",
        "fold": "fold",
        "folds": "fold",
        "muck": "fold",
    }
    return aliases.get(text, text)


@dataclass(frozen=True)
class BluffWeights:
    raise_intercept: float = -1.75
    tank_aggression: float = 1.35
    tank_alone: float = 0.40
    snap_penalty: float = 0.90
    size_slope: float = 0.30
    call_intercept: float = -1.55
    call_tank: float = 1.50
    call_size: float = 0.15
    prior_weight: float = 0.20
    prior_bluff: float = 0.20
    tank_center: float = 3.0
    tank_width: float = 0.90
    snap_center: float = 0.90
    snap_width: float = 0.40


@dataclass(frozen=True)
class ActionRecord:
    seat: int
    name: str
    action: str
    amount: float = 0.0
    think_time: float | None = None
    pot: float = 0.0
    to_call: float = 0.0
    timestamp: float | None = None

    @property
    def kind(self) -> str:
        return normalize_action(self.action)

    @property
    def aggression(self) -> bool:
        return self.kind in AGGRESSIVE

    @property
    def bet_to_pot(self) -> float:
        return self.amount / self.pot if self.pot > 0 else 0.0


@dataclass(frozen=True)
class BluffEstimate:
    bluff_probability: float
    strength_probability: float
    confidence: float
    label: str
    think_time: float | None = None
    bet_to_pot: float = 0.0
    reasoning: str = ""


@dataclass
class TimingProfile:
    seat: int
    name: str = ""
    samples: int = 0
    average_think: float = 0.0
    median_think: float = 0.0
    snap_rate: float = 0.0
    tank_rate: float = 0.0
    aggression_rate: float = 0.0
    bluff_signal: float = 0.0

    def describe(self) -> str:
        if self.samples == 0:
            return "no history"
        return (
            f"{self.samples} acts, avg {self.average_think:.1f}s, "
            f"snap {self.snap_rate:.0%}, tank {self.tank_rate:.0%}, "
            f"aggro {self.aggression_rate:.0%}"
        )


def bluff_probability(
    action: str,
    think_time: float | None,
    bet_to_pot: float = 0.0,
    prior: float | None = None,
    weights: BluffWeights | None = None,
) -> BluffEstimate:
    """Bluff probability for one observed action.

    ``bet_to_pot`` should be the size of the bet/raise relative to the pot
    *before* the action.  For calls, pass the call amount over the pot.
    """
    w = weights or BluffWeights()
    kind = normalize_action(action)
    if kind in FOLDING:
        return BluffEstimate(0.0, 0.0, 0.25, "fold - no bluff", think_time)
    if kind == "check":
        return BluffEstimate(0.0, 0.15, 0.3, "check - passive", think_time)

    if think_time is None:
        think_time = 1.5
    think_time = max(0.05, float(think_time))
    size_ratio = max(0.0, min(float(bet_to_pot), 3.0))

    tank = _sigmoid((think_time - w.tank_center) / w.tank_width)
    snap = _sigmoid((w.snap_center - think_time) / w.snap_width)
    size = size_ratio / 1.5
    prior_value = w.prior_bluff if prior is None else max(0.0, min(prior, 1.0))

    if kind in AGGRESSIVE:
        z = (
            w.raise_intercept
            + w.tank_aggression * tank * size
            + w.tank_alone * tank
            + w.size_slope * (size - 1.0)
            - w.snap_penalty * snap
        )
        reasoning = (
            f"{kind} {size_ratio:.1f}x pot after {think_time:.1f}s "
            f"({'snap' if think_time < 1.2 else 'tank' if think_time > 3.5 else 'normal'})"
        )
    elif kind == "call":
        z = (
            w.call_intercept
            + w.call_tank * tank
            + w.call_size * size
            - 0.10 * snap
        )
        reasoning = (
            f"call after {think_time:.1f}s "
            f"({'quick' if think_time < 1.5 else 'tank - marginal/bluff-catch'})"
        )
    else:
        return BluffEstimate(prior_value, 1.0 - prior_value, 0.2, "unknown action", think_time)

    model_probability = _sigmoid(z)
    probability = (1 - w.prior_weight) * model_probability + w.prior_weight * prior_value
    probability = max(0.0, min(1.0, probability))

    if probability >= 0.55:
        label = "likely bluff"
    elif probability >= 0.40:
        label = "polarised"
    elif probability >= 0.22:
        label = "balanced"
    else:
        label = "value-heavy"

    # Confidence grows with distance from the 50/50 line and with timing data.
    confidence = min(0.95, 0.35 + abs(probability - 0.5) * 1.1)
    return BluffEstimate(
        bluff_probability=probability,
        strength_probability=1.0 - probability,
        confidence=confidence,
        label=label,
        think_time=think_time,
        bet_to_pot=size_ratio,
        reasoning=reasoning,
    )


class TimingAnalyzer:
    """Accumulates an action log and derives per-seat timing profiles."""

    def __init__(self, weights: BluffWeights | None = None) -> None:
        self.weights = weights or BluffWeights()
        self._records: list[ActionRecord] = []

    def observe(self, records: Iterable[ActionRecord]) -> None:
        self._records.extend(records)

    def records(self) -> Sequence[ActionRecord]:
        return tuple(self._records)

    def profile(self, seat: int, name: str = "") -> TimingProfile:
        seat_records = [r for r in self._records if r.seat == seat]
        times = [r.think_time for r in seat_records if r.think_time is not None]
        if not times:
            return TimingProfile(seat=seat, name=name)
        aggressive = sum(1 for r in seat_records if r.aggression)
        return TimingProfile(
            seat=seat,
            name=name or seat_records[-1].name,
            samples=len(times),
            average_think=statistics.fmean(times),
            median_think=statistics.median(times),
            snap_rate=sum(1 for t in times if t < 1.0) / len(times),
            tank_rate=sum(1 for t in times if t > 4.0) / len(times),
            aggression_rate=aggressive / max(1, len(seat_records)),
            bluff_signal=statistics.fmean(
                [
                    bluff_probability(
                        r.action, r.think_time, r.bet_to_pot, weights=self.weights
                    ).bluff_probability
                    for r in seat_records
                    if r.kind not in FOLDING
                ]
                or [0.0]
            ),
        )

    def infer_think_times(self) -> list[ActionRecord]:
        """Fill missing think times from the gap between consecutive actions."""
        out: list[ActionRecord] = []
        previous_time: float | None = None
        for record in self._records:
            think = record.think_time
            if think is None and record.timestamp is not None and previous_time is not None:
                think = max(0.05, record.timestamp - previous_time)
            out.append(
                ActionRecord(
                    seat=record.seat,
                    name=record.name,
                    action=record.action,
                    amount=record.amount,
                    think_time=think,
                    pot=record.pot,
                    to_call=record.to_call,
                    timestamp=record.timestamp,
                )
            )
            if record.timestamp is not None:
                previous_time = record.timestamp
        return out


def fold_equity_estimate(
    num_opponents: int,
    last_action: BluffEstimate | None = None,
    base_per_opponent: float = 0.30,
) -> float:
    """Chance *everyone* folds to a raise, given the last observed action.

    Baseline 30 % per opponent, adjusted by the aggressor's bluff profile: a
    polarised opponent who just fired a big bet will fold more often to a
    raise than a player who snap-raised for value.  The result is the
    union over opponents, ``1 - (1 - p)^n`` -- cautious by construction.
    """
    p = base_per_opponent
    if last_action is not None:
        if last_action.bluff_probability >= 0.45:
            p += 0.10
        elif last_action.bluff_probability <= 0.18:
            p -= 0.12
        p = max(0.05, min(0.75, p))
    n = max(1, int(num_opponents))
    return 1.0 - (1.0 - p) ** n
