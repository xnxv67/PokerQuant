"""Decision engine: equity + pot odds + timing + SPR + position -> one answer.

Output contract (enforced by :func:`normalize_action_word`): the headline is
always exactly one of ``РЕЙЗ <чипы>``, ``КОЛЛ``, ``ФОЛД`` (plus ``ЧЕК`` when
there is nothing to call).  No hedging, no "it depends" -- the HUD prints one
word and one absolute amount.  All nuance lives in the numbers next to it.

V2 decision rule (still simple enough to audit in one screen):

1. size the raise with :mod:`pokerquant.engine.sizing` -- 2.5-3 bb preflop,
   4 bb + 1 bb per limper, 60-85 % pot postflop, stack when SPR < 3;
2. compute EV(fold)=0, EV(call), EV(raise at that size);
3. fold if nothing beats folding;
4. raise when the raise out-earns the call by a position/SPR-dependent margin,
   otherwise call.

Position is not decoration: in position (BTN/CO) a call needs a smaller edge and
a raise does not need to beat calling by much; out of position (SB/BB) the
engine demands a clearer edge.  SPR < 3 switches to push/fold, SPR > 10 makes
the engine conservative (no thin raises, smaller sizes).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from .equity import EquityResult
from .ev import ActionEV, Spot, evaluate_actions
from .ranges import is_in_position, normalize_position
from .sizing import SPR_PUSH, BetSize, plan as plan_size
from .texture import BoardTexture, board_texture
from .timing import BluffEstimate, fold_equity_estimate

ACTION_WORDS = {
    "raise": "РЕЙЗ",
    "call": "КОЛЛ",
    "fold": "ФОЛД",
    "check": "ЧЕК",
}

_LLM_SYNONYMS = {
    "raise": "raise",
    "bet": "raise",
    "3bet": "raise",
    "4bet": "raise",
    "рейз": "raise",
    "ставка": "raise",
    "call": "call",
    "колл": "call",
    "check": "check",
    "чек": "check",
    "fold": "fold",
    "фолд": "fold",
    "пас": "fold",
    "muck": "fold",
}

# How much extra EV (in pots) a raise must add over a call to be preferred.
RAISE_MARGIN_IP = 0.0
RAISE_MARGIN_OOP = 0.03
RAISE_MARGIN_CAREFUL = 0.06
# Calling needs at least this much EV (fraction of the pot).
CALL_MARGIN_IP = 0.0
CALL_MARGIN_OOP = 0.02
# Equity cushion required before jamming a short stack.
PUSH_EQUITY_CUSHION = 0.05


def normalize_action_word(text: str) -> str:
    """Map any LLM phrasing onto the four legal decisions, or raise.

    Strict on purpose: only the first word may be an action.  Substring
    matching would turn "already folded" into FOLD, which is precisely the kind
    of hallucination the HUD must never display.
    """
    cleaned = str(text).strip().lower()
    for sep in ("×", "x", "*", "(", ":", ".", ","):
        cleaned = cleaned.replace(sep, " ")
    tokens = cleaned.split()
    if not tokens:
        raise ValueError(f"unmappable advice: {text!r}")
    if tokens[0] in _LLM_SYNONYMS:
        return _LLM_SYNONYMS[tokens[0]]
    raise ValueError(f"unmappable advice: {text!r}")


def format_chips(amount: float) -> str:
    """``12000`` -> ``"12000"``; no separators, so it reads as one number."""
    if abs(amount - round(amount)) < 1e-9:
        return f"{amount:.0f}"
    return f"{amount:.1f}"


@dataclass(frozen=True)
class Advice:
    action: str
    size: float | None
    multiplier: float | None
    confidence: float
    ev: float
    equity: float
    pot_odds: float
    fold_equity: float
    alternatives: tuple[ActionEV, ...]
    headline: str
    reason: str
    source: str = "engine"
    size_bb: float | None = None
    size_fraction: float | None = None
    sizing_reason: str = ""
    position: str | None = None
    spr: float | None = None
    texture_label: str = ""
    mode: str = "normal"
    big_blind: float = 1.0
    pot: float = 0.0

    @property
    def display(self) -> str:
        if self.size is None:
            return self.headline
        if self.size_bb:
            return f"{self.headline} ({self.size_bb:.1f} BB)"
        return self.headline

    @property
    def is_aggressive(self) -> bool:
        return self.action == "raise"


class DecisionEngine:
    def __init__(
        self,
        raise_fractions: Sequence[float] = (0.5, 0.66, 1.0),
        spr_push: float = SPR_PUSH,
        spr_careful: float = 10.0,
    ) -> None:
        # ``raise_fractions`` kept for API compatibility; sizing now comes from
        # the dedicated module so preflop/postflop rules stay in one place.
        self.raise_fractions = tuple(raise_fractions)
        self.spr_push = spr_push
        self.spr_careful = spr_careful

    # ------------------------------------------------------------------
    def decide(
        self,
        equity: EquityResult,
        spot: Spot,
        last_action: BluffEstimate | None = None,
        source: str = "engine",
        fold_equity: float | None = None,
        position: str | None = None,
        texture: BoardTexture | None = None,
        street: str | None = None,
        limpers: int = 0,
    ) -> Advice:
        position = normalize_position(position)
        in_position = is_in_position(position)
        street = street or spot.street
        texture = texture or board_texture(None)
        spr = spot.spr

        fold_eq = (
            fold_equity
            if fold_equity is not None
            else fold_equity_estimate(spot.num_opponents, last_action)
        )

        if spr < self.spr_push or spot.to_call >= spot.my_stack:
            mode = "push"
        elif spr > self.spr_careful:
            mode = "careful"
        else:
            mode = "normal"

        bet_size = plan_size(
            spot,
            street=street,
            texture=texture,
            position=position,
            limpers=limpers,
        )
        if mode == "careful" and bet_size.kind in {"bet", "raise"}:
            capped = min(bet_size.amount, spot.pot * 0.66)
            if capped > spot.to_call and capped < bet_size.amount:
                bet_size = replace(
                    bet_size,
                    amount=round(capped, 2),
                    bb=capped / (spot.big_blind or 1.0),
                    pot_fraction=capped / spot.pot if spot.pot > 0 else 0.0,
                    reason=f"{bet_size.reason}, ограничено 66% (SPR {spr:.0f})",
                    all_in=False,
                )

        sizes = {round(bet_size.amount, 2)}
        # In push mode the only legal aggressive sizes are stack and stack.
        if mode == "push":
            sizes = {round(spot.my_stack, 2)}
        options = evaluate_actions(
            equity.equity,
            spot,
            fold_equity=fold_eq,
            sizes=sorted(sizes),
        )
        by_action = {option.action: option for option in options}
        call_option = by_action.get("call")
        raise_options = [option for option in options if option.action == "raise"]
        best_raise = max(raise_options, key=lambda o: o.ev, default=None)
        call_ev = call_option.ev if call_option else 0.0
        raise_ev = best_raise.ev if best_raise else float("-inf")
        required = spot.pot_odds
        pot = max(spot.pot, 1e-9)

        raise_margin = (
            RAISE_MARGIN_IP if in_position else RAISE_MARGIN_OOP
        ) * pot
        call_margin = (
            CALL_MARGIN_IP if in_position else CALL_MARGIN_OOP
        ) * pot
        if mode == "careful":
            raise_margin += RAISE_MARGIN_CAREFUL * pot

        jam_clear = (
            mode == "push"
            and equity.equity >= required + PUSH_EQUITY_CUSHION
            and best_raise is not None
            and raise_ev > 0
        )

        if mode == "push" and not jam_clear:
            # Short stack: no small raises.  Call only if it is clearly +EV;
            # with nothing to call, checking is free and never -EV.
            if spot.to_call > 0 and call_ev > call_margin:
                action, option = "call", call_option  # type: ignore[assignment]
            elif spot.to_call <= 0:
                if best_raise is not None and raise_ev > 0:
                    action, option = "raise", best_raise
                else:
                    action, option = "check", ActionEV("fold", 0.0)
            else:
                action, option = "fold", by_action["fold"]
        elif spot.to_call <= 0:
            if best_raise is not None and raise_ev > 0:
                action, option = "raise", best_raise
            else:
                action, option = "check", ActionEV("fold", 0.0)
        elif jam_clear:
            action, option = "raise", best_raise  # type: ignore[assignment]
        elif call_ev <= call_margin and (best_raise is None or raise_ev <= 0):
            action, option = "fold", by_action["fold"]
        elif best_raise is not None and raise_ev > call_ev + raise_margin:
            action, option = "raise", best_raise
        elif call_option is not None and call_ev > call_margin:
            action, option = "call", call_option
        else:
            action, option = "fold", by_action["fold"]

        size = option.raise_to if action == "raise" else None
        multiplier = None
        sizing_reason = ""
        if action == "raise" and size is not None:
            multiplier = size / spot.to_call if spot.to_call > 0 else None
            headline = f"РЕЙЗ {format_chips(size)}"
            sizing_reason = bet_size.reason
        else:
            headline = ACTION_WORDS[action]
            if action == "call":
                sizing_reason = f"уравнять {format_chips(spot.to_call)}"
            elif action == "fold":
                sizing_reason = "сбросить"
            else:
                sizing_reason = "чек"

        # Confidence: margin over the runner-up, discounted by sampling noise.
        ordered = [o for o in options if o.action != "fold"]
        ordered.sort(key=lambda o: o.ev, reverse=True)
        margin = 0.0
        if len(ordered) >= 2:
            margin = ordered[0].ev - ordered[1].ev
        margin_term = min(0.4, max(0.0, margin / pot))
        noise_term = min(0.25, 2.0 * equity.ci95)
        confidence = 0.55 + margin_term - noise_term
        if in_position:
            confidence += 0.03
        if mode == "push":
            confidence += 0.02
        elif mode == "careful":
            confidence -= 0.04
        confidence = max(0.05, min(0.97, confidence))

        call_text = f"{call_ev:+.1f}" if call_option is not None else "—"
        raise_text = f"{raise_ev:+.1f}" if best_raise is not None else "—"
        position_text = position or "позиция ?"
        mode_text = {
            "push": "пуш/фолд",
            "careful": "осторожно",
            "normal": "стандарт",
        }[mode]
        reason = (
            f"Эквити {equity.equity:.1%} против {spot.num_opponents} "
            f"({position_text}, SPR {spr:.1f}, {mode_text}). "
            f"Нужно {required:.1%}. EV: call {call_text} / raise {raise_text} / "
            f"fold 0. Fold equity {fold_eq:.0%}. Борд {texture.label}."
        )

        return Advice(
            action=action,
            size=size,
            multiplier=multiplier,
            confidence=confidence,
            ev=option.ev,
            equity=equity.equity,
            pot_odds=required,
            fold_equity=fold_eq,
            alternatives=tuple(options),
            headline=headline,
            reason=reason,
            source=source,
            size_bb=(size / (spot.big_blind or 1.0)) if size is not None else None,
            size_fraction=(size / spot.pot) if (size is not None and spot.pot > 0) else None,
            sizing_reason=sizing_reason,
            position=position,
            spr=spr,
            texture_label=texture.label,
            mode=mode,
            big_blind=spot.big_blind or 1.0,
            pot=spot.pot,
        )


def merge_llm_advice(
    engine_advice: Advice,
    llm_action: str | None,
    llm_size: float | None = None,
    llm_reason: str | None = None,
    reference: float = 1.0,
    reference_kind: str = "bet",
) -> Advice:
    """Constrain a Vision-LLM answer to the engine's legal action set.

    The LLM may pick a *different* action than the EV engine (it sees texture
    the simulation does not), but it cannot invent one: the word is normalised,
    the size is clamped to the legal raise window, and the engine's EV table is
    attached.  Invalid output is silently ignored, so the HUD never shows
    garbage.  ``reference`` is the amount hero faces (``to_call``).
    """
    if not llm_action:
        return engine_advice
    try:
        action = normalize_action_word(llm_action)
    except ValueError:
        return engine_advice
    if action == "check" and engine_advice.action not in {"check", "call"}:
        return engine_advice

    size: float | None = None
    multiplier: float | None = None
    sizing_reason = engine_advice.sizing_reason
    if action == "raise":
        raise_options = [
            option for option in engine_advice.alternatives if option.action == "raise"
        ]
        if not raise_options:
            return engine_advice
        legal = sorted(option.raise_to for option in raise_options if option.raise_to)
        chosen = (
            llm_size
            if llm_size is not None
            else max(raise_options, key=lambda o: o.ev).raise_to
        )
        if chosen is None:
            return engine_advice
        size = float(min(max(float(chosen), legal[0]), legal[-1]))
        multiplier = size / reference if reference > 0 else None
        headline = f"РЕЙЗ {format_chips(size)}"
        sizing_reason = f"LLM: {format_chips(size)}"
    else:
        headline = ACTION_WORDS[action]

    return Advice(
        action=action,
        size=size,
        multiplier=multiplier,
        confidence=max(0.05, min(0.97, engine_advice.confidence * 0.9 + 0.05)),
        ev=engine_advice.ev,
        equity=engine_advice.equity,
        pot_odds=engine_advice.pot_odds,
        fold_equity=engine_advice.fold_equity,
        alternatives=engine_advice.alternatives,
        headline=headline,
        reason=llm_reason or engine_advice.reason,
        source="llm+engine",
        size_bb=(
            size / engine_advice.big_blind
            if size is not None and engine_advice.big_blind
            else None
        ),
        size_fraction=(
            size / engine_advice.pot
            if size is not None and engine_advice.pot > 0
            else None
        ),
        sizing_reason=sizing_reason,
        position=engine_advice.position,
        spr=engine_advice.spr,
        texture_label=engine_advice.texture_label,
        mode=engine_advice.mode,
        big_blind=engine_advice.big_blind,
        pot=engine_advice.pot,
    )
