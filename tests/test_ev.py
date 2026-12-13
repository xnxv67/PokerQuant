"""EV math and decision logic."""

from __future__ import annotations

import pytest

from pokerquant.engine.advisor import (
    DecisionEngine,
    format_chips,
    merge_llm_advice,
    normalize_action_word,
)
from pokerquant.engine.equity import calculate_equity
from pokerquant.engine.ev import (
    Spot,
    ev_call,
    ev_raise,
    evaluate_actions,
    pot_odds,
)


def test_pot_odds():
    assert pot_odds(20, 80) == pytest.approx(0.2)
    assert pot_odds(0, 80) == 0.0


def test_ev_call_formula():
    # eq=0.5, pot=100, call=50 -> 0.5*100 - 0.5*50 = 25
    assert ev_call(0.5, 100, 50) == pytest.approx(25.0)
    # break-even point equals pot odds
    spot = Spot(pot=100, to_call=50, my_stack=200)
    assert ev_call(spot.pot_odds, spot.pot, spot.to_call) == pytest.approx(0.0)


def test_ev_raise_with_and_without_fold_equity():
    without = ev_raise(0.6, 100, 20, 60, fold_equity=0.0)
    with_fold = ev_raise(0.6, 100, 20, 60, fold_equity=0.4)
    assert with_fold > without
    # called branch: 0.6*(100+60-20) - 0.4*60 = 84 - 24 = 60
    assert without == pytest.approx(60.0)


def test_evaluate_actions_ordering_and_legality():
    spot = Spot(pot=100, to_call=20, my_stack=200, num_opponents=1)
    options = evaluate_actions(0.7, spot, fold_equity=0.3)
    assert options[0].ev == max(o.ev for o in options)
    for option in options:
        if option.action == "raise":
            assert spot.to_call < option.raise_to <= spot.my_stack
    assert any(o.action == "fold" for o in options)
    assert any(o.action == "call" for o in options)


def test_spot_validation():
    with pytest.raises(ValueError):
        Spot(pot=-1, to_call=0, my_stack=100)
    with pytest.raises(ValueError):
        Spot(pot=10, to_call=0, my_stack=100, num_opponents=0)


def test_normalize_action_word():
    assert normalize_action_word("RAISE x2.5") == "raise"
    assert normalize_action_word("рейз 2.5x") == "raise"
    assert normalize_action_word("CALL 4.0") == "call"
    assert normalize_action_word("ФОЛД") == "fold"
    assert normalize_action_word("check") == "check"
    with pytest.raises(ValueError):
        normalize_action_word("maybe")
    with pytest.raises(ValueError):
        normalize_action_word("already folded")


def test_engine_folds_obvious_air():
    equity = calculate_equity(["7d", "2s"], ["As", "Kd", "Qc"], 1, 80_000, seed=3)
    spot = Spot(pot=40, to_call=40, my_stack=160, num_opponents=1)
    advice = DecisionEngine().decide(equity, spot)
    assert advice.action == "fold"
    assert advice.headline == "ФОЛД"


def test_engine_raises_the_nuts():
    equity = calculate_equity(
        ["Ah", "Kh"], ["Qh", "Jh", "2c", "9h"], 1, 80_000, seed=3
    )
    spot = Spot(pot=58.5, to_call=18, my_stack=188, num_opponents=1)
    advice = DecisionEngine().decide(equity, spot)
    assert advice.action == "raise"
    assert advice.size is not None and advice.size > spot.to_call
    assert advice.headline == f"РЕЙЗ {format_chips(advice.size)}"
    # V2: absolute chips, not a multiplier; pot fraction kept as secondary info.
    assert "×" not in advice.headline
    assert advice.size_bb is not None
    assert advice.sizing_reason


def test_engine_checks_when_free_and_weak():
    equity = calculate_equity(["2c", "7d"], ["As", "Kd", "Qh", "9c", "4d"], 1, 40_000, seed=3)
    spot = Spot(pot=100, to_call=0, my_stack=200, num_opponents=1)
    advice = DecisionEngine().decide(equity, spot, fold_equity=0.0)
    assert advice.action == "check"
    assert advice.headline == "ЧЕК"


def test_llm_advice_cannot_invent_actions():
    equity = calculate_equity(["Ah", "Kh"], ["Qh", "Jh", "2c"], 2, 40_000, seed=3)
    spot = Spot(pot=100, to_call=20, my_stack=200, num_opponents=2)
    base = DecisionEngine().decide(equity, spot)
    assert merge_llm_advice(base, "already folded", reference=20) is base
    merged = merge_llm_advice(base, "CALL", reference=20)
    assert merged.action == "call"
    assert merged.headline == "КОЛЛ"
    huge = merge_llm_advice(base, "raise", llm_size=10_000, reference=20)
    if huge.action == "raise":
        legal = [o.raise_to for o in base.alternatives if o.raise_to]
        assert huge.size <= max(legal)
