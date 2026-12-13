"""Timing tells and bluff modelling."""

from __future__ import annotations

from pokerquant.engine.timing import (
    ActionRecord,
    TimingAnalyzer,
    bluff_probability,
    fold_equity_estimate,
    normalize_action,
)


def test_snap_raise_reads_value():
    estimate = bluff_probability("raise", 1.2, bet_to_pot=0.6)
    assert estimate.bluff_probability < 0.20
    assert estimate.label == "value-heavy"
    assert estimate.strength_probability > 0.80


def test_tank_call_reads_marginal_or_bluff():
    estimate = bluff_probability("call", 4.8, bet_to_pot=0.5)
    assert estimate.bluff_probability > 0.35
    assert estimate.bluff_probability < 0.75
    assert "tank" in estimate.reasoning


def test_tank_overbet_is_more_polarised_than_snap_overbet():
    tank = bluff_probability("raise", 5.0, bet_to_pot=2.0)
    snap = bluff_probability("raise", 0.6, bet_to_pot=2.0)
    assert tank.bluff_probability > snap.bluff_probability
    assert tank.bluff_probability > 0.45


def test_fold_and_check_have_no_bluff():
    assert bluff_probability("fold", 1.0).bluff_probability == 0.0
    assert bluff_probability("check", 1.0).bluff_probability == 0.0


def test_normalize_action():
    assert normalize_action("All-In") == "allin"
    assert normalize_action(" raises ") == "raise"
    assert normalize_action("3bet") == "3bet"


def test_timing_analyzer_profile():
    analyzer = TimingAnalyzer()
    analyzer.observe(
        [
            ActionRecord(2, "Nova", "raise", 6.0, think_time=1.2, pot=10),
            ActionRecord(2, "Nova", "bet", 18.0, think_time=5.2, pot=30),
            ActionRecord(2, "Nova", "fold", 0.0, think_time=0.4, pot=40),
            ActionRecord(3, "Grim", "call", 3.0, think_time=4.8, pot=10),
        ]
    )
    profile = analyzer.profile(2, "Nova")
    assert profile.samples == 3
    assert profile.average_think > 2.0
    assert profile.aggression_rate > 0.5
    assert profile.snap_rate > 0
    assert profile.tank_rate > 0


def test_infer_think_times_from_gaps():
    analyzer = TimingAnalyzer()
    analyzer.observe(
        [
            ActionRecord(2, "Nova", "raise", 3.0, timestamp=100.0),
            ActionRecord(3, "Grim", "call", 3.0, timestamp=104.8),
        ]
    )
    records = analyzer.infer_think_times()
    assert records[0].think_time is None
    assert records[1].think_time == 4.800000000000001 or abs(records[1].think_time - 4.8) < 1e-6


def test_fold_equity_grows_with_opponents():
    one = fold_equity_estimate(1)
    three = fold_equity_estimate(3)
    assert 0.0 < one < three < 1.0
    weak = bluff_probability("call", 4.8, 0.5)
    strong = bluff_probability("raise", 0.9, 0.6)
    assert fold_equity_estimate(2, weak) > fold_equity_estimate(2, strong)
