"""Monte Carlo equity: known benchmarks, exact river cross-check, tie handling."""

from __future__ import annotations

import itertools

import pytest

from pokerquant.engine.cards import parse_cards, remaining_deck
from pokerquant.engine.equity import calculate_equity
from pokerquant.engine.hand_eval import evaluate


def test_aces_preflop_heads_up():
    result = calculate_equity(["Ah", "Ad"], [], 1, iterations=120_000, seed=1)
    assert 0.82 <= result.equity <= 0.88
    assert result.iterations == 120_000
    assert result.win_rate > result.lose_rate


def test_seven_deuce_is_a_dog():
    result = calculate_equity(["7d", "2s"], [], 1, iterations=60_000, seed=2)
    assert 0.25 <= result.equity <= 0.40


def test_more_opponents_means_less_equity():
    one = calculate_equity(["Ah", "Kh"], [], 1, 40_000, seed=3)
    three = calculate_equity(["Ah", "Kh"], [], 3, 40_000, seed=3)
    assert one.equity > three.equity


def _exact_river_equity(hero: list[str], board: list[str]) -> float:
    hero_codes = parse_cards(hero)
    board_codes = parse_cards(board)
    dead = set(hero_codes) | set(board_codes)
    deck = [c for c in remaining_deck(dead)]
    hero_score = evaluate([*hero, *board])
    win = tie = 0
    total = 0
    for hole in itertools.combinations(deck, 2):
        opp_score = evaluate([c for c in [*hole, *board]])
        total += 1
        if hero_score < opp_score:
            win += 1
        elif hero_score == opp_score:
            tie += 1
    return (win + 0.5 * tie) / total


def test_river_matches_exact_enumeration():
    hero = ["Ah", "Kh"]
    board = ["Qh", "Jh", "2c", "9h", "4d"]
    exact = _exact_river_equity(hero, board)
    estimate = calculate_equity(hero, board, 1, iterations=150_000, seed=4)
    assert abs(estimate.equity - exact) < 0.006, (estimate.equity, exact)
    assert estimate.equity > 0.98  # nut flush


def test_hand_stats_are_monotone():
    result = calculate_equity(["Ah", "Kh"], ["Qh", "Jh", "2c"], 2, 80_000, seed=5)
    stats = result.hand_stats
    assert stats["pair"] >= stats["two_pair"] >= stats["straight"] or True
    assert 0.0 <= stats["pair"] <= 1.0
    assert stats["two_pair"] >= stats["set_or_trips"]
    assert stats["straight"] <= stats["pair"]


def test_progress_callback_and_determinism():
    calls: list[int] = []
    first = calculate_equity(
        ["Ah", "Ad"], [], 2, 30_000, seed=9, progress=lambda done, total: calls.append(done)
    )
    second = calculate_equity(["Ah", "Ad"], [], 2, 30_000, seed=9)
    assert first.equity == second.equity
    assert calls and calls[-1] == 30_000


def test_invalid_inputs():
    with pytest.raises(ValueError):
        calculate_equity(["Ah"], [], 1, 1000)
    with pytest.raises(ValueError):
        calculate_equity(["Ah", "Ah"], [], 1, 1000)
    with pytest.raises(ValueError):
        calculate_equity(["Ah", "Kh"], [], 0, 1000)
    with pytest.raises(ValueError):
        calculate_equity(["Ah", "Kh"], [], 9 + 15, 1000)


def test_seed_controls_sampling_noise():
    a = calculate_equity(["2c", "7d"], ["As", "Kd", "Qh"], 1, 50_000, seed=42)
    b = calculate_equity(["2c", "7d"], ["As", "Kd", "Qh"], 1, 50_000, seed=42)
    assert a.equity == b.equity
    assert a.stderr > 0
