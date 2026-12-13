"""V2 features: preflop ranges, range equity, texture, sizing, SPR, position."""

from __future__ import annotations

import numpy as np
import pytest

from pokerquant.engine.advisor import DecisionEngine
from pokerquant.engine.cards import parse_card
from pokerquant.engine.equity import EquityResult, calculate_equity
from pokerquant.engine.ev import Spot
from pokerquant.engine.ranges import (
    POSITIONS,
    PREFLOP_RANGES,
    get_range,
    is_in_position,
    normalize_position,
    parse_range,
    range_combos,
    range_labels,
)
from pokerquant.engine.sizing import plan
from pokerquant.engine.texture import board_texture
from pokerquant.vision.schema import parse_table_state
from pokerquant.vision.vision_parser import (
    hero_position_from_state,
    infer_position,
    villain_position_from_state,
)

# ----------------------------------------------------------------- ranges


def test_utg_chart_is_exact_and_compact():
    labels = range_labels(PREFLOP_RANGES["UTG"])
    assert labels == (
        "AA", "KK", "QQ", "JJ", "TT", "99", "88", "77",
        "AKs", "AQs", "AJs", "KQs", "AKo", "AQo",
    )
    assert len(get_range("UTG").combos()) == 88


def test_every_seat_has_a_sane_chart():
    sizes = {}
    for seat in POSITIONS:
        chart = get_range(seat)
        assert chart.combo_count == len(chart.combos())
        assert 0.03 <= chart.percent <= 0.45
        sizes[seat] = chart.combo_count
    # Button opens wider than UTG; the big blind defends widest.
    assert sizes["UTG"] < sizes["CO"] < sizes["BTN"]
    assert sizes["BB"] == max(sizes.values())


def test_parser_supports_ranges_plus_and_singles():
    assert range_labels("AA-77")[0] == "AA" and range_labels("AA-77")[-1] == "77"
    assert range_labels("AKs-AJs") == ("AKs", "AQs", "AJs")
    assert range_labels("A2s+")[-1] == "AKs"
    assert len(range_labels("A2s+")) == 12
    assert range_labels("TT+") == ("TT", "JJ", "QQ", "KK", "AA")
    assert range_labels("AA,AKs,AQo") == ("AA", "AKs", "AQo")
    with pytest.raises(ValueError):
        parse_range("AK")  # suitedness required for non-pairs
    with pytest.raises(ValueError):
        parse_range("AKs-AQo")  # mixed suitedness


def test_combo_counts_and_dead_cards():
    assert len(range_combos("AA")) == 6
    assert len(range_combos("AKs")) == 4
    assert len(range_combos("AKo")) == 12
    alive = range_combos("AA", dead=["Ah", "Ad"])
    assert len(alive) == 1  # only AcAs survives two dead aces


def test_positions_normalize():
    assert normalize_position("btn") == "BTN"
    assert normalize_position("Button") == "BTN"
    assert normalize_position("UTG+1") == "MP"
    assert normalize_position("nonsense") is None
    assert is_in_position("CO") and is_in_position("BTN")
    assert not is_in_position("SB") and not is_in_position("BB")


# ------------------------------------------------------------ range equity


def test_range_equity_is_tighter_than_random():
    vs_random = calculate_equity(["Ah", "Kh"], [], 1, 60_000, seed=11)
    vs_utg = calculate_equity(
        ["Ah", "Kh"], [], 1, 60_000, seed=11, opponent_range="UTG"
    )
    assert vs_utg.equity < vs_random.equity
    assert vs_utg.range_label.startswith("UTG")
    assert vs_utg.is_ranged and not vs_random.is_ranged


def test_range_equity_is_deterministic_and_pairwise_exact():
    a = calculate_equity(["Ah", "Kh"], [], 1, 40_000, seed=3, opponent_range="BTN")
    b = calculate_equity(["Ah", "Kh"], [], 1, 40_000, seed=3, opponent_range="BTN")
    assert a.equity == b.equity
    # Heads-up the share formula equals (wins + ties/2) / total.
    assert a.equity == pytest.approx(a.equity_pairwise, abs=1e-12)


def test_range_equity_matches_exact_enumeration():
    # Hero KhKd vs the six AA combos, every possible board: exact = 0.1805395.
    exact = 0.1805395
    result = calculate_equity(
        ["Kh", "Kd"], [], 1, 200_000, seed=2, opponent_range="AA"
    )
    assert result.equity == pytest.approx(exact, abs=0.006)


def test_custom_range_text_and_list():
    text = calculate_equity(
        ["Ah", "Kh"], [], 1, 30_000, seed=1, opponent_range="QQ+,AKs"
    )
    assert "QQ" in text.range_label
    listed = calculate_equity(
        ["Ah", "Kh"], [], 1, 30_000, seed=1, opponent_range=["AA", "KK"]
    )
    assert listed.equity < text.equity


def test_range_is_conditioned_on_the_board():
    # Two aces on the board leave exactly AhAs in the "AA" range, which makes
    # quads: hero cannot win, but the sampler must terminate legally.
    result = calculate_equity(
        ["Kh", "Kd"], ["Ac", "Ad", "2c"], 1, 40_000, seed=5, opponent_range="AA"
    )
    assert result.equity == pytest.approx(0.0)
    assert result.iterations == 40_000
    assert result.range_label.startswith("AA")


# ---------------------------------------------------------------- texture


def test_texture_dry_wet_paired():
    dry = board_texture(["2c", "7d", "Js"])
    wet = board_texture(["9h", "8h", "7h"])
    assert dry.is_dry and dry.label == "сухой"
    assert wet.is_wet and wet.label == "мокрый"
    assert wet.flush_draw and wet.straight_draw
    assert wet.size_fraction > dry.size_fraction
    paired = board_texture(["Kc", "Kd", "7s"])
    assert paired.paired
    assert board_texture([]).label == "префлоп"


# ----------------------------------------------------------------- sizing


def _spot(**kwargs) -> Spot:
    base = dict(pot=1.5, to_call=1.0, my_stack=100.0, big_blind=1.0, street="preflop")
    base.update(kwargs)
    return Spot(**base)


def test_preflop_open_size_depends_on_position():
    spot = _spot()
    ip = plan(spot, street="preflop", texture=board_texture(None), position="BTN")
    oop = plan(spot, street="preflop", texture=board_texture(None), position="BB")
    assert ip.amount == pytest.approx(2.5)
    assert oop.amount == pytest.approx(3.0)
    assert ip.kind == "open"


def test_preflop_limpers_add_a_big_blind_each():
    one = plan(
        _spot(), street="preflop", texture=board_texture(None), position="CO", limpers=1
    )
    three = plan(
        _spot(), street="preflop", texture=board_texture(None), position="CO", limpers=3
    )
    assert one.amount == pytest.approx(5.0)  # 4 bb + 1
    assert three.amount == pytest.approx(7.0)  # 4 bb + 3


def test_postflop_size_follows_texture_and_returns_chips():
    spot = Spot(pot=10_000, to_call=0, my_stack=37_600, big_blind=200)
    dry = plan(
        spot, street="flop", texture=board_texture(["2c", "7d", "Js"]), position="BTN"
    )
    wet = plan(
        spot, street="flop", texture=board_texture(["9h", "8h", "7h"]), position="BTN"
    )
    assert dry.kind == "bet" and wet.kind == "bet"
    assert 0.50 <= dry.pot_fraction <= 0.75
    assert 0.75 <= wet.pot_fraction <= 1.00
    # Rounded to half a big blind and expressed in absolute chips.
    assert wet.amount % 100 == 0
    assert "банка" in wet.reason


def test_short_stack_plan_is_a_push():
    spot = Spot(pot=100, to_call=40, my_stack=250, big_blind=2)  # SPR 2.5
    size = plan(
        spot, street="turn", texture=board_texture(["9h", "8h", "7h"]), position="BB"
    )
    assert size.all_in and size.amount == pytest.approx(spot.my_stack)
    assert size.kind == "push"
    assert "SPR" in size.reason


# ------------------------------------------------------- SPR and position


def _equity(value: float, opponents: int = 1) -> EquityResult:
    return EquityResult(
        equity=value,
        win_rate=value,
        tie_rate=0.0,
        lose_rate=1.0 - value,
        iterations=100_000,
        elapsed=0.1,
        opponents=opponents,
        stderr=0.001,
        backend="test",
    )


def test_spr_below_three_jams():
    spot = Spot(pot=100, to_call=50, my_stack=250)  # SPR 2.5
    advice = DecisionEngine().decide(_equity(0.60), spot, fold_equity=0.0)
    assert advice.mode == "push"
    assert advice.action == "raise"
    assert advice.size == pytest.approx(spot.my_stack)
    assert advice.headline == "РЕЙЗ 250"


def test_spr_above_ten_caps_the_size_and_dampens_confidence():
    spot = Spot(pot=100, to_call=20, my_stack=2_000)  # SPR 20
    advice = DecisionEngine().decide(_equity(0.75), spot, fold_equity=0.0)
    assert advice.mode == "careful"
    assert advice.size is not None and advice.size <= spot.pot * 0.66 + 0.5


def test_in_position_calls_thinner_than_out_of_position():
    spot = Spot(pot=100, to_call=40, my_stack=300)  # SPR 3, pot odds 28.6 %
    marginal = _equity(0.30)  # EV(call) = +2 chips
    button = DecisionEngine().decide(
        marginal, spot, fold_equity=0.0, position="BTN"
    )
    blinds = DecisionEngine().decide(
        marginal, spot, fold_equity=0.0, position="BB"
    )
    assert button.action == "call"
    assert blinds.action == "fold"
    assert button.position == "BTN" and blinds.position == "BB"


def test_advice_reports_spr_position_and_texture():
    spot = Spot(pot=1_000, to_call=300, my_stack=4_000)
    advice = DecisionEngine().decide(
        _equity(0.55),
        spot,
        fold_equity=0.0,
        position="CO",
        texture=board_texture(["2c", "7d", "Js"]),
        street="flop",
    )
    assert advice.spr == pytest.approx(4.0)
    assert advice.position == "CO"
    assert advice.texture_label == "сухой"
    assert advice.size_fraction is not None


# --------------------------------------------------------- vision positions


def test_six_max_seat_layout():
    seats = [1, 2, 3, 4, 5, 6]
    # Dealer on 5: 6=SB, 1=BB, 2=UTG, 3=MP, 4=CO, 5=BTN.
    assert infer_position(seats, 5, 1) == "BB"
    assert infer_position(seats, 5, 2) == "UTG"
    assert infer_position(seats, 5, 6) == "SB"
    assert infer_position(seats, 5, 5) == "BTN"
    assert infer_position(seats, None, 1) is None


def test_payload_positions_are_parsed_and_inferred():
    explicit = parse_table_state(
        {
            "hero_cards": ["Ah", "Kh"],
            "hero_position": "co",
            "villain_position": "button",
            "dealer_seat": 5,
            "limpers": 2,
            "players": [
                {"seat": 1, "name": "Hero", "is_hero": True, "action": "none"},
                {"seat": 5, "name": "Villain", "action": "raise", "bet": 12},
            ],
            "confidence": 0.9,
        }
    )
    assert hero_position_from_state(explicit) == "CO"
    assert villain_position_from_state(explicit) == "BTN"
    assert explicit.limpers == 2

    inferred = parse_table_state(
        {
            "hero_cards": ["Ah", "Kh"],
            "dealer_seat": 5,
            "players": [
                {"seat": 1, "name": "Hero", "is_hero": True, "action": "none"},
                {"seat": 2, "name": "Nova", "action": "raise", "bet": 12},
                {"seat": 3, "name": "Grim", "action": "fold"},
                {"seat": 4, "name": "Lumen", "action": "fold"},
                {"seat": 5, "name": "Kite", "action": "call"},
                {"seat": 6, "name": "Rook", "action": "fold"},
            ],
            "confidence": 0.9,
        }
    )
    assert hero_position_from_state(inferred) == "BB"
    assert villain_position_from_state(inferred) == "UTG"


def test_hero_cards_are_removed_from_the_range_on_a_real_board():
    dead = ["Ah", "Kh", "Qh", "Jh", "2c"]
    combos = range_combos("AA-77", dead=dead)
    assert combos.shape[1] == 2
    dead_codes = {parse_card(card) for card in dead}
    assert all(int(c) not in dead_codes for c in combos.reshape(-1))
    assert combos.dtype == np.int8
