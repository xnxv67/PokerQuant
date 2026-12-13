"""Vision schema validation and mock pipeline end-to-end."""

from __future__ import annotations

from pokerquant.app.pipeline import PipelineError, PipelineSettings, PokerPipeline
from pokerquant.vision.mock_source import load_scenario
from pokerquant.vision.schema import extract_json, parse_table_state


def test_parse_table_state_normalizes_cards_and_numbers():
    payload = {
        "table_found": True,
        "street": "flop",
        "hero_cards": ["10h", "Kd"],
        "board": ["Qs", "Jh", "2c"],
        "pot": "$24.50",
        "to_call": "4",
        "hero_stack": 96,
        "big_blind": 1,
        "players": [
            {"seat": 1, "name": "Hero", "is_hero": True, "action": "none"},
            {"seat": 2, "name": "Nova", "action": "raise", "bet": 12, "think_time": 1.2},
        ],
        "confidence": 0.9,
    }
    state = parse_table_state(payload)
    assert state.hero_cards == ("Th", "Kd")
    assert state.board == ("Qs", "Jh", "2c")
    assert state.pot == 24.5
    assert state.num_opponents == 1
    assert state.last_aggressor is not None
    assert state.last_aggressor.name == "Nova"


def test_parse_drops_junk_and_degrades_gracefully():
    state = parse_table_state(
        {
            "street": "turn",
            "hero_cards": ["??", "Ah"],
            "board": ["2c"],
            "pot": "abc",
            "confidence": "0.3",
            "players": [],
        }
    )
    assert state.hero_cards == ("Ah",)
    assert state.board == ()
    assert state.street == "preflop"
    assert state.confidence <= 0.3


def test_extract_json_handles_fences_and_prose():
    reply = 'Sure!\n```json\n{"a": 1, "b": [1,2,3],}\n```'
    assert extract_json(reply) == {"a": 1, "b": [1, 2, 3]}


def test_mock_pipeline_produces_clear_advice():
    pipeline = PokerPipeline(PipelineSettings(iterations=20_000, seed=5))
    snapshots = [
        pipeline.process_state(step.state) for step in load_scenario("flush")
    ]
    assert len(snapshots) == 4
    for snapshot in snapshots:
        assert snapshot.advice.action in {"raise", "call", "fold", "check"}
        assert snapshot.advice.headline.split()[0] in {"РЕЙЗ", "КОЛЛ", "ФОЛД", "ЧЕК"}
        assert 0.0 <= snapshot.equity.equity <= 1.0
        assert snapshot.equity.iterations == 20_000

    turn = snapshots[2]
    assert turn.equity.equity > 0.95  # nut flush
    assert turn.advice.action == "raise"
    assert turn.last_bluff is not None
    assert turn.last_bluff.think_time == 5.2


def test_fold_scenario_folds_air():
    pipeline = PokerPipeline(PipelineSettings(iterations=20_000, seed=5))
    snapshot = pipeline.process_state(load_scenario("fold")[0].state)
    assert snapshot.equity.equity < 0.25
    assert snapshot.advice.action == "fold"


def test_pipeline_rejects_blind_state():
    pipeline = PokerPipeline(PipelineSettings(iterations=1000))
    state = load_scenario("flush")[0].state
    broken = type(state)(
        hero_cards=(),
        board=state.board,
        pot=state.pot,
        to_call=state.to_call,
        hero_stack=state.hero_stack,
        players=state.players,
        street=state.street,
    )
    try:
        pipeline.process_state(broken)
    except PipelineError:
        return
    raise AssertionError("pipeline accepted a state without hole cards")
