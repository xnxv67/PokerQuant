"""Hand State Machine: board-derived streets, folds and new deals."""

from __future__ import annotations

import dataclasses

from pokerquant.app.hand_state import HandStateMachine, Street
from pokerquant.app.pipeline import PipelineSettings, PokerPipeline
from pokerquant.vision.mock_source import load_scenario
from pokerquant.vision.schema import PlayerState, TableState

FLOP_BOARD = ("Qh", "Jh", "2c")
TURN_BOARD = ("Qh", "Jh", "2c", "9h")
RIVER_BOARD = ("Qh", "Jh", "2c", "9h", "4d")


def _state(
    cards: tuple[str, ...] = ("Ah", "Kh"),
    board: tuple[str, ...] = (),
    *,
    hero_action: str = "none",
    street: str = "preflop",
) -> TableState:
    return TableState(
        hero_cards=cards,
        board=board,
        pot=100.0,
        to_call=0.0,
        hero_stack=1_000.0,
        players=(
            PlayerState(seat=1, name="Hero", action=hero_action, is_hero=True),
            PlayerState(seat=2, name="Villain", action="none"),
        ),
        street=street,
        confidence=0.9,
    )


def test_board_size_drives_all_four_streets():
    machine = HandStateMachine()
    assert machine.observe(_state()).street == Street.PREFLOP
    assert machine.observe(_state(board=FLOP_BOARD)).street == Street.FLOP
    assert machine.observe(_state(board=TURN_BOARD)).street == Street.TURN
    assert machine.observe(_state(board=RIVER_BOARD)).street == Street.RIVER
    assert machine.current is not None
    assert machine.current.hand_id == 1
    assert not machine.current.new_hand


def test_street_never_regresses_within_a_hand():
    machine = HandStateMachine()
    machine.observe(_state(board=FLOP_BOARD))
    machine.observe(_state(board=TURN_BOARD))

    flicker = machine.observe(_state(board=FLOP_BOARD))
    assert flicker.street == Street.TURN
    assert flicker.hand_id == 1

    vanished = machine.observe(_state(board=()))
    assert vanished.street == Street.TURN
    assert vanished.hand_id == 1


def test_board_jump_lands_on_the_latest_street():
    machine = HandStateMachine()
    machine.observe(_state())
    jumped = machine.observe(_state(board=RIVER_BOARD))
    assert jumped.street == Street.RIVER
    assert jumped.hand_id == 1


def test_changed_hole_cards_start_a_new_hand():
    machine = HandStateMachine()
    machine.observe(_state(board=RIVER_BOARD))
    state = machine.observe(_state(cards=("7d", "2s")))
    assert state.hand_id == 2
    assert state.street == Street.PREFLOP
    assert state.new_hand
    assert not state.hero_folded


def test_fold_completes_the_hand_without_rewinding():
    machine = HandStateMachine()
    machine.observe(_state(board=FLOP_BOARD))
    folded = machine.observe(_state(board=FLOP_BOARD, hero_action="fold"))
    assert folded.hand_id == 1
    assert folded.street == Street.FLOP
    assert folded.hero_folded
    assert folded.complete

    # Repeated scans of the same folded table stay in the same hand.
    again = machine.observe(_state(board=FLOP_BOARD, hero_action="fold"))
    assert again.hand_id == 1
    assert again.hero_folded


def test_new_deal_after_fold_resets_even_with_the_same_cards():
    machine = HandStateMachine()
    machine.observe(_state(board=FLOP_BOARD))
    machine.observe(_state(board=FLOP_BOARD, hero_action="fold"))

    fresh = machine.observe(_state())  # same AhKh, hero has not acted yet
    assert fresh.hand_id == 2
    assert fresh.street == Street.PREFLOP
    assert not fresh.hero_folded


def test_cleared_board_after_fold_starts_a_new_hand():
    machine = HandStateMachine()
    machine.observe(_state(board=FLOP_BOARD))
    machine.observe(_state(board=FLOP_BOARD, hero_action="fold"))

    # The next deal was already folded by the hero before the scan arrived.
    fresh = machine.observe(_state(hero_action="fold"))
    assert fresh.hand_id == 2
    assert fresh.hero_folded


def test_first_observation_is_hand_one():
    state = HandStateMachine().observe(_state(board=TURN_BOARD))
    assert state.hand_id == 1
    assert state.new_hand
    assert state.label == "turn"


def test_reset_starts_a_new_session():
    machine = HandStateMachine()
    machine.observe(_state())
    machine.reset()
    assert machine.current is None
    assert machine.observe(_state(board=FLOP_BOARD)).hand_id == 1


def test_street_from_board_is_total():
    assert Street.from_board(()) == Street.PREFLOP
    assert Street.from_board(FLOP_BOARD) == Street.FLOP
    assert Street.from_board(TURN_BOARD) == Street.TURN
    assert Street.from_board(RIVER_BOARD) == Street.RIVER
    assert Street.from_board(RIVER_BOARD + ("7s",)) == Street.RIVER


# --------------------------------------------------------------- pipeline


def test_pipeline_tracks_street_and_hand_id_through_the_mock_hand():
    pipeline = PokerPipeline(PipelineSettings(iterations=2_000, seed=5))
    snapshots = [
        pipeline.process_state(step.state) for step in load_scenario("flush")
    ]
    assert [snapshot.state.street for snapshot in snapshots] == [
        "preflop",
        "flop",
        "turn",
        "river",
    ]
    assert {snapshot.hand_id for snapshot in snapshots} == {1}
    assert not any(snapshot.hero_folded for snapshot in snapshots)


def test_pipeline_overrides_a_wrong_vision_street_label():
    pipeline = PokerPipeline(PipelineSettings(iterations=2_000, seed=5))
    steps = load_scenario("flush")
    flop = steps[1].state

    wrong = pipeline.process_state(dataclasses.replace(flop, street="river"))
    assert wrong.state.street == "flop"
    assert wrong.hand_id == 1

    turn = steps[2].state
    bounced = pipeline.process_state(dataclasses.replace(turn, street="preflop"))
    assert bounced.state.street == "turn"
    assert bounced.hand_id == 1


def test_pipeline_reports_fold_and_the_next_deal():
    pipeline = PokerPipeline(PipelineSettings(iterations=2_000, seed=5))
    river = load_scenario("flush")[3].state
    pipeline.process_state(river)

    hero = river.hero
    assert hero is not None
    folded_players = tuple(
        dataclasses.replace(player, action="fold") if player.is_hero else player
        for player in river.players
    )
    folded = pipeline.process_state(
        dataclasses.replace(river, players=folded_players)
    )
    assert folded.hero_folded
    assert folded.hand_id == 1
    assert folded.state.street == "river"

    fresh_players = tuple(
        dataclasses.replace(player, action="none") if player.is_hero else player
        for player in river.players
    )
    fresh = pipeline.process_state(
        dataclasses.replace(
            river,
            hero_cards=("7d", "2s"),
            board=(),
            pot=300.0,
            street="preflop",
            players=fresh_players,
        )
    )
    assert fresh.hand_id == 2
    assert not fresh.hero_folded
    assert fresh.state.street == "preflop"
