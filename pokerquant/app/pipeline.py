"""Capture -> Vision -> equity/EV -> HUD pipeline.

The pipeline is deliberately synchronous and pure: give it a ``TableState``
(from Vision or from the mock) and it returns a fully computed
:class:`HudSnapshot`.  Threading lives in the runners, so the math is trivially
testable without a GUI or a table.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

from ..engine.advisor import Advice, DecisionEngine, merge_llm_advice
from ..engine.equity import EquityResult, calculate_equity
from ..engine.ev import Spot
from ..engine.ranges import DEFAULT_VILLAIN_POSITION, normalize_position
from ..engine.texture import BoardTexture, board_texture
from ..engine.timing import (
    ActionRecord,
    BluffEstimate,
    TimingAnalyzer,
    bluff_probability,
    normalize_action,
)
from ..vision.capture import CapturedFrame, ScreenCapturer
from ..vision.llm_client import VisionError, VisionLLM
from ..vision.schema import TableState
from ..vision.vision_parser import hero_position_from_state, villain_position_from_state
from .hand_state import HandStateMachine
from .model import HudSnapshot


class PipelineError(RuntimeError):
    pass


@dataclass
class PipelineSettings:
    iterations: int = 250_000
    default_opponents: int = 1
    use_llm_advice: bool = False
    seed: int | None = 7
    min_confidence: float = 0.20
    # V2: range-based equity and positional decisions.
    use_ranges: bool = True
    position: str | None = None  # manual override from the HUD dropdown
    villain_position: str | None = None  # manual override, else Vision


class TimingTracker:
    """Derives decision times from consecutive Vision snapshots.

    Vision usually cannot see the table clock.  We therefore start a stopwatch
    when a seat becomes ``is_to_act`` and stop it when its action changes.  The
    resulting seconds feed :func:`bluff_probability` exactly like a timing tell
    scraped from a hand history.
    """

    def __init__(self) -> None:
        self._last_action: dict[int, tuple[str, float]] = {}
        self._turn_start: dict[int, float] = {}
        self.records: list[ActionRecord] = []

    def update(self, state: TableState) -> list[ActionRecord]:
        now = state.captured_at
        new_records: list[ActionRecord] = []
        for player in state.players:
            if player.is_to_act:
                self._turn_start.setdefault(player.seat, now)
            key = (normalize_action(player.action), round(player.bet, 2))
            previous = self._last_action.get(player.seat)
            if previous != key:
                think = player.think_time
                if think is None and not player.is_hero:
                    started = self._turn_start.get(player.seat)
                    if started is not None:
                        think = max(0.2, now - started)
                record = ActionRecord(
                    seat=player.seat,
                    name=player.name,
                    action=normalize_action(player.action),
                    amount=player.bet,
                    think_time=think,
                    pot=state.pot,
                    to_call=state.to_call,
                    timestamp=now,
                )
                new_records.append(record)
                self.records.append(record)
                self._last_action[player.seat] = key
                self._turn_start.pop(player.seat, None)
        return new_records


class PokerPipeline:
    def __init__(
        self,
        settings: PipelineSettings | None = None,
        vision: VisionLLM | None = None,
        capturer: ScreenCapturer | None = None,
        engine: DecisionEngine | None = None,
    ) -> None:
        self.settings = settings or PipelineSettings()
        self.vision = vision
        self.capturer = capturer or ScreenCapturer()
        self.engine = engine or DecisionEngine()
        self.timing = TimingAnalyzer()
        self.tracker = TimingTracker()
        self.hand_state = HandStateMachine()

    # ------------------------------------------------------------------
    def set_position(self, position: str | None) -> None:
        """Manual seat override from the HUD dropdown."""
        self.settings.position = normalize_position(position)

    def set_opponent_range(self, position: str | None) -> None:
        self.settings.villain_position = normalize_position(position)

    def scan(self) -> HudSnapshot:
        """Grab the screen, ask Vision, compute. Real-mode entry point."""
        if self.vision is None:
            raise PipelineError("vision client is not configured")
        frame = self.capturer.grab()
        return self.process_frame(frame)

    def process_frame(self, frame: CapturedFrame) -> HudSnapshot:
        if self.vision is None:
            raise PipelineError("vision client is not configured")
        state = self.vision.analyze(frame)
        if state.captured_at < frame.captured_at:
            state = dataclasses.replace(state, captured_at=frame.captured_at)
        return self.process_state(state)

    # ------------------------------------------------------------------
    def process_state(self, state: TableState) -> HudSnapshot:
        if not state.table_found:
            raise PipelineError("Vision did not find a poker table")
        if len(state.hero_cards) != 2:
            raise PipelineError("Vision could not read both hole cards")
        if state.confidence < self.settings.min_confidence:
            raise PipelineError(
                f"Vision confidence too low ({state.confidence:.0%})"
            )

        # The Vision street label is advisory.  A monotonic, board-derived
        # street keeps ranges, texture, sizing and EV on the same page even
        # when one frame is misread or a board card flickers.
        hand = self.hand_state.observe(state)
        if state.street != hand.label:
            state = dataclasses.replace(state, street=hand.label)

        started = time.perf_counter()
        new_records = self.tracker.update(state)
        self.timing.observe(new_records)

        opponents = (
            len(state.live_opponents) if state.players else self.settings.default_opponents
        )
        opponents = max(1, min(opponents, 9))

        pot = state.pot
        if pot <= 0:
            pot = sum(p.bet for p in state.players) or max(state.to_call * 3, state.big_blind)
        to_call = min(state.to_call, max(state.hero_stack, state.to_call))
        stack = max(state.hero_stack, to_call, state.big_blind)
        spot = Spot(
            pot=max(pot, to_call),
            to_call=to_call,
            my_stack=stack,
            num_opponents=opponents,
            big_blind=state.big_blind,
            street=state.street,
        )

        hero_position = self.settings.position or hero_position_from_state(state)
        villain_position = (
            self.settings.villain_position or villain_position_from_state(state)
        )
        opponent_range = None
        if self.settings.use_ranges:
            opponent_range = villain_position or DEFAULT_VILLAIN_POSITION

        equity = calculate_equity(
            state.hero_cards,
            state.board,
            opponents,
            iterations=self.settings.iterations,
            seed=self.settings.seed,
            opponent_range=opponent_range,
        )

        last_bluff = self._last_bluff(state, pot)
        texture = board_texture(state.board)
        advice = self.engine.decide(
            equity,
            spot,
            last_bluff,
            position=hero_position,
            texture=texture,
            street=state.street,
            limpers=state.limpers,
        )

        source = "vision" if state.raw.get("mock") is not True else "mock"
        if self.settings.use_llm_advice and self.vision is not None:
            advice = self._llm_advice(advice, equity, spot, last_bluff)

        profiles = tuple(
            self.timing.profile(player.seat, player.name)
            for player in state.players
            if not player.is_hero
        )
        elapsed = time.perf_counter() - started
        status = (
            f"{elapsed:.2f}s · n={equity.iterations:,} · {equity.backend} · "
            f"{equity.range_label}"
        )
        return HudSnapshot(
            state=state,
            equity=equity,
            advice=advice,
            profiles=profiles,
            last_bluff=last_bluff,
            source=source,
            status=status,
            texture=texture,
            hero_position=hero_position,
            hand_id=hand.hand_id,
            hero_folded=hand.hero_folded,
        )

    # ------------------------------------------------------------------
    def _last_bluff(self, state: TableState, pot: float) -> BluffEstimate | None:
        aggressor = state.last_aggressor
        if aggressor is None:
            return None
        pot_before = max(pot - aggressor.bet, state.big_blind)
        think = aggressor.think_time
        if think is None:
            for record in reversed(self.tracker.records):
                if record.seat == aggressor.seat:
                    think = record.think_time
                    break
        return bluff_probability(
            aggressor.action,
            think,
            bet_to_pot=aggressor.bet / pot_before if pot_before > 0 else 0.0,
        )

    def _llm_advice(
        self,
        advice: Advice,
        equity: EquityResult,
        spot: Spot,
        last_bluff: BluffEstimate | None,
    ) -> Advice:
        assert self.vision is not None
        context = {
            "street": spot.street,
            "equity": round(equity.equity, 4),
            "equity_ci95": round(equity.ci95, 4),
            "opponents": spot.num_opponents,
            "pot": spot.pot,
            "to_call": spot.to_call,
            "stack": spot.my_stack,
            "pot_odds": round(spot.pot_odds, 4),
            "fold_equity": round(advice.fold_equity, 4),
            "options": [
                {"action": option.action, "raise_to": option.raise_to, "ev": round(option.ev, 3)}
                for option in advice.alternatives
            ],
            "legal_raise_to": sorted(
                option.raise_to for option in advice.alternatives if option.raise_to
            ),
            "engine_choice": advice.action,
            "position": advice.position,
            "spr": round(advice.spr, 2) if advice.spr is not None else None,
            "board_texture": advice.texture_label,
            "opponent_range": equity.range_label,
            "bet_sizing": advice.sizing_reason,
            "last_action_bluff_probability": (
                round(last_bluff.bluff_probability, 3) if last_bluff else None
            ),
        }
        try:
            reply = self.vision.advise(context)
        except VisionError:
            return advice
        reference = spot.to_call if spot.to_call > 0 else spot.pot
        return merge_llm_advice(
            advice,
            llm_action=reply.get("action"),
            llm_size=reply.get("size"),
            llm_reason=reply.get("reason"),
            reference=reference,
            reference_kind="bet" if spot.to_call > 0 else "pot",
        )
