"""Data model passed from the engine thread to the HUD."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..engine.advisor import Advice
from ..engine.equity import EquityResult
from ..engine.texture import BoardTexture, board_texture
from ..engine.timing import BluffEstimate, TimingProfile
from ..vision.schema import TableState


@dataclass(frozen=True)
class HudSnapshot:
    state: TableState
    equity: EquityResult
    advice: Advice
    profiles: tuple[TimingProfile, ...] = ()
    last_bluff: BluffEstimate | None = None
    source: str = "mock"
    status: str = ""
    created_at: float = field(default_factory=time.time)
    texture: BoardTexture | None = None
    hero_position: str | None = None
    hand_id: int = 0
    hero_folded: bool = False

    @property
    def board_texture(self) -> BoardTexture:
        return self.texture or board_texture(self.state.board)

    @property
    def hero_label(self) -> str:
        return " ".join(self.state.hero_cards) or "—"

    @property
    def board_label(self) -> str:
        return " ".join(self.state.board) or "—"

    def console_lines(self) -> list[str]:
        texture = self.board_texture
        position = self.advice.position or self.hero_position or "?"
        spr = self.advice.spr
        lines = [
            f"[{self.state.street:7s}] hero {self.hero_label} | board {self.board_label}",
            f"  pot {self.state.pot:g}  to_call {self.state.to_call:g}  "
            f"opponents {self.equity.opponents}  ({self.equity.backend})",
            f"  position {position}  SPR {spr:.1f}  board {texture.describe()} "
            f"(wet {texture.wetness:.2f})",
            f"  equity {self.equity.equity:.1%} vs {self.equity.range_label}  "
            f"(win {self.equity.win_rate:.1%}, tie {self.equity.tie_rate:.1%})  "
            f"±{self.equity.ci95:.1%}  n={self.equity.iterations:,} "
            f"in {self.equity.elapsed:.2f}s",
        ]
        if self.equity.hand_stats:
            stats = "  ".join(
                f"{name} {value:.0%}"
                for name, value in self.equity.hand_stats.items()
                if name
                in {"pair", "two_pair", "set_or_trips", "straight", "flush", "set"}
            )
            lines.append(f"  chances: {stats}")
        if self.last_bluff is not None:
            lines.append(
                f"  last action: {self.last_bluff.reasoning} -> "
                f"bluff {self.last_bluff.bluff_probability:.0%} "
                f"({self.last_bluff.label})"
            )
        lines.append(
            f"  ADVICE: {self.advice.display}  [conf {self.advice.confidence:.2f}, "
            f"EV {self.advice.ev:+.2f}, source {self.advice.source}]"
        )
        if self.advice.sizing_reason:
            lines.append(f"  size: {self.advice.sizing_reason}")
        lines.append(f"  {self.advice.reason}")
        return lines
