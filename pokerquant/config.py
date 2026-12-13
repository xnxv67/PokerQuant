"""Runtime configuration from environment / .env.

Everything is optional: without an API key the HUD still runs in mock mode and
the whole math stack is fully functional.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .vision.capture import CaptureConfig
from .vision.llm_client import VisionConfig


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader (no python-dotenv dependency)."""
    file = Path(path)
    if not file.is_file():
        return
    for line in file.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass
class RuntimeConfig:
    iterations: int = 250_000
    use_llm_advice: bool = False
    auto_interval: float = 4.0
    vision: VisionConfig = field(default_factory=VisionConfig.from_env)
    capture: CaptureConfig = field(default_factory=CaptureConfig)

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        load_dotenv()
        iterations = int(os.getenv("POKER_ITERATIONS", "250000"))
        auto_interval = float(os.getenv("POKER_AUTO_INTERVAL", "4.0"))
        max_width = int(os.getenv("POKER_CAPTURE_WIDTH", "1600"))
        monitor = int(os.getenv("POKER_MONITOR", "1"))
        region = os.getenv("POKER_REGION", "").strip()
        region_tuple = None
        if region:
            parts = [p.strip() for p in region.replace(",", " ").split()]
            if len(parts) == 4:
                region_tuple = tuple(int(float(p)) for p in parts)  # type: ignore[assignment]
        return cls(
            iterations=max(1000, iterations),
            use_llm_advice=os.getenv("POKER_LLM_ADVICE", "0") == "1",
            auto_interval=max(1.0, auto_interval),
            vision=VisionConfig.from_env(),
            capture=CaptureConfig(
                monitor=monitor,
                region=region_tuple,
                max_width=max(640, max_width),
            ),
        )
