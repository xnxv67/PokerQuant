"""Screen capture via ``mss`` -> encoded image bytes for the Vision model.

No OpenCV, no template matching.  We grab the monitor (or a configured
rectangle), downscale to a token-sane width and hand the whole frame to the
LLM, exactly like a human would look at the table.
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass

import mss
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CaptureConfig:
    monitor: int = 1  # mss monitor index; 1 == primary
    region: tuple[int, int, int, int] | None = None  # left, top, width, height
    max_width: int = 1600
    jpeg_quality: int = 90
    image_format: str = "JPEG"  # JPEG keeps payloads small; PNG for crisp text

    def __post_init__(self) -> None:
        if self.image_format.upper() not in {"JPEG", "PNG"}:
            raise ValueError("image_format must be JPEG or PNG")


@dataclass(frozen=True)
class CapturedFrame:
    data: bytes
    mime: str
    width: int
    height: int
    captured_at: float

    def data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.mime};base64,{encoded}"

    def save(self, path: str) -> str:
        with open(path, "wb") as handle:
            handle.write(self.data)
        return path


class ScreenCapturer:
    def __init__(self, config: CaptureConfig | None = None) -> None:
        self.config = config or CaptureConfig()

    def _monitor(self, sct: mss.MSS) -> dict:
        if self.config.region is not None:
            left, top, width, height = self.config.region
            return {"left": left, "top": top, "width": width, "height": height}
        monitors = sct.monitors
        index = self.config.monitor
        if index >= len(monitors):
            index = 1 if len(monitors) > 1 else 0
        return monitors[index]

    def grab(self) -> CapturedFrame:
        with mss.MSS() as sct:
            monitor = self._monitor(sct)
            shot = sct.grab(monitor)
            raw = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(
                shot.height, shot.width, 4
            )
        # mss returns BGRA; drop alpha and swap to RGB without a per-pixel loop.
        rgb = raw[:, :, [2, 1, 0]]
        image = Image.fromarray(rgb, mode="RGB")

        max_width = self.config.max_width
        if image.width > max_width:
            ratio = max_width / image.width
            image = image.resize(
                (max_width, max(1, int(image.height * ratio))),
                Image.Resampling.LANCZOS,
            )

        buffer = io.BytesIO()
        fmt = self.config.image_format.upper()
        if fmt == "JPEG":
            image.save(buffer, format="JPEG", quality=self.config.jpeg_quality, optimize=True)
            mime = "image/jpeg"
        else:
            image.save(buffer, format="PNG", optimize=True)
            mime = "image/png"

        return CapturedFrame(
            data=buffer.getvalue(),
            mime=mime,
            width=image.width,
            height=image.height,
            captured_at=time.time(),
        )


def grab_region(left: int, top: int, width: int, height: int, **kwargs) -> CapturedFrame:
    """Convenience helper for a fixed table rectangle."""
    return ScreenCapturer(
        CaptureConfig(region=(left, top, width, height), **kwargs)
    ).grab()
