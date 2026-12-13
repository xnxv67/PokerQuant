"""PokerQuant live HUD.

    python run_hud.py                 # manual scans (СКАН) + auto every 4 s (АВТО)
    python run_hud.py --once          # one scan, keep the result on screen
    python run_hud.py --iterations 500000 --llm-advice

Config comes from environment / .env:

    POKER_VISION_API_KEY=sk-...        (or OPENAI_API_KEY)
    POKER_VISION_BASE_URL=https://api.openai.com/v1
    POKER_VISION_MODEL=gpt-4o          (any OpenAI-compatible vision model)
    POKER_ITERATIONS=250000
    POKER_MONITOR=1                    mss monitor index
    POKER_REGION=0 0 1920 1080         optional fixed table rectangle
    POKER_LLM_ADVICE=0                1 = let the LLM pick among EV options

The HUD never sends anything to the network unless you press СКАН/АВТО with a
configured key.  It is a study tool for tables you are allowed to analyse;
using it on real-money sites violates their terms.
"""

from __future__ import annotations

import argparse
import sys

from pokerquant.app.pipeline import PipelineSettings, PokerPipeline
from pokerquant.config import RuntimeConfig
from pokerquant.hud import theme
from pokerquant.hud.overlay import HudWindow
from pokerquant.vision.capture import ScreenCapturer
from pokerquant.vision.llm_client import VisionLLM


class ScanWorker:
    """QThread wrapper created lazily so --help needs no Qt import."""

    @staticmethod
    def build(pipeline: PokerPipeline):
        from PyQt6.QtCore import QThread, pyqtSignal

        class _Worker(QThread):
            snapshot_ready = pyqtSignal(object)
            failed = pyqtSignal(str)

            def run(self) -> None:  # noqa: D401 - Qt entry point
                try:
                    self.snapshot_ready.emit(self.pipeline.scan())
                except Exception as exc:  # noqa: BLE001 - show in HUD
                    self.failed.emit(f"{type(exc).__name__}: {exc}")

        worker = _Worker()
        worker.pipeline = pipeline
        return worker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PokerQuant live HUD")
    parser.add_argument("--iterations", type=int, default=0)
    parser.add_argument("--llm-advice", action="store_true")
    parser.add_argument("--once", action="store_true", help="single scan on start")
    parser.add_argument("--no-auto", action="store_true", help="disable auto timer")
    args = parser.parse_args(argv)

    runtime = RuntimeConfig.from_env()
    settings = PipelineSettings(
        iterations=args.iterations or runtime.iterations,
        use_llm_advice=args.llm_advice or runtime.use_llm_advice,
    )
    vision = VisionLLM(runtime.vision)
    capturer = ScreenCapturer(runtime.capture)
    pipeline = PokerPipeline(settings=settings, vision=vision, capturer=capturer)

    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    window = HudWindow()
    window.show()

    state = {"worker": None}

    def scan() -> None:
        if state["worker"] is not None:
            return
        if not vision.available:
            window.show_message(
                "НЕТ API КЛЮЧА",
                "Задайте POKER_VISION_API_KEY или OPENAI_API_KEY в .env",
                theme.RED,
            )
            return
        window.set_busy(True)
        window.set_status("сканирование экрана…")
        worker = ScanWorker.build(pipeline)
        state["worker"] = worker

        def on_snapshot(snapshot) -> None:
            window.apply_snapshot(snapshot)
            window.set_busy(False)
            state["worker"] = None

        def on_failed(message: str) -> None:
            window.show_message("ОШИБКА VISION", message, theme.RED)
            window.set_busy(False)
            state["worker"] = None

        worker.snapshot_ready.connect(on_snapshot)
        worker.failed.connect(on_failed)
        worker.finished.connect(lambda: setattr(worker, "_done", True))
        worker.start()

    timer = QTimer(window)
    timer.setInterval(int(runtime.auto_interval * 1000))
    timer.timeout.connect(scan)

    def on_auto(enabled: bool) -> None:
        if enabled and not vision.available:
            window.show_message(
                "НЕТ API КЛЮЧА",
                "Задайте POKER_VISION_API_KEY или OPENAI_API_KEY в .env",
                theme.RED,
            )
            window._auto_button.setChecked(False)
            return
        if enabled:
            timer.start()
            scan()
        else:
            timer.stop()

    window.scan_requested.connect(scan)
    window.auto_toggled.connect(on_auto)
    window.close_requested.connect(app.quit)

    window.set_status(
        f"модель {runtime.vision.model} · {settings.iterations:,} симуляций · "
        f"монитор {runtime.capture.monitor}"
    )
    if args.once:
        QTimer.singleShot(300, scan)
    if not args.no_auto and not args.once:
        window._auto_button.setChecked(True)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
