"""PokerQuant mock demo.

Runs a scripted hand through the *real* pipeline -- Vision payload -> timing
analysis -> Monte Carlo equity -> EV decision -> PyQt6 overlay -- with no API
key and no poker client.

    python run_mock.py                     # interactive HUD, flush scenario
    python run_mock.py --scenario fold     # 72o facing a pot-sized bet
    python run_mock.py --png out.png       # headless render of the last street
    python run_mock.py --console-only      # numbers only, no GUI
    python run_mock.py --iterations 1000000 --fast
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time

from pokerquant.app.pipeline import PipelineSettings, PokerPipeline
from pokerquant.hud.overlay import HudWindow
from pokerquant.hud import theme
from pokerquant.vision.mock_source import load_scenario

os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def compute_snapshots(scenario: str, iterations: int, version: int = 0):
    pipeline = PokerPipeline(
        PipelineSettings(iterations=iterations, seed=7 + version)
    )
    steps = load_scenario(scenario)
    out = []
    for step in steps:
        started = time.perf_counter()
        snapshot = pipeline.process_state(step.state)
        snapshot = dataclasses.replace(
            snapshot,
            status=f"mock · {step.caption} · {time.perf_counter() - started:.2f}s",
        )
        out.append((step, snapshot))
    return out


def run_console(scenario: str, iterations: int) -> int:
    print(f"PokerQuant mock: scenario={scenario} iterations={iterations:,}")
    for step, snapshot in compute_snapshots(scenario, iterations):
        print("\n" + step.caption)
        for line in snapshot.console_lines():
            print(line)
    return 0


def run_png(scenario: str, iterations: int, path: str, street: str | None) -> int:
    """Render the HUD to PNG using the native font engine.

    The offscreen QPA plugin has no font database on Windows, which turns every
    label into tofu boxes, so the window is shown far outside the desktop and
    the render is taken from the real (windows) platform.
    """
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    window = HudWindow()
    window.move(-20000, -20000)
    window.show()

    results = compute_snapshots(scenario, iterations)
    if street:
        results = [pair for pair in results if pair[1].state.street == street] or results
    step, snapshot = results[-1]
    window.apply_snapshot(snapshot)
    window.set_status(f"mock screenshot · {step.caption}")
    app.processEvents()
    window.render_png(path)
    print(f"saved {path}")
    for line in snapshot.console_lines():
        print(line)
    app.quit()
    return 0


class MockWorker:
    """QThread wrapper; imported lazily so --console-only needs no Qt."""

    @staticmethod
    def create(scenario: str, iterations: int, pace: float, freeze: str = ""):
        from PyQt6.QtCore import QThread, pyqtSignal

        class _Worker(QThread):
            snapshot_ready = pyqtSignal(object)
            caption_ready = pyqtSignal(str)
            failed = pyqtSignal(str)
            done = pyqtSignal()

            def __init__(self) -> None:
                super().__init__()
                self._scenario = scenario
                self._iterations = iterations
                self._pace = pace
                self._freeze = freeze

            def run(self) -> None:  # noqa: D401 - Qt entry point
                pipeline = PokerPipeline(
                    PipelineSettings(iterations=self._iterations, seed=7)
                )
                steps = load_scenario(self._scenario)
                for step in steps:
                    self.caption_ready.emit(step.caption)
                    try:
                        snapshot = pipeline.process_state(step.state)
                    except Exception as exc:  # noqa: BLE001 - surface to HUD
                        self.failed.emit(f"{type(exc).__name__}: {exc}")
                        return
                    self.snapshot_ready.emit(snapshot)
                    if self._freeze and snapshot.state.street == self._freeze:
                        self.done.emit()
                        return
                    delay = int(max(0.05, step.delay * self._pace) * 1000)
                    self.msleep(delay)
                self.done.emit()

        return _Worker()


def run_gui(
    scenario: str, iterations: int, pace: float, auto_close: float, freeze: str = ""
) -> int:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    window = HudWindow()
    window.show()

    Worker = MockWorker.create(scenario, iterations, pace, freeze)
    worker = Worker

    def on_snapshot(snapshot) -> None:
        window.apply_snapshot(snapshot)
        for line in snapshot.console_lines():
            print(line)
        window.set_busy(False)

    def on_caption(caption: str) -> None:
        window.set_status(caption)
        window.set_busy(True)

    def on_failed(message: str) -> None:
        window.show_message("ОШИБКА", message, theme.RED)

    def on_done() -> None:
        window.set_status("Раздача завершена · HUD остаётся на экране")
        window.scan_button.setText("СКАН")
        if auto_close > 0:
            QTimer.singleShot(int(auto_close * 1000), app.quit)

    worker.snapshot_ready.connect(on_snapshot)
    worker.caption_ready.connect(on_caption)
    worker.failed.connect(on_failed)
    worker.done.connect(on_done)
    window.close_requested.connect(app.quit)

    window.set_status(
        f"mock · {scenario} · {iterations:,} симуляций · Qt {QApplication.platformName()}"
    )
    worker.start()
    app.aboutToQuit.connect(worker.requestInterruption)
    return app.exec()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PokerQuant mock HUD demo")
    parser.add_argument("--scenario", default="flush", choices=["flush", "fold"])
    parser.add_argument("--iterations", type=int, default=300_000)
    parser.add_argument("--pace", type=float, default=1.0, help="demo speed multiplier")
    parser.add_argument("--fast", action="store_true", help="pace=0.15")
    parser.add_argument("--png", default="", help="render final frame to PNG and exit")
    parser.add_argument("--street", default="", help="PNG frame: preflop/flop/turn/river")
    parser.add_argument("--console-only", action="store_true")
    parser.add_argument("--auto-close", type=float, default=0.0)
    parser.add_argument("--freeze-street", default="", help="stop the demo on this street")
    args = parser.parse_args(argv)
    pace = 0.15 if args.fast else args.pace

    if args.console_only:
        return run_console(args.scenario, args.iterations)
    if args.png:
        return run_png(
            args.scenario, args.iterations, args.png, args.street or None
        )
    return run_gui(
        args.scenario, args.iterations, pace, args.auto_close, args.freeze_street
    )


if __name__ == "__main__":
    raise SystemExit(main())
