"""Cyberpunk visual language: one palette, two bundled fonts, zero assets.

The brief asked for a specific look, so the tokens are literal:

    background   RGB(10, 15, 25) at alpha 200
    key numbers  gold / orange RGB(255, 165, 0)
    advice       green (aggressive) / red (fold)
    type         Montserrat for Cyrillic UI, Orbitron for big digits

Both families are shipped as ``.ttf`` in ``pokerquant/hud/fonts`` and registered
with Qt at import time.  If a file is missing the code silently falls back to
the platform UI font -- a HUD is a tool, never a crash.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtGui import QColor, QFont

FONT_DIR = Path(__file__).with_name("fonts")
UI_FAMILY = "Montserrat"
DISPLAY_FAMILY = "Orbitron"
FALLBACK_UI = "Segoe UI"
FALLBACK_DISPLAY = "Bahnschrift"
FALLBACK_MONO = "Consolas"

# --- palette ---------------------------------------------------------
BG_ROOT = QColor(10, 15, 25, 200)  # the exact colour from the brief
BG_DEEP = QColor(6, 10, 18, 235)
PANEL = QColor(14, 21, 34, 214)
PANEL_SOFT = QColor(20, 29, 46, 170)
BORDER = QColor(255, 165, 0, 46)
BORDER_HOT = QColor(255, 165, 0, 120)
INK = QColor(232, 240, 252)
MUTED = QColor(132, 148, 172)
DIM = QColor(84, 98, 120)

# --- semantic --------------------------------------------------------
GOLD = QColor(255, 165, 0)
AMBER = QColor(255, 196, 64)
GREEN = QColor(57, 255, 136)
RED = QColor(255, 45, 85)
CYAN = QColor(0, 229, 255)
BLUE = QColor(88, 166, 255)
TEAL = CYAN
PURPLE = QColor(170, 120, 255)

CARD_FACE = QColor(244, 247, 252)
CARD_BACK = QColor(18, 28, 44)
CARD_INK = QColor(16, 22, 32)
CARD_RED = QColor(226, 40, 72)

ADVICE_COLORS = {
    "raise": GREEN,
    "call": AMBER,
    "fold": RED,
    "check": CYAN,
}

# --- fonts -----------------------------------------------------------
_fonts_loaded = False
_available: set[str] = set()


def load_fonts() -> None:
    """Register ``hud/fonts/*.ttf`` with Qt once per process."""
    global _fonts_loaded
    if _fonts_loaded:
        return
    _fonts_loaded = True
    try:
        from PyQt6.QtGui import QFontDatabase
        from PyQt6.QtWidgets import QApplication
    except Exception:  # pragma: no cover - Qt is a runtime dependency
        return
    if QApplication.instance() is None:
        return
    for path in sorted(FONT_DIR.glob("*.ttf")):
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id >= 0:
            _available.update(QFontDatabase.applicationFontFamilies(font_id))


def _family(base: str, weight: QFont.Weight, display: bool) -> str:
    if base in {FALLBACK_UI, FALLBACK_DISPLAY, FALLBACK_MONO}:
        return base
    suffix = {
        QFont.Weight.Thin: " Thin",
        QFont.Weight.ExtraLight: " ExtraLight",
        QFont.Weight.Light: " Light",
        QFont.Weight.Medium: " Medium",
        QFont.Weight.DemiBold: " SemiBold",
        QFont.Weight.Bold: " ExtraBold" if display else " SemiBold",
        QFont.Weight.ExtraBold: " ExtraBold",
        QFont.Weight.Black: " Black",
    }.get(weight)
    family = f"{base}{suffix}" if suffix else base
    if family in _available:
        return family
    if base in _available or not _available:
        return base
    return FALLBACK_DISPLAY if display else FALLBACK_UI


def font(
    size: int,
    weight: QFont.Weight = QFont.Weight.Normal,
    mono: bool = False,
    display: bool = False,
) -> QFont:
    """UI font (Montserrat) or display font (Orbitron) with a graceful fallback."""
    if display:
        base = DISPLAY_FAMILY
    elif mono:
        base = FALLBACK_MONO
    else:
        base = UI_FAMILY
    f = QFont(_family(base, weight, display), size)
    f.setWeight(weight)
    f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return f


def display_font(size: int, weight: QFont.Weight = QFont.Weight.Black) -> QFont:
    return font(size, weight, display=True)


def with_alpha(color: QColor, alpha: int) -> QColor:
    clone = QColor(color)
    clone.setAlpha(max(0, min(255, alpha)))
    return clone


__all__ = [
    "ADVICE_COLORS",
    "AMBER",
    "BG_DEEP",
    "BG_ROOT",
    "BLUE",
    "BORDER",
    "BORDER_HOT",
    "CARD_BACK",
    "CARD_FACE",
    "CARD_INK",
    "CARD_RED",
    "CYAN",
    "DIM",
    "DISPLAY_FAMILY",
    "FONT_DIR",
    "GOLD",
    "GREEN",
    "INK",
    "MUTED",
    "PANEL",
    "PANEL_SOFT",
    "PURPLE",
    "RED",
    "TEAL",
    "UI_FAMILY",
    "display_font",
    "font",
    "load_fonts",
    "with_alpha",
]
