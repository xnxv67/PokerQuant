"""Custom-painted HUD widgets: cards, the big equity gauge, stat and player rows."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPen,
    QTextOption,
)
from PyQt6.QtWidgets import QFrame, QSizePolicy, QWidget

from ..vision.schema import PlayerState
from . import theme


def _tracked(font: QFont, spacing: float) -> QFont:
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    return font


class GlassPanel(QFrame):
    """Translucent panel with a thin gold border."""

    def __init__(self, parent: QWidget | None = None, radius: int = 16) -> None:
        super().__init__(parent)
        self._radius = radius
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt signature
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(theme.BORDER, 1))
        painter.setBrush(theme.PANEL)
        painter.drawRoundedRect(rect, self._radius, self._radius)
        # Top gold hairline -- the "cut" highlight of the cyberpunk panel.
        painter.setPen(QPen(theme.BORDER_HOT, 1.4))
        painter.drawLine(
            QPointF(rect.left() + 18, rect.top() + 1),
            QPointF(rect.right() - 18, rect.top() + 1),
        )
        painter.end()
        super().paintEvent(event)


class CardTile(QWidget):
    """A poker card drawn from primitives: rank + suit, red/black, or a back."""

    def __init__(self, card: str | None = None, width: int = 56, height: int = 78, parent=None):
        super().__init__(parent)
        self._card = card
        self.setFixedSize(width, height)

    def set_card(self, card: str | None) -> None:
        self._card = card
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        radius = 8.0

        if not self._card:
            painter.setBrush(theme.CARD_BACK)
            painter.setPen(QPen(theme.with_alpha(theme.GOLD, 45), 1))
            painter.drawRoundedRect(rect, radius, radius)
            painter.setPen(QPen(theme.with_alpha(theme.CYAN, 70), 1))
            painter.drawRoundedRect(rect.adjusted(5, 5, -5, -5), 5, 5)
            painter.setPen(theme.with_alpha(theme.CYAN, 110))
            painter.setFont(theme.font(8, QFont.Weight.DemiBold))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "◇")
            painter.end()
            return

        rank = self._card[0].upper()
        suit_char = self._card[1].lower()
        is_red = suit_char in {"h", "d"}
        ink = theme.CARD_RED if is_red else theme.CARD_INK
        symbol = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}.get(suit_char, "?")

        painter.setBrush(theme.CARD_FACE)
        painter.setPen(QPen(theme.with_alpha(theme.GOLD, 130), 1.2))
        painter.drawRoundedRect(rect, radius, radius)

        width = rect.width()
        height = rect.height()
        rank_size = max(10, int(height * 0.27))
        painter.setPen(ink)
        painter.setFont(theme.font(rank_size, QFont.Weight.Black, display=True))
        painter.drawText(
            QRectF(rect.left() + 5, rect.top() + 2, width * 0.62, height * 0.3),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            rank,
        )
        if height >= 70:
            painter.setFont(theme.font(max(8, int(height * 0.14))))
            painter.drawText(
                QRectF(rect.left() + 6, rect.top() + height * 0.28, 18, height * 0.16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                symbol,
            )
        painter.setFont(theme.font(max(13, int(height * 0.38))))
        painter.drawText(
            QRectF(rect.left(), rect.top() + height * 0.36, width, height * 0.55),
            Qt.AlignmentFlag.AlignCenter,
            symbol,
        )
        painter.end()


class EquityGauge(QWidget):
    """The biggest number on the screen: win probability + progress bar."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._equity = 0.0
        self._opponents = 1
        self._ci = 0.0
        self._iterations = 0
        self._range = "random"
        self.setMinimumSize(320, 210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_values(
        self,
        equity: float,
        opponents: int,
        ci: float,
        iterations: int,
        range_label: str = "random",
    ) -> None:
        self._equity = max(0.0, min(1.0, equity))
        self._opponents = opponents
        self._ci = ci
        self._iterations = iterations
        self._range = range_label
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        width = self.width()
        height = self.height()

        painter.setPen(theme.GOLD)
        painter.setFont(_tracked(theme.font(9, QFont.Weight.Bold), 3.0))
        painter.drawText(
            QRectF(2, 2, width - 4, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "ШАНС НА ПОБЕДУ",
        )

        # Number: gold Orbitron digits, smaller percent sign.
        value = self._equity * 100
        text = f"{value:.1f}" if value < 10 else f"{value:.0f}"
        painter.setPen(theme.GOLD)
        number_font = theme.display_font(max(34, min(66, int(height * 0.34))))
        painter.setFont(number_font)
        metrics = painter.fontMetrics()
        number_width = metrics.horizontalAdvance(text)
        painter.drawText(
            QRectF(2, 22, number_width + 10, height * 0.42),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )
        painter.setPen(theme.with_alpha(theme.GOLD, 190))
        painter.setFont(theme.font(22, QFont.Weight.Bold))
        painter.drawText(
            QRectF(2 + number_width + 6, 22 + height * 0.10, 40, height * 0.26),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "%",
        )

        # Progress bar.
        bar_top = 30 + height * 0.44
        bar = QRectF(2, bar_top, width - 4, 14)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.with_alpha(theme.INK, 20))
        painter.drawRoundedRect(bar, 7, 7)
        fill = QRectF(bar.left(), bar.top(), max(bar.height(), bar.width() * self._equity), bar.height())
        gradient = QLinearGradient(fill.topLeft(), fill.topRight())
        gradient.setColorAt(0.0, theme.with_alpha(theme.GOLD, 150))
        gradient.setColorAt(1.0, theme.AMBER)
        painter.setBrush(gradient)
        painter.drawRoundedRect(fill, 7, 7)
        painter.setPen(QPen(theme.with_alpha(theme.AMBER, 120), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(bar, 7, 7)

        painter.setPen(theme.MUTED)
        painter.setFont(theme.font(9, QFont.Weight.Medium))
        painter.drawText(
            QRectF(2, bar_top + 20, width - 4, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"против {self._range} · {self._opponents} опп. · "
            f"{self._iterations:,} симуляций · ±{self._ci * 100:.1f}%",
        )
        painter.end()


class StatRow(QWidget):
    """Label + percentage + thin gold bar (hand-class chances)."""

    def __init__(self, label: str, parent=None) -> None:
        super().__init__(parent)
        self._label = label
        self._value = 0.0
        self.setFixedHeight(32)

    def set_value(self, value: float) -> None:
        self._value = max(0.0, min(1.0, value))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        width = self.width()

        painter.setPen(theme.MUTED)
        painter.setFont(theme.font(9, QFont.Weight.Medium))
        painter.drawText(
            QRectF(0, 0, width - 52, 15),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._label,
        )
        painter.setPen(theme.GOLD)
        painter.setFont(theme.font(10, QFont.Weight.Bold, display=True))
        painter.drawText(
            QRectF(width - 52, 0, 52, 15),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{self._value * 100:.0f}%",
        )

        track = QRectF(0, 20, width, 6)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.with_alpha(theme.INK, 18))
        painter.drawRoundedRect(track, 3, 3)
        fill = QRectF(track.left(), track.top(), track.width() * self._value, track.height())
        if fill.width() > 1:
            gradient = QLinearGradient(fill.topLeft(), fill.topRight())
            gradient.setColorAt(0.0, theme.with_alpha(theme.GOLD, 120))
            gradient.setColorAt(1.0, theme.AMBER if self._value < 0.5 else theme.GOLD)
            painter.setBrush(gradient)
            painter.drawRoundedRect(fill, 3, 3)
        painter.end()


class PlayerRow(QWidget):
    """One opponent: name, action/size, decision time, bluff probability."""

    ACTION_COLORS = {
        "raise": theme.GREEN,
        "bet": theme.GREEN,
        "allin": theme.RED,
        "call": theme.CYAN,
        "check": theme.MUTED,
        "fold": theme.DIM,
        "none": theme.DIM,
    }
    ACTION_WORDS = {
        "raise": "Рейз",
        "bet": "Бет",
        "allin": "Олл-ин",
        "call": "Колл",
        "check": "Чек",
        "fold": "Фолд",
        "none": "—",
    }

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._player: PlayerState | None = None
        self._bluff: float | None = None
        self.setFixedHeight(46)

    def set_player(self, player: PlayerState, bluff: float | None = None) -> None:
        self._player = player
        self._bluff = bluff
        self.update()

    def _action_text(self, player: PlayerState) -> str:
        word = self.ACTION_WORDS.get(player.action, player.action.upper())
        if player.action in {"fold", "check", "none"} or not player.bet:
            return word
        return f"{word} {player.bet:g}"

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._player is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        width = self.width()
        player = self._player

        painter.setPen(theme.INK if not player.is_hero else theme.CYAN)
        painter.setFont(theme.font(10, QFont.Weight.DemiBold))
        name = player.name or f"Игрок {player.seat}"
        if player.position:
            name = f"{name}  {player.position}"
        painter.drawText(
            QRectF(0, 1, 170, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            name,
        )

        color = self.ACTION_COLORS.get(player.action, theme.MUTED)
        painter.setPen(theme.with_alpha(color, 46))
        painter.setFont(theme.font(9, QFont.Weight.Bold))
        chip = QRectF(168, 0, 126, 20)
        painter.setBrush(theme.with_alpha(color, 26))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(chip, 5, 5)
        painter.setPen(color)
        painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, self._action_text(player))

        think = player.think_time
        painter.setPen(theme.GOLD if think is not None else theme.DIM)
        painter.setFont(theme.font(10, QFont.Weight.Bold, display=True))
        painter.drawText(
            QRectF(300, 0, 70, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "—" if think is None else f"{think:.1f}с",
        )

        if self._bluff is not None:
            value = max(0.0, min(1.0, self._bluff))
            painter.setPen(
                theme.RED if value >= 0.45 else theme.AMBER if value >= 0.3 else theme.CYAN
            )
            painter.setFont(theme.font(9, QFont.Weight.Bold, display=True))
            painter.drawText(
                QRectF(width - 48, 0, 48, 20),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{value * 100:.0f}%",
            )
            track = QRectF(0, 27, width, 4)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(theme.with_alpha(theme.INK, 18))
            painter.drawRoundedRect(track, 2, 2)
            accent = (
                theme.RED if value >= 0.45 else theme.AMBER if value >= 0.3 else theme.CYAN
            )
            painter.setBrush(accent)
            painter.drawRoundedRect(
                QRectF(track.left(), track.top(), track.width() * value, track.height()),
                2,
                2,
            )
        painter.end()


class AdvicePanel(QWidget):
    """The unambiguous answer: 'СОВЕТ: РЕЙЗ 12000' in huge type."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._headline = "ОЖИДАНИЕ"
        self._size_text = ""
        self._meta = ""
        self._reason = ""
        self._color = theme.MUTED
        self._confidence = 0.0
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_advice(
        self,
        headline: str,
        size_text: str,
        meta: str,
        reason: str,
        color: QColor,
        confidence: float,
    ) -> None:
        self._headline = headline
        self._size_text = size_text
        self._meta = meta
        self._reason = reason
        self._color = color
        self._confidence = confidence
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0.0, theme.with_alpha(self._color, 54))
        gradient.setColorAt(0.45, theme.with_alpha(self._color, 14))
        gradient.setColorAt(1.0, theme.with_alpha(theme.PANEL, 246))
        painter.setPen(QPen(theme.with_alpha(self._color, 150), 1.4))
        painter.setBrush(gradient)
        painter.drawRoundedRect(rect, 16, 16)

        painter.setPen(theme.GOLD)
        painter.setFont(_tracked(theme.font(9, QFont.Weight.Bold), 3.0))
        painter.drawText(
            QRectF(24, 10, 300, 16),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "СОВЕТ",
        )

        word, _, amount = self._headline.partition(" ")
        painter.setPen(self._color)
        word_font = theme.font(34, QFont.Weight.Black)
        painter.setFont(word_font)
        word_width = painter.fontMetrics().horizontalAdvance(word)
        painter.drawText(
            QRectF(24, 28, word_width + 12, 62),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            word,
        )
        if amount:
            amount_font = theme.display_font(32)
            painter.setFont(amount_font)
            painter.drawText(
                QRectF(26 + word_width, 28, rect.width() - 220 - word_width, 62),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                amount,
            )

        if self._size_text:
            painter.setPen(theme.INK)
            painter.setFont(theme.font(12, QFont.Weight.DemiBold))
            painter.drawText(
                QRectF(26, 92, rect.width() - 240, 20),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._size_text,
            )

        painter.setPen(theme.MUTED)
        painter.setFont(theme.font(9, QFont.Weight.Medium))
        painter.drawText(
            QRectF(26, 114, rect.width() - 240, 30),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            self._reason,
        )

        # confidence, right side
        painter.setPen(theme.MUTED)
        painter.setFont(theme.font(8, QFont.Weight.Bold))
        painter.drawText(
            QRectF(rect.width() - 196, 22, 172, 16),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "УВЕРЕННОСТЬ",
        )
        painter.setPen(theme.GOLD)
        painter.setFont(theme.display_font(22))
        painter.drawText(
            QRectF(rect.width() - 196, 38, 172, 30),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{self._confidence * 100:.0f}%",
        )
        bar = QRectF(rect.width() - 196, 74, 172, 5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.with_alpha(theme.INK, 26))
        painter.drawRoundedRect(bar, 2.5, 2.5)
        painter.setBrush(self._color)
        painter.drawRoundedRect(
            QRectF(bar.left(), bar.top(), bar.width() * self._confidence, bar.height()),
            2.5,
            2.5,
        )
        painter.setPen(theme.DIM)
        painter.setFont(theme.font(8))
        painter.drawText(
            QRectF(rect.width() - 196, 86, 172, 46),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop),
            self._meta,
        )
        painter.end()


class HeaderBar(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(42)
        self._status = "ГОТОВ"
        self._source = ""
        self.setMouseTracking(True)

    def set_status(self, text: str, source: str = "") -> None:
        self._status = text
        self._source = source
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        painter.setBrush(theme.GREEN)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(4, 21), 4, 4)

        painter.setPen(theme.GOLD)
        painter.setFont(_tracked(theme.display_font(13), 1.6))
        painter.drawText(
            QRectF(16, 3, 220, 22),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "POKER QUANT",
        )
        painter.setPen(theme.DIM)
        painter.setFont(theme.font(8, QFont.Weight.DemiBold))
        painter.drawText(
            QRectF(16, 24, 260, 14),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "V2 · RANGE ENGINE · MONTE CARLO · EV",
        )

        painter.setPen(theme.MUTED)
        painter.setFont(theme.font(9, QFont.Weight.Medium))
        metrics = painter.fontMetrics()
        status = metrics.elidedText(self._status, Qt.TextElideMode.ElideRight, 520)
        painter.drawText(
            QRectF(self.width() - 640, 6, 520, 30),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            status,
        )
        painter.end()
