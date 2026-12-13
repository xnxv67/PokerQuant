"""Transparent always-on-top overlay window.

Frameless, translucent, draggable.  It never steals focus (``Tool`` +
``WA_ShowWithoutActivating``) and can be made click-through so mouse clicks
reach the poker client underneath.

V2 cyberpunk layout (the block names come straight from the brief):

    header  [ POKER QUANT ]  [ позиция ]  [ СКАН ][ АВТО ][ СКВОЗЬ ][ × ]
    ┌──────────────────────────────┬──────────────────────────────┐
    │ МОЯ РУКА / БОРД  ♠♥♦♣        │ ШАНСЫ НА КОМБИНАЦИИ          │
    │                              │                              │
    │ ШАНС НА ПОБЕДУ  81 %         │ СТАВКИ ИГРОКОВ               │
    │ ███████████████░░░░          │ Nova  Рейз 600  1.2с         │
    └──────────────────────────────┴──────────────────────────────┘
    СОВЕТ: РЕЙЗ 12000
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ..engine.ranges import POSITIONS
from ..engine.timing import bluff_probability
from ..vision.schema import PlayerState
from . import theme
from .widgets import (
    AdvicePanel,
    CardTile,
    EquityGauge,
    GlassPanel,
    HeaderBar,
    PlayerRow,
    StatRow,
)

BUTTON_QSS = """
QPushButton {
    background: rgba(255,165,0,16);
    color: #FFC857;
    border: 1px solid rgba(255,165,0,55);
    border-radius: 7px;
    padding: 5px 12px;
    font-family: "Montserrat";
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 1px;
}
QPushButton:hover { background: rgba(255,165,0,36); color: #FFFFFF; }
QPushButton:checked { background: rgba(57,255,136,40); color: #8BFFB8;
                      border-color: rgba(57,255,136,120); }
"""

COMBO_QSS = """
QComboBox {
    background: rgba(10,15,25,180);
    color: #FFC857;
    border: 1px solid rgba(255,165,0,70);
    border-radius: 7px;
    padding: 4px 8px;
    font-family: "Montserrat";
    font-size: 8pt;
    font-weight: 700;
    min-width: 74px;
}
QComboBox:hover { border-color: rgba(255,165,0,140); }
QComboBox::drop-down { border: none; width: 16px; }
QComboBox QAbstractItemView {
    background: #0A0F19;
    color: #E8F0FC;
    border: 1px solid rgba(255,165,0,80);
    selection-background-color: rgba(255,165,0,60);
    outline: none;
}
"""

STAT_LABELS = (
    ("pair", "Пара"),
    ("two_pair", "Две пары"),
    ("set_or_trips", "Сет / трипс"),
    ("straight", "Стрит"),
    ("flush", "Флеш"),
    ("full_house", "Фулл-хаус"),
)

POSITION_ITEMS = ("АВТО", *POSITIONS)


def _chips(value: float) -> str:
    """``15200`` -> ``"15 200"``: thin grouping for the pot line only."""
    text = f"{value:,.0f}" if abs(value - round(value)) < 1e-9 else f"{value:,.1f}"
    return text.replace(",", " ")


def _text_label(
    text: str,
    size: int = 9,
    color: QColor = theme.MUTED,
    weight: QFont.Weight = QFont.Weight.Normal,
    mono: bool = False,
    display: bool = False,
) -> QLabel:
    label = QLabel(text)
    label.setFont(theme.font(size, weight, mono=mono, display=display))
    label.setStyleSheet(
        f"color: rgba{color.red(), color.green(), color.blue(), color.alpha()};"
    )
    return label


def _section_title(text: str) -> QLabel:
    label = QLabel(text)
    font = theme.font(9, QFont.Weight.Bold)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 2.4)
    label.setFont(font)
    label.setStyleSheet(f"color: rgba{theme.GOLD.red(), theme.GOLD.green(), theme.GOLD.blue()}, 255;")
    return label


class HudWindow(QWidget):
    scan_requested = pyqtSignal()
    auto_toggled = pyqtSignal(bool)
    close_requested = pyqtSignal()
    position_changed = pyqtSignal(str)

    def __init__(self, width: int = 1200, height: int = 880) -> None:
        super().__init__()
        theme.load_fonts()
        self.setWindowTitle("PokerQuant HUD")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(width, height)
        self._drag_origin: QPoint | None = None
        self._click_through = False
        self._tray: QSystemTrayIcon | None = None
        self._auto_button: QPushButton | None = None
        self._last_snapshot = None
        self._manual_position: str | None = None

        self._build_ui()
        self._position_default()

    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        # header ---------------------------------------------------------
        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        self.header = HeaderBar()
        header_row.addWidget(self.header, 1)

        self.position_combo = QComboBox()
        self.position_combo.setStyleSheet(COMBO_QSS)
        self.position_combo.addItems(POSITION_ITEMS)
        self.position_combo.setToolTip("Позиция героя; АВТО = из Vision")
        self.position_combo.currentTextChanged.connect(self._on_position_changed)
        header_row.addWidget(self.position_combo)

        self.scan_button = QPushButton("СКАН")
        self.scan_button.setStyleSheet(BUTTON_QSS)
        self.scan_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scan_button.clicked.connect(self.scan_requested.emit)
        header_row.addWidget(self.scan_button)

        self._auto_button = QPushButton("АВТО")
        self._auto_button.setStyleSheet(BUTTON_QSS)
        self._auto_button.setCheckable(True)
        self._auto_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._auto_button.toggled.connect(self.auto_toggled.emit)
        header_row.addWidget(self._auto_button)

        self._through_button = QPushButton("СКВОЗЬ")
        self._through_button.setStyleSheet(BUTTON_QSS)
        self._through_button.setCheckable(True)
        self._through_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._through_button.toggled.connect(self.set_click_through)
        header_row.addWidget(self._through_button)

        self._close_button = QPushButton("×")
        self._close_button.setStyleSheet(BUTTON_QSS)
        self._close_button.setFixedWidth(34)
        self._close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_button.clicked.connect(self.close_requested.emit)
        header_row.addWidget(self._close_button)
        root.addLayout(header_row)

        # body: two columns ---------------------------------------------
        body = QHBoxLayout()
        body.setSpacing(10)

        left = QVBoxLayout()
        left.setSpacing(10)
        left.addWidget(self._build_cards_panel())
        left.addWidget(self._build_equity_panel(), 1)

        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(self._build_chances_panel())
        right.addWidget(self._build_players_panel(), 1)

        body.addLayout(left, 1)
        body.addLayout(right, 1)
        root.addLayout(body, 1)

        # advice ---------------------------------------------------------
        self.advice_panel = AdvicePanel()
        root.addWidget(self.advice_panel)

        self.status_label = _text_label(
            "ожидание сканирования…", 8, theme.DIM, mono=True
        )
        root.addWidget(self.status_label)

    # ------------------------------------------------------------------
    def _build_cards_panel(self) -> GlassPanel:
        panel = GlassPanel()
        panel.setFixedHeight(252)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)

        title_row = QHBoxLayout()
        title_row.setSpacing(6)
        title_row.addWidget(_section_title("МОЯ РУКА"))
        title_row.addStretch(1)
        suits = QLabel(
            "<span style='color:#E8F0FC'>♠</span> "
            "<span style='color:#FF2D55'>♥</span> "
            "<span style='color:#FF2D55'>♦</span> "
            "<span style='color:#E8F0FC'>♣</span>"
        )
        suits.setFont(theme.font(11, QFont.Weight.DemiBold))
        title_row.addWidget(suits)
        layout.addLayout(title_row)

        hero_row = QHBoxLayout()
        hero_row.setSpacing(8)
        self.hero_tiles = [CardTile(None, 66, 92) for _ in range(2)]
        for tile in self.hero_tiles:
            hero_row.addWidget(tile)
        hero_row.addStretch(1)
        self.position_label = _text_label("", 10, theme.CYAN, QFont.Weight.Bold)
        self.position_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom
        )
        hero_row.addWidget(self.position_label)
        layout.addLayout(hero_row)

        board_row = QHBoxLayout()
        board_row.setSpacing(5)
        board_row.addWidget(_section_title("БОРД"))
        self.board_tiles = [CardTile(None, 46, 64) for _ in range(5)]
        for tile in self.board_tiles:
            board_row.addWidget(tile)
        board_row.addStretch(1)
        layout.addLayout(board_row)

        footer = QHBoxLayout()
        footer.setSpacing(12)
        self.pot_label = _text_label("БАНК —", 14, theme.GOLD, QFont.Weight.Bold, display=True)
        footer.addWidget(self.pot_label)
        footer.addStretch(1)
        self.call_label = _text_label("к коллу —", 10, theme.AMBER, QFont.Weight.DemiBold)
        footer.addWidget(self.call_label)
        layout.addLayout(footer)
        return panel

    def _build_equity_panel(self) -> GlassPanel:
        panel = GlassPanel()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)
        self.gauge = EquityGauge()
        layout.addWidget(self.gauge, 1)
        self.model_label = _text_label("model: —", 8, theme.DIM, mono=True)
        layout.addWidget(self.model_label)
        return panel

    def _build_chances_panel(self) -> GlassPanel:
        panel = GlassPanel()
        panel.setFixedHeight(252)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 12, 16, 10)
        layout.setSpacing(2)
        layout.addWidget(_section_title("ШАНСЫ НА КОМБИНАЦИИ"))
        self.stat_rows: dict[str, StatRow] = {}
        for key, label in STAT_LABELS:
            row = StatRow(label)
            self.stat_rows[key] = row
            layout.addWidget(row)
        layout.addStretch(1)
        return panel

    def _build_players_panel(self) -> GlassPanel:
        panel = GlassPanel()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 12, 16, 10)
        layout.setSpacing(2)
        layout.addWidget(_section_title("СТАВКИ ИГРОКОВ"))
        self.player_rows = [PlayerRow() for _ in range(5)]
        for row in self.player_rows:
            layout.addWidget(row)
        layout.addStretch(1)
        return panel

    def _position_default(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        geometry = screen.availableGeometry()
        x = geometry.right() - self.width() - 28
        y = geometry.top() + 28
        self.move(max(geometry.left(), x), max(geometry.top(), y))

    # ------------------------------------------------------------------
    def _on_position_changed(self, text: str) -> None:
        value = "" if text in {"", "АВТО"} else text
        self._manual_position = value or None
        self.position_changed.emit(value)

    def _show_detected_position(self, position: str | None) -> None:
        if self._manual_position is not None:
            return
        self.position_combo.blockSignals(True)
        self.position_combo.setCurrentText(position or "АВТО")
        self.position_combo.blockSignals(False)

    def set_position_override(self, position: str | None) -> None:
        """Programmatic override (used by tests / runners)."""
        self._manual_position = position
        self.position_combo.blockSignals(True)
        self.position_combo.setCurrentText(position or "АВТО")
        self.position_combo.blockSignals(False)

    # ------------------------------------------------------------------
    def apply_snapshot(self, snapshot) -> None:
        self._last_snapshot = snapshot
        state = snapshot.state
        equity = snapshot.equity
        advice = snapshot.advice

        for index, tile in enumerate(self.hero_tiles):
            tile.set_card(state.hero_cards[index] if index < len(state.hero_cards) else None)
        for index, tile in enumerate(self.board_tiles):
            tile.set_card(state.board[index] if index < len(state.board) else None)

        position = advice.position or snapshot.hero_position or "?"
        spr = f"{advice.spr:.1f}" if advice.spr is not None else "—"
        self.position_label.setText(f"{position} · SPR {spr}")
        self.pot_label.setText(f"БАНК {_chips(state.pot)}")
        if state.to_call > 0:
            self.call_label.setText(
                f"к коллу {_chips(state.to_call)} · нужно {advice.pot_odds:.0%}"
            )
        else:
            self.call_label.setText("чек бесплатно")

        self._show_detected_position(position if position != "?" else None)

        self.gauge.set_values(
            equity.equity,
            equity.opponents,
            equity.ci95,
            equity.iterations,
            equity.range_label,
        )
        self.model_label.setText(
            f"движок: {equity.backend} · {equity.iterations:,} симуляций · "
            f"диапазон {equity.range_label}"
        )

        for key, row in self.stat_rows.items():
            row.set_value(equity.hand_stats.get(key, 0.0))

        opponents = [p for p in state.players if not p.is_hero]
        opponents.sort(key=lambda p: (p.action == "fold", p.seat))
        for row, player in zip(self.player_rows, opponents):
            bluff = None
            if player.think_time is not None and player.action in {
                "bet",
                "raise",
                "allin",
                "call",
            }:
                pot_before = max(state.pot - player.bet, state.big_blind)
                bluff = bluff_probability(
                    player.action,
                    player.think_time,
                    player.bet / pot_before if pot_before > 0 else 0.0,
                ).bluff_probability
            row.set_player(player, bluff)
        for row in self.player_rows[len(opponents) :]:
            row.set_player(PlayerState(seat=0, name="", action="none", is_hero=False))

        color = theme.ADVICE_COLORS.get(advice.action, theme.MUTED)
        if advice.action == "raise" and advice.size is not None:
            bits = []
            if advice.size_bb:
                bits.append(f"{advice.size_bb:.1f} BB")
            if advice.size_fraction:
                bits.append(f"{advice.size_fraction:.0%} банка")
            if advice.spr is not None:
                bits.append(f"SPR {advice.spr:.1f}")
            size_text = " · ".join(bits)
        elif advice.action == "call":
            size_text = f"уравнять {_chips(state.to_call)}"
        elif advice.action == "fold":
            size_text = f"сбросить · банк {_chips(state.pot)}"
        else:
            size_text = ""
        meta = (
            f"EV {advice.ev:+.0f}\n"
            f"FE {advice.fold_equity:.0%}\n"
            f"{advice.texture_label}"
        )
        reason = " · ".join(
            part
            for part in (advice.sizing_reason, f"борд {advice.texture_label}")
            if part
        )
        self.advice_panel.set_advice(
            advice.headline, size_text, meta, reason, color, advice.confidence
        )

        self.header.set_status(f"{snapshot.status}", source=snapshot.source)
        self.status_label.setText(advice.reason)

    def set_status(self, text: str, error: bool = False) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"color: {'#FF2D55' if error else '#8494AC'};"
        )

    def set_busy(self, busy: bool) -> None:
        self.scan_button.setEnabled(not busy)
        self.scan_button.setText("…" if busy else "СКАН")

    def show_message(self, title: str, detail: str, color: QColor | None = None) -> None:
        color = color or theme.MUTED
        self.advice_panel.set_advice(title, detail, "", "", color, 0.0)
        self.set_status(detail)

    # ------------------------------------------------------------------
    def set_click_through(self, enabled: bool) -> None:
        self._click_through = enabled
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, enabled)
        if self._through_button.isChecked() != enabled:
            self._through_button.setChecked(enabled)
        if enabled:
            self._ensure_tray()
            if self._tray is not None:
                self._tray.showMessage(
                    "PokerQuant",
                    "Клики проходят сквозь HUD. Вернуть управление: трей -> Click-through.",
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )

    def _ensure_tray(self) -> None:
        if self._tray is not None or not QSystemTrayIcon.isSystemTrayAvailable():
            return
        pixmap = QPixmap(32, 32)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(theme.GOLD)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(QRectF(1, 1, 30, 30), 8, 8)
        painter.setPen(QColor(12, 9, 4))
        painter.setFont(theme.font(12, QFont.Weight.Black, display=True))
        painter.drawText(QRectF(0, 0, 32, 32), Qt.AlignmentFlag.AlignCenter, "PQ")
        painter.end()

        tray = QSystemTrayIcon(QIcon(pixmap), self)
        menu = QMenu()
        menu.addAction("Показать HUD", self._restore_from_tray)
        menu.addAction("Click-through: выкл", lambda: self.set_click_through(False))
        menu.addAction("Выход", self.close_requested.emit)
        tray.setContextMenu(menu)
        tray.setToolTip("PokerQuant HUD")
        tray.show()
        self._tray = tray

    def _restore_from_tray(self) -> None:
        self.set_click_through(False)
        self.show()
        self.raise_()

    # ------------------------------------------------------------------
    def render_png(self, path: str, background: QColor | None = None) -> str:
        """Render the HUD into a PNG (solid backdrop, real fonts)."""
        QApplication.processEvents()
        pixmap = QPixmap(self.size())
        pixmap.fill(background or QColor(4, 8, 14, 255))
        self.render(pixmap)
        pixmap.save(path, "PNG")
        return path

    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        gradient.setColorAt(0.0, theme.BG_ROOT)
        gradient.setColorAt(1.0, theme.BG_DEEP)
        painter.setPen(QColor(255, 165, 0, 70))
        painter.setBrush(gradient)
        painter.drawRoundedRect(rect, 20, 20)
        painter.setPen(QPen(QColor(255, 165, 0, 26), 1))
        painter.drawRoundedRect(rect.adjusted(5, 5, -5, -5), 16, 16)
        painter.end()

    # dragging -------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 52:
            self._drag_origin = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            )
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_origin is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_origin)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_origin = None
