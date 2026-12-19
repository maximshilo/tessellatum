"""The status bar: what the app is doing, how far along, what the page came to, and the zoom.

From the left: the state (an icon and its words: "Generating preview…", "Preview ready.", "Cancelled.") with its
progress, measured or, for a step that can't say, indeterminate; then, on the right, the page's colors and regions,
its size in pixels and on paper, the zoom, and a button that counts the diagnostics' warnings and errors and opens
them. The state is a widget of its own, not a status message, so a menu's tip passing over it doesn't wipe it; words
longer than the room the bar has end in an ellipsis, the whole of them in its tooltip, rather than make the window
wider than the screen.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QLabel, QProgressBar, QStatusBar, QToolButton, QWidget

from tessellatum.gui import theme
from tessellatum.gui.theme import icons
from tessellatum.gui.theme.tokens import COLORS, LIGHT
from tessellatum.gui.i18n import translate

IDLE, BUSY, DONE, CANCELLED, FAILED = "idle", "busy", "done", "cancelled", "failed"
STATES = (IDLE, BUSY, DONE, CANCELLED, FAILED)
_ICONS = {IDLE: ("info", "text_secondary"), BUSY: ("busy", "accent"), DONE: ("success", "success"),
          CANCELLED: ("info", "text_secondary"), FAILED: ("error", "error")}


def _colors():
    manager = theme.current()
    return manager.colors() if manager is not None else COLORS[LIGHT]


STATE_MIN_CHARS = 12  # the least room the state's words take, in characters: past it they end in an ellipsis


class _ElidedLabel(QLabel):
    """A one-line label that never asks for more room than ``STATE_MIN_CHARS`` characters: words longer than it is
    wide end in an ellipsis, and its tooltip holds the whole of them."""

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(min(hint.width(), self.fontMetrics().averageCharWidth() * STATE_MIN_CHARS), hint.height())

    def setText(self, text: str) -> None:
        super().setText(text)
        self._sync_tip()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_tip()

    def elided(self) -> str:
        """The words as shown: the label's text, ended in an ellipsis where it is too narrow for them."""
        return self.fontMetrics().elidedText(self.text(), Qt.ElideRight, self.contentsRect().width())

    def _sync_tip(self) -> None:
        self.setToolTip(self.text() if self.elided() != self.text() else "")

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        self.style().drawItemText(painter, self.contentsRect(), int(self.alignment()), self.palette(), self.isEnabled(),
                                  self.elided(), self.foregroundRole())
        painter.end()


class StatusBar(QStatusBar):
    diagnostics_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("statusBar")
        self.state_icon = QLabel()
        self.state_label = _ElidedLabel()
        self.state_label.setObjectName("statusText")
        self.state_label.setAccessibleName(translate("status", "Status"))
        self.state_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.progress = QProgressBar()
        self.progress.setObjectName("statusProgress")
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(120)
        self.progress.setAccessibleName(translate("status", "Progress"))
        self.progress.hide()
        self.page_label = QLabel()
        self.page_label.setAccessibleName(translate("status", "The page"))
        self.size_label = QLabel()
        self.size_label.setAccessibleName(translate("status", "The page's size"))
        self.zoom_label = QLabel()
        self.zoom_label.setAccessibleName(translate("status", "Zoom"))
        self.zoom_label.setToolTip(translate("status", "How far in: 100% shows a pixel of the page as it prints "
                                                       "on a pixel of the screen"))
        self.diagnostics_button = QToolButton()
        self.diagnostics_button.setObjectName("diagnosticsButton")
        self.diagnostics_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.diagnostics_button.setAutoRaise(True)
        self.diagnostics_button.setAccessibleName(translate("status", "Diagnostics"))
        self.diagnostics_button.clicked.connect(self.diagnostics_requested)
        self.addWidget(self.state_icon)
        self.addWidget(self.state_label, 1)
        self.addWidget(self.progress)
        for widget in (self.page_label, self.size_label, self.zoom_label, self.diagnostics_button):
            self.addPermanentWidget(widget)
        self._state = IDLE
        self.set_counts(0, 0)
        self.set_state("", IDLE)
        manager = theme.current()
        if manager is not None:
            manager.changed.connect(self._on_scheme_changed)

    def _on_scheme_changed(self, _scheme: str) -> None:
        self._show_icon()
        self.set_counts(*self._counts)

    # -- The state ------------------------------------------------------------------
    def set_state(self, text: str, state: str = IDLE) -> None:
        """Say ``text``, in ``state`` (one of ``STATES``); a busy state shows the progress bar."""
        if state not in STATES:
            raise ValueError(f"no state {state!r}")
        self._state = state
        self.state_label.setText(text)
        self.state_label.setAccessibleDescription(text)
        self._show_icon()
        self.progress.setVisible(state == BUSY)
        if state == BUSY:
            self.set_progress(None)

    def set_text(self, text: str) -> None:
        """Say ``text`` in the state there is, its progress as it is: what a busy step is doing now."""
        self.state_label.setText(text)
        self.state_label.setAccessibleDescription(text)

    def text(self) -> str:
        return self.state_label.text()

    def state(self) -> str:
        return self._state

    def set_progress(self, percent: int | None) -> None:
        """How far along, 0-100; None for a step that can't say (an indeterminate bar)."""
        if percent is None:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, 100)
            self.progress.setValue(max(0, min(100, percent)))

    def _show_icon(self) -> None:
        name, role = _ICONS[self._state]
        self.state_icon.setPixmap(icons.pixmap(name, getattr(_colors(), role), 16, self.devicePixelRatioF()))

    # -- The page and the view ----------------------------------------------------------
    def set_page(self, colors: int | None, regions: int | None, tiles: bool = False) -> None:
        text = (translate("status", "{colors} colors · {regions:,} tiles") if tiles
                else translate("status", "{colors} colors · {regions:,} regions"))
        self.page_label.setText("" if colors is None else text.format(colors=colors, regions=regions))

    def set_size(self, pixels: tuple[int, int] | None, printed_mm: tuple[float, float] | None, paper: str = "") -> None:
        if pixels is None:
            self.size_label.setText("")
            return
        text = translate("status", "{0:,} × {1:,} px").format(pixels[0], pixels[1])
        if printed_mm is not None:
            text += " " + translate("status", "· {0:.0f} × {1:.0f} mm on {paper}").format(
                printed_mm[0], printed_mm[1], paper=paper
            )
        self.size_label.setText(text)

    def set_zoom(self, printed_zoom: float | None) -> None:
        self.zoom_label.setText("" if printed_zoom is None else f"{printed_zoom * 100:.0f}%")

    def set_counts(self, warnings: int, errors: int) -> None:
        """What the diagnostics hold: their button shows the errors, else the warnings, else just its name."""
        self._counts = (warnings, errors)
        colors = _colors()
        button = self.diagnostics_button
        if errors:
            button.setIcon(icons.icon("error", colors, role="error"))
            button.setText(str(errors))
        elif warnings:
            button.setIcon(icons.icon("warning", colors, role="warning"))
            button.setText(str(warnings))
        else:
            button.setIcon(icons.icon("info", colors, role="text_secondary"))
            button.setText("")
        if errors or warnings:
            what = translate("status", "{errors} errors, {warnings} warnings").format(errors=errors, warnings=warnings)
        else:
            what = translate("status", "no warnings or errors")
        button.setToolTip(translate("status", "Diagnostics: {what}. Click to show the log (Ctrl+Shift+D).")
                          .format(what=what))
        button.setAccessibleDescription(what)
