"""The region edits, under the region inspector: the painter's edits to the page's regions, in the order made.

Each row says what the edit does and whether the page shown has it: a recolor with the color asked for, a merge, and
for one the page couldn't make, why not (its point now on a printed line, its two regions one already, or apart). An
edit that isn't made stays in the list: a page made again with other settings may make it again. Picking a row picks
its region on the canvas, and pointing at one points its region out (``edit_hovered``); **Remove** takes the edit
picked away, **Clear All** every one, each one step to undo.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget

from tessellatum.core.color_names import hex_code
from tessellatum.core.edits import (
    CHANGE_COLOR,
    MERGE,
    MERGE_COLORS,
    NO_REGION,
    OUTSIDE_FRAME,
    NOT_DIVIDED,
    NOT_TOUCHING,
    RECOLOR,
    SAME_COLOR,
    SAME_REGION,
    SPLIT,
    TOO_SMALL,
    TOO_THIN,
)
from tessellatum.gui.i18n import translate
from tessellatum.gui.palette_inspector import swatch

SWATCH = 14


def reason_text(reason: str | None) -> str:
    """Why an edit wasn't made, in words (see ``core.edits.EditOutcome``)."""
    return {
        NO_REGION: translate("region_edits", "there's no region there now (a printed line or lettering)"),
        SAME_REGION: translate("region_edits", "the two are one region now"),
        SAME_COLOR: translate("region_edits", "the two are one color now"),
        NOT_TOUCHING: translate("region_edits", "the two regions don't touch now"),
        NOT_DIVIDED: translate("region_edits", "the line doesn't cut across a region"),
        TOO_SMALL: translate("region_edits", "a part would be smaller than the page's smallest region"),
        TOO_THIN: translate("region_edits", "a part would be too thin for the brush"),
        OUTSIDE_FRAME: translate("region_edits", "it's outside the picture's frame (Frame Picture)"),
    }.get(reason, translate("region_edits", "it can't be made on this page"))


@dataclass(frozen=True)
class EditRow:
    """An edit as the list shows it: what it does, and what became of it on the page shown (None: not made yet)."""

    kind: str
    rgb: tuple[int, int, int] | None
    applied: bool | None
    reason: str | None = None
    color_number: int | None = None  # the legend number the region has after it, if made
    color_name: str = ""

    def text(self, index: int) -> str:
        if self.kind == RECOLOR:
            what = translate("region_edits", "Recolor to {0}").format(hex_code(self.rgb))
        elif self.kind == MERGE:
            what = translate("region_edits", "Merge into the region beside it")
        elif self.kind == SPLIT:
            what = translate("region_edits", "Split along a line")
        elif self.kind == CHANGE_COLOR:
            what = translate("region_edits", "Change a color to {0}").format(hex_code(self.rgb))
        elif self.kind == MERGE_COLORS:
            what = translate("region_edits", "Merge a color into another")
        else:
            what = translate("region_edits", "Edit")
        if self.applied and self.color_number is not None:
            color = translate("region_edits", "color {0}").format(self.color_number)
            if self.color_name:
                color += f", {self.color_name}"
            what += f" ({color})"
        text = f"{index}. {what}"
        if self.applied is False:
            text += "\n" + translate("region_edits", "Not made: {0}").format(reason_text(self.reason))
        return text


class RegionEdits(QWidget):
    """The list of region edits (see the module's docstring)."""

    edit_chosen = Signal(int)  # a row picked: the edit's index
    edit_hovered = Signal(int)  # the pointer over a row: the edit's index; -1 as it leaves the rows
    remove_requested = Signal(int)  # Remove (or Delete) on a row: the edit's index
    clear_requested = Signal()
    back = Signal()  # Esc in the list

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("regionEdits")
        self.title = QLabel(translate("region_edits", "Region Edits"))
        self.title.setObjectName("detailTitle")
        self.summary = QLabel()
        self.summary.setProperty("role", "secondary")
        self.summary.setWordWrap(True)
        self.list = QListWidget()
        self.list.setObjectName("paletteList")
        self.list.setAccessibleName(translate("region_edits", "Region edits"))
        self.list.setIconSize(QSize(SWATCH, SWATCH))
        self.list.setWordWrap(True)
        self.list.setMaximumHeight(160)
        self.list.installEventFilter(self)
        self.list.setMouseTracking(True)  # for itemEntered: the row under the pointer, pointed out on the canvas
        self.list.viewport().installEventFilter(self)
        self.list.itemEntered.connect(lambda item: self.edit_hovered.emit(self.list.row(item)))
        self.remove_button = QPushButton(translate("region_edits", "Remove"))
        self.remove_button.setToolTip(translate("region_edits", "Take the edit picked away (Delete)"))
        self.clear_button = QPushButton(translate("region_edits", "Clear All"))
        self.clear_button.setToolTip(translate("region_edits", "Take every region edit away"))
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.clear_button)
        buttons.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 8)
        for widget in (self.title, self.summary, self.list):
            layout.addWidget(widget)
        layout.addLayout(buttons)
        self.list.currentRowChanged.connect(self._on_row)
        self.remove_button.clicked.connect(self._remove)
        self.clear_button.clicked.connect(self.clear_requested)
        self._rows: list[EditRow] = []
        self.show_edits([])

    def rows(self) -> list[EditRow]:
        return list(self._rows)

    def show_edits(self, rows: list[EditRow]) -> None:
        """List ``rows``, one per edit in order; hidden with none."""
        current = self.list.currentRow()
        blocked = self.list.blockSignals(True)
        self.list.clear()
        for index, row in enumerate(rows, start=1):
            item = QListWidgetItem(row.text(index))
            if row.rgb is not None:
                item.setIcon(swatch(QColor(*row.rgb), SWATCH, QColor(0, 0, 0, 80)))
            self.list.addItem(item)
        if 0 <= current < len(rows):
            self.list.setCurrentRow(current)
        self.list.blockSignals(blocked)
        self._rows = list(rows)
        missed = sum(1 for row in rows if row.applied is False)
        if missed:
            self.summary.setText(
                translate("region_edits", "1 edit isn't made on this page.") if missed == 1
                else translate("region_edits", "{0} edits aren't made on this page.").format(missed)
            )
        self.summary.setVisible(bool(missed))
        self.remove_button.setEnabled(self.list.currentRow() >= 0)
        self.clear_button.setEnabled(bool(rows))
        self.setVisible(bool(rows))

    def _on_row(self, row: int) -> None:
        self.remove_button.setEnabled(row >= 0)
        if row >= 0:
            self.edit_chosen.emit(row)

    def _remove(self) -> None:
        row = self.list.currentRow()
        if row >= 0:
            self.remove_requested.emit(row)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.list.viewport() and event.type() == QEvent.Leave:
            self.edit_hovered.emit(-1)
        if watched is self.list and event.type() == QEvent.ShortcutOverride and event.key() in (
            Qt.Key_Escape, Qt.Key_Delete
        ):
            event.accept()  # the list's own, before the window's Cancel (Esc) can take it
            return True
        if watched is self.list and event.type() == QEvent.KeyPress:
            if event.key() == Qt.Key_Escape:
                self.back.emit()
                return True
            if event.key() == Qt.Key_Delete:
                self._remove()
                return True
        return super().eventFilter(watched, event)
