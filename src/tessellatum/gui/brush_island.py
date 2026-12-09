"""The detail brush's island: its tools in a small bar floating over the canvas while a brush is on.

The brushes (More Detail, Simpler, the Eraser, and Leave blank's Keep and Blank) are the Edit menu's own commands, so a button, the menu and the
shortcut always agree on which brush is on. The size is a slider, from the smallest brush to the largest on a log
scale so that a step is the same share of the brush at either end, with a dot beside it as large as the brush is
(within the island's height); [ and ] on the canvas move it too. Clear takes every stroke away, and Done turns the
brush off, as the Brush button above the canvas does.

A second row sets the brush's two strengths, 0 to ``MAX_STRENGTH`` steps each (see ``core.strokes``): how much a
stroke changes the regions and how much the smoothing of their edges, named for the brush on -- More Detail gives more
regions and less smoothing, Simpler fewer and more. The Eraser has no strength: it puts back what the app chose.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QBoxLayout,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tessellatum.core.strokes import DEFAULT_STRENGTH, MAX_STRENGTH, MORE, SIMPLER
from tessellatum.gui import theme
from tessellatum.gui.i18n import translate
from tessellatum.gui.theme import icons
from tessellatum.gui.theme.tokens import COLORS, LIGHT

# The slider's steps from the smallest brush to the largest.
SIZE_STEPS = 100

# The dot's diameter for the smallest brush and the largest, in pixels: as large as the island lets it be.
DOT_MIN, DOT_MAX = 3.0, 20.0

# The brushes' commands, in the island's order.
BRUSH_COMMANDS = ("brush_more", "brush_simpler", "brush_erase", "brush_keep", "brush_blank")


class SizeDot(QWidget):
    """A dot as large as the brush is, between ``DOT_MIN`` and ``DOT_MAX``: what the slider beside it sets."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._share = 0.0  # where the brush lies from the smallest (0) to the largest (1)
        self.setFixedSize(QSize(round(DOT_MAX) + 4, round(DOT_MAX) + 4))
        self.setFocusPolicy(Qt.NoFocus)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def set_share(self, share: float) -> None:
        self._share = min(max(share, 0.0), 1.0)
        self.update()

    def diameter(self) -> float:
        return DOT_MIN + (DOT_MAX - DOT_MIN) * self._share

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(self.palette().color(self.foregroundRole()))
        painter.setPen(QPen(color, 1))
        painter.setBrush(color)
        d = self.diameter()
        painter.drawEllipse(QRectF((self.width() - d) / 2, (self.height() - d) / 2, d, d))
        painter.end()


class FloatingIsland(QFrame):
    """A bar of tools floating over the top of the canvas (``follow``), in the middle: the detail brush's, or the
    region tools' (``gui.regions_island``). Its tool buttons, ``tool_buttons``, say their names where the canvas is
    wide enough, and show their icons alone where it isn't; where even that is too wide, so do its other buttons
    (``fold``: Clear, Done)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.tool_buttons: dict[str, QToolButton] = {}
        self._folding: list[tuple[QToolButton, Qt.ToolButtonStyle, str | None]] = []
        self._anchor: QWidget | None = None
        self._wrap: tuple[QWidget, QWidget, QBoxLayout, QBoxLayout] | None = None
        manager = theme.current()
        if manager is not None:
            manager.changed.connect(self._on_scheme_changed)  # a method: it stops with the island

    def _on_scheme_changed(self, _scheme: str) -> None:
        self._show_icons()

    def fold(self, button: QToolButton, icon: str | None = None) -> None:
        """Let ``button`` show ``icon`` (a key of ``icons.NAMES``; its own icon if None) alone, where the island is too
        wide even with its tools by their icons; it keeps the style it has now otherwise."""
        self._folding.append((button, button.toolButtonStyle(), icon))
        self._show_icons()

    def wrap(self, part: QWidget, lead: QWidget, first: QBoxLayout, second: QBoxLayout) -> None:
        """Let ``part``, at the end of the ``first`` row after the divider ``lead``, move down to the ``second`` row
        (and ``lead`` go), where the island is too wide even with every button by its icon."""
        self._wrap = (part, lead, first, second)

    def _set_wrapped(self, wrapped: bool) -> None:
        if self._wrap is None:
            return
        part, lead, first, second = self._wrap
        into = second if wrapped else first
        if into.indexOf(part) < 0:
            (first if wrapped else second).removeWidget(part)
            into.addWidget(part)
        lead.setVisible(not wrapped)
        self.layout().activate()

    def wrapped(self) -> bool:
        """Whether the island is on two rows, too narrow a place for one."""
        return self._wrap is not None and self._wrap[3].indexOf(self._wrap[0]) >= 0

    def _show_icons(self) -> None:
        manager = theme.current()
        colors = manager.colors() if manager is not None else COLORS[LIGHT]
        for button, _style, icon in self._folding:
            if icon is not None:
                button.setIcon(icons.icon(icon, colors))

    def follow(self, anchor: QWidget) -> None:
        """Float over the top of ``anchor`` (a widget beside it, in its parent), in the middle, a little below its
        edge, wherever the parent's layout moves it."""
        self._anchor = anchor
        anchor.installEventFilter(self)
        self.place()

    def place(self) -> None:
        """Over the anchor's top, in the middle; the tools by their icons alone if their names don't fit."""
        if self._anchor is None:
            return
        box = self._anchor.geometry()
        # Names; the tools by their icons; every button that can, by its icon; and that on two rows.
        for folded in range(4 if self._wrap is not None else 3):
            self._set_named(folded == 0)
            for button, style, _icon in self._folding:
                wanted = Qt.ToolButtonIconOnly if folded >= 2 else style
                if button.toolButtonStyle() != wanted:
                    button.setToolButtonStyle(wanted)
            self._set_wrapped(folded == 3)
            if self.sizeHint().width() <= box.width() - 16:
                break
        self.adjustSize()
        x = box.x() + max(0, (box.width() - self.width()) // 2)
        self.move(x, box.y() + 8)
        self.raise_()

    def _set_named(self, named: bool) -> None:
        style = Qt.ToolButtonTextBesideIcon if named else Qt.ToolButtonIconOnly
        for button in self.tool_buttons.values():
            if button.toolButtonStyle() != style:
                button.setToolButtonStyle(style)

    def named(self) -> bool:
        """Whether the tools' buttons say their names, rather than show their icons alone."""
        return all(b.toolButtonStyle() == Qt.ToolButtonTextBesideIcon for b in self.tool_buttons.values())

    def eventFilter(self, watched, event) -> bool:
        if watched is self._anchor and event.type() in (QEvent.Resize, QEvent.Move, QEvent.Show):
            self.place()
        return False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.place()


class BrushIsland(FloatingIsland):
    """The brush's tools: a button for each brush (its command, ``commands[...]``), a size slider between
    ``min_radius`` and ``max_radius`` (brush radii as shares of the picture's long edge), Clear and Done.

    ``radius_changed`` says the radius the slider was moved to; ``set_radius`` moves it without saying so. ``done`` is
    asked for by the Done button."""

    radius_changed = Signal(float)
    done = Signal()
    strengths_changed = Signal(int, int)  # the regions' and the smoothing's, as the painter picks them

    def __init__(self, commands, min_radius: float, max_radius: float, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("brushIsland")
        self.setAccessibleName(translate("brush_island", "Detail brush tools"))
        self._min, self._max = min_radius, max_radius
        rows = QVBoxLayout(self)
        rows.setContentsMargins(6, 4, 6, 4)
        rows.setSpacing(4)
        layout = QHBoxLayout()
        layout.setSpacing(2)
        rows.addLayout(layout)
        self.brush_buttons = self.tool_buttons
        for command_id in BRUSH_COMMANDS:
            button = QToolButton()
            button.setObjectName("brushTool")
            button.setDefaultAction(commands[command_id])
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            button.setFocusPolicy(Qt.TabFocus)
            layout.addWidget(button)
            self.brush_buttons[command_id] = button
        layout.addWidget(divider())
        self.dot = SizeDot()
        layout.addWidget(self.dot)
        self.size_slider = QSlider(Qt.Horizontal)
        self.size_slider.setObjectName("brushSize")
        self.size_slider.setRange(0, SIZE_STEPS)
        self.size_slider.setFixedWidth(110)
        self.size_slider.setAccessibleName(translate("brush_island", "Brush size"))
        self.size_slider.setToolTip(translate("brush_island", "How large the brush is; [ and ] on the canvas too"))
        self.size_slider.valueChanged.connect(self._on_slider)
        layout.addWidget(self.size_slider)
        layout.addWidget(divider())
        self._clear_command: QAction = commands["clear_strokes"]
        self.clear_button = QToolButton()
        self.clear_button.setObjectName("brushClear")
        self.clear_button.setText(translate("brush_island", "Clear"))
        self.clear_button.setAccessibleName(translate("brush_island", "Clear every detail stroke"))
        self.clear_button.setToolTip(self._clear_command.toolTip())
        self.clear_button.setFocusPolicy(Qt.TabFocus)
        self.clear_button.clicked.connect(self._clear_command.trigger)
        self._clear_command.changed.connect(self._sync_clear)
        layout.addWidget(self.clear_button)
        self.clear_button.setToolButtonStyle(Qt.ToolButtonTextOnly)  # its name, where there's room
        self.fold(self.clear_button, "reset")
        self.done_button = QToolButton()
        self.done_button.setObjectName("brushDone")
        self.done_button.setText(translate("brush_island", "Done"))
        self.done_button.setAccessibleName(translate("brush_island", "Turn the detail brush off"))
        self.done_button.setToolTip(translate("brush_island", "Turn the brush off: the left button moves the page again"))
        self.done_button.setFocusPolicy(Qt.TabFocus)
        self.done_button.clicked.connect(self.done.emit)
        layout.addWidget(self.done_button)
        self.done_button.setToolButtonStyle(Qt.ToolButtonTextOnly)  # its name, where there's room
        self.fold(self.done_button, "done")
        # The strengths: a label named for the brush on, and its steps.
        strengths = QHBoxLayout()
        strengths.setSpacing(6)
        rows.addLayout(strengths)
        self.strength_labels: list[QLabel] = []
        self.strength_groups: list[QButtonGroup] = []
        for which in range(2):
            label = QLabel()
            label.setObjectName("brushStrengthLabel")
            group = QButtonGroup(self)
            group.setExclusive(True)
            strengths.addWidget(label)
            steps = QHBoxLayout()
            steps.setSpacing(0)
            for value in range(MAX_STRENGTH + 1):
                button = QPushButton(str(value))
                button.setObjectName("segment")
                button.setCheckable(True)
                button.setFocusPolicy(Qt.TabFocus)
                button.setProperty("position", "first" if value == 0 else "last" if value == MAX_STRENGTH else "middle")
                group.addButton(button, value)
                steps.addWidget(button)
            group.button(DEFAULT_STRENGTH).setChecked(True)
            group.idClicked.connect(lambda _value: self.strengths_changed.emit(*self.strengths()))
            strengths.addLayout(steps)
            if which == 0:
                strengths.addSpacing(10)
            self.strength_labels.append(label)
            self.strength_groups.append(group)
        strengths.addStretch(1)
        self.set_kind(MORE)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._sync_clear()

    def strengths(self) -> tuple[int, int]:
        """The brush's strengths picked: the regions' steps and the smoothing's."""
        regions, smoothing = (group.checkedId() for group in self.strength_groups)
        return regions, smoothing

    def set_strengths(self, regions: int, smoothing: int) -> None:
        """Show the strengths picked, without ``strengths_changed``."""
        for group, value in zip(self.strength_groups, (regions, smoothing)):
            group.button(value).setChecked(True)

    def set_kind(self, kind: str | None) -> None:
        """Name the strengths for the brush ``kind`` that is on: what more steps of each do with it. The Eraser, Keep
        and Blank have none."""
        strong = kind in (MORE, SIMPLER)
        if kind == MORE:
            names = (translate("brush_island", "More regions"), translate("brush_island", "Less smoothing"))
        else:
            names = (translate("brush_island", "Fewer regions"), translate("brush_island", "More smoothing"))
        for label, group, name in zip(self.strength_labels, self.strength_groups, names):
            label.setText(name)
            label.setEnabled(strong)
            for value, button in enumerate(group.buttons()):
                button.setEnabled(strong)
                if value == 1:
                    steps = translate("brush_island", "{name}: 1 step a stroke").format(name=name)
                else:
                    steps = translate("brush_island", "{name}: {count} steps a stroke").format(name=name, count=value)
                button.setAccessibleName(steps)
                button.setToolTip(steps)

    def _sync_clear(self) -> None:
        self.clear_button.setEnabled(self._clear_command.isEnabled())

    def _share(self, radius: float) -> float:
        return math.log(radius / self._min) / math.log(self._max / self._min)

    def set_radius(self, radius: float) -> None:
        """Show the brush ``radius`` on the slider and the dot, without ``radius_changed``."""
        share = min(max(self._share(radius), 0.0), 1.0)
        self.size_slider.blockSignals(True)
        self.size_slider.setValue(round(share * SIZE_STEPS))
        self.size_slider.blockSignals(False)
        self.dot.set_share(share)

    def _on_slider(self, value: int) -> None:
        share = value / SIZE_STEPS
        self.dot.set_share(share)
        self.radius_changed.emit(self._min * (self._max / self._min) ** share)


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("brushDivider")
    line.setFrameShape(QFrame.VLine)
    line.setFixedWidth(9)
    return line
