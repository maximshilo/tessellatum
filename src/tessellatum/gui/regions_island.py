"""The region tools' island: the tools that change the page's regions by hand (see ``core.edits``), in a small bar
floating over the canvas while one of them is on, as the detail brush's are (``gui.brush_island``).

- **Recolor** paints the regions clicked, or dragged across, in the color chosen with the **Color** button: one of
  the legend's, or a color of the painter's own. Alt+click on the page takes a region's color instead.
- **Merge** joins a region to one beside it: a drag from the first into the second, which is outlined while the drag
  is over it.
- **Split** cuts a region along a line drawn across it.
- **Eraser** paints over the page to take away the edits made there (``[`` and ``]`` size it, as the detail brush).

**Show Edits** (on at first) outlines the regions edited and rings each edit not made, while the island is up.

The tools are the Edit menu's own commands (Edit > Regions), so a button and the menu always agree on which tool is
on. **Clear** takes every region edit away; **Done** turns the tools off, as the Regions button above the canvas does.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import QHBoxLayout, QMenu, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from tessellatum.core.color_names import hex_code
from tessellatum.gui.brush_island import FloatingIsland, divider
from tessellatum.gui.i18n import translate
from tessellatum.gui.palette_inspector import swatch

# The region tools' commands, in the island's order (``gui.actions``).
REGION_TOOL_COMMANDS = ("recolor_tool", "merge_tool", "split_region", "erase_edits")

SWATCH = 16


class RegionsIsland(FloatingIsland):
    """The region tools: a button for each tool (its command, ``commands[...]``), the color Recolor paints with
    (``color_button``, its menu ``color_menu`` filled by the window as it opens), Clear and Done.

    ``done`` is asked for by the Done button."""

    done = Signal()

    def __init__(self, commands, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("regionsIsland")
        self.setAccessibleName(translate("regions_island", "Region tools"))
        rows = QVBoxLayout(self)
        rows.setContentsMargins(6, 4, 6, 4)
        rows.setSpacing(4)
        layout = QHBoxLayout()
        layout.setSpacing(2)
        rows.addLayout(layout)
        for command_id in REGION_TOOL_COMMANDS:
            button = QToolButton()
            button.setObjectName("brushTool")
            button.setDefaultAction(commands[command_id])
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            button.setFocusPolicy(Qt.TabFocus)
            layout.addWidget(button)
            self.tool_buttons[command_id] = button
        lead = divider()
        layout.addWidget(lead)
        # The color, Clear and Done: beside the tools, or below them where the island is too wide for one row.
        rest = QWidget()
        first, layout = layout, QHBoxLayout(rest)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        first.addWidget(rest)
        second = QHBoxLayout()
        second.setSpacing(2)
        rows.addLayout(second)
        self.wrap(rest, lead, first, second)
        self.color_menu = QMenu(self)
        self.color_button = QToolButton()
        self.color_button.setObjectName("regionsColor")
        self.color_button.setMenu(self.color_menu)
        self.color_button.setPopupMode(QToolButton.InstantPopup)
        self.color_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.color_button.setIconSize(QSize(SWATCH, SWATCH))
        self.color_button.setFocusPolicy(Qt.TabFocus)
        self.color_button.setToolTip(translate("regions_island", "The color Recolor paints with: one of the legend's, "
                                                                 "or a color of your own; Alt+click a region on the "
                                                                 "page to take its color"))
        layout.addWidget(self.color_button)
        self.fold(self.color_button)
        layout.addWidget(divider())
        self.show_button = QToolButton()
        self.show_button.setObjectName("brushTool")
        self.show_button.setDefaultAction(commands["show_edits"])
        self.show_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.show_button.setFocusPolicy(Qt.TabFocus)
        layout.addWidget(self.show_button)
        self.fold(self.show_button)
        self._clear_command: QAction = commands["clear_edits"]
        self.clear_button = QToolButton()
        self.clear_button.setObjectName("brushClear")
        self.clear_button.setText(translate("regions_island", "Clear"))
        self.clear_button.setAccessibleName(translate("regions_island", "Clear every region edit"))
        self.clear_button.setToolTip(self._clear_command.toolTip())
        self.clear_button.setFocusPolicy(Qt.TabFocus)
        self.clear_button.clicked.connect(self._clear_command.trigger)
        self._clear_command.changed.connect(self._sync_clear)
        layout.addWidget(self.clear_button)
        self.clear_button.setToolButtonStyle(Qt.ToolButtonTextOnly)  # its name, where there's room
        self.fold(self.clear_button, "reset")
        self.done_button = QToolButton()
        self.done_button.setObjectName("brushDone")
        self.done_button.setText(translate("regions_island", "Done"))
        self.done_button.setAccessibleName(translate("regions_island", "Turn the region tools off"))
        self.done_button.setToolTip(translate("regions_island", "Turn the region tools off: a click picks a region "
                                                                "again"))
        self.done_button.setFocusPolicy(Qt.TabFocus)
        self.done_button.clicked.connect(self.done.emit)
        layout.addWidget(self.done_button)
        self.done_button.setToolButtonStyle(Qt.ToolButtonTextOnly)  # its name, where there's room
        self.fold(self.done_button, "done")
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.set_color(None)
        self._sync_clear()

    def set_color(self, rgb: tuple[int, int, int] | None, number: int | None = None) -> None:
        """Show the color Recolor paints with: ``rgb``, the legend's color ``number`` if it is one; None for none
        yet."""
        if rgb is None:
            self.color_button.setText(translate("regions_island", "Color"))
            self.color_button.setIcon(swatch(QColor(0, 0, 0, 0), SWATCH, QColor(0, 0, 0, 80)))
            self.color_button.setAccessibleName(translate("regions_island", "Color to paint with: none chosen"))
            return
        text = (translate("regions_island", "Color {0}").format(number) if number is not None else hex_code(rgb))
        self.color_button.setText(text)
        self.color_button.setIcon(swatch(QColor(*rgb), SWATCH, QColor(0, 0, 0, 80)))
        self.color_button.setAccessibleName(translate("regions_island", "Color to paint with: {0}").format(text))

    def _sync_clear(self) -> None:
        self.clear_button.setEnabled(self._clear_command.isEnabled())
