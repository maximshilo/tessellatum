"""The region tools and the palette's edits, for the main window: recoloring, merging and splitting regions, a
color changed or merged everywhere, painting over regions, the edits' marks and list, the page without its
edits, and the edit commands' states (see ``core.edits``).

``EditController`` reads the window as its host: the commands, the panel (which keeps the edits, see
``ControlsPanel.add_edit``), the views, and the menus and the regions island the window lays out.
"""

from __future__ import annotations

import dataclasses
import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QCursor, QImage, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QMenu
from shiboken6 import isValid

from tessellatum.app.jobs import WITHOUT_EDITS as WITHOUT_EDITS_JOB
from tessellatum.app.exporting import color_label
from tessellatum.app.jobs import page_task
from tessellatum.core import edits as region_edits
from tessellatum.core import measures, pipeline
from tessellatum.core.color_names import hex_code
from tessellatum.core.edits import CHANGE_COLOR, MERGE, MERGE_COLORS, RECOLOR, SPLIT, RegionEdit
from tessellatum.core.painting import Version
from tessellatum.gui.actions import BRUSH_ACTIONS
from tessellatum.gui.i18n import term, translate
from tessellatum.gui.notifications import INFO
from tessellatum.gui.overlays import REGION_ALPHA, argb_image, highlight_image, highlight_pixels
from tessellatum.gui.paints_dialog import pick_color
from tessellatum.gui.palette_inspector import swatch
from tessellatum.gui.preview_widget import ANNOTATION, WITHOUT_EDITS
from tessellatum.gui.region_edits import EditRow
from tessellatum.gui.region_edits import reason_text as region_reason_text
from tessellatum.gui.regions_island import REGION_TOOL_COMMANDS

MERGE_MENU_REGIONS = 12  # the most regions Merge's menu lists, those sharing most edge
SPLIT_LINE_POINTS = 512  # the most points a split's line keeps
HINT_ALPHA = 70  # the tint over a region pointed out (a merge's neighbor, an edit's region): lighter than a pick's
PAINT_ALPHA = 200  # the regions a Recolor drag has crossed, in the color they're painted, until the page shows them
HINT_RING = 0.012  # the ring round where an edit not made was asked, as a share of the page's long edge
EDITS_ALPHA = 40  # Show Edits' tint over a region edited, under its outline: light, so the page reads through
SPLITTING_ALPHA = 120  # the tint over the parts a split line being drawn would make
SPLIT_PREVIEW_MS = 60  # the most often the parts a split line being drawn would make are worked out


def _on_page(points) -> bool:
    """Whether every one of ``points`` (shares of the page) lies on it: not an edit the frame leaves out."""
    return all(-1e-9 <= v <= 1 + 1e-9 for point in points for v in point)


def _thinned(points) -> tuple:
    """A split line's ``points``, at most ``SPLIT_LINE_POINTS`` of them: a long, slow drag's shape kept, its points
    thinned."""
    points = tuple(points)
    if len(points) > SPLIT_LINE_POINTS:
        step = len(points) / (SPLIT_LINE_POINTS - 1)
        points = tuple(points[round(i * step)] for i in range(SPLIT_LINE_POINTS - 1)) + (points[-1],)
    return points



class EditController:
    """The edits made on the page's regions and colors, and what the region tools do on the canvas."""

    def __init__(self, host) -> None:
        self.host = host
        self.repick: tuple[float, float] | None = None  # where to pick a region on the next page: an edit's
        self._missed_edits = 0  # how many edits the page shown couldn't make, to tell of more
        self._missed_marks: tuple[list, tuple[int, int]] = ([], (1, 1))  # where they were asked, and the page's size
        self._hinted = None  # the region pointed out (see hint)
        self._colors_as_paints_tip = ""  # the commands' own tooltips, before a reason is put before them (see wire)
        self._color_edit_tips: dict[str, str] = {}
        # The region tools.
        self._last_region_tool = REGION_TOOL_COMMANDS[0]  # the tool the Regions button turns on: the last one used
        self._paint: tuple[int, int, int] | None = None  # the color Recolor paints with
        self._painting: list[int] | None = None  # the regions a Recolor drag has crossed, while it lasts
        self._painted_at: tuple[float, float] | None = None  # where the drag was last
        # A Merge drag, while it lasts: the region it started in, the regions beside it it may join (free of printed
        # ink; None for a Shift-drag, which joins its whole color to the color of any region), and the one it would
        # join now, under the pointer.
        self._merging: tuple[int, set[int] | None] | None = None
        self._merge_into: int | None = None
        self._changing: int | None = None  # the legend color a Shift+click with Recolor changes, until it's let go
        # The edits made that the page shown doesn't have yet, shown at once over it (``_show_pending``): what they
        # change, its pixels, the split lines, and the edits they were shown for.
        self._pending_pixels: np.ndarray | None = None
        self._pending_lines: list = []
        self._pending_edits: tuple | None = None
        # The page without its region edits, while asked for: the view shown before it.
        self._before_without = None  # a view (``Version``, or another of the canvas's)
        # While a split line is drawn, the parts it would make, at most every SPLIT_PREVIEW_MS.
        self._split_drawn = None  # the line so far, as shares of the page
        self._split_boxes = None  # (the region map, its boxes), found once a page
        self._split_view = None  # the view it is drawn on
        self._split_timer = QTimer(host)
        self._split_timer.setSingleShot(True)
        self._split_timer.setInterval(SPLIT_PREVIEW_MS)
        self._split_timer.timeout.connect(self._show_split_preview)

    def wire_region_menus(self) -> None:
        """Connect the region picked's menus (Recolor, Merge) and the edits' list in the inspector to the edits: once
        the window has built them."""
        host = self.host
        host.recolor_menu.aboutToShow.connect(self._fill_recolor_menu)
        host.merge_menu.aboutToShow.connect(self._fill_merge_menu)
        host.merge_menu.hovered.connect(self._hint_merge)
        host.merge_menu.aboutToHide.connect(self.show_hint)
        host.region_edits.edit_chosen.connect(self._pick_edit)
        host.region_edits.remove_requested.connect(self.remove_edit)
        host.region_edits.clear_requested.connect(self.clear_edits)
        host.region_edits.edit_hovered.connect(self._hint_edit)

    def wire(self, commands) -> None:
        """Connect the edits' commands, the color menus, the regions island and the views' tools to the edits: once
        the window has built them."""
        host = self.host
        commands["recolor_region"].triggered.connect(lambda: self._popup_region_menu(host.recolor_menu))
        commands["merge_region"].triggered.connect(lambda: self._popup_region_menu(host.merge_menu))
        commands["clear_edits"].triggered.connect(self.clear_edits)
        host.change_color_menu.aboutToShow.connect(self._fill_change_color_menu)
        host.merge_color_menu.aboutToShow.connect(self._fill_merge_color_menu)
        host.inspector.color_selected.connect(lambda _index: self.sync_palette_commands())
        commands["use_colors_as_paints"].triggered.connect(self.use_colors_as_paints)
        self._colors_as_paints_tip = commands["use_colors_as_paints"].toolTip()
        self._color_edit_tips = {command_id: commands[command_id].toolTip()
                                 for command_id in ("change_color", "merge_color")}
        commands["change_color"].triggered.connect(lambda: self._popup_palette_menu(host.change_color_menu))
        commands["merge_color"].triggered.connect(lambda: self._popup_palette_menu(host.merge_color_menu))
        commands["merge_into_neighbor"].triggered.connect(self.merge_into_neighbor)
        host.regions_island.done.connect(self.region_tools_off)
        host.regions_island.color_menu.aboutToShow.connect(self._fill_paint_menu)
        commands["show_edits"].toggled.connect(lambda _on: self.show_edit_marks())
        host.controls.settings_changed.connect(lambda _settings: self.show_edit_marks())
        host.regions_button.clicked.connect(lambda on: self.region_tools_on() if on else self.region_tools_off())
        for command_id in REGION_TOOL_COMMANDS:
            commands[command_id].toggled.connect(lambda on, c=command_id: self._on_region_tool(c, on))
        for command_id in BRUSH_ACTIONS.values():
            # The brush and the region tools take the left button: one at a time.
            commands[command_id].toggled.connect(lambda on: on and self.region_tools_off())
        commands["without_edits"].toggled.connect(self._on_without_edits)
        for view in (host.preview, host.compare_view):
            view.peek.connect(self._on_peek)
        for view in (host.preview, host.compare_view):
            view.line_drawn.connect(self.split_along)
            view.line_moved.connect(lambda points, v=view: self._on_line_moved(v, points))
            view.tool_pressed.connect(self._on_tool_pressed)
            view.tool_moved.connect(self._on_tool_moved)
            view.tool_released.connect(self._on_tool_released)
            view.tool_dropped.connect(self._on_tool_dropped)
            view.mark_text = self.edit_mark_text

    def region_at_point(self, point) -> int | None:
        """The region of the page shown at ``point``, a share of the picture, or None."""
        page = self.host.current_page
        if page is None or page.model is None:
            return None
        ids = page.model.region_id_map
        x, y = region_edits.pixel_at(point, ids.shape[::-1])
        region = int(ids[y, x])
        return region if region >= 0 else None

    def _edit_reason(self) -> str | None:
        """Why the region picked can't be edited, or None if it can."""
        if self.host.current_page is None or self.host.current_page.model is None:
            return translate("main_window", "Make a page first: the edits change its regions.")
        if self.host._region is None:
            return translate("main_window", "Pick a region on the page first.")
        return None

    def sync_commands(self) -> None:
        self.sync_palette_commands()
        reason = self._edit_reason()
        for command_id in ("recolor_region", "merge_region", "merge_into_neighbor"):
            self.host.commands[command_id].setEnabled(reason is None)
        self.host.commands["clear_edits"].setEnabled(bool(self.host.controls.edits()))
        page = self.host.current_page is not None and self.host.current_page.model is not None
        if not page and self.region_tool() is not None:
            self.region_tools_off()
        for command_id in REGION_TOOL_COMMANDS:
            self.host.commands[command_id].setEnabled(page)
        self.host.regions_button.setEnabled(page)
        tip = self.host._regions_button_tip
        why = translate("main_window", "Make a page first: the edits change its regions.")
        self.host.regions_button.setToolTip(tip if page else why + " " + tip)

    def _palette_reason(self) -> str | None:
        """Why the page's colors can't be made the painter's paints, or None if they can."""
        if self.host.current_page is None or not len(self.host.current_page.palette_rgb):
            return translate("main_window", "Make a page first: its colors become your paints.")
        reason = self.host.controls.colors_from_reason()
        return None if reason is None else term(reason)

    def sync_palette_commands(self) -> None:
        if not isValid(self.host.inspector.list):
            return  # the window torn down: its palette is deleted before it
        command = self.host.commands["use_colors_as_paints"]
        reason = self._palette_reason()
        command.setEnabled(reason is None)
        command.setToolTip(self._colors_as_paints_tip if reason is None else f"{reason} {self._colors_as_paints_tip}")
        reason = self._color_edit_reason()
        for command_id, tip in self._color_edit_tips.items():
            self.host.commands[command_id].setEnabled(reason is None)
            self.host.commands[command_id].setToolTip(tip if reason is None else f"{reason} {tip}")
        for menu in (self.host.change_color_menu, self.host.merge_color_menu):
            menu.setEnabled(reason is None)

    def _color_edit_reason(self) -> str | None:
        """Why the color picked in the palette can't be changed or merged, or None if it can."""
        page = self.host.current_page
        if page is None or page.model is None:
            return translate("main_window", "Make a page first: the edits change its colors.")
        index = self.host.inspector.selected()
        if index is None or not 0 <= index < len(page.palette_rgb):
            return translate("main_window", "Pick a color in the palette first.")
        return None

    def _color_regions(self, index: int) -> list[int]:
        """The page's regions in legend color ``index``, the largest first."""
        model = self.host.current_page.model
        ids = model.region_id_map
        colors = np.asarray(model.region_color)
        sizes = np.bincount(ids[ids >= 0].ravel(), minlength=len(colors))[: len(colors)]
        regions = np.flatnonzero((colors == index) & (sizes > 0))
        return sorted(regions.tolist(), key=lambda region: (-int(sizes[region]), region))

    def _color_anchor(self, index: int) -> tuple[float, float] | None:
        """The point an edit names legend color ``index`` by: its largest region's (see ``edits.anchor``), most likely
        the same color on a page made again."""
        regions = self._color_regions(index)
        return region_edits.anchor(self.host.current_page.model.region_id_map, regions[0]) if regions else None

    def _popup_palette_menu(self, menu: QMenu) -> None:
        """Open ``menu``, of the color picked in the palette, beside it in the palette (or under the pointer)."""
        if self._color_edit_reason() is not None:
            return
        item = self.host.inspector._item(self.host.inspector.selected())
        if item is not None and self.host.inspector.list.isVisible():
            rect = self.host.inspector.list.visualItemRect(item)
            menu.popup(self.host.inspector.list.viewport().mapToGlobal(rect.bottomLeft()))
        else:
            menu.popup(QCursor.pos())

    def _fill_change_color_menu(self) -> None:
        """Change Color's menu, as it opens: as Recolor's, for the color picked in the palette."""
        index = self.host.inspector.selected()
        if self._color_edit_reason() is not None:
            self.host.change_color_menu.clear()
            return
        own = tuple(self.host.current_page.palette_rgb[index])
        self._fill_color_menu(self.host.change_color_menu, own, self.change_color, True,
                              translate("main_window", "Change Color"))

    def _fill_merge_color_menu(self) -> None:
        """Merge Color Into's menu, as it opens: the legend's other colors."""
        menu = self.host.merge_color_menu
        menu.clear()
        index = self.host.inspector.selected()
        if self._color_edit_reason() is not None:
            return
        page = self.host.current_page
        names = list(page.color_names)
        for other, rgb in enumerate(page.palette_rgb):
            if other == index:
                continue
            name = names[other] if other < len(names) else ""
            text = translate("main_window", "Color {0}").format(color_label(page, other)) + (f", {name}" if name else "")
            action = menu.addAction(swatch(QColor(*rgb), 16, QColor(0, 0, 0, 80)), text)
            action.triggered.connect(lambda _checked=False, c=other: self.merge_color(c))

    def change_color(self, rgb: tuple[int, int, int]) -> None:
        """Paint every region of the color picked in the palette in ``rgb``: an edit to undo, and the page made
        again."""
        if self._color_edit_reason() is None:
            self._change_color(self.host.inspector.selected(), rgb, repick=True)

    def _change_color(self, index: int, rgb, repick: bool = False) -> None:
        """Paint every region of legend color ``index`` in ``rgb`` (with ``repick``, its largest region picked on the
        page made again)."""
        point = self._color_anchor(index)
        if point is None:
            return
        rgb = tuple(int(v) for v in rgb)
        self._add_edit(RegionEdit(CHANGE_COLOR, (point,), rgb), point if repick else None,
                       translate("main_window", "Change Color"), (self._color_regions(index), rgb))

    def merge_color(self, into: int) -> None:
        """Make every region of the color picked in the palette legend color ``into``: an edit to undo, and the page
        made again."""
        if self._color_edit_reason() is None:
            self._merge_color(self.host.inspector.selected(), into, repick=True)

    def _merge_color(self, index: int, into: int, repick: bool = False) -> None:
        """Make every region of legend color ``index`` legend color ``into`` (with ``repick``, the largest region of
        ``into`` picked on the page made again)."""
        if into == index:
            return
        point, target = self._color_anchor(index), self._color_anchor(into)
        if point is None or target is None:
            return
        self._add_edit(RegionEdit(MERGE_COLORS, (point, target)), target if repick else None,
                       translate("main_window", "Merge Colors"),
                       (self._color_regions(index), tuple(self.host.current_page.palette_rgb[into])))

    def page_colors_as_paints(self) -> tuple:
        """The page's legend colors as paints, (name, RGB) each: named as the legend names them (a name the legend
        gives twice, with its hex)."""
        page = self.host.current_page
        names = list(page.color_names or [])
        rgbs = [tuple(int(v) for v in rgb) for rgb in page.palette_rgb]
        hexes = ["#{:02X}{:02X}{:02X}".format(*rgb) for rgb in rgbs]
        given = [names[i] if i < len(names) and names[i] else hexes[i] for i in range(len(rgbs))]
        twice = {name for name in given if given.count(name) > 1}
        return tuple((f"{name} {hexes[i]}" if name in twice and name != hexes[i] else name, rgbs[i])
                     for i, name in enumerate(given))

    def use_colors_as_paints(self) -> None:
        """The page's colors become the painter's paints and the colors of the next pages come from them: one
        palette for a series of pictures, one step to undo."""
        reason = self._palette_reason()
        if reason is not None:
            self.host._say(reason)
            return
        paints = self.page_colors_as_paints()
        self.host.controls.use_as_paints(paints)
        self.host._say(translate("main_window", "Your paints are this page's {count} colors: the next page takes its "
                                                "colors from them.").format(count=len(paints)))

    def _neighbor_to_merge(self, region: int) -> int | None:
        """The region beside ``region`` it shares the most edge with, free of printed lines (the lowest id of those
        sharing as much), or None."""
        model = self.host.current_page.model
        beside = region_edits.touching(model.region_id_map, region, model.printed_ink)
        if not beside:
            return None
        return min(beside, key=lambda other: (-beside[other], other))

    def merge_into_neighbor(self) -> None:
        """Join the region picked to the region beside it that it shares the most edge with: the fix for a region too
        thin, too small or with no number."""
        if self.host._region is None or self.host.current_page is None or self.host.current_page.model is None:
            return
        into = self._neighbor_to_merge(self.host._region)
        if into is None:
            self.host._say(translate("main_window", "No region beside it shares an edge free of printed lines."))
            return
        self.merge_region(into)

    def show_region_fix(self) -> None:
        """Beside the region picked, what the Analysis page found wrong with it, if it measured the page shown."""
        region, page = self.host._region, self.host.current_page
        measured = self.host.analysis.measures() if self.host.pages._analyzed is page and page is not None else None
        problem = None
        if region is not None and measured is not None:
            if region in set(measured.narrow.tolist()):
                problem = translate("main_window", "Nowhere as wide as the brush.")
            elif region in set(measured.small.tolist()):
                problem = translate("main_window", "Smaller than the page's smallest region.")
            elif region in set(measured.unlabeled.tolist()):
                problem = translate("main_window", "It has no number.")
        self.host.region_inspector.show_fix(problem)

    def region_tool(self) -> str | None:
        """The region tool on (its command's id), or None while they are off."""
        commands = self.host.commands
        return next((command_id for command_id in REGION_TOOL_COMMANDS if commands[command_id].isChecked()), None)

    def region_tools_on(self) -> None:
        """Turn the region tools on, the one used last (Recolor at first), if they can be."""
        command = self.host.commands[self._last_region_tool]
        if command.isEnabled():
            command.setChecked(True)
        self._show_region_tools()

    def region_tools_off(self) -> None:
        """Turn the region tools off: the left button picks a region and moves the page again."""
        for command_id in REGION_TOOL_COMMANDS:
            if self.host.commands[command_id].isChecked():
                self.host.commands[command_id].setChecked(False)
        self._show_region_tools()

    def _on_region_tool(self, command_id: str, on: bool) -> None:
        """Region tool ``command_id`` turned on (the others and the detail brush off) or off."""
        if on:
            for other in REGION_TOOL_COMMANDS:
                if other != command_id and self.host.commands[other].isChecked():
                    self.host.commands[other].setChecked(False)
            self.host.brushes.brush_off()
            self._last_region_tool = command_id
            if command_id == "recolor_tool":
                if self._paint is None:
                    self._choose_paint()
                self.host._say(translate("main_window", "Click a region, or drag across several, to paint them; "
                                                        "Shift+click paints its whole color; Alt+click takes a region's "
                                                        "color."))
            elif command_id == "merge_tool":
                self.host._say(translate("main_window", "Drag from a region into a region beside it to merge them; "
                                                        "Shift+drag merges its whole color into another."))
            elif command_id == "split_region":
                self.host._say(translate("main_window", "Draw a line across a region to split it; Space or the middle "
                                                        "button pans."))
            elif command_id == "erase_edits":
                self.host._say(translate("main_window", "Paint over edits to take them away; [ and ] size the eraser."))
        self._show_region_tools()

    def _show_region_tools(self) -> None:
        tool = self.region_tool()
        self.host.regions_button.setChecked(tool is not None)
        self.host.regions_island.setVisible(tool is not None)
        for view in (self.host.preview, self.host.compare_view):
            view.set_line_tool(tool == "split_region")
            view.set_region_tool(tool in ("recolor_tool", "merge_tool"))
        self.host.brushes.show_brush()  # the eraser is a brush on the canvas
        self.show_edit_marks()
        if (tool != "recolor_tool" and (self._painting is not None or self._changing is not None)) \
                or (tool != "merge_tool" and self._merging):
            self._on_tool_dropped()

    def _choose_paint(self) -> None:
        """The color Recolor paints with at first: the color picked in the palette, else the legend's first."""
        page = self.host.current_page
        if page is None or not len(page.palette_rgb):
            return
        index = self.host.inspector.selected()
        self.set_paint(page.palette_rgb[index if index is not None and index < len(page.palette_rgb) else 0])

    def set_paint(self, rgb) -> None:
        """Recolor paints with ``rgb`` from now on."""
        self._paint = tuple(int(v) for v in rgb)
        self.show_paint()

    def paint(self) -> tuple[int, int, int] | None:
        return self._paint

    def show_paint(self) -> None:
        """The color Recolor paints with, on the island: by its legend number on the page shown, if it has one."""
        page = self.host.current_page
        number = None
        if self._paint is not None and page is not None:
            number = next((color_label(page, index) for index, rgb in enumerate(page.palette_rgb) if tuple(rgb) == self._paint),
                          None)
        self.host.regions_island.set_color(self._paint, number)

    def _fill_paint_menu(self) -> None:
        """The island's Color menu, as it opens: the legend's colors (the one painted with checked), then a color of
        one's own, or the paints the legend doesn't have."""
        self._fill_color_menu(self.host.regions_island.color_menu, self._paint, self.set_paint, False,
                              translate("main_window", "Color to Paint With"))

    def _on_tool_pressed(self, point, modifiers) -> None:
        """The left button pressed on the page with Recolor on: a drag starts painting the regions it crosses; with
        Alt, the region's color is taken to paint with instead; with Shift, its whole color is painted, once let go.
        With Merge on, a drag starts from the region (with Shift, from its whole color)."""
        page = self.host.current_page
        if page is None or page.model is None:
            return
        if self.region_tool() == "merge_tool":
            self._start_merge(point, whole=bool(modifiers & Qt.ShiftModifier))
            return
        if self.region_tool() != "recolor_tool":
            return
        region = self.region_at_point(point)
        if modifiers & Qt.AltModifier:
            if region is not None:
                self.set_paint(page.model.palette_rgb[int(page.model.region_color[region])])
            return
        if self._paint is None:
            self._choose_paint()
        if modifiers & Qt.ShiftModifier:
            if region is not None and self._paint is not None:
                color = int(page.model.region_color[region])
                if tuple(int(v) for v in page.model.palette_rgb[color]) != self._paint:
                    self._changing = color
                    self.show_painting()
            return
        self._painting, self._painted_at = [], point
        self._paint_over(point)

    def _on_tool_moved(self, point, pressed: bool) -> None:
        if pressed and self._painting is not None and point is not None:
            self._paint_over(point)
        if pressed and self._merging is not None:
            self._merge_over(point)

    def _on_tool_released(self, point) -> None:
        """A Recolor drag ends: every region it crossed is recolored, one step to undo, and the page made again. A
        Merge drag ends: over a region beside the one it started in, that one joins it. A Shift+click with Recolor ends:
        its color is changed to the one painted with."""
        if self._merging is not None:
            self._end_merge(point)
            return
        if self._changing is not None:
            color, self._changing = self._changing, None
            self.show_painting()
            if self._paint is not None:
                self._change_color(color, self._paint)
            return
        if self._painting is None:
            return
        if point is not None:
            self._paint_over(point)
        regions, self._painting = self._painting, None
        page = self.host.current_page
        if regions and page is not None and page.model is not None and self._paint is not None:
            ids = page.model.region_id_map
            edits = tuple(self._on_picture(RegionEdit(RECOLOR, (region_edits.anchor(ids, region),), self._paint))
                          for region in regions)
            label = (translate("main_window", "Recolor Region") if len(edits) == 1
                     else translate("main_window", "Recolor Regions"))
            self.repick = None
            self.host.controls.set_edits((*self.host.controls.edits(), *edits), label)
            self._show_pending(regions, self._paint)
            self.sync_commands()
            self.host.pages.generate_after_stroke()
        self.show_painting()

    def _on_tool_dropped(self) -> None:
        """A drag dropped (Esc): nothing is painted or merged."""
        self._painting = self._changing = None
        self.show_painting()
        self._merging = self._merge_into = None
        self._show_merging()

    def _edit_marks(self) -> tuple[list, list]:
        """What Show Edits marks on the page shown: the footprints of the edits made (``edits.Footprint``) and, for
        each edit not made, (its point, as shares of the page; the reason), of the edits the painter still has."""
        page = self.host.current_page
        if page is None or page.model is None or self.region_tool() is None \
                or not self.host.commands["show_edits"].isChecked():
            return [], []
        model = page.model
        kept = set(self.page_edits())
        made, missed = [], []
        for index, edit in enumerate(model.handling.edits):
            if edit not in kept or index >= len(model.edit_outcomes):
                continue
            outcome = model.edit_outcomes[index]
            footprint = model.edit_footprints[index] if index < len(model.edit_footprints) else None
            if outcome.applied and footprint is not None:
                made.append(footprint)
            elif not outcome.applied:
                missed.append((edit.points[len(edit.points) // 2] if edit.kind == SPLIT else edit.points[0],
                               outcome.reason))
        return made, missed

    def show_edit_marks(self) -> None:
        """Show Edits, while the region tools are on: each region edited outlined in the accent, and each edit not
        made ringed at its point. Drawn over the page, never into it."""
        if not hasattr(self.host, "regions_island"):
            return  # not while the window is made
        made, missed = self._edit_marks()
        image, marks, size = None, [], (1, 1)
        page = self.host.current_page
        if page is not None and page.model is not None:
            h, w = page.model.region_id_map.shape
            size = (w, h)
        accent = self.host.palette().color(QPalette.Highlight)
        if made:
            h, w = size[1], size[0]
            inside = np.zeros((h, w), dtype=bool)
            edge = np.zeros((h, w), dtype=bool)
            for footprint in made:
                mask = np.pad(footprint.mask, 1).astype(np.uint8)
                rim = (mask - cv2.erode(mask, np.ones((3, 3), np.uint8)))[1:-1, 1:-1].astype(bool)
                fh, fw = footprint.mask.shape
                box = (slice(footprint.top, footprint.top + fh), slice(footprint.left, footprint.left + fw))
                inside[box] |= footprint.mask
                edge[box] |= rim
            rgb = (accent.red(), accent.green(), accent.blue())
            pixels = np.zeros((h, w), dtype=np.uint32)
            pixels[inside] = np.uint32((EDITS_ALPHA << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2])
            pixels[edge] = np.uint32((255 << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2])
            image = argb_image(pixels)
        if missed:
            path = QPainterPath()
            ring = max(4.0, HINT_RING * max(size))
            for (x, y), _reason in missed:
                path.addEllipse(QPointF(x * size[0], y * size[1]), ring, ring)
            for color, width in ((QColor(255, 255, 255), 4), (accent, 2)):  # light under dark: seen on any page
                pen = QPen(color, width, Qt.DashLine if color != QColor(255, 255, 255) else Qt.SolidLine)
                pen.setCosmetic(True)
                marks.append((path, pen, QBrush(Qt.NoBrush)))
        self._missed_marks = (missed, size)
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "edits", image)
            view.set_marks("edits", marks, size)

    def edit_marks(self) -> tuple[int, int]:
        """How many edits Show Edits outlines, made, and rings, not made, on the page shown."""
        made, missed = self._edit_marks()
        return len(made), len(missed)

    def edit_mark_text(self, x: float, y: float) -> str | None:
        """Why the edit ringed at (``x``, ``y``), shares of the page, wasn't made: Show Edits' tip."""
        missed, size = self._missed_marks
        ring = max(4.0, HINT_RING * max(size))
        for (px, py), reason in missed:
            if math.hypot((px - x) * size[0], (py - y) * size[1]) <= ring * 1.5:
                return translate("main_window", "Not made: {reason}.").format(reason=region_reason_text(reason))
        return None

    def erase_edits(self, points, radius: float) -> None:
        """The region tools' eraser painted along ``points`` (shares of the page), ``radius`` (a share of its long
        edge) round: every edit whose footprint it touches taken away -- one made, the pixels it changed; one not made
        (or not on the page shown yet), its point or line -- one step to undo, and the page made again."""
        page = self.host.current_page
        painted = tuple(self.host.controls.edits())
        edits = self.page_edits()  # where they are on the page
        if page is None or page.model is None or not edits:
            return
        model = page.model
        h, w = model.region_id_map.shape
        stroke = np.zeros((h, w), dtype=np.uint8)
        reach = max(1, round(radius * max(w, h)))
        pixels = [region_edits.pixel_at(point, (w, h)) for point in points]
        for x, y in pixels:
            cv2.circle(stroke, (x, y), reach, 1, -1)
        if len(pixels) > 1:
            cv2.polylines(stroke, [np.array(pixels, dtype=np.int32).reshape(-1, 1, 2)], False, 1, 2 * reach)
        stroke = stroke.astype(bool)
        made = tuple(model.handling.edits)
        known = edits[: len(made)] == made
        kept = []
        for index, (edit, as_painted) in enumerate(zip(edits, painted)):
            footprint = model.edit_footprints[index] if known and index < len(model.edit_footprints) else None
            if footprint is not None:
                hit = footprint.touches(stroke)
            elif not _on_page(edit.points):
                hit = False  # outside the frame: nothing of it on the page to erase
            elif edit.kind == SPLIT:
                hit = bool((region_edits.split_line(edit.points, (w, h)) & stroke).any())
            else:
                hit = any(stroke[y, x] for x, y in (region_edits.pixel_at(p, (w, h)) for p in edit.points))
            if not hit:
                kept.append(as_painted)
        if len(kept) == len(edits):
            return  # no edit there: nothing to undo
        self.host.controls.set_edits(tuple(kept), translate("main_window", "Erase Region Edits"))
        self.sync_commands()
        self.host.pages.generate_after_stroke()

    def _start_merge(self, point, whole: bool = False) -> None:
        """A Merge drag starts in the region at ``point``: the regions it may join are those it touches along an edge
        free of printed ink. With ``whole`` (Shift), its whole color joins the color of any region of another."""
        region = self.region_at_point(point)
        if region is None:
            return
        model = self.host.current_page.model
        beside = None if whole else set(region_edits.touching(model.region_id_map, region, model.printed_ink))
        self._merging = (region, beside)
        self._merge_into = None
        self._show_merging()

    def _merge_over(self, point) -> None:
        """The Merge drag over ``point`` (None off the page): the region there outlined if the drag may join it (for
        a Shift-drag, every region of its color)."""
        region, beside = self._merging
        under = None if point is None else self.region_at_point(point)
        if beside is None:
            colors = self.host.current_page.model.region_color
            into = under if under is not None and colors[under] != colors[region] else None
            refused = False  # over its own color: nothing to join yet, not a refusal
        else:
            into = under if under in beside else None
            refused = under is not None and under != region and into is None
        cursor = Qt.ForbiddenCursor if refused else Qt.PointingHandCursor if into is not None else None
        for view in (self.host.preview, self.host.compare_view):
            view.set_tool_cursor(cursor)
        if into != self._merge_into:
            self._merge_into = into
            if beside is None:
                self._show_merge_target(into)
            else:
                self.show_hint(into)

    def _end_merge(self, point) -> None:
        """The Merge drag let go at ``point``: over a region it may join, the region it started in joins it (for a
        Shift-drag, its color joins that region's), one step to undo, and the page made again; anywhere else,
        nothing."""
        if point is not None:
            self._merge_over(point)
        (region, beside), into = self._merging, self._merge_into
        self._merging = self._merge_into = None
        self._show_merging()
        if into is None:
            return
        if beside is None:
            colors = self.host.current_page.model.region_color
            self._merge_color(int(colors[region]), int(colors[into]))
            return
        ids = self.host.current_page.model.region_id_map
        target = region_edits.anchor(ids, into)
        self._add_edit(RegionEdit(MERGE, (region_edits.anchor(ids, region), target)), None,
                       translate("main_window", "Merge Regions"), ([region], self._region_rgb(into)))

    def _show_merging(self) -> None:
        """The region a Merge drag started in, tinted as the region picked is (for a Shift-drag, every region of its
        color); nothing once the drag ends."""
        image = rect = None
        if self._merging is not None and self.host.current_page is not None:
            region, beside = self._merging
            if beside is None:
                model = self.host.current_page.model
                image = self._color_overlay(int(model.region_color[region]), REGION_ALPHA)
            else:
                image, rect = self.host._region_overlay(region, REGION_ALPHA)
        else:
            self.show_hint()
            self._show_merge_target(None)
            for view in (self.host.preview, self.host.compare_view):
                view.set_tool_cursor(None)
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "merging", image, rect=rect)

    def _color_overlay(self, color: int, tint: int) -> QImage:
        """Every region of legend color ``color`` on the page shown, tinted at ``tint`` and outlined in the accent."""
        model = self.host.current_page.model
        mask = measures.color_mask(model.region_id_map, model.region_color, color)
        accent = self.host.palette().color(QPalette.Highlight)
        return highlight_image(mask, (accent.red(), accent.green(), accent.blue()), False, tint=tint, edge=2)

    def _show_merge_target(self, region: int | None) -> None:
        """The color a Shift-drag with Merge would join, every region of it pointed out (lighter than the color it
        started in); None takes it away."""
        image = None
        if region is not None and self.host.current_page is not None and self.host.current_page.model is not None:
            image = self._color_overlay(int(self.host.current_page.model.region_color[region]), HINT_ALPHA)
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "merge target", image)

    def merging(self) -> tuple[int | None, int | None]:
        """The region a Merge drag under way started in and the region it would join now (None, None with none)."""
        return (None, None) if self._merging is None else (self._merging[0], self._merge_into)

    def _paint_over(self, point) -> None:
        """The regions from where the drag was to ``point`` added to those it paints: every one the way crosses, but
        those of the color painted with already."""
        page = self.host.current_page
        ids = page.model.region_id_map
        h, w = ids.shape
        (x0, y0), (x1, y1) = (region_edits.pixel_at(p, (w, h)) for p in (self._painted_at or point, point))
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        xs = np.rint(np.linspace(x0, x1, steps + 1)).astype(int)
        ys = np.rint(np.linspace(y0, y1, steps + 1)).astype(int)
        self._painted_at = point
        added = False
        colors = page.model.region_color
        for region in dict.fromkeys(ids[ys, xs].tolist()):
            if region < 0 or region in self._painting:
                continue
            if tuple(page.model.palette_rgb[int(colors[region])]) == self._paint:
                continue
            self._painting.append(region)
            added = True
        if added:
            self.show_painting()

    def show_painting(self) -> None:
        """The regions a Recolor drag has crossed (with Shift, every region of the color clicked), tinted in the color
        they're painted, over the page."""
        page = self.host.current_page
        image = None
        if page is not None and page.model is not None and self._paint is not None:
            mask = None
            if self._changing is not None:
                mask = measures.color_mask(page.model.region_id_map, page.model.region_color, self._changing)
            elif self._painting:
                mask = np.isin(page.model.region_id_map, self._painting)
            if mask is not None:
                image = highlight_image(mask, self._paint, False, tint=PAINT_ALPHA, edge=1)
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "painting", image)

    def painting(self) -> list[int] | None:
        """The regions the Recolor drag under way has crossed, or None with no drag."""
        return None if self._painting is None else list(self._painting)

    def changing(self) -> int | None:
        """The legend color a Shift+click with Recolor will change once let go, or None."""
        return self._changing

    def _on_line_moved(self, view, points) -> None:
        """A split line drawn so far (None once it ends): the parts it would make shown, soon."""
        self._split_view = view
        self._split_drawn = points
        if points is None:
            self._split_timer.stop()
            self._show_split_preview()
        elif not self._split_timer.isActive():
            self._split_timer.start()

    def _show_split_preview(self) -> None:
        """The parts the split line being drawn would make, each tinted, the one after the other in another tint; a
        line that would be refused shown red, its reason beside the pointer. Nothing once the line ends."""
        page, points = self.host.current_page, self._split_drawn
        image = rect = None
        refused = None
        if points is not None and page is not None and page.model is not None and len(points) >= 2:
            model = page.model
            ids = model.region_id_map
            if self._split_boxes is None or self._split_boxes[0] is not ids:
                self._split_boxes = (ids, region_edits.region_boxes(ids))
            min_area_px, min_width_px = pipeline.paintable_limits(model)
            preview = region_edits.split_preview(ids, _thinned(points), min_area_px, min_width_px,
                                                 self._split_boxes[1])
            if preview.region is not None:
                accent = self.host.palette().color(QPalette.Highlight)
                other = QColor.fromHsv((accent.hsvHue() + 180) % 360, accent.hsvSaturation(), accent.value())
                tints = [np.uint32((SPLITTING_ALPHA << 24) | (c.red() << 16) | (c.green() << 8) | c.blue())
                         for c in (accent, other)]
                parts = preview.parts
                pixels = np.zeros(parts.shape, dtype=np.uint32)
                for number in range(1, int(parts.max()) + 1):
                    pixels[parts == number] = tints[(number - 1) % 2]
                image = argb_image(pixels)
                ph, pw = parts.shape
                rect = self.host._page_rect((preview.left, preview.top, preview.left + pw, preview.top + ph))
            elif preview.reason != region_edits.NOT_DIVIDED:  # not across a region yet: nothing to say
                refused = translate("main_window", "Can't split here: {reason}.").format(
                    reason=region_reason_text(preview.reason))
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "splitting", image, rect=rect)
        view = self._split_view
        if view is not None:
            view.set_line_refused(refused)

    def split_preview_shown(self) -> bool:
        """Whether the parts a split line being drawn would make are shown."""
        return self.host.preview.overlay(ANNOTATION, "splitting") is not None

    def without_edits_key(self):
        """The result key of the page shown made without its region edits; None with no edits on it."""
        made = self.host.document.result_settings()
        if made is None or not made.edits or self.host.current_page is None:
            return None
        return self.host.pages.result_key(dataclasses.replace(made, edits=()))

    def _on_peek(self, held: bool) -> None:
        """\\ held on the canvas (or let go): the page without its edits shown while it is."""
        if held and self.without_edits_key() is None:
            return  # no edits: nothing to compare with
        self.host.commands["without_edits"].setChecked(held)

    def _on_without_edits(self, on: bool) -> None:
        """Page Without Edits turned on: the page shown made without its region edits shown in its place, kept with
        the results or made once (its regions are cached: only the numbers and the drawing run); off, the page
        again."""
        if not on:
            self._hide_without_edits()
            return
        key = self.without_edits_key()
        if key is None:
            self.host._say(translate("main_window", "The page has no region edits to compare with."))
            self.host.commands["without_edits"].setChecked(False)
            return
        entry = self.host.results.get(key)
        if entry is not None:
            self.show_without_edits(entry.page)
            return
        if self.host.jobs.is_running(WITHOUT_EDITS_JOB):
            return  # it shows when made
        made = dataclasses.replace(self.host.document.result_settings(), edits=())
        image = self.host.current_image_bgr
        params, style, handling = made.difficulty_params(), made.page_style(), made.handling()
        long_edge = pipeline.working_long_edge(image, params, handling, style.paper_format)
        shown = self._before_without_version()
        self.host.jobs.start(WITHOUT_EDITS_JOB, page_task(image, params, long_edge, style, handling, versions=(shown,)),
                        label=translate("main_window", "The page without its edits at {long_edge} px").format(
                            long_edge=long_edge),
                        context=key)
        self.host._say(translate("main_window", "Making the page without its region edits…"))

    def _before_without_version(self) -> Version:
        shown = self.host.preview.view() if self._before_without is None else self._before_without
        return shown if isinstance(shown, Version) else Version.PAGE

    def show_without_edits(self, page) -> None:
        if self.host.preview.view() != WITHOUT_EDITS:
            self._before_without = self.host.preview.view()
        self.host.preview.set_view_image(WITHOUT_EDITS, page.image(self._before_without_version()))
        self.host.preview.show_version(WITHOUT_EDITS)
        self.host._say(translate("main_window", "The page without its region edits."))

    def _hide_without_edits(self) -> None:
        if self.host.preview.view() == WITHOUT_EDITS:
            self.host.preview.show_version(self._before_without if self._before_without is not None else Version.PAGE)
        self.host.preview.set_view_image(WITHOUT_EDITS, None)
        self._before_without = None

    def without_edits_shown(self) -> bool:
        """Whether the canvas shows the page without its region edits."""
        return self.host.preview.view() == WITHOUT_EDITS

    def split_along(self, points) -> None:
        """A line drawn with the split tool, its points as shares of the page: the region it cuts across split along
        it, an edit to undo, and the page made again."""
        points = _thinned(points)
        try:
            edit = RegionEdit(SPLIT, points)
        except ValueError:
            return
        self._add_edit(edit, None, translate("main_window", "Split Region"), ((), None, points))

    def _popup_region_menu(self, menu: QMenu) -> None:
        """Open ``menu``, of the region picked, over that region on the canvas (or the canvas's middle)."""
        if self.host._region is None or self.host.current_page is None:
            return
        view = self.host.preview
        viewport = view.viewport()
        at = viewport.rect().center()
        stats = self.host._region_stats()
        if stats is not None and view.has_page():
            center = view.mapFromScene(self.host._page_rect(stats.box(self.host._region)).center())
            if viewport.rect().contains(center):
                at = center
        menu.popup(viewport.mapToGlobal(at))

    def _fill_color_menu(self, menu: QMenu, current, chosen, own_disabled: bool, title: str) -> None:
        """Fill ``menu`` with the legend's colors (``current``, an RGB, checked; with ``own_disabled``, not to be
        chosen), then a color of one's own, or the paints the legend doesn't have when the colors are the paints alone,
        unmixed: each calls ``chosen`` with its RGB. ``title`` names the color dialog."""
        menu.clear()
        page = self.host.current_page
        if page is None or page.model is None:
            return
        names = list(page.color_names)
        for index, rgb in enumerate(page.palette_rgb):
            name = names[index] if index < len(names) else ""
            text = translate("main_window", "Color {0}").format(color_label(page, index)) + (f", {name}" if name else "")
            action = menu.addAction(swatch(QColor(*rgb), 16, QColor(0, 0, 0, 80)), text)
            action.setCheckable(True)
            mine = current is not None and tuple(rgb) == tuple(current)
            action.setChecked(mine)
            action.setEnabled(not (mine and own_disabled))
            action.triggered.connect(lambda _checked=False, c=tuple(rgb): chosen(c))
        menu.addSeparator()
        snapshot = self.host.controls.snapshot()
        paints = snapshot.paints_used()
        if paints and not snapshot.mix:
            # The page's colors are the painter's paints: a recolor is to one of them.
            shown = {tuple(rgb) for rgb in page.palette_rgb}
            others = [(name, rgb) for name, rgb in paints if tuple(rgb) not in shown]
            for name, rgb in others:
                action = menu.addAction(swatch(QColor(*rgb), 16, QColor(0, 0, 0, 80)), name or hex_code(rgb))
                action.triggered.connect(lambda _checked=False, c=tuple(rgb): chosen(c))
            if not others:
                menu.addAction(translate("main_window", "Every paint is in the legend")).setEnabled(False)
        else:
            other = menu.addAction(translate("main_window", "Other Color…"))
            other.setToolTip(translate("main_window", "A color of your own, added to the legend"))

            def pick() -> None:
                rgb = pick_color(self.host, tuple(current) if current is not None else (128, 128, 128), title)
                if rgb is not None:
                    chosen(rgb)

            other.triggered.connect(pick)

    def _fill_recolor_menu(self) -> None:
        """Recolor's menu, as it opens: the legend's colors (the region's own checked), then a color of one's own,
        or the paints the legend doesn't have when the colors are the paints alone, unmixed."""
        page, region = self.host.current_page, self.host._region
        if page is None or page.model is None or region is None:
            self.host.recolor_menu.clear()
            return
        own = page.model.palette_rgb[int(page.model.region_color[region])]
        self._fill_color_menu(self.host.recolor_menu, own, self.recolor_region, True,
                              translate("main_window", "Recolor Region"))

    def _fill_merge_menu(self) -> None:
        """Merge's menu, as it opens: the regions beside the one picked, those it shares most edge with first; never
        across a printed line."""
        menu = self.host.merge_menu
        menu.clear()
        page, region = self.host.current_page, self.host._region
        if page is None or page.model is None or region is None:
            return
        model = page.model
        beside = region_edits.touching(model.region_id_map, region, model.printed_ink)
        names = list(page.color_names)
        for other, _edge in sorted(beside.items(), key=lambda item: (-item[1], item[0]))[:MERGE_MENU_REGIONS]:
            color = int(model.region_color[other])
            name = names[color] if color < len(names) else ""
            text = translate("main_window", "Region {0}: color {1}").format(other, color + 1) + (
                f", {name}" if name else "")
            action = menu.addAction(swatch(QColor(*model.palette_rgb[color]), 16, QColor(0, 0, 0, 80)), text)
            action.setData(int(other))  # the region it names, pointed out on the canvas as the entry is hovered
            action.triggered.connect(lambda _checked=False, r=other: self.merge_region(r))
        if not beside:
            menu.addAction(translate("main_window", "No region beside it shares an edge free of printed "
                                                    "lines")).setEnabled(False)

    def recolor_region(self, rgb: tuple[int, int, int]) -> None:
        """Paint the region picked in ``rgb``: an edit to undo, and the page made again."""
        page, region = self.host.current_page, self.host._region
        if page is None or page.model is None or region is None:
            return
        point = region_edits.anchor(page.model.region_id_map, region)
        rgb = tuple(int(v) for v in rgb)
        self._add_edit(RegionEdit(RECOLOR, (point,), rgb), point, translate("main_window", "Recolor Region"),
                       ([region], rgb))

    def merge_region(self, into: int) -> None:
        """Join the region picked to ``into``, a region beside it: an edit to undo, and the page made again."""
        page, region = self.host.current_page, self.host._region
        if page is None or page.model is None or region is None or into == region:
            return
        ids = page.model.region_id_map
        target = region_edits.anchor(ids, into)
        self._add_edit(RegionEdit(MERGE, (region_edits.anchor(ids, region), target)), target,
                       translate("main_window", "Merge Regions"), ([region], self._region_rgb(into)))

    def page_edits(self) -> tuple:
        """The region edits where they are on the page (see ``core.framing``): as the page was made with them, in
        order; one outside the frame has a point off the page."""
        return self.host.controls.framing().framed_edits(tuple(self.host.controls.edits()))

    def page_strokes(self) -> tuple:
        """The detail strokes where they are on the page, as the page was made with them; those off it left out."""
        return self.host.controls.framing().framed_strokes(tuple(self.host.controls.strokes()))

    def _on_picture(self, edit: RegionEdit) -> RegionEdit:
        """``edit``, made on the page, as the document keeps it: its points on the picture (see ``core.framing``)."""
        framing = self.host.controls.framing()
        if framing.is_identity:
            return edit
        return RegionEdit(edit.kind, framing.kept_on_picture(edit.points), edit.rgb)

    def _add_edit(self, edit: RegionEdit, repick, label: str, shown: tuple = ()) -> None:
        """Add ``edit`` (``label`` to undo), shown at once as ``shown`` says (``_show_pending``'s arguments), and
        make the page again, the region at ``repick`` picked on it."""
        self.repick = repick
        self.host.controls.add_edit(self._on_picture(edit), label)
        if shown:
            self._show_pending(*shown)
        self.sync_commands()
        self.host.pages.generate_after_stroke()

    def _region_rgb(self, region: int) -> tuple[int, int, int]:
        model = self.host.current_page.model
        return tuple(int(v) for v in model.palette_rgb[int(model.region_color[region])])

    def _show_pending(self, regions=(), rgb=None, line=None) -> None:
        """Show what an edit just made changes, over the page shown, until the page made with it is shown:
        ``regions`` (of the page shown) tinted in ``rgb``, what they become, or a split's ``line`` (shares of the
        page). Added to what edits made before it, still waiting, show."""
        page = self.host.current_page
        if page is None or page.model is None:
            return
        ids = page.model.region_id_map
        if self._pending_pixels is None or self._pending_pixels.shape != ids.shape:
            self._pending_pixels = np.zeros(ids.shape, dtype=np.uint32)
        if len(regions) and rgb is not None:
            pixels = highlight_pixels(np.isin(ids, list(regions)), tuple(rgb), False, tint=PAINT_ALPHA, edge=1)
            shown = pixels != 0
            self._pending_pixels[shown] = pixels[shown]
        if line:
            self._pending_lines.append(tuple(line))
        self._pending_edits = tuple(self.host.controls.edits())
        image = argb_image(self._pending_pixels) if self._pending_pixels.any() else None
        size = (ids.shape[1], ids.shape[0])
        marks = []
        for points in self._pending_lines:
            path = QPainterPath(QPointF(points[0][0] * size[0], points[0][1] * size[1]))
            for x, y in points[1:]:
                path.lineTo(QPointF(x * size[0], y * size[1]))
            for color, width in ((QColor(255, 255, 255), 4), (QColor(0, 0, 0), 2)):  # as the line was drawn
                pen = QPen(color, width)
                pen.setCosmetic(True)
                marks.append((path, pen, QBrush(Qt.NoBrush)))
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "pending", image)
            view.set_marks("pending", marks, size)

    def pending(self) -> bool:
        """Whether edits the page shown doesn't have yet are shown over it."""
        return self._pending_edits is not None

    def clear_pending(self) -> None:
        self._pending_pixels, self._pending_lines, self._pending_edits = None, [], None
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "pending", None)
            view.set_marks("pending", [], (1, 1))

    def drop_stale_pending(self) -> None:
        """The edits changed otherwise than by adding to them (undo, remove, clear, erase): what was shown at once for
        them goes."""
        if self._pending_edits is None:
            return
        edits = tuple(self.host.controls.edits())
        if edits[: len(self._pending_edits)] != self._pending_edits:
            self.clear_pending()

    def remove_edit(self, index: int) -> None:
        """Take region edit ``index`` away: one step to undo, and the page made again."""
        edits = list(self.host.controls.edits())
        if not 0 <= index < len(edits):
            return
        del edits[index]
        self.host.controls.set_edits(tuple(edits), translate("main_window", "Remove Region Edit"))
        self.sync_commands()
        self.host.pages.generate_after_stroke()

    def clear_edits(self) -> None:
        """Take every region edit away: one step to undo, and the page made again."""
        if not self.host.controls.edits():
            return
        self.host.controls.set_edits((), translate("main_window", "Clear Region Edits"))
        self.sync_commands()
        self.host.pages.generate_after_stroke()

    def _hint_merge(self, action) -> None:
        """An entry of Merge's menu hovered (or moved to with the arrow keys): its region pointed out."""
        region = action.data()
        self.show_hint(region if isinstance(region, int) else None)

    def _hint_edit(self, index: int) -> None:
        """Edit ``index`` pointed at in the list (-1 for none): the region it made pointed out on the canvas, a
        split's line drawn, or, for an edit not made, where it was asked marked."""
        edits = self.page_edits()
        if not 0 <= index < len(edits):
            self.show_hint()
            return
        edit = edits[index]
        rows = self.host.region_edits.rows()
        made = index < len(rows) and bool(rows[index].applied)
        split = edit.kind == SPLIT
        region = None
        if made:
            region = self.region_at_point(edit.points[len(edit.points) // 2] if split else edit.points[-1])
        self.show_hint(region, edit.points if split or not made else (), line=split)

    def show_hint(self, region: int | None = None, points=(), line: bool = False) -> None:
        """Point out ``region`` (its id) on the canvas, lighter than the region picked, and mark ``points`` (shares of
        the picture): a ring round each, or with ``line`` the line through them. Nothing given takes the hint away.
        Drawn over the page, never into it."""
        page = self.host.current_page
        image = rect = None
        marks = []
        size = (1, 1)
        self._hinted = None
        if page is not None and page.model is not None:
            ids = page.model.region_id_map
            size = (ids.shape[1], ids.shape[0])
            stats = self.host._region_stats()
            if region is not None and stats is not None and 0 <= region < len(stats.areas) and stats.areas[region]:
                image, rect = self.host._region_overlay(region, HINT_ALPHA)
                self._hinted = region
            if points:
                accent = self.host.palette().color(QPalette.Highlight)
                path = QPainterPath()
                at = [QPointF(x * size[0], y * size[1]) for x, y in points]
                if line:
                    path.moveTo(at[0])
                    for point in at[1:]:
                        path.lineTo(point)
                else:
                    ring = max(4.0, HINT_RING * max(size))
                    for point in at:
                        path.addEllipse(point, ring, ring)
                for color, width in ((QColor(255, 255, 255), 4), (accent, 2)):  # light under dark: seen on any page
                    pen = QPen(color, width)
                    pen.setCosmetic(True)
                    marks.append((path, pen, QBrush(Qt.NoBrush)))
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "hint", image, rect=rect)
            view.set_marks("hint", marks, size)

    def hint(self) -> tuple[int | None, int]:
        """The region pointed out on the canvas (None for none), and how many marks are drawn with it."""
        return self._hinted, len(self.host.preview.marks("hint"))

    def _pick_edit(self, index: int) -> None:
        """A row of the edits picked: its region picked on the canvas, centered."""
        edits = self.page_edits()
        if 0 <= index < len(edits):
            points = edits[index].points
            # A split's line runs off its region at both ends: its middle is in it.
            region = self.region_at_point(points[len(points) // 2] if edits[index].kind == SPLIT else points[-1])
            if region is not None:
                self.host.select_region(region, center=True)

    def edit_rows(self) -> list[EditRow]:
        """The edits as the list shows them: each with its outcome on the page shown, if that page was made with
        these edits."""
        edits = self.page_edits()
        page = self.host.current_page
        model = page.model if page is not None else None
        made = model is not None and tuple(model.handling.edits) == edits
        rows = []
        for index, edit in enumerate(edits):
            outcome = model.edit_outcomes[index] if made and index < len(model.edit_outcomes) else None
            number, name = None, ""
            if outcome is not None and outcome.applied and edit.kind != SPLIT:
                region = self.region_at_point(edit.points[-1])
                if region is not None:
                    color = int(model.region_color[region])
                    if color < len(page.palette_rgb):
                        number = color + 1
                        name = page.color_names[color] if color < len(page.color_names) else ""
            rows.append(EditRow(edit.kind, edit.rgb, None if outcome is None else outcome.applied,
                                None if outcome is None else outcome.reason, number, name))
        return rows

    def show_edits(self) -> None:
        self.host.region_edits.show_edits(self.edit_rows())
        self.sync_commands()

    def tell_missed_edits(self, page) -> None:
        """Say so when the page shown makes fewer of the edits than the last page did."""
        missed = 0
        if page is not None and page.model is not None:
            missed = sum(1 for outcome in page.model.edit_outcomes if not outcome.applied)
        if missed > self._missed_edits:
            text = (translate("main_window", "1 region edit isn't made on this page: Region Edits, in the "
                                             "inspector, says why.") if missed == 1 else
                    translate("main_window", "{0} region edits aren't made on this page: Region Edits, in the "
                                             "inspector, says why.").format(missed))
            self.host.notify(INFO, text)
        self._missed_edits = missed
