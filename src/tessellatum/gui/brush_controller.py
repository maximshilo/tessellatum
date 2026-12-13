"""The detail brush and Keep and Blank, for the main window: which brush is on and how large, the strokes painted
on the page and kept on the picture, the detail areas shown, and the brush commands' states.

``BrushController`` reads the window as its host: the commands, the panel (which keeps the strokes, see
``ControlsPanel.add_stroke``), the views and the brush island the window lays out over the canvas.
"""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QImage, QPainterPath, QPen

from tessellatum.core import looks
from tessellatum.core.pipeline import IN_COLOR, LEAVE_BLANK, MODEL_MISSING
from tessellatum.core.strokes import (
    CUT_KINDS, LEAST_SMOOTHING, LEAST_STEPS, MAX_RADIUS, MORE, MOST_SMOOTHING, MOST_STEPS, SIMPLER, DetailStroke,
    levels_with_strokes, smoothing_with_strokes,
)
from tessellatum.gui.actions import BRUSH_ACTIONS
from tessellatum.gui.i18n import translate
from tessellatum.gui.preview_widget import ANNOTATION, BRUSH_COLORS, ERASE_EDITS

# The detail brush: its radius at the start, as a share of the picture's long edge (3%, a brush 6% of the picture
# across), its limits, and the step [ and ] take; how long after the last stroke the page is made again; and how
# strongly the detail areas and the strokes tint the page.
BRUSH_RADIUS = 0.03
MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS = 0.005, 0.25
BRUSH_STEP = 1.25
STROKE_DELAY_MS = 400
DETAIL_AREAS_ALPHA = (60, 95, 125, 150)  # one step from the page's own, two, three and four
# The marks of the parts at the most detail and at the least: darker than the tints, to stand out over them.
LIMIT_COLORS = {MORE: (20, 105, 40), SIMPLER: (25, 70, 170)}
LIMIT_HATCH_ALPHA = 140  # the numbers under it still read


class BrushController:
    """The detail brush's state and what painting with it does (see ``core.strokes``)."""

    def __init__(self, host) -> None:
        self.host = host
        self._brush_radius = BRUSH_RADIUS
        self._last_brush = MORE  # the brush the Brush button turns on: the last one used
        self._strengths = (0, 0)  # the regions' and the smoothing's, for More and Simpler: the island's (see wire)
        self._brush_tips: dict[str, str] = {}  # the brush commands' own tooltips, before a reason is put before them
        self.wired = False  # whether its commands are connected (see wire): not while the window is built
        # A page made again a moment after the last stroke, so that strokes painted in a row make one page.
        self._stroke_timer = QTimer(host)
        self._stroke_timer.setSingleShot(True)
        self._stroke_timer.setInterval(STROKE_DELAY_MS)
        self._stroke_timer.timeout.connect(host.pages.generate_after_stroke)

    def wire(self, commands) -> None:
        """Connect the brush's commands and its island (built by the window, over the canvas) to the brush."""
        island = self.host.brush_island
        island.set_radius(self._brush_radius)
        island.radius_changed.connect(self.set_brush_radius)
        island.done.connect(self.brush_off)
        self._strengths = island.strengths()
        island.strengths_changed.connect(self.set_brush_strengths)
        self.host.brush_button.clicked.connect(lambda on: self.brush_on() if on else self.brush_off())
        for command_id in BRUSH_ACTIONS.values():
            commands[command_id].toggled.connect(lambda _on: self.show_brush())
        self._brush_tips = {command_id: commands[command_id].toolTip()
                            for command_id in (*BRUSH_ACTIONS.values(), "brush_smaller", "brush_larger")}
        commands["brush_smaller"].triggered.connect(lambda: self.resize_brush(1 / BRUSH_STEP))
        commands["brush_larger"].triggered.connect(lambda: self.resize_brush(BRUSH_STEP))
        commands["clear_strokes"].triggered.connect(self.clear_strokes)
        self.wired = True

    def _brush_reason(self) -> str | None:
        """Why the detail brush can't be used on the page shown, or None if it can."""
        page = self.host.current_page
        if page is None or page.model is None:
            return translate("main_window", "Make a page first: the brush paints over it.")
        if not page.model.drawn_from_colors:
            return translate("main_window", "Line art's regions are the areas its ink encloses: the detail brush "
                                            "works on photographs and paintings.")
        return None

    def _cut_reason(self) -> str | None:
        """Why Keep and Blank can't be used on the page shown, though the brush can, or None if they can."""
        page = self.host.current_page
        model = page.model if page is not None else None
        cuts = model is not None and (model.handling.background == LEAVE_BLANK or (
            model.handling.subject_in_color and model.handling.look != looks.COLORS))
        if not cuts:
            return translate("main_window", "Keep and Blank correct the subject that Background: Leave blank or "
                                            "Subject in color cuts out: choose one first.")
        if page.notice in (MODEL_MISSING, IN_COLOR + MODEL_MISSING):
            return translate("main_window", "Keep and Blank need the subject model, as Leave blank does.")
        return None

    def sync_commands(self) -> None:
        commands = self.host.commands
        reason = self._brush_reason()
        cut_reason = reason or self._cut_reason()
        for command_id, tip in self._brush_tips.items():
            why = cut_reason if command_id in (BRUSH_ACTIONS[kind] for kind in CUT_KINDS) else reason
            commands[command_id].setEnabled(why is None)
            commands[command_id].setToolTip(tip if why is None else f"{why} {tip}")
            if why is not None and command_id in BRUSH_ACTIONS.values() and commands[command_id].isChecked():
                commands[command_id].setChecked(False)
        if reason is not None:
            for command_id in BRUSH_ACTIONS.values():
                if commands[command_id].isChecked():
                    commands[command_id].setChecked(False)
        button, button_tip = self.host.brush_button, self.host._brush_button_tip
        button.setEnabled(reason is None)
        button.setToolTip(button_tip if reason is None else f"{reason} {button_tip}")
        commands["clear_strokes"].setEnabled(bool(self.host.controls.strokes()))
        commands["detail_areas"].setEnabled(self.host.current_page is not None)

    def brush_kind(self) -> str | None:
        """The detail brush's kind, or None while it is off."""
        commands = self.host.commands
        return next((kind for kind, command_id in BRUSH_ACTIONS.items() if commands[command_id].isChecked()), None)

    def brush_on(self) -> None:
        """Turn the detail brush on, the one used last (More Detail at first), if it can be."""
        command = self.host.commands[BRUSH_ACTIONS[self._last_brush]]
        if command.isEnabled():
            command.setChecked(True)
        self.show_brush()

    def brush_off(self) -> None:
        """Turn the detail brush off: the left button moves the page again."""
        for command_id in BRUSH_ACTIONS.values():
            if self.host.commands[command_id].isChecked():
                self.host.commands[command_id].setChecked(False)
        self.show_brush()

    def show_brush(self) -> None:
        kind = self.brush_kind()
        if kind is not None:
            self._last_brush = kind
        self.host.brush_button.setChecked(kind is not None)
        self.host.brush_island.setVisible(kind is not None)
        self.host.brush_island.set_kind(kind)
        self.host.brush_island.set_radius(self._brush_radius)
        if kind is None and hasattr(self.host, "regions_island") and self.host.edits.region_tool() == "erase_edits":
            kind = ERASE_EDITS  # the region tools' eraser, a brush on the canvas as the detail brush is
        for view in (self.host.preview, self.host.compare_view):
            view.set_brush(kind, self._brush_radius)
        self.show_detail_areas()

    def set_brush_radius(self, radius: float) -> None:
        """The detail brush's radius, as a share of the picture's long edge, within its limits."""
        self._brush_radius = min(max(radius, MIN_BRUSH_RADIUS), MAX_BRUSH_RADIUS)
        self.show_brush()

    def detail_level_text(self, x: float, y: float) -> str | None:
        """What the canvas says of the detail at (``x``, ``y``), shares of the page's width and height, while the brush
        is on: its level, whether that is a limit, and the app's own choice there if the strokes moved it."""
        page = self.host.current_page
        model = page.model if page is not None else None
        if model is None or not model.drawn_from_colors:
            return None
        h, w = model.region_id_map.shape
        row, col = min(max(int(y * h), 0), h - 1), min(max(int(x * w), 0), w - 1)
        if self.brush_kind() in CUT_KINDS:
            if model.region_id_map[row, col] >= 0:
                return translate("main_window", "Kept here: painted")
            return translate("main_window", "Left blank here")
        levels = self.detail_levels()
        level = int(levels[row, col]) if levels is not None else 0
        base = int(model.detail_base[row, col]) if model.detail_base is not None else 0
        if level in (MOST_STEPS, LEAST_STEPS):
            text = translate("main_window", "Detail here: {level}, the limit").format(level=_level_name(level))
        else:
            text = translate("main_window", "Detail here: {level}").format(level=_level_name(level))
        if level != base:
            text += "\n" + translate("main_window", "The app chose {level}; the Eraser puts it back").format(
                level=_level_name(base))
        smoothing = self.smoothing_levels()
        smoothed = int(smoothing[row, col]) if smoothing is not None else 0
        if smoothed:
            text += "\n" + translate("main_window", "Smoothing here: {level}").format(level=_level_name(smoothed))
            if smoothed in (LEAST_SMOOTHING, MOST_SMOOTHING):
                text += translate("main_window", ", the limit")
        return text

    def resize_brush(self, factor: float) -> None:
        """The detail brush ``factor`` times as large, within its limits."""
        self._brush_radius = min(max(self._brush_radius * factor, MIN_BRUSH_RADIUS), MAX_BRUSH_RADIUS)
        self.show_brush()
        if self.brush_kind() is None and self.host.edits.region_tool() == "erase_edits":
            size = translate("main_window", "Eraser: {size:.1f}% of the picture across.").format(
                size=200 * self._brush_radius)
        else:
            size = translate("main_window", "Detail brush: {size:.1f}% of the picture across.").format(
                size=200 * self._brush_radius)
        self.host._say(size)

    def set_brush_strengths(self, regions: int, smoothing: int) -> None:
        """How many steps a More Detail or Simpler stroke moves the regions and the smoothing (see ``core.strokes``)."""
        self._strengths = (regions, smoothing)
        self.host.brush_island.set_strengths(regions, smoothing)

    def brush_strengths(self) -> tuple[int, int]:
        return self._strengths

    def stroke_painted(self, kind: str, radius: float, points) -> None:
        if kind == ERASE_EDITS:
            self.host.edits.erase_edits(points, radius)
            return
        regions, smoothing = self._strengths
        if kind in (MORE, SIMPLER) and regions == smoothing == 0:
            self.host._say(translate("main_window", "The brush changes nothing with both its strengths at 0: no "
                                                    "stroke."))
            return
        framing = self.host.controls.framing()
        try:
            # Painted on the page, kept on the picture (see ``core.framing``): its points and its brush there.
            stroke = DetailStroke(kind, min(MAX_RADIUS, radius * framing.scale()), framing.kept_on_picture(points),
                                  regions, smoothing)
        except ValueError:
            return  # nothing a brush could paint: no stroke
        self.host.controls.add_stroke(stroke)
        self.sync_commands()
        self.show_detail_areas()
        self._stroke_timer.start()

    def clear_strokes(self) -> None:
        """Take away every detail stroke: one edit to undo, and the page made again."""
        if not self.host.controls.strokes():
            return
        self.host.controls.set_strokes((), translate("main_window", "Clear Detail Strokes"))
        self.sync_commands()
        self.show_detail_areas()
        self._stroke_timer.start()

    def show_detail_areas(self) -> None:
        """Over each view of the page, with View > Detail Areas and while the brush is on: how much detail each part of
        the page has, green where more than the page's own and blue where less, stronger with each step; with the
        strokes painted since the page was made, too."""
        levels = self.detail_levels()
        image = None if levels is None else _tinted_levels(levels)
        marks = [] if levels is None else _limit_marks(levels)
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "detail areas", image if view.page_size() is not None else None)
            view.set_marks("detail limits", marks, (levels.shape[1], levels.shape[0]) if levels is not None else (1, 1))

    def smoothing_levels(self):
        """Each part of the page's smoothing level, at the page's size (see ``PageModel.smoothing_areas``), the
        strokes not yet made into the page included; None where every part is at the page's own."""
        page = self.host.current_page
        model = page.model if page is not None else None
        if model is None or not model.drawn_from_colors:
            return None
        strokes = self.host.edits.page_strokes()
        if strokes == tuple(model.handling.strokes):
            return model.smoothing_areas
        h, w = model.region_id_map.shape
        return smoothing_with_strokes(strokes, (w, h))

    def detail_levels(self):
        """The detail areas shown, at the page's size (see ``PageModel.detail_areas``): each part's level in steps
        from the page's own, the strokes not yet made into the page included; None while they aren't shown, or where
        every part is at the page's own."""
        page = self.host.current_page
        model = page.model if page is not None else None
        if model is None or not model.drawn_from_colors:
            return None
        if not (self.host.commands["detail_areas"].isChecked() or self.brush_kind() is not None):
            return None
        strokes = self.host.edits.page_strokes()
        if strokes == tuple(model.handling.strokes):
            return model.detail_areas
        h, w = model.region_id_map.shape
        base = model.detail_base if model.detail_base is not None else np.zeros((h, w), dtype=np.int8)
        levels = levels_with_strokes(strokes, base)
        return levels if levels.any() else None


def _level_name(level: int) -> str:
    """A detail level as the canvas says it: the page's own, or how many steps more or less."""
    if level == 0:
        return translate("main_window", "the page's own")
    if level == 1:
        return translate("main_window", "1 step more")
    if level == -1:
        return translate("main_window", "1 step less")
    if level > 0:
        return translate("main_window", "{count} steps more").format(count=level)
    return translate("main_window", "{count} steps less").format(count=-level)


def _limit_marks(levels: np.ndarray) -> list:
    """The marks of the parts of detail ``levels`` at the ends of the range (see ``PageModel.detail_areas``): at the
    most, a solid outline and hatching one way; at the least, a dashed outline and hatching the other way. Told apart
    by their form as well as their color, so that they read under every color vision."""
    marks = []
    for level, color, dashes, hatch in ((MOST_STEPS, LIMIT_COLORS[MORE], Qt.SolidLine, Qt.BDiagPattern),
                                        (LEAST_STEPS, LIMIT_COLORS[SIMPLER], Qt.DashLine, Qt.FDiagPattern)):
        mask = (levels == level).astype(np.uint8)
        if not mask.any():
            continue
        contours, _hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        path = QPainterPath()
        path.setFillRule(Qt.OddEvenFill)
        for contour in contours:
            points = contour.reshape(-1, 2)
            path.moveTo(float(points[0][0]) + 0.5, float(points[0][1]) + 0.5)
            for x, y in points[1:]:
                path.lineTo(float(x) + 0.5, float(y) + 0.5)
            path.closeSubpath()
        pen = QPen(QColor(*color), 2, dashes)
        pen.setCosmetic(True)
        brush = QBrush(QColor(*color, LIMIT_HATCH_ALPHA), hatch)
        marks.append((path, pen, brush))
    return marks


def _tinted_levels(levels: np.ndarray) -> QImage:
    """An image of detail ``levels`` (HxW int8, see ``PageModel.detail_areas``): more detail green, less blue, each
    step more opaque (``DETAIL_AREAS_ALPHA``), the page's own clear."""
    h, w = levels.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for level in range(-MOST_STEPS, MOST_STEPS + 1):
        if level:
            alpha = DETAIL_AREAS_ALPHA[min(abs(level), len(DETAIL_AREAS_ALPHA)) - 1]
            rgba[levels == level] = (*BRUSH_COLORS[MORE if level > 0 else SIMPLER], alpha)
    return QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
