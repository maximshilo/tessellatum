"""Top-level application window: the workspace around the canvas.

From the top: the menu bar; the global toolbar (Open, Generate/Cancel, Export, the panel toggles); then the activity
bar, the settings sidebar (``ControlsPanel``), the canvas with its own toolbar (the version shown, the zoom), and the
inspector (the page's colors), side by side in a splitter; the status bar. The sidebar and the inspector can be
resized, folded away (View menu, or the toolbar), or all hidden at once in focus mode; on a narrow window the inspector
and then the sidebar fold away by themselves. The arrangement is kept between runs (see ``workspace.LayoutStore``).
"""

from __future__ import annotations

import dataclasses
import io
import logging
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QT_TRANSLATE_NOOP, QEvent, QObject, QPointF, QRectF, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QCursor, QImage, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStackedWidget,
    QSizePolicy,
    QSplitter,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from tessellatum import __version__
from tessellatum.app import errors
from tessellatum.app import project as projects
from tessellatum.app.document import Document
from tessellatum.app.exporting import legend_facts, mix_recipes, printed_facts
from tessellatum.app import exporting
from tessellatum.app.history import SETTINGS, History
from tessellatum.app.jobs import ANALYSIS as ANALYSIS_JOB
from tessellatum.app.jobs import WITHOUT_EDITS as WITHOUT_EDITS_JOB
from tessellatum.app.jobs import (
    EXPORT, INSPECTION, PREVIEW, PRINT_LAYOUT, RECIPES, SAVE, Job, JobManager, page_task,
)
from tessellatum.app.recovery import RecoveryStore, Snapshot
from tessellatum.app.results import ResultCache, ResultKey
from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core import difficulty, export, looks, measures, mixing, models, page_facts, pipeline, subject, swatches, tiling
from tessellatum.core.difficulty import SCREEN_MEDIUM
from tessellatum.core.legend import NAME_RECIPE, LegendFacts, render_legend
from tessellatum.core.painting import Version
from tessellatum.core.pipeline import IN_COLOR, LEAVE_BLANK, MODEL_MISSING, NOTICES, OLD_RUNTIME, GeneratedPage
from tessellatum.core.strokes import (
    CUT_KINDS,
    ERASE,
    LEAST_SMOOTHING,
    LEAST_STEPS,
    MORE,
    MOST_SMOOTHING,
    MOST_STEPS,
    SIMPLER,
    MAX_RADIUS,
    DetailStroke,
    levels_with_strokes,
    smoothing_with_strokes,
)
from tessellatum.gui.brush_island import BrushIsland
from tessellatum.gui.regions_island import REGION_TOOL_COMMANDS, RegionsIsland
from tessellatum.core.print_size import MM_PER_INCH, legend_paper, print_scale
from tessellatum.gui import accessibility, freshness, preferences, shortcuts, theme, vision
from tessellatum.core import settings as registry
from tessellatum.gui.actions import (
    ACTIVITY_ACTIONS, ANALYSIS, BRUSH_ACTIONS, COMPARE_ACTIONS, COMPARE_MENU, COMPARE_WITH_ACTIONS, GUIDE_ACTIONS,
    THEME_ACTIONS, VERSION_ACTIONS, VISION_ACTIONS, ZOOM_ACTIONS, Actions,
)
from tessellatum.gui.actions import FILE as FILE_MENU
from tessellatum.gui.welcome import WelcomePage
from tessellatum.app.presets import PresetStore
from tessellatum.gui.controls_panel import DPI, PALETTE, ControlsPanel
from tessellatum.core import framing as framings
from tessellatum.gui.frame_dialog import FrameDialog
from tessellatum.gui.export_dialog import ExportDialog, ExportState, palette_pixmap, pixmap_of, warnings_for
from tessellatum.gui.notifications import (
    ERROR, INFO, SUCCESS, WARNING, DiagnosticsPanel, NotificationBar, install_log_handler, remove_log_handler,
    show_in_folder,
)
from tessellatum.gui.preview_widget import (
    ANNOTATION, BRUSH_COLORS, COMPARE_OFF, DIAGNOSTICS, ERASE_EDITS, ORIGINAL, PREVIOUS, SIDE_BY_SIDE, SPLIT_HORIZONTAL,
    SPLIT_VERTICAL, WITHOUT_EDITS,
    PreviewWidget, SideBySide, VersionBar, ZoomBar, view_name,
)
from tessellatum.gui.status import BUSY, CANCELLED, DONE, FAILED, IDLE, StatusBar
from tessellatum.gui import analysis
from tessellatum.gui.theme import icons
from tessellatum.gui.theme.tokens import COLORS, LIGHT
from tessellatum.gui.palette_inspector import PaletteInspector
from tessellatum.gui.region_inspector import RegionInspector, region_info
from tessellatum.gui.region_edits import EditRow, RegionEdits
from tessellatum.gui.region_edits import reason_text as region_reason_text
from tessellatum.gui.paints_dialog import pick_color
from tessellatum.gui.palette_inspector import swatch
from tessellatum.core import edits as region_edits
from tessellatum.core.color_names import hex_code
from tessellatum.core.edits import CHANGE_COLOR, MERGE, MERGE_COLORS, RECOLOR, SPLIT, RegionEdit
from tessellatum.gui.workspace import ActivityBar, LayoutStore
from tessellatum.gui.i18n import term, translate
from tessellatum.gui.model_download import ModelDownloadDialog

IMAGE_PATTERNS = "*.png *.jpg *.jpeg *.bmp *.webp *.tiff *.gif"


def image_filter() -> str:
    """The file dialogs' filters, in the interface's language."""
    return translate("main_window", "Images ({patterns})").format(patterns=IMAGE_PATTERNS)


def project_filter() -> str:
    return translate("main_window", "Tessellatum projects ({patterns})").format(patterns=f"*{projects.SUFFIX}")


def open_filter() -> str:
    both = translate("main_window", "Pictures and projects ({patterns})").format(
        patterns=f"*{projects.SUFFIX} {IMAGE_PATTERNS}")
    return f"{both};;{image_filter()};;{project_filter()}"


RECENT_KEY = "recent/projects"
RECENT_PICTURES_KEY = "recent/pictures"
PASTED_NAME = "Pasted picture.png"
PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif", ".gif")
RECENT_MAX = 10
SAVE_CHANGES, DISCARD_CHANGES, KEEP_WORKING = "save", "discard", "cancel"  # unsaved work (see _settle_unsaved)
# The preview's legend is drawn at least this many pixels a millimeter on paper (300 dpi), finer than a preview's
# page, so that its names and codes stay sharp zoomed in.
PREVIEW_LEGEND_PX_PER_MM = 300 / MM_PER_INCH

# The workspace's layout. Below these window widths (logical pixels) the inspector, then the sidebar, fold away by
# themselves, and come back as the window widens again: 1280 x 720 at 125% scaling is 1024 px wide, where the canvas
# keeps the room the inspector would take.
INSPECTOR_MIN_WINDOW = 1100
SIDEBAR_MIN_WINDOW = 760
MIN_WINDOW = QSize(720, 480)  # nothing clips at this size: the canvas's toolbar folds what doesn't fit into a menu
SCROLL_RESTORE_MS = 1000  # how long a kept scroll position waits for its page's layout
DEFAULT_SPLIT = (340, 700, 240)  # the sidebar, the canvas, the inspector
DEFAULT_ACTIVITY = registry.GENERATION
_NOT_MIXED = object()  # recipes asked for but not mixed yet (see MainWindow._recipes)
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

log = logging.getLogger(__name__)


def highlight_image(mask: np.ndarray, accent: tuple[int, int, int], isolate: bool, tint: int | None = None,
                    edge: int = 1) -> QImage:
    """An image over the page (ARGB, its size) that highlights the pixels of ``mask``: tinted in ``accent`` (at
    ``tint``'s alpha) and outlined in it ``edge`` pixels in, so the regions show on any page; with ``isolate``, every
    other pixel dimmed toward white."""
    return argb_image(highlight_pixels(mask, accent, isolate, tint, edge))


def _on_picture(framing, points) -> tuple:
    """``points``, shares of the page, as shares of the picture it was made of (see ``core.framing``), kept on it."""
    if framing.is_identity:
        return tuple((float(x), float(y)) for x, y in points)
    mapped = np.clip(framing.to_picture(points), 0.0, 1.0)  # a point on the frame's edge, exactly on the picture
    return tuple((float(x), float(y)) for x, y in mapped)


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


def argb_image(pixels: np.ndarray) -> QImage:
    """``pixels`` (HxW, Qt's ARGB32 each) as an image."""
    height, width = pixels.shape
    pixels = np.ascontiguousarray(pixels, dtype=np.uint32)
    return QImage(pixels.data, width, height, width * 4, QImage.Format_ARGB32).copy()


def highlight_pixels(mask: np.ndarray, accent: tuple[int, int, int], isolate: bool, tint: int | None = None,
                     edge: int = 1) -> np.ndarray:
    """``highlight_image``'s pixels (HxW, Qt's ARGB32 each; 0 where it is clear)."""
    height, width = mask.shape

    def argb(rgb, alpha) -> np.uint32:  # a pixel of Qt's ARGB32: a native 32-bit 0xAARRGGBB
        return np.uint32((alpha << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2])

    pixels = np.zeros((height, width), dtype=np.uint32)
    pixels[mask] = argb(accent, HIGHLIGHT_ALPHA if tint is None else tint)
    inner = mask.copy()
    for _ in range(edge):
        shrunk = inner.copy()
        shrunk[1:, :] &= inner[:-1, :]
        shrunk[:-1, :] &= inner[1:, :]
        shrunk[:, 1:] &= inner[:, :-1]
        shrunk[:, :-1] &= inner[:, 1:]
        shrunk[0, :] = shrunk[-1, :] = False
        shrunk[:, 0] = shrunk[:, -1] = False
        inner = shrunk
    pixels[mask & ~inner] = argb(accent, 255)
    if isolate:
        pixels[~mask] = argb((255, 255, 255), ISOLATE_ALPHA)
    return pixels


def diagnostic_image(mask: np.ndarray, color: str, alpha: int, outline: bool = False) -> QImage:
    """An overlay (ARGB, the mask's size) of ``mask`` in ``color`` (a hex) at ``alpha``; with ``outline``, edged in it
    too, so that small regions show at any zoom."""
    rgb = QColor(color)
    accent = (rgb.red(), rgb.green(), rgb.blue())
    if outline:
        return highlight_image(mask, accent, False, tint=alpha)
    pixels = np.zeros(mask.shape, dtype=np.uint32)
    pixels[mask] = np.uint32((alpha << 24) | (accent[0] << 16) | (accent[1] << 8) | accent[2])
    height, width = mask.shape
    return QImage(pixels.data, width, height, width * 4, QImage.Format_ARGB32).copy()


def leader_image(shape: tuple[int, int], leaders, color: str) -> QImage:
    """An overlay (the region map's size) that draws each number's leader line, and a box round its number."""
    height, width = shape
    image = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color), 2)
    painter.setPen(pen)
    for (start, end), box in leaders:
        painter.drawLine(QPointF(*start), QPointF(*end))
        x0, y0, x1, y1 = box
        painter.drawRect(QRectF(x0 - 1, y0 - 1, x1 - x0 + 2, y1 - y0 + 2))
    painter.end()
    return image


DIAGNOSTIC_ALPHA = 150  # the analysis's overlays over the page
HIGHLIGHT_ALPHA = 90  # the highlight's tint over the regions of the color picked
ISOLATE_ALPHA = 190  # how far the other regions are dimmed toward white, with Isolate
MERGE_MENU_REGIONS = 12  # the most regions Merge's menu lists, those sharing most edge
SPLIT_LINE_POINTS = 512  # the most points a split's line keeps
REGION_ALPHA = 160  # the tint over the region picked, under its outline: darker than its color's other regions
HINT_ALPHA = 70  # the tint over a region pointed out (a merge's neighbor, an edit's region): lighter than a pick's
PAINT_ALPHA = 200  # the regions a Recolor drag has crossed, in the color they're painted, until the page shows them
HINT_RING = 0.012  # the ring round where an edit not made was asked, as a share of the page's long edge
EDITS_ALPHA = 40  # Show Edits' tint over a region edited, under its outline: light, so the page reads through
SPLITTING_ALPHA = 120  # the tint over the parts a split line being drawn would make
SPLIT_PREVIEW_MS = 60  # the most often the parts a split line being drawn would make are worked out

FOCUS_HINT = QT_TRANSLATE_NOOP("main_window", "Focus mode: the panels are hidden. Press Esc, or Exit Focus Mode "
                                              "above the page, to bring them back.")
STALE_NAMED = 3  # how many changed settings the out-of-date status names


class MainWindow(QMainWindow):
    def __init__(self, store: QSettings | None = None, presets: PresetStore | None = None,
                 recovery: RecoveryStore | None = None):
        """``store``, if given, is where the panel keeps its settings between runs (see ``ControlsPanel``);
        ``recovery``, where unsaved work is kept to be recovered after a crash (see ``app.recovery``)."""
        super().__init__()
        self.recovery = recovery
        self._recovery_revision: int | None = None  # the document's revision the last snapshot was of
        self._recovery_timer = QTimer(self)
        self._recovery_timer.timeout.connect(self._keep_for_recovery)
        self.setWindowTitle(translate("main_window", "Tessellatum"))

        self._layout = LayoutStore(store)
        self._store = store  # the preferences read it too (see ``_build_commands``), and the recent projects
        self._recent_kept: dict[str, list[str]] = {}  # the recent projects and pictures, without a store
        self.controls = ControlsPanel(store=store, presets=presets)  # the settings sidebar: its pages scroll on a short window
        # The export's options, kept by the panel, shown in the export dialog beside what they will write.
        self.export_dialog = ExportDialog(self.controls.export_options, self)
        self.controls.resolution_readout.hide()  # the dialog's summary says it, and more
        self.export_dialog.export_requested.connect(self.export_page)
        self.controls.export_options_changed.connect(
            lambda: self.export_dialog.isVisible() and self._show_export_state()  # only while it is shown
        )
        self.preview = PreviewWidget()
        self.preview.setObjectName("canvas")  # the theme's canvas surface; the page keeps its own pixels
        # Every version of a page is drawn with it, so the bar switches between them at once.
        self.version_bar = VersionBar()
        self.version_bar.setEnabled(False)
        self.zoom_bar = ZoomBar(self.preview)
        # Comparing: the second canvas, side by side with the first and moving with it (or the first split in two),
        # and the button that picks how and with what.
        self.compare_view = PreviewWidget()
        self.compare_view.setObjectName("canvas")
        self.compare_view.setAccessibleName(translate("main_window", "Canvas compared with"))
        self.compare_button = QToolButton()
        self.compare_button.setObjectName("compareButton")
        self.compare_button.setText(translate("main_window", "Compare"))
        self.compare_button.setAccessibleName(translate("main_window", "Compare"))
        self.compare_button.setToolTip(translate("main_window", "Compare two views of the page: side by side, or "
                                                                "split by a divider"))
        self.compare_button.setPopupMode(QToolButton.InstantPopup)
        self.compare_button.setCheckable(True)
        self._compare_mode = COMPARE_OFF
        self._compare_with = ORIGINAL
        self._syncing = False  # a view following the other, not to be followed back
        # The page made before the one shown, of the same picture: its key in the results kept, and its settings.
        self._previous: tuple | None = None
        # The canvas's own toolbar: a toolbar, so that on a narrow window what doesn't fit goes into its overflow menu
        # rather than being cut off.
        self.canvas_bar = QToolBar(translate("main_window", "Canvas"))
        self.canvas_bar.setObjectName("canvasToolbar")
        self.canvas_bar.setMovable(False)
        self.canvas_bar.addWidget(self.version_bar)
        self.canvas_bar.addWidget(self.compare_button)
        # Whether the page shown is what the settings make (see ``gui.freshness``).
        self.freshness = freshness.FreshnessBadge()
        self.canvas_bar.addWidget(self.freshness)
        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.canvas_bar.addWidget(gap)
        # The tools that change the page, on a bar of their own under the views, each an icon and its name, and room
        # for more: Frame Picture (its dialog: the window's command, see ``frame_picture``), the detail brush and the
        # region tools. The brush and the region tools are modes, one at a time, pressed while on; their own tools
        # float over the canvas, just under this bar, while they are (``gui.brush_island``, ``gui.regions_island``).
        self.tools_bar = QToolBar(translate("main_window", "Tools"))
        self.tools_bar.setObjectName("toolsToolbar")
        self.tools_bar.setMovable(False)
        self.tools_bar.setIconSize(QSize(18, 18))
        self.frame_tool_button = QToolButton()  # its command, its text and icon: ``_build_commands``
        self.frame_tool_button.setObjectName("frameButton")
        self.frame_tool_button.setAccessibleName(translate("main_window", "Frame Picture"))
        # The detail brush (see ``core.strokes``): one button that turns the brush on and off.
        self.brush_button = QToolButton()
        self.brush_button.setObjectName("brushButton")
        self.brush_button.setText(translate("main_window", "Brush"))
        self.brush_button.setAccessibleName(translate("main_window", "Detail brush"))
        self._brush_button_tip = translate("main_window", "Paint where the page should have more detail, or be "
                                                          "simpler: the brush's tools show over the canvas")
        self.brush_button.setToolTip(self._brush_button_tip)
        self.brush_button.setCheckable(True)
        # The region tools (see ``core.edits``): one button, as Brush is, that turns them on and off.
        self.regions_button = QToolButton()
        self.regions_button.setObjectName("regionsButton")
        self.regions_button.setText(translate("main_window", "Regions"))
        self.regions_button.setAccessibleName(translate("main_window", "Region tools"))
        self._regions_button_tip = translate("main_window", "Recolor or split the page's regions by hand: the region "
                                                            "tools show over the canvas")
        self.regions_button.setToolTip(self._regions_button_tip)
        self.regions_button.setCheckable(True)
        for button in (self.frame_tool_button, self.brush_button, self.regions_button):
            button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            self.tools_bar.addWidget(button)
        self._show_tool_icons()
        # The zoom, under the page: the bar above it keeps the views, the comparison and the page's freshness, which fit
        # on the default window with both panels open, and the zoom has the canvas's whole width.
        self.canvas_footer = QToolBar(translate("main_window", "Zoom"))
        self.canvas_footer.setObjectName("canvasFooter")
        self.canvas_footer.setMovable(False)
        # While the canvas is shown as seen with another color vision, it says so, at the footer's start (the bar
        # above is full on the default window), and a click shows the page's own colors.
        self.vision_badge = QToolButton()
        self.vision_badge.setObjectName("visionBadge")
        self.vision_badge.clicked.connect(lambda: self.set_vision(vision.NORMAL))
        self._vision_badge_action = self.canvas_footer.addWidget(self.vision_badge)
        self._vision_badge_action.setVisible(False)
        footer_gap = QWidget()
        footer_gap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.canvas_footer.addWidget(footer_gap)
        self.canvas_footer.addWidget(self.zoom_bar)
        # In focus mode the toolbar and its Focus Mode button are hidden: this is the way back, on the canvas's own bar.
        self.exit_focus_action = self.canvas_bar.addAction(translate("main_window", "Exit Focus Mode"))
        self.exit_focus_action.setToolTip(translate("main_window", "Show the panels again (Esc)"))
        self.exit_focus_action.setVisible(False)
        self.exit_focus_action.triggered.connect(lambda: self.set_focus_mode(False))
        canvas_pane = QWidget()
        canvas_layout = QVBoxLayout(canvas_pane)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_layout.addWidget(self.canvas_bar)
        canvas_layout.addWidget(self.tools_bar)
        # The brush's island, made with the commands, floats over the canvas, after the bar on the Tab path.
        self._canvas_pane = canvas_pane
        # What just happened, over the page: never a dialog in the way (see ``gui.notifications``).
        self.notification = NotificationBar()
        canvas_layout.addWidget(self.notification)
        # The page, or the welcome page while no picture is open (see ``gui.welcome``).
        self.welcome = WelcomePage()
        self.canvas_stack = QStackedWidget()
        self.canvas_stack.addWidget(self.welcome)
        self.canvas_views = SideBySide(self.preview, self.compare_view)
        self.canvas_stack.addWidget(self.canvas_views)
        canvas_layout.addWidget(self.canvas_stack, 1)
        canvas_layout.addWidget(self.canvas_footer)
        # A picture or a project dropped anywhere on the window opens; the canvas lets the window take it.
        self.setAcceptDrops(True)
        for view in (self.preview, self.compare_view):
            view.setAcceptDrops(False)
            view.viewport().setAcceptDrops(False)

        self.inspector = PaletteInspector()
        self.analysis = analysis.AnalysisPanel()
        self.controls.add_page(ANALYSIS, self.analysis)
        self._analyzed = None  # the page the analysis shown is of
        self.region_inspector = RegionInspector()
        self.inspector.add_section(self.region_inspector)
        self.region_edits = RegionEdits()
        self.inspector.add_section(self.region_edits)
        self._repick: tuple[float, float] | None = None  # where to pick a region on the next page: an edit's
        self._missed_edits = 0  # how many edits the page shown couldn't make, to tell of more
        self._region: int | None = None  # the region picked on the canvas, by its id in the page's region map
        self._stats: tuple[object, measures.RegionStats] | None = None  # (page, its regions' areas and boxes)
        self._facts_basis: tuple[object, page_facts.PageBasis] | None = None  # (page, what its facts come from)
        self._legend_facts_shown: LegendFacts | None = None  # the facts the preview's legend was last drawn with
        self._picking_color = False
        self.activity_bar = ActivityBar()
        self.splitter = QSplitter()
        self.splitter.setObjectName("workspaceSplitter")
        self.splitter.setChildrenCollapsible(False)  # folded away with the View menu, never squeezed to nothing
        for widget in (self.controls, canvas_pane, self.inspector):
            self.splitter.addWidget(widget)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes(self._default_split())
        central = QWidget()
        central_layout = QHBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(self.activity_bar)
        central_layout.addWidget(self.splitter, 1)
        # The diagnostics under it all: closed until asked for, and never opened by itself.
        self.diagnostics = DiagnosticsPanel()
        self.diagnostics.hide()
        self.bottom_splitter = QSplitter(Qt.Vertical)
        self.bottom_splitter.setObjectName("diagnosticsSplitter")
        self.bottom_splitter.setChildrenCollapsible(False)
        self.bottom_splitter.addWidget(central)
        self.bottom_splitter.addWidget(self.diagnostics)
        self.bottom_splitter.setStretchFactor(0, 1)
        self.bottom_splitter.setStretchFactor(1, 0)
        self.bottom_splitter.setSizes([640, 180])
        self.setCentralWidget(self.bottom_splitter)
        self.setMinimumSize(MIN_WINDOW)
        self._focus: dict | None = None  # in focus mode: what showed before it, to put back exactly
        self._auto_hidden: set[str] = set()  # the panels folded away by a narrow window, not by the user
        self._scroll_restored = False
        self._scroll_pending: dict[str, int] = {}  # pages whose kept scroll position waits for their layout

        self.status = StatusBar()
        self.setStatusBar(self.status)
        self._say(translate("main_window", "Open an image to get started."))

        self._previewed_image: np.ndarray | None = None  # the picture current_page is of
        self._original_kept: tuple | None = None  # the picture, the long edge and its Original view (_original_view)
        self._pending_export_path: Path | None = None
        self._pending_export_format: str | None = None
        self._pending_export_version: Version | None = None
        self._pending_export_resolution: tuple[str, int] | None = None  # the PNG's, as the panel asked for it
        self._pending_export_drawn = False  # whether the export waits for the preview's page drawn at print size
        self._last_export: tuple | None = None  # the last export's file and options, for Retry
        self._ready_message = ""  # the status of the preview shown
        self._stale = False  # whether the status bar says the preview is out of date
        # How the last preview asked for ended, if it was cancelled or failed and nothing has changed since.
        self._outcome: str | None = None
        self._step = ""  # what the page being made is doing now: its stage, as the status bar says it
        self._percent = 0
        # A change to the lines, numbers or tone draws the preview again by itself, this long after the last one.
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.timeout.connect(self._redraw)
        # A change that makes the page again makes it by itself, if the preferences say so, a second after the last.
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._auto_generate)
        self._last_full_s: float | None = None  # how long the picture's last page made afresh took (not a redraw)
        # The preview's page drawn at print size: what the zoom shows past the preview's own pixels, and what the
        # export saves. Drawn in the background when either first asks for it, and dropped with the preview.
        self._print_page: GeneratedPage | None = None

        self.controls.legend_detail_changed.connect(self._show_legend)
        self.controls.paints_changed.connect(self._show_legend)
        self._recipes_for: tuple | None = None  # what the recipes kept were mixed for, and them (see _recipes)
        self.version_bar.version_changed.connect(self.preview.show_version)
        self.version_bar.version_changed.connect(self._on_view_changed)
        # Two views side by side move together: each follows the other's zoom and place.
        self.preview.view_moved.connect(lambda: self._sync_views(self.preview, self.compare_view))
        self.compare_view.view_moved.connect(lambda: self._sync_views(self.compare_view, self.preview))
        self.canvas_views.resized.connect(lambda: self._sync_views(self.preview, self.compare_view))
        self.compare_view.detail_wanted.connect(self._draw_print_page)
        self.preview.detail_wanted.connect(self._draw_print_page)

        # The document: the picture, its settings and the page made of them. The panel writes its edits into it.
        self.document = Document(self.controls.snapshot(), self)
        self.controls.settings_changed.connect(self.document.set_settings)
        # Undo and redo (see ``app.history``): each change to the settings or the picture, its states kept whole. The
        # edits made in one go (a preset, a reset) are one change; a slider dragged is one from press to release.
        self.history = History(self._restore_settings, self._restore_source, self)
        self._recorded = self.controls.snapshot()  # the settings as the history last saw them
        self._record_scheduled = False
        self._restoring = False
        self._moving = False  # an undo or redo under way: what the cache protects waits for its end
        self.controls.settings_changed.connect(self._on_settings_edited)
        self.controls.settings_changed.connect(self._on_settings_changed_for_preview)
        self.controls.edit_started.connect(self.history.begin_merge)
        # After the drag's last edit is recorded, which waits for the event loop too.
        self.controls.edit_finished.connect(lambda: QTimer.singleShot(0, self.history.end_merge))

        # The pages made, kept so that undo, redo and a setting put back show theirs at once (see ``app.results``);
        # its budget is the preferences' (see _apply_preference).
        self.results = ResultCache()
        self.last_restore_ms: float | None = None  # how long the last page shown from it took to show
        # Everything slow runs as a job (see ``app.jobs``): one of each kind at a time, its result delivered only if
        # still wanted.
        self.jobs = JobManager(self.document, self)
        self.jobs.succeeded.connect(self._on_job_succeeded)
        self.jobs.failed.connect(self._on_job_failed)
        self.jobs.cancelled.connect(self._on_job_cancelled)
        self.jobs.dropped.connect(self._on_job_dropped)
        self.jobs.progress.connect(self._on_job_progress)
        self.jobs.stage.connect(self._on_job_stage)
        self.jobs.started.connect(self._on_job_started)
        # A page kept or a redraw that waited for an export goes ahead once it is done.
        self.jobs.finished.connect(self._on_job_finished)
        # Each job, and the app's own warnings and errors, in the diagnostics; the status bar counts them.
        self.diagnostics.watch(self.jobs)
        self._log_handler = install_log_handler(self.diagnostics)
        self.diagnostics.counts_changed.connect(self.status.set_counts)
        self.diagnostics.close_requested.connect(lambda: self.set_diagnostics_visible(False))
        self.status.diagnostics_requested.connect(lambda: self.set_diagnostics_visible(True))
        self.preview.zoom_changed.connect(self.status.set_zoom)

        self._build_commands()

        self.resize(1280, 840)
        self.document.result_changed.connect(self._inspect_page)
        self.document.result_changed.connect(self._analyze_page)
        self.analysis.region_activated.connect(lambda region: self.select_region(region, center=True))
        self.analysis.overlays_changed.connect(self._show_analysis_overlays)
        self.analysis.issue_chosen.connect(lambda _regions: self._show_issue_highlight())
        self.inspector.color_selected.connect(self._on_color_selected)
        self.inspector.regions_requested.connect(self.list_regions)
        self.region_inspector.region_chosen.connect(lambda region: self.select_region(region, center=True))
        self.region_inspector.back.connect(self.inspector.list.setFocus)
        # The region picked, recolored or merged from the keyboard (Edit > Regions): menus opened over it.
        self.recolor_menu = QMenu(self)
        self.merge_menu = QMenu(self)
        self.recolor_menu.aboutToShow.connect(self._fill_recolor_menu)
        self.merge_menu.aboutToShow.connect(self._fill_merge_menu)
        self.merge_menu.hovered.connect(self._hint_merge)
        self.merge_menu.aboutToHide.connect(self.show_hint)
        self.region_edits.edit_chosen.connect(self._pick_edit)
        self.region_edits.remove_requested.connect(self.remove_edit)
        self.region_edits.clear_requested.connect(self.clear_edits)
        self.region_edits.edit_hovered.connect(self._hint_edit)
        self.region_edits.back.connect(self.inspector.list.setFocus)
        self.controls.settings_changed.connect(lambda _settings: self._show_edits())
        self.controls.settings_changed.connect(lambda _settings: self._drop_stale_pending())
        for view in (self.preview, self.compare_view):
            view.clicked.connect(self.pick_at)
        self.inspector.isolate_changed.connect(lambda _isolated: self._show_color_highlight())
        self.document.result_changed.connect(self._show_page_status)
        self.document.result_changed.connect(self._show_freshness)
        self.document.source_changed.connect(self._on_source_changed_for_preview)
        self.document.source_identified.connect(self._on_source_identified)
        # The window's title: the project's name (or the picture's), and whether it has unsaved changes.
        self.document.source_changed.connect(self._show_title)
        self.document.source_changed.connect(self._show_canvas)
        self.document.source_changed.connect(self._sync_commands)  # Save and Close need a picture
        self.document.project_changed.connect(self._show_title)
        self.history.changed.connect(self._show_title)
        # The page shown and the ones undo and redo go to next are kept whatever the cache's budget.
        self.document.result_changed.connect(self._protect_results)
        self.history.changed.connect(self._protect_results)
        self._restore_layout()

        # Get one-time costs (loading/compiling the compiled kernels, first
        # OpenCV/Pillow calls) out of the way while the user picks an image,
        # so the first preview is as fast as later ones.
        threading.Thread(target=_warm_up_pipeline, name="pipeline-warm-up", daemon=True).start()

    # -- The document's picture and page ---------------------------------------
    @property
    def current_image_bgr(self) -> np.ndarray | None:
        """The picture (BGR) the document holds, framed as its settings say (see ``core.framing``), or None: what its
        pages are made of."""
        source = self.document.source()
        return None if source is None else source.framed(self.document.settings().framing)

    @current_image_bgr.setter
    def current_image_bgr(self, image: np.ndarray | None) -> None:
        self.document.set_source(image)

    @property
    def current_page(self) -> GeneratedPage | None:
        """The page last made of the picture (the preview), or None."""
        return self.document.result()

    @current_page.setter
    def current_page(self, page: GeneratedPage | None) -> None:
        self.document.set_result(page)

    # -- Commands: the menu bar, the keyboard and the buttons -------------------
    def _build_commands(self) -> None:
        """Every command as one action (see ``gui.actions``): in the menu bar, on its shortcut, and behind its button,
        enabled as its button is."""
        self.commands = Actions(self)
        self.menus = self.commands.build_menus(self.menuBar())
        # File > Open Recent, under Open: the projects opened or saved last, the ones still there.
        self.recent_menu = QMenu(translate("main_window", "Open &Recent"), self)
        file_menu = self.menus[FILE_MENU]
        after_open = file_menu.actions()[file_menu.actions().index(self.commands["open"]) + 1]
        file_menu.insertMenu(after_open, self.recent_menu)
        self.recent_menu.aboutToShow.connect(self._show_recent)
        c, commands = self.controls, self.commands
        for command_id, method, button in (
            ("open", self.open_image, c.open_button),
            ("generate", self.generate_preview, c.generate_button),
            ("export", self.open_export_dialog, c.export_button),
            ("frame_picture", self.frame_picture, c.frame_button),
        ):
            commands[command_id].triggered.connect(method)
            button.setToolTip(commands[command_id].toolTip())
        c.frame_button.clicked.connect(commands["frame_picture"].trigger)
        commands["frame_picture"].setIconText(translate("main_window", "Frame"))  # its button's, on the tools bar
        self.frame_tool_button.setDefaultAction(commands["frame_picture"])
        self.frame_tool_button.setAccessibleName(translate("main_window", "Frame Picture"))
        self.controls.settings_changed.connect(lambda _settings: self._show_framing())
        # The panel's buttons ask for the commands, so that each one works one way, from wherever it is asked.
        c.open_image_requested.connect(commands["open"].trigger)
        c.generate_requested.connect(commands["generate"].trigger)
        c.export_requested.connect(commands["export"].trigger)
        c.abort_requested.connect(commands["cancel"].trigger)
        commands["cancel"].triggered.connect(self.abort_generation)
        c.abort_button.setToolTip(commands["cancel"].toolTip())
        commands["reset"].triggered.connect(c.request_reset)
        c.confirm_reset = self._confirm_reset
        commands["undo"].triggered.connect(self.undo)
        commands["find"].triggered.connect(self.find_setting)
        commands["redo"].triggered.connect(self.redo)
        self.history.changed.connect(self._show_history)
        self._show_history()
        commands["quit"].triggered.connect(self.close)
        commands["save"].triggered.connect(self.save_project)
        commands["save_as"].triggered.connect(self.save_project_as)
        commands["close"].triggered.connect(self.close_document)
        commands["paste"].triggered.connect(self.paste)
        self.welcome.open_picture_requested.connect(self.open_picture_dialog)
        self.welcome.open_project_requested.connect(self.open_project_dialog)
        self.welcome.open_requested.connect(self.open_path)
        self.welcome.example_requested.connect(self.open_example)
        self.welcome.remove_requested.connect(self.forget_recent)
        commands["about"].triggered.connect(self.show_about)
        commands["shortcuts"].triggered.connect(self.open_shortcuts)
        self.shortcuts_dialog: shortcuts.ShortcutsDialog | None = None
        for version, command_id in VERSION_ACTIONS.items():
            commands[command_id].triggered.connect(lambda _checked=False, v=version: self.version_bar.buttons[v].click())
        self.version_bar.version_changed.connect(lambda v: commands[VERSION_ACTIONS[v]].setChecked(True))
        for command_id, method in zip(ZOOM_ACTIONS, (
            self.preview.zoom_in, self.preview.zoom_out, self.preview.fit_to_window,
            self.preview.zoom_to_printed_pixels, self.preview.zoom_to_print_size,
        )):
            commands[command_id].triggered.connect(method)
        # The rulers, the grid and the sheet's bounds: hidden at first, then as they were left.
        for command_id, method in zip(GUIDE_ACTIONS, (self.preview.set_rulers, self.preview.set_grid,
                                                      self.preview.set_bounds)):
            shown = self._layout.get_bool(command_id, False)
            commands[command_id].setChecked(shown)
            method(shown)
            commands[command_id].toggled.connect(method)
            commands[command_id].toggled.connect(lambda _shown: self._refresh_compare())
        # Comparing: how, and with what.
        for mode, command_id in COMPARE_ACTIONS.items():
            commands[command_id].triggered.connect(lambda _checked=False, m=mode: self.set_compare(m))
        for view, command_id in COMPARE_WITH_ACTIONS.items():
            commands[command_id].triggered.connect(lambda _checked=False, v=view: self.set_compare_with(v))
        self.compare_button.setMenu(commands.submenus[COMPARE_MENU])
        # The detail brush (see ``core.strokes``).
        self._brush_radius = BRUSH_RADIUS
        self._last_brush = MORE  # the brush the Brush button turns on: the last one used
        self.brush_island = BrushIsland(commands, MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS, self._canvas_pane)
        self.brush_island.hide()
        self.brush_island.follow(self.canvas_stack)
        self.brush_island.set_radius(self._brush_radius)
        self.brush_island.radius_changed.connect(self.set_brush_radius)
        self.brush_island.done.connect(self.brush_off)
        self._strengths = self.brush_island.strengths()  # the regions' and the smoothing's, for More and Simpler
        self.brush_island.strengths_changed.connect(self.set_brush_strengths)
        self.brush_button.clicked.connect(lambda on: self.brush_on() if on else self.brush_off())
        for command_id in BRUSH_ACTIONS.values():
            commands[command_id].toggled.connect(lambda _on: self._show_brush())
        self._brush_tips = {command_id: commands[command_id].toolTip()
                            for command_id in (*BRUSH_ACTIONS.values(), "brush_smaller", "brush_larger")}
        commands["brush_smaller"].triggered.connect(lambda: self.resize_brush(1 / BRUSH_STEP))
        commands["brush_larger"].triggered.connect(lambda: self.resize_brush(BRUSH_STEP))
        commands["clear_strokes"].triggered.connect(self.clear_strokes)
        commands["recolor_region"].triggered.connect(lambda: self._popup_region_menu(self.recolor_menu))
        commands["merge_region"].triggered.connect(lambda: self._popup_region_menu(self.merge_menu))
        commands["clear_edits"].triggered.connect(self.clear_edits)
        # The color picked in the palette, changed or merged on every region that has it (Edit > Colors).
        self.change_color_menu = QMenu(translate("main_window", "Change Color"), self)
        self.merge_color_menu = QMenu(translate("main_window", "Merge Color Into"), self)
        self.change_color_menu.aboutToShow.connect(self._fill_change_color_menu)
        self.merge_color_menu.aboutToShow.connect(self._fill_merge_color_menu)
        self.inspector.color_selected.connect(lambda _index: self._sync_palette_commands())
        commands["use_colors_as_paints"].triggered.connect(self.use_colors_as_paints)
        self._colors_as_paints_tip = commands["use_colors_as_paints"].toolTip()
        self._color_edit_tips = {command_id: commands[command_id].toolTip()
                                 for command_id in ("change_color", "merge_color")}
        commands["change_color"].triggered.connect(lambda: self._popup_palette_menu(self.change_color_menu))
        commands["merge_color"].triggered.connect(lambda: self._popup_palette_menu(self.merge_color_menu))
        self.inspector.menu_actions = (commands["use_colors_as_paints"], self.change_color_menu,
                                       self.merge_color_menu)
        commands["recolor_tool"].setIconText(translate("main_window", "Recolor"))  # its button's, on the island
        commands["merge_tool"].setIconText(translate("main_window", "Merge"))
        commands["erase_edits"].setIconText(translate("main_window", "Eraser"))
        commands["show_edits"].setIconText(translate("main_window", "Show Edits"))
        commands["show_edits"].setChecked(True)  # while the region tools are on
        commands["split_region"].setIconText(translate("main_window", "Split"))
        self.region_inspector.fix_button.setDefaultAction(commands["merge_into_neighbor"])
        commands["merge_into_neighbor"].triggered.connect(self.merge_into_neighbor)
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
        self.regions_island = RegionsIsland(commands, self._canvas_pane)
        self.regions_island.hide()
        self.regions_island.follow(self.canvas_stack)
        self.regions_island.done.connect(self.region_tools_off)
        self.regions_island.color_menu.aboutToShow.connect(self._fill_paint_menu)
        commands["show_edits"].toggled.connect(lambda _on: self._show_edit_marks())
        self.controls.settings_changed.connect(lambda _settings: self._show_edit_marks())
        self.controls.settings_changed.connect(lambda _settings: self._show_facts())
        # Background: Leave blank's model, held only while it is chosen; and why a page couldn't leave its background
        # blank, told once a picture (see ``_tell_notice``).
        self.controls.settings_changed.connect(lambda _settings: self._let_go_of_the_cutout())
        self._told_notice: tuple | None = None
        self.model_dialog: ModelDownloadDialog | None = None
        self.regions_button.clicked.connect(lambda on: self.region_tools_on() if on else self.region_tools_off())
        for command_id in REGION_TOOL_COMMANDS:
            commands[command_id].toggled.connect(lambda on, c=command_id: self._on_region_tool(c, on))
        for command_id in BRUSH_ACTIONS.values():
            # The brush and the region tools take the left button: one at a time.
            commands[command_id].toggled.connect(lambda on: on and self.region_tools_off())
        # The page without its region edits, while asked for: the view shown before it.
        self._before_without = None  # a view (``Version``, or another of the canvas's)
        commands["without_edits"].toggled.connect(self._on_without_edits)
        for view in (self.preview, self.compare_view):
            view.peek.connect(self._on_peek)
        # While a split line is drawn, the parts it would make, at most every SPLIT_PREVIEW_MS.
        self._split_drawn = None  # the line so far, as shares of the page
        self._split_boxes = None  # (the region map, its boxes), found once a page
        self._split_timer = QTimer(self)
        self._split_timer.setSingleShot(True)
        self._split_timer.setInterval(SPLIT_PREVIEW_MS)
        self._split_timer.timeout.connect(self._show_split_preview)
        for view in (self.preview, self.compare_view):
            view.line_drawn.connect(self.split_along)
            view.line_moved.connect(lambda points, v=view: self._on_line_moved(v, points))
            view.tool_pressed.connect(self._on_tool_pressed)
            view.tool_moved.connect(self._on_tool_moved)
            view.tool_released.connect(self._on_tool_released)
            view.tool_dropped.connect(self._on_tool_dropped)
        commands["detail_areas"].toggled.connect(lambda _shown: self._show_detail_areas())
        for view in (self.preview, self.compare_view):
            view.level_text = self.detail_level_text
            view.mark_text = self.edit_mark_text
            view.stroke_painted.connect(self._on_stroke_painted)
            view.brush_step.connect(lambda step: self.resize_brush(BRUSH_STEP ** step))
        # A page made again a moment after the last stroke, so that strokes painted in a row make one page.
        self._stroke_timer = QTimer(self)
        self._stroke_timer.setSingleShot(True)
        self._stroke_timer.setInterval(STROKE_DELAY_MS)
        self._stroke_timer.timeout.connect(self._generate_after_stroke)
        for mode, command_id in VISION_ACTIONS.items():
            commands[command_id].triggered.connect(lambda _checked=False, m=mode: self.set_vision(m))
        self.set_vision(vision.NORMAL)  # the badge's text and name, hidden
        self._show_previous_state()
        manager = theme.current()
        for mode, command_id in THEME_ACTIONS.items():
            action = commands[command_id]
            action.setEnabled(manager is not None)
            if manager is not None:
                action.triggered.connect(lambda _checked=False, m=mode: self._set_theme_mode(m))
        if manager is not None:
            commands[THEME_ACTIONS[manager.mode()]].setChecked(True)
            manager.mode_changed.connect(self._show_theme_mode)  # a method: it stops with the window
            manager.changed.connect(self._show_tool_icons)
        self._build_toolbar()
        self.activity_bar.activity_chosen.connect(self._on_activity_chosen)
        for category, command_id in ACTIVITY_ACTIONS.items():
            commands[command_id].triggered.connect(lambda _checked=False, c=category: self.show_activity(c))
        commands["toggle_sidebar"].triggered.connect(self.set_sidebar_visible)
        commands["toggle_inspector"].triggered.connect(self.set_inspector_visible)
        commands["focus_mode"].triggered.connect(self.set_focus_mode)
        commands["reset_layout"].triggered.connect(self.reset_layout)
        commands["preferences"].triggered.connect(self.open_preferences)
        self.preferences = preferences.Preferences(self._store, self)
        self.preferences_dialog: preferences.PreferencesDialog | None = None
        self.preferences.changed.connect(self._apply_preference)
        self._apply_preference()
        commands["toggle_diagnostics"].triggered.connect(self.set_diagnostics_visible)
        # Enabled as the buttons are: whatever turns one on or off turns its command with it.
        self._enablement = _Watcher(self._sync_commands, self)
        for widget in (c.open_button, c.generate_button, c.export_button, c.abort_button, c.progress_row,
                       self.version_bar, self.zoom_bar):
            widget.installEventFilter(self._enablement)
        self._sync_commands()
        self._show_canvas()
        accessibility.name_parts(self)  # the toolbars' overflow buttons and the search fields' clear buttons
        accessibility.follow_focus()  # a control reached with the keyboard scrolls into view

    def _sync_commands(self) -> None:
        if not all(isValid(widget) for widget in (self.version_bar, self.zoom_bar, self.controls)):
            return  # the window torn down: its bars are deleted one by one, each hidden as it goes
        c, commands = self.controls, self.commands
        commands["open"].setEnabled(c.open_button.isEnabled())
        commands["generate"].setEnabled(c.generate_button.isEnabled())
        commands["export"].setEnabled(c.export_button.isEnabled())
        picture = self.current_image_bgr is not None
        for command_id in ("save", "save_as", "close"):
            commands[command_id].setEnabled(picture)
        commands["frame_picture"].setEnabled(picture and c.open_button.isEnabled())
        c.frame_button.setEnabled(commands["frame_picture"].isEnabled())
        commands["cancel"].setEnabled(not c.progress_row.isHidden() and c.abort_button.isEnabled())
        for command_id in VERSION_ACTIONS.values():
            commands[command_id].setEnabled(self.version_bar.isEnabled())
        for command_id in ZOOM_ACTIONS:
            commands[command_id].setEnabled(self.zoom_bar.isEnabled())
        if hasattr(self, "_brush_tips"):
            self._sync_brush_commands()
        if hasattr(self, "regions_island") and isValid(self.regions_button):
            self._sync_edit_commands()  # not while the window is torn down: its buttons are deleted before it
        # One button starts the page or stops it, whichever can be done.
        if hasattr(self, "run_button"):
            busy = not c.progress_row.isHidden()
            wanted = commands["cancel"] if busy else commands["generate"]
            if self.run_button.defaultAction() is not wanted:
                self.run_button.setDefaultAction(wanted)

    def _build_toolbar(self) -> None:
        """The global toolbar: Open, Generate (Cancel while a page is made), Export; the panel toggles at its end."""
        commands = self.commands
        bar = QToolBar(translate("main_window", "Main"))
        bar.setObjectName("mainToolbar")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        bar.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.TopToolBarArea, bar)
        bar.addAction(commands["open"])
        self.run_button = QToolButton()
        self.run_button.setObjectName("runButton")
        self.run_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.run_button.setDefaultAction(commands["generate"])
        bar.addWidget(self.run_button)
        bar.addAction(commands["export"])
        gap = QWidget()
        gap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar.addWidget(gap)
        for command_id in ("toggle_sidebar", "toggle_inspector", "focus_mode"):
            bar.addAction(commands[command_id])
            button = bar.widgetForAction(commands[command_id])
            button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.toolbar = bar

    # -- The workspace's layout ---------------------------------------------------
    def show_activity(self, category: str) -> None:
        """Show ``category``'s settings in the sidebar (or the analysis), unfolding it if it was folded away."""
        self.controls.show_category(category)
        self.activity_bar.set_current(category)
        self.commands[ACTIVITY_ACTIONS[category]].setChecked(True)
        self.set_sidebar_visible(True)
        self._analyze_page()

    def _on_activity_chosen(self, category: str) -> None:
        # The page already shown, clicked: the sidebar folds away; clicked again, it comes back.
        if category == self.controls.category() and self.sidebar_visible():
            self.set_sidebar_visible(False)
        else:
            self.show_activity(category)

    def sidebar_visible(self) -> bool:
        return not self.controls.isHidden()

    def inspector_visible(self) -> bool:
        return not self.inspector.isHidden()

    def set_sidebar_visible(self, visible: bool) -> None:
        self._set_panel_visible("sidebar", self.controls, visible)
        if visible and hasattr(self, "analysis"):
            self._analyze_page()  # the analysis shown again: measured, if this page isn't yet

    def set_inspector_visible(self, visible: bool) -> None:
        self._set_panel_visible("inspector", self.inspector, visible)

    def _set_panel_visible(self, name: str, widget: QWidget, visible: bool) -> None:
        if self._focus is not None:
            self.set_focus_mode(False)  # asking for a panel ends focus mode
        self._auto_hidden.discard(name)  # the user's choice now, whatever the window's width
        widget.setVisible(visible)
        self._show_panel_state()

    def _show_panel_state(self) -> None:
        self.commands["toggle_sidebar"].setChecked(self.sidebar_visible())
        self.commands["toggle_inspector"].setChecked(self.inspector_visible())
        self.commands["focus_mode"].setChecked(self._focus is not None)
        self.commands["toggle_diagnostics"].setChecked(not self.diagnostics.isHidden())

    def in_focus_mode(self) -> bool:
        return self._focus is not None

    def set_vision(self, mode: str) -> None:
        """Show the canvas as seen with ``mode``'s color vision (``gui.vision``): both canvases, never an export."""
        for view in (self.preview, self.compare_view):
            view.set_vision(mode)
        self.commands[VISION_ACTIONS[mode]].setChecked(True)
        name = translate("vision", vision.NAMES[mode])
        description = translate("vision", vision.DESCRIPTIONS[mode])
        self.vision_badge.setText(translate("main_window", "{name} simulation").format(name=name))
        self.vision_badge.setToolTip(translate("main_window", "{description}, on the screen only: the exports keep "
                                               "the page's colors. Click to show its own colors.")
                                     .format(description=description))
        self.vision_badge.setAccessibleName(translate("main_window", "{name} simulation: show the page's own "
                                                                     "colors").format(name=name))
        self._vision_badge_action.setVisible(mode != vision.NORMAL)

    def set_focus_mode(self, on: bool) -> None:
        """Hide every panel around the page (the toolbar, the activity bar, the sidebar, the inspector, the
        diagnostics and the status bar), or put them back exactly as they were."""
        if on == (self._focus is not None):
            self._show_panel_state()
            return
        panels = (self.toolbar, self.activity_bar, self.controls, self.inspector, self.diagnostics, self.statusBar())
        if on:
            self._focus = {"shown": [not panel.isHidden() for panel in panels], "sizes": self.splitter.sizes()}
            for panel in panels:
                panel.hide()
            self.notify(INFO, translate("main_window", FOCUS_HINT))
        else:
            focus, self._focus = self._focus, None
            for panel, shown in zip(panels, focus["shown"]):
                panel.setVisible(shown)
            self.splitter.setSizes(focus["sizes"])
            self._reflow()
            if self.notification.isVisible() and self.notification.text.text() == translate("main_window", FOCUS_HINT):
                self.notification.dismiss()
        self.exit_focus_action.setVisible(on)
        self._show_panel_state()

    def keyPressEvent(self, event) -> None:
        # Esc leaves focus mode (when it isn't cancelling a page: Cancel's shortcut takes it first).
        if event.key() == Qt.Key_Escape and self._focus is not None:
            self.set_focus_mode(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reflow()

    def _reflow(self) -> None:
        """On a narrow window fold the inspector away, then the sidebar; bring back what was folded so as the window
        widens. What the user folded stays folded."""
        if not hasattr(self, "inspector"):
            return  # still being built
        if self._focus is None:
            width = self.width()
            for name, threshold, widget in (
                ("inspector", INSPECTOR_MIN_WINDOW, self.inspector), ("sidebar", SIDEBAR_MIN_WINDOW, self.controls),
            ):
                if width < threshold and not widget.isHidden():
                    widget.hide()
                    self._auto_hidden.add(name)
                elif width >= threshold and name in self._auto_hidden:
                    widget.show()
                    self._auto_hidden.discard(name)
        if hasattr(self, "commands"):
            self._show_panel_state()

    def _wanted(self, name: str, widget: QWidget) -> bool:
        """Whether the user wants the panel ``name`` shown: shown, or folded away only by the window's width or by
        focus mode."""
        if self._focus is not None:
            index = {"sidebar": 2, "inspector": 3}[name]
            return self._focus["shown"][index] or name in self._auto_hidden
        return not widget.isHidden() or name in self._auto_hidden

    def _default_split(self) -> list[int]:
        """The panels' widths as the window starts: the sidebar as wide as its rows need side by side."""
        sidebar, canvas, inspector = DEFAULT_SPLIT
        return [max(sidebar, self.controls.preferred_width()), canvas, inspector]

    def _restore_layout(self) -> None:
        """The arrangement kept from the last run, where there is one."""
        self._default_expanded = {name: section.is_expanded() for name, section in self.controls.sections.items()}
        layout = self._layout
        geometry = layout.get_bytes("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        split = layout.get_bytes("splitter")
        if split is not None:
            self.splitter.restoreState(split)
        activity = layout.get("activity", DEFAULT_ACTIVITY)
        self.controls.show_category(activity if activity in ACTIVITY_ACTIONS else DEFAULT_ACTIVITY)
        self.activity_bar.set_current(self.controls.category())
        self.commands[ACTIVITY_ACTIONS[self.controls.category()]].setChecked(True)
        for name, section in self.controls.sections.items():
            section.toggle.setChecked(layout.get_bool(f"expanded/{name}", self._default_expanded[name]))
        self.controls.setVisible(layout.get_bool("sidebar", True))
        self.inspector.setVisible(layout.get_bool("inspector", True))
        self._reflow()
        self._show_panel_state()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._scroll_restored:
            self._scroll_restored = True
            # Once the pages are laid out, so that their scroll ranges reach the positions kept.
            QTimer.singleShot(0, self._restore_scroll)

    def _restore_scroll(self) -> None:
        """Each page's scroll position as kept. A page whose layout hasn't reached its full height yet (its rows'
        heights depend on its width, settled over more than one pass) gets its position as its range grows to it, for
        up to ``SCROLL_RESTORE_MS``, so that a section unfolded later never moves it."""
        self._scroll_pending = {}
        for category, scroll in self.controls.scrolls.items():
            bar = scroll.verticalScrollBar()
            wanted = self._layout.get_int(f"scroll/{category}", 0)
            bar.setValue(wanted)
            if bar.value() != wanted:
                self._scroll_pending[category] = wanted
                bar.rangeChanged.connect(self._on_scroll_range)
        if self._scroll_pending:
            QTimer.singleShot(SCROLL_RESTORE_MS, self._end_scroll_restore)

    def _on_scroll_range(self, _minimum: int, _maximum: int) -> None:
        for category, wanted in list(self._scroll_pending.items()):
            bar = self.controls.scrolls[category].verticalScrollBar()
            bar.setValue(wanted)
            if bar.value() == wanted:
                del self._scroll_pending[category]
                bar.rangeChanged.disconnect(self._on_scroll_range)

    def _end_scroll_restore(self) -> None:
        for category in self._scroll_pending:
            self.controls.scrolls[category].verticalScrollBar().rangeChanged.disconnect(self._on_scroll_range)
        self._scroll_pending = {}

    def save_layout(self) -> None:
        """Keep the arrangement for the next run."""
        layout = self._layout
        layout.set("geometry", self.saveGeometry())
        layout.set("splitter", self.splitter.saveState() if self._focus is None else layout.get_bytes("splitter"))
        layout.set("activity", self.controls.category())
        layout.set("sidebar", self._wanted("sidebar", self.controls))
        layout.set("inspector", self._wanted("inspector", self.inspector))
        for command_id in GUIDE_ACTIONS:
            layout.set(command_id, self.commands[command_id].isChecked())
        for category, scroll in self.controls.scrolls.items():
            layout.set(f"scroll/{category}", scroll.verticalScrollBar().value())
        for name, section in self.controls.sections.items():
            layout.set(f"expanded/{name}", section.is_expanded())

    def reset_layout(self) -> None:
        """Put the panels back where they start: both shown, at their first sizes, the Generation page at its top
        with its sections folded as they start. The window's own size stays."""
        if self._focus is not None:
            self.set_focus_mode(False)
        self._layout.clear()
        self._auto_hidden.clear()
        for command_id in GUIDE_ACTIONS:
            self.commands[command_id].setChecked(False)
        self._end_scroll_restore()
        self.controls.show()
        self.inspector.show()
        self.splitter.setSizes(self._default_split())
        for name, section in self.controls.sections.items():
            section.toggle.setChecked(self._default_expanded[name])
        for scroll in self.controls.scrolls.values():
            scroll.verticalScrollBar().setValue(0)
        self.show_activity(DEFAULT_ACTIVITY)
        self._reflow()

    # -- Preferences: how the app looks and works, apart from the page's settings and their undo -------------
    def _apply_preference(self, key: str | None = None) -> None:
        prefs = self.preferences
        if key in (None, preferences.UNITS_KEY):
            self.controls.set_length_units(prefs.units())
            self.preview.set_units(prefs.units())
            self._refresh_compare()
        if key in (None, preferences.CANVAS_KEY):
            preferences.apply_canvas(self.preview, prefs.canvas_color())
            preferences.apply_canvas(self.compare_view, prefs.canvas_color())
        if key in (None, preferences.CACHE_KEY):
            pipeline.set_cache_pages(prefs.cache_pages())
        if key in (None, preferences.RESULTS_KEY):
            self.results.set_budget(prefs.result_memory())
        if key in (None, preferences.RECOVERY_KEY):
            every = prefs.recovery_every_ms()
            if every is None or self.recovery is None:
                self._recovery_timer.stop()
            else:
                self._recovery_timer.start(every)
        if key in (preferences.REDRAW_KEY, preferences.AUTO_KEY):
            self._schedule_redraw()
            self._show_freshness()

    def open_shortcuts(self) -> None:
        """Help > Keyboard Shortcuts, made the first time; beside the window, not in its way."""
        if self.shortcuts_dialog is None:
            self.shortcuts_dialog = shortcuts.ShortcutsDialog(self.commands, self)
            accessibility.name_parts(self.shortcuts_dialog)
        self.shortcuts_dialog.show()
        self.shortcuts_dialog.raise_()
        self.shortcuts_dialog.activateWindow()

    def open_preferences(self) -> None:
        """The Preferences dialog, made the first time."""
        if self.preferences_dialog is None:
            self.preferences_dialog = preferences.PreferencesDialog(self.preferences, self.commands, self)
            self.preferences_dialog.reset_layout_requested.connect(self.reset_layout)
            self.preferences_dialog.clear_requested.connect(self.results.clear)
        self.preferences_dialog.show()
        self.preferences_dialog.raise_()
        self.preferences_dialog.activateWindow()

    def _show_theme_mode(self, mode: str) -> None:
        self.commands[THEME_ACTIONS[mode]].setChecked(True)

    def _set_theme_mode(self, mode: str) -> None:
        manager = theme.current()
        if manager is not None:
            manager.set_mode(mode)  # its mode_changed checks the mode's command

    # -- Feedback: the status bar, notifications and the diagnostics ------------------
    def _say(self, text: str, state: str = IDLE) -> None:
        """Say ``text`` in the status bar, in ``state`` (see ``gui.status``)."""
        self.status.set_state(text, state)

    def notify(self, level: str, text: str, actions=()) -> None:
        """Tell ``text`` in the banner over the page (see ``NotificationBar.notify``)."""
        self.notification.notify(level, text, tuple(actions))

    def _details(self) -> tuple[str, object]:
        """A notification's action that shows the last error in the diagnostics, with its details."""
        return (translate("main_window", "Details"), self.show_last_error)

    def show_last_error(self) -> None:
        self.set_diagnostics_visible(True)
        errors = [entry for entry in self.diagnostics.entries if entry.level == ERROR]
        if errors:
            self.diagnostics.select(errors[-1])

    def set_diagnostics_visible(self, on: bool) -> None:
        self.diagnostics.setVisible(bool(on))
        self._show_panel_state()

    def _show_page_status(self) -> None:
        """The page's colors, regions and size in the status bar."""
        page = self.current_page
        if page is None or page.drawing is None:
            self.status.set_page(None, None)
            self.status.set_size(None, None)
            return
        paper = page.drawing.style.paper_format
        self.status.set_page(page.num_colors_used, page.num_regions)
        self.status.set_size(page.page.size, print_scale(page.page.size, paper).printed_size_mm,
                             difficulty.sheet_name(paper))

    def show_about(self) -> None:
        QMessageBox.about(self, translate("main_window", "About Tessellatum"), about_text())

    # -- Open -----------------------------------------------------------
    def open_image(self) -> None:
        """File > Open: a picture, or a project saved before."""
        path_str, _ = QFileDialog.getOpenFileName(self, translate("main_window", "Open"), self._folder(),
                                                  open_filter())
        if path_str:
            self.open_path(Path(path_str))

    def open_path(self, path: Path) -> None:
        """Open ``path``: a project (``.tessellatum``) in place of the document, or a picture into it, as one step
        to undo. A file that can't be read says why and leaves the work as it was."""
        path = Path(path)
        if path.suffix.lower() == projects.SUFFIX:
            self.open_project(path)
            return
        if path.suffix.lower() not in PICTURE_SUFFIXES:
            self._open_failed(path, ValueError("Tessellatum opens pictures (PNG, JPEG, BMP, WebP, TIFF, GIF) and "
                                               f"projects ({projects.SUFFIX})"))
            return
        try:
            if path.stat().st_size > projects.MAX_SOURCE:  # refused before it is read
                raise projects.ProjectError("it is larger than Tessellatum opens")
            data = path.read_bytes()
            # As from the file itself, its bytes kept for a project, and checked as a project's picture is: whatever
            # opens can be saved and recovered.
            image = projects.decode_image(data, "it")
        except Exception as exc:  # noqa: BLE001
            self._open_failed(path, exc)
            return
        self._open_picture(image, path, data, None)
        self._remember_recent(path, RECENT_PICTURES_KEY)

    def _open_failed(self, path: Path, exc: Exception) -> None:
        text = translate("main_window", "Could not open {0}: {exc}").format(path.name, exc=exc)
        self.diagnostics.add(ERROR, text)
        self._say(text, FAILED)
        self.notify(ERROR, text)

    def _show_source(self, image: np.ndarray | None, path: Path | None, data: bytes | None = None,
                     name: str | None = None) -> None:
        """Work on ``image``, read from ``path`` (or a file named ``name``, its bytes ``data``), or on no picture: the
        last picture's page dropped."""
        self.document.set_source(image, path, data=data, name=name)  # drops the last picture's page
        self._source_shown()

    def _source_shown(self) -> None:
        """Show the document's picture, just set, in the panel and the status bar."""
        source = self.document.source()
        image, path = (None, None) if source is None else (self.current_image_bgr, source.path)  # framed
        self._drop_print_page()
        self.controls.set_export_enabled(False)
        self.version_bar.setEnabled(False)  # the preview left showing is the last picture's, until the next one
        if image is None:
            self.controls.set_picture_size(None)
            self._say(translate("main_window", "No picture open."))
            self._sync_commands()
            return
        self.controls.set_thumbnail(_bgr_to_pixmap(image))
        height, width = image.shape[:2]
        name = source.name or translate("main_window", "the picture")
        self.controls.set_picture_size((width, height), source.name or "")
        self._framing_shown = self.controls.framing()
        self._say(translate("main_window", "Loaded {name}. Click \"Generate Preview\".").format(name=name))
        self._sync_commands()

    # -- Framing the picture (see ``core.framing``) ---------------------------------------------------------------
    def frame_picture(self) -> None:
        """Frame Picture: crop, turn, mirror or straighten the picture in a dialog; one step to undo, and the page made
        again."""
        source = self.document.source()
        if source is None:
            return
        height, width = source.image.shape[:2]
        upright = framings.from_exif(framings.exif_orientation(source.data), (width, height)) if source.data             else framings.IDENTITY
        paper = self.controls.get_page_style().paper_format
        dialog = FrameDialog(source.image, self.controls.framing(), upright, paper.printable_mm(), self)
        if dialog.exec() != QDialog.Accepted:
            return
        self.set_framing(dialog.framing())

    def set_framing(self, framing) -> None:
        """Frame the picture by ``framing`` (``core.framing.Framing``): one step to undo, and the page made again."""
        if self.document.source() is None or framing == self.controls.framing():
            return
        self.controls.set_framing(framing, translate("main_window", "Frame Picture"))
        self._generate_after_stroke()

    def _show_framing(self) -> None:
        """The panel's thumbnail and size, of the picture as framed, once the framing changed (a frame, an undo)."""
        framing = self.controls.framing()
        source = self.document.source()
        if source is None or framing == getattr(self, "_framing_shown", None):
            return
        self._framing_shown = framing
        image = source.framed(framing)
        self.controls.set_thumbnail(_bgr_to_pixmap(image))
        height, width = image.shape[:2]
        self.controls.set_picture_size((width, height), source.name or "")

    def find_setting(self) -> None:
        """The focus in the settings search, the sidebar shown for it (out of focus mode, if in it)."""
        if self._focus is not None:
            self.set_focus_mode(False)
        if not self.sidebar_visible():
            self.set_sidebar_visible(True)
        self.controls.search.start()

    # -- Undo and redo ------------------------------------------------------
    def _on_settings_edited(self, _settings: DocumentSettings) -> None:
        # Recorded once the edits made in one go are all in: a preset sets many settings, each announced.
        if self._restoring or self._record_scheduled:
            return
        self._record_scheduled = True
        QTimer.singleShot(0, self._record_settings)

    def _record_settings(self) -> None:
        self._record_scheduled = False
        label, self.controls.edit_label = self.controls.edit_label, None
        if self._restoring:
            return
        before, after = self._recorded, self.controls.snapshot()
        if after == before:
            return
        self._recorded = after
        self.history.record_settings(before, after, label or after.change_text(before))

    def undo(self) -> None:
        if self._record_scheduled:
            self._record_settings()  # an edit not recorded yet is the one to undo
        self._move(self.history.undo)

    def redo(self) -> None:
        if self._record_scheduled:
            self._record_settings()
        self._move(self.history.redo)

    def _move(self, step) -> None:
        # The state is put back before the history's place moves: the pages kept are protected for the new place
        # once both are done, so that the page left, a neighbor still, is never evicted in between.
        self._moving = True
        try:
            step()
        finally:
            self._moving = False
        self._protect_results()

    def _restore_settings(self, settings: DocumentSettings) -> None:
        self._restoring = True
        try:
            self.controls.show_settings(settings)
        finally:
            self._restoring = False
        self.controls.edit_label = None
        self._recorded = self.controls.snapshot()
        self._sync_palette_commands()
        self._on_settings_changed_for_preview()
        self._regenerate_if_made()
        self._sync_brush_commands()
        self._show_detail_areas()

    # -- Whether the preview is the page the settings make (see ``gui.freshness``) ------------
    def _on_settings_changed_for_preview(self, _settings=None) -> None:
        if self._restoring:
            return  # once the settings restored are all shown (see _restore_settings)
        self._outcome = None  # a cancelled or failed preview's label holds until something changes
        self._restore_cached()
        self._schedule_redraw()
        self._show_freshness()
        self._sync_palette_commands()  # a look can take the paints away

    def _on_source_changed_for_preview(self) -> None:
        # Another picture, however it came: no redraw of the last one's page, no label of its outcome, and no time
        # known for its pages.
        self._redraw_timer.stop()
        self._auto_timer.stop()
        self._last_full_s = None
        self._outcome = None
        self._show_freshness()

    def _preview_basis(self) -> DocumentSettings | None:
        """The settings of the page the preview shows or is about to: the one being made, else the one shown; None
        with neither."""
        job = self.jobs.current(PREVIEW)
        if job is not None:
            return job.settings
        return self.document.result_settings() if self.current_page is not None else None

    def _redraw_pending(self) -> bool:
        """Whether the settings changed since the preview's page only in ways that draw it again (the lines, the
        numbers, the tone), and the preferences have that done by itself: it then is, in a moment."""
        delay = self.preferences.redraw_after_ms() if hasattr(self, "preferences") else None
        basis = self._preview_basis()
        if delay is None or basis is None or self.current_image_bgr is None:
            return False
        changed = self.controls.snapshot().changed_entries(basis)
        return bool(changed) and registry.update_policy(changed) == registry.DEBOUNCED

    def _explicit_change(self) -> bool:
        """Whether the settings changed since the preview's page (or the one being made) in a way that makes it
        again: the registry's explicit policy."""
        basis = self._preview_basis()
        if basis is None or self.current_image_bgr is None:
            return False
        changed = self.controls.snapshot().changed_entries(basis)
        return bool(changed) and registry.update_policy(changed) == registry.EXPLICIT

    def _auto_pending(self) -> bool:
        """Whether the settings changed in a way that makes the page again, and the preferences have that done by
        itself (always, or while the picture's last page was quick): it then is, in a second."""
        mode = self.preferences.auto_generate() if hasattr(self, "preferences") else preferences.OFF
        if mode == preferences.OFF or not self._explicit_change():
            return False
        return mode == preferences.ALWAYS or self._quick()

    def _quick(self) -> bool:
        """Whether the picture's last page made afresh took under ``preferences.QUICK_S``."""
        return self._last_full_s is not None and self._last_full_s < preferences.QUICK_S

    def _waits_for_slow_page(self) -> bool:
        """Whether a change that makes the page again waits for Generate Preview only because the picture's last page
        was slow (When it's quick)."""
        return (hasattr(self, "preferences") and self.preferences.auto_generate() == preferences.QUICK
                and self._last_full_s is not None and not self._quick() and self._explicit_change())

    def _schedule_redraw(self) -> None:
        """Draw the preview again a moment after the last change, if it only draws it again (see
        ``_redraw_pending``), or make it again a second after, if the preferences have that done by itself (see
        ``_auto_pending``); otherwise forget what waited: Generate Preview makes the page."""
        if self._redraw_pending():
            self._redraw_timer.start(self.preferences.redraw_after_ms())
        else:
            self._redraw_timer.stop()
        if self._auto_pending():
            self._auto_timer.start(preferences.AUTO_AFTER_MS)
        else:
            self._auto_timer.stop()

    def _auto_generate(self) -> None:
        """The page made by itself, a second after the last change that makes it again. It supersedes a preview
        being made; it waits for an export to finish (which schedules it again)."""
        if not self._auto_pending() or self._exporting() or self.jobs.is_running(EXPORT):
            return
        self._start_preview(auto=True)

    def _redraw(self) -> None:
        """The redraw due: the preview made again with the settings as they are, the stage cache keeping its regions
        (see ``pipeline``). It supersedes a preview being made; it waits for an export to finish."""
        if not self._redraw_pending() or self._exporting() or self.jobs.is_running(EXPORT):
            return
        self._start_preview(redraw=True)

    def _show_freshness(self) -> None:
        """Show the preview's state on the canvas's bar (see ``gui.freshness``), and say in the status bar when the
        preview shown isn't made with the settings as they are, naming what changed, and that it is ready again once
        they are back. The status bar is left alone while a page is being made, or after one was cancelled or failed,
        which it says."""
        made_with = self.document.result_settings()
        has_page = self.current_page is not None and made_with is not None
        now = self.controls.snapshot()
        changed = now.changes_from(made_with) if has_page else ()
        state = freshness.preview_state(has_page, self.jobs.is_running(PREVIEW), changed, self._outcome)
        redraw, auto, slow = self._redraw_pending(), self._auto_pending(), self._waits_for_slow_page()
        names = ", ".join(changed[:STALE_NAMED])
        if len(changed) > STALE_NAMED:
            names += translate("main_window", " and {0} more").format(len(changed) - STALE_NAMED)
        took = (
            translate("main_window", "the last page took {0:.1f} s, too long to make by itself").format(
                self._last_full_s
            )
            if slow
            else ""
        )
        then = (
            translate("main_window", "It is drawn again in a moment.")
            if redraw
            else (
                translate("main_window", "It is made again in a moment.")
                if auto
                else (
                    translate("main_window", "Generate Preview (F5) makes it again: {took}.").format(took=took)
                    if slow
                    else translate("main_window", "Generate Preview (F5) makes it again.")
                )
            )
        )
        detail = {
            freshness.NO_PREVIEW: (
                translate("main_window", "No page made yet: Generate Preview (F5) makes one of the picture.")
                if self.current_image_bgr is not None
                else translate("main_window", "Open a picture to make a page of it.")
            ),
            freshness.CURRENT: translate("main_window", "The page shown is the one the settings make."),
            freshness.MODIFIED: translate(
                "main_window", "Changed since the page shown was made: {names}. {then}"
            ).format(names=names, then=then),
            freshness.PROCESSING: translate(
                "main_window", "A page is being made; the one shown stays until it is ready."
            ),
            freshness.CANCELLED: (
                translate("main_window", "The last preview was cancelled; the page shown is the one made before it.")
                if has_page
                else translate("main_window", "The last preview was cancelled.")
            ),
            freshness.FAILED: (
                translate(
                    "main_window",
                    "The last preview failed (see View > Diagnostics); the page shown is the one made before it.",
                )
                if has_page
                else translate("main_window", "The last preview failed (see View > Diagnostics).")
            ),
        }[state]
        self.freshness.set_state(state, detail, has_page)
        if self._making() or state not in (freshness.MODIFIED, freshness.CURRENT):
            return
        if changed:
            self._stale = True
            then = (
                translate("main_window", "it is drawn again in a moment")
                if redraw
                else (
                    translate("main_window", "it is made again in a moment")
                    if auto
                    else (
                        translate("main_window", "Generate Preview to see the page with them")
                        if len(changed) > 1
                        else translate("main_window", "Generate Preview to see the page with it")
                    )
                    + (f" ({took})" if slow else "")
                )
            )
            self._say(
                translate("main_window", "The preview is out of date ({names} changed): {then}.").format(
                    names=names, then=then
                )
            )
        elif self._stale:
            self._stale = False
            self._say(self._ready_message, DONE)

    def _restore_source(self, source) -> None:
        """Work on ``source`` again (a ``Source``, or None), an Open undone or redone: its page shown at once if it is
        kept for the settings as they are, else made again in the background if it had one."""
        self.document.restore_source(source)
        self._source_shown()
        self._restore_cached()
        self._regenerate_if_made()

    # -- Pages kept (see ``app.results``) ------------------------------------------
    def _result_key(self, settings: DocumentSettings | None = None) -> ResultKey | None:
        """The key of the page ``settings`` (by default the panel's) make of the picture; None without a picture or
        before its hash is known."""
        source = self.document.source()
        if source is None:
            return None
        return ResultKey.of(source.content_hash, settings if settings is not None else self.controls.snapshot())

    def _shown_is_current(self, now: DocumentSettings) -> bool:
        made = self.document.result_settings()
        return self.current_page is not None and made is not None and made.generation_key() == now.generation_key()

    def _restore_cached(self) -> bool:
        """Show the page the settings as they are make, if it is kept: at once, with no page made. A preview being
        made with other settings is dropped (as it is when the page shown is already the one they make). Not while an
        export waits for its page or is written: it goes ahead after. True if a page kept was shown."""
        if self.current_image_bgr is None or self._exporting() or self.jobs.is_running(EXPORT):
            return False
        now = self.controls.snapshot()
        job = self.jobs.current(PREVIEW)
        stale_job = job is not None and job.settings.generation_key() != now.generation_key()
        if self._shown_is_current(now):
            if stale_job:
                self.jobs.drop(PREVIEW)
                self.controls.set_busy(False)
                self._say(self._ready_message or translate("main_window", "Preview ready."), DONE)
            return False
        entry = self.results.get(self._result_key(now))
        if entry is None:
            return False
        started = time.perf_counter()
        if job is not None:
            self.jobs.drop(PREVIEW)
        self._redraw_timer.stop()
        self._outcome = None
        self.document.set_settings(now)
        self._show_result(entry.page, now, translate("main_window", "Preview ready: the page made before with "
                                                                    "these settings."), entry.print_page)
        self.last_restore_ms = (time.perf_counter() - started) * 1000
        return True

    def _regenerate_if_made(self) -> None:
        """A state put back that had a page, no longer kept: make it again in the background, the page shown kept
        and labeled out of date meanwhile."""
        if self.current_image_bgr is None or self._exporting() or self.jobs.is_running(EXPORT):
            return
        now = self.controls.snapshot()
        job = self.jobs.current(PREVIEW)
        if self._shown_is_current(now) or (job is not None and job.settings.generation_key() == now.generation_key()):
            return
        if self.results.was_made(self._result_key(now)):
            self._start_preview(again=True)

    def _protect_results(self) -> None:
        """Keep the page shown and the pages of the states undo and redo go to, whatever the cache's budget."""
        if self._moving:
            return
        source = self.document.source()
        digest = source.content_hash if source is not None else None
        keys = []
        made = self.document.result_settings()
        if self.current_page is not None and made is not None:
            keys.append(ResultKey.of(digest, made))
        if self.history.count():
            now = self.controls.snapshot()
            for kind, state in self.history.neighbors():
                if kind == SETTINGS:
                    keys.append(ResultKey.of(digest, state))
                elif state is not None:
                    keys.append(ResultKey.of(state.content_hash, now))
        self.results.protect(keys)

    def _on_source_identified(self, _digest: str) -> None:
        """The picture's hash, worked out: a page made before it was is kept now, and a page kept for it shown."""
        if self.current_page is not None:
            self.results.put(self._result_key(self.document.result_settings()), self.current_page, self._print_page)
        self._protect_results()
        self._restore_cached()

    def _on_job_finished(self, job: Job) -> None:
        if job.kind in (EXPORT, SAVE) and not self._exporting() and not self.jobs.is_running(EXPORT):
            self._restore_cached()  # a page kept, asked for while the export was under way
            self._schedule_redraw()

    def _show_history(self) -> None:
        """Edit > Undo and Redo, named for what they would do ("Undo Brush width"), on when there is something."""
        history, commands = self.history, self.commands
        commands["undo"].setEnabled(history.can_undo())
        commands["redo"].setEnabled(history.can_redo())
        commands["undo"].setText(translate("main_window", "&Undo {change}").format(change=history.undo_text())
                                 if history.can_undo() else translate("actions", "&Undo"))
        commands["redo"].setText(translate("main_window", "&Redo {change}").format(change=history.redo_text())
                                 if history.can_redo() else translate("actions", "&Redo"))

    # -- Projects (see ``app.project``) ---------------------------------------------------
    def _folder(self) -> str:
        """Where a file dialog starts: the project's folder, else the picture's; empty for the dialog's own."""
        project = self.document.project_path()
        source = self.document.source()
        if project is not None:
            return str(project.parent)
        if source is not None and source.path is not None:
            return str(source.path.parent)
        return ""

    def has_unsaved_work(self) -> bool:
        """Whether closing the picture would lose changes: it changed since it was opened or saved."""
        if self._record_scheduled:
            self._record_settings()
        return self.current_image_bgr is not None and not self.history.is_clean()

    def _document_name(self) -> str:
        project = self.document.project_path()
        if project is not None:
            return project.name
        source = self.document.source()
        return source.name if source is not None and source.name else translate("main_window", "Untitled")

    def _ask_unsaved(self, name: str) -> str:
        """Ask what to do with the unsaved changes to ``name``: ``SAVE_CHANGES``, ``DISCARD_CHANGES`` or
        ``KEEP_WORKING``."""
        answer = QMessageBox.question(
            self, translate("main_window", "Unsaved Changes"),
            translate("main_window", "{name} has changes that aren't saved. Save them as a project first?\n\nIf "
                                     "you don't, they are lost.").format(name=name),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save,
        )
        return {QMessageBox.Save: SAVE_CHANGES, QMessageBox.Discard: DISCARD_CHANGES}.get(answer, KEEP_WORKING)

    def _settle_unsaved(self) -> bool:
        """Before the work is replaced or closed: True if it may be (nothing unsaved, saved now, or let go), False if
        the user cancelled or the save didn't happen."""
        if not self.has_unsaved_work():
            return True
        answer = self._ask_unsaved(self._document_name())
        if answer == SAVE_CHANGES:
            return self.save_project()
        return answer == DISCARD_CHANGES

    def _busy_with_file(self) -> bool:
        if self._exporting():
            self.notify(INFO, translate("main_window", "Wait for the export to finish first."))
            return True
        return False

    def open_project(self, path: Path) -> bool:
        """Open the project at ``path`` in place of the document (asking first about unsaved changes) and make its
        page. A project that can't be read says why and leaves the work as it was. True if it was opened."""
        path = Path(path)
        if self._busy_with_file() or not self._settle_unsaved():
            return False
        try:
            loaded = projects.read_project(path)
        except (projects.ProjectError, OSError) as exc:
            self._open_failed(path, exc)
            return False
        self._load_project(loaded, path)
        self._remember_recent(path)
        self._say(translate("main_window", "Opened {0}.").format(path.name))
        self.generate_preview()  # its page, made again: projects keep the picture and the settings, not pages
        return True

    def _load_project(self, loaded: projects.Project, path: Path | None) -> None:
        """Make ``loaded`` the work, saved in ``path``: its settings shown, its picture open, nothing to undo."""
        self._restoring = True
        try:
            self.controls.show_settings(loaded.settings)
        finally:
            self._restoring = False
        self.controls.edit_label = None
        self._show_source(loaded.image, None, loaded.source_bytes, loaded.source_name)
        self.preview.clear_page()
        self._original_kept = None
        self._previous = None
        self._show_previous_state()
        self._refresh_compare()
        self._recorded = self.controls.snapshot()
        self.history.clear()
        self.history.set_clean()
        self.document.mark_saved()
        self.document.set_project_path(path)
        if self.recovery is not None:
            self.recovery.clear()  # the work now is what the project holds

    def save_project(self) -> bool:
        """Save the document in its project, or ask where (Save As) if it has none. True if it was saved."""
        path = self.document.project_path()
        if path is None:
            return self.save_project_as()
        return self._write_project(path)

    def save_project_as(self) -> bool:
        """Ask where, and save the document there as a project; the one it was in stays as it is."""
        if self.current_image_bgr is None:
            self._no_picture()
            return False
        stem = Path(self._document_name()).stem
        start = f"{stem}{projects.SUFFIX}"
        if self._folder():
            start = str(Path(self._folder()) / start)
        path_str, _ = QFileDialog.getSaveFileName(self, translate("main_window", "Save Project"), start,
                                                  project_filter())
        if not path_str:
            return False
        path = Path(path_str)
        if path.suffix.lower() != projects.SUFFIX:
            path = path.with_name(path.name + projects.SUFFIX)
        return self._write_project(path)

    def _write_project(self, path: Path) -> bool:
        source = self.document.source()
        if source is None:
            self._no_picture()
            return False
        if self._record_scheduled:
            self._record_settings()
        _keep_bytes(source)
        try:
            projects.save_project(path, self.controls.snapshot(), source.name or "picture.png", source.data,
                                  source.image)
        except (OSError, projects.ProjectError) as exc:
            text = errors.explain(errors.WRITING, type(exc), str(exc), file_name=path.name)
            self.diagnostics.add(
                ERROR, translate("main_window", "Saving {path} failed: {exc}").format(path=path, exc=exc)
            )
            self._say(translate("main_window", "Couldn't save {0}.").format(path.name), FAILED)
            self.notify(
                ERROR, text, [(translate("main_window", "Retry"), lambda: self._write_project(path)), self._details()]
            )
            return False
        self.history.set_clean()
        self.document.mark_saved()
        self.document.set_project_path(path)
        self._remember_recent(path)
        if self.recovery is not None:
            self.recovery.clear()  # saved: nothing to recover
        self._say(translate("main_window", "Saved {0}.").format(path.name), DONE)
        return True

    def close_document(self) -> bool:
        """Close the picture and its project (asking first about unsaved changes): the window as it starts, the
        settings kept. True if it was closed."""
        if self._busy_with_file() or not self._settle_unsaved():
            return False
        self.jobs.drop(PREVIEW)
        self._show_source(None, None)
        self.preview.clear_page()
        self._original_kept = None
        self._previous = None
        self._show_previous_state()
        self._refresh_compare()
        self.history.clear()
        self.history.set_clean()
        self._recorded = self.controls.snapshot()
        self.document.mark_saved()
        self.document.set_project_path(None)
        self.controls.set_busy(False)
        if self.recovery is not None:
            self.recovery.clear()  # closed: let go
        return True

    # -- Recovery (see ``app.recovery``) -------------------------------------------------------------
    def _keep_for_recovery(self, force: bool = False) -> bool:
        """Write the work's snapshot if it has unsaved changes not kept yet (or with ``force``); remove it once there
        are none. True if one was written."""
        if self.recovery is None:
            return False
        if not self.has_unsaved_work():
            if self.recovery.has_snapshot():
                self.recovery.clear()
            self._recovery_revision = None
            return False
        revision = self.document.revision()
        if revision == self._recovery_revision and not force:
            return False
        source = self.document.source()
        _keep_bytes(source)
        try:
            self.recovery.write(self.controls.snapshot(), source.name or "picture.png", source.data, source.image,
                                self._document_name(), self.document.project_path())
        except OSError as exc:
            log.warning("keeping the work for recovery failed: %s", exc)
            return False
        self._recovery_revision = revision
        return True

    def _run_recovery_dialog(self, dialog) -> bool:
        return dialog.exec() == dialog.DialogCode.Accepted

    def offer_recovery(self) -> None:
        """As the app starts: the work a crash left, if any, offered back (see ``gui.recovery_dialog``)."""
        if self.recovery is None:
            return
        self.recovery.prune()
        pending = self.recovery.pending()
        if not pending:
            return
        from tessellatum.gui.recovery_dialog import RecoveryDialog

        dialog = RecoveryDialog(pending, self.recovery, self)
        if self._run_recovery_dialog(dialog) and dialog.chosen is not None:
            self.restore_snapshot(dialog.chosen)

    def restore_snapshot(self, snapshot: Snapshot) -> bool:
        """Make ``snapshot`` the work: unsaved, saying where it came from, kept again as this session's before the
        snapshot is let go. True if it was restored."""
        if self._busy_with_file() or not self._settle_unsaved():
            return False
        try:
            loaded = projects.read_project(snapshot.path)
        except (projects.ProjectError, OSError) as exc:
            self._open_failed(snapshot.path, exc)
            return False
        self._load_project(loaded, snapshot.project)
        self.history.mark_unsaved()
        self._keep_for_recovery(force=True)
        self.recovery.discard(snapshot)
        from tessellatum.gui.recovery_dialog import when

        text = translate("main_window", "Recovered {0} as it was {1}. It isn't saved: Save Project keeps it.").format(
            snapshot.name, when(snapshot.saved_at)
        )
        self._say(text)
        self.notify(INFO, text)
        self.generate_preview()
        return True

    def _show_title(self) -> None:
        if self.current_image_bgr is None and self.document.project_path() is None:
            self.setWindowTitle(translate("main_window", "Tessellatum"))
            self.setWindowModified(False)
            return
        self.setWindowTitle(translate("main_window", "{0}[*] — Tessellatum").format(self._document_name()))
        self.setWindowModified(self.current_image_bgr is not None and not self.history.is_clean())

    # -- Recent projects and pictures ------------------------------------------------------
    def _recent(self, key: str) -> list[Path]:
        if self._store is None:
            kept = self._recent_kept.get(key, [])
        else:
            kept = self._store.value(key, [])
            kept = [kept] if isinstance(kept, str) else list(kept or [])
        return [Path(p) for p in kept if isinstance(p, str) and p]

    def _set_recent_list(self, key: str, paths: list[Path]) -> None:
        kept = [str(p) for p in paths[:RECENT_MAX]]
        if self._store is None:
            self._recent_kept[key] = kept
        else:
            self._store.setValue(key, kept)
        self._show_welcome_recent()

    def recent_projects(self) -> list[Path]:
        """The projects opened or saved last, the latest first (whether or not they are still there)."""
        return self._recent(RECENT_KEY)

    def recent_pictures(self) -> list[Path]:
        """The pictures opened last, the latest first (whether or not they are still there)."""
        return self._recent(RECENT_PICTURES_KEY)

    def _set_recent(self, paths: list[Path]) -> None:
        self._set_recent_list(RECENT_KEY, paths)

    def _remember_recent(self, path: Path, key: str = RECENT_KEY) -> None:
        path = Path(path).absolute()
        self._set_recent_list(key, [path] + [p for p in self._recent(key) if p != path])

    def forget_recent(self, path: Path) -> None:
        """Take ``path`` off the recent lists (Remove, on the welcome page)."""
        for key in (RECENT_KEY, RECENT_PICTURES_KEY):
            self._set_recent_list(key, [p for p in self._recent(key) if p != path])

    def clear_recent(self) -> None:
        for key in (RECENT_KEY, RECENT_PICTURES_KEY):
            self._set_recent_list(key, [])

    def _show_recent(self) -> None:
        """File > Open Recent as it opens: the recent projects, then the pictures, still there; and Clear."""
        menu = self.recent_menu
        menu.clear()
        shown = 0
        for paths, open_one in ((self.recent_projects(), self.open_project), (self.recent_pictures(), self.open_path)):
            there = [p for p in paths if p.is_file()]
            if there and shown:
                menu.addSeparator()
            for path in there:
                action = menu.addAction(path.name)
                action.setToolTip(str(path))
                action.setStatusTip(str(path))
                action.triggered.connect(lambda _checked=False, p=path, o=open_one: o(p))
            shown += len(there)
        if not shown:
            menu.addAction(translate("main_window", "No recent files")).setEnabled(False)
        menu.addSeparator()
        clear = menu.addAction(translate("main_window", "&Clear Recent"))
        clear.setEnabled(bool(self.recent_projects() or self.recent_pictures()))
        clear.triggered.connect(self.clear_recent)

    # -- The welcome page, drag and drop, paste ----------------------------------------------------
    def _show_canvas(self) -> None:
        """The welcome page while no picture is open, else the page."""
        welcome = self.current_image_bgr is None
        self.canvas_stack.setCurrentWidget(self.welcome if welcome else self.canvas_views)
        self.canvas_footer.setVisible(not welcome)
        self.tools_bar.setVisible(not welcome)
        if welcome:
            self._show_welcome_recent()

    def _show_tool_icons(self, _scheme: str | None = None) -> None:
        """The tools bar's icons in the theme's colors (Frame's is its command's)."""
        if not isValid(self.brush_button):
            return
        manager = theme.current()
        colors = manager.colors() if manager is not None else COLORS[LIGHT]
        self.brush_button.setIcon(icons.icon("brush", colors))
        self.regions_button.setIcon(icons.icon("regions", colors))

    def _show_welcome_recent(self) -> None:
        if getattr(self, "welcome", None) is not None:
            self.welcome.set_recent(self.recent_projects(), self.recent_pictures())

    def open_picture_dialog(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, translate("main_window", "Open Picture"), self._folder(),
                                                  image_filter())
        if path_str:
            self.open_path(Path(path_str))

    def open_project_dialog(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(self, translate("main_window", "Open Project"), self._folder(),
                                                  project_filter())
        if path_str:
            self.open_project(Path(path_str))

    def open_example(self, path: Path) -> bool:
        """Open the example picture ``path`` (``gui.welcome``) and make its page: as a picture from no folder, so
        that saving and exporting never suggest the app's own."""
        try:
            data = Path(path).read_bytes()
            image = projects.decode_image(data)
        except (OSError, projects.ProjectError) as exc:
            self._open_failed(Path(path), exc)
            return False
        self._open_picture(image, None, data, Path(path).name)
        self.generate_preview()
        return True

    def _open_picture(self, image: np.ndarray, path: Path | None, data: bytes | None, name: str | None) -> None:
        """Make ``image`` the picture: into the work open as one step to undo, the settings kept."""
        old = self.document.source()
        if self.controls.strokes():
            # The strokes were painted on the last picture: they mean nothing on this one. Taken away first, so that
            # undoing the Open shows the last picture with them gone, and undoing again brings them back.
            self.controls.set_strokes((), translate("main_window", "Clear Detail Strokes"))
            if self._record_scheduled:
                self._record_settings()
        if self.controls.edits():
            # Likewise the region edits, which name the last picture's parts.
            self.controls.set_edits((), translate("main_window", "Clear Region Edits"))
            if self._record_scheduled:
                self._record_settings()
        # And the framing, made for the last picture: this one is framed as its camera held it (its EXIF tag).
        height, width = image.shape[:2]
        upright = framings.from_exif(framings.exif_orientation(data), (width, height)) if data else framings.IDENTITY
        if self.controls.framing() != upright:
            self.controls.set_framing(upright, translate("main_window", "Frame Picture"))
            if self._record_scheduled:
                self._record_settings()
        self._show_source(image, path, data, name)
        if not upright.is_identity:
            self._say(translate("main_window", "Loaded {name}, turned as its camera held it. Click \"Generate "
                                               "Preview\".").format(name=name or translate("main_window", "the picture")))
        if old is not None:  # a picture replaced in an open document: undoable, the loads kept with their hashes
            self.history.record_source(
                old, self.document.source(), translate("main_window", "Open {0}").format(self.document.source().name)
            )

    def open_image_data(self, image: QImage, name: str = PASTED_NAME) -> bool:
        """Open a picture handed over as an image (pasted, or dropped from another app): on white where it is
        transparent, kept as a PNG. True if it was opened."""
        if image.isNull() or image.width() * image.height() > projects.MAX_PIXELS:
            self.notify(ERROR, translate("main_window", "That picture can't be opened: it is empty, or larger "
                                                        "than Tessellatum opens."))
            return False
        flat = QImage(image.size(), QImage.Format_RGB888)
        flat.fill(Qt.white)
        painter = QPainter(flat)
        painter.drawImage(0, 0, image)
        painter.end()
        width, height, line = flat.width(), flat.height(), flat.bytesPerLine()
        rows = np.frombuffer(flat.constBits(), np.uint8, count=line * height).reshape(height, line)
        rgb = rows[:, : width * 3].reshape(height, width, 3)
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, "PNG")
        self._open_picture(np.ascontiguousarray(rgb[:, :, ::-1]), None, out.getvalue(), name)
        return True

    @staticmethod
    def _handed_over(mime, text_paths: bool = False):
        """What a drop or the clipboard holds: ("file", path), ("image", QImage), or None. A file named in text counts
        only with ``text_paths`` (a path copied as text, then pasted)."""
        for url in mime.urls() if mime.hasUrls() else ():
            if url.isLocalFile():
                return "file", Path(url.toLocalFile())
        if mime.hasImage():
            image = mime.imageData()
            if isinstance(image, QImage) and not image.isNull():
                return "image", image
            if isinstance(image, QPixmap) and not image.isNull():
                return "image", image.toImage()
        if text_paths and mime.hasText():
            text = mime.text().strip().strip('"').strip("'")
            if text and "\n" not in text:
                path = Path(text[7:] if text.startswith("file://") else text)
                if path.is_file():
                    return "file", path
        return None

    def _take(self, handed) -> None:
        kind, value = handed
        if kind == "file":
            self.open_path(value)
        else:
            self.open_image_data(value)

    def paste(self) -> None:
        """Edit > Paste Picture: the picture copied, or the picture or project whose file (or path) was copied."""
        handed = self._handed_over(QApplication.clipboard().mimeData(), text_paths=True)
        if handed is None:
            self.notify(INFO, translate("main_window", "There's no picture to paste: copy a picture, or a "
                                                       "picture's file, then paste."))
            return
        self._take(handed)

    def dragEnterEvent(self, event) -> None:
        if self._handed_over(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        handed = self._handed_over(event.mimeData())
        if handed is None:
            event.ignore()
            return
        event.acceptProposedAction()
        # After the drop has returned to the system: a project may ask about unsaved work in a dialog.
        QTimer.singleShot(0, lambda: self._take(handed))

    # -- Preview ----------------------------------------------------------
    def _making(self) -> bool:
        """Whether a page is being made: a preview, or a page to export made afresh."""
        return self.jobs.is_running(PREVIEW) or self.jobs.is_running(EXPORT)

    def _exporting(self) -> bool:
        """Whether an export is under way: waiting for its page, or writing its file."""
        return self._pending_export_path is not None or self.jobs.is_running(SAVE)

    def _no_picture(self) -> None:
        self.notify(INFO, translate("main_window", "Open a picture first."),
                    [(translate("main_window", "Open Image…"), self.commands["open"].trigger)])

    def generate_preview(self) -> None:
        if self.current_image_bgr is None:
            self._no_picture()
            return
        if self._making() or self._exporting():
            return
        self._start_preview()

    def _start_preview(self, redraw: bool = False, again: bool = False, auto: bool = False) -> None:
        """Make the preview with the settings as the panel shows them: asked for (Generate Preview); with ``redraw``,
        by itself after a change that only draws the page again; with ``again``, a state put back whose page is no
        longer kept; with ``auto``, by itself after a change that makes it again (Preferences). Any of those supersedes
        a preview being made."""
        self._redraw_timer.stop()
        self._auto_timer.stop()
        self._outcome = None
        self._drop_print_page()  # the zoom asks for the new page's
        self.document.set_settings(self.controls.snapshot())  # as the panel shows them, to the last edit
        settings = self.document.settings()
        self.controls.set_busy(True)
        self._say(
            (
                translate("main_window", "Drawing the preview again…")
                if redraw
                else (
                    translate("main_window", "Making the page again: it is no longer kept…")
                    if again
                    else (
                        translate("main_window", "Generating the preview by itself…")
                        if auto
                        else translate("main_window", "Generating preview…")
                    )
                )
            ),
            BUSY,
        )

        # The page at its working size, where its level's brush is a few pixels across: what an export draws larger.
        image = self.current_image_bgr
        params, style, handling = settings.difficulty_params(), settings.page_style(), settings.handling()
        long_edge = pipeline.working_long_edge(image, params, handling, style.paper_format)
        self.jobs.start(
            PREVIEW, page_task(image, params, long_edge, style, handling, versions=tuple(Version)),
            label=(translate("main_window", "Redraw at {long_edge} px") if redraw
                   else translate("main_window", "Made again at {long_edge} px") if again
                   else translate("main_window", "Automatic preview at {long_edge} px") if auto
                   else translate("main_window", "Preview at {long_edge} px")).format(long_edge=long_edge),
            context=None if redraw else "full",  # a page made afresh: its time says whether the next is quick
        )
        self._show_freshness()

    def abort_generation(self) -> None:
        # An export of the preview's page waits for it to be drawn at print size.
        kind = PRINT_LAYOUT if self._pending_export_drawn else EXPORT if self.jobs.is_running(EXPORT) else PREVIEW
        job = self.jobs.current(kind)
        if job is not None and job.cancellable and self.jobs.cancel(kind):
            # It stops at the pipeline's next stage: the button stays off meanwhile, against a second press. Said at
            # once, in this turn of the event loop, with what it is finishing.
            self.controls.abort_button.setEnabled(False)
            step = f" ({self._step.lower()})" if self._step else ""
            self._say(
                translate("main_window", "Cancelling: it stops after the current step{step}…").format(step=step), BUSY
            )

    # -- What the jobs come to ------------------------------------------------
    def _on_job_succeeded(self, job: Job, result) -> None:
        if job.kind == PREVIEW:
            if job.context == "full" and job.seconds() is not None:
                self._last_full_s = job.seconds()
            self._on_preview_ready(result, job.settings)
        elif job.kind == EXPORT:
            self._on_export_ready(result)
        elif job.kind == PRINT_LAYOUT:
            self._on_print_page_ready(result)
        elif job.kind == SAVE:
            job.context(result)  # what the file written reports
        elif job.kind == RECIPES:
            self._recipes_for = (job.context, result)
            self._show_legend()
        elif job.kind == WITHOUT_EDITS_JOB:
            self.results.put(job.context, result)  # kept with the results, until they let it go
            if self.commands["without_edits"].isChecked() and job.context == self._without_edits_key():
                self._show_without_edits(result)
        elif job.kind == ANALYSIS_JOB:
            if job.context is self.current_page:
                self._analyzed = job.context
                self.analysis.show_measures(result)
                self._show_analysis_overlays()
                self._show_region_fix()
        elif job.kind == INSPECTION:
            if job.context is self.current_page:
                coverage, stats, basis = result
                self._stats = (job.context, stats)
                self._facts_basis = (job.context, basis) if basis is not None else None
                self.inspector.set_coverage(coverage, self._page_px_per_mm())
                self._show_facts()

    def _explain(self, job: Job) -> str:
        """``job``'s failure in words that say what to try (see ``app.errors``)."""
        paper = job.settings.paper if job.settings is not None else registry.DEFAULT_PAPER
        if job.kind == SAVE:
            path, fmt = (self._last_export[0], self._last_export[1]) if self._last_export else (None, None)
            return errors.explain(errors.WRITING, job.error_type, job.error, paper, fmt,
                                  path.name if path is not None else "")
        return errors.explain(errors.MAKING, job.error_type, job.error, paper)

    def _on_job_failed(self, job: Job, _message: str) -> None:
        if job.kind == PREVIEW:
            self._outcome = freshness.FAILED
        text = self._explain(job)
        if job.kind in (PREVIEW, EXPORT):
            self._on_worker_failed(text)
        elif job.kind == PRINT_LAYOUT:
            self._on_print_page_failed(text)
        elif job.kind == SAVE:
            self._on_export_failed(text)
        elif job.kind == ANALYSIS_JOB and job.context is self.current_page:
            self.analysis.show_measures(None, empty=translate("main_window", "The page couldn't be measured: "
                                                                             "{_message}").format(_message=_message))
        # Recipes that couldn't be mixed: the legend stays without them (the job's details are logged). Nor could the
        # palette's coverage be: its colors stay listed without it, and the region inspector measures for itself.

    def _on_job_cancelled(self, job: Job) -> None:
        if job.kind == PREVIEW:
            self._outcome = freshness.CANCELLED
        if job.kind in (PREVIEW, EXPORT):
            self._on_worker_cancelled()
        if job.kind == PREVIEW:
            self._show_freshness()
        elif job.kind == PRINT_LAYOUT:
            self._on_print_page_cancelled()

    def _on_job_dropped(self, job: Job) -> None:
        # Superseded, or made of a picture since replaced: whatever waited for it alone is over. An export waits for
        # its page made afresh, or for the preview's laid out to print: either dropped, the export ends with it.
        waited = job.kind == EXPORT or (job.kind == PRINT_LAYOUT and self._pending_export_drawn)
        if waited:
            if self._pending_export_path is not None:
                self._say(translate("main_window", "Export stopped."), CANCELLED)
                self.notify(WARNING, translate("main_window", "The export was stopped: another picture was opened "
                                                              "before its page was ready. "
                                                              "Export again to write the new picture's page."))
            self._clear_pending_export()
        if (job.kind in (PREVIEW, EXPORT) or waited) and not self._making() and not self._exporting():
            self.controls.set_busy(False)
        if job.kind == PREVIEW:
            self._show_freshness()

    def _tells_progress(self, job: Job) -> bool:
        # The zoom's drawing tells nothing, unless an export waits for it.
        return job.kind in (PREVIEW, EXPORT) or (job.kind == PRINT_LAYOUT and self._pending_export_drawn)

    def _on_job_started(self, job: Job) -> None:
        if self._tells_progress(job):
            self._step, self._percent = "", 0

    def _on_job_progress(self, job: Job, percent: int) -> None:
        if self._tells_progress(job):
            self._percent = percent
            self.controls.set_progress(percent)
            self.status.set_progress(percent)
            self._say_step()

    def _on_job_stage(self, job: Job, event) -> None:
        """A stage of the page being made starting: the status bar says what it is doing ("Finding faces and the
        subject… 42%")."""
        if self._tells_progress(job) and not event.done:
            self._step = term(event.label)
            self.controls.progress_bar.setToolTip(self._step)
            self._say_step()

    def _say_step(self) -> None:
        if self._step and self.status.state() == BUSY:
            self.status.set_text(f"{self._step}… {self._percent}%")

    def _on_worker_cancelled(self) -> None:
        self.controls.set_busy(False)
        self._clear_pending_export()
        self._say(translate("main_window", "Cancelled."), CANCELLED)

    def _on_preview_ready(self, page: GeneratedPage, made_with: DocumentSettings) -> None:
        self._show_result(page, made_with, translate("main_window", "Preview ready."))
        self.results.put(self._result_key(made_with), page)  # kept for undo, redo and a setting put back

    def _show_result(self, page: GeneratedPage, made_with: DocumentSettings, message: str, print_page=None) -> None:
        """Show ``page``, made with ``made_with``: just made, or kept (with its print layout, if drawn)."""
        # A new page of the picture shown is shown as far in and in the same place, to compare the two.
        same_picture = self.current_page is not None and self._previewed_image is self.current_image_bgr
        # The page shown until now, kept as the previous version, to compare with: another picture's isn't.
        before = self.document.result_settings() if same_picture else None
        if before is not None and before.generation_key() != made_with.generation_key():
            self._previous = (self._result_key(before), before)
        elif not same_picture:
            self._previous = None
        self._drop_print_page()  # any drawn of the last page, for a zoom while this one was made
        self.document.set_result(page, made_with)
        self._previewed_image = self.current_image_bgr
        self.controls.set_busy(False)
        self.controls.set_export_enabled(True)
        if page.model is not None:
            self.controls.set_picture_reading(page.model.line_art.is_line_art)
        # Its colors, regions and size are in the status bar's own fields (see _show_page_status).
        self._ready_message = message
        self._stale = False
        self._outcome = None
        self._say(self._ready_message, DONE)
        self._show_freshness()  # out of date at once if the settings moved on while it was made
        versions = {version: page.image(version) for version in Version}
        long_edge = self._print_long_edge()
        original = self._original_view(page, long_edge)
        if original is not None:
            versions[ORIGINAL] = original
        print_scale = 1.0 if long_edge is None else long_edge / max(page.page.size)
        legend, legend_scale = self._preview_legend(page)
        self.preview.show_page(
            versions, legend, self.version_bar.version(), print_scale, keep_view=same_picture,
            paper=page.drawing.style.paper_format, legend_scale=legend_scale,
        )
        self.version_bar.setEnabled(True)
        if print_page is not None:
            self._print_page = print_page
            self.preview.show_detail({version: print_page.image(version) for version in Version})
        self._show_previous_state()
        self._refresh_compare()
        self._sync_commands()
        self._show_detail_areas()
        self._tell_notice(page)

    # -- Background: Leave blank ---------------------------------------------------------------------------------
    def _tell_notice(self, page: GeneratedPage) -> None:
        """Why ``page``, asked to leave its background blank or keep its subject in color, couldn't, in the banner:
        once a picture and reason, with the subject model's download offered where it is missing."""
        notice = page.notice
        told = (id(self.current_image_bgr), notice)
        if notice is None or told == self._told_notice:
            if notice is None:
                self._told_notice = None
            return
        self._told_notice = told
        actions = []
        if notice in (MODEL_MISSING, IN_COLOR + MODEL_MISSING):
            size = models.model(subject.CUTOUT_MODEL).size_mb
            actions.append((translate("main_window", "Download ({size} MB)").format(size=size),
                            lambda: self.download_subject_model(start=True)))
        self.notify(WARNING, translate("main_window", NOTICES[notice]), actions)

    def download_subject_model(self, start: bool = False) -> None:
        """Offer the subject model's download (see ``ModelDownloadDialog``), started at once with ``start``; once it is
        here, the page is made again."""
        if self.model_dialog is not None:
            self.model_dialog.raise_()
            return
        dialog = ModelDownloadDialog(subject.CUTOUT_MODEL, translate("main_window", "Leaving the background blank"),
                                     self)
        self.model_dialog = dialog

        def done(result: int) -> None:
            self.model_dialog = None
            dialog.deleteLater()
            if result == QDialog.Accepted:
                self._told_notice = None
                self._say(translate("main_window", "The subject model is downloaded."), DONE)
                if self.current_image_bgr is not None:
                    self.generate_preview()

        dialog.finished.connect(done)
        dialog.open()
        if start:
            dialog.start()

    def _let_go_of_the_cutout(self) -> None:
        """The subject model's memory let go while Background isn't Leave blank (see ``subject.release_cutout``)."""
        if self.controls.background_combo.currentText() != LEAVE_BLANK:
            subject.release_cutout()

    # -- The detail brush (see ``core.strokes``) --------------------------------------------------------------
    def _brush_reason(self) -> str | None:
        """Why the detail brush can't be used on the page shown, or None if it can."""
        page = self.current_page
        if page is None or page.model is None:
            return translate("main_window", "Make a page first: the brush paints over it.")
        if not page.model.drawn_from_colors:
            return translate("main_window", "Line art's regions are the areas its ink encloses: the detail brush "
                                            "works on photographs and paintings.")
        return None

    def _cut_reason(self) -> str | None:
        """Why Keep and Blank can't be used on the page shown, though the brush can, or None if they can."""
        page = self.current_page
        model = page.model if page is not None else None
        cuts = model is not None and (model.handling.background == LEAVE_BLANK or (
            model.handling.subject_in_color and model.handling.look != looks.COLORS))
        if not cuts:
            return translate("main_window", "Keep and Blank correct the subject that Background: Leave blank or "
                                            "Subject in color cuts out: choose one first.")
        if page.notice in (MODEL_MISSING, OLD_RUNTIME, IN_COLOR + MODEL_MISSING, IN_COLOR + OLD_RUNTIME):
            return translate("main_window", "Keep and Blank need the subject model, as Leave blank does.")
        return None

    def _sync_brush_commands(self) -> None:
        commands = self.commands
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
        self.brush_button.setEnabled(reason is None)
        self.brush_button.setToolTip(self._brush_button_tip if reason is None else f"{reason} {self._brush_button_tip}")
        commands["clear_strokes"].setEnabled(bool(self.controls.strokes()))
        commands["detail_areas"].setEnabled(self.current_page is not None)

    def brush_kind(self) -> str | None:
        """The detail brush's kind, or None while it is off."""
        return next((kind for kind, command_id in BRUSH_ACTIONS.items() if self.commands[command_id].isChecked()), None)

    def brush_on(self) -> None:
        """Turn the detail brush on, the one used last (More Detail at first), if it can be."""
        command = self.commands[BRUSH_ACTIONS[self._last_brush]]
        if command.isEnabled():
            command.setChecked(True)
        self._show_brush()

    def brush_off(self) -> None:
        """Turn the detail brush off: the left button moves the page again."""
        for command_id in BRUSH_ACTIONS.values():
            if self.commands[command_id].isChecked():
                self.commands[command_id].setChecked(False)
        self._show_brush()

    def _show_brush(self) -> None:
        kind = self.brush_kind()
        if kind is not None:
            self._last_brush = kind
        self.brush_button.setChecked(kind is not None)
        self.brush_island.setVisible(kind is not None)
        self.brush_island.set_kind(kind)
        self.brush_island.set_radius(self._brush_radius)
        if kind is None and hasattr(self, "regions_island") and self.region_tool() == "erase_edits":
            kind = ERASE_EDITS  # the region tools' eraser, a brush on the canvas as the detail brush is
        for view in (self.preview, self.compare_view):
            view.set_brush(kind, self._brush_radius)
        self._show_detail_areas()

    def set_brush_radius(self, radius: float) -> None:
        """The detail brush's radius, as a share of the picture's long edge, within its limits."""
        self._brush_radius = min(max(radius, MIN_BRUSH_RADIUS), MAX_BRUSH_RADIUS)
        self._show_brush()

    def detail_level_text(self, x: float, y: float) -> str | None:
        """What the canvas says of the detail at (``x``, ``y``), shares of the page's width and height, while the brush
        is on: its level, whether that is a limit, and the app's own choice there if the strokes moved it."""
        page = self.current_page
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
        self._show_brush()
        if self.brush_kind() is None and self.region_tool() == "erase_edits":
            size = translate("main_window", "Eraser: {size:.1f}% of the picture across.").format(
                size=200 * self._brush_radius)
        else:
            size = translate("main_window", "Detail brush: {size:.1f}% of the picture across.").format(
                size=200 * self._brush_radius)
        self._say(size)

    def set_brush_strengths(self, regions: int, smoothing: int) -> None:
        """How many steps a More Detail or Simpler stroke moves the regions and the smoothing (see ``core.strokes``)."""
        self._strengths = (regions, smoothing)
        self.brush_island.set_strengths(regions, smoothing)

    def brush_strengths(self) -> tuple[int, int]:
        return self._strengths

    def _on_stroke_painted(self, kind: str, radius: float, points) -> None:
        if kind == ERASE_EDITS:
            self.erase_edits(points, radius)
            return
        regions, smoothing = self._strengths
        if kind in (MORE, SIMPLER) and regions == smoothing == 0:
            self._say(translate("main_window", "The brush changes nothing with both its strengths at 0: no stroke."))
            return
        framing = self.controls.framing()
        try:
            # Painted on the page, kept on the picture (see ``core.framing``): its points and its brush there.
            stroke = DetailStroke(kind, min(MAX_RADIUS, radius * framing.scale()), _on_picture(framing, points),
                                  regions, smoothing)
        except ValueError:
            return  # nothing a brush could paint: no stroke
        self.controls.add_stroke(stroke)
        self._sync_brush_commands()
        self._show_detail_areas()
        self._stroke_timer.start()

    def _generate_after_stroke(self) -> None:
        if self.commands["generate"].isEnabled() and self.current_image_bgr is not None:
            self.generate_preview()

    def clear_strokes(self) -> None:
        """Take away every detail stroke: one edit to undo, and the page made again."""
        if not self.controls.strokes():
            return
        self.controls.set_strokes((), translate("main_window", "Clear Detail Strokes"))
        self._sync_brush_commands()
        self._show_detail_areas()
        self._stroke_timer.start()

    def _show_detail_areas(self) -> None:
        """Over each view of the page, with View > Detail Areas and while the brush is on: how much detail each part of
        the page has, green where more than the page's own and blue where less, stronger with each step; with the
        strokes painted since the page was made, too."""
        levels = self.detail_levels()
        image = None if levels is None else _tinted_levels(levels)
        marks = [] if levels is None else _limit_marks(levels)
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "detail areas", image if view.page_size() is not None else None)
            view.set_marks("detail limits", marks, (levels.shape[1], levels.shape[0]) if levels is not None else (1, 1))

    def smoothing_levels(self):
        """Each part of the page's smoothing level, at the page's size (see ``PageModel.smoothing_areas``), the
        strokes not yet made into the page included; None where every part is at the page's own."""
        page = self.current_page
        model = page.model if page is not None else None
        if model is None or not model.drawn_from_colors:
            return None
        strokes = self._page_strokes()
        if strokes == tuple(model.handling.strokes):
            return model.smoothing_areas
        h, w = model.region_id_map.shape
        return smoothing_with_strokes(strokes, (w, h))

    def detail_levels(self):
        """The detail areas shown, at the page's size (see ``PageModel.detail_areas``): each part's level in steps
        from the page's own, the strokes not yet made into the page included; None while they aren't shown, or where
        every part is at the page's own."""
        page = self.current_page
        model = page.model if page is not None else None
        if model is None or not model.drawn_from_colors:
            return None
        if not (self.commands["detail_areas"].isChecked() or self.brush_kind() is not None):
            return None
        strokes = self._page_strokes()
        if strokes == tuple(model.handling.strokes):
            return model.detail_areas
        h, w = model.region_id_map.shape
        base = model.detail_base if model.detail_base is not None else np.zeros((h, w), dtype=np.int8)
        levels = levels_with_strokes(strokes, base)
        return levels if levels.any() else None

    # -- Inspecting the page: its colors ---------------------------------------------------------------
    def _inspect_page(self) -> None:
        """List the page shown's colors in the inspector, and measure how much of it each paints, in the background."""
        page = self.current_page
        kept = self._kept_region(page)
        self._region, self._stats, self._facts_basis = None, None, None
        self.inspector.show_page(page)
        self._show_facts()
        self.region_inspector.show_regions(None, [])
        self.region_inspector.show_region(None)
        self._show_color_highlight()
        self._show_region_highlight()
        self.show_hint()
        if hasattr(self, "regions_island"):  # not while the window is made
            if self._painting is None:
                self._show_painting()
            self._show_paint()
            if page is None or page.model is None or tuple(page.model.handling.edits) == self._page_edits():
                self._clear_pending()
            self._show_edit_marks()
            self.commands["without_edits"].setChecked(False)  # a new page: with its edits, as made
            self.commands["without_edits"].setEnabled(self._without_edits_key() is not None)
        if page is None or page.model is None:
            self.jobs.drop(INSPECTION)
            return
        model = page.model
        px_per_mm = self._page_px_per_mm()

        def inspect(_progress, _should_cancel):
            coverage = measures.color_coverage(model.region_id_map, model.region_color, len(page.palette_rgb))
            basis = None if px_per_mm is None else page_facts.page_basis(
                model.region_id_map, model.region_color, model.labels, len(page.palette_rgb), px_per_mm)
            return coverage, measures.region_stats(model.region_id_map), basis

        self.jobs.start(INSPECTION, inspect, context=page, label=translate("main_window", "Measuring the page for "
                                                                                          "the inspectors"))
        if self._repick is not None and tuple(model.handling.edits) == self._page_edits():
            # The page an edit asked for: its region picked again, wherever its id is now.
            kept = self._region_at_point(self._repick)
            self._repick = None
        if kept is not None:
            self.select_region(kept)
        self._show_edits()
        self._tell_missed_edits(page)

    def _kept_region(self, page) -> int | None:
        """The region picked, if ``page`` (the new page) has the same regions as the page it was picked on: else a
        region of that id is another region, and the pick is dropped."""
        old = self._stats[0] if self._stats is not None else self._region_page
        if self._region is None or page is None or page.model is None or old is None or old.model is None:
            return None
        same = old is page or np.array_equal(old.model.region_id_map, page.model.region_id_map)
        return self._region if same else None

    # -- Editing the page's regions (see ``core.edits``) -------------------------------------------------------
    def _region_at_point(self, point) -> int | None:
        """The region of the page shown at ``point``, a share of the picture, or None."""
        page = self.current_page
        if page is None or page.model is None:
            return None
        ids = page.model.region_id_map
        x, y = region_edits.pixel_at(point, ids.shape[::-1])
        region = int(ids[y, x])
        return region if region >= 0 else None

    def _edit_reason(self) -> str | None:
        """Why the region picked can't be edited, or None if it can."""
        if self.current_page is None or self.current_page.model is None:
            return translate("main_window", "Make a page first: the edits change its regions.")
        if self._region is None:
            return translate("main_window", "Pick a region on the page first.")
        return None

    def _sync_edit_commands(self) -> None:
        self._sync_palette_commands()
        reason = self._edit_reason()
        for command_id in ("recolor_region", "merge_region", "merge_into_neighbor"):
            self.commands[command_id].setEnabled(reason is None)
        self.commands["clear_edits"].setEnabled(bool(self.controls.edits()))
        page = self.current_page is not None and self.current_page.model is not None
        if not page and self.region_tool() is not None:
            self.region_tools_off()
        for command_id in REGION_TOOL_COMMANDS:
            self.commands[command_id].setEnabled(page)
        self.regions_button.setEnabled(page)
        tip = self._regions_button_tip
        self.regions_button.setToolTip(tip if page else translate("main_window", "Make a page first: the edits "
                                                                                 "change its regions.") + " " + tip)

    # -- The legend's colors (palette-tools) -------------------------------------------------------------------
    def _palette_reason(self) -> str | None:
        """Why the page's colors can't be made the painter's paints, or None if they can."""
        if self.current_page is None or not len(self.current_page.palette_rgb):
            return translate("main_window", "Make a page first: its colors become your paints.")
        reason = self.controls.colors_from_reason()
        return None if reason is None else term(reason)

    def _sync_palette_commands(self) -> None:
        if not isValid(self.inspector.list):
            return  # the window torn down: its palette is deleted before it
        command = self.commands["use_colors_as_paints"]
        reason = self._palette_reason()
        command.setEnabled(reason is None)
        command.setToolTip(self._colors_as_paints_tip if reason is None else f"{reason} {self._colors_as_paints_tip}")
        reason = self._color_edit_reason()
        for command_id, tip in self._color_edit_tips.items():
            self.commands[command_id].setEnabled(reason is None)
            self.commands[command_id].setToolTip(tip if reason is None else f"{reason} {tip}")
        for menu in (self.change_color_menu, self.merge_color_menu):
            menu.setEnabled(reason is None)

    def _color_edit_reason(self) -> str | None:
        """Why the color picked in the palette can't be changed or merged, or None if it can."""
        page = self.current_page
        if page is None or page.model is None:
            return translate("main_window", "Make a page first: the edits change its colors.")
        index = self.inspector.selected()
        if index is None or not 0 <= index < len(page.palette_rgb):
            return translate("main_window", "Pick a color in the palette first.")
        return None

    def _color_regions(self, index: int) -> list[int]:
        """The page's regions in legend color ``index``, the largest first."""
        model = self.current_page.model
        ids = model.region_id_map
        colors = np.asarray(model.region_color)
        sizes = np.bincount(ids[ids >= 0].ravel(), minlength=len(colors))[: len(colors)]
        regions = np.flatnonzero((colors == index) & (sizes > 0))
        return sorted(regions.tolist(), key=lambda region: (-int(sizes[region]), region))

    def _color_anchor(self, index: int) -> tuple[float, float] | None:
        """The point an edit names legend color ``index`` by: its largest region's (see ``edits.anchor``), most likely
        the same color on a page made again."""
        regions = self._color_regions(index)
        return region_edits.anchor(self.current_page.model.region_id_map, regions[0]) if regions else None

    def _popup_palette_menu(self, menu: QMenu) -> None:
        """Open ``menu``, of the color picked in the palette, beside it in the palette (or under the pointer)."""
        if self._color_edit_reason() is not None:
            return
        item = self.inspector._item(self.inspector.selected())
        if item is not None and self.inspector.list.isVisible():
            rect = self.inspector.list.visualItemRect(item)
            menu.popup(self.inspector.list.viewport().mapToGlobal(rect.bottomLeft()))
        else:
            menu.popup(QCursor.pos())

    def _fill_change_color_menu(self) -> None:
        """Change Color's menu, as it opens: as Recolor's, for the color picked in the palette."""
        index = self.inspector.selected()
        if self._color_edit_reason() is not None:
            self.change_color_menu.clear()
            return
        own = tuple(self.current_page.palette_rgb[index])
        self._fill_color_menu(self.change_color_menu, own, self.change_color, True,
                              translate("main_window", "Change Color"))

    def _fill_merge_color_menu(self) -> None:
        """Merge Color Into's menu, as it opens: the legend's other colors."""
        menu = self.merge_color_menu
        menu.clear()
        index = self.inspector.selected()
        if self._color_edit_reason() is not None:
            return
        page = self.current_page
        names = list(page.color_names)
        for other, rgb in enumerate(page.palette_rgb):
            if other == index:
                continue
            name = names[other] if other < len(names) else ""
            text = translate("main_window", "Color {0}").format(other + 1) + (f", {name}" if name else "")
            action = menu.addAction(swatch(QColor(*rgb), 16, QColor(0, 0, 0, 80)), text)
            action.triggered.connect(lambda _checked=False, c=other: self.merge_color(c))

    def change_color(self, rgb: tuple[int, int, int]) -> None:
        """Paint every region of the color picked in the palette in ``rgb``: an edit to undo, and the page made
        again."""
        if self._color_edit_reason() is None:
            self._change_color(self.inspector.selected(), rgb, repick=True)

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
            self._merge_color(self.inspector.selected(), into, repick=True)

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
                       (self._color_regions(index), tuple(self.current_page.palette_rgb[into])))

    def page_colors_as_paints(self) -> tuple:
        """The page's legend colors as paints, (name, RGB) each: named as the legend names them (a name the legend
        gives twice, with its hex)."""
        page = self.current_page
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
            self._say(reason)
            return
        paints = self.page_colors_as_paints()
        self.controls.use_as_paints(paints)
        self._say(translate("main_window", "Your paints are this page's {count} colors: the next page takes its "
                                           "colors from them.").format(count=len(paints)))

    def _neighbor_to_merge(self, region: int) -> int | None:
        """The region beside ``region`` it shares the most edge with, free of printed lines (the lowest id of those
        sharing as much), or None."""
        model = self.current_page.model
        beside = region_edits.touching(model.region_id_map, region, model.printed_ink)
        if not beside:
            return None
        return min(beside, key=lambda other: (-beside[other], other))

    def merge_into_neighbor(self) -> None:
        """Join the region picked to the region beside it that it shares the most edge with: the fix for a region too
        thin, too small or with no number."""
        if self._region is None or self.current_page is None or self.current_page.model is None:
            return
        into = self._neighbor_to_merge(self._region)
        if into is None:
            self._say(translate("main_window", "No region beside it shares an edge free of printed lines."))
            return
        self.merge_region(into)

    def _show_region_fix(self) -> None:
        """Beside the region picked, what the Analysis page found wrong with it, if it measured the page shown."""
        region, page = self._region, self.current_page
        measured = self.analysis.measures() if self._analyzed is page and page is not None else None
        problem = None
        if region is not None and measured is not None:
            if region in set(measured.narrow.tolist()):
                problem = translate("main_window", "Nowhere as wide as the brush.")
            elif region in set(measured.small.tolist()):
                problem = translate("main_window", "Smaller than the page's smallest region.")
            elif region in set(measured.unlabeled.tolist()):
                problem = translate("main_window", "It has no number.")
        self.region_inspector.show_fix(problem)

    # -- The region tools (``gui.regions_island``) ------------------------------------------------------
    def region_tool(self) -> str | None:
        """The region tool on (its command's id), or None while they are off."""
        return next((command_id for command_id in REGION_TOOL_COMMANDS if self.commands[command_id].isChecked()), None)

    def region_tools_on(self) -> None:
        """Turn the region tools on, the one used last (Recolor at first), if they can be."""
        command = self.commands[self._last_region_tool]
        if command.isEnabled():
            command.setChecked(True)
        self._show_region_tools()

    def region_tools_off(self) -> None:
        """Turn the region tools off: the left button picks a region and moves the page again."""
        for command_id in REGION_TOOL_COMMANDS:
            if self.commands[command_id].isChecked():
                self.commands[command_id].setChecked(False)
        self._show_region_tools()

    def _on_region_tool(self, command_id: str, on: bool) -> None:
        """Region tool ``command_id`` turned on (the others and the detail brush off) or off."""
        if on:
            for other in REGION_TOOL_COMMANDS:
                if other != command_id and self.commands[other].isChecked():
                    self.commands[other].setChecked(False)
            self.brush_off()
            self._last_region_tool = command_id
            if command_id == "recolor_tool":
                if self._paint is None:
                    self._choose_paint()
                self._say(translate("main_window", "Click a region, or drag across several, to paint them; Shift+click "
                                                   "paints its whole color; Alt+click takes a region's color."))
            elif command_id == "merge_tool":
                self._say(translate("main_window", "Drag from a region into a region beside it to merge them; "
                                                   "Shift+drag merges its whole color into another."))
            elif command_id == "split_region":
                self._say(translate("main_window", "Draw a line across a region to split it; Space or the middle "
                                                   "button pans."))
            elif command_id == "erase_edits":
                self._say(translate("main_window", "Paint over edits to take them away; [ and ] size the eraser."))
        self._show_region_tools()

    def _show_region_tools(self) -> None:
        tool = self.region_tool()
        self.regions_button.setChecked(tool is not None)
        self.regions_island.setVisible(tool is not None)
        for view in (self.preview, self.compare_view):
            view.set_line_tool(tool == "split_region")
            view.set_region_tool(tool in ("recolor_tool", "merge_tool"))
        self._show_brush()  # the eraser is a brush on the canvas
        self._show_edit_marks()
        if (tool != "recolor_tool" and (self._painting is not None or self._changing is not None)) \
                or (tool != "merge_tool" and self._merging):
            self._on_tool_dropped()

    def _choose_paint(self) -> None:
        """The color Recolor paints with at first: the color picked in the palette, else the legend's first."""
        page = self.current_page
        if page is None or not len(page.palette_rgb):
            return
        index = self.inspector.selected()
        self.set_paint(page.palette_rgb[index if index is not None and index < len(page.palette_rgb) else 0])

    def set_paint(self, rgb) -> None:
        """Recolor paints with ``rgb`` from now on."""
        self._paint = tuple(int(v) for v in rgb)
        self._show_paint()

    def paint(self) -> tuple[int, int, int] | None:
        return self._paint

    def _show_paint(self) -> None:
        """The color Recolor paints with, on the island: by its legend number on the page shown, if it has one."""
        page = self.current_page
        number = None
        if self._paint is not None and page is not None:
            number = next((index + 1 for index, rgb in enumerate(page.palette_rgb) if tuple(rgb) == self._paint), None)
        self.regions_island.set_color(self._paint, number)

    def _fill_paint_menu(self) -> None:
        """The island's Color menu, as it opens: the legend's colors (the one painted with checked), then a color of
        one's own, or the paints the legend doesn't have."""
        self._fill_color_menu(self.regions_island.color_menu, self._paint, self.set_paint, False,
                              translate("main_window", "Color to Paint With"))

    def _on_tool_pressed(self, point, modifiers) -> None:
        """The left button pressed on the page with Recolor on: a drag starts painting the regions it crosses; with
        Alt, the region's color is taken to paint with instead; with Shift, its whole color is painted, once let go.
        With Merge on, a drag starts from the region (with Shift, from its whole color)."""
        page = self.current_page
        if page is None or page.model is None:
            return
        if self.region_tool() == "merge_tool":
            self._start_merge(point, whole=bool(modifiers & Qt.ShiftModifier))
            return
        if self.region_tool() != "recolor_tool":
            return
        region = self._region_at_point(point)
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
                    self._show_painting()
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
            self._show_painting()
            if self._paint is not None:
                self._change_color(color, self._paint)
            return
        if self._painting is None:
            return
        if point is not None:
            self._paint_over(point)
        regions, self._painting = self._painting, None
        page = self.current_page
        if regions and page is not None and page.model is not None and self._paint is not None:
            ids = page.model.region_id_map
            edits = tuple(self._on_picture(RegionEdit(RECOLOR, (region_edits.anchor(ids, region),), self._paint))
                          for region in regions)
            label = (translate("main_window", "Recolor Region") if len(edits) == 1
                     else translate("main_window", "Recolor Regions"))
            self._repick = None
            self.controls.set_edits((*self.controls.edits(), *edits), label)
            self._show_pending(regions, self._paint)
            self._sync_edit_commands()
            self._generate_after_stroke()
        self._show_painting()

    def _on_tool_dropped(self) -> None:
        """A drag dropped (Esc): nothing is painted or merged."""
        self._painting = self._changing = None
        self._show_painting()
        self._merging = self._merge_into = None
        self._show_merging()

    def _edit_marks(self) -> tuple[list, list]:
        """What Show Edits marks on the page shown: the footprints of the edits made (``edits.Footprint``) and, for
        each edit not made, (its point, as shares of the page; the reason), of the edits the painter still has."""
        page = self.current_page
        if page is None or page.model is None or self.region_tool() is None \
                or not self.commands["show_edits"].isChecked():
            return [], []
        model = page.model
        kept = set(self._page_edits())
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

    def _show_edit_marks(self) -> None:
        """Show Edits, while the region tools are on: each region edited outlined in the accent, and each edit not
        made ringed at its point. Drawn over the page, never into it."""
        if not hasattr(self, "regions_island"):
            return  # not while the window is made
        made, missed = self._edit_marks()
        image, marks, size = None, [], (1, 1)
        page = self.current_page
        if page is not None and page.model is not None:
            h, w = page.model.region_id_map.shape
            size = (w, h)
        accent = self.palette().color(QPalette.Highlight)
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
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "edits", image)
            view.set_marks("edits", marks, size)

    def edit_marks(self) -> tuple[int, int]:
        """How many edits Show Edits outlines, made, and rings, not made, on the page shown."""
        made, missed = self._edit_marks()
        return len(made), len(missed)

    def edit_mark_text(self, x: float, y: float) -> str | None:
        """Why the edit ringed at (``x``, ``y``), shares of the page, wasn't made: Show Edits' tip."""
        missed, size = getattr(self, "_missed_marks", ([], (1, 1)))
        ring = max(4.0, HINT_RING * max(size))
        for (px, py), reason in missed:
            if math.hypot((px - x) * size[0], (py - y) * size[1]) <= ring * 1.5:
                return translate("main_window", "Not made: {reason}.").format(reason=region_reason_text(reason))
        return None

    def erase_edits(self, points, radius: float) -> None:
        """The region tools' eraser painted along ``points`` (shares of the page), ``radius`` (a share of its long
        edge) round: every edit whose footprint it touches taken away -- one made, the pixels it changed; one not made
        (or not on the page shown yet), its point or line -- one step to undo, and the page made again."""
        page = self.current_page
        painted = tuple(self.controls.edits())
        edits = self._page_edits()  # where they are on the page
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
        self.controls.set_edits(tuple(kept), translate("main_window", "Erase Region Edits"))
        self._sync_edit_commands()
        self._generate_after_stroke()

    def _start_merge(self, point, whole: bool = False) -> None:
        """A Merge drag starts in the region at ``point``: the regions it may join are those it touches along an edge
        free of printed ink. With ``whole`` (Shift), its whole color joins the color of any region of another."""
        region = self._region_at_point(point)
        if region is None:
            return
        model = self.current_page.model
        beside = None if whole else set(region_edits.touching(model.region_id_map, region, model.printed_ink))
        self._merging = (region, beside)
        self._merge_into = None
        self._show_merging()

    def _merge_over(self, point) -> None:
        """The Merge drag over ``point`` (None off the page): the region there outlined if the drag may join it (for
        a Shift-drag, every region of its color)."""
        region, beside = self._merging
        under = None if point is None else self._region_at_point(point)
        if beside is None:
            colors = self.current_page.model.region_color
            into = under if under is not None and colors[under] != colors[region] else None
            refused = False  # over its own color: nothing to join yet, not a refusal
        else:
            into = under if under in beside else None
            refused = under is not None and under != region and into is None
        cursor = Qt.ForbiddenCursor if refused else Qt.PointingHandCursor if into is not None else None
        for view in (self.preview, self.compare_view):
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
            colors = self.current_page.model.region_color
            self._merge_color(int(colors[region]), int(colors[into]))
            return
        ids = self.current_page.model.region_id_map
        target = region_edits.anchor(ids, into)
        self._add_edit(RegionEdit(MERGE, (region_edits.anchor(ids, region), target)), None,
                       translate("main_window", "Merge Regions"), ([region], self._region_rgb(into)))

    def _show_merging(self) -> None:
        """The region a Merge drag started in, tinted as the region picked is (for a Shift-drag, every region of its
        color); nothing once the drag ends."""
        image = rect = None
        if self._merging is not None and self.current_page is not None:
            region, beside = self._merging
            if beside is None:
                model = self.current_page.model
                image = self._color_overlay(int(model.region_color[region]), REGION_ALPHA)
            else:
                image, rect = self._region_overlay(region, REGION_ALPHA)
        else:
            self.show_hint()
            self._show_merge_target(None)
            for view in (self.preview, self.compare_view):
                view.set_tool_cursor(None)
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "merging", image, rect=rect)

    def _color_overlay(self, color: int, tint: int) -> QImage:
        """Every region of legend color ``color`` on the page shown, tinted at ``tint`` and outlined in the accent."""
        model = self.current_page.model
        mask = measures.color_mask(model.region_id_map, model.region_color, color)
        accent = self.palette().color(QPalette.Highlight)
        return highlight_image(mask, (accent.red(), accent.green(), accent.blue()), False, tint=tint, edge=2)

    def _show_merge_target(self, region: int | None) -> None:
        """The color a Shift-drag with Merge would join, every region of it pointed out (lighter than the color it
        started in); None takes it away."""
        image = None
        if region is not None and self.current_page is not None and self.current_page.model is not None:
            image = self._color_overlay(int(self.current_page.model.region_color[region]), HINT_ALPHA)
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "merge target", image)

    def merging(self) -> tuple[int | None, int | None]:
        """The region a Merge drag under way started in and the region it would join now (None, None with none)."""
        return (None, None) if self._merging is None else (self._merging[0], self._merge_into)

    def _paint_over(self, point) -> None:
        """The regions from where the drag was to ``point`` added to those it paints: every one the way crosses, but
        those of the color painted with already."""
        page = self.current_page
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
            self._show_painting()

    def _show_painting(self) -> None:
        """The regions a Recolor drag has crossed (with Shift, every region of the color clicked), tinted in the color
        they're painted, over the page."""
        page = self.current_page
        image = None
        if page is not None and page.model is not None and self._paint is not None:
            mask = None
            if self._changing is not None:
                mask = measures.color_mask(page.model.region_id_map, page.model.region_color, self._changing)
            elif self._painting:
                mask = np.isin(page.model.region_id_map, self._painting)
            if mask is not None:
                image = highlight_image(mask, self._paint, False, tint=PAINT_ALPHA, edge=1)
        for view in (self.preview, self.compare_view):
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
        page, points = self.current_page, self._split_drawn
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
                accent = self.palette().color(QPalette.Highlight)
                other = QColor.fromHsv((accent.hsvHue() + 180) % 360, accent.hsvSaturation(), accent.value())
                tints = [np.uint32((SPLITTING_ALPHA << 24) | (c.red() << 16) | (c.green() << 8) | c.blue())
                         for c in (accent, other)]
                parts = preview.parts
                pixels = np.zeros(parts.shape, dtype=np.uint32)
                for number in range(1, int(parts.max()) + 1):
                    pixels[parts == number] = tints[(number - 1) % 2]
                image = argb_image(pixels)
                ph, pw = parts.shape
                rect = self._page_rect((preview.left, preview.top, preview.left + pw, preview.top + ph))
            elif preview.reason != region_edits.NOT_DIVIDED:  # not across a region yet: nothing to say
                refused = translate("main_window", "Can't split here: {reason}.").format(
                    reason=region_reason_text(preview.reason))
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "splitting", image, rect=rect)
        view = getattr(self, "_split_view", None)
        if view is not None:
            view.set_line_refused(refused)

    def split_preview_shown(self) -> bool:
        """Whether the parts a split line being drawn would make are shown."""
        return self.preview.overlay(ANNOTATION, "splitting") is not None

    def _without_edits_key(self):
        """The result key of the page shown made without its region edits; None with no edits on it."""
        made = self.document.result_settings()
        if made is None or not made.edits or self.current_page is None:
            return None
        return self._result_key(dataclasses.replace(made, edits=()))

    def _on_peek(self, held: bool) -> None:
        """\\ held on the canvas (or let go): the page without its edits shown while it is."""
        if held and self._without_edits_key() is None:
            return  # no edits: nothing to compare with
        self.commands["without_edits"].setChecked(held)

    def _on_without_edits(self, on: bool) -> None:
        """Page Without Edits turned on: the page shown made without its region edits shown in its place, kept with
        the results or made once (its regions are cached: only the numbers and the drawing run); off, the page
        again."""
        if not on:
            self._hide_without_edits()
            return
        key = self._without_edits_key()
        if key is None:
            self._say(translate("main_window", "The page has no region edits to compare with."))
            self.commands["without_edits"].setChecked(False)
            return
        entry = self.results.get(key)
        if entry is not None:
            self._show_without_edits(entry.page)
            return
        if self.jobs.is_running(WITHOUT_EDITS_JOB):
            return  # it shows when made
        made = dataclasses.replace(self.document.result_settings(), edits=())
        image = self.current_image_bgr
        params, style, handling = made.difficulty_params(), made.page_style(), made.handling()
        long_edge = pipeline.working_long_edge(image, params, handling, style.paper_format)
        shown = self._before_without_version()
        self.jobs.start(WITHOUT_EDITS_JOB, page_task(image, params, long_edge, style, handling, versions=(shown,)),
                        label=translate("main_window", "The page without its edits at {long_edge} px").format(
                            long_edge=long_edge),
                        context=key)
        self._say(translate("main_window", "Making the page without its region edits…"))

    def _before_without_version(self) -> Version:
        shown = self.preview.view() if self._before_without is None else self._before_without
        return shown if isinstance(shown, Version) else Version.PAGE

    def _show_without_edits(self, page) -> None:
        if self.preview.view() != WITHOUT_EDITS:
            self._before_without = self.preview.view()
        self.preview.set_view_image(WITHOUT_EDITS, page.image(self._before_without_version()))
        self.preview.show_version(WITHOUT_EDITS)
        self._say(translate("main_window", "The page without its region edits."))

    def _hide_without_edits(self) -> None:
        if self.preview.view() == WITHOUT_EDITS:
            self.preview.show_version(self._before_without if self._before_without is not None else Version.PAGE)
        self.preview.set_view_image(WITHOUT_EDITS, None)
        self._before_without = None

    def without_edits_shown(self) -> bool:
        """Whether the canvas shows the page without its region edits."""
        return self.preview.view() == WITHOUT_EDITS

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
        if self._region is None or self.current_page is None:
            return
        view = self.preview
        viewport = view.viewport()
        at = viewport.rect().center()
        stats = self._region_stats()
        if stats is not None and view.has_page():
            center = view.mapFromScene(self._page_rect(stats.box(self._region)).center())
            if viewport.rect().contains(center):
                at = center
        menu.popup(viewport.mapToGlobal(at))

    def _fill_color_menu(self, menu: QMenu, current, chosen, own_disabled: bool, title: str) -> None:
        """Fill ``menu`` with the legend's colors (``current``, an RGB, checked; with ``own_disabled``, not to be
        chosen), then a color of one's own, or the paints the legend doesn't have when the colors are the paints alone,
        unmixed: each calls ``chosen`` with its RGB. ``title`` names the color dialog."""
        menu.clear()
        page = self.current_page
        if page is None or page.model is None:
            return
        names = list(page.color_names)
        for index, rgb in enumerate(page.palette_rgb):
            name = names[index] if index < len(names) else ""
            text = translate("main_window", "Color {0}").format(index + 1) + (f", {name}" if name else "")
            action = menu.addAction(swatch(QColor(*rgb), 16, QColor(0, 0, 0, 80)), text)
            action.setCheckable(True)
            mine = current is not None and tuple(rgb) == tuple(current)
            action.setChecked(mine)
            action.setEnabled(not (mine and own_disabled))
            action.triggered.connect(lambda _checked=False, c=tuple(rgb): chosen(c))
        menu.addSeparator()
        snapshot = self.controls.snapshot()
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
                rgb = pick_color(self, tuple(current) if current is not None else (128, 128, 128), title)
                if rgb is not None:
                    chosen(rgb)

            other.triggered.connect(pick)

    def _fill_recolor_menu(self) -> None:
        """Recolor's menu, as it opens: the legend's colors (the region's own checked), then a color of one's own,
        or the paints the legend doesn't have when the colors are the paints alone, unmixed."""
        page, region = self.current_page, self._region
        if page is None or page.model is None or region is None:
            self.recolor_menu.clear()
            return
        own = page.model.palette_rgb[int(page.model.region_color[region])]
        self._fill_color_menu(self.recolor_menu, own, self.recolor_region, True,
                              translate("main_window", "Recolor Region"))

    def _fill_merge_menu(self) -> None:
        """Merge's menu, as it opens: the regions beside the one picked, those it shares most edge with first; never
        across a printed line."""
        menu = self.merge_menu
        menu.clear()
        page, region = self.current_page, self._region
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
        page, region = self.current_page, self._region
        if page is None or page.model is None or region is None:
            return
        point = region_edits.anchor(page.model.region_id_map, region)
        rgb = tuple(int(v) for v in rgb)
        self._add_edit(RegionEdit(RECOLOR, (point,), rgb), point, translate("main_window", "Recolor Region"),
                       ([region], rgb))

    def merge_region(self, into: int) -> None:
        """Join the region picked to ``into``, a region beside it: an edit to undo, and the page made again."""
        page, region = self.current_page, self._region
        if page is None or page.model is None or region is None or into == region:
            return
        ids = page.model.region_id_map
        target = region_edits.anchor(ids, into)
        self._add_edit(RegionEdit(MERGE, (region_edits.anchor(ids, region), target)), target,
                       translate("main_window", "Merge Regions"), ([region], self._region_rgb(into)))

    def _page_edits(self) -> tuple:
        """The region edits where they are on the page (see ``core.framing``): as the page was made with them, in
        order; one outside the frame has a point off the page."""
        return self.controls.framing().framed_edits(tuple(self.controls.edits()))

    def _page_strokes(self) -> tuple:
        """The detail strokes where they are on the page, as the page was made with them; those off it left out."""
        return self.controls.framing().framed_strokes(tuple(self.controls.strokes()))

    def _on_picture(self, edit: RegionEdit) -> RegionEdit:
        """``edit``, made on the page, as the document keeps it: its points on the picture (see ``core.framing``)."""
        framing = self.controls.framing()
        if framing.is_identity:
            return edit
        return RegionEdit(edit.kind, _on_picture(framing, edit.points), edit.rgb)

    def _add_edit(self, edit: RegionEdit, repick, label: str, shown: tuple = ()) -> None:
        """Add ``edit`` (``label`` to undo), shown at once as ``shown`` says (``_show_pending``'s arguments), and
        make the page again, the region at ``repick`` picked on it."""
        self._repick = repick
        self.controls.add_edit(self._on_picture(edit), label)
        if shown:
            self._show_pending(*shown)
        self._sync_edit_commands()
        self._generate_after_stroke()

    def _region_rgb(self, region: int) -> tuple[int, int, int]:
        model = self.current_page.model
        return tuple(int(v) for v in model.palette_rgb[int(model.region_color[region])])

    def _show_pending(self, regions=(), rgb=None, line=None) -> None:
        """Show what an edit just made changes, over the page shown, until the page made with it is shown:
        ``regions`` (of the page shown) tinted in ``rgb``, what they become, or a split's ``line`` (shares of the
        page). Added to what edits made before it, still waiting, show."""
        page = self.current_page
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
        self._pending_edits = tuple(self.controls.edits())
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
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "pending", image)
            view.set_marks("pending", marks, size)

    def pending(self) -> bool:
        """Whether edits the page shown doesn't have yet are shown over it."""
        return self._pending_edits is not None

    def _clear_pending(self) -> None:
        self._pending_pixels, self._pending_lines, self._pending_edits = None, [], None
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "pending", None)
            view.set_marks("pending", [], (1, 1))

    def _drop_stale_pending(self) -> None:
        """The edits changed otherwise than by adding to them (undo, remove, clear, erase): what was shown at once for
        them goes."""
        if self._pending_edits is None:
            return
        edits = tuple(self.controls.edits())
        if edits[: len(self._pending_edits)] != self._pending_edits:
            self._clear_pending()

    def remove_edit(self, index: int) -> None:
        """Take region edit ``index`` away: one step to undo, and the page made again."""
        edits = list(self.controls.edits())
        if not 0 <= index < len(edits):
            return
        del edits[index]
        self.controls.set_edits(tuple(edits), translate("main_window", "Remove Region Edit"))
        self._sync_edit_commands()
        self._generate_after_stroke()

    def clear_edits(self) -> None:
        """Take every region edit away: one step to undo, and the page made again."""
        if not self.controls.edits():
            return
        self.controls.set_edits((), translate("main_window", "Clear Region Edits"))
        self._sync_edit_commands()
        self._generate_after_stroke()

    def _hint_merge(self, action) -> None:
        """An entry of Merge's menu hovered (or moved to with the arrow keys): its region pointed out."""
        region = action.data()
        self.show_hint(region if isinstance(region, int) else None)

    def _hint_edit(self, index: int) -> None:
        """Edit ``index`` pointed at in the list (-1 for none): the region it made pointed out on the canvas, a
        split's line drawn, or, for an edit not made, where it was asked marked."""
        edits = self._page_edits()
        if not 0 <= index < len(edits):
            self.show_hint()
            return
        edit = edits[index]
        rows = self.region_edits.rows()
        made = index < len(rows) and bool(rows[index].applied)
        split = edit.kind == SPLIT
        region = None
        if made:
            region = self._region_at_point(edit.points[len(edit.points) // 2] if split else edit.points[-1])
        self.show_hint(region, edit.points if split or not made else (), line=split)

    def show_hint(self, region: int | None = None, points=(), line: bool = False) -> None:
        """Point out ``region`` (its id) on the canvas, lighter than the region picked, and mark ``points`` (shares of
        the picture): a ring round each, or with ``line`` the line through them. Nothing given takes the hint away.
        Drawn over the page, never into it."""
        page = self.current_page
        image = rect = None
        marks = []
        size = (1, 1)
        self._hinted = None
        if page is not None and page.model is not None:
            ids = page.model.region_id_map
            size = (ids.shape[1], ids.shape[0])
            stats = self._region_stats()
            if region is not None and stats is not None and 0 <= region < len(stats.areas) and stats.areas[region]:
                image, rect = self._region_overlay(region, HINT_ALPHA)
                self._hinted = region
            if points:
                accent = self.palette().color(QPalette.Highlight)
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
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "hint", image, rect=rect)
            view.set_marks("hint", marks, size)

    def hint(self) -> tuple[int | None, int]:
        """The region pointed out on the canvas (None for none), and how many marks are drawn with it."""
        return getattr(self, "_hinted", None), len(self.preview.marks("hint"))

    def _pick_edit(self, index: int) -> None:
        """A row of the edits picked: its region picked on the canvas, centered."""
        edits = self._page_edits()
        if 0 <= index < len(edits):
            points = edits[index].points
            # A split's line runs off its region at both ends: its middle is in it.
            region = self._region_at_point(points[len(points) // 2] if edits[index].kind == SPLIT else points[-1])
            if region is not None:
                self.select_region(region, center=True)

    def edit_rows(self) -> list[EditRow]:
        """The edits as the list shows them: each with its outcome on the page shown, if that page was made with
        these edits."""
        edits = self._page_edits()
        page = self.current_page
        model = page.model if page is not None else None
        made = model is not None and tuple(model.handling.edits) == edits
        rows = []
        for index, edit in enumerate(edits):
            outcome = model.edit_outcomes[index] if made and index < len(model.edit_outcomes) else None
            number, name = None, ""
            if outcome is not None and outcome.applied and edit.kind != SPLIT:
                region = self._region_at_point(edit.points[-1])
                if region is not None:
                    color = int(model.region_color[region])
                    if color < len(page.palette_rgb):
                        number = color + 1
                        name = page.color_names[color] if color < len(page.color_names) else ""
            rows.append(EditRow(edit.kind, edit.rgb, None if outcome is None else outcome.applied,
                                None if outcome is None else outcome.reason, number, name))
        return rows

    def _show_edits(self) -> None:
        self.region_edits.show_edits(self.edit_rows())
        self._sync_edit_commands()

    def _tell_missed_edits(self, page) -> None:
        """Say so when the page shown makes fewer of the edits than the last page did."""
        missed = 0
        if page is not None and page.model is not None:
            missed = sum(1 for outcome in page.model.edit_outcomes if not outcome.applied)
        if missed > self._missed_edits:
            text = (translate("main_window", "1 region edit isn't made on this page: Region Edits, in the "
                                             "inspector, says why.") if missed == 1 else
                    translate("main_window", "{0} region edits aren't made on this page: Region Edits, in the "
                                             "inspector, says why.").format(missed))
            self.notify(INFO, text)
        self._missed_edits = missed

    def _page_px_per_mm(self) -> float | None:
        """The pixels of the page's region map to a millimeter on paper: what its measures are counted in."""
        page = self.current_page
        if page is None or page.drawing is None or page.model is None:
            return None
        height, width = page.model.region_id_map.shape
        return print_scale((width, height), page.drawing.style.paper_format).px_per_mm

    # -- The page facts ---------------------------------------------------------------------------------------
    def page_facts(self) -> page_facts.PageFacts | None:
        """The page shown's facts (``core.page_facts``) with the document's page facts settings, once it is measured;
        None until then, and with no page."""
        page = self.current_page
        if self._facts_basis is None or self._facts_basis[0] is not page or page is None:
            return None
        chosen = self.controls.snapshot()
        screen = chosen.medium == difficulty.SCREEN_MEDIUM
        return page_facts.facts_of(self._facts_basis[1], page.mixes, page.color_names, chosen.facts_settings(), screen)

    def _show_facts(self) -> None:
        """The page facts on the Analysis page, and each color's paint in the palette inspector: the paint on paper
        only, as colored on a screen there is none, and the time timed for a screen there. Worked out again at once
        from what the page was measured as (``_facts_basis``) when a setting changes."""
        facts = self.page_facts()
        paint = self.controls.snapshot().medium != difficulty.SCREEN_MEDIUM
        self.analysis.show_facts(facts, paint)
        self.inspector.set_paint(facts.color_ml if facts is not None and paint else None)
        page = self.current_page
        if page is not None and page.drawing is not None and self._legend_facts(page) != self._legend_facts_shown:
            self._show_legend()  # the legend prints the facts, and they changed

    # -- The analysis -----------------------------------------------------------------------------------------
    def analysis_shown(self) -> bool:
        return self.controls.category() == ANALYSIS and self.sidebar_visible()

    def _analyze_page(self) -> None:
        """Measure the page shown for the Analysis page, in the background, if that page is shown and hasn't measured
        it yet; a new page puts the measures away (and their overlays) until then."""
        page = self.current_page
        running = self.jobs.current(ANALYSIS_JOB)
        measuring = running is not None and running.context is page
        if self._analyzed is not page and self._analyzed is not None or running is not None and not measuring:
            self._analyzed = None
            self.jobs.drop(ANALYSIS_JOB)
            self.analysis.show_measures(None)
            self._show_analysis_overlays()
        if page is None or page.model is None or self._analyzed is page or measuring or not self.analysis_shown():
            return
        model, paper = page.model, page.drawing.style.paper_format
        height, width = model.region_id_map.shape
        scale = print_scale((width, height), paper)
        params = model.params

        def measure(_progress, _should_cancel):
            return measures.measure_page(
                model.region_id_map, model.labels, model.legend_size, scale.px_per_mm, params.min_width_mm,
                params.min_region_area_mm2 / max(params.detail_weight, 1), model.style.min_label_pt, scale.px_per_pt)

        self.analysis.set_measuring()
        self.jobs.start(ANALYSIS_JOB, measure, context=page, label=translate("main_window", "Analyzing the page"))

    def _show_analysis_overlays(self) -> None:
        """The overlays asked for on the Analysis page, in the canvas's diagnostics layer (and the one compared with).
        Never exported: an export draws the page from its own data."""
        found = self.analysis.measures() if self._analyzed is self.current_page else None
        page = self.current_page
        wanted = self.analysis.overlays() if found is not None and page is not None else set()
        images = {key: None for key in analysis.OVERLAYS}
        if wanted:
            ids = page.model.region_id_map
            manager = theme.current()
            colors = manager.colors() if manager is not None else COLORS[LIGHT]
            if analysis.NARROW_PARTS in wanted:
                images[analysis.NARROW_PARTS] = diagnostic_image(found.slivers, colors.error, DIAGNOSTIC_ALPHA)
            if analysis.SMALL_REGIONS in wanted:
                small = np.zeros(int(ids.max()) + 1, dtype=bool)
                small[found.small] = True
                mask = np.zeros(ids.shape, dtype=bool)
                inside = ids >= 0
                mask[inside] = small[ids[inside]]
                images[analysis.SMALL_REGIONS] = diagnostic_image(mask, colors.warning, DIAGNOSTIC_ALPHA, outline=True)
            if analysis.LEADERS in wanted:
                images[analysis.LEADERS] = leader_image(ids.shape, found.leaders, colors.info)
        for view in (self.preview, self.compare_view):
            for key, image in images.items():
                view.set_overlay(DIAGNOSTICS, key, image)
        self._show_issue_highlight()

    def _show_issue_highlight(self) -> None:
        """Highlight the regions of the issue chosen on the Analysis page, on the canvas (the annotation layer)."""
        page = self.current_page
        regions = self.analysis.chosen_issue() if self._analyzed is page and page is not None else None
        image = None
        if regions:
            ids = page.model.region_id_map
            chosen = np.zeros(int(ids.max()) + 1, dtype=bool)
            chosen[regions] = True
            mask = np.zeros(ids.shape, dtype=bool)
            inside = ids >= 0
            mask[inside] = chosen[ids[inside]]
            accent = self.palette().color(QPalette.Highlight)
            image = highlight_image(mask, (accent.red(), accent.green(), accent.blue()), False)
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "issue", image)

    # -- Inspecting the page: its regions ----------------------------------------------------------------
    _region_page = None  # the page the region was picked on, until its stats are measured

    def _region_stats(self) -> measures.RegionStats | None:
        """The page shown's regions' areas and boxes: measured in the background with the coverage, or now if that
        isn't done yet."""
        page = self.current_page
        if page is None or page.model is None:
            return None
        if self._stats is None or self._stats[0] is not page:
            self._stats = (page, measures.region_stats(page.model.region_id_map))
        return self._stats[1]

    def region_at(self, point) -> int | None:
        """The region at ``point`` (in the page's pixels, as the canvas's ``clicked`` gives it), or None: the region
        map's pixel under it, whatever size the map is made at."""
        page = self.current_page
        size = self.preview.page_size()
        if page is None or page.model is None or size is None:
            return None
        ids = page.model.region_id_map
        x = math.floor(point.x() * ids.shape[1] / size[0])
        y = math.floor(point.y() * ids.shape[0] / size[1])
        if not (0 <= x < ids.shape[1] and 0 <= y < ids.shape[0]):
            return None
        region = int(ids[y, x])
        return region if region >= 0 else None

    def pick_at(self, point) -> None:
        """A click on the canvas: pick the region there (or let go, off the regions)."""
        self.select_region(self.region_at(point))

    def selected_region(self) -> int | None:
        return self._region

    def select_region(self, region: int | None, center: bool = False) -> None:
        """Pick ``region`` (its id; None lets go): its color in the palette, its measures in the region inspector,
        its outline on the canvas; with ``center``, the canvas centered on it."""
        page = self.current_page
        stats = self._region_stats() if region is not None else None
        if region is None or stats is None or region not in stats:
            self._region = None
            self.region_inspector.show_region(None)
            self._show_region_highlight()
            self._sync_edit_commands()
            return
        self._region, self._region_page = region, page
        model = page.model
        color = int(model.region_color[region])
        if self.inspector.selected() != color:
            self._picking_color = True
            try:
                self.inspector.select(color if color < self.inspector.color_count() else None)
            finally:
                self._picking_color = False
        px_per_mm = self._page_px_per_mm() or 1.0
        box = stats.box(region)
        info = region_info(model, region, stats, px_per_mm, page.color_names,
                           measures.widest_brush_px(model.region_id_map, region, box))
        self.region_inspector.show_region(info)
        self._show_region_highlight()
        self._sync_edit_commands()
        self._show_region_fix()
        if center:
            for view in (self.preview, self.compare_view):
                if view.has_page():
                    view.center_on_rect(self._page_rect(box))

    def _page_rect(self, box) -> QRectF:
        """``box`` (x0, y0, x1, y1 in the region map's pixels) in the page's pixels, as the canvas shows it."""
        ids = self.current_page.model.region_id_map
        width, height = self.preview.page_size()
        sx, sy = width / ids.shape[1], height / ids.shape[0]
        x0, y0, x1, y1 = box
        return QRectF(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy)

    def list_regions(self, color: int) -> None:
        """Enter on a color: list its regions in the region inspector, largest first, pick the first and center it,
        and give that list the keyboard (Up and Down go through them; Esc goes back)."""
        page = self.current_page
        stats = self._region_stats()
        if stats is None:
            return
        ids = page.model.region_id_map
        region_color = np.asarray(page.model.region_color)
        present = np.flatnonzero(stats.areas)
        regions = present[region_color[present] == color]
        regions = regions[np.lexsort((regions, -stats.areas[regions]))]
        px_per_mm = self._page_px_per_mm() or 1.0
        self.region_inspector.show_regions(
            color + 1, [(int(r), float(stats.areas[r]) / px_per_mm ** 2) for r in regions])
        del ids
        if regions.size:
            self.select_region(int(regions[0]), center=True)
            self.region_inspector.list.setCurrentRow(0)
            self.region_inspector.list.setFocus()

    def _on_color_selected(self, index) -> None:
        page = self.current_page
        if (self.region_tool() == "recolor_tool" and index is not None and page is not None
                and index < len(page.palette_rgb)):
            self.set_paint(page.palette_rgb[index])
        if not self._picking_color and self._region is not None and self.current_page is not None:
            if index is None or int(self.current_page.model.region_color[self._region]) != index:
                self.select_region(None)  # another color picked: the region goes
            if self.region_inspector.list.count():
                self.region_inspector.show_regions(None, [])
        self._show_color_highlight()

    def _region_overlay(self, region: int, tint: int) -> tuple[QImage, QRectF]:
        """``region`` of the page shown tinted at ``tint`` and outlined in the accent, and where on the page that
        goes: drawn over the region's box alone (a pixel more round it, for its outline), not a page-sized image."""
        ids = self.current_page.model.region_id_map
        x0, y0, x1, y1 = self._region_stats().box(region)
        x0, y0 = max(x0 - 1, 0), max(y0 - 1, 0)
        x1, y1 = min(x1 + 1, ids.shape[1]), min(y1 + 1, ids.shape[0])
        mask = measures.region_mask(ids[y0:y1, x0:x1], region)
        accent = self.palette().color(QPalette.Highlight)
        image = highlight_image(mask, (accent.red(), accent.green(), accent.blue()), False, tint=tint, edge=2)
        return image, self._page_rect((x0, y0, x1, y1))

    def _show_region_highlight(self) -> None:
        """Outline the region picked on the canvas (and the one compared with), over the color's highlight."""
        page = self.current_page
        image = None
        rect = None
        if self._region is not None and page is not None and page.model is not None:
            image, rect = self._region_overlay(self._region, REGION_ALPHA)
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "region", image, rect=rect)

    def _show_color_highlight(self) -> None:
        """Highlight the regions of the color picked in the inspector, on the canvas (and the one compared with); with
        Isolate, dim the others. Drawn over the page in the annotation layer: the page isn't drawn again, and no export
        sees it."""
        index = self.inspector.selected()
        page = self.current_page
        image = None
        if index is not None and page is not None and page.model is not None:
            mask = measures.color_mask(page.model.region_id_map, page.model.region_color, index)
            accent = self.palette().color(QPalette.Highlight)
            image = highlight_image(mask, (accent.red(), accent.green(), accent.blue()), self.inspector.isolated())
        for view in (self.preview, self.compare_view):
            view.set_overlay(ANNOTATION, "color", image)

    # -- Comparing two views ------------------------------------------------------------------------------
    def set_compare(self, mode: str) -> None:
        """Compare the view shown with another (``set_compare_with``): ``SIDE_BY_SIDE``, split by a divider up the page
        (``SPLIT_VERTICAL``) or across it (``SPLIT_HORIZONTAL``), or not at all (``COMPARE_OFF``). Nothing is made:
        every view is of the page shown, or kept."""
        self._compare_mode = mode
        self.commands[COMPARE_ACTIONS[mode]].setChecked(True)
        self.compare_button.setChecked(mode != COMPARE_OFF)
        self._refresh_compare()

    def compare_mode(self) -> str:
        return self._compare_mode

    def set_compare_with(self, view) -> None:
        """Compare with ``view``: a version of the page, the picture (``ORIGINAL``), or the page made before
        (``PREVIOUS``), if it is kept. Choosing it with no comparison shows the two side by side."""
        if view == PREVIOUS and self._previous_page() is None:
            view = ORIGINAL
        self._compare_with = view
        self.commands[COMPARE_WITH_ACTIONS[view]].setChecked(True)
        if self._compare_mode == COMPARE_OFF:
            self.set_compare(SIDE_BY_SIDE)
        else:
            self._refresh_compare()

    def compare_with(self):
        return self._compare_with

    def _previous_page(self):
        """The page made before the one shown, if it is still kept with the results; None if not."""
        if self._previous is None or self.current_page is None:
            return None
        entry = self.results.peek(self._previous[0])
        return None if entry is None else entry.page

    def previous_label(self) -> str:
        """What the previous version is, by the change made since, as Edit > Undo names it: "Previous version (before:
        Colors)", "(before: Difficulty: Hard)", "(before: 3 settings)"."""
        made = self.document.result_settings()
        if self._previous is None or made is None:
            return view_name(PREVIOUS)
        return translate("main_window", "{0} (before: {1})").format(
            view_name(PREVIOUS), made.change_text(self._previous[1])
        )

    def _show_previous_state(self) -> None:
        """Give the canvas the previous version, in the version shown (the page, for the picture), or take it away."""
        page = self._previous_page()
        action = self.commands[COMPARE_WITH_ACTIONS[PREVIOUS]]
        action.setEnabled(page is not None)
        action.setToolTip(self.previous_label() if page is not None else translate("main_window", "No page made "
                                                                                                  "before this "
                                                                                                  "one is kept"))
        if page is None:
            self.preview.set_view_image(PREVIOUS, None)
            if self._compare_with == PREVIOUS:
                self._compare_with = ORIGINAL
                self.commands[COMPARE_WITH_ACTIONS[ORIGINAL]].setChecked(True)
            return
        shown = self.version_bar.version()
        self.preview.set_view_image(PREVIOUS, page.image(shown if isinstance(shown, Version) else Version.PAGE))

    def _on_view_changed(self, _view) -> None:
        if self._previous is not None:
            self._show_previous_state()
        self._refresh_compare()

    def _refresh_compare(self) -> None:
        """Show the comparison chosen, of the page shown: the second canvas mirroring the first, or the first split,
        each view named."""
        if not hasattr(self, "compare_view"):
            return
        mode, other = self._compare_mode, self._compare_with
        has_page = self.preview.has_page()
        shown = view_name(self.version_bar.version())
        other_name = self.previous_label() if other == PREVIOUS else view_name(other)
        side = mode == SIDE_BY_SIDE and has_page
        self.canvas_views.set_both(side)
        if side:
            self.compare_view.mirror(self.preview)
            self.compare_view.show_version(other)
            self.compare_view.set_captions(other_name)
            self.preview.set_captions(shown)
        else:
            self.compare_view.clear_page()
            self.preview.set_captions(None)
        split = mode in (SPLIT_VERTICAL, SPLIT_HORIZONTAL) and has_page
        self.preview.set_split(other if split else None, horizontal=mode == SPLIT_HORIZONTAL)
        if split:
            self.preview.set_captions(shown, other_name)
        if side and hasattr(self, "inspector"):
            self._show_color_highlight()  # the second canvas's highlights and overlays, which a mirror doesn't carry
            self._show_region_highlight()
            self._show_analysis_overlays()

    def _sync_views(self, leader: PreviewWidget, follower: PreviewWidget) -> None:
        """Put ``follower`` as far in and in the same place as ``leader``, while the two are side by side."""
        if self._syncing or self._compare_mode != SIDE_BY_SIDE or not follower.has_page():
            return
        self._syncing = True
        try:
            follower.set_view_state(leader.view_state())
        finally:
            self._syncing = False

    def _original_view(self, page: GeneratedPage, long_edge: int | None) -> Image.Image | None:
        """The picture ``page`` is made of, for the canvas's Original view: its own pixels, no more of them than the
        page has as it prints, since the canvas shows nothing finer (see ``PreviewWidget``). Kept for the next page of
        the same picture."""
        image = self.current_image_bgr
        if image is None:
            return None
        most = max(long_edge or 0, *page.page.size)
        kept = self._original_kept
        if kept is not None and kept[0] is image and kept[1] == most:
            return kept[2]
        smaller = pipeline.resize_to_long_edge(image, most) if max(image.shape[:2]) > most else image
        original = Image.fromarray(np.ascontiguousarray(smaller[:, :, 2::-1]))
        self._original_kept = (image, most, original)
        return original

    def _preview_legend(self, page: GeneratedPage):
        """The legend of ``page`` as the panel asks for it now, drawn finer than the page, and how many of its pixels go
        to one of the page's (see ``PreviewWidget.show_page``). Recipes not mixed yet are mixed in the background, and
        the legend drawn again with them."""
        paper = page.drawing.style.paper_format
        page_px_per_mm = print_scale(page.page.size, paper).px_per_mm
        legend_scale = max(1.0, PREVIEW_LEGEND_PX_PER_MM / page_px_per_mm)
        palette_bgr = np.asarray(page.palette_rgb, dtype=np.uint8).reshape(-1, 3)[:, ::-1]
        key, recipes = self._recipes(page)
        if recipes is _NOT_MIXED:
            recipes = None
            self._mix_recipes(key)
        facts = self._legend_facts(page)
        if page is self.current_page:
            self._legend_facts_shown = facts
        legend = render_legend(
            palette_bgr, round(page.page.width * legend_scale), page_px_per_mm * legend_scale,
            self.controls.get_legend_detail(), names=page.color_names or None, recipes=recipes,
            mixes=page.mixes or None, facts=facts,
        )
        return legend, legend_scale

    def _legend_facts(self, page: GeneratedPage) -> LegendFacts | None:
        """The page facts ``page``'s legend prints, if Page facts on the legend is on and the page shown is measured
        (see ``page_facts``); on a screen, no paint."""
        chosen = self.controls.snapshot()
        facts = self.page_facts() if chosen.legend_facts and page is self.current_page else None
        return None if facts is None else legend_facts(facts, page, chosen.medium != difficulty.SCREEN_MEDIUM)

    def _recipes(self, page: GeneratedPage):
        """What ``page``'s legend recipes are mixed for, and them: (None, None) if the legend shows none; the mixed
        ones kept, as the legend is drawn again and again; or ``_NOT_MIXED`` if they aren't yet."""
        chosen = self.controls.snapshot()
        paints = chosen.recipe_paints()  # in One paint, its paint, white and black
        if self.controls.get_legend_detail() != NAME_RECIPE or not paints:
            return None, None
        key = (tuple(page.palette_rgb), paints, chosen.fewest_paints, chosen.recipe_kept())
        if self._recipes_for is not None and self._recipes_for[0] == key:
            return key, self._recipes_for[1]
        return key, _NOT_MIXED

    def _mix_recipes(self, key: tuple) -> None:
        """Mix the recipes for ``key`` (the palette and the paints) in the background: up to a second with many
        paints."""
        job = self.jobs.current(RECIPES)
        if job is not None and job.context == key:
            return
        palette, paints, fewest, keep = key
        self.jobs.start(RECIPES, lambda _progress, _should_cancel: mix_recipes(palette, paints, fewest, keep), context=key,
                        label=translate("main_window", "Recipes from {0} paints").format(len(paints)))

    def _show_legend(self, _detail: str = "") -> None:
        """Show the page's legend as the panel now asks for it: the page itself is the same."""
        if self.current_page is not None and self.current_page.drawing is not None:
            self.preview.set_legend(*self._preview_legend(self.current_page))
            self._refresh_compare()

    def _on_worker_failed(self, message: str) -> None:
        self.controls.set_busy(False)
        self._clear_pending_export()
        self._say(translate("main_window", "Generation failed."), FAILED)
        self.notify(ERROR, message, [self._details()])
        self._show_freshness()

    # -- Export -----------------------------------------------------------
    def open_export_dialog(self) -> None:
        """The export's options beside what they will write (see ``export_dialog``); Export there asks for the file."""
        if self.current_image_bgr is None:
            self._no_picture()
            return
        if self._making() or self.jobs.is_running(SAVE):
            return
        self._show_export_state()
        self.export_dialog.open_for_export()

    def _show_export_state(self) -> None:
        if hasattr(self, "export_dialog"):
            self.export_dialog.show_state(self.export_state())

    def export_state(self) -> ExportState:
        """What the export dialog shows for the options as they are: what will be written, its warnings, whether the
        preview is out of date, and its thumbnail."""
        page = self.current_page
        if page is None or self.current_image_bgr is None:
            return ExportState(translate("main_window", "Generate a preview first: the export writes the page it "
                                                        "shows."),
                               blocked=translate("main_window", "Generate a preview first."))
        now = self.controls.snapshot()
        fmt = now.export.format
        version = now.export.version
        made_with = self.document.result_settings()
        changed = () if made_with is None else now.changes_from(made_with)
        height, width = self.current_image_bgr.shape[:2]
        paper = self.controls.get_page_style().paper_format
        width_mm, height_mm = print_scale((width, height), paper).printed_size_mm
        on_paper = translate("main_window", "{width_mm:.0f} × {height_mm:.0f} mm on {0}").format(
            difficulty.sheet_name(paper), width_mm=width_mm, height_mm=height_mm
        )
        dpi = None
        if fmt == PALETTE:
            suffix = now.export.palette_format
            title = swatches.FORMATS[suffix].split(" (")[0]
            summary = translate("main_window", "The legend's {0} colors as a {title} palette, named as on the "
                                               "legend.").format(len(page.palette_rgb), title=title)
            thumbnail = palette_pixmap(page.palette_rgb)
        else:
            what = {
                Version.PAGE: translate("main_window", "page"),
                Version.COMPLETED: translate("main_window", "completed"),
                Version.TINTED: translate("main_window", "tinted"),
                Version.LINES: translate("main_window", "lines"),
                Version.VALUES: translate("main_window", "values"),
            }[version]
            if fmt == "PNG":
                dpi = self.controls.get_export_dpi(max(width_mm, height_mm))
                pixels = tuple(max(1, round(mm * dpi / MM_PER_INCH)) for mm in (width_mm, height_mm))
                summary = translate(
                    "main_window",
                    "A PNG of the {what}: {0:,} × {1:,} px at {dpi:.0f} dpi, "
                    "printing {on_paper}, with its legend under it.",
                ).format(pixels[0], pixels[1], what=what, dpi=dpi, on_paper=on_paper)
                if self.controls.resolution_capped():
                    summary += " " + translate("main_window", "The most a PNG takes is {0:,} px along a side.").format(
                        export.MAX_RASTER_LONG_EDGE
                    )

            elif fmt == "SVG":
                summary = translate(
                    "main_window",
                    "An SVG of the {what}: vector art {on_paper}, with its legend under it and its regions as shapes "
                    "to color in.",
                ).format(what=what, on_paper=on_paper)
            elif now.export.tile is not None:
                grid = tiling.tile_grid((width_mm, height_mm), tiling.tile_sheet(now.export.tile),
                                        now.export.overlap_mm)
                summary = translate(
                    "main_window",
                    "A PDF of the {what} over {0} sheets of {sheet}, {columns} × {rows}, joined into vector art "
                    "{on_paper}; with a map to join them, and its legend on {sheet} paper.",
                ).format(grid.count, what=what, sheet=grid.sheet.name, columns=grid.columns, rows=grid.rows,
                         on_paper=on_paper)
            elif legend_paper(paper) == paper:
                summary = translate(
                    "main_window",
                    "A PDF of the {what}: vector art printing {on_paper}, sharp "
                    "at any size, with its legend on a sheet of its own.",
                ).format(what=what, on_paper=on_paper)
            else:  # a poster's or a canvas's legend, on an ordinary sheet (see ``print_size.legend_paper``)
                summary = translate(
                    "main_window",
                    "A PDF of the {what}: vector art printing {on_paper}, sharp "
                    "at any size, with its legend on {legend} paper.",
                ).format(what=what, on_paper=on_paper, legend=legend_paper(paper).name)
            thumbnail = pixmap_of(page.image(version))
        warnings = warnings_for(
            fmt, dpi, now.export.palette_format, len(page.palette_rgb), now.values["min_label_pt"],
            now.medium == SCREEN_MEDIUM,
            tiled=None if now.export.tile is None else (now.export.tile, (width_mm, height_mm)),
        )
        return ExportState(summary, warnings, changed, thumbnail)

    def export_page(self, previewed: bool = False) -> None:
        """Ask for the file, and write the page to it with the export's options: the page as previewed if
        ``previewed``, else made with the settings as they are now (the preview's own page when they are the same)."""
        if self.current_image_bgr is None:
            self._no_picture()
            return
        if self._making() or self.jobs.is_running(SAVE):
            return

        fmt = self.controls.get_output_format()
        version = self.controls.get_export_version()
        source = self.document.source()
        stem = Path(source.name).stem if source is not None and source.name else "coloring_page"
        if fmt == PALETTE:
            suffix = self.controls.get_palette_format()
            file_filter = swatches.FORMATS[suffix]
            name = f"{stem}_palette"
        else:
            suffix = {"PNG": ".png", "SVG": ".svg"}.get(fmt, ".pdf")
            file_filter = {
                "PNG": translate("main_window", "PNG image (*.png)"),
                "SVG": translate("main_window", "SVG drawing (*.svg)"),
            }.get(fmt) or translate("main_window", "PDF document (*.pdf)")
            name = f"{stem}_page" if version is Version.PAGE else f"{stem}_{version.value.lower()}"
        start = f"{name}{suffix}"
        folder = self._folder()
        if folder:
            start = str(Path(folder) / start)  # beside the project, or the picture
        path_str, _ = QFileDialog.getSaveFileName(
            self, translate("main_window", "Export Coloring Page"), start, file_filter
        )
        if not path_str:
            return
        path = Path(path_str)
        if path.suffix.lower() != suffix:
            path = path.with_suffix(suffix)
        self._start_export(path, fmt, version, self.controls.get_export_resolution(), previewed)

    def _confirm_reset(self) -> bool:
        answer = QMessageBox.question(
            self, translate("main_window", "Reset All Settings"),
            translate("main_window", "Put every setting back to its default, and the difficulty to Medium? The paints "
                                     "listed are kept, and "
                                     "Edit > Undo takes it back."),
            QMessageBox.Reset | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        return answer == QMessageBox.Reset

    def _confirm_replace(self, paths: list[Path]) -> bool:
        names = "\n".join(path.name for path in paths)
        answer = QMessageBox.question(
            self, translate("main_window", "Replace Files"),
            (translate("main_window", "The palette is written as a file that already exists:\n\n{names}\n\n"
                                      "Replace them?") if len(paths) == 1 else
             translate("main_window", "The palette is written as {count} files that already exist:\n\n{names}\n\n"
                                      "Replace them?")).format(count=len(paths), names=names),
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        return answer == QMessageBox.Yes

    def retry_export(self) -> None:
        """The last export again, to the same file with the same options."""
        if self._last_export is not None and not (self._making() or self.jobs.is_running(SAVE)):
            self._start_export(*self._last_export)

    def _start_export(self, path: Path, fmt: str, version: Version, resolution: tuple[str, int],
                      previewed: bool) -> None:
        self._last_export = (path, fmt, version, resolution, previewed)
        self._pending_export_path = path
        self._pending_export_format = fmt
        self._pending_export_version = version
        self._pending_export_resolution = resolution
        self.controls.set_busy(True)
        self._say(translate("main_window", "Rendering the {fmt} at print resolution…").format(fmt=fmt), BUSY)

        # Every export is drawn from the page's print layout: the preview's page laid out at 300 dpi on its paper, its
        # numbers placed once, as small as the style asks (see ``pipeline.draw_page``), drawn once for the zoom and
        # the export alike; made first if the settings changed since, unless the page as previewed was asked for.
        # The PDF draws it as vectors, the PNG draws the same vectors in pixels.
        if previewed and self.current_page is not None and self.current_page.model is not None:
            preview = self.current_page
        else:
            long_edge = pipeline.export_long_edge(self.current_image_bgr, self.controls.get_page_style().paper_format)
            preview = self._preview_to_draw(long_edge)
        if preview is not None and fmt == PALETTE:
            self._on_export_ready(preview)  # the preview's legend: nothing to draw
            return
        if preview is not None:
            if self._print_page is not None:
                self._on_export_ready(self._print_page)
            else:
                self._pending_export_drawn = True
                self._draw_print_page()  # saved once drawn (see _on_print_page_ready)
            return
        settings = self.controls.snapshot()
        long_edge = pipeline.export_long_edge(self.current_image_bgr, settings.page_style().paper_format)
        self.jobs.start(
            EXPORT, page_task(
                self.current_image_bgr, settings.difficulty_params(), long_edge, settings.page_style(),
                settings.handling(), vector=True,
            ),
            label=translate("main_window", "Page to export at {long_edge} px").format(long_edge=long_edge),
        )

    def _on_export_ready(self, page: GeneratedPage) -> None:
        path = self._pending_export_path
        fmt = self._pending_export_format
        version = self._pending_export_version
        resolution = self._pending_export_resolution
        self._clear_pending_export()
        if path is None or fmt is None or version is None:
            self.controls.set_busy(False)
            return
        # The legend as the panel asks for it now: changing it doesn't make the page again (see _preview_to_draw).
        drawing = page.drawing
        style = dataclasses.replace(drawing.style, legend_detail=self.controls.get_legend_detail())
        page = dataclasses.replace(page, drawing=dataclasses.replace(drawing, style=style))
        # Its recipes, as kept, or mixed as the file is written, off the GUI thread.
        key, recipes = self._recipes(page)

        def legend_recipes():
            return mix_recipes(*key) if recipes is _NOT_MIXED else recipes

        # The page facts, if the legend prints them: worked out for the page written, as the file is.
        chosen = self.controls.snapshot()

        def legend_page_facts():
            return printed_facts(page, chosen.facts_settings(), chosen.medium)

        # A palette written as several files: the save dialog asked about the name chosen, not about the others. Asked
        # here, of the page written: made again with the settings now, it can have more colors than the one shown.
        if fmt == PALETTE:
            others = [p for p in swatches.palette_files(path, len(page.palette_rgb)) if p != path and p.exists()]
            if others and not self._confirm_replace(others):
                self.controls.set_busy(False)
                self._say(translate("main_window", "Not exported: no file was replaced."), CANCELLED)
                return
        # Written in the background, and not stopped once started: at 600 dpi on A2 the PNG takes seconds.
        self.controls.set_busy(True, cancellable=False)
        if fmt == PALETTE:
            self._say(translate("main_window", "Writing the palette…"), BUSY)
            self.jobs.start(
                SAVE,
                lambda _p, _c: exporting.write_palette(page, path),
                cancellable=False,
                context=self._on_palette_saved,
                label=translate("main_window", "Palette {0}").format(path.name),
            )
            return
        if fmt in ("PDF", "SVG"):
            self._say(translate("main_window", "Writing the {0}…").format(fmt), BUSY)
            write = exporting.write_pdf if fmt == "PDF" else exporting.write_svg

            options = self.controls.snapshot().export
            tiled = {"tile": options.tile, "overlap_mm": options.overlap_mm} if fmt == "PDF" and options.tile else {}

            def save_vector(_progress, _should_cancel):
                return write(page, path, version, recipes=legend_recipes(), facts=legend_page_facts(), **tiled)

            self.jobs.start(
                SAVE, save_vector, cancellable=False, label=f"{fmt} {path.name}",
                context=lambda size: self._on_export_saved(page, path, size),
            )
            return

        # The vector page drawn in pixels, as the PDF prints it (see ``export.rasterize``), at the resolution asked
        # for.
        unit, value = resolution
        dpi = value if unit == DPI else exporting.dpi_for_pixels(page, value)
        self._say(translate("main_window", "Drawing the PNG at {dpi:.0f} dpi…").format(dpi=dpi), BUSY)
        self.jobs.start(
            SAVE,
            lambda _p, _c: exporting.write_png(
                page, path, dpi, version, recipes=legend_recipes(), facts=legend_page_facts(),
            ),
            cancellable=False, label=translate("main_window", "PNG {0} at {dpi:.0f} dpi").format(path.name, dpi=dpi),
            context=lambda size: self._on_export_saved(page, path, size),
        )

    def _on_export_saved(self, page: GeneratedPage, path: Path, size: tuple[int, int]) -> None:
        self.controls.set_busy(False)
        if self.preview.wants_detail():
            self._draw_print_page()  # asked for by a zoom while the export was made
        paper = page.drawing.style.paper_format
        width, height = size
        dpi = print_scale(size, paper).dpi
        printed = translate("main_window", "{width:,} × {height:,} px, {dpi:.0f} dpi on {0}").format(
            paper.name, width=width, height=height, dpi=dpi
        )
        self._say(translate("main_window", "Exported to {path} ({printed})").format(path=path, printed=printed), DONE)
        self.notify(
            SUCCESS,
            translate("main_window", "Exported {0}: {printed}.").format(path.name, printed=printed),
            [(translate("main_window", "Show in Folder"), lambda: show_in_folder(path))],
        )

    def _on_palette_saved(self, written: list[Path]) -> None:
        self.controls.set_busy(False)
        if self.preview.wants_detail():
            self._draw_print_page()  # asked for by a zoom while the export was made
        note = (
            translate("main_window", "{0} palettes of at most {1} colors").format(
                len(written), swatches.PROCREATE_MAX_SWATCHES
            )
            if len(written) > 1
            else ""
        )
        self._say(
            translate("main_window", "Exported the palette to {0}").format(written[0]) + (f" ({note})" if note else ""),
            DONE,
        )
        names = ", ".join(path.name for path in written)
        self.notify(
            SUCCESS,
            translate("main_window", "Exported {names}").format(names=names) + (f": {note}." if note else "."),
            [(translate("main_window", "Show in Folder"), lambda: show_in_folder(written[0]))],
        )

    def _on_export_failed(self, message: str) -> None:
        self.controls.set_busy(False)
        self._say(translate("main_window", "Export failed."), FAILED)
        self.notify(ERROR, message, [(translate("main_window", "Retry"), self.retry_export), self._details()])

    def _clear_pending_export(self) -> None:
        self._pending_export_path = None
        self._pending_export_format = None
        self._pending_export_version = None
        self._pending_export_resolution = None
        self._pending_export_drawn = False

    def _preview_to_draw(self, long_edge: int) -> GeneratedPage | None:
        """The page previewed, if an export at ``long_edge`` is drawn from it, or is it: it is no larger, and made with
        the panel's settings as they are now. None if not, and the export is made of the picture itself."""
        page = self.current_page
        if page is None or page.model is None or long_edge < max(page.page.size):
            return None
        model = page.model
        # What the legend writes doesn't change the page: the export writes the panel's (see _on_export_ready).
        style = dataclasses.replace(self.controls.get_page_style(), legend_detail=model.style.legend_detail)
        current = (self.controls.get_difficulty_params(), style, self.controls.get_handling())
        return page if (model.params, model.style, model.handling) == current else None

    # -- The preview's page at print size -------------------------------------
    def _print_long_edge(self) -> int | None:
        """The long edge the preview's page is laid out at to print (see ``pipeline.export_long_edge``); None if there
        is no page."""
        page = self.current_page
        if page is None or page.model is None or self._previewed_image is None:
            return None
        return max(pipeline.export_long_edge(self._previewed_image, page.drawing.style.paper_format), *page.page.size)

    def _draw_print_page(self) -> None:
        """Lay the preview's page out to print, in the background, unless it is drawn or being drawn: for the zoom,
        which shows it past the preview's own pixels, and for the export, which draws it. Not while a page is being
        made: a preview, which will replace this one, or an export with other settings."""
        long_edge = self._print_long_edge()
        if long_edge is None or self._print_page is not None or self.jobs.is_running(PRINT_LAYOUT) or self._making():
            return
        page = self.current_page
        model = page.model
        self.jobs.start(
            PRINT_LAYOUT,
            page_task(self._previewed_image, model.params, long_edge, model.style, model.handling,
                      versions=tuple(Version), drawn_from=page, vector=True),
            accept=lambda _job, page=page: self.current_page is page,  # not of a preview since replaced
            label=translate("main_window", "Print layout at {long_edge} px").format(long_edge=long_edge),
        )
        if self._pending_export_path is None:
            self._say(translate("main_window", "Drawing the page as it prints, for the zoom…"), BUSY)

    def _drop_print_page(self) -> None:
        """Forget the preview's page at print size, and stop drawing it: the preview is about to change."""
        self._print_page = None
        self.jobs.drop(PRINT_LAYOUT)

    # Each of these is the export's, if it waits for the page; else the zoom's alone, telling nothing over an export
    # with other settings that may be under way.
    def _on_print_page_ready(self, drawn: GeneratedPage) -> None:
        self._print_page = drawn
        self.results.attach_print_page(self._result_key(self.document.result_settings()), self.current_page, drawn)
        self.preview.show_detail({version: drawn.image(version) for version in Version})
        self._refresh_compare()
        if self._pending_export_drawn:
            self._on_export_ready(drawn)
        elif self._pending_export_path is None:
            self._say(self._ready_message, DONE)

    def _on_print_page_failed(self, message: str) -> None:
        if self._pending_export_drawn:
            self._on_worker_failed(message)
        elif self._pending_export_path is None:
            self._say(message, FAILED)

    def _on_print_page_cancelled(self) -> None:
        if self._pending_export_drawn:
            self._on_worker_cancelled()
        elif self._pending_export_path is None:
            self._say(self._ready_message, DONE)

    def closeEvent(self, event) -> None:
        if not self._settle_unsaved():
            event.ignore()
            return
        self._recovery_timer.stop()
        if self.recovery is not None:
            self.recovery.close()  # a clean exit: nothing to recover
        self.save_layout()
        # Stop what is still running, without waiting for it: the threads outlive the window, and the application
        # waits for them, bounded, when it quits (see ``app.jobs.wait_for_all``).
        self.jobs.shutdown()
        remove_log_handler(self._log_handler)
        super().closeEvent(event)


class _Watcher(QObject):
    """Calls ``changed`` whenever a widget it watches is turned on or off, shown or hidden."""

    EVENTS = (QEvent.EnabledChange, QEvent.ShowToParent, QEvent.HideToParent)

    def __init__(self, changed, parent: QObject | None = None):
        super().__init__(parent)
        self._changed = changed

    def eventFilter(self, watched, event) -> bool:
        if event.type() in self.EVENTS:
            self._changed()
        return False


def about_text() -> str:
    """The About box: the version, what the app is, and the licenses of what it bundles."""
    return (
        translate("main_window", "<h3>Tessellatum {__version__}</h3><p>Turns a picture into a paint-by-numbers "
                                 "page: regions to paint, numbered, with a legend of their colors.</p><p>Apache "
                                 "License 2.0.</p><p>It bundles the Inter typeface (SIL Open Font License 1.1), "
                                 "the Lucide icons (ISC license), Qt through PySide6 (LGPL 3), and its detection "
                                 "models (MIT or Apache 2.0); their license texts are in its <i>resources</i> "
                                 "folder.</p>").format(__version__=__version__)
    )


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


def _warm_up_pipeline() -> None:
    try:
        pipeline.warm_up()
    except RuntimeError as exc:
        if "after shutdown" not in str(exc):  # the app quit while it ran: nothing to tell
            log.warning("warming up the pipeline failed", exc_info=True)
    except Exception:  # noqa: BLE001 - best effort; a real failure resurfaces on Generate
        log.warning("warming up the pipeline failed", exc_info=True)


def _keep_bytes(source) -> None:
    """Give a picture that came from no file (pasted, say) bytes to keep in a project: a PNG, lossless."""
    if source.data is None:
        out = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(source.image[:, :, ::-1])).save(out, "PNG")
        source.data = out.getvalue()
        source.name = f"{Path(source.name or 'picture').stem}.png"


def _bgr_to_pixmap(image_bgr: np.ndarray) -> QPixmap:
    rgb = image_bgr[:, :, ::-1].copy()
    h, w, _ = rgb.shape
    qimage = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimage)
