"""Top-level application window: the workspace around the canvas.

From the top: the menu bar; the global toolbar (Open, Generate/Cancel, Export, the panel toggles); then the activity
bar, the settings sidebar (``ControlsPanel``), the canvas with its own toolbar (the version shown, the zoom), and the
inspector (the page's colors), side by side in a splitter; the status bar. The sidebar and the inspector can be
resized, folded away (View menu, or the toolbar), or all hidden at once in focus mode; on a narrow window the inspector
and then the sidebar fold away by themselves. The arrangement is kept between runs (see ``workspace.LayoutStore``).
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QT_TRANSLATE_NOOP, QEvent, QObject, QRectF, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QImage, QPalette, QPixmap
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QMainWindow, QMenu, QMessageBox, QStackedWidget, QSizePolicy, QSplitter,
    QToolBar, QToolButton, QVBoxLayout, QWidget,
)
from shiboken6 import isValid

from tessellatum import __version__
from tessellatum.app import errors
from tessellatum.app.document import Document
from tessellatum.app.history import History
from tessellatum.app.jobs import (
    INSPECTION, JobManager,
)
from tessellatum.app.recovery import RecoveryStore
from tessellatum.app.results import ResultCache
from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core import difficulty, measures, mixing, page_facts, pipeline
from tessellatum.core.legend import LegendFacts, render_legend
from tessellatum.core.painting import Version
from tessellatum.core.pipeline import MOSAIC, GeneratedPage
from tessellatum.core.strokes import ERASE
from tessellatum.gui.brush_island import BrushIsland
from tessellatum.gui.regions_island import RegionsIsland
from tessellatum.core.print_size import MM_PER_INCH, print_scale
from tessellatum.gui import accessibility, freshness, preferences, shortcuts, theme, vision
from tessellatum.core import settings as registry
from tessellatum.gui.actions import (
    ACTIVITY_ACTIONS, ANALYSIS, COMPARE_ACTIONS, COMPARE_MENU, COMPARE_WITH_ACTIONS, GUIDE_ACTIONS,
    THEME_ACTIONS, VERSION_ACTIONS, VISION_ACTIONS, ZOOM_ACTIONS, Actions,
)
from tessellatum.gui.actions import FILE as FILE_MENU
from tessellatum.gui.welcome import WelcomePage
from tessellatum.app.presets import PresetStore
from tessellatum.gui.controls_panel import ControlsPanel
from tessellatum.core import framing as framings
from tessellatum.gui.frame_dialog import FrameDialog
from tessellatum.gui.export_dialog import ExportDialog
from tessellatum.gui.brush_controller import BRUSH_STEP, MAX_BRUSH_RADIUS, MIN_BRUSH_RADIUS, BrushController
from tessellatum.gui.edit_controller import EditController
from tessellatum.gui.export_controller import NOT_MIXED, ExportController
from tessellatum.gui.file_controller import DISCARD_CHANGES, KEEP_WORKING, SAVE_CHANGES, FileController
from tessellatum.gui.page_controller import PageController
from tessellatum.gui.overlays import REGION_ALPHA, highlight_image
from tessellatum.gui.notifications import (
    ERROR, INFO, DiagnosticsPanel, NotificationBar, install_log_handler, remove_log_handler,
)
from tessellatum.gui.preview_widget import (
    ANNOTATION, COMPARE_OFF, ORIGINAL, PREVIOUS, SIDE_BY_SIDE, SPLIT_HORIZONTAL, SPLIT_VERTICAL, PreviewWidget,
    SideBySide, VersionBar, ZoomBar, view_name,
)
from tessellatum.gui.status import FAILED, IDLE, StatusBar
from tessellatum.gui import analysis
from tessellatum.gui.theme import icons
from tessellatum.gui.theme.tokens import COLORS, LIGHT
from tessellatum.gui.palette_inspector import PaletteInspector
from tessellatum.gui.region_inspector import RegionInspector, region_info
from tessellatum.gui.region_edits import RegionEdits
from tessellatum.gui.workspace import ActivityBar, LayoutStore
from tessellatum.gui.i18n import translate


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

log = logging.getLogger(__name__)


FOCUS_HINT = QT_TRANSLATE_NOOP("main_window", "Focus mode: the panels are hidden. Press Esc, or Exit Focus Mode "
                                              "above the page, to bring them back.")


class MainWindow(QMainWindow):
    def __init__(self, store: QSettings | None = None, presets: PresetStore | None = None,
                 recovery: RecoveryStore | None = None):
        """``store``, if given, is where the panel keeps its settings between runs (see ``ControlsPanel``);
        ``recovery``, where unsaved work is kept to be recovered after a crash (see ``app.recovery``)."""
        super().__init__()
        self.recovery = recovery
        # Opening, saving and closing the document, recovery and the recent lists (see ``file_controller``).
        self.files = FileController(self)
        # Making pages, what the jobs come to, the page shown and its freshness (see ``page_controller``).
        self.pages = PageController(self)
        self._recovery_timer = QTimer(self)
        self._recovery_timer.timeout.connect(self.files.keep_for_recovery)
        self.setWindowTitle(translate("main_window", "Tessellatum"))

        self._layout = LayoutStore(store)
        self._store = store  # the preferences read it too (see ``_build_commands``), and the recent projects
        self.controls = ControlsPanel(store=store, presets=presets)  # the settings sidebar: its pages scroll on a short window
        # The export, and the preview's page laid out to print (see ``export_controller``).
        self.exporter = ExportController(self)
        # The detail brush and Keep and Blank (see ``brush_controller``): the window lays out their button and island.
        self.brushes = BrushController(self)
        # The region tools and the palette's edits (see ``edit_controller``); the window lays out their menus.
        self.edits = EditController(self)
        # The export's options, kept by the panel, shown in the export dialog beside what they will write.
        self.export_dialog = ExportDialog(self.controls.export_options, self)
        self.controls.resolution_readout.hide()  # the dialog's summary says it, and more
        self.export_dialog.export_requested.connect(self.exporter.export_page)
        self.controls.export_options_changed.connect(
            lambda: self.export_dialog.isVisible() and self.exporter.show_export_state()  # only while it is shown
        )
        self._build_canvas()

        self._build_panels()

        self._original_kept: tuple | None = None  # the picture, the long edge and its Original view (_original_view)

        self.controls.legend_detail_changed.connect(self._show_legend)
        self.controls.paints_changed.connect(self._show_legend)
        self.version_bar.version_changed.connect(self.preview.show_version)
        self.version_bar.version_changed.connect(self._on_view_changed)
        # Two views side by side move together: each follows the other's zoom and place.
        self.preview.view_moved.connect(lambda: self._sync_views(self.preview, self.compare_view))
        self.compare_view.view_moved.connect(lambda: self._sync_views(self.compare_view, self.preview))
        self.canvas_views.resized.connect(lambda: self._sync_views(self.preview, self.compare_view))
        self.compare_view.detail_wanted.connect(self.exporter.draw_print_page)
        self.preview.detail_wanted.connect(self.exporter.draw_print_page)

        # The document: the picture, its settings and the page made of them. The panel writes its edits into it.
        self.document = Document(self.controls.snapshot(), self)
        self.controls.settings_changed.connect(self.document.set_settings)
        # Undo and redo (see ``app.history``): each change to the settings or the picture, its states kept whole. The
        # edits made in one go (a preset, a reset) are one change; a slider dragged is one from press to release.
        self.history = History(self._restore_settings, self.pages.restore_source, self)
        self._recorded = self.controls.snapshot()  # the settings as the history last saw them
        self._record_scheduled = False
        self._restoring = False
        self._moving = False  # an undo or redo under way: what the cache protects waits for its end
        self.controls.settings_changed.connect(self._on_settings_edited)
        self.controls.settings_changed.connect(self.pages.settings_changed)
        self.controls.edit_started.connect(self.history.begin_merge)
        # After the drag's last edit is recorded, which waits for the event loop too.
        self.controls.edit_finished.connect(lambda: QTimer.singleShot(0, self.history.end_merge))

        # The pages made, kept so that undo, redo and a setting put back show theirs at once (see ``app.results``);
        # its budget is the preferences' (see _apply_preference).
        self.results = ResultCache()
        # Everything slow runs as a job (see ``app.jobs``): one of each kind at a time, its result delivered only if
        # still wanted.
        self.jobs = JobManager(self.document, self)
        self.pages.wire_jobs()  # what each job comes to (see ``page_controller``)
        # Each job, and the app's own warnings and errors, in the diagnostics; the status bar counts them.
        self.diagnostics.watch(self.jobs)
        self._log_handler = install_log_handler(self.diagnostics)
        self.diagnostics.counts_changed.connect(self.status.set_counts)
        self.diagnostics.close_requested.connect(lambda: self.set_diagnostics_visible(False))
        self.status.diagnostics_requested.connect(lambda: self.set_diagnostics_visible(True))
        self.preview.zoom_changed.connect(self.status.set_zoom)

        self._build_commands()

        self.resize(1280, 840)
        self._connect_document()
        self._restore_layout()

        # Get one-time costs (loading/compiling the compiled kernels, first
        # OpenCV/Pillow calls) out of the way while the user picks an image,
        # so the first preview is as fast as later ones.
        threading.Thread(target=_warm_up_pipeline, name="pipeline-warm-up", daemon=True).start()

    def _connect_document(self) -> None:
        """The document's and the history's changes, and the inspectors' picks, to what shows them."""
        self.document.result_changed.connect(self._inspect_page)
        self.document.result_changed.connect(self.pages.analyze_page)
        self.analysis.region_activated.connect(lambda region: self.select_region(region, center=True))
        self.analysis.overlays_changed.connect(self.pages.show_analysis_overlays)
        self.analysis.issue_chosen.connect(lambda _regions: self.pages.show_issue_highlight())
        self.inspector.color_selected.connect(self._on_color_selected)
        self.inspector.regions_requested.connect(self.list_regions)
        self.region_inspector.region_chosen.connect(lambda region: self.select_region(region, center=True))
        self.region_inspector.back.connect(self.inspector.list.setFocus)
        # The region picked, recolored or merged from the keyboard (Edit > Regions): menus opened over it.
        self.recolor_menu = QMenu(self)
        self.merge_menu = QMenu(self)
        self.edits.wire_region_menus()
        self.region_edits.back.connect(self.inspector.list.setFocus)
        self.controls.settings_changed.connect(lambda _settings: self.edits.show_edits())
        self.controls.settings_changed.connect(lambda _settings: self.edits.drop_stale_pending())
        for view in (self.preview, self.compare_view):
            view.clicked.connect(self.pick_at)
        self.inspector.isolate_changed.connect(lambda _isolated: self._show_color_highlight())
        self.document.result_changed.connect(self._show_page_status)
        self.document.result_changed.connect(self.pages.show_freshness)
        self.document.source_changed.connect(self.pages.source_changed)
        self.document.source_identified.connect(self.pages.source_identified)
        # The window's title: the project's name (or the picture's), and whether it has unsaved changes.
        self.document.source_changed.connect(self.files.show_title)
        self.document.source_changed.connect(self._show_canvas)
        self.document.source_changed.connect(self._sync_commands)  # Save and Close need a picture
        self.document.project_changed.connect(self.files.show_title)
        self.history.changed.connect(self.files.show_title)
        # The page shown and the ones undo and redo go to next are kept whatever the cache's budget.
        self.document.result_changed.connect(self.pages.protect_results)
        self.history.changed.connect(self.pages.protect_results)

    def _build_canvas(self) -> None:
        """The canvas: the page's two views, the bars above and under them (views, comparison, freshness, tools,
        zoom), the notifications over it, and the welcome page in its place while no picture is open."""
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
        self._build_tools_bar()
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

    def _build_tools_bar(self) -> None:
        """The tools that change the page, on a bar of their own under the views, each an icon and its name, and room
        for more: Frame Picture (its dialog: the window's command, see ``frame_picture``), the detail brush and the
        region tools. The brush and the region tools are modes, one at a time, pressed while on; their own tools
        float over the canvas, just under this bar, while they are (``gui.brush_island``, ``gui.regions_island``)."""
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

    def _build_panels(self) -> None:
        """Around the canvas: the inspector and its sections, the activity bar, the splitter that holds the panel,
        the canvas and the inspector, the diagnostics under them, and the status bar."""
        self.inspector = PaletteInspector()
        self.analysis = analysis.AnalysisPanel()
        self.controls.add_page(ANALYSIS, self.analysis)
        self.region_inspector = RegionInspector()
        self.inspector.add_section(self.region_inspector)
        self.region_edits = RegionEdits()
        self.inspector.add_section(self.region_edits)
        self._region: int | None = None  # the region picked on the canvas, by its id in the page's region map
        self._stats: tuple[object, measures.RegionStats] | None = None  # (page, its regions' areas and boxes)
        self._facts_basis: tuple[object, page_facts.PageBasis] | None = None  # (page, what its facts come from)
        self._legend_facts_shown: LegendFacts | None = None  # the facts the preview's legend was last drawn with
        self._picking_color = False
        self.activity_bar = ActivityBar()
        self.splitter = QSplitter()
        self.splitter.setObjectName("workspaceSplitter")
        self.splitter.setChildrenCollapsible(False)  # folded away with the View menu, never squeezed to nothing
        for widget in (self.controls, self._canvas_pane, self.inspector):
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
        self.recent_menu.aboutToShow.connect(self.files.show_recent)
        c, commands = self.controls, self.commands
        for command_id, method, button in (
            ("open", self.files.open_image, c.open_button),
            ("generate", self.pages.generate_preview, c.generate_button),
            ("export", self.exporter.open_export_dialog, c.export_button),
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
        commands["cancel"].triggered.connect(self.pages.abort_generation)
        c.abort_button.setToolTip(commands["cancel"].toolTip())
        commands["reset"].triggered.connect(c.request_reset)
        c.confirm_reset = self._confirm_reset
        commands["undo"].triggered.connect(self.undo)
        commands["find"].triggered.connect(self.find_setting)
        commands["redo"].triggered.connect(self.redo)
        self.history.changed.connect(self.pages._show_history)
        self.pages._show_history()
        commands["quit"].triggered.connect(self.close)
        commands["save"].triggered.connect(self.files.save_project)
        commands["save_as"].triggered.connect(self.files.save_project_as)
        commands["close"].triggered.connect(self.files.close_document)
        commands["paste"].triggered.connect(self.files.paste)
        self.welcome.open_picture_requested.connect(self.files.open_picture_dialog)
        self.welcome.open_project_requested.connect(self.files.open_project_dialog)
        self.welcome.open_requested.connect(self.files.open_path)
        self.welcome.example_requested.connect(self.files.open_example)
        self.welcome.remove_requested.connect(self.files.forget_recent)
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
        # The detail brush (see ``core.strokes``): its island over the canvas, and its commands.
        self.brush_island = BrushIsland(commands, MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS, self._canvas_pane)
        self.brush_island.hide()
        self.brush_island.follow(self.canvas_stack)
        self.brushes.wire(commands)
        # The color picked in the palette, changed or merged on every region that has it (Edit > Colors).
        self.change_color_menu = QMenu(translate("main_window", "Change Color"), self)
        self.merge_color_menu = QMenu(translate("main_window", "Merge Color Into"), self)
        self.inspector.menu_actions = (commands["use_colors_as_paints"], self.change_color_menu,
                                       self.merge_color_menu)
        commands["recolor_tool"].setIconText(translate("main_window", "Recolor"))  # its button's, on the island
        commands["merge_tool"].setIconText(translate("main_window", "Merge"))
        commands["erase_edits"].setIconText(translate("main_window", "Eraser"))
        commands["show_edits"].setIconText(translate("main_window", "Show Edits"))
        commands["show_edits"].setChecked(True)  # while the region tools are on
        commands["split_region"].setIconText(translate("main_window", "Split"))
        self.region_inspector.fix_button.setDefaultAction(commands["merge_into_neighbor"])
        # The region tools (see ``edit_controller``): their island over the canvas, and the edits' commands.
        self.regions_island = RegionsIsland(commands, self._canvas_pane)
        self.regions_island.hide()
        self.regions_island.follow(self.canvas_stack)
        self.edits.wire(commands)
        self.controls.settings_changed.connect(lambda _settings: self.pages.show_facts())
        # Background: Leave blank's model, held only while it is chosen; and why a page couldn't leave its background
        # blank, told once a picture (see ``_tell_notice``).
        self.controls.settings_changed.connect(lambda _settings: self.pages.let_go_of_the_cutout())
        commands["detail_areas"].toggled.connect(lambda _shown: self.brushes.show_detail_areas())
        for view in (self.preview, self.compare_view):
            view.level_text = self.brushes.detail_level_text
            view.stroke_painted.connect(self.brushes.stroke_painted)
            view.brush_step.connect(lambda step: self.brushes.resize_brush(BRUSH_STEP ** step))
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
        if self.brushes.wired:  # not while the window is built
            self.brushes.sync_commands()
        if hasattr(self, "regions_island") and isValid(self.regions_button):
            self.edits.sync_commands()  # not while the window is torn down: its buttons are deleted before it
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
        self.pages.analyze_page()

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
            self.pages.analyze_page()  # the analysis shown again: measured, if this page isn't yet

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
            self.pages.schedule_redraw()
            self.pages.show_freshness()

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
        self.status.set_page(page.num_colors_used, page.num_regions, tiles=page.model is not None and page.model.handling.edges == MOSAIC)
        self.status.set_size(page.page.size, print_scale(page.page.size, paper).printed_size_mm,
                             difficulty.sheet_name(paper))

    def show_about(self) -> None:
        QMessageBox.about(self, translate("main_window", "About Tessellatum"), about_text())

    # -- Open -----------------------------------------------------------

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
        self.exporter.drop_print_page()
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
        self.pages.generate_after_stroke()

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
        self.pages.protect_results()

    def _restore_settings(self, settings: DocumentSettings) -> None:
        self._restoring = True
        try:
            self.controls.show_settings(settings)
        finally:
            self._restoring = False
        self.controls.edit_label = None
        self._recorded = self.controls.snapshot()
        self.edits.sync_palette_commands()
        self.pages.settings_changed()
        self.pages.regenerate_if_made()
        self.brushes.sync_commands()
        self.brushes.show_detail_areas()

    # -- Whether the preview is the page the settings make (see ``gui.freshness``) ------------

    # -- Pages kept (see ``app.results``) ------------------------------------------

    # -- Projects (see ``app.project``) ---------------------------------------------------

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

    # -- Recovery (see ``app.recovery``) -------------------------------------------------------------

    def _run_recovery_dialog(self, dialog) -> bool:
        return dialog.exec() == dialog.DialogCode.Accepted

    # -- Recent projects and pictures ------------------------------------------------------

    # -- The welcome page, drag and drop, paste ----------------------------------------------------
    def _show_canvas(self) -> None:
        """The welcome page while no picture is open, else the page."""
        welcome = self.current_image_bgr is None
        self.canvas_stack.setCurrentWidget(self.welcome if welcome else self.canvas_views)
        self.canvas_footer.setVisible(not welcome)
        self.tools_bar.setVisible(not welcome)
        if welcome:
            self.files.show_welcome_recent()

    def _show_tool_icons(self, _scheme: str | None = None) -> None:
        """The tools bar's icons in the theme's colors (Frame's is its command's)."""
        if not isValid(self.brush_button):
            return
        manager = theme.current()
        colors = manager.colors() if manager is not None else COLORS[LIGHT]
        self.brush_button.setIcon(icons.icon("brush", colors))
        self.regions_button.setIcon(icons.icon("regions", colors))

    def dragEnterEvent(self, event) -> None:
        if self.files.handed_over(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        self.dragEnterEvent(event)

    def dropEvent(self, event) -> None:
        handed = self.files.handed_over(event.mimeData())
        if handed is None:
            event.ignore()
            return
        event.acceptProposedAction()
        # After the drop has returned to the system: a project may ask about unsaved work in a dialog.
        QTimer.singleShot(0, lambda: self.files.take(handed))

    # -- Preview ----------------------------------------------------------

    # -- What the jobs come to ------------------------------------------------

        # Recipes that couldn't be mixed: the legend stays without them (the job's details are logged). Nor could the
        # palette's coverage be: its colors stay listed without it, and the region inspector measures for itself.

    # -- Background: Leave blank ---------------------------------------------------------------------------------

    # -- A page made again after a change painted on the canvas (see ``brush_controller``, the region tools) ------

    # -- Inspecting the page: its colors ---------------------------------------------------------------
    def _inspect_page(self) -> None:
        """List the page shown's colors in the inspector, and measure how much of it each paints, in the background."""
        page = self.current_page
        kept = self._kept_region(page)
        self._region, self._stats, self._facts_basis = None, None, None
        self.inspector.show_page(page)
        self.pages.show_facts()
        self.region_inspector.show_regions(None, [])
        self.region_inspector.show_region(None)
        self._show_color_highlight()
        self._show_region_highlight()
        self.edits.show_hint()
        if hasattr(self, "regions_island"):  # not while the window is made
            if self.edits.painting() is None:
                self.edits.show_painting()
            self.edits.show_paint()
            if page is None or page.model is None or tuple(page.model.handling.edits) == self.edits.page_edits():
                self.edits.clear_pending()
            self.edits.show_edit_marks()
            self.commands["without_edits"].setChecked(False)  # a new page: with its edits, as made
            self.commands["without_edits"].setEnabled(self.edits.without_edits_key() is not None)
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
        if self.edits.repick is not None and tuple(model.handling.edits) == self.edits.page_edits():
            # The page an edit asked for: its region picked again, wherever its id is now.
            kept = self.edits.region_at_point(self.edits.repick)
            self.edits.repick = None
        if kept is not None:
            self.select_region(kept)
        self.edits.show_edits()
        self.edits.tell_missed_edits(page)

    def _kept_region(self, page) -> int | None:
        """The region picked, if ``page`` (the new page) has the same regions as the page it was picked on: else a
        region of that id is another region, and the pick is dropped."""
        old = self._stats[0] if self._stats is not None else self._region_page
        if self._region is None or page is None or page.model is None or old is None or old.model is None:
            return None
        same = old is page or np.array_equal(old.model.region_id_map, page.model.region_id_map)
        return self._region if same else None

    # -- Editing the page's regions (see ``core.edits``) -------------------------------------------------------

    # -- The legend's colors (palette-tools) -------------------------------------------------------------------

    # -- The region tools (``gui.regions_island``) ------------------------------------------------------

    def _page_px_per_mm(self) -> float | None:
        """The pixels of the page's region map to a millimeter on paper: what its measures are counted in."""
        page = self.current_page
        if page is None or page.drawing is None or page.model is None:
            return None
        height, width = page.model.region_id_map.shape
        return print_scale((width, height), page.drawing.style.paper_format).px_per_mm

    # -- The page facts ---------------------------------------------------------------------------------------

    # -- The analysis -----------------------------------------------------------------------------------------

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
            self.edits.sync_commands()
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
        self.edits.sync_commands()
        self.edits.show_region_fix()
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
        if (self.edits.region_tool() == "recolor_tool" and index is not None and page is not None
                and index < len(page.palette_rgb)):
            self.edits.set_paint(page.palette_rgb[index])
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
            self.pages.show_analysis_overlays()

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
        key, recipes = self.exporter.recipes(page)
        if recipes is NOT_MIXED:
            recipes = None
            self.exporter.mix_recipes(key)
        facts = self.exporter.legend_facts(page)
        if page is self.current_page:
            self._legend_facts_shown = facts
        legend = render_legend(
            palette_bgr, round(page.page.width * legend_scale), page_px_per_mm * legend_scale,
            self.controls.get_legend_detail(), names=page.color_names or None, recipes=recipes,
            mixes=page.mixes or None, facts=facts,
        )
        return legend, legend_scale

    def _show_legend(self, _detail: str = "") -> None:
        """Show the page's legend as the panel now asks for it: the page itself is the same."""
        if self.current_page is not None and self.current_page.drawing is not None:
            self.preview.set_legend(*self._preview_legend(self.current_page))
            self._refresh_compare()

    def _on_worker_failed(self, message: str) -> None:
        self.controls.set_busy(False)
        self.exporter.clear_pending()
        self._say(translate("main_window", "Generation failed."), FAILED)
        self.notify(ERROR, message, [self._details()])
        self.pages.show_freshness()

    def _confirm_reset(self) -> bool:
        answer = QMessageBox.question(
            self, translate("main_window", "Reset All Settings"),
            translate("main_window", "Put every setting back to its default, and the difficulty to Medium? The paints "
                                     "listed are kept, and "
                                     "Edit > Undo takes it back."),
            QMessageBox.Reset | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        return answer == QMessageBox.Reset

    # -- What the export and the files ask (see ``export_controller``, ``file_controller``) -----
    def ask_open_path(self, caption: str, start: str, file_filter: str) -> str:
        """A file to open, asked for in the open dialog from ``start``; empty if none was chosen."""
        path, _ = QFileDialog.getOpenFileName(self, caption, start, file_filter)
        return path

    def ask_save_path(self, caption: str, start: str, file_filter: str) -> str:
        """A file to save to, asked for in the save dialog from ``start``; empty if none was chosen."""
        path, _ = QFileDialog.getSaveFileName(self, caption, start, file_filter)
        return path

    def ask_export_path(self, start: str, file_filter: str) -> str:
        """The file to export to, asked for in the save dialog from ``start``; empty if none was chosen."""
        path, _ = QFileDialog.getSaveFileName(self, translate("main_window", "Export Coloring Page"), start, file_filter)
        return path

    def confirm_replace(self, paths: list[Path]) -> bool:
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

    def closeEvent(self, event) -> None:
        if not self.files.settle_unsaved():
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


def _warm_up_pipeline() -> None:
    try:
        pipeline.warm_up()
    except RuntimeError as exc:
        if "after shutdown" not in str(exc):  # the app quit while it ran: nothing to tell
            log.warning("warming up the pipeline failed", exc_info=True)
    except Exception:  # noqa: BLE001 - best effort; a real failure resurfaces on Generate
        log.warning("warming up the pipeline failed", exc_info=True)


def _bgr_to_pixmap(image_bgr: np.ndarray) -> QPixmap:
    rgb = image_bgr[:, :, ::-1].copy()
    h, w, _ = rgb.shape
    qimage = QImage(rgb.tobytes(), w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimage)
