"""The settings sidebar: one page per category of the registry (Source, Generation, Colors, Document), each in its
own scroll area, over a footer with the primary action (Generate), the progress, and Export.

Each page is laid out by the registry's sections (``PAGE_SECTIONS``): every setting sits in its entry's category and
section, the choices of a section before its sliders. A section of advanced settings only starts folded.

Each setting the app offers (see ``core.settings``) gets a field (``gui.fields.SettingField``), built from its
entry there: a slider and the exact value, its range, its step, its unit and its tooltip; the choices of two to four
options (the paper, the medium, the colors' source, the tone) a segmented control. The difficulty presets fill in the
difficulty's settings, and moving any of those picks Custom, until they are all the preset's again; the tones fill in
the ink's three grays alike. A field changed from its preset (or tone, or default) is marked, and can be put back
alone; Reset puts every setting back to its default.
"""

from __future__ import annotations

import json
from PySide6.QtCore import QT_TRANSLATE_NOOP, QEvent, QLocale, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from tessellatum.app.snapshot import (  # noqa: F401 - the panel's names for them, kept for its callers
    COLORS_FROM,
    CUSTOM,
    CUSTOM_TONE,
    DEFAULT_DPI,
    DEFAULT_PAPER,
    DPI,
    MY_PAINTS,
    PALETTE,
    PDF,
    PICTURE_COLORS,
    PIXELS,
    PNG,
    SVG,
    DocumentSettings,
    ExportOptions,
)
from tessellatum.core import difficulty, export, looks, settings, swatches, tiling
from tessellatum.core.framing import IDENTITY as NO_FRAMING
from tessellatum.core.legend import DEFAULT_LEGEND_DETAIL, LEGEND_DETAILS, NAME, NAME_HEX_RGB, NAME_RECIPE, NUMBER_ONLY
from tessellatum.core.paints import distinct, paints_text, parse_paints
from tessellatum.core.color_names import hex_code
from tessellatum.core.painting import Version
from tessellatum.core.pipeline import (
    AS_IS, BACKGROUNDS, EDGES, GLASS, MAKES, PAINT, PUNCH, SMOOTH, Handling, piece_params,
)
from tessellatum.core.print_size import CUSTOM as CUSTOM_PAPER
from tessellatum.core.print_size import MM_PER_INCH, PAPERS, PaperFormat, custom_paper, print_scale
from tessellatum.core.render import DEFAULT_TONE, TONE_FIELDS, TONES, PageStyle
from tessellatum.app.presets import PresetStore
from tessellatum.gui import accessibility, fields
from tessellatum.gui.search import SettingsSearch
from tessellatum.gui.fields import (  # noqa: F401 - the panel's names for them, kept for its callers
    LOG_SLIDER_STEPS,
    MIN_SLIDER_WIDTH,
    ChoiceCombo,
    Reflow,
    SegmentedControl,
    SettingField,
    same_value,
    slider_position,
    slider_steps,
    slider_value,
)
from tessellatum.core.settings import (  # noqa: F401 - the registry's strings, by the panel's names for them
    COLORS_FROM_TOOLTIP,
    CUSTOM_TONE_TOOLTIP,
    CUSTOM_TOOLTIP,
    LEGEND_TOOLTIP,
    LEGEND_TOOLTIPS,
    MEDIUM_TOOLTIP,
    MEDIUM_TOOLTIPS,
    BACKGROUND_TOOLTIP,
    BACKGROUND_TOOLTIPS,
    MIX_TOOLTIP,
    PAPER_TOOLTIP,
    TONE_TOOLTIPS,
    Setting,
)
from tessellatum.gui.paints_dialog import swatch_icon
from tessellatum.gui.i18n import term, translate

# The picture on the Source page: no wider than this (the canvas's Original view, I1, shows it whole).
THUMBNAIL_SIZE = 160

# The sections of each page, in order: the registry's sections of that category (``Setting.section``,
# ``Choice.section``), and the two the panel adds, the picture itself and the export's options (W5 moves those to the
# export dialog).
PICTURE = QT_TRANSLATE_NOOP("settings", "Picture")  # shown through ``term``, as the registry's sections
SUBSECTION_INDENT = 12  # how much further in a subsection's settings start (the form's left margin)
FLASH_MS = 1500  # how long a setting found stays outlined
PAGE_SECTIONS = {
    settings.SOURCE: (PICTURE, "Picture handling"),
    settings.GENERATION: ("Make", "Glass pieces", "Needle", "Difficulty", "Detail", "Shape", "Faces and subject"),
    settings.COLORS: ("Medium", "Look", "Source of colors", "Palette", "Mixing"),
    settings.DOCUMENT: ("Page", "Lines and numbers", "Tone", "Legend"),
}
# Each page's advanced settings, by their registry sections, under one Advanced group folded at the foot of the page:
# three levels of detail on every page (its intent on top, the precise settings shown, the advanced ones a click
# away), rather than one switch for the whole app.
ADVANCED = QT_TRANSLATE_NOOP("settings", "Advanced")
ADVANCED_PREFIX = "Advanced · "
ADVANCED_SECTIONS = {
    settings.GENERATION: (
        "Faces and subject", "Line art", "Text", "Advanced · Edges", "Advanced · Corners", "Advanced · Resolution",
    ),
    settings.COLORS: ("Mixing",),
    settings.DOCUMENT: ("Tone", "Advanced · Lines", "Advanced · Numbers", "Advanced · Page facts"),
}


def default_paper(locale: QLocale | None = None) -> str:
    """The paper a first run starts on: Letter where the system measures in US units (``locale``, by default the
    system's), A4 elsewhere. A paper chosen and kept always wins over it; the core's own default stays A4."""
    system = (locale or QLocale()).measurementSystem()
    return "Letter" if system == QLocale.MeasurementSystem.ImperialUSSystem else DEFAULT_PAPER


def advanced_key(category: str) -> str:
    """The Advanced group of ``category``'s page, as ``ControlsPanel.sections`` names it."""
    return f"{category} · {ADVANCED}"


def advanced_subsection_key(category: str, section: str) -> str:
    """A subsection of the Advanced group of ``category``'s page (``section``, a registry section), as
    ``ControlsPanel.sections`` names it: "Generation · Advanced · Edges"."""
    return f"{advanced_key(category)} · {section.replace(ADVANCED_PREFIX, '')}"

SVG_TOOLTIP = QT_TRANSLATE_NOOP(
    "controls_panel",
    "The page as vector art for Inkscape, a browser or a cutting machine's software, at its printed size, its "
    "legend under it. Its regions are in it as shapes, hidden, grouped by color: shown, they can be colored in on a "
    "screen, or cut."
)
PALETTE_TOOLTIP = QT_TRANSLATE_NOOP(
    "controls_panel",
    "The legend's colors as a palette file, for coloring the page in a painting app with exactly its colors, each "
    "named by its number and its name on the legend (\"7 dusty rose\"). Procreate: a .swatches file of 30 colors at "
    "most, so a larger legend is saved as several (\"1-30\", \"31-60\"). Adobe Swatch Exchange (.ase): Photoshop, "
    "Illustrator, Affinity, Procreate and others. GIMP palette (.gpl): GIMP, Krita, Inkscape and others."
)
SCREEN_HINT = QT_TRANSLATE_NOOP("controls_panel", "Coloring on a screen: export the Palette to load the legend's "
                                                 "colors into your painting app.")


# The PNG's resolution (T3c): in dots per inch on its paper, or in pixels along its long edge.
DPI_PRESETS = (150, 300, 600)
# DEFAULT_DPI, 600 dpi: the benchmark's slowest A4 export, the complex cartoon at Realistic, lays its preview out in
# 7.2 s and draws it at 600 dpi in 3.1 s more, at 1.1 GB, within the 15 s and 2 GB a default may take (D-012).
MIN_DPI = 72
MIN_PIXELS = 500
PRINT_ON_TOOLTIP = QT_TRANSLATE_NOOP(
    "controls_panel",
    "Its paper: the PDF prints the page on the paper it is made for. A4, Letter, A3 or Tabloid: a page larger than the "
    "printer takes is printed over several sheets of it, at its own size, to tape together: each sheet named and its "
    "neighbors named in its margins, a map of how they join first, and on each sheet a bar to check it printed at its "
    "size. A number cut by a sheet's edge prints whole on both sheets."
)
OVERLAP_TOOLTIP = QT_TRANSLATE_NOOP(
    "controls_panel",
    "How much of the page two neighboring sheets both print: one sheet is laid over the other there, the page lined "
    "up across it, between the marks in the margins. Printers leave a margin of their own; 10 mm leaves room."
)
RESOLUTION_TOOLTIP = QT_TRANSLATE_NOOP(
    "controls_panel",
    "How finely the PNG is drawn: in dots per inch on its paper, or in pixels along its long edge, the other worked "
    "out from the paper and the picture's shape. 300 dpi prints as sharp as a photo print; 600 is sharper still, for "
    "small numbers and for coloring zoomed in on a screen. A PNG is at most 16,384 px along a side: as much as "
    "Procreate's canvases take, which hold 33 to 134 megapixels by iPad. The PDF is vector art, sharp at any size: "
    "an app that turns it into pixels picks its own resolution."
)


# Where the panel keeps its settings between runs (see ``ControlsPanel``): the preset, the tone, each setting by name,
# and each switch.
# The document's settings are kept under their registry keys (``Setting.key``, ``Choice.key``); the export's options,
# which are no document setting (D-008), under keys of their own.
_PRESET_KEY = settings.choice("preset").key
_TONE_KEY = settings.choice("tone").key
_PAPER_KEY = settings.choice("paper").key
_MEDIUM_KEY = settings.choice("medium").key
_LEGEND_KEY = settings.choice("legend_detail").key
_COLORS_FROM_KEY = settings.choice("colors_from").key
_PAINTS_KEY = settings.choice("paints").key


def _paint_text(paint) -> str:
    """A look's paint as the panel names it: its name without its pigment code, a picked color by its hex code."""
    name, rgb = paint
    return name.split(" (")[0] if name else hex_code(tuple(rgb))


def _kept_look_colors(kept) -> tuple:
    """The look's colors as the settings store keeps them (JSON, [name, [r, g, b]] each), or none if they aren't."""
    try:
        found = json.loads(kept) if isinstance(kept, str) else []
        return tuple((str(name), tuple(int(c) for c in rgb)) for name, rgb in found
                     if len(rgb) == 3 and all(0 <= int(c) <= 255 for c in rgb))
    except (TypeError, ValueError):
        return ()
_MIX_KEY = settings.choice("mix_paints").key
_LEGEND_FACTS_KEY = settings.choice("legend_facts").key
_FEWEST_KEY = settings.choice("fewest_paints").key
_PALETTE_FORMAT_KEY = "export/palette"
_UNIT_KEY = "export/unit"
_DPI_KEY = "export/dpi"
_PIXELS_KEY = "export/pixels"
_TILE_KEY = "export/tile"
_OVERLAP_KEY = "export/overlap"
# The preset and the tone the fields are compared with while the difficulty or the tone is Custom: the last named.
_PRESET_BASE_KEY = "settings/preset_base"
_TONE_BASE_KEY = "settings/tone_base"


class Section(QWidget):
    """A titled part of the panel that folds away: a button with its title, and the controls under it."""

    reset_requested = Signal()

    def __init__(self, title: str, expanded: bool = True, parent: QWidget | None = None, nested: bool = False):
        """``nested``: a subsection, inside another section (the Advanced group's), its header a step quieter."""
        super().__init__(parent)
        self.title = title
        self.nested = nested
        self.toggle = QToolButton()
        self.toggle.setObjectName("subsectionHeader" if nested else "sectionHeader")  # styled by the theme
        self.toggle.setText(term(title))
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        # Shown while something in the section differs from its preset or default: it puts the section back.
        self.reset_button = QToolButton()
        self.reset_button.setObjectName("sectionReset")
        self.reset_button.setText(translate("controls_panel", "Reset"))
        self.reset_button.setAutoRaise(True)
        self.reset_button.setToolTip(translate("controls_panel", "Put the settings under {title} back to their "
                                                                 "preset or default").format(title=title))
        self.reset_button.setAccessibleName(translate("controls_panel", "Reset {title}").format(title=title))
        policy = self.reset_button.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.reset_button.setSizePolicy(policy)
        self.reset_button.hide()
        self.reset_button.clicked.connect(self.reset_requested)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(self.toggle)
        header.addStretch(1)
        header.addWidget(self.reset_button)
        self.body = QWidget()
        self.form = QFormLayout(self.body)
        self.form.setContentsMargins(12, 0, 0, 4)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(header)
        layout.addWidget(self.body)
        self.toggle.toggled.connect(self.set_expanded)
        self.toggle.setChecked(expanded)
        self.set_expanded(expanded)

    def set_expanded(self, expanded: bool) -> None:
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.body.setVisible(expanded)

    def is_expanded(self) -> bool:
        return self.toggle.isChecked()

    def show_changed(self, changed: bool) -> None:
        """Offer the reset while something under it is changed."""
        self.reset_button.setVisible(changed)


class ControlsPanel(QWidget):
    open_image_requested = Signal()
    generate_requested = Signal()
    export_requested = Signal()
    export_options_changed = Signal()
    # A slider's drag: the edits from its start to its end are one, for undo.
    edit_started = Signal()
    edit_finished = Signal()  # an export option, or what it depends on (the paper, the picture), changed
    abort_requested = Signal()
    # What the legend writes beside each swatch was changed: it applies to the page shown, which isn't made again.
    legend_detail_changed = Signal(str)
    paints_changed = Signal()  # the paints listed, which the legend's recipes are mixed from
    # Any setting changed: the settings as they are now, a ``DocumentSettings`` (see ``snapshot``). Not while the
    # panel is loading or resetting, which ends with one.
    settings_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None, store: QSettings | None = None,
                 presets: PresetStore | None = None):
        """``store``, if given, is where the panel keeps its settings between runs: read now, written on each change.
        ``presets`` holds the presets of one's own (kept in memory only, if not given)."""
        super().__init__(parent)
        self.presets = presets if presets is not None else PresetStore()
        # Asked before Reset puts every setting back (the window asks; a panel on its own doesn't): True to go ahead.
        self.confirm_reset: Callable[[], bool] | None = None
        self.setObjectName("sidebar")  # the theme's sidebar surface
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._store = store
        self._loading = False
        self._announced: DocumentSettings | None = None  # the settings last sent with settings_changed
        self.edit_label: str | None = None  # what the edit under way is called, when its changes don't say (a reset)
        self._paints: tuple = ()
        # The painter's detail strokes (``core.strokes``), painted on the canvas: the document's, as the settings are,
        # but never kept in the store, since they belong to one picture.
        self._strokes: tuple = ()
        # The painter's region edits (``core.edits``), likewise the document's and the picture's alone.
        self._edits: tuple = ()
        # How the picture is framed (``core.framing``), likewise the picture's alone.
        self._framing = NO_FRAMING
        self._build_picture()
        preset_row = self._build_presets()

        # One slider per setting, by the field's name; placed in its section by _lay_out.
        self.controls: dict[str, SettingField] = {s.name: SettingField(s) for s in settings.SETTINGS}
        self._base_preset = difficulty.DEFAULT_PRESET
        self._base_tone = DEFAULT_TONE
        colors_from_row = self._build_page_choices()
        self._build_switches()
        self._build_export_options()
        self._build_actions()

        # Each of the registry's choices, by name, and the control that edits it.
        self.choice_widgets: dict[str, QWidget] = {
            "preset": self.preset_combo, "paper": self.paper_combo, "medium": self.medium_combo,
            "colors_from": self.colors_from_combo, "paints": self.paints_button, "mix_paints": self.mix_check,
            "tone": self.tone_combo, "legend_detail": self.legend_combo, "legend_facts": self.legend_facts_check,
            "fewest_paints": self.fewest_check,
            **self._switches,
            "background": self.background_combo, "edges": self.edges_combo, "make": self.make_combo, "look": self.look_combo, "look_colors": self.look_paint_button,
            "subject_in_color": self.subject_color_check, "always_use": self.always_use_button,
        }
        self._lay_out(preset_row, colors_from_row)
        self._made_as = PAINT  # the Glass pieces and Needle sections fold until the page is made as theirs
        self.sections["Glass pieces"].toggle.setChecked(False)
        self.sections["Needle"].toggle.setChecked(False)
        self._connect()

        self._show_preset(difficulty.DEFAULT_PRESET)
        self._show_resolution()
        self._show_paints()  # the mixing settings stand aside until the colors come from the paints
        self._load()
        self._show_references()  # the markers, the sections' resets and the difficulty's description, from the start
        self._announced = self.snapshot()

    def _build_picture(self) -> None:
        """The picture's own controls: open and frame it, its thumbnail, and what it reads as."""
        self.open_button = QPushButton(translate("controls_panel", "Open Image…"))
        # Frame Picture (see ``gui.frame_dialog``): the window's command, which this button triggers.
        self.frame_button = QPushButton(translate("controls_panel", "Frame Picture…"))
        self.frame_button.setEnabled(False)
        self.thumbnail_label = QLabel(translate("controls_panel", "No picture open"))
        self.thumbnail_label.setAlignment(Qt.AlignCenter)
        self.thumbnail_label.setFixedSize(THUMBNAIL_SIZE, THUMBNAIL_SIZE * 2 // 3)
        self.thumbnail_label.setObjectName("thumbnail")
        self.picture_label = QLabel()
        self.picture_label.setProperty("role", "secondary")
        self.picture_label.setWordWrap(True)
        self.picture_print_label = QLabel()  # how large it prints, and how finely
        self.picture_print_label.setProperty("role", "secondary")
        self.picture_print_label.setWordWrap(True)
        self.picture_reading_label = QLabel()  # how the last preview read it
        self.picture_reading_label.setProperty("role", "secondary")
        self.picture_reading_label.setWordWrap(True)
        self._picture_reading: bool | None = None
        self.preset_description = QLabel()
        self.preset_description.setProperty("role", "hint")
        self.preset_description.setWordWrap(True)

    def _build_presets(self) -> Reflow:
        """The difficulty's presets, the presets' menu and Reset; returns the row they share."""
        self.preset_combo = ChoiceCombo()
        self.preset_combo.setAccessibleName(translate("controls_panel", "Difficulty"))
        self._fill_presets(difficulty.DEFAULT_PRESET)
        self.preset_combo.setToolTip(term(settings.choice("preset").tooltip))
        self.reset_button = QPushButton(translate("controls_panel", "Reset"))
        self.reset_button.setToolTip(translate("controls_panel", "Put every setting back to its default, and the "
                                                                 "difficulty to Medium. Asks first."))
        # The presets' menu: back to the preset, and presets of one's own saved, renamed and deleted.
        self.preset_menu_button = QToolButton()
        self.preset_menu_button.setObjectName("presetMenu")
        self.preset_menu_button.setText(translate("controls_panel", "Presets"))
        self.preset_menu_button.setToolTip(translate("controls_panel", "Go back to the preset, or save, rename "
                                                                       "and delete presets of your own"))
        self.preset_menu_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.preset_menu_button)
        self.revert_preset_action = menu.addAction(translate("controls_panel", "Back to Medium"))
        self.revert_preset_action.triggered.connect(self.revert_to_preset)
        menu.addSeparator()
        self.save_preset_action = menu.addAction(translate("controls_panel", "Save as Preset…"))
        self.save_preset_action.triggered.connect(lambda: self.save_preset())
        self.rename_preset_action = menu.addAction(translate("controls_panel", "Rename Preset…"))
        self.rename_preset_action.triggered.connect(lambda: self.rename_preset())
        self.delete_preset_action = menu.addAction(translate("controls_panel", "Delete Preset…"))
        self.delete_preset_action.triggered.connect(lambda: self.delete_preset())
        self.preset_menu_button.setMenu(menu)
        preset_row = Reflow()  # the buttons under the presets where they don't fit beside them
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.preset_menu_button)
        preset_row.addWidget(self.reset_button)
        return preset_row

    def _build_page_choices(self) -> Reflow:
        """The page's choices beyond the sliders: tone, legend, paper, medium, the look and where the colors come
        from; returns the row Colors from shares with Paints…."""
        self.tone_combo = SegmentedControl()
        self.tone_combo.addItems([*TONES, CUSTOM_TONE])
        for index, name in enumerate(TONES):
            self.tone_combo.setItemData(index, term(TONE_TOOLTIPS[name]), Qt.ToolTipRole)
        self.tone_combo.setItemData(len(TONES), term(CUSTOM_TONE_TOOLTIP), Qt.ToolTipRole)
        self.tone_combo.setCurrentText(DEFAULT_TONE)
        self.tone_combo.setToolTip(term(settings.choice("tone").tooltip))
        self.legend_combo = ChoiceCombo()
        self.legend_combo.addItems(list(LEGEND_DETAILS))
        for index, name in enumerate(LEGEND_DETAILS):
            self.legend_combo.setItemData(index, term(LEGEND_TOOLTIPS[name]), Qt.ToolTipRole)
        self.legend_combo.setCurrentText(DEFAULT_LEGEND_DETAIL)
        self.legend_combo.setToolTip(term(LEGEND_TOOLTIP))
        self.legend_facts_check = QCheckBox(term(settings.choice("legend_facts").label))
        self.legend_facts_check.setToolTip(term(settings.choice("legend_facts").tooltip))
        self.fewest_check = QCheckBox(term(settings.choice("fewest_paints").label))
        self.fewest_check.setToolTip(term(settings.choice("fewest_paints").tooltip))
        self.paper_combo = ChoiceCombo()
        self.paper_combo.addItems(list(settings.PAPER_CHOICES))
        for index, name in enumerate(settings.PAPER_CHOICES):
            self.paper_combo.setItemData(index, term(settings.PAPER_TOOLTIPS[name]), Qt.ToolTipRole)
        self._default_paper = default_paper()
        self.paper_combo.setCurrentText(self._default_paper)
        self.paper_combo.setToolTip(term(PAPER_TOOLTIP))
        self.medium_combo = SegmentedControl()
        self.medium_combo.addItems(list(difficulty.MEDIA))
        for index, name in enumerate(difficulty.MEDIA):
            self.medium_combo.setItemData(index, term(MEDIUM_TOOLTIPS[name]), Qt.ToolTipRole)
        self.medium_combo.setCurrentText(difficulty.DEFAULT_MEDIUM)
        self.medium_combo.setToolTip(term(MEDIUM_TOOLTIP))
        self.look_combo = SegmentedControl()
        self.look_combo.addItems(list(looks.LOOKS))
        for index, name in enumerate(looks.LOOKS):
            self.look_combo.setItemData(index, term(settings.LOOK_TOOLTIPS[name]), Qt.ToolTipRole)
        self.look_combo.setCurrentText(looks.COLORS)
        self.look_combo.setToolTip(term(settings.LOOK_TOOLTIP))
        # The colors the look is made with (One paint's paint), picked from a menu beside it.
        self._look_colors: tuple = ()
        self.look_paint_button = QPushButton()  # One paint's paint, Duotone's shadows
        self.look_paint_button.setAccessibleName(translate("controls_panel", "The paint the page is made with"))
        self.look_paint_button.setToolTip(term(settings.choice("look_colors").tooltip))
        self.look_second_button = QPushButton()  # Duotone's lights
        self.look_second_button.setAccessibleName(translate("controls_panel", "The lights' color"))
        self.look_row = Reflow()
        self.look_row.addWidget(self.look_combo, 1)
        self.look_row.addWidget(self.look_paint_button)
        self.look_row.addWidget(self.look_second_button)
        self.subject_color_check = QCheckBox(term(settings.choice("subject_in_color").label))
        self.subject_color_check.setToolTip(term(settings.choice("subject_in_color").tooltip))
        self.colors_from_combo = SegmentedControl()
        self.colors_from_combo.addItems(list(COLORS_FROM))
        self.colors_from_combo.setToolTip(term(COLORS_FROM_TOOLTIP))
        self.paints_button = QPushButton(translate("controls_panel", "Paints…"))
        self.paints_button.setToolTip(term(settings.choice("paints").tooltip))
        colors_from_row = Reflow()  # the button under the choices where they don't fit side by side
        colors_from_row.addWidget(self.colors_from_combo, 1)
        colors_from_row.addWidget(self.paints_button)
        self.mix_check = QCheckBox(term(settings.choice("mix_paints").label))
        self.mix_check.setToolTip(term(MIX_TOOLTIP))
        # The colors the page always has with Colors from: The picture, picked from a menu.
        self._always_use: tuple = ()
        self.always_use_button = QPushButton()
        self.always_use_button.setAccessibleName(translate("controls_panel", "The colors the page always has"))
        self.always_use_button.setToolTip(term(settings.ALWAYS_USE_TOOLTIP))
        self.medium_hint = QLabel(translate("controls_panel", SCREEN_HINT))  # on the Colors page too, with Screen
        self.medium_hint.setWordWrap(True)
        self.medium_hint.setProperty("role", "hint")
        self.medium_hint.setVisible(False)
        return colors_from_row

    def _build_switches(self) -> None:
        """The pipeline's switches and the background's choice."""
        # The pipeline's switches (``settings.SWITCHES``), each a checkbox made, placed, kept and read from the registry.
        self._switches: dict[str, QCheckBox] = {}
        for name in settings.SWITCHES:
            check = QCheckBox(term(settings.choice(name).label))
            check.setToolTip(term(settings.choice(name).tooltip))
            check.setChecked(settings.choice(name).default)
            self._switches[name] = check
        self.line_art_check = self._switches["line_art"]
        self.detail_check = self._switches["detail"]
        self.text_check = self._switches["text"]
        self.background_combo = SegmentedControl()
        self.background_combo.addItems(list(BACKGROUNDS))
        for index, name in enumerate(BACKGROUNDS):
            self.background_combo.setItemData(index, term(BACKGROUND_TOOLTIPS[name]), Qt.ToolTipRole)
        self.background_combo.setCurrentText(AS_IS)
        self.background_combo.setToolTip(term(BACKGROUND_TOOLTIP))
        # How the regions' boundaries run (Edges): on the Generation page beside the detail, since it shapes the regions.
        self.edges_combo = SegmentedControl()
        self.edges_combo.addItems(list(EDGES))
        for index, name in enumerate(EDGES):
            self.edges_combo.setItemData(index, term(settings.EDGES_TOOLTIPS[name]), Qt.ToolTipRole)
        self.edges_combo.setCurrentText(SMOOTH)
        self.edges_combo.setToolTip(term(settings.EDGES_TOOLTIP))
        # What the page is made as (Make): the first choice of the Generation page, since it says what the rest is for.
        self.make_combo = SegmentedControl()
        self.make_combo.addItems(list(MAKES))
        for index, name in enumerate(MAKES):
            self.make_combo.setItemData(index, term(settings.MAKE_TOOLTIPS[name]), Qt.ToolTipRole)
        self.make_combo.setCurrentText(PAINT)
        self.make_combo.setToolTip(term(settings.MAKE_TOOLTIP))

    def _build_export_options(self) -> None:
        """What the export dialog shows (see ``gui.export_dialog``): version, format, sheets, palette, resolution."""
        format_row = self._build_formats()
        tile_row = self._build_tiles()
        resolution_row, presets_row = self._build_resolution()
        export_form = QFormLayout()
        export_form.addRow(translate("controls_panel", "Version"), self.version_combo)
        export_form.addRow(translate("controls_panel", "Format"), format_row)
        export_form.addRow(translate("controls_panel", "Print on"), tile_row)
        export_form.labelForField(tile_row).setToolTip(translate("controls_panel", PRINT_ON_TOOLTIP))
        export_form.addRow(translate("controls_panel", "Palette"), self.palette_combo)
        export_form.labelForField(self.palette_combo).setToolTip(translate("controls_panel", PALETTE_TOOLTIP))
        export_form.addRow(self.screen_hint)
        export_form.addRow(translate("controls_panel", "Resolution"), resolution_row)
        export_form.addRow("", presets_row)
        export_form.addRow(self.resolution_readout)
        export_form.labelForField(resolution_row).setToolTip(translate("controls_panel", RESOLUTION_TOOLTIP))
        export_form.setContentsMargins(0, 0, 0, 0)
        export_box = QWidget()
        export_box.setObjectName("exportOptions")
        export_box.setLayout(export_form)
        self.export_options = export_box  # shown in the export dialog (see ``gui.export_dialog``)

    def _build_formats(self) -> QWidget:
        """The version to export and its format; returns the row of formats."""
        self.version_combo = ChoiceCombo()
        for index, version in enumerate(Version):
            self.version_combo.addItem(version.value, version)
            self.version_combo.setItemData(index, term(version.description), Qt.ToolTipRole)
        self.version_combo.setToolTip(translate("controls_panel", "Which version of the page to export: the "
                                                                  "preview can show each of them."))
        self.png_radio = QRadioButton(translate("controls_panel", "PNG (image)"))
        self.pdf_radio = QRadioButton(translate("controls_panel", "PDF"))
        self.svg_radio = QRadioButton(translate("controls_panel", "SVG"))
        self.svg_radio.setToolTip(translate("controls_panel", SVG_TOOLTIP))
        self.palette_radio = QRadioButton(translate("controls_panel", "Palette"))
        self.palette_radio.setToolTip(translate("controls_panel", PALETTE_TOOLTIP))
        self.png_radio.setChecked(True)
        self.palette_combo = ChoiceCombo()
        for suffix, title in swatches.FORMATS.items():
            self.palette_combo.addItem(title.split(" (")[0], suffix)
        self.palette_combo.setToolTip(translate("controls_panel", PALETTE_TOOLTIP))
        self.screen_hint = QLabel(translate("controls_panel", SCREEN_HINT))
        self.screen_hint.setWordWrap(True)
        self.screen_hint.setProperty("role", "hint")
        self.screen_hint.setVisible(False)  # shown coloring on a screen
        format_row = QWidget()
        format_layout = QHBoxLayout(format_row)
        format_layout.setContentsMargins(0, 0, 0, 0)
        format_layout.addWidget(self.png_radio)
        format_layout.addWidget(self.pdf_radio)
        format_layout.addWidget(self.svg_radio)
        format_layout.addWidget(self.palette_radio)
        return format_row

    def _build_tiles(self) -> QWidget:
        """The sheets to print on and their overlap; returns their row."""
        self.tile_combo = ChoiceCombo()
        self.tile_combo.addItem(translate("controls_panel", "Its paper"), None)
        for name in tiling.TILE_SHEETS:
            self.tile_combo.addItem(name, name)
        self.tile_combo.setToolTip(translate("controls_panel", PRINT_ON_TOOLTIP))
        self.tile_combo.setAccessibleName(translate("controls_panel", "Print on"))
        self.overlap_spin = QDoubleSpinBox()
        self.overlap_spin.setRange(tiling.MIN_OVERLAP_MM, tiling.MAX_OVERLAP_MM)
        self.overlap_spin.setDecimals(0)
        self.overlap_spin.setSingleStep(1)
        self.overlap_spin.setSuffix(translate("controls_panel", " mm"))
        self.overlap_spin.setValue(tiling.OVERLAP_MM)
        self.overlap_spin.setToolTip(translate("controls_panel", OVERLAP_TOOLTIP))
        self.overlap_spin.setAccessibleName(translate("controls_panel", "Overlap"))
        self.overlap_label = QLabel(translate("controls_panel", "Overlap"))
        self.overlap_label.setToolTip(translate("controls_panel", OVERLAP_TOOLTIP))
        self.overlap_label.setBuddy(self.overlap_spin)
        tile_row = QWidget()
        tile_layout = QHBoxLayout(tile_row)
        tile_layout.setContentsMargins(0, 0, 0, 0)
        tile_layout.addWidget(self.tile_combo, 1)
        tile_layout.addWidget(self.overlap_label)
        tile_layout.addWidget(self.overlap_spin)
        return tile_row

    def _build_resolution(self) -> tuple[QWidget, QWidget]:
        """The PNG's resolution, in dots per inch or pixels; returns its row and the row of dpi presets."""
        self._picture_size: tuple[int, int] | None = None
        self.resolution_spin = QSpinBox()
        self.resolution_spin.setGroupSeparatorShown(True)
        self.resolution_spin.setToolTip(translate("controls_panel", RESOLUTION_TOOLTIP))
        self.resolution_spin.setAccessibleName(translate("controls_panel", "Resolution"))
        self.resolution_unit = ChoiceCombo()
        self.resolution_unit.addItem("dpi", DPI)
        self.resolution_unit.addItem("px", PIXELS)
        self.resolution_unit.setItemData(0, translate("controls_panel", "Dots per inch on the paper"), Qt.ToolTipRole)
        self.resolution_unit.setItemData(
            1, translate("controls_panel", "Pixels along the page's long edge"), Qt.ToolTipRole
        )
        self.resolution_unit.setToolTip(translate("controls_panel", RESOLUTION_TOOLTIP))
        self.resolution_unit.setAccessibleName(translate("controls_panel", "Resolution in"))
        resolution_row = QWidget()
        resolution_layout = QHBoxLayout(resolution_row)
        resolution_layout.setContentsMargins(0, 0, 0, 0)
        resolution_layout.addWidget(self.resolution_spin, 1)
        resolution_layout.addWidget(self.resolution_unit)
        self.dpi_buttons: dict[int, QPushButton] = {}
        presets_row = QWidget()
        presets_layout = QHBoxLayout(presets_row)
        presets_layout.setContentsMargins(0, 0, 0, 0)
        for dpi in DPI_PRESETS:
            button = QPushButton(translate("controls_panel", "{dpi} dpi").format(dpi=dpi))
            button.setToolTip(translate("controls_panel", "Draw the PNG at {dpi} dots per inch on its paper.")
                              .format(dpi=dpi))
            button.clicked.connect(lambda _checked=False, dpi=dpi: self.set_export_dpi(dpi))
            presets_layout.addWidget(button)
            self.dpi_buttons[dpi] = button
        self.resolution_readout = QLabel()
        self.resolution_readout.setWordWrap(True)
        self.resolution_readout.setProperty("role", "hint")
        # Each mode's value, the one not shown kept for it: dots per inch, and pixels along the long edge (None until
        # first shown, then what the dpi came to).
        self._dpi, self._pixels = DEFAULT_DPI, None
        return resolution_row, presets_row

    def _build_actions(self) -> None:
        """Generate Preview and Export…, and the progress row shown while a page is made."""
        self.generate_button = QPushButton(translate("controls_panel", "Generate Preview"))
        self.generate_button.setProperty("primary", True)  # the one primary action
        self.export_button = QPushButton(translate("controls_panel", "Export…"))
        self.export_button.setEnabled(False)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        # The percentage beside the bar, not on it: text on a bar half filled with the accent can't keep its contrast.
        self.progress_bar.setTextVisible(False)
        self.progress_label = QLabel(translate("controls_panel", "0%"))
        self.progress_label.setProperty("role", "secondary")
        self.progress_label.setMinimumWidth(self.progress_label.fontMetrics().horizontalAdvance("100%") + 4)
        self.progress_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.abort_button = QPushButton(translate("controls_panel", "✕"))
        self.abort_button.setObjectName("abortButton")  # a square button: the theme gives it no side padding
        self.abort_button.setToolTip(translate("controls_panel", "Cancel generation"))
        self.abort_button.setFixedWidth(28)

        self.progress_row = QWidget()
        progress_row_layout = QHBoxLayout(self.progress_row)
        progress_row_layout.setContentsMargins(0, 0, 0, 0)
        progress_row_layout.addWidget(self.progress_bar, 1)
        progress_row_layout.addWidget(self.progress_label)
        progress_row_layout.addWidget(self.abort_button)
        self.progress_row.setVisible(False)

    def _connect(self) -> None:
        """Each control's signal to what it changes."""
        self.open_button.clicked.connect(self.open_image_requested)
        self.generate_button.clicked.connect(self.generate_requested)
        self.export_button.clicked.connect(self.export_requested)
        self.abort_button.clicked.connect(self._on_abort_clicked)
        self.reset_button.clicked.connect(self.request_reset)
        self.preset_combo.valueChanged.connect(self._on_preset_changed)
        for name, control in self.controls.items():
            control.edited.connect(lambda name=name: self._on_setting_edited(name))
            control.edit_started.connect(self.edit_started)
            control.edit_finished.connect(self.edit_finished)
        self.tone_combo.currentTextChanged.connect(self._on_tone_changed)
        self.paper_combo.valueChanged.connect(lambda _name: self._on_print_changed())
        self.medium_combo.currentTextChanged.connect(lambda _name: self._on_medium_changed())
        self.legend_combo.valueChanged.connect(self._on_legend_changed)
        self.legend_facts_check.toggled.connect(lambda _checked: self._save())
        self.fewest_check.toggled.connect(lambda _checked: self._on_fewest_changed())
        self.colors_from_combo.currentTextChanged.connect(lambda _name: self._on_colors_from_changed())
        self.mix_check.toggled.connect(lambda _checked: self._on_mix_changed())
        self.subject_color_check.toggled.connect(lambda _checked: self._on_look_changed())
        self.paints_button.clicked.connect(self.edit_paints)
        self.look_paint_button.clicked.connect(lambda: self._pick_look_paint(0))
        self.look_second_button.clicked.connect(lambda: self._pick_look_paint(1))
        self.always_use_button.clicked.connect(self._pick_always_use)
        self.resolution_unit.currentIndexChanged.connect(lambda _index: self._on_unit_changed())
        self.resolution_spin.valueChanged.connect(lambda _value: self._on_resolution_edited())
        for radio in (self.png_radio, self.pdf_radio, self.svg_radio, self.palette_radio):
            radio.toggled.connect(lambda checked: checked and self._on_format_changed())
        self.version_combo.currentIndexChanged.connect(lambda _index: self._save())
        self.palette_combo.currentIndexChanged.connect(lambda _index: self._save())
        self.tile_combo.currentIndexChanged.connect(lambda _index: self._on_format_changed())
        self.overlap_spin.valueChanged.connect(lambda _value: self._on_format_changed())
        for check in self._switches.values():
            check.toggled.connect(lambda _checked: self._on_switch_changed())
        self.background_combo.currentTextChanged.connect(lambda _name: self._save())
        self.edges_combo.currentTextChanged.connect(lambda _name: self._on_switch_changed())
        self.make_combo.currentTextChanged.connect(lambda _name: self._on_switch_changed())
        self.look_combo.currentTextChanged.connect(lambda _name: self._on_look_changed())

    # -- Layout ----------------------------------------------------------
    def _lay_out(self, preset_row: QWidget, colors_from_row: QWidget) -> None:
        """Every control into its page (``PAGE_SECTIONS``) at its level of detail: the intent and precise settings in
        their sections, the advanced ones under one folded Advanced group (``ADVANCED_SECTIONS``, each under a
        subheading); the pages into a stack of scroll areas, and the footer under them."""
        row_widgets: dict[str, QWidget] = {**self.choice_widgets, "preset": preset_row, "colors_from": colors_from_row,
                                           "look": self.look_row}
        del row_widgets["paints"]  # its button sits in the Colors from row
        del row_widgets["look_colors"]  # and the look's paint in the Look's
        self.sections: dict[str, Section] = {}
        self._section_entries: dict[str, list] = {}  # what each section's reset puts back
        self.pages: dict[str, QWidget] = {}
        self.scrolls: dict[str, QScrollArea] = {}
        self._row_widths: dict[str, int] = {}  # each page's scroll area, as wide as its rows need side by side
        self.stack = QStackedWidget()
        for category, names in PAGE_SECTIONS.items():
            page = QWidget()
            page.setObjectName("sidebarPage")
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(8, 4, 8, 8)
            page_layout.setSpacing(6)
            labels: list[tuple[QLabel, int]] = []  # each with how far in its section's form starts, past the page's

            def place(section: Section, entries) -> None:
                """``entries`` into ``section``: the choices before the sliders."""
                choices = [e for e in entries if isinstance(e, settings.Choice) and e.name in row_widgets]
                for entry in choices + [e for e in entries if isinstance(e, Setting)]:
                    widget = self.controls[entry.name] if isinstance(entry, Setting) else row_widgets[entry.name]
                    if isinstance(widget, QCheckBox):
                        section.form.addRow(widget)
                        continue
                    if entry.label == section.title and not section.nested:  # "Tone" under Tone: named already
                        target = self.preset_combo if entry.name == "preset" else widget
                        target.setAccessibleName(term(entry.label))
                        section.form.addRow(widget)
                        if entry.name == "preset":
                            section.form.addRow(self.preset_description)
                        continue
                    label = QLabel(term(entry.label))
                    label.setToolTip(term(entry.tooltip))
                    label.setBuddy(widget.slider if isinstance(widget, SettingField) else widget)
                    section.form.addRow(label, widget)
                    labels.append((label, SUBSECTION_INDENT if section.nested else 0))

            for name in names:
                entries = [e for e in settings.entries()
                           if e.category == category and e.section == name and e.level != settings.ADVANCED]
                section = Section(name)
                self.sections[name] = section
                self._section_entries[name] = entries
                page_layout.addWidget(section)
                place(section, entries)
            advanced = ADVANCED_SECTIONS.get(category, ())
            if advanced:
                key = advanced_key(category)
                group = Section(ADVANCED, expanded=False)
                group.setObjectName("advancedGroup")
                self.sections[key] = group
                self._section_entries[key] = []
                page_layout.addWidget(group)
                # Each of its registry sections a subsection that folds on its own, folded at first: opening the
                # group shows what is in it by name, and one more click shows one part.
                for name in advanced:
                    entries = [e for e in settings.entries()
                               if e.category == category and e.section == name and e.level == settings.ADVANCED]
                    self._section_entries[key] += entries
                    sub_key = advanced_subsection_key(category, name)
                    sub = Section(name.replace(ADVANCED_PREFIX, ""), expanded=False, nested=True)
                    self.sections[sub_key] = sub
                    self._section_entries[sub_key] = entries
                    group.form.addRow(sub)
                    place(sub, entries)
            if category == settings.SOURCE:
                picture = self.sections[PICTURE].form
                for widget in (self.open_button, self.thumbnail_label, self.frame_button, self.picture_label,
                               self.picture_print_label, self.picture_reading_label):
                    picture.addRow(widget)
            if category == settings.COLORS:
                medium = self.sections["Medium"].form
                medium.addRow(self.medium_hint)
            page_layout.addStretch(1)
            # A page's labels as wide as its widest, so that its sliders line up from one section to the next.
            # A subsection's form starts further in, so its labels are as much narrower.
            if labels:
                width = max(label.sizeHint().width() + indent for label, indent in labels)
                for label, indent in labels:
                    label.setMinimumWidth(width - indent)
            self._add_page(category, page)
        for key, section in self.sections.items():
            section.reset_requested.connect(lambda key=key: self.reset_section(key))
        self._lay_out_panel()

    def _add_page(self, category: str, page: QWidget) -> None:
        """``page`` into its scroll area, on the stack."""
        scroll = accessibility.no_tab_stop(QScrollArea())
        scroll.setObjectName("sidebarScroll")
        scroll.setWidget(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # As wide as the page needs with the scroll bar beside it, so that nothing is cut off when it shows: its
        # rows of choices and buttons one under another, if need be. It starts as wide as they need side by side.
        bar = scroll.verticalScrollBar().sizeHint().width()
        scroll.setMinimumWidth(page.minimumSizeHint().width() + bar)
        self._row_widths[category] = fields.preferred_width(page) + bar
        self.pages[category] = page
        self.scrolls[category] = scroll
        self.stack.addWidget(scroll)

    def _lay_out_panel(self) -> None:
        """The panel around the pages: settings search and the title over them, the footer under them."""
        self.title = QLabel()
        self.title.setObjectName("sidebarTitle")
        footer = QWidget()
        footer.setObjectName("sidebarFooter")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(8, 8, 8, 8)
        footer_layout.addWidget(self.generate_button)
        footer_layout.addWidget(self.progress_row)
        footer_layout.addWidget(self.export_button)
        # Settings search (see ``gui.search``): any setting, by its name or what it does, shown where it lives.
        self.search = SettingsSearch(self.value_text)
        self.search.chosen.connect(self.reveal)
        self._flashed: QWidget | None = None
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._unflash)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.search)
        layout.addWidget(self.title)
        layout.addWidget(self.stack, 1)
        layout.addWidget(footer)
        self.show_category(settings.GENERATION)

    # -- Search --------------------------------------------------------------
    def entry_widget(self, name: str) -> QWidget:
        """The control of the registry's entry ``name``, as the panel shows it."""
        if name in self.controls:
            return self.controls[name]
        return {"preset": self.preset_combo, "colors_from": self.colors_from_combo, "paints": self.paints_button}.get(
            name, self.choice_widgets.get(name)
        )

    def value_text(self, entry) -> str:
        """What ``entry`` is set to, as a search result says it."""
        if isinstance(entry, Setting):
            return self.controls[entry.name].text()
        if entry.name == "look_colors":
            return ", ".join(_paint_text(paint) for paint in looks.anchors_for(self.look_combo.currentText(),
                                                                                self._look_colors)) or "—"
        if entry.name == "always_use":
            return ", ".join(_paint_text(paint) for paint in self._always_use) or translate("controls_panel", "none")
        if entry.name == "paints":
            count = len(self._paints)
            if not count:
                return translate("controls_panel", "none listed")
            return (translate("controls_panel", "1 paint listed") if count == 1
                    else translate("controls_panel", "{count} paints listed").format(count=count))
        widget = self.entry_widget(entry.name)
        if isinstance(widget, QCheckBox):
            return "on" if widget.isChecked() else "off"
        return widget.currentText()

    def reveal(self, name: str) -> None:
        """Show the entry ``name`` where it lives: its page, its section unfolded (the Advanced group too), scrolled
        into sight, focused, and outlined a moment."""
        entry = settings.setting(name) if name in self.controls else settings.choice(name)
        self.show_category(entry.category)
        for key in self.section_keys(entry):  # the Advanced group, and its subsection
            self.sections[key].toggle.setChecked(True)
        widget = self.entry_widget(name)
        target = widget.slider if isinstance(widget, SettingField) else widget
        scroll = self.scrolls[entry.category]
        # The section just unfolded laid out, and the page grown to hold it, before scrolling to it.
        QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        scroll.ensureWidgetVisible(widget, 0, 24)
        target.setFocus(Qt.OtherFocusReason)
        self._unflash()
        widget.setAttribute(Qt.WA_StyledBackground, True)
        widget.setProperty("found", True)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        self._flashed = widget
        self._flash_timer.start(FLASH_MS)

    def _unflash(self) -> None:
        widget, self._flashed = self._flashed, None
        if widget is not None:
            widget.setProperty("found", False)
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def add_page(self, category: str, widget: QWidget) -> None:
        """A page of the sidebar that isn't settings (the analysis), shown as ``category``."""
        scroll = accessibility.no_tab_stop(QScrollArea())
        scroll.setWidget(widget)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scrolls[category] = scroll
        self.stack.addWidget(scroll)

    def preferred_width(self) -> int:
        """How wide the sidebar starts: wide enough for every page's rows of choices and buttons side by side. Less
        than that (a narrow window, a larger scale, a longer language), they stack rather than being cut."""
        extra = max((self._row_widths[c] - self.scrolls[c].minimumWidth() for c in self._row_widths), default=0)
        return self.minimumSizeHint().width() + max(0, extra)

    def show_category(self, category: str) -> None:
        """Show the page of ``category`` (one of ``PAGE_SECTIONS``)."""
        self.stack.setCurrentWidget(self.scrolls[category])
        self.title.setText(term(category))

    def category(self) -> str:
        """The category whose page is shown."""
        return next(c for c, scroll in self.scrolls.items() if scroll is self.stack.currentWidget())

    @staticmethod
    def section_key(entry) -> str:
        """The section an entry of the registry is shown in: its own, or its subsection of the page's Advanced
        group."""
        if entry.level == settings.ADVANCED:
            return advanced_subsection_key(entry.category, entry.section)
        return entry.section

    def section_keys(self, entry) -> list[str]:
        """The sections an entry is in, outermost first: its own, or the Advanced group and its subsection."""
        key = self.section_key(entry)
        return [advanced_key(entry.category), key] if entry.level == settings.ADVANCED else [key]

    def section_of(self, widget: QWidget) -> Section | None:
        """The innermost section holding ``widget``, if any (a subsection is listed after its group)."""
        return next((section for section in reversed(self.sections.values()) if section.body.isAncestorOf(widget)),
                    None)

    # -- Settings --------------------------------------------------------
    def _difficulty_controls(self) -> dict[str, SettingField]:
        return {name: c for name, c in self.controls.items() if c.setting.owner == settings.DIFFICULTY}

    # -- Presets ------------------------------------------------------------
    def is_preset(self, name: str) -> bool:
        """Whether ``name`` is a preset: a built-in one, or one of one's own."""
        return name in difficulty.PRESETS or name in self.presets

    def preset_params(self, name: str) -> difficulty.DifficultyParams:
        return difficulty.params_for_preset(name) if name in difficulty.PRESETS else self.presets.params(name)

    def _fill_presets(self, current: str) -> None:
        """The presets in the list: the built-in ones, one's own, then Custom; ``current`` chosen, without counting
        it as a choice made."""
        combo = self.preset_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItems([*difficulty.PRESETS, *self.presets.names(), CUSTOM])
        combo.setItemData(combo.findText(CUSTOM), term(CUSTOM_TOOLTIP), Qt.ToolTipRole)
        combo.setCurrentText(current if current == CUSTOM or self.is_preset(current) else CUSTOM)
        combo.blockSignals(False)
        self._show_preset_tooltips()

    def _show_preset_tooltips(self) -> None:
        medium = self.medium_combo.currentText() if hasattr(self, "medium_combo") else difficulty.DEFAULT_MEDIUM
        for index in range(self.preset_combo.count()):
            name = self.preset_combo.itemText(index)
            if self.is_preset(name):
                params = difficulty.for_medium(self.preset_params(name), medium)
                paper = self._paper() if hasattr(self, "paper_combo") else DEFAULT_PAPER
                text = " ".join(
                    t for t in (difficulty.practical(name, paper, term), difficulty.describe(params, term)) if t
                )
                self.preset_combo.setItemData(index, text, Qt.ToolTipRole)

    def _own_preset(self) -> str | None:
        name = self.preset_combo.currentText()
        return name if name in self.presets else None

    def _difficulty_values(self) -> dict[str, float]:
        return {name: control.value() for name, control in self._difficulty_controls().items()}

    def ask_name(self, title: str, label: str, text: str = "") -> str | None:
        """A name typed in a dialog, or None if it was cancelled (tests replace it)."""
        name, ok = QInputDialog.getText(self, title, label, QLineEdit.Normal, text)
        return name if ok else None

    def ask_yes(self, title: str, text: str) -> bool:
        """Yes or no, asked in a dialog (tests replace it)."""
        return QMessageBox.question(self, title, text, QMessageBox.Yes | QMessageBox.Cancel,
                                    QMessageBox.Cancel) == QMessageBox.Yes

    def _ask_preset_name(self, title: str, text: str = "") -> str | None:
        """A name a preset of one's own can take, asked until one is given or the question cancelled."""
        label = translate("controls_panel", "Name:")
        while True:
            name = self.ask_name(title, label, text)
            if name is None:
                return None
            name = name.strip()
            if not name:
                label = translate("controls_panel", "A preset needs a name:")
            elif name.casefold() in {n.casefold() for n in difficulty.preset_names()}:
                label = translate("controls_panel", "{name} is a built-in preset's name. Another name:").format(
                    name=name
                )
            else:
                return name
            text = name

    def save_preset(self, name: str | None = None) -> str | None:
        """The difficulty's settings as they are, kept as a preset of one's own and chosen; ``name`` asked for if not
        given. Returns the name it was kept under, or None if it wasn't."""
        if name is None:
            suggestion = self._own_preset() or ""
            name = self._ask_preset_name(translate("controls_panel", "Save as Preset"), suggestion)
            if name is None:
                return None
            same = self.presets.find(name)  # the same name, but for capitals: replaced too
            if same is not None and not self.ask_yes(
                translate("controls_panel", "Replace Preset"),
                translate("controls_panel", "There is a preset called {name} already. Replace it?").format(
                    name=same
                ),
            ):
                return None
        name = self.presets.save(name, self._difficulty_values())
        self.edit_label = translate("controls_panel", "Save Preset {name}").format(name=name)
        self._fill_presets(self.preset_combo.currentText())
        self.preset_combo.setCurrentText(name)
        if self.preset_combo.currentText() == name:
            self._save()  # chosen already (saved over), the description and the menu shown again
        return name

    def rename_preset(self, new: str | None = None) -> str | None:
        """The preset of one's own that is chosen, renamed (``new``, or asked for)."""
        old = self._own_preset()
        if old is None:
            return None
        if new is None:
            new = self._ask_preset_name(translate("controls_panel", "Rename Preset"), old)
            if new is None or new == old:
                return None
        taken = self.presets.find(new)  # another preset's name, but for capitals
        if taken is not None and taken != old:
            if not self.ask_yes(
                translate("controls_panel", "Replace Preset"),
                translate("controls_panel", "There is a preset called {new} already. Replace it?").format(new=taken),
            ):
                return None
            self.presets.delete(taken)
        new = self.presets.rename(old, new)
        self.edit_label = translate("controls_panel", "Rename Preset {old}").format(old=old)
        self._base_preset = new
        self._fill_presets(new)
        self._save()
        return new

    def delete_preset(self, confirmed: bool = False) -> bool:
        """The preset of one's own that is chosen, deleted (asked first): the settings stay as they are, Custom, from
        the default preset."""
        name = self._own_preset()
        if name is None or not (
            confirmed
            or self.ask_yes(
                translate("controls_panel", "Delete Preset"),
                translate("controls_panel", "Delete the preset {name}? The settings stay as they are.").format(
                    name=name
                ),
            )
        ):
            return False
        self.presets.delete(name)
        self.edit_label = translate("controls_panel", "Delete Preset {name}").format(name=name)
        self._base_preset = difficulty.DEFAULT_PRESET
        self._fill_presets(CUSTOM)
        self._save()
        return True

    def revert_to_preset(self) -> None:
        """The difficulty back to the preset it was changed from (the factory defaults are Reset's)."""
        if self.preset_combo.currentText() == CUSTOM and self.is_preset(self._base_preset):
            self.preset_combo.setCurrentText(self._base_preset)

    def request_reset(self) -> None:
        """Reset, once ``confirm_reset`` (if any) says to: the one reset that asks, as it puts back everything."""
        if self.confirm_reset is None or self.confirm_reset():
            self.reset()

    def _show_preset(self, name: str) -> None:
        """Set the difficulty's sliders to the preset ``name``'s values."""
        params = self.preset_params(name)
        for field, control in self._difficulty_controls().items():
            control.set_value(getattr(params, field))

    def _on_preset_changed(self, name: str) -> None:
        if name != CUSTOM:
            self._show_preset(name)
        self._save()

    def _show_tone(self, name: str) -> None:
        """Set the gray sliders to the tone ``name``'s grays."""
        for field, gray in zip(TONE_FIELDS, TONES[name]):
            self.controls[field].set_value(gray)

    def _on_tone_changed(self, name: str) -> None:
        if name in TONES:
            self._show_tone(name)
        self._save()

    def _on_setting_edited(self, name: str) -> None:
        # A difficulty setting moved off its preset is a Custom difficulty, starting from the preset's other values,
        # until they are all the preset's again (each put back with its marker, say); a gray moved off its tone, a
        # Custom tone, likewise.
        if self.controls[name].setting.owner == settings.DIFFICULTY:
            params = self.preset_params(self._base_preset)
            back = all(same_value(c.setting, c.value(), getattr(params, f))
                       for f, c in self._difficulty_controls().items())
            self._show_choice(self.preset_combo, self._base_preset if back else CUSTOM)
        if name in TONE_FIELDS:
            back = all(same_value(self.controls[f].setting, self.controls[f].value(), gray)
                       for f, gray in zip(TONE_FIELDS, TONES[self._base_tone]))
            self._show_choice(self.tone_combo, self._base_tone if back else CUSTOM_TONE)
        if name in settings.SHEET_SETTINGS:
            self._on_print_changed()
        self._save()

    @staticmethod
    def _show_choice(combo, text: str) -> None:
        """Show ``text`` chosen in ``combo`` without counting it as a choice made (the values are set already)."""
        if combo.currentText() != text:
            combo.blockSignals(True)
            combo.setCurrentText(text)
            combo.blockSignals(False)

    def _show_references(self) -> None:
        """What each field is compared with for its changed-value marker: the difficulty's settings with their
        preset's (the last named, while it is Custom), the grays with their tone's, the rest with their defaults."""
        if self.is_preset(self.preset_combo.currentText()):
            self._base_preset = self.preset_combo.currentText()
        if not self.is_preset(self._base_preset):
            self._base_preset = difficulty.DEFAULT_PRESET  # a preset of one's own deleted, or renamed elsewhere
        if self.tone_combo.currentText() in TONES:
            self._base_tone = self.tone_combo.currentText()
        params = self.preset_params(self._base_preset)
        grays = dict(zip(TONE_FIELDS, TONES[self._base_tone]))
        glass = self.make_combo.currentText() in (GLASS, PUNCH)  # a page of pieces: held to limits, as the difficulty says
        for name, control in self.controls.items():
            if control.setting.owner == settings.DIFFICULTY:
                control.set_reference(getattr(params, name), self._base_preset)
            elif name in grays:
                control.set_reference(grays[name], translate("controls_panel", "the {0} tone").format(self._base_tone))
            else:
                control.set_reference(control.setting.default, translate("controls_panel", "the default"))
        if hasattr(self, "sections"):
            for key, section in self.sections.items():
                section.show_changed(bool(self._changes_in(key)))
        base = self._base_preset
        custom = self.preset_combo.currentText() == CUSTOM
        if not custom:
            # A page of glass is made with the pieces' limits where they are above the difficulty's, and the count of
            # regions to paint is no count of pieces.
            practical = None if glass else difficulty.practical(base, self._paper(), term)
            shown = piece_params(params, self._glass_handling()) if glass else params
            self.preset_description.setText(f"{practical}\n{difficulty.describe(shown, term)}" if practical
                                            else difficulty.describe(shown, term))
        else:
            changed = [c for c in self._difficulty_controls().values() if c.is_changed()]
            listed = ", ".join(f"{term(c.setting.label)} {c.text()}" for c in changed)
            self.preset_description.setText(
                (translate("controls_panel", "{base} (modified, 1 change): {listed}.") if len(changed) == 1
                 else translate("controls_panel", "{base} (modified, {count} changes): {listed}."))
                .format(base=base, count=len(changed), listed=listed)
                if changed else translate("controls_panel", "Custom, the same as {base}.").format(base=base)
            )
        self._show_preset_tooltips()  # for the paper and the medium
        own = not custom and base in self.presets
        self.revert_preset_action.setText(translate("controls_panel", "Back to {base}").format(base=base))
        self.revert_preset_action.setEnabled(custom)
        self.rename_preset_action.setEnabled(own)
        self.delete_preset_action.setEnabled(own)

    # The choices a section's reset puts back, and how to read and set each; the difficulty has its own Reset, and the
    # paints listed are kept.
    def _choice_widget_value(self, name: str):
        if name == "look_colors":
            return self._look_colors
        if name == "always_use":
            return self._always_use
        widget = self.choice_widgets[name]
        return widget.isChecked() if isinstance(widget, QCheckBox) else widget.currentText()

    def _set_choice(self, name: str, value) -> None:
        if name == "look_colors":
            self._look_colors = tuple(value)
            self._show_look_paint()
            return
        if name == "always_use":
            self._always_use = tuple(value)
            self._show_always_use()
            return
        widget = self.choice_widgets[name]
        if isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))
        else:
            widget.setCurrentText(value)

    def _changes_in(self, key: str) -> list[str]:
        """What differs under the section ``key`` from its preset, tone or default, by name."""
        changed = []
        for entry in self._section_entries.get(key, ()):
            if isinstance(entry, Setting):
                if self.controls[entry.name].is_changed():
                    changed.append(entry.name)
            elif entry.name not in ("preset", "paints") and self._choice_widget_value(entry.name) != self._choice_default(
                    entry.name):
                changed.append(entry.name)
        return changed

    def reset_section(self, key: str) -> None:
        """Put what is under the section ``key`` back: each slider to its preset, tone or default, each choice to its
        default."""
        changes = self._changes_in(key)
        if changes:
            title = self.sections[key].title
            self.edit_label = translate("controls_panel", "Reset {0}").format(
                key if title == ADVANCED else title
            )  # as Edit > Undo names it
        for name in changes:
            if name in self.controls:
                self.controls[name].reset_to_reference()
            else:
                self._set_choice(name, self._choice_default(name))

    def changed_settings(self) -> list[str]:
        """The settings changed from their references (see ``_show_references``), by name."""
        return [name for name, control in self.controls.items() if control.is_changed()]

    def set_length_units(self, units: str) -> None:
        """Show lengths and areas in ``units`` (``fields.MM`` or ``fields.INCH``); the values don't change."""
        for control in self.controls.values():
            control.set_units(units)

    def reset(self) -> None:
        """Every setting back to its default: the default preset, the default style, every switch on."""
        before = self.snapshot()
        self.edit_label = translate("controls_panel", "Reset All Settings")
        self._loading = True
        try:
            self.preset_combo.setCurrentText(difficulty.DEFAULT_PRESET)
            self._show_preset(difficulty.DEFAULT_PRESET)
            for control in self.controls.values():
                if control.setting.owner != settings.DIFFICULTY:
                    control.set_value(control.setting.default)
            self.tone_combo.setCurrentText(DEFAULT_TONE)
            self._show_tone(DEFAULT_TONE)
            self.paper_combo.setCurrentText(self._default_paper)
            self.medium_combo.setCurrentText(difficulty.DEFAULT_MEDIUM)
            self.legend_combo.setCurrentText(DEFAULT_LEGEND_DETAIL)
            self.legend_facts_check.setChecked(False)
            self.fewest_check.setChecked(False)
            self.palette_combo.setCurrentIndex(0)
            self.tile_combo.setCurrentIndex(0)
            self.overlap_spin.setValue(tiling.OVERLAP_MM)
            self.colors_from_combo.setCurrentText(PICTURE_COLORS)  # the paints listed are kept, for next time
            self.mix_check.setChecked(False)
            self.subject_color_check.setChecked(False)
            self._show_paints()
            for name, check in self._switches.items():
                check.setChecked(settings.choice(name).default)
            self.background_combo.setCurrentText(AS_IS)
            self.edges_combo.setCurrentText(SMOOTH)
            self.make_combo.setCurrentText(PAINT)
            self.look_combo.setCurrentText(looks.COLORS)
            self._look_colors = ()
            self._always_use = ()
            self._show_paints()
            self._dpi, self._pixels = DEFAULT_DPI, None
            self.resolution_unit.setCurrentIndex(self.resolution_unit.findData(DPI))
            self._show_resolution()
        finally:
            self._loading = False
        if self.snapshot() == before:
            self.edit_label = None  # nothing to undo
        self._save()

    def _on_format_changed(self) -> None:
        self._show_resolution()
        self._save()

    def _save(self) -> None:
        """Announce the settings if they changed, and keep them in the store."""
        self._show_references()
        if self._loading:
            return
        snapshot = self.snapshot()
        if snapshot != self._announced:
            self._announced = snapshot
            self.settings_changed.emit(snapshot)
            self.export_options_changed.emit()
        if self._store is None:
            return
        self._store.setValue(_PRESET_KEY, self.preset_combo.currentText())
        self._store.setValue(_TONE_KEY, self.tone_combo.currentText())
        self._store.setValue(_PRESET_BASE_KEY, self._base_preset)
        self._store.setValue(_TONE_BASE_KEY, self._base_tone)
        self._store.setValue(_PAPER_KEY, self.paper_combo.currentText())
        self._store.setValue(_MEDIUM_KEY, self.medium_combo.currentText())
        self._store.setValue(_LEGEND_KEY, self.legend_combo.currentText())
        self._store.setValue(_LEGEND_FACTS_KEY, self.legend_facts_check.isChecked())
        self._store.setValue(_FEWEST_KEY, self.fewest_check.isChecked())
        self._store.setValue(_PALETTE_FORMAT_KEY, self.palette_combo.currentData())
        self._store.setValue(_TILE_KEY, self.tile_combo.currentData() or "")
        self._store.setValue(_OVERLAP_KEY, self.overlap_spin.value())
        self._store.setValue(_COLORS_FROM_KEY, self.colors_from_combo.currentText())
        self._store.setValue(_PAINTS_KEY, paints_text(self._paints))
        self._store.setValue(_MIX_KEY, self.mix_check.isChecked())
        self._store.setValue(settings.choice("subject_in_color").key, self.subject_color_check.isChecked())
        for name, control in self.controls.items():
            self._store.setValue(control.setting.key, control.value())
        for name, check in self._switches.items():
            self._store.setValue(settings.choice(name).key, check.isChecked())
        self._store.setValue(settings.choice("background").key, self.background_combo.currentText())
        self._store.setValue(settings.choice("edges").key, self.edges_combo.currentText())
        self._store.setValue(settings.choice("make").key, self.make_combo.currentText())
        self._store.setValue(settings.choice("look").key, self.look_combo.currentText())
        self._store.setValue(settings.choice("look_colors").key,
                             json.dumps([[name, list(rgb)] for name, rgb in self._look_colors]))
        self._store.setValue(settings.choice("always_use").key,
                             json.dumps([[name, list(rgb)] for name, rgb in self._always_use]))
        self._store.setValue(_UNIT_KEY, self._unit())
        self._store.setValue(_DPI_KEY, self._dpi)
        if self._pixels is not None:
            self._store.setValue(_PIXELS_KEY, self._pixels)

    def _load(self) -> None:
        """The settings kept in the store, where it has them; anything it lacks or can't read keeps its default."""
        if self._store is None:
            return
        self._loading = True
        try:
            base = self._store.value(_PRESET_BASE_KEY)
            if isinstance(base, str) and self.is_preset(base):
                self._base_preset = base
            base = self._store.value(_TONE_BASE_KEY)
            if base in TONES:
                self._base_tone = base
            preset = self._store.value(_PRESET_KEY)
            if preset == CUSTOM or isinstance(preset, str) and self.is_preset(preset):
                self.preset_combo.setCurrentText(preset)
            elif isinstance(preset, str) and preset.strip():
                self.preset_combo.setCurrentText(CUSTOM)  # a preset of one's own, since gone: its values, Custom
            tone = self._store.value(_TONE_KEY)
            if tone in TONES or tone == CUSTOM_TONE:
                self.tone_combo.setCurrentText(tone)
            tone = self.tone_combo.currentText()
            paper = self._store.value(_PAPER_KEY)
            if paper in settings.PAPER_CHOICES:
                self.paper_combo.setCurrentText(paper)
            medium = self._store.value(_MEDIUM_KEY)
            if medium in difficulty.MEDIA:
                self.medium_combo.setCurrentText(medium)
            legend = self._store.value(_LEGEND_KEY)
            if legend in LEGEND_DETAILS:
                self.legend_combo.setCurrentText(legend)
            self.legend_facts_check.setChecked(self._store.value(_LEGEND_FACTS_KEY) in (True, "true", "True", 1, "1"))
            self.fewest_check.setChecked(self._store.value(_FEWEST_KEY) in (True, "true", "True", 1, "1"))
            kept_paints = self._store.value(_PAINTS_KEY)
            if isinstance(kept_paints, str):
                self._paints = distinct(parse_paints(kept_paints).paints)
            colors_from = self._store.value(_COLORS_FROM_KEY)
            if colors_from in COLORS_FROM:
                self.colors_from_combo.setCurrentText(colors_from)
            self.mix_check.setChecked(self._store.value(_MIX_KEY) in (True, "true", "True", 1, "1"))
            self.subject_color_check.setChecked(
                self._store.value(settings.choice("subject_in_color").key) in (True, "true", "True", 1, "1"))
            self._show_paints()
            palette_format = self._store.value(_PALETTE_FORMAT_KEY)
            if palette_format in swatches.FORMATS:
                self.palette_combo.setCurrentIndex(self.palette_combo.findData(palette_format))
            tile = self._store.value(_TILE_KEY)
            if tile in tiling.TILE_SHEETS:
                self.tile_combo.setCurrentIndex(self.tile_combo.findData(tile))
            try:
                self.overlap_spin.setValue(float(self._store.value(_OVERLAP_KEY)))
            except (TypeError, ValueError):
                pass
            for name, control in self.controls.items():
                kept = self._store.value(control.setting.key)
                try:
                    value = float(kept)
                except (TypeError, ValueError):
                    continue
                # A preset's difficulty is the preset's, and a tone's grays the tone's, whatever was kept beside them.
                if control.setting.owner == settings.DIFFICULTY and self.preset_combo.currentText() != CUSTOM:
                    continue
                if name in TONE_FIELDS and tone != CUSTOM_TONE:
                    continue
                control.set_value(value)
            for name, check in self._switches.items():
                kept = self._store.value(settings.choice(name).key)
                if kept is not None:
                    check.setChecked(kept in (True, "true", "True", 1, "1"))
            background = self._store.value(settings.choice("background").key)
            if background in BACKGROUNDS:
                self.background_combo.setCurrentText(background)
            edges = self._store.value(settings.choice("edges").key)
            if edges in EDGES:
                self.edges_combo.setCurrentText(edges)
            make = self._store.value(settings.choice("make").key)
            if make in MAKES:
                self.make_combo.setCurrentText(make)
            look = self._store.value(settings.choice("look").key)
            if look in looks.LOOKS:
                self.look_combo.setCurrentText(look)
            self._look_colors = _kept_look_colors(self._store.value(settings.choice("look_colors").key))
            self._always_use = _kept_look_colors(
                self._store.value(settings.choice("always_use").key))[: settings.ALWAYS_USE_MOST]
            self._show_paints()
            for key, attr in ((_DPI_KEY, "_dpi"), (_PIXELS_KEY, "_pixels")):
                try:
                    setattr(self, attr, int(self._store.value(key)))
                except (TypeError, ValueError):
                    pass
            unit = self._store.value(_UNIT_KEY)
            if unit in (DPI, PIXELS):
                self.resolution_unit.setCurrentIndex(self.resolution_unit.findData(unit))
            self._show_resolution()
        finally:
            self._loading = False
        self._show_references()

    # -- Buttons -----------------------------------------------------------
    def _on_abort_clicked(self) -> None:
        # Asked first: the Cancel command is on while this button is, so turning the button off before asking would
        # turn off the command it asks. The window turns it off once the job is told to stop, against a second press
        # while the pipeline reaches its next stage.
        self.abort_requested.emit()

    def set_thumbnail(self, pixmap: QPixmap) -> None:
        """The picture, small, on the Source page."""
        box = self.thumbnail_label.size()
        self.thumbnail_label.setPixmap(pixmap.scaled(box, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    # -- The settings as one value -----------------------------------------
    def snapshot(self) -> DocumentSettings:
        """The settings as the panel shows them: what the document keeps, and what every ``get_`` below reads."""
        return DocumentSettings(
            preset=self.preset_combo.currentText(),
            values={name: control.value() for name, control in self.controls.items()},
            tone=self.tone_combo.currentText(),
            paper=self.paper_combo.currentText(),
            medium=self.medium_combo.currentText(),
            legend=self.legend_combo.currentText(),
            legend_facts=self.legend_facts_check.isChecked(),
            fewest_paints=self.fewest_check.isChecked(),
            colors_from=self.colors_from_combo.currentText(),
            paints=self._paints,
            mix=self.mix_check.isChecked(),
            subject_in_color=self.subject_color_check.isChecked(),
            **{name: check.isChecked() for name, check in self._switches.items()},
            background=self.background_combo.currentText(),
            edges=self.edges_combo.currentText(),
            make=self.make_combo.currentText(),
            look=self.look_combo.currentText(),
            look_colors=self._look_colors,
            always_use=self._always_use,
            strokes=self._strokes,
            edits=self._edits,
            framing=self._framing,
            export=ExportOptions(
                version=self.version_combo.currentData(),
                format=self._format(),
                palette_format=self.palette_combo.currentData(),
                unit=self._unit(),
                dpi=self._dpi,
                pixels=self._pixels,
                tile=self.tile_combo.currentData(),
                overlap_mm=self.overlap_spin.value(),
            ),
        )

    def show_settings(self, snapshot: DocumentSettings) -> None:
        """Show ``snapshot``: every control set to it, then one ``settings_changed`` if that changed anything. The
        sliders show a value to their own step, so the panel's snapshot after may differ from it by that much."""
        self._loading = True
        try:
            preset = snapshot.preset if self.is_preset(snapshot.preset) else CUSTOM  # one's own, since deleted: Custom
            self.preset_combo.setCurrentText(preset)
            self.tone_combo.setCurrentText(snapshot.tone)
            for name, control in self.controls.items():
                control.set_value(snapshot.values[name])
            if preset in difficulty.PRESETS:
                self._show_preset(preset)
            elif preset != CUSTOM:
                # One's own preset may hold other values now (saved again since, or another computer's): the snapshot's
                # own values stand, and if they differ it is Custom, from that preset, as after moving a slider.
                params = self.preset_params(preset)
                if not all(same_value(c.setting, c.value(), getattr(params, f))
                           for f, c in self._difficulty_controls().items()):
                    self._base_preset = preset
                    self.preset_combo.setCurrentText(CUSTOM)
            if snapshot.tone != CUSTOM_TONE:
                self._show_tone(snapshot.tone)
            self.paper_combo.setCurrentText(snapshot.paper)
            self.medium_combo.setCurrentText(snapshot.medium)
            self.legend_combo.setCurrentText(snapshot.legend)
            self.legend_facts_check.setChecked(snapshot.legend_facts)
            self.fewest_check.setChecked(snapshot.fewest_paints)
            self._paints = distinct(snapshot.paints)
            self.colors_from_combo.setCurrentText(snapshot.colors_from)
            self.mix_check.setChecked(snapshot.mix)
            self.subject_color_check.setChecked(snapshot.subject_in_color)
            self._show_paints()
            for name, check in self._switches.items():
                check.setChecked(getattr(snapshot, name))
            self.background_combo.setCurrentText(snapshot.background)
            self.edges_combo.setCurrentText(snapshot.edges)
            self.make_combo.setCurrentText(snapshot.make)
            self.look_combo.setCurrentText(snapshot.look)
            self._look_colors = tuple(snapshot.look_colors)
            self._always_use = tuple(snapshot.always_use)
            self._show_paints()
            self._strokes = snapshot.strokes
            self._edits = snapshot.edits
            self._framing = snapshot.framing
            options = snapshot.export
            self.version_combo.setCurrentIndex(self.version_combo.findData(options.version))
            radio = {PNG: self.png_radio, PDF: self.pdf_radio, SVG: self.svg_radio,
                     PALETTE: self.palette_radio}[options.format]
            radio.setChecked(True)
            self.palette_combo.setCurrentIndex(self.palette_combo.findData(options.palette_format))
            self.tile_combo.setCurrentIndex(0 if options.tile is None else self.tile_combo.findData(options.tile))
            self.overlap_spin.setValue(options.overlap_mm)
            self._dpi, self._pixels = options.dpi, options.pixels
            self.resolution_unit.setCurrentIndex(self.resolution_unit.findData(options.unit))
            # A custom sheet's size can change with the paper staying Custom (an undo): what depends on it, shown again.
            self._show_enablement()
            self._show_references()
            self._show_picture_print()
            self._show_resolution()
        finally:
            self._loading = False
        self._save()
        self.paints_changed.emit()
        self.legend_detail_changed.emit(self.legend_combo.currentText())

    # -- What the pipeline is asked for -------------------------------------
    def get_difficulty_params(self) -> difficulty.DifficultyParams:
        return self.snapshot().difficulty_params()

    def get_page_style(self) -> PageStyle:
        # The grays on their sliders, the tone's unless Custom.
        return self.snapshot().page_style()

    def get_legend_detail(self) -> str:
        """What the legend writes beside each swatch (one of ``legend.LEGEND_DETAILS``)."""
        return self.legend_combo.currentText()

    def get_handling(self) -> Handling:
        return self.snapshot().handling()

    def get_paints(self) -> tuple:
        """The painter's paints the page is to take its colors from: none unless Colors from is My paints."""
        return self.snapshot().paints_used()

    def set_paints(self, paints: tuple) -> None:
        """The paints listed (name, RGB each), kept whether or not the page takes its colors from them."""
        if distinct(paints) != self._paints:
            self.edit_label = translate(
                "controls_panel", "Paints"
            )  # with Colors from, which listing them may switch: one edit
        self._paints = distinct(paints)
        if self._paints and self.colors_from_combo.currentText() != MY_PAINTS and not self._wants_recipes():
            self.colors_from_combo.setCurrentText(MY_PAINTS)  # listing paints is asking for them
        self._show_paints()
        self._save()
        self.paints_changed.emit()

    def strokes(self) -> tuple:
        """The painter's detail strokes, in the order painted."""
        return self._strokes

    def set_strokes(self, strokes: tuple, label: str | None = None) -> None:
        """The detail strokes are ``strokes``: one edit to undo, called ``label`` (else "Detail strokes")."""
        strokes = tuple(strokes)
        if strokes == self._strokes:
            return
        if label is not None:
            self.edit_label = label
        self._strokes = strokes
        self._save()

    def add_stroke(self, stroke) -> None:
        """One more detail stroke, painted over the others."""
        self.set_strokes((*self._strokes, stroke), translate("controls_panel", "Detail Stroke"))

    def edits(self) -> tuple:
        """The painter's region edits, in the order made."""
        return self._edits

    def set_edits(self, edits: tuple, label: str | None = None) -> None:
        """The region edits are ``edits``: one edit to undo, called ``label`` (else "Region edits")."""
        edits = tuple(edits)
        if edits == self._edits:
            return
        if label is not None:
            self.edit_label = label
        self._edits = edits
        self._save()

    def framing(self):
        """How the picture is framed (``core.framing.Framing``)."""
        return self._framing

    def set_framing(self, framing, label: str | None = None) -> None:
        """The picture is framed by ``framing``: one edit to undo, called ``label`` (else "Framing")."""
        if framing == self._framing:
            return
        if label is not None:
            self.edit_label = label
        self._framing = framing
        self._save()

    def add_edit(self, edit, label: str) -> None:
        """One more region edit, made after the others, called ``label`` to undo."""
        self.set_edits((*self._edits, edit), label)

    def colors_from_reason(self) -> str | None:
        """Why the page's colors can't come from the painter's paints with the choices as they are (a look makes
        them), or None if they can."""
        return settings.choice("colors_from").disabled_reason(self._chosen())

    def use_as_paints(self, paints: tuple) -> None:
        """The paints listed become ``paints`` (name, RGB each) and the page takes its colors from them, mixing off, so
        the next page is made in those colors only: one edit to undo (a series of pages in one palette)."""
        self.edit_label = translate("controls_panel", "Use These Colors as My Paints")
        self._paints = distinct(paints)
        self.colors_from_combo.setCurrentText(MY_PAINTS)
        self.mix_check.setChecked(False)
        self._show_paints()
        self._save()
        self.paints_changed.emit()

    def listed_paints(self) -> tuple:
        """The paints listed, (name, RGB) each, whether or not the page takes its colors from them: what the legend's
        recipes are mixed from."""
        return self._paints

    def _show_look_paint(self) -> None:
        """The look's paint button: the paint the look is made with, by name and swatch, while the look takes one."""
        look = self.look_combo.currentText()
        anchors = looks.anchors_for(look, self._look_colors)
        entry = settings.choice("look_colors")
        tips = {looks.ONE_PAINT: (translate("controls_panel", "The paint the page is made with"),),
                looks.DUOTONE: (translate("controls_panel", "The shadows' color"),
                                translate("controls_panel", "The lights' color"))}.get(look, ())
        for index, button in enumerate((self.look_paint_button, self.look_second_button)):
            shown = index < len(anchors)  # beside the look that takes it, not under every other
            button.setEnabled(shown)
            button.setVisible(shown)
            if shown:
                button.setIcon(swatch_icon(tuple(anchors[index][1])))
                button.setText(_paint_text(anchors[index]) + "…")
                if index < len(tips):
                    button.setAccessibleName(tips[index])
                button.setToolTip(f"{tips[index]}. {term(entry.tooltip)}" if index < len(tips) else term(entry.tooltip))

    def look_colors(self) -> tuple:
        """The colors picked for the look, (name, RGB) each, a picked color's name empty."""
        return self._look_colors

    def set_look_colors(self, colors: tuple) -> None:
        """The look is made with ``colors`` ((name, RGB) each): one edit to undo."""
        colors = tuple((name, tuple(rgb)) for name, rgb in colors)
        if colors == self._look_colors:
            return
        self.edit_label = translate("controls_panel", "Look's Colors")
        self._look_colors = colors
        self._show_look_paint()
        self._save()

    def _show_always_use(self) -> None:
        """Always use's button: the colors chosen, by swatch and name, or None."""
        colors = self._always_use
        button = self.always_use_button
        if not colors:
            button.setIcon(QIcon())
            button.setText(translate("controls_panel", "None…"))
            return
        button.setIcon(swatch_icon(tuple(colors[0][1])))
        names = [_paint_text(paint) for paint in colors]
        text = ", ".join(names[:2]) + (translate("controls_panel", " and {0} more").format(len(names) - 2)
                                       if len(names) > 2 else "")
        button.setText(text + "…")

    def always_use(self) -> tuple:
        """The colors the page always has with Colors from: The picture, (name, RGB) each, a picked one's name
        empty."""
        return self._always_use

    def set_always_use(self, colors: tuple) -> None:
        """The page always has ``colors`` ((name, RGB) each, at most ``ALWAYS_USE_MOST``): one edit to undo."""
        colors = tuple((name, tuple(int(c) for c in rgb)) for name, rgb in colors)[: settings.ALWAYS_USE_MOST]
        if colors == self._always_use:
            return
        self.edit_label = translate("controls_panel", "Always Use")
        self._always_use = colors
        self._show_always_use()
        self._save()

    def _pick_always_use(self) -> None:
        """A menu of the colors the page always has, each to take off, and of those to add: the paints listed, each
        sample kit's, or a color picked."""
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog, QMenu

        from tessellatum.core import paint_kits

        menu = QMenu(self)
        current = list(self._always_use)
        held = {tuple(rgb) for _name, rgb in current}
        full = len(current) >= settings.ALWAYS_USE_MOST

        def toggle(paint) -> None:
            rgb = tuple(paint[1])
            if rgb in held:
                self.set_always_use(tuple(p for p in current if tuple(p[1]) != rgb))
            else:
                self.set_always_use(tuple(current) + (paint,))

        def add(target: QMenu, paint) -> None:
            action = target.addAction(swatch_icon(tuple(paint[1])), _paint_text(paint))
            action.setCheckable(True)
            action.setChecked(tuple(paint[1]) in held)
            action.setEnabled(tuple(paint[1]) in held or not full)
            action.triggered.connect(lambda _checked=False, p=paint: toggle(p))

        if current:
            menu.addSection(translate("controls_panel", "Always used (click to take off)"))
            for paint in current:
                add(menu, paint)
        if self._paints:
            menu.addSection(translate("controls_panel", "My paints"))
            for paint in self._paints:
                add(menu, paint)
        menu.addSection(translate("controls_panel", "Sample kits"))
        for kit in paint_kits.KITS:
            sub = menu.addMenu(kit.name)
            for paint in kit.paints:
                add(sub, paint)
        menu.addSeparator()
        other = menu.addAction(translate("controls_panel", "Pick a Color…"))
        other.setEnabled(not full)

        def pick() -> None:
            color = QColorDialog.getColor(QColor(128, 128, 128), self, translate("controls_panel", "Always Use"))
            if color.isValid():
                toggle(("", (color.red(), color.green(), color.blue())))

        other.triggered.connect(pick)
        none = menu.addAction(translate("controls_panel", "Use None"))
        none.setEnabled(bool(current))
        none.triggered.connect(lambda: self.set_always_use(()))
        button = self.always_use_button
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def _pick_look_paint(self, index: int = 0) -> None:
        """A menu of the colors the look's ``index``th can be: the paints listed, each sample kit's, or a color
        picked."""
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog, QMenu

        from tessellatum.core import paint_kits

        menu = QMenu(self)
        current = looks.anchors_for(self.look_combo.currentText(), self._look_colors)
        index = min(index, max(0, len(current) - 1))

        def chosen(paint) -> None:
            colors = list(current) or [paint]
            colors[index] = paint
            self.set_look_colors(tuple(colors))

        def add(target: QMenu, paint) -> None:
            action = target.addAction(swatch_icon(tuple(paint[1])), _paint_text(paint))
            action.setCheckable(True)
            action.setChecked(bool(current) and tuple(current[index][1]) == tuple(paint[1]))
            action.triggered.connect(lambda _checked=False, p=paint: chosen(p))

        if self._paints:
            menu.addSection(translate("controls_panel", "My paints"))
            for paint in self._paints:
                add(menu, paint)
        menu.addSection(translate("controls_panel", "Sample kits"))
        for kit in paint_kits.KITS:
            sub = menu.addMenu(kit.name)
            for paint in kit.paints:
                add(sub, paint)
        menu.addSeparator()
        other = menu.addAction(translate("controls_panel", "Pick a Color…"))
        other.setToolTip(translate("controls_panel", "Any color: no tube, so the legend has no recipes"))

        def pick() -> None:
            start = QColor(*current[index][1]) if current else QColor(*looks.DEFAULT_PAINT[1])
            color = QColorDialog.getColor(start, self, translate("controls_panel", "Look's Colors"))
            if color.isValid():
                chosen(("", (color.red(), color.green(), color.blue())))

        other.triggered.connect(pick)
        button = self.look_second_button if index == 1 else self.look_paint_button
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def _wants_recipes(self) -> bool:
        return self.legend_combo.currentText() == NAME_RECIPE

    def edit_paints(self) -> None:
        """Ask for the paints in their dialog."""
        from tessellatum.gui.paints_dialog import PaintsDialog

        dialog = PaintsDialog(self._paints, self)
        if dialog.exec():
            self.set_paints(dialog.paints())

    def _on_colors_from_changed(self) -> None:
        if self.colors_from_combo.currentText() == MY_PAINTS and not self._paints and not self._loading:
            self.edit_paints()
        self._show_paints()
        self._save()

    def _on_mix_changed(self) -> None:
        self._show_paints()
        self._save()

    def _on_switch_changed(self) -> None:
        self._show_enablement()
        self._show_references()  # the difficulty's words follow what the page is made as
        self._show_glass_pieces()
        self._save()

    def _glass_handling(self) -> Handling:
        """What the page's pieces are held to, as the sidebar shows it (see ``pipeline.piece_params``)."""
        return Handling(
            make=self.make_combo.currentText(), narrowest_piece_mm=self.controls["narrowest_piece_mm"].value(),
            smallest_piece_mm2=self.controls["smallest_piece_mm2"].value(), loop_mm=self.controls["loop_mm"].value(),
        )

    def _show_glass_pieces(self) -> None:
        """The Glass pieces section open while the page is made as Stained glass, the Needle section while it is made as
        Punch needle, and folded otherwise: each opens or folds as Make changes, and a painter's own fold or opening
        stays until it does."""
        made = self.make_combo.currentText()
        if made != self._made_as:
            self._made_as = made
            self.sections["Glass pieces"].toggle.setChecked(made == GLASS)
            self.sections["Needle"].toggle.setChecked(made == PUNCH)

    def _on_look_changed(self) -> None:
        self._show_paints()  # a look makes its own colors: Colors from and mixing stand aside, but for its subject's
        self._save()

    def _chosen(self) -> dict:
        """The choices the registry's enablement reads, as shown (see ``Setting.disabled_reason``)."""
        return {
            "paper": self.paper_combo.currentText(),
            "medium": self.medium_combo.currentText(), "colors_from": self.colors_from_combo.currentText(),
            "mix_paints": self.mix_check.isChecked(), "look": self.look_combo.currentText(),
            "edges": self.edges_combo.currentText(), "make": self.make_combo.currentText(),
            "legend_detail": self.legend_combo.currentText(),
            "subject_in_color": self.subject_color_check.isChecked(),
            **{name: check.isChecked() for name, check in self._switches.items()},
        }

    def _show_enablement(self) -> None:
        """Every setting that means nothing with the choices as they are turned off, its reason first in its
        tooltip: the darkest black on a screen, the mixing settings without My paints and Mix, the faces', line
        art's and text's settings without their switches."""
        chosen = self._chosen()
        screen = chosen["medium"] == difficulty.SCREEN_MEDIUM
        said: set[tuple] = set()  # a reason is said once in a section, under the first field it turns off
        for name, control in self.controls.items():
            tip = term(control.setting.tooltip)
            if name == "palette_margin_de00" and screen:
                tip += " " + (
                    translate(
                        "controls_panel",
                        "Coloring on a screen, the page keeps its colors at most {0:g} "
                        "ΔE00 apart, whatever this says.",
                    ).format(difficulty.SCREEN_MARGIN_DE00)
                )
            reason = control.setting.disabled_reason(chosen)
            where = (control.setting.category, self.section_key(control.setting), reason)
            control.set_disabled_reason(reason, say=where not in said)  # said under it, not only in its tooltip
            said.add(where)
            control.setToolTip(tip if reason is None else f"{term(reason)} {tip}")
        mix = settings.choice("mix_paints")
        reason = mix.disabled_reason(chosen)
        self.mix_check.setEnabled(reason is None)
        self.mix_check.setToolTip(term(mix.tooltip) if reason is None else f"{term(reason)} {term(mix.tooltip)}")
        fewest = settings.choice("fewest_paints")
        reason = fewest.disabled_reason(chosen)
        self.fewest_check.setEnabled(reason is None)
        self.fewest_check.setToolTip(term(fewest.tooltip) if reason is None else f"{term(reason)} {term(fewest.tooltip)}")
        always = settings.choice("always_use")
        reason = always.disabled_reason(chosen)
        self.always_use_button.setEnabled(reason is None)
        self.always_use_button.setToolTip(
            term(always.tooltip) if reason is None else f"{term(reason)} {term(always.tooltip)}")
        in_color = settings.choice("subject_in_color")
        reason = in_color.disabled_reason(chosen)
        self.subject_color_check.setEnabled(reason is None)
        self.subject_color_check.setToolTip(
            term(in_color.tooltip) if reason is None else f"{term(reason)} {term(in_color.tooltip)}")
        background = settings.choice("background")
        reason = background.disabled_reason(chosen)
        self.background_combo.setEnabled(reason is None)
        self.background_combo.setToolTip(
            term(background.tooltip) if reason is None else f"{term(reason)} {term(background.tooltip)}"
        )

    def _show_paints(self) -> None:
        # Mixing, and its two thresholds, only mean something when the colors come from the paints.
        self._show_enablement()
        self._show_look_paint()
        self._show_always_use()
        count = len(self._paints)
        self.paints_button.setText(
            translate("controls_panel", "Paints ({count})…").format(count=count)
            if count
            else translate("controls_panel", "Paints…")
        )
        reason = settings.choice("colors_from").disabled_reason(self._chosen())
        self.colors_from_combo.setEnabled(reason is None)
        if reason is not None:
            self.colors_from_combo.setToolTip(f"{term(reason)} {term(COLORS_FROM_TOOLTIP)}")
        elif self.colors_from_combo.currentText() == MY_PAINTS and not self._paints:
            self.colors_from_combo.setToolTip(translate("controls_panel", "No paints listed: the colors come from "
                                                                          "the picture. ") + term(COLORS_FROM_TOOLTIP))
        else:
            self.colors_from_combo.setToolTip(term(COLORS_FROM_TOOLTIP))

    def get_output_format(self) -> str:
        """"PNG", "PDF", "SVG", or "Palette": the legend's colors as a palette file (see ``get_palette_format``)."""
        return self.snapshot().export.format

    def _tiles_text(self) -> str:
        """What a tiled PDF is printed on: how many sheets, if the picture is known."""
        sheet = tiling.tile_sheet(self.tile_combo.currentData())
        overlap = self.overlap_spin.value()
        if self._picture_size is None:
            return translate("controls_panel", "The PDF prints the page over sheets of {sheet}, overlapping by "
                                               "{overlap:g} mm.").format(sheet=sheet.name, overlap=overlap)
        printed = print_scale(self._picture_size, self._paper()).printed_size_mm
        if tiling.fits_one_sheet(printed, sheet):
            return translate("controls_panel", "The page fits on one sheet of {sheet}: it needs no tiling.").format(
                sheet=sheet.name)
        grid = tiling.tile_grid(printed, sheet, overlap)
        return translate("controls_panel", "The PDF prints the page over {0} sheets of {sheet}, {columns} × {rows}, "
                                           "overlapping by {overlap:g} mm.").format(
            grid.count, sheet=sheet.name, columns=grid.columns, rows=grid.rows, overlap=overlap)

    def _format(self) -> str:
        for radio, fmt in ((self.palette_radio, PALETTE), (self.pdf_radio, PDF), (self.svg_radio, SVG)):
            if radio.isChecked():
                return fmt
        return PNG

    def get_palette_format(self) -> str:
        """The palette file's suffix: one of ``swatches.FORMATS``."""
        return self.palette_combo.currentData()

    def get_export_version(self) -> Version:
        return self.version_combo.currentData()

    # -- The PNG's resolution ------------------------------------------------
    def set_picture_size(self, size: tuple[int, int] | None, name: str = "") -> None:
        """The picture's pixels (width, height), whose shape sets how large the page prints, or None; ``name``, its
        file's, shown with it on the Source page."""
        self._picture_size = size
        self.picture_label.setText(
            ""
            if size is None
            else translate("controls_panel", "{0}{1:,} × {2:,} px").format(
                name + ': ' if name else '', size[0], size[1]
            )
        )
        if size is None:
            self.thumbnail_label.setPixmap(QPixmap())
            self.thumbnail_label.setText(translate("controls_panel", "No picture open"))
        self.set_picture_reading(None)
        self._show_picture_print()
        self._show_resolution()

    def set_picture_reading(self, line_art: bool | None) -> None:
        """What the last preview made of the picture: line art (True), a picture of colors (False), or not made yet."""
        self._picture_reading = line_art
        if line_art is None:
            text = "" if self._picture_size is None else translate("controls_panel", "Generate a preview to see "
                                                                                     "how the picture is read.")
        elif line_art:
            text = translate("controls_panel", "Read as line art: its own ink is printed, and its areas are "
                                               "painted between the lines.")
        else:
            text = translate("controls_panel", "Read as a picture of colors: its regions are drawn from the "
                                               "colors.")
        self.picture_reading_label.setText(text)

    def _show_picture_print(self) -> None:
        """How large the picture prints on the paper chosen, and at how many of its pixels an inch."""
        size = self._picture_size
        if size is None:
            self.picture_print_label.setText("")
            return
        paper = self._paper()
        scale = print_scale(size, paper)
        width_mm, height_mm = scale.printed_size_mm
        self.picture_print_label.setText(
            translate("controls_panel", "Prints {width_mm:.0f} × {height_mm:.0f} mm on {paper}, at {dpi:.0f} of its "
                                        "pixels an inch.")
            .format(dpi=scale.dpi, width_mm=width_mm, height_mm=height_mm, paper=difficulty.sheet_name(paper))
        )

    def set_export_dpi(self, dpi: float) -> None:
        """Draw the PNG at ``dpi``, shown in dots per inch."""
        self._dpi = round(dpi)
        self.resolution_unit.blockSignals(True)
        self.resolution_unit.setCurrentIndex(self.resolution_unit.findData(DPI))
        self.resolution_unit.blockSignals(False)
        self._show_resolution()
        self._save()

    def get_export_resolution(self) -> tuple[str, int]:
        """The PNG's resolution as asked for: (``DPI``, dots per inch) or (``PIXELS``, pixels along the long edge)."""
        return self._unit(), self.resolution_spin.value()

    def get_export_dpi(self, printed_long_mm: float | None = None) -> float:
        """The dots per inch the PNG is drawn at, on a page ``printed_long_mm`` long on paper (by default, the
        picture's): as asked, or for a size in pixels, what puts that many along the long edge."""
        if self._unit() == DPI:
            return float(self.resolution_spin.value())
        long_mm = printed_long_mm if printed_long_mm is not None else self._printed_long_mm()
        return self.resolution_spin.value() * MM_PER_INCH / long_mm

    def _unit(self) -> str:
        return self.resolution_unit.currentData()

    def _printed_long_mm(self) -> float:
        """How long the page prints along its long edge: the picture's shape on the paper, or with no picture the
        paper's printable area."""
        paper = self._paper()
        if self._picture_size is None:
            return max(paper.printable_mm())
        return max(print_scale(self._picture_size, paper).printed_size_mm)

    def resolution_capped(self) -> bool:
        """Whether the resolution asked for is more than a PNG takes on this page, and held to the most it does."""
        most_dpi = int((export.MAX_RASTER_LONG_EDGE - 0.5) * MM_PER_INCH / self._printed_long_mm())
        if self._unit() == DPI:
            return self._dpi > most_dpi
        return self.resolution_spin.value() == export.MAX_RASTER_LONG_EDGE

    def _on_unit_changed(self) -> None:
        # The other mode starts at what the shown one asked for; loaded, at what it was kept at.
        long_mm = self._printed_long_mm()
        if self._loading:
            pass
        elif self._unit() == PIXELS:
            self._pixels = round(long_mm * self._dpi / MM_PER_INCH)
        else:
            self._dpi = round(self._pixels * MM_PER_INCH / long_mm) if self._pixels else self._dpi
        self._show_resolution()
        self._save()

    def _on_resolution_edited(self) -> None:
        if self._unit() == DPI:
            self._dpi = self.resolution_spin.value()
        else:
            self._pixels = self.resolution_spin.value()
        self._show_resolution()
        self._save()

    def _on_medium_changed(self) -> None:
        # On a screen there is no darkest black on paper: its slider stands aside. The color margin is capped there,
        # which the margin's and the levels' tooltips say.
        medium = self.medium_combo.currentText()
        screen = medium == difficulty.SCREEN_MEDIUM
        self._show_enablement()  # the darkest black off, the margin's tooltip saying its cap
        self.screen_hint.setVisible(screen)
        self.medium_hint.setVisible(screen)
        self._show_preset_tooltips()
        self._save()

    def _on_fewest_changed(self) -> None:
        self._save()
        if not self._loading:
            self.paints_changed.emit()  # the recipes mixed again, from fewer paints or all

    def _on_legend_changed(self, detail: str) -> None:
        self._show_enablement()  # Fewest paints, only with recipes
        self._save()
        if not self._loading:
            self.legend_detail_changed.emit(detail)

    def _choice_default(self, name: str):
        """The choice ``name``'s default here: the registry's, but for the paper the system's own (``default_paper``)."""
        return self._default_paper if name == "paper" else settings.choice(name).default

    def _paper(self) -> PaperFormat:
        """The sheet chosen: a named paper, or Custom at the size in its fields."""
        name = self.paper_combo.currentText()
        if name == CUSTOM_PAPER:
            return custom_paper(self.controls["custom_width_mm"].value(), self.controls["custom_height_mm"].value())
        return PAPERS[name]

    def _on_print_changed(self) -> None:
        if hasattr(self, "controls"):
            self._show_enablement()
            self._show_preset_tooltips()
            self._show_references()
        self._show_picture_print()
        self._show_resolution()
        self._save()

    def _show_resolution(self) -> None:
        self._show_resolution_box()
        self.export_options_changed.emit()  # what the export writes, as it depends on the paper and the picture too

    def _show_resolution_box(self) -> None:
        """The resolution's box in its mode, within what a PNG takes on this page (see ``export.MAX_RASTER_LONG_EDGE``),
        and what it comes to: the file's pixels and the dpi."""
        long_mm = self._printed_long_mm()
        most_dpi = int((export.MAX_RASTER_LONG_EDGE - 0.5) * MM_PER_INCH / long_mm)
        spin = self.resolution_spin
        spin.blockSignals(True)
        if self._unit() == DPI:
            spin.setRange(MIN_DPI, most_dpi)
            spin.setSingleStep(25)
            spin.setValue(self._dpi)  # within the range: the most this paper takes, if more was asked
            dpi = float(spin.value())
        else:
            spin.setRange(MIN_PIXELS, export.MAX_RASTER_LONG_EDGE)
            spin.setSingleStep(100)
            if self._pixels is None:
                self._pixels = round(long_mm * self._dpi / MM_PER_INCH)
            spin.setValue(self._pixels)
            dpi = spin.value() * MM_PER_INCH / long_mm
        spin.blockSignals(False)
        png = self.png_radio.isChecked()
        palette = self.palette_radio.isChecked()
        for widget in (spin, self.resolution_unit, *self.dpi_buttons.values()):
            widget.setEnabled(png)
        self.palette_combo.setEnabled(palette)
        self.version_combo.setEnabled(not palette)
        pdf = self.pdf_radio.isChecked()
        self.tile_combo.setEnabled(pdf)
        tiled = pdf and self.tile_combo.currentData() is not None
        for widget in (self.overlap_spin, self.overlap_label):
            widget.setEnabled(tiled)
        if palette:
            self.resolution_readout.setText(translate("controls_panel", "The palette holds the legend's colors, "
                                                                        "named as on the legend."))
            return
        if self.svg_radio.isChecked():
            self.resolution_readout.setText(translate("controls_panel", "The SVG is vector art at the page's printed "
                                                                        "size, its regions as shapes to color in."))
            return
        if tiled:
            self.resolution_readout.setText(self._tiles_text())
            return
        if not png:
            self.resolution_readout.setText(translate("controls_panel", "The PDF is vector art: it prints sharp "
                                                                        "at any size."))
            return
        sheet = self._paper()
        paper = difficulty.sheet_name(sheet)
        if self._picture_size is None:
            text = translate("controls_panel", "{0:,} px along the long edge at {dpi:.0f} dpi on {paper}.").format(
                round(long_mm * dpi / MM_PER_INCH), dpi=dpi, paper=paper
            )
        else:
            printed = print_scale(self._picture_size, sheet).printed_size_mm
            width, height = (max(1, round(mm * dpi / MM_PER_INCH)) for mm in printed)
            text = translate(
                "controls_panel", "{width:,} × {height:,} px ({0:.0f} Mpx) at {dpi:.0f} dpi on " "{paper}."
            ).format(width * height / 1e6, width=width, height=height, dpi=dpi, paper=paper)
        capped = self.resolution_capped()
        if capped:
            text += " " + translate("controls_panel", "The most a PNG takes: {0:,} px along a side.").format(
                export.MAX_RASTER_LONG_EDGE
            )
        self.resolution_readout.setText(text)

    def set_busy(self, busy: bool, cancellable: bool = True) -> None:
        """Busy, or not: while busy the progress row shows, and the buttons that start something are off. A step that
        can't be ``cancellable`` shows a busy bar with no percentage and no abort."""
        self.progress_row.setVisible(busy)
        self.progress_bar.setRange(0, 100 if cancellable else 0)
        self.progress_label.setVisible(cancellable)
        if busy:
            self.progress_bar.setValue(0)
            self.progress_label.setText(translate("controls_panel", "0%"))
            self.abort_button.setEnabled(cancellable)
        self.generate_button.setEnabled(not busy)
        self.export_button.setEnabled(not busy and self.export_button.property("hasResult") is True)
        self.open_button.setEnabled(not busy)

    def set_progress(self, percent: int) -> None:
        percent = max(0, min(100, percent))
        self.progress_bar.setValue(percent)
        self.progress_label.setText(translate("controls_panel", "{percent}%").format(percent=percent))

    def set_export_enabled(self, enabled: bool) -> None:
        self.export_button.setProperty("hasResult", enabled)
        self.export_button.setEnabled(enabled)
