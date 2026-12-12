"""The app's commands, each one ``QAction``: its text, icon, tooltip, shortcut and menu, in one place.

The menu bar, the keyboard and the buttons all trigger the same action, so a command can't work from one and not
another, and its enablement shows everywhere at once. Shortcuts use the platform's standard keys where Qt has one
(Open, Quit, Zoom In/Out), so they read Cmd on macOS. Later tasks add their commands here (undo, projects, recent
files, paste, focus mode, preferences); this holds the ones the app has.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QT_TRANSLATE_NOOP, QObject
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QMenuBar, QWidget

from tessellatum.core import settings
from tessellatum.core.painting import Version
from tessellatum.gui import theme, vision
from tessellatum.gui.theme import icons
from tessellatum.gui.preview_widget import (
    COMPARE_OFF,
    ORIGINAL,
    ORIGINAL_DESCRIPTION,
    PREVIOUS,
    SIDE_BY_SIDE,
    SPLIT_HORIZONTAL,
    SPLIT_VERTICAL,
    view_description,
    view_name,
)
from tessellatum.gui.theme.tokens import COLORS, LIGHT
from tessellatum.gui.i18n import translate


@dataclass(frozen=True)
class Command:
    id: str
    text: str  # with its mnemonic (&)
    menu: str  # the menu it sits in
    tip: str = ""
    icon: str | None = None  # a key of ``theme.icons.NAMES``
    keys: tuple = ()  # QKeySequence.StandardKey members or strings, the first shown in the menu
    checkable: bool = False
    role: QAction.MenuRole = QAction.NoRole
    submenu: str = ""  # a submenu of ``menu`` it sits in instead, by title


FILE, EDIT, VIEW, GENERATE, HELP = "&File", "&Edit", "&View", "&Generate", "&Help"
MENUS = (FILE, EDIT, VIEW, GENERATE, HELP)
COMPARE_MENU = "Co&mpare"
BRUSH_MENU = QT_TRANSLATE_NOOP("actions", "Detail &Brush")
VISION_MENU = QT_TRANSLATE_NOOP("actions", "Color &Vision")
REGIONS_MENU = QT_TRANSLATE_NOOP("actions", "Re&gions")
COLORS_MENU = QT_TRANSLATE_NOOP("actions", "Co&lors")
# The views a comparison can be with, by the key of their command.
COMPARE_WITH = {**{v.name.lower(): v for v in Version}, "original": ORIGINAL, "previous": PREVIOUS}

# The versions' shortcuts: Ctrl+1 to Ctrl+3 as they always were, the Original Ctrl+4, the lines and the values, added
# later, Ctrl+5 and Ctrl+6; and the mnemonics of those two, where L is Reset Layout's and V Color Vision's.
VERSION_KEYS = {
    Version.PAGE: "Ctrl+1", Version.COMPLETED: "Ctrl+2", Version.TINTED: "Ctrl+3", Version.LINES: "Ctrl+5",
    Version.VALUES: "Ctrl+6",
}
VERSION_LABELS = {Version.LINES: "Li&nes", Version.VALUES: "Valu&es"}

COMMANDS = (
    Command("open", "&Open…", FILE, "Open a picture to make a page of, or a project saved before", "open",
            (QKeySequence.Open,)),
    Command("save", "&Save Project", FILE, "Save the picture and its settings as a project, to open again later", "save",
            (QKeySequence.Save,)),
    Command("save_as", "Save Project &As…", FILE, "Save the picture and its settings as a new project",
            keys=(QKeySequence.SaveAs, "Ctrl+Shift+S")),
    Command("export", "&Export…", FILE, "Save the page as a PNG, a PDF or a palette file", "export", ("Ctrl+E",)),
    Command("close", "&Close", FILE, "Close the picture and its project", keys=("Ctrl+W", QKeySequence.Close)),
    Command("quit", "&Quit", FILE, "Close Tessellatum", "quit", (QKeySequence.Quit,), role=QAction.QuitRole),
    Command("undo", "&Undo", EDIT, "Undo the last change to the settings or the picture", "undo", (QKeySequence.Undo,)),
    Command("redo", "&Redo", EDIT, "Redo what was undone", "redo", (QKeySequence.Redo, "Ctrl+Shift+Z")),
    Command("paste", "&Paste Picture", EDIT, "Open the picture copied, or the picture or project whose file was copied",
            "paste", (QKeySequence.Paste,)),
    Command("frame_picture", "Fra&me Picture…", EDIT, "Crop, turn, mirror or straighten the picture before its "
            "page is made; the picture itself is kept as it is", "crop", ("Ctrl+Shift+C",)),
    Command("find", "&Find Setting…", EDIT, "Search the settings by name or by what they do", "search", ("Ctrl+F",)),
    Command("preferences", "&Preferences…", EDIT, "How the app looks and works: theme, scale, units, the results kept",
            "settings", (QKeySequence.Preferences, "Ctrl+,"), role=QAction.PreferencesRole),
    Command("reset", "&Reset All Settings", EDIT, "Put every setting back to its default, and the difficulty to Medium",
            "reset"),
    # The detail brush: painted on the canvas, over a photograph or painting, to give the page more detail there or
    # less (see ``core.strokes``).
    Command("brush_more", "&More Detail", EDIT, "Paint where the page should have more detail: each stroke over a "
            "place gives it more, up to a limit; Space or the middle button still pans", "detail_more",
            ("Ctrl+Shift+M",), checkable=True, submenu=BRUSH_MENU),
    Command("brush_simpler", "&Simpler", EDIT, "Paint where the page should be simpler, with fewer, larger regions: "
            "each stroke over a place makes it simpler, up to a limit; Space or the middle button still pans",
            "detail_simpler", ("Ctrl+Shift+L",), checkable=True, submenu=BRUSH_MENU),
    Command("brush_erase", "&Eraser", EDIT, "Paint over strokes to take them away there, back to the detail the app "
            "chose and the subject it cut out; Space or the middle button still pans", "eraser", ("Ctrl+Shift+E",),
            checkable=True, submenu=BRUSH_MENU),
    # With Background: Leave blank, the cut by hand: what the page keeps and paints, and what it leaves blank.
    Command("brush_keep", "&Keep", EDIT, "Paint over what belongs to the subject but was left blank: the page keeps "
            "and paints it; Space or the middle button still pans", "keep", checkable=True, submenu=BRUSH_MENU),
    Command("brush_blank", "&Blank", EDIT, "Paint over what was kept but isn't the subject: the page leaves it blank; "
            "Space or the middle button still pans", "blank", checkable=True, submenu=BRUSH_MENU),
    # [ and ] on the canvas, while the brush is on: keys that type, so no command's (see ``PreviewWidget``).
    Command("brush_smaller", "S&maller Brush", EDIT,
            "Make the detail brush smaller (the left bracket key on the canvas)", submenu=BRUSH_MENU),
    Command("brush_larger", "&Larger Brush", EDIT,
            "Make the detail brush larger (the right bracket key on the canvas)", submenu=BRUSH_MENU),
    Command("clear_strokes", "&Clear Detail Strokes", EDIT, "Take away every stroke of the detail brush",
            submenu=BRUSH_MENU),
    # The region edits (see ``core.edits``): the region tools, on the canvas (their island: ``gui.regions_island``),
    # then the region picked, changed from the keyboard.
    Command("recolor_tool", "Recolor &Tool", EDIT, "Click a region, or drag across several, to paint them in the "
            "color chosen on the region tools; Shift+click a region to paint every region of its color; Alt+click a "
            "region to take its color; Space or the middle button still pans", "recolor", checkable=True,
            submenu=REGIONS_MENU),
    Command("merge_tool", "Merge T&ool", EDIT, "Drag from a region into a region beside it to join the first to "
            "the second, in its color: the region it would join is outlined as you drag; Shift+drag from a region to "
            "any region of another color to merge its whole color into that one; Space or the middle button still "
            "pans", "merge", checkable=True, submenu=REGIONS_MENU),
    Command("split_region", "&Split Region", EDIT, "Draw a line across a region to cut it in two along it (drawing "
            "it needs a mouse, pen or touch); Space or the middle button still pans", "split", checkable=True,
            submenu=REGIONS_MENU),
    Command("erase_edits", "&Eraser", EDIT, "Paint over the page to take away the region edits made there ([ and ] "
            "on the canvas size it); Space or the middle button still pans", "eraser", checkable=True,
            submenu=REGIONS_MENU),
    Command("show_edits", "Sho&w Edits", EDIT, "While the region tools are on, outline the regions you've edited "
            "and ring each edit not made; rest the pointer on a ring to see why", "show", checkable=True,
            submenu=REGIONS_MENU),
    Command("recolor_region", "&Recolor Region…", EDIT, "Paint the region picked in another color: one of the "
            "legend's, or a color of your own", submenu=REGIONS_MENU),
    Command("merge_region", "&Merge Region…", EDIT, "Join the region picked to a region beside it, in that region's "
            "color", submenu=REGIONS_MENU),
    Command("merge_into_neighbor", "Merge into &Neighbor", EDIT, "Join the region picked to the region beside it "
            "that it shares the most edge with, in that region's color", submenu=REGIONS_MENU),
    Command("clear_edits", "&Clear Region Edits", EDIT, "Take away every edit of the regions", submenu=REGIONS_MENU),
    # The legend's colors (palette-tools).
    Command("use_colors_as_paints", "&Use These Colors as My Paints", EDIT, "Make the page's colors your paints, and take the colors of the pages you make next from them: one palette for a series", submenu=COLORS_MENU),
    Command("change_color", "&Change Color…", EDIT, "Paint every region of the color picked in the palette in another "
            "color, its legend number kept: one of your paints or a color of your own; one within the color margin of "
            "another legend color merges into it", submenu=COLORS_MENU),
    Command("merge_color", "&Merge Color Into…", EDIT, "Make every region of the color picked in the palette another "
            "legend color: the legend is a color shorter, and no line divides the color they join", submenu=COLORS_MENU),
    Command("generate", "&Generate Preview", GENERATE, "Make the page with the settings as they are", "generate",
            ("Ctrl+Return", "F5")),
    Command("cancel", "&Cancel", GENERATE, "Stop making the page", "cancel", ("Esc",)),
    *(Command(f"show_{v.name.lower()}", VERSION_LABELS.get(v, f"&{v.value}"), VIEW, v.description, None,
              (VERSION_KEYS[v],), checkable=True)
      for v in Version),
    Command("show_original", "O&riginal", VIEW, ORIGINAL_DESCRIPTION, None, ("Ctrl+4",), checkable=True),
    Command("zoom_in", "Zoom &In", VIEW, "Zoom in; the mouse wheel zooms too", "zoom_in", (QKeySequence.ZoomIn, "Ctrl+=")),
    Command("zoom_out", "Zoom &Out", VIEW, "Zoom out; the mouse wheel zooms too", "zoom_out", (QKeySequence.ZoomOut,)),
    Command("fit", "&Fit Page", VIEW, "The whole page in the window", "fit", ("Ctrl+0",)),
    Command("actual_pixels", "&100%", VIEW, "A pixel of the page as it prints on a pixel of the screen",
            "actual_size", ("Ctrl+Alt+0",)),
    Command("print_size", "&Print Size", VIEW,
            "The page as large as on paper: approximate, by the size the screen reports"),
    Command("rulers", "R&ulers", VIEW, "Rulers along the canvas, in millimeters or inches on paper", None,
            ("Ctrl+R",), checkable=True),
    Command("grid", "&Grid", VIEW, "A grid over the page, every centimeter (or inch) on paper", None, ("Ctrl+'",),
            checkable=True),
    Command("page_bounds", "Page &Bounds", VIEW, "The sheet the page prints on, and its margins", checkable=True),
    Command("without_edits", "Page &Without Edits", VIEW, "The page as it is without your region edits, to see what "
            "they changed; holding \\ on the canvas shows it too, until you let go", checkable=True),
    Command("detail_areas", "&Detail Areas", VIEW, "Where the page has more detail (the faces and subject found, and "
            "the detail brush's strokes) and where it is simpler, tinted over the page", None, ("Ctrl+Shift+A",),
            checkable=True),
    Command("compare_off", "&No Comparison", VIEW, "One view of the page", checkable=True, submenu=COMPARE_MENU),
    Command("compare_side", "&Side by Side", VIEW, "Two views of the page side by side, moving together",
            checkable=True, submenu=COMPARE_MENU),
    Command("compare_split", "Split &Left and Right", VIEW,
            "The view compared with past a divider up the page; drag the divider to move it", checkable=True,
            submenu=COMPARE_MENU),
    Command("compare_split_h", "Split &Top and Bottom", VIEW,
            "The view compared with past a divider across the page; drag the divider to move it", checkable=True,
            submenu=COMPARE_MENU),
    *(Command(f"compare_with_{key}", f"With {view_name(view)}", VIEW, view_description(view), checkable=True,
              submenu=COMPARE_MENU) for key, view in COMPARE_WITH.items()),
    # The canvas as seen with another color vision: on the screen only, never in a file (see ``gui.vision``).
    *(Command(f"vision_{mode}", f"&{vision.NAMES[mode]}", VIEW, vision.DESCRIPTIONS[mode], checkable=True,
              submenu=VISION_MENU) for mode in vision.MODES),
    *(Command(f"activity_{category.lower()}", f"&{category} Settings", VIEW, f"Show the {category} settings",
              category.lower(), (f"Ctrl+Shift+{i}",), checkable=True)
      for i, category in enumerate(settings.CATEGORIES, start=1)),
    Command("activity_analysis", "&Analysis", VIEW, "Show the page's analysis: its measures, issues and overlays",
            "analysis", (f"Ctrl+Shift+{len(settings.CATEGORIES) + 1}",), checkable=True),
    Command("toggle_sidebar", "&Sidebar", VIEW, "Show or hide the settings sidebar", "left_panel", ("Ctrl+B",),
            checkable=True),
    Command("toggle_inspector", "&Inspector", VIEW, "Show or hide the inspector: the page's colors", "right_panel",
            ("Ctrl+Alt+B",), checkable=True),
    Command("toggle_diagnostics", "&Diagnostics", VIEW,
            "Show or hide the log: what the app did, how long it took, and its warnings and errors", None,
            ("Ctrl+Shift+D",), checkable=True),
    Command("focus_mode", "F&ocus Mode", VIEW, "Hide every panel around the page; Esc brings them back", "focus",
            ("Ctrl+Shift+F",), checkable=True),
    Command("reset_layout", "Reset &Layout", VIEW, "Put the panels back where they start"),
    *(Command(f"theme_{mode.lower()}", f"&{mode}", VIEW, f"The {mode.lower()} appearance" if mode != theme.SYSTEM
              else "The system's appearance, following it as it changes", checkable=True) for mode in theme.MODES),
    Command("shortcuts", "&Keyboard Shortcuts", HELP, "Every command's keys, and the keys that work in one place",
            "shortcuts", ("Ctrl+/",)),
    Command("about", "&About Tessellatum", HELP, "Its version and licenses", "info", role=QAction.AboutRole),
)
COMMAND_IDS = tuple(command.id for command in COMMANDS)
VERSION_ACTIONS = {**{v: f"show_{v.name.lower()}" for v in Version}, ORIGINAL: "show_original"}
GUIDE_ACTIONS = ("rulers", "grid", "page_bounds")
COMPARE_ACTIONS = {COMPARE_OFF: "compare_off", SIDE_BY_SIDE: "compare_side", SPLIT_VERTICAL: "compare_split",
                   SPLIT_HORIZONTAL: "compare_split_h"}
COMPARE_WITH_ACTIONS = {view: f"compare_with_{key}" for key, view in COMPARE_WITH.items()}
VISION_ACTIONS = {mode: f"vision_{mode}" for mode in vision.MODES}
BRUSH_ACTIONS = {"more": "brush_more", "simpler": "brush_simpler", "erase": "brush_erase", "keep": "brush_keep",
                 "blank": "brush_blank"}  # by ``core.strokes`` kind
THEME_ACTIONS = {mode: f"theme_{mode.lower()}" for mode in theme.MODES}
ZOOM_ACTIONS = ("zoom_in", "zoom_out", "fit", "actual_pixels", "print_size")
ANALYSIS = QT_TRANSLATE_NOOP(
    "settings", "Analysis"
)  # the sidebar's page that isn't settings: the page measured (see ``gui.analysis``)
ACTIVITIES = (*settings.CATEGORIES, ANALYSIS)
ACTIVITY_ACTIONS = {category: f"activity_{category.lower()}" for category in ACTIVITIES}


class Actions(QObject):
    """Every command's ``QAction``, by id, owned by ``parent`` (the window, so their shortcuts work in it). A QObject
    child of it, so that the theme's signals stop reaching it with the window."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._by_id: dict[str, QAction] = {}
        for command in COMMANDS:
            # The commands are data, translated as they are shown (``packaging/update_translations.py`` collects them).
            text, command_tip = translate("actions", command.text), (
                translate("actions", command.tip) if command.tip else ""
            )
            action = QAction(text, parent)
            action.setObjectName(command.id)
            tip = command_tip or text.replace("&", "").rstrip("…")
            action.setStatusTip(command_tip)
            if command.keys:
                # Each once: a platform's standard key may be one also named (Redo is Ctrl+Shift+Z on Linux and macOS),
                # or none (Quit and Preferences have none on Windows).
                sequences = []
                for key in command.keys:
                    sequence = QKeySequence(key)
                    if not sequence.isEmpty() and sequence not in sequences:
                        sequences.append(sequence)
                action.setShortcuts(sequences)
                if sequences:
                    tip += f" ({action.shortcut().toString(QKeySequence.NativeText)})"
            action.setToolTip(tip)
            action.setCheckable(command.checkable)
            action.setMenuRole(command.role)
            action.setProperty("menu", command.menu.replace("&", ""))  # for the keyboard reference
            parent.addAction(action)  # its shortcut works anywhere in the window, menu bar or not
            self._by_id[command.id] = action
        self.versions = QActionGroup(parent)
        for action_id in VERSION_ACTIONS.values():
            self.versions.addAction(self._by_id[action_id])
        self._by_id[VERSION_ACTIONS[Version.PAGE]].setChecked(True)
        self.themes = QActionGroup(parent)
        for action_id in THEME_ACTIONS.values():
            self.themes.addAction(self._by_id[action_id])
        self.activities = QActionGroup(parent)
        for action_id in ACTIVITY_ACTIONS.values():
            self.activities.addAction(self._by_id[action_id])
        self.compares = QActionGroup(parent)
        for action_id in COMPARE_ACTIONS.values():
            self.compares.addAction(self._by_id[action_id])
        self._by_id[COMPARE_ACTIONS[COMPARE_OFF]].setChecked(True)
        self.compare_withs = QActionGroup(parent)
        for action_id in COMPARE_WITH_ACTIONS.values():
            self.compare_withs.addAction(self._by_id[action_id])
        self._by_id[COMPARE_WITH_ACTIONS[ORIGINAL]].setChecked(True)
        self.brushes = QActionGroup(parent)
        self.brushes.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        for action_id in BRUSH_ACTIONS.values():
            self.brushes.addAction(self._by_id[action_id])
        self.visions = QActionGroup(parent)
        for action_id in VISION_ACTIONS.values():
            self.visions.addAction(self._by_id[action_id])
        self._by_id[VISION_ACTIONS[vision.NORMAL]].setChecked(True)
        self.submenus: dict[str, object] = {}  # by title, once the menus are built
        self.refresh_icons()
        manager = theme.current()
        if manager is not None:
            manager.changed.connect(self._on_scheme_changed)

    def __getitem__(self, command_id: str) -> QAction:
        return self._by_id[command_id]

    def __iter__(self):
        return iter(self._by_id.values())

    def _on_scheme_changed(self, _scheme: str) -> None:
        self.refresh_icons()

    def refresh_icons(self) -> None:
        """Draw the icons in the theme's colors now in use."""
        manager = theme.current()
        colors = manager.colors() if manager is not None else COLORS[LIGHT]
        for command in COMMANDS:
            if command.icon is not None:
                self._by_id[command.id].setIcon(icons.icon(command.icon, colors))

    def build_menus(self, bar: QMenuBar) -> dict[str, object]:
        """The menu bar's menus, every command in its own; the menus by title."""
        menus = {title: bar.addMenu(translate("actions", title)) for title in MENUS}
        by_menu: dict[str, list[Command]] = {title: [] for title in MENUS}
        for command in COMMANDS:
            by_menu[command.menu].append(command)
        for title, commands in by_menu.items():
            menu = menus[title]
            appearance = None
            for command in commands:
                action = self._by_id[command.id]
                if command.submenu:
                    if command.submenu not in self.submenus:
                        menu.addSeparator()
                        self.submenus[command.submenu] = menu.addMenu(translate("actions", command.submenu))
                    submenu = self.submenus[command.submenu]
                    if command.id == COMPARE_WITH_ACTIONS[Version.PAGE]:
                        submenu.addSeparator()
                    submenu.addAction(action)
                    if command.id in (VISION_ACTIONS[vision.NORMAL], "brush_blank", "brush_larger", "show_edits",
                                      "merge_into_neighbor"):
                        submenu.addSeparator()
                    continue
                if command.id.startswith("theme_"):
                    if appearance is None:
                        menu.addSeparator()
                        appearance = menu.addMenu(translate("actions", "&Appearance"))
                    appearance.addAction(action)
                    continue
                if command.id in ("save", "export", "quit", "find", "preferences", "zoom_in", "cancel", "rulers",
                                  ACTIVITY_ACTIONS[settings.SOURCE], "toggle_sidebar") \
                        and not menu.isEmpty():
                    menu.addSeparator()
                menu.addAction(action)
        return menus
