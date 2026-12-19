"""Every setting the app offers: what it means, its unit, its range and its default.

The pipeline takes its settings in three objects: how granular the page is
(``difficulty.DifficultyParams``, which the presets fill in), how its lines
and numbers print (``render.PageStyle``), and what it does with the line art,
faces and text it finds (``pipeline.Handling``). A fourth, the page facts'
assumptions (``page_facts.FactsSettings``: the painting time and the paint),
changes nothing about the page. Each setting here is one field of one of them, by name, with what the app needs to offer it: a label,
a unit, a range, a step and a tooltip. Its default is the field's own, or for
the colors, the smallest region and the smoothing, which have none, the
default preset's: a page drawn at the defaults is the page the pipeline draws
at that preset when given nothing else.

Sizes are on the printed page, on the paper chosen, as everywhere in the
pipeline (see ``print_size``). The defaults are what the quality benchmarks are measured at
(``benchmarks/QUALITY_BENCHMARKS.md``); a setting moved past them -- a finer
brush, closer colors -- can make a page with more detail than those targets
allow, which is the user's call.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Callable, Mapping

from tessellatum.core import difficulty, looks
from tessellatum.core.difficulty import DifficultyParams
from tessellatum.core.page_facts import FactsSettings
from tessellatum.core.legend import DEFAULT_LEGEND_DETAIL, LEGEND_DETAILS, NAME, NAME_HEX_RGB, NAME_RECIPE, NUMBER_ONLY
from tessellatum.core.pipeline import (
    AS_IS, BACKGROUNDS, EDGES, FAUX_GLASS, GLASS, LEAVE_BLANK, MAKES, PAINT, PUNCH, SIMPLER, SIMPLEST, SMOOTH, STRAIGHT,
    Handling,
)
from tessellatum.core.print_size import (
    CUSTOM_MAX_MM, CUSTOM_MIN_MM, PAPERS, paper_size_text,
)
from tessellatum.core.print_size import CUSTOM as CUSTOM_PAPER
from tessellatum.core.render import (
    DEFAULT_TONE,
    LINE_WIDTH_MM_RANGE,
    LINE_WIDTH_MM_STEP,
    PAPER,
    TONES,
    PageStyle,
    lightness,
)

DIFFICULTY = "difficulty"
STYLE = "style"
HANDLING = "handling"
FACTS = "facts"

_OWNERS = {DIFFICULTY: DifficultyParams, STYLE: PageStyle, HANDLING: Handling, FACTS: FactsSettings}


@dataclass(frozen=True)
class Setting:
    """One setting: the field ``name`` of the object ``owner`` stands for (``DIFFICULTY``, ``STYLE``, ``HANDLING`` or
    ``FACTS``).

    ``minimum`` to ``maximum`` in steps of ``step``, shown with ``unit``;
    ``log`` moves a slider over it in equal ratios rather than equal steps,
    and ``whole`` takes whole numbers only. ``group`` is the part of the panel
    it is shown in. ``shown``, if given, is what a value is shown as, in
    ``unit``, where the field holds it otherwise: a gray as its lightness.

    The registry's description of it (see below): its ``category`` and ``section`` in the new workspace, its
    ``level`` (intent, precise or advanced), its ``unit_kind``, the words it may be searched by (``aliases``), when a
    change is applied (``policy``), and when it means nothing (``enabled_when``: the document's choices by name to
    the reason, or None while it does).
    """

    name: str
    owner: str
    group: str
    label: str
    unit: str
    minimum: float
    maximum: float
    step: float
    tooltip: str
    log: bool = False
    whole: bool = False
    shown: Callable[[float], float] | None = None
    category: str = ""
    section: str = ""
    level: str = "advanced"
    unit_kind: str = ""
    aliases: tuple = ()
    policy: str = "explicit"
    enabled_when: Callable[[Mapping], str | None] | None = None

    @property
    def preset_owned(self) -> bool:
        """Whether the difficulty presets set it (and moving it makes the difficulty Custom)."""
        return self.owner == DIFFICULTY

    @property
    def key(self) -> str:
        """Where its value is kept between runs."""
        return f"settings/{self.name}"

    @property
    def decimals(self) -> int:
        """How many decimals it is shown with: as many as its step has."""
        if self.whole or self.step >= 1:
            return 0
        return max(0, -math.floor(math.log10(self.step) + 1e-9))

    def check(self, value) -> str | None:
        """Why ``value`` can't be this setting's, or None if it can. Nothing is held within the range here (see
        ``clamp``): a value out of it is refused, with the reason to show."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return f"{value!r} is not a number"
        if math.isnan(number):
            return "not a number"
        if number < self.minimum:
            return f"{self.label} is at least {self.text(self.minimum)}"
        if number > self.maximum:
            return f"{self.label} is at most {self.text(self.maximum)}"
        if self.whole and number != int(number):
            return f"{self.label} takes a whole number"
        return None

    def disabled_reason(self, chosen: Mapping) -> str | None:
        """Why it means nothing with the document's choices ``chosen`` (by name: medium, colors_from, mix_paints and
        the switches), or None while it does."""
        return None if self.enabled_when is None else self.enabled_when(chosen)

    @property
    def default(self) -> float:
        """The value the pipeline uses when given nothing: the field's default, or the default preset's value."""
        if self.owner == DIFFICULTY:
            return getattr(difficulty.params_for_preset(difficulty.DEFAULT_PRESET), self.name)
        return next(f.default for f in dataclasses.fields(_OWNERS[self.owner]) if f.name == self.name)

    def clamp(self, value: float) -> float:
        """``value`` held within the range, rounded to a whole number if the setting takes one."""
        value = min(self.maximum, max(self.minimum, float(value)))
        return int(round(value)) if self.whole else value

    def text(self, value: float) -> str:
        """``value`` as the panel shows it, with its unit."""
        if self.shown is not None:
            return f"{self.shown(value):.0f} {self.unit}".strip()
        number = f"{int(round(value))}" if self.whole else f"{value:.{self.decimals}f}"
        return f"{number} {self.unit}".strip()


REGIONS = "Regions and colors"
FACES = "Faces and subject"
LINES = "Lines and numbers"
LINE_ART = "Line art"
TEXT = "Text"
FACTS_GROUP = "Page facts"
GROUPS = (REGIONS, FACES, LINES, LINE_ART, TEXT, FACTS_GROUP)


CUSTOM_SIZE_TOOLTIP = (
    "The custom sheet's size, either way round (the page turns with the picture), with 10 mm margins: from 100 mm up "
    "to 1,189 mm. The larger the sheet, the more memory a page takes: at 594 × 841 mm, about 6 GB at Medium and 9 GB "
    "at Realistic."
)


def _gray(name: str, label: str, tooltip: str) -> Setting:
    """A gray of the page's ink, 0 black to 255 white, shown as its lightness: the tone sets all three (see
    ``render.TONES``)."""
    return Setting(name, STYLE, LINES, label, "L*", 0, PAPER - 1, 1, tooltip, whole=True, shown=lightness)


def _difficulty(name: str, label: str, unit: str, step: float, tooltip: str, **kw) -> Setting:
    minimum, maximum = difficulty.CUSTOM_RANGES[name]
    group = kw.pop("group", REGIONS)
    return Setting(name, DIFFICULTY, group, label, unit, minimum, maximum, step, tooltip, **kw)


SETTINGS: tuple[Setting, ...] = (
    # -- Regions and colors (the difficulty: the presets set these) --
    _difficulty(
        "num_colors", "Colors", "", 1,
        "How many colors to look for. Colors closer than the color margin are merged, so a page can keep fewer.",
        whole=True,
    ),
    _difficulty(
        "palette_margin_de00", "Color margin", "ΔE00", 0.5,
        "How different every two palette colors must be (CIEDE2000; about 1 is the smallest difference an eye "
        "sees side by side). Closer colors are merged into one. Lower keeps more, subtler colors; 0 keeps every "
        "color found.",
    ),
    _difficulty(
        "look_margin_de00", "Look's color margin", "ΔE00", 0.5,
        "How different every two of a look's colors must be (CIEDE2000), in place of the color margin. A look's "
        "colors are steps of lightness, so close steps split a gradient or a texture into many small regions: the "
        "levels keep them 6 apart at Beginner down to 4 at Realistic, fewer and clearer values on the coarser pages.",
    ),
    _difficulty(
        "paper_black_lstar", "Darkest black on paper", "L*", 1,
        "How dark the printer and the paints or pencils can go, as a lightness (0 is black). Colors darker than "
        "that look alike on paper, so they must also keep the color margin as printed, and the colors that frees go "
        "to the rest of the picture; the faces and the subject keep their dark shades all the same. About 20 for a "
        "good laser or pigment inkjet and soft pencils, 30 for a weak printer or cheap paper; 0 judges the colors as "
        "the screen shows them.",
    ),
    _difficulty(
        "min_region_area_mm2", "Smallest region", "mm²", 1,
        "The smallest area a region may have on the printed page; smaller ones merge into a neighbor. Never "
        "below the brush's own footprint.",
        log=True,
    ),
    _difficulty(
        "min_width_mm", "Brush width", "mm", 0.1,
        "The narrowest any part of a region may be on the printed page: the brush it is painted with. Narrower "
        "parts are given to the region beside them, which also rounds sharp corners unless Sharpest corner keeps "
        "them. A finer brush keeps thinner shapes.",
    ),
    # The page's resolution, from the brush. Not the difficulty's: moving it keeps the preset.
    Setting(
        "brush_px", HANDLING, REGIONS, "Pixels across brush", "px", 2.0, 8.0, 0.5,
        "How finely a page is made: with this many pixels across the brush, so that a finer brush gets more of them. "
        "At 4, a 3:2 picture's page is made at about 1,100 px along its long edge at Beginner and 2,200 at Realistic; "
        "never at fewer than 1,100, nor at more than the picture has or than 300 dpi. More pixels let the regions' "
        "edges follow the picture's more closely and the brush find parts of a region too thin to paint, and take "
        "longer. At 2, every page is made at about 1,100 px.",
    ),
    # The facets of a page with Edges: Straight (see ``straight``).
    Setting(
        "straightness_mm", HANDLING, REGIONS, "Straightness", "mm", 1.0, 8.0, 0.5,
        "With Edges: Straight: how far a straight side may stray from the boundary it replaces, on the printed page. "
        "Higher, fewer and longer sides and bolder facets, and more of the picture's shapes lost; lower, the "
        "picture's own shapes in short sides. Past about 3 the facets change little, as a boundary between two "
        "junctions is already one side: how bold they are is set mostly by how many regions the page has (a lower "
        "Difficulty, or a larger Smallest region).",
    ),
    # The pieces of a page made as Make: Stained glass (see ``glass``): not the difficulty's, so they keep the preset.
    Setting(
        "narrowest_piece_mm", HANDLING, REGIONS, "Narrowest piece", "mm", 4.0, 25.0, 0.5,
        "With Make: Stained glass: the narrowest any part of a piece of glass may be: a narrower neck breaks when it is "
        "cut or leaded. The page's brush is at least this wide, so a coarser Difficulty keeps its own. No one publishes a"
        " minimum: about 10 mm is a cautious start for a beginner with a hand cutter, and 6 is possible with practice.",
    ),
    Setting(
        "smallest_piece_mm2", HANDLING, REGIONS, "Smallest piece", "mm²", 40.0, 2500.0, 10.0,
        "With Make: Stained glass: the smallest area of a piece of glass, on the panel; smaller ones merge into a "
        "neighbor. The page's smallest region is at least this, so a coarser Difficulty keeps its own. About 400 mm² (2 ×"
        " 2 cm) is a piece a beginner can hold and grind; a cautious approximation, as no one publishes a minimum.",
        log=True,
    ),
    Setting(
        "deepest_curve", HANDLING, REGIONS, "Deepest inside curve", "×", 0.25, 2.0, 0.05,
        "With Make: Stained glass: how deep an inside curve of a piece may be, in times its opening, before the "
        "piece is cut in two with a lead line across the curve: glass breaks along an inside curve it can't follow. 0.5 "
        "leaves a curve at most half as deep as it is wide; lower cuts more pieces, higher fewer. Curves under 5 mm deep "
        "are left. A piece with a ring round another is always cut.",
    ),
    # The loop of a page made as Make: Punch needle (see ``pipeline.piece_params``): not the difficulty's, so it keeps the preset.
    Setting(
        "loop_mm", HANDLING, REGIONS, "Loop size", "mm", 3.0, 16.0, 0.5,
        "With Make: Punch needle: how tall a loop of yarn stands: the page's brush is at least this wide, and its smallest "
        "region two loops by two, so the page is as coarse as the needle can work. Needles run from about 3 mm (a fine "
        "one) to 12 mm (a rug needle); 10 is where the page was measured, on A3.",
    ),
    # When a color mixed from the painter's paints earns its place (Mix colors from my paints; see quantize.MixRule).
    Setting(
        "mix_gain_de00", HANDLING, REGIONS, "Mix if closer by", "ΔE00", 1.0, 10.0, 0.5,
        "With Mix colors from my paints: a color mixed from two of your paints is added only if the parts of the "
        "picture it would paint come out at least this much closer to the picture, on average, than with the colors "
        "already taken (CIEDE2000; about 2.3 is the smallest difference an eye sees side by side). Higher, fewer "
        "mixes and only the ones that clearly matter; lower, more of them.",
    ),
    Setting(
        "mix_min_share_pct", HANDLING, REGIONS, "and it paints at least", "%", 0.1, 10.0, 0.1,
        "With Mix colors from my paints: a mixed color is added only if it would paint at least this share of the "
        "picture (faces and the subject count twice), so that nothing is mixed for a speck. Higher, fewer mixes.",
        log=True,
    ),
    _difficulty(
        "sharpest_corner_deg", "Sharpest corner", "°", 1,
        "The sharpest corner whose point is kept, rather than rounded off where the brush can't reach: a painter "
        "fills it with the brush's tip. 180, the default, rounds every corner to the brush; 20 keeps a triangle's or "
        "a spire's points. Points crowding within a brush's width of each other, the spikes of a ragged edge, are "
        "rounded all the same.",
    ),
    _difficulty(
        "corner_contrast_de00", "Corner contrast", "ΔE00", 0.5,
        "How plainly the picture must show a corner's point for it to be kept: how much closer its colors are, on "
        "average, to its own region's than to its neighbor's. The points of a roof or a flat shape stand well apart; "
        "the spikes of fur and foliage don't, and are rounded off. 0 keeps every corner sharp enough.",
    ),
    _difficulty(
        "blur_sigma", "Smoothing", "", 0.1,
        "How much the picture is smoothed, keeping its edges, before its colors are found. More gives fewer, "
        "larger patches; 0 keeps every grain.",
    ),
    _difficulty(
        "edge_settling", "Edge settling", "×", 0.05,
        "How far the vote that smooths the regions' ragged edges in fur, foliage and stone reaches, as a multiple "
        "of its usual reach (a third of the brush). 0 leaves the edges as the colors fall.",
    ),
    _difficulty(
        "edge_color_step_de00", "Edge hold", "ΔE00", 0.5,
        "How firmly settled edges stay on the picture's own edges: a color this much further from a pixel counts "
        "e times less in its vote. Lower holds the edges to the picture; higher smooths them more.",
    ),
    # -- Faces and subject --
    _difficulty(
        "detail_weight", "Face and subject detail", "×", 1,
        "How many times smaller a region may be in the faces and the subject found in a photograph or painting "
        "than elsewhere. 1 gives them no more detail than the rest.",
        group=FACES, whole=True,
    ),
    Setting(
        "mark_contrast", HANDLING, FACES, "Dark mark contrast", "L*", 2.0, 50.0, 1.0,
        "How much darker than around it a thin mark in a face (a pupil, a lip line) must be to be printed rather "
        "than painted over. Lower prints fainter marks.",
    ),
    Setting(
        "mark_length_mm", HANDLING, FACES, "Dark mark length", "mm", 0.5, 10.0, 0.1,
        "How long a thin dark mark in a face must be to be printed; shorter ones are texture and are left out.",
    ),
    Setting(
        "face_tone_step_de00", HANDLING, FACES, "Face tone step", "ΔE00", 0.0, 5.0, 0.1,
        "A region in a face joins its neighbor while that puts its pixels less than this much further from the "
        "picture, so skin and fur paint in a few large tones. 0 joins none.",
    ),
    # -- Lines and numbers --
    Setting(
        "line_width_mm", STYLE, LINES, "Line width", "mm", LINE_WIDTH_MM_RANGE[0], LINE_WIDTH_MM_RANGE[1],
        LINE_WIDTH_MM_STEP, "How wide the lines print on the page.",
    ),
    # The lines of a pattern of pieces (Make: Stained glass or Faux stained glass), in place of the page's own.
    Setting(
        "pattern_line_mm", STYLE, LINES, "Pattern line", "mm", 0.5, 3.0, 0.1,
        "With Make: Stained glass or Faux stained glass: how wide the lines of the pattern print, in place of Line "
        "width: the width of the lead or the leading between the pieces, drawn on the pattern. About 1.6 mm for lead "
        "came, 0.8 for copper foil, 2 to 3 for liquid leading on a pane.",
    ),
    Setting(
        "lead_mm", STYLE, LINES, "Finished lead", "mm", 1.0, 8.0, 0.5,
        "With Make: Stained glass or Faux stained glass: how wide the lead is drawn over the colors in the Completed version, the color guide: the panel as it will look once leaded. Lead came is about 4 mm wide (3/16 in), copper foil under 1, liquid leading 2 to 3.",
    ),
    _gray("line_gray", "Line gray", "How dark the lines print, as a lightness: 0 is black, 100 white."),
    _gray(
        "label_gray", "Number gray",
        "How dark a number inside its region prints, as a lightness: 0 is black, 100 white. Gray, like the lines, it "
        "reads as part of the page rather than as writing in the picture.",
    ),
    _gray(
        "leader_gray", "Leader gray",
        "How dark a number written outside its region prints, with the leader pointing it in and the leader's dot, as "
        "a lightness: 0 is black, 100 white. A gray of their own tells them at a glance from the numbers inside "
        "their regions.",
    ),
    Setting(
        "leader_width_mm", STYLE, LINES, "Leader width", "mm", 0.05, LINE_WIDTH_MM_RANGE[1], 0.05,
        "How wide the leaders print on the page: the lines pointing a number written outside its region in, its "
        "dot three times as wide. Thinner than the lines, they don't read as boundaries. However thin, the numbers "
        "keep as clear of them as of a line.",
    ),
    Setting(
        "line_smoothing_mm", STYLE, LINES, "Line smoothing", "mm", 0.0, 2.0, 0.05,
        "How far along a line its pixel staircase is smoothed away. More rounds bends and corners; the pixel "
        "steps themselves always go.",
    ),
    Setting(
        "min_label_pt", STYLE, LINES, "Smallest number", "pt", 1.0, 12.0, 0.5,
        "The smallest a region's number prints. Smaller fits more numbers inside small regions, and fewer need a "
        "leader; below 6 pt they get hard to read, and under about 3 pt a number is for coloring on screen, "
        "zoomed in, rather than on paper. An export prints them this small; the preview draws no number under 10 "
        "pixels, 6.5-7 pt on a page made at 1,100 px. Where a number has no room at all, the export prints it "
        "smaller inside its region, down to half this size, rather than across its lines.",
    ),
    Setting(
        "leader_reach_mm", STYLE, LINES, "Leader reach", "mm", 1.0, 20.0, 0.5,
        "How far outside a region too small for its number the number may be written, with a line pointing in.",
    ),
    Setting(
        "text_gap_mm", STYLE, LINES, "Gap beside text", "mm", 0.0, 3.0, 0.1,
        "How far a number keeps from the lettering of a sign or caption, so it doesn't read as part of it.",
    ),
    Setting(
        "split_neck_mm", STYLE, LINES, "Split at necks under", "mm", 0.0, 2.0, 0.05,
        "A region whose paper narrows to less than this between its lines reads as two regions there, so each side "
        "gets its number. Sides smaller than the smallest region don't count. 0 numbers again only the sides the "
        "lines close off completely.",
    ),
    # -- Line art --
    Setting(
        "thin_ink_mm", HANDLING, LINE_ART, "Paint over ink up to", "mm", 0.0, 5.0, 0.1,
        "On a cartoon or comic, the paint goes over its ink lines up to this wide (hatching, fine strokes), and "
        "never over bolder ones.",
    ),
    Setting(
        "ink_gap_mm", HANDLING, LINE_ART, "Close line gaps up to", "mm", 0.0, 3.0, 0.1,
        "Gaps in a cartoon's ink lines up to this wide are closed, so the paint of two areas doesn't run together.",
    ),
    # -- Text --
    Setting(
        "text_max_height_mm", HANDLING, TEXT, "Print lettering up to", "mm", 5.0, 60.0, 1.0,
        "Lines of text up to this tall on the page are printed; taller lettering is big enough to paint as shapes.",
    ),
    # -- The page: a custom sheet's size --
    Setting(
        "custom_width_mm", STYLE, LINES, "Width", "mm", CUSTOM_MIN_MM, CUSTOM_MAX_MM, 1.0, CUSTOM_SIZE_TOOLTIP,
    ),
    Setting(
        "custom_height_mm", STYLE, LINES, "Height", "mm", CUSTOM_MIN_MM, CUSTOM_MAX_MM, 1.0, CUSTOM_SIZE_TOOLTIP,
    ),
    # -- Page facts: what the painting time and the paint are worked out from (see ``page_facts``); none changes the
    # page. The sources are in the wiki's How-It-Works.
    Setting(
        "region_seconds", FACTS, FACTS_GROUP, "Time per region", "s", 0.0, 60.0, 1.0,
        "On paper, the moment each region takes before its outline and its area: finding its number, loading the "
        "brush. An assumption. With the two paces below, a quick painter's time; the paces are fitted to kit makers' "
        "stated hours, which they match to within about a third.",
    ),
    Setting(
        "outline_cm_min", FACTS, FACTS_GROUP, "Edge pace", "cm/min", 1.0, 60.0, 0.5,
        "On paper, how fast a quick painter paints along a region's outline, carefully up to its line. Every region "
        "is painted to its own outline, so a line between two regions is painted along twice. Measured on the sheet: "
        "a larger sheet has longer outlines.",
    ),
    Setting(
        "fill_cm2_min", FACTS, FACTS_GROUP, "Fill pace", "cm²/min", 1.0, 100.0, 0.5,
        "On paper, how fast a quick painter fills in a region's area, inside its outline, for each coat.",
    ),
    Setting(
        "screen_region_seconds", FACTS, FACTS_GROUP, "Screen time per region", "s", 1.0, 120.0, 1.0,
        "Coloring on a screen with a brush (not a fill tool), how long a quick painter takes over a region: picking "
        "its color, zooming to it, tracing and filling it. An assumption. The sheet's size tells only through how "
        "many regions the page has, as you zoom in to work.",
    ),
    Setting(
        "slow_factor", FACTS, FACTS_GROUP, "A slow painter takes", "×", 1.0, 5.0, 0.1,
        "How many times as long a slow, careful painter takes as a quick one: the long end of the time shown. Kit "
        "makers' stated hours run from one to about twice the other.",
    ),
    Setting(
        "coverage_cm2_ml", FACTS, FACTS_GROUP, "Paint coverage", "cm²/ml", 20.0, 400.0, 5.0,
        "How much a milliliter of paint covers in one coat. About 100 for an artists' acrylic brushed on (makers "
        "state 60 to 100); more for a fluid paint, less for a thick one or on canvas that soaks it up.",
    ),
    Setting(
        "coats", FACTS, FACTS_GROUP, "Coats", "", 1.0, 4.0, 0.5,
        "How many coats each color gets. Light colors usually take two to hide the printed lines and numbers.",
    ),
    Setting(
        "spare_pct", FACTS, FACTS_GROUP, "Paint to spare", "%", 0.0, 100.0, 5.0,
        "How much more paint to have than the area takes, for what stays on the brush, the palette and in the pot. "
        "10% to 20% is the usual advice.",
    ),
    Setting(
        "stitch_spacing_mm", FACTS, FACTS_GROUP, "Stitch spacing", "mm", 1.0, 6.0, 0.5,
        "With Make: Punch needle: how far apart the loops go, along a row and between rows. The yarn is worked out from it: a loop every 2 mm is a dense fine-needle fill, 4 to 6 mm a rug.",
    ),
    Setting(
        "yarn_spare_pct", FACTS, FACTS_GROUP, "Yarn to spare", "%", 0.0, 100.0, 5.0,
        "With Make: Punch needle: how much more yarn to have than the loops take, for what is cut off, pulled out and mistaken. 20% is a cautious start.",
    ),
    Setting(
        "glass_waste_pct", FACTS, FACTS_GROUP, "Glass to spare", "%", 0.0, 100.0, 5.0,
        "With Make: Stained glass: how much more glass to buy than the pieces take, for what the cuts leave. A pattern "
        "with curves wastes 20% to 30%; a pattern of straight pieces, less.",
    ),
)

# -- The registry: what each setting is, beyond its range (F4, D-008) ----------------------------------------------
#
# Every setting the user edits, the sliders above and the choices below, with where it belongs (its category and
# section), how deep (its level), what kind of quantity it is, when a change to it is applied (its policy), when it
# means nothing (its enablement, with the reason to show), the words it may be searched by, and the key it is kept
# under between runs. Qt-free: the GUI, the tests and the benchmark read the same entries. The strings the panel shows
# for them live here, in one place.

SOURCE, GENERATION, COLORS, DOCUMENT = "Source", "Generation", "Colors", "Document"
CATEGORIES = (SOURCE, GENERATION, COLORS, DOCUMENT)
INTENT, PRECISE, ADVANCED = "intent", "precise", "advanced"
LEVELS = (INTENT, PRECISE, ADVANCED)
# When a change is applied (D10): at once, as it changes nothing but what is drawn over the page (the legend); a moment
# after the last of a run of changes, as it only draws the page again from the regions the pipeline keeps (the lines,
# the numbers, the tone: the page's style, but for its paper); or with Generate, as it makes the page again.
IMMEDIATE, DEBOUNCED, EXPLICIT = "immediate", "debounced", "explicit"
POLICIES = (IMMEDIATE, DEBOUNCED, EXPLICIT)
LENGTH, AREA, COLOR_DIFFERENCE, LIGHTNESS, ANGLE = "length", "area", "color difference", "lightness", "angle"
PERCENT, RATIO, COUNT, POINTS, PIXELS = "percent", "ratio", "count", "points", "pixels"
TIME, COVERAGE, SPEED = "time", "coverage", "speed"
UNIT_KINDS = (
    LENGTH, AREA, COLOR_DIFFERENCE, LIGHTNESS, ANGLE, PERCENT, RATIO, COUNT, POINTS, PIXELS, TIME, COVERAGE, SPEED,
)

# The document's choices (the values of the entries in CHOICES) that settings depend on.
CUSTOM = "Custom"  # the difficulty set by hand, and the grays set by hand (the tone)
CUSTOM_TONE = CUSTOM
DEFAULT_PAPER = "A4"
PICTURE_COLORS = "The picture"
MY_PAINTS = "My paints"
COLORS_FROM = (PICTURE_COLORS, MY_PAINTS)

ONLY_WITH_DETAIL = "Only with More detail on faces and subject."
IN_A_LOOK = "The look makes the page's colors: they come from the picture, in the look."
IN_A_LOOK_PAINTS = ("The look makes the page's colors: they come from the picture, in the look. With Subject in "
                    "color on, the subject's can come from your paints.")
IN_A_LOOK_MARGIN = "In a look, the Look's color margin keeps its colors apart."
ONLY_WITH_LINE_ART = "Only with Print line art's own ink."
ONLY_WITH_TEXT = "Only with Print text."
ONLY_WITH_STRAIGHT = "Only with Edges: Straight."
ONLY_WITH_GLASS = "Only with Make: Stained glass."
ONLY_WITH_PUNCH = "Only with Make: Punch needle."
ONLY_WITH_A_PATTERN = "Only with Make: Stained glass or Faux stained glass."
NOT_ON_A_PATTERN = "Not with Make: Stained glass or Faux stained glass: see Pattern line."


def _no_smaller_pieces(chosen: Mapping) -> str | None:
    if chosen.get("make") in (GLASS, PUNCH):
        return "Not with Make: Stained glass or Punch needle."
    return None


def _on_a_pattern(chosen: Mapping) -> str | None:
    return None if chosen.get("make") in (GLASS, FAUX_GLASS) else ONLY_WITH_A_PATTERN


def _on_a_pattern_instead(chosen: Mapping) -> str | None:
    return NOT_ON_A_PATTERN if chosen.get("make") in (GLASS, FAUX_GLASS) else None


def _with_punch(chosen: Mapping) -> str | None:
    return None if chosen.get("make") == PUNCH else ONLY_WITH_PUNCH


def _with_glass(chosen: Mapping) -> str | None:
    return None if chosen.get("make") == GLASS else ONLY_WITH_GLASS


def _unless(choice: str, reason: str) -> Callable[[Mapping], str | None]:
    """Enabled while the switch ``choice`` is on; else ``reason``."""
    return lambda chosen: None if chosen.get(choice, True) else reason


def _custom_only(chosen: Mapping) -> str | None:
    return None if chosen.get("paper") == CUSTOM_PAPER else "Only with Paper: Custom."


def _on_paper(chosen: Mapping) -> str | None:
    if chosen.get("medium") == difficulty.SCREEN_MEDIUM:
        return "Coloring on a screen: there is no darkest black on paper."
    return None


def _painted(chosen: Mapping) -> str | None:
    if chosen.get("medium") == difficulty.SCREEN_MEDIUM:
        return "Coloring on a screen: no paint to measure."
    return None


def _painted_time(chosen: Mapping) -> str | None:
    if chosen.get("medium") == difficulty.SCREEN_MEDIUM:
        return "Coloring on a screen: the time per region on a screen counts instead."
    return None


def _on_screen(chosen: Mapping) -> str | None:
    if chosen.get("medium") != difficulty.SCREEN_MEDIUM:
        return "Only coloring on a screen."
    return None


def _in_colors(chosen: Mapping) -> str | None:
    """Enabled while the look is Colors: any other makes the page's colors itself."""
    return None if chosen.get("look", looks.COLORS) == looks.COLORS else IN_A_LOOK


def _with_paints(chosen: Mapping) -> str | None:
    """Enabled while the page's colors can come from the painter's paints: in Colors, or in a look with the subject
    kept in color, whose colors they are then."""
    if chosen.get("look", looks.COLORS) == looks.COLORS or chosen.get("subject_in_color"):
        return None
    return IN_A_LOOK_PAINTS


def _with_colors(chosen: Mapping) -> str | None:
    """Enabled while the look is made with colors the painter picks: One paint, Duotone."""
    return None if looks.ANCHORS.get(chosen.get("look", looks.COLORS), 0) else "Only with the looks One paint and Duotone."


def _in_a_look(chosen: Mapping) -> str | None:
    """Enabled while the look is any but Colors."""
    return "Only with a look other than Colors." if chosen.get("look", looks.COLORS) == looks.COLORS else None


def _from_the_picture(chosen: Mapping) -> str | None:
    """Enabled while the page's colors are the picture's, in Colors: Always use's colors are held among them."""
    if chosen.get("look", looks.COLORS) != looks.COLORS:
        return "Not in a look: it makes its colors itself."
    if chosen.get("colors_from") == MY_PAINTS:
        return "Only with Colors from: The picture. With My paints, every color is one of them already."
    return None


def _mixing(chosen: Mapping) -> str | None:
    if _with_paints(chosen) is not None:
        return IN_A_LOOK_PAINTS
    if chosen.get("colors_from") != MY_PAINTS:
        return "Only with Colors from: My paints."
    if not chosen.get("mix_paints"):
        return "Only with Mix colors from my paints."
    return None


# name: (category, section, level, unit kind, aliases, enablement). The policy follows the owner: the style's sliders
# only draw the page again (DEBOUNCED), the rest make it again (EXPLICIT).
_SLIDER_META: dict[str, tuple] = {
    "num_colors": (GENERATION, "Detail", INTENT, COUNT, ("palette size", "number of colors", "how many colors"), None),
    "palette_margin_de00": (COLORS, "Palette", PRECISE, COLOR_DIFFERENCE,
                            ("color margin", "distinct colors", "merge similar colors", "delta E"),
                            lambda chosen: _in_colors(chosen) and IN_A_LOOK_MARGIN),
    "look_margin_de00": (COLORS, "Look", PRECISE, COLOR_DIFFERENCE,
                         ("look margin", "value steps", "how many grays", "values"), lambda chosen: _in_a_look(chosen)),
    "paper_black_lstar": (COLORS, "Palette", PRECISE, LIGHTNESS,
                          ("darkest black", "black point", "printer", "dark colors"), _on_paper),
    "min_region_area_mm2": (GENERATION, "Detail", PRECISE, AREA,
                            ("region size", "smallest area", "minimum region", "detail"), None),
    "min_width_mm": (GENERATION, "Detail", PRECISE, LENGTH,
                     ("brush", "brush width", "tip", "minimum width", "thin parts"), None),
    "brush_px": (GENERATION, "Advanced · Resolution", ADVANCED, PIXELS,
                 ("pixels across brush", "resolution", "precision", "quality"), None),
    "straightness_mm": (GENERATION, "Shape", PRECISE, LENGTH,
                        ("facets", "geometric", "straight sides", "low poly", "polygons", "tape", "masking"),
                        lambda chosen: None if chosen.get("edges") == STRAIGHT else ONLY_WITH_STRAIGHT),
    "loop_mm": (GENERATION, "Needle", PRECISE, LENGTH, ("punch needle", "rug", "tufting", "loop", "needle", "yarn", "pile"),
                _with_punch),
    "narrowest_piece_mm": (GENERATION, "Glass pieces", PRECISE, LENGTH,
                           ("glass", "stained glass", "neck", "cutting", "piece width", "lead"), _with_glass),
    "smallest_piece_mm2": (GENERATION, "Glass pieces", PRECISE, AREA,
                           ("glass", "stained glass", "piece size", "smallest glass", "cutting"), _with_glass),
    "deepest_curve": (GENERATION, "Glass pieces", PRECISE, RATIO,
                      ("glass", "stained glass", "inside curve", "concave", "cutting", "cuttable", "ring"), _with_glass),
    "mix_gain_de00": (COLORS, "Mixing", ADVANCED, COLOR_DIFFERENCE, ("mixing threshold", "mixes"), _mixing),
    "mix_min_share_pct": (COLORS, "Mixing", ADVANCED, PERCENT, ("mix share", "mixes"), _mixing),
    "sharpest_corner_deg": (GENERATION, "Advanced · Corners", ADVANCED, ANGLE,
                            ("corners", "points", "sharp", "triangle"), None),
    "corner_contrast_de00": (GENERATION, "Advanced · Corners", ADVANCED, COLOR_DIFFERENCE, ("corner contrast",), None),
    "blur_sigma": (GENERATION, "Detail", PRECISE, RATIO, ("smoothing", "blur", "simplify", "denoise", "grain"), None),
    "edge_settling": (GENERATION, "Advanced · Edges", ADVANCED, RATIO,
                      ("ragged edges", "fur", "foliage", "texture"), None),
    "edge_color_step_de00": (GENERATION, "Advanced · Edges", ADVANCED, COLOR_DIFFERENCE, ("keep edges",), None),
    "detail_weight": (GENERATION, "Faces and subject", PRECISE, RATIO, ("face detail", "subject detail", "focus"),
                      lambda chosen: _no_smaller_pieces(chosen) or _unless("detail", ONLY_WITH_DETAIL)(chosen)),
    "mark_contrast": (GENERATION, "Faces and subject", ADVANCED, LIGHTNESS, ("dark marks", "pupils", "eyes", "lips"),
                      _unless("detail", ONLY_WITH_DETAIL)),
    "mark_length_mm": (GENERATION, "Faces and subject", ADVANCED, LENGTH, ("dark marks",),
                       _unless("detail", ONLY_WITH_DETAIL)),
    "face_tone_step_de00": (GENERATION, "Faces and subject", ADVANCED, COLOR_DIFFERENCE, ("skin tones", "face tones"),
                            _unless("detail", ONLY_WITH_DETAIL)),
    "line_width_mm": (DOCUMENT, "Lines and numbers", PRECISE, LENGTH, ("outline", "stroke", "line thickness"),
                      lambda chosen: _on_a_pattern_instead(chosen)),
    "lead_mm": (DOCUMENT, "Lines and numbers", PRECISE, LENGTH, ("lead", "came", "finished", "leading", "color guide"),
                _on_a_pattern),
    "pattern_line_mm": (DOCUMENT, "Lines and numbers", PRECISE, LENGTH,
                        ("lead", "came", "foil", "leading", "glass", "stained glass", "line thickness"), _on_a_pattern),
    "line_gray": (DOCUMENT, "Tone", ADVANCED, LIGHTNESS, ("line darkness", "ink"), None),
    "label_gray": (DOCUMENT, "Tone", ADVANCED, LIGHTNESS, ("number darkness",), None),
    "leader_gray": (DOCUMENT, "Tone", ADVANCED, LIGHTNESS, ("leader darkness",), None),
    "leader_width_mm": (DOCUMENT, "Advanced · Numbers", ADVANCED, LENGTH, ("leader thickness",), None),
    "line_smoothing_mm": (DOCUMENT, "Advanced · Lines", ADVANCED, LENGTH, ("jaggies", "staircase", "smooth lines"),
                          None),
    "min_label_pt": (DOCUMENT, "Lines and numbers", PRECISE, POINTS,
                     ("number size", "font size", "label size", "smallest number"), None),
    "leader_reach_mm": (DOCUMENT, "Advanced · Numbers", ADVANCED, LENGTH, ("leader length",), None),
    "text_gap_mm": (DOCUMENT, "Advanced · Numbers", ADVANCED, LENGTH, ("gap beside text", "lettering clearance"),
                    _unless("text", ONLY_WITH_TEXT)),
    "split_neck_mm": (DOCUMENT, "Advanced · Numbers", ADVANCED, LENGTH,
                      ("necks", "pinched regions", "second number", "sides"), None),
    "thin_ink_mm": (GENERATION, "Line art", ADVANCED, LENGTH, ("hatching", "paint over ink", "thin lines"),
                    _unless("line_art", ONLY_WITH_LINE_ART)),
    "ink_gap_mm": (GENERATION, "Line art", ADVANCED, LENGTH, ("line gaps", "leaks", "close gaps"),
                   _unless("line_art", ONLY_WITH_LINE_ART)),
    "text_max_height_mm": (GENERATION, "Text", ADVANCED, LENGTH, ("lettering", "captions", "signs", "text height"),
                           _unless("text", ONLY_WITH_TEXT)),
    "custom_width_mm": (DOCUMENT, "Page", INTENT, LENGTH, ("custom size", "sheet width", "canvas", "paper width"),
                        _custom_only),
    "custom_height_mm": (DOCUMENT, "Page", INTENT, LENGTH, ("custom size", "sheet height", "canvas", "paper height"),
                         _custom_only),
    "region_seconds": (DOCUMENT, "Advanced · Page facts", ADVANCED, TIME,
                       ("painting time", "how long", "hours", "speed", "pace"), _painted_time),
    "outline_cm_min": (DOCUMENT, "Advanced · Page facts", ADVANCED, SPEED,
                       ("painting time", "how long", "edges", "speed"), _painted_time),
    "fill_cm2_min": (DOCUMENT, "Advanced · Page facts", ADVANCED, SPEED,
                     ("painting time", "how long", "fill", "speed"), _painted_time),
    "screen_region_seconds": (DOCUMENT, "Advanced · Page facts", ADVANCED, TIME,
                              ("coloring time", "how long", "procreate", "tablet", "digital"), _on_screen),
    "slow_factor": (DOCUMENT, "Advanced · Page facts", ADVANCED, RATIO,
                    ("painting time", "coloring time", "how long", "slow", "careful"), None),
    "coverage_cm2_ml": (DOCUMENT, "Advanced · Page facts", ADVANCED, COVERAGE,
                        ("paint needed", "how much paint", "ml", "spreading rate"), _painted),
    "coats": (DOCUMENT, "Advanced · Page facts", ADVANCED, COUNT, ("paint needed", "how much paint", "layers"),
              _painted),
    "spare_pct": (DOCUMENT, "Advanced · Page facts", ADVANCED, PERCENT,
                  ("paint needed", "how much paint", "waste", "extra paint"), _painted),
    "stitch_spacing_mm": (DOCUMENT, "Advanced · Page facts", ADVANCED, LENGTH,
                          ("yarn needed", "how much yarn", "loops", "rows", "punch needle", "rug"), _with_punch),
    "yarn_spare_pct": (DOCUMENT, "Advanced · Page facts", ADVANCED, PERCENT,
                       ("yarn needed", "how much yarn", "waste", "extra yarn", "punch needle"), _with_punch),
    "glass_waste_pct": (DOCUMENT, "Advanced · Page facts", ADVANCED, PERCENT,
                        ("glass needed", "how much glass", "waste", "offcuts", "scrap", "cutting loss"), _with_glass),
}
# The style's settings that change the sheet, and so the regions: they make the page again, as the paper does.
SHEET_SETTINGS = frozenset({"custom_width_mm", "custom_height_mm"})


def _policy(s: Setting) -> str:
    """The page facts' settings change nothing about the page (``IMMEDIATE``); the style's draw it again
    (``DEBOUNCED``), but for the sheet's size; the rest make it again (``EXPLICIT``)."""
    if s.owner == FACTS:
        return IMMEDIATE
    return DEBOUNCED if s.owner == STYLE and s.name not in SHEET_SETTINGS else EXPLICIT


SETTINGS = tuple(
    dataclasses.replace(
        s, category=m[0], section=m[1], level=m[2], unit_kind=m[3], aliases=m[4], enabled_when=m[5], policy=_policy(s),
    )
    for s in SETTINGS for m in (_SLIDER_META[s.name],)
)
_BY_NAME = {setting.name: setting for setting in SETTINGS}

# -- The choices: the settings that aren't sliders ---------------------------------------------------------------
ENUM, BOOL, PAINTS = "enum", "bool", "paints"

TONE_TOOLTIPS = {
    "Light": "Fainter lines, numbers and leaders, which vanish under the palest paints.",
    "Medium": "Gray lines and numbers that don't read as writing in the picture, and the numbers written outside "
    "their regions in a lighter gray of their own, with their leaders.",
    "Dark": "Darker lines, numbers and leaders, easier to follow on paper.",
}
CUSTOM_TONE_TOOLTIP = "Set the three grays yourself. Moving any of them picks Custom, starting from the tone."
CUSTOM_TOOLTIP = "Set every difficulty setting yourself. Moving any of them picks Custom, starting from the preset."
PAPER_TOOLTIP = (
    "The sheet the page is made for: every size on paper (the brush, the smallest region, the lines, the numbers) "
    "applies on it. A larger sheet prints the picture larger, so it makes a finer page, with more and smaller regions, "
    "and takes longer; the PDF's sheets are this size."
)


def _paper_tip(name: str) -> str:
    """A paper's size, in inches first for a US sheet; a canvas's, where it prints."""
    paper = PAPERS[name]
    mm = f"{paper.width_mm:.0f} × {paper.height_mm:.0f} mm"
    canvas = " A canvas, to print at a print shop; its legend prints on A4 or Letter." if "canvas" in name else ""
    if paper.inches:
        return f"{paper_size_text(paper)} ({mm}).{canvas}"
    return f"{mm}.{canvas}"


# A1 peaks at 5.8 GB at Medium and 8.7 GB at Realistic on the benchmark's lion (3.4 GB on A2 at Realistic; measured
# for 2.0.2): allowed, and said.
A1_MEMORY = "A page this large needs a lot of memory: about 6 GB at Medium and 9 GB at Realistic."
PAPER_TOOLTIPS = {name: _paper_tip(name) for name in PAPERS}
PAPER_TOOLTIPS["A1"] += " " + A1_MEMORY
PAPER_TOOLTIPS[CUSTOM_PAPER] = "A sheet of your own size: set its Width and Height below."
PAPER_CHOICES = (*PAPERS, CUSTOM_PAPER)
LEGEND_TOOLTIPS = {
    NUMBER_ONLY: "Each color's swatch with its number in it, and nothing beside it.",
    NAME: "Each color's everyday name beside its swatch (\"dusty rose\", \"olive green\"): the nearest of about 800 names, every color a different one.",
    NAME_HEX_RGB: "Its name, and under it its hex code and RGB values (\"#C0737A  RGB 192 115 122\"), exactly the color the page is painted with: to find it in a painting app, or match a paint or pencil to it.",
    NAME_RECIPE: "Its name, and how to mix it from the paints you list (Paints…): \"3 Titanium white\", \"1 Ultramarine\", parts of one to three of them, mixed as real paint mixes (blue and yellow make green). A model of paint, not of your own tubes: a place to start. A color no mix comes within 5 ΔE00 of says how far off its closest is. With no paints listed, as Name, hex and RGB. In the look One paint, from its paint, white and black.",
}
LEGEND_FACTS_TOOLTIP = (
    "Print the page's facts over its legend, on an export and on the preview: how hard it is to paint, roughly how "
    "long it takes and how much paint in all; and each color's paint beside its swatch. Coloring on a screen, the "
    "difficulty and the coloring time."
)
FEWEST_PAINTS_TOOLTIP = (
    "Mix the legend's recipes from as few of your paints as still mix every color they can: often about half of a "
    "box of 12. The legend says which paints it needs. In One paint, its paint, white and black stay."
)
LEGEND_TOOLTIP = "What the legend writes beside each color's swatch, to find, buy or mix it by. " + " ".join(
    f"{name}: {tip}" for name, tip in LEGEND_TOOLTIPS.items()
)
COLORS_FROM_TOOLTIP = (
    "Where the page's colors come from. The picture: the colors it finds in it. My paints: the paints or pencils you "
    "list (Paints…), at most as many as Colors asks for, the ones that paint the picture best, each called by its own "
    "name on the legend. Every color on the legend is then one you have; two closer than the color margin are never "
    "both used."
)
# The most colors Always use holds: about half of Hard's colors.
ALWAYS_USE_MOST = 12
ALWAYS_USE_TOOLTIP = (
    "Colors the page always has, exactly, with Colors from: The picture: some of your paints, a sample kit's tubes, or "
    "colors you pick. The page finds the rest of its colors around them, and paints each of them where the picture is "
    "nearest it; a color of the picture within the color margin of one merges into it. One no part of the picture is "
    "near isn't on the page, and the page says so. At most 12."
)
MIX_TOOLTIP = (
    "With My paints: the page may also take colors mixed from two of your paints, in 1 + 1 to 3 + 1 parts, where the "
    "picture has colors none of your paints comes close to. Your paints come first; a mix is added only if it brings "
    "the parts of the picture it paints clearly closer (Mix if closer by) and paints enough of it (and it paints at "
    "least), so a box that covers the picture gets few mixes or none, and a few paints get many. The legend lists "
    "them under Mixed colors, each with its recipe. Mixed as real paint mixes (blue and yellow make green), by a "
    "model: your own paints may mix a little differently."
)
MEDIUM_TOOLTIPS = {
    difficulty.PAPER_MEDIUM: "Colored on paper, with paints or pencils: colors darker than the darkest black on paper "
    "look alike there, so they also keep the color margin as printed.",
    difficulty.SCREEN_MEDIUM: "Colored on a screen, in an app such as Procreate: every color is picked exactly, so "
    "there is no darkest black on paper, and the color margin is at most "
    f"{difficulty.SCREEN_MARGIN_DE00:g} ΔE00, enough to keep two neighboring regions apart. More of the picture's "
    "shades stay on the legend.",
}
BACKGROUND_TOOLTIPS = {
    AS_IS: "The background gets as much detail as the difficulty gives the whole page.",
    SIMPLER: "Regions in the background are at least twice the smallest size: fewer of them to paint.",
    SIMPLEST: "Regions in the background are at least four times the smallest size: a few broad areas.",
    LEAVE_BLANK: "Only the subject is painted, cut out to its edge; the background is left as paper, sketched in light "
                 "lines with no numbers. Uses the subject model, downloaded once if the app doesn't have it.",
}
BACKGROUND_TOOLTIP = (
    "How much detail the page spends around the faces and subject found in a photograph or painting, or whether it "
    "paints the subject alone. Where none is found, it changes nothing. "
) + " ".join(f"{name}: {tip}" for name, tip in BACKGROUND_TOOLTIPS.items())
MEDIUM_TOOLTIP = "What the page will be colored with. " + " ".join(
    f"{name}: {tip}" for name, tip in MEDIUM_TOOLTIPS.items()
)
EDGES_TOOLTIPS = {
    SMOOTH: "The regions' boundaries follow the picture's own curves, smoothed.",
    STRAIGHT: "Every region a facet: its boundaries a few straight sides, to mask with tape or paint with crisp "
              "corners, like cut paper. Set how far a side may stray with Straightness. A cartoon's lines are its own "
              "and stay.",
}
MAKE_TOOLTIPS = {
    PAINT: "The page to paint by numbers: regions in colors, numbered, with a legend.",
    GLASS: "A pattern of pieces to cut from sheet glass, a lead or foil line between them: no piece too narrow or small "
           "to cut, and every one with an inside curve it can't follow, or a ring round another, cut in two. Set the "
           "limits below; they are cautious approximations.",
    FAUX_GLASS: "The same pattern to paint on a pane with liquid leading: its pieces as the Difficulty makes them, none cut.",
    PUNCH: "The page for a punch needle or a rug: no region narrower than a loop or smaller than two loops by two, and the "
           "pattern printed mirrored, as it is worked from the back (the color guide and the screen show the front). "
           "The facts count yarn.",
}
MAKE_TOOLTIP = "What the page is made as. " + " ".join(f"{name}: {tip}" for name, tip in MAKE_TOOLTIPS.items())
EDGES_TOOLTIP = (
    "How the regions' boundaries run, on a picture drawn from its colors. " + " ".join(
        f"{name}: {tip}" for name, tip in EDGES_TOOLTIPS.items())
)
LOOK_TOOLTIPS = {
    looks.COLORS: "The picture's own colors.",
    looks.GRAYS: "Every color the gray as light as it: a study in values, painted in black, white and the grays "
                 "between.",
    looks.ONE_PAINT: "Every color one paint mixed with white or black, as light as it: a study in one tube, three in "
                     "all. Pick the paint beside it; the legend's recipes (Name and recipe) mix each color from it.",
    looks.SEPIA: "Every color the warm brown as light as it, as an old photograph's print: near-black brown to cream.",
    looks.DUOTONE: "Every color as light as it on a run from one color you pick in the shadows to another in the "
                   "lights, as a two-ink print: pick both beside it.",
}
LOOK_TOOLTIP = (
    "The colors the page is made in. What is in the picture (faces, subject, text) is found as it is; then its colors "
    "are made in the look, kept the Look's color margin apart. "
) + " ".join(f"{name}: {tip}" for name, tip in LOOK_TOOLTIPS.items())


@dataclass(frozen=True)
class Choice:
    """A setting that isn't a slider: one of ``options`` (``ENUM``), on or off (``BOOL``), or the painter's paints
    (``PAINTS``, a tuple of (name, (r, g, b))). ``field`` names the pipeline field it sets directly ("Owner.field"),
    if it sets one; the others (the difficulty, the tone, Coloring on, Colors from) set others' values."""

    name: str
    label: str
    kind: str
    default: object
    key: str
    category: str
    section: str
    level: str
    tooltip: str
    options: tuple = ()
    option_tips: Mapping[str, str] = dataclasses.field(default_factory=dict)
    field: str = ""
    policy: str = EXPLICIT
    aliases: tuple = ()
    enabled_when: Callable[[Mapping], str | None] | None = None

    def check(self, value) -> str | None:
        """Why ``value`` can't be this setting's, or None if it can."""
        if self.kind == ENUM:
            return None if value in self.options else f"{value!r} is not one of {', '.join(self.options)}"
        if self.kind == BOOL:
            return None if isinstance(value, bool) else f"{value!r} is not on or off"
        if not isinstance(value, tuple) or not all(
            isinstance(p, tuple) and len(p) == 2 and isinstance(p[0], str) and len(p[1]) == 3 for p in value
        ):
            return "not a list of paints, (name, (r, g, b)) each"
        return None

    def disabled_reason(self, chosen: Mapping) -> str | None:
        """Why it means nothing with the document's choices ``chosen`` (by name), or None while it does."""
        return None if self.enabled_when is None else self.enabled_when(chosen)


CHOICES: tuple[Choice, ...] = (
    Choice("preset", "Difficulty", ENUM, difficulty.DEFAULT_PRESET, "difficulty/preset", GENERATION, "Difficulty",
           INTENT, "How fine the page is: each level sets the difficulty's settings at once.",
           options=tuple(difficulty.preset_names()), option_tips={CUSTOM: CUSTOM_TOOLTIP},
           aliases=("level", "difficulty", "preset")),
    Choice("make", "Make", ENUM, PAINT, "handling/make", GENERATION, "Make", INTENT, MAKE_TOOLTIP,
           options=MAKES, option_tips=MAKE_TOOLTIPS, field="Handling.make",
           aliases=("stained glass", "glass", "faux glass", "leaded glass", "lead came", "suncatcher", "window", "punch needle",
                    "rug", "tufting", "needle", "yarn", "mirrored")),
    Choice("paper", "Paper", ENUM, DEFAULT_PAPER, "style/paper", DOCUMENT, "Page", INTENT, PAPER_TOOLTIP,
           options=PAPER_CHOICES, option_tips=PAPER_TOOLTIPS, field="PageStyle.paper",
           aliases=("sheet", "page size", "A3", "A2", "A1", "letter", "legal", "tabloid", "ledger", "US", "canvas",
                    "custom size")),
    Choice("medium", "Coloring on", ENUM, difficulty.DEFAULT_MEDIUM, "difficulty/medium", COLORS, "Medium", INTENT,
           MEDIUM_TOOLTIP, options=tuple(difficulty.MEDIA), option_tips=MEDIUM_TOOLTIPS,
           aliases=("screen", "procreate", "digital", "paper")),
    Choice("edges", "Edges", ENUM, SMOOTH, "handling/edges", GENERATION, "Shape", INTENT, EDGES_TOOLTIP,
           options=EDGES, option_tips=EDGES_TOOLTIPS, field="Handling.edges",
           aliases=("geometric", "facets", "low poly", "polygons", "straight lines", "cut paper", "angular")),
    Choice("look", "Look", ENUM, looks.COLORS, "handling/look", COLORS, "Look", INTENT, LOOK_TOOLTIP,
           options=looks.LOOKS, option_tips=LOOK_TOOLTIPS, field="Handling.look",
           aliases=("grays", "greys", "grayscale", "black and white", "monochrome", "values", "value study")),
    Choice("look_colors", "Look's colors", PAINTS, (), "handling/look_colors", COLORS, "Look", PRECISE,
           "The colors the look is made with. One paint: the paint, one of your paints, a tube of a sample kit, or "
           "any color you pick; a paint mixes with Titanium white and Mars black, and the legend's recipes say how; "
           "a picked color is no tube, so its page has no recipes. Duotone: the shadows' color and the lights'.",
           field="Handling.look_colors",
           aliases=("one paint", "tube", "the look's paint", "the look's colors"), enabled_when=_with_colors),
    Choice("subject_in_color", "Subject in color", BOOL, False, "handling/subject_in_color", COLORS, "Look", INTENT,
           "Keep the subject in its own colors, the background in the look: the subject cut out as Leave blank cuts "
           "it (the subject model, moved by your Keep and Blank strokes), fading into the look over half a "
           "millimeter. Its colors are the picture's, or with Colors from: My paints, your paints (and their "
           "mixes, with Mix colors from my paints). Without a subject to cut out, the whole page is in the look, "
           "and the page says why.",
           field="Handling.subject_in_color", aliases=("color splash", "colour splash", "subject in colour",
                                                       "selective color"), enabled_when=_in_a_look),
    Choice("colors_from", "Colors from", ENUM, PICTURE_COLORS, "difficulty/colors_from", COLORS, "Source of colors",
           INTENT, COLORS_FROM_TOOLTIP, options=COLORS_FROM, aliases=("my paints", "pencils", "kit"),
           enabled_when=_with_paints),
    Choice("paints", "Paints", PAINTS, (), "difficulty/paints", COLORS, "Source of colors", PRECISE,
           "List the paints or pencils you have, or load them from a palette file.", field="Handling.paints",
           aliases=("paints", "pencils", "kit", "palette file")),
    Choice("always_use", "Always use", PAINTS, (), "difficulty/always_use", COLORS, "Source of colors", PRECISE,
           ALWAYS_USE_TOOLTIP, field="Handling.always_use",
           aliases=("lock colors", "fixed colors", "keep a color", "must have", "always"),
           enabled_when=_from_the_picture),
    Choice("mix_paints", "Mix colors from my paints", BOOL, False, "difficulty/mix_paints", COLORS, "Mixing", PRECISE,
           MIX_TOOLTIP, field="Handling.mix_paints", aliases=("mixing", "mixes"),
           enabled_when=lambda chosen: _with_paints(chosen) or (None if chosen.get("colors_from") == MY_PAINTS
                                                                else "Only with Colors from: My paints.")),
    Choice("tone", "Tone", ENUM, DEFAULT_TONE, "style/tone", DOCUMENT, "Tone", INTENT,
           "How dark the lines, numbers and leaders print: each tone sets the three grays at once.",
           options=(*TONES, CUSTOM_TONE), option_tips={**TONE_TOOLTIPS, CUSTOM_TONE: CUSTOM_TONE_TOOLTIP},
           policy=DEBOUNCED, aliases=("line darkness", "light lines")),
    Choice("legend_detail", "Legend", ENUM, DEFAULT_LEGEND_DETAIL, "style/legend", DOCUMENT, "Legend", INTENT,
           LEGEND_TOOLTIP, options=LEGEND_DETAILS, option_tips=LEGEND_TOOLTIPS, field="PageStyle.legend_detail",
           policy=IMMEDIATE, aliases=("legend", "names", "hex", "recipes")),
    Choice("legend_facts", "Page facts on the legend", BOOL, False, "style/legend_facts", DOCUMENT, "Legend", PRECISE,
           LEGEND_FACTS_TOOLTIP, field="FactsSettings.on_legend", policy=IMMEDIATE,
           aliases=("facts", "difficulty", "painting time", "paint", "ml", "milliliters")),
    Choice("fewest_paints", "Fewest paints", BOOL, False, "style/fewest_paints", DOCUMENT, "Legend", PRECISE,
           FEWEST_PAINTS_TOOLTIP, policy=IMMEDIATE, aliases=("fewest tubes", "which tubes", "buy", "shopping list"),
           enabled_when=lambda chosen: None if chosen.get("legend_detail") == NAME_RECIPE
           else "Only with Legend: Name and recipe."),
    Choice("line_art", "Print line art's own ink", BOOL, True, "handling/line_art", SOURCE, "Picture handling",
           PRECISE, "On a cartoon or a comic, print its ink lines and paint the areas they enclose. Off, it is drawn "
           "from its colors like a photograph.", field="Handling.line_art", aliases=("cartoon", "comic", "ink lines")),
    Choice("detail", "More detail on faces and subject", BOOL, True, "handling/detail", SOURCE, "Picture handling",
           PRECISE, "On a photograph or a painting, regions in the faces and the subject found may be smaller (see "
           "Face and subject detail), a face is painted in a few tones, and its thin dark marks (pupils, lip lines) "
           "are printed.", field="Handling.detail", aliases=("faces", "subject", "saliency")),
    Choice("background", "Background", ENUM, AS_IS, "handling/background", SOURCE, "Picture handling", PRECISE,
           BACKGROUND_TOOLTIP, options=tuple(BACKGROUNDS), option_tips=BACKGROUND_TOOLTIPS,
           field="Handling.background", aliases=("simplify", "busy background", "focus", "simpler"),
           enabled_when=_unless("detail", ONLY_WITH_DETAIL)),
    Choice("text", "Print text", BOOL, True, "handling/text", SOURCE, "Picture handling", PRECISE,
           "Print the letters of the signs, titles and captions found in the picture, their ground left bare, and "
           "keep the numbers off them.", field="Handling.text", aliases=("text", "lettering", "OCR")),
)
_CHOICES = {choice.name: choice for choice in CHOICES}
SWITCHES = ("line_art", "detail", "text")

# The pipeline fields no entry sets: worked out from others, or fixed.
INTERNAL_FIELDS = {
    "PageStyle.min_line_width_px": "the thinnest a line is drawn in pixels, from the page's resolution",
    "PageStyle.leader_dot_ratio": "the leader's dot, a fixed multiple of its width",
    "PageStyle.pattern": "whether the lines are a pattern's (Make says: Stained glass or Faux stained glass)",
    "PageStyle.mirror": "whether the pattern prints mirrored (Make says: Punch needle, worked from the back)",
    "Handling.strokes": "the detail strokes, painted on the canvas with the detail brush rather than set",
    "Handling.edits": "the region edits, made on the page's regions by hand rather than set",
}


def choice(name: str) -> Choice:
    """The choice ``name``; KeyError if there is none."""
    return _CHOICES[name]


def entry(name: str) -> Setting | Choice:
    """The registry's entry ``name``, slider or choice; KeyError if there is none."""
    return _BY_NAME[name] if name in _BY_NAME else _CHOICES[name]


def entries() -> tuple[Setting | Choice, ...]:
    """Every entry: the sliders, then the choices."""
    return (*SETTINGS, *CHOICES)


def update_policy(names) -> str:
    """How a change to the entries ``names`` is applied, all together: with Generate (``EXPLICIT``) if any of them
    makes the page again; else a moment after the last change (``DEBOUNCED``) if any draws it again; else at once
    (``IMMEDIATE``), as nothing but what is drawn over the page changed, or nothing at all. A name the registry
    doesn't know waits for Generate."""
    policies = set()
    for name in names:
        try:
            policies.add(entry(name).policy)
        except KeyError:
            return EXPLICIT
    for policy in (EXPLICIT, DEBOUNCED):
        if policy in policies:
            return policy
    return IMMEDIATE


def find(text: str) -> list[Setting | Choice]:
    """The entries whose label, name or aliases hold ``text`` (case aside), in registry order."""
    needle = text.strip().lower()
    if not needle:
        return []
    return [e for e in entries() if any(needle in word.lower() for word in (e.label, e.name, *e.aliases))]


def preset_values(preset: str) -> dict[str, float]:
    """The values the difficulty ``preset`` gives the settings it owns."""
    params = difficulty.params_for_preset(preset)
    return {s.name: getattr(params, s.name) for s in SETTINGS if s.preset_owned}


def factory_values() -> dict[str, float]:
    """Every slider's value as the app starts: the default preset's difficulty, the default tone's grays."""
    return {s.name: s.default for s in SETTINGS}



def setting(name: str) -> Setting:
    """The setting for the field ``name``; KeyError if the app offers no such setting."""
    return _BY_NAME[name]


def in_group(group: str) -> list[Setting]:
    """The settings shown in ``group``, in the order the panel shows them."""
    return [s for s in SETTINGS if s.group == group]


def values(
    params: DifficultyParams, style: PageStyle, handling: Handling, facts: FactsSettings = FactsSettings()
) -> dict[str, float]:
    """Every setting's value in the four objects, by name."""
    owners = {DIFFICULTY: params, STYLE: style, HANDLING: handling, FACTS: facts}
    return {s.name: getattr(owners[s.owner], s.name) for s in SETTINGS}


def apply(
    chosen: Mapping[str, float],
    params: DifficultyParams,
    style: PageStyle = PageStyle(),
    handling: Handling = Handling(),
    facts: FactsSettings = FactsSettings(),
) -> tuple[DifficultyParams, PageStyle, Handling, FactsSettings]:
    """The four objects with the settings in ``chosen`` (name to value) set, each held within its range.

    Raises KeyError for a name that is not a setting.
    """
    changes: dict[str, dict[str, float]] = {DIFFICULTY: {}, STYLE: {}, HANDLING: {}, FACTS: {}}
    for name, value in chosen.items():
        s = setting(name)
        changes[s.owner][name] = s.clamp(value)
    return (
        dataclasses.replace(params, **changes[DIFFICULTY]),
        dataclasses.replace(style, **changes[STYLE]),
        dataclasses.replace(handling, **changes[HANDLING]),
        dataclasses.replace(facts, **changes[FACTS]),
    )
