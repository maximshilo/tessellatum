"""Top-level orchestration: image -> quantize -> regions -> render -> legend."""

from __future__ import annotations

import math
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Hashable, TypeVar

import cv2
import numpy as np
from PIL import Image

from tessellatum.core import faces, ink, kernels, looks, marks, mixing, models, redraw, subject, text, tones
from tessellatum.core.edits import EditOutcome, Footprint, RegionEdit, apply_edits
from tessellatum.core.difficulty import DifficultyParams
from tessellatum.core.labels import text_box_size
from tessellatum.core.color_names import legend_names
from tessellatum.core.legend import LegendFacts, render_legend
from tessellatum.core.painting import Painting, Version, render_version
from tessellatum.core.print_size import A4, MM_PER_INCH, PaperFormat, long_edge_at_dpi, print_scale
from tessellatum.core.quantize import MIX_GAIN_DE00, MIX_MIN_SHARE, MixRule, quantize
from tessellatum.core.regions import (
    CornerRule,
    Region,
    build_regions,
    detail_ink,
    extract_regions,
    join_ink,
    leave_pockets,
    look_through_hatching,
    merge_cramped,
    paint_over_thin_ink,
    settle_enclosed,
    WEIGHT_UNIT,
    split_areas,
    weight_map,
)
from tessellatum.core.boundaries import trace_boundaries
from tessellatum.core.straight import straighten_regions
from tessellatum.core import glass
from tessellatum.core.render import PAPER, Label, PageDrawing, PageStyle, RenderedPage, ink_coverage, render_page
from tessellatum.core.stages import Lazy, Result, Stage
from tessellatum.core import strokes as brush
from tessellatum.core.strokes import DetailStroke
from tessellatum.core.text import MAX_BOX_HEIGHT_MM as MAX_TEXT_HEIGHT_MM
from tessellatum.core.texture import smooth_regions

PREVIEW_LONG_EDGE = 1100

# How much of the page's detail the background gets: everywhere but the faces and subject found, on a picture drawn
# from its colors. Each choice is how many eighths a pixel there counts toward its region's area (see
# ``regions.weight_map``): once as it is, half for simpler, so its regions are at least twice the smallest, a quarter
# for simplest, four times. Leave blank keeps the subject, cut out to its edge, and leaves the rest unpainted: its
# regions, as broad as simplest's, are only sketched, in light lines with no numbers (see ``_kept_subject``).
AS_IS, SIMPLER, SIMPLEST, LEAVE_BLANK = "As is", "Simpler", "Simplest", "Leave blank"
BACKGROUNDS = {AS_IS: WEIGHT_UNIT, SIMPLER: WEIGHT_UNIT // 2, SIMPLEST: WEIGHT_UNIT // 4, LEAVE_BLANK: WEIGHT_UNIT // 4}
# Why a page asked to leave its background blank was made as is instead (``GeneratedPage.notice``), by code, as the
# window, the API and the command line tell it.
MODEL_MISSING, NO_SUBJECT, FILLS_FRAME, LINE_ART = (
    "subject-model-missing", "no-subject", "subject-fills-frame", "line-art"
)
# How a page's boundaries run (``Handling.edges``): as the picture's own curves, smoothed, or as straight sides: every
# region a facet (see ``straight``). Line art's are its own lines, which a facet would leave: its page says so.
SMOOTH, STRAIGHT = "Smooth", "Straight"
EDGES = (SMOOTH, STRAIGHT)
# How far a straight side may stray from the boundary it replaces, on paper, by default: a facet the size of a thumb.
STRAIGHTNESS_MM = 3.0
STRAIGHT_LINE_ART = "straight-line-art"
# What a page is made as (``Handling.make``): a page to paint by numbers, or a pattern of pieces of glass (see ``glass``),
# real, to be cut from sheets, or faux, painted on a pane, or the page for punch needle (the page at the size of a loop,
# printed mirrored: it is worked from the back). Line art is drawn by its own lines, which pieces would leave: its page is
# made to paint by numbers, and says so.
PAINT, GLASS, FAUX_GLASS, PUNCH = "Paint by numbers", "Stained glass", "Faux stained glass", "Punch needle"
MAKES = (PAINT, GLASS, FAUX_GLASS, PUNCH)
# The narrowest part and the smallest area of a piece of glass, and how deep an inside curve of its outline may be as a
# share of its opening, by default (stated approximations: no one publishes a minimum or a maximum).
NARROWEST_PIECE_MM = 10.0
SMALLEST_PIECE_MM2 = 400.0
DEEPEST_CURVE = 0.5
# How tall a loop of yarn stands, by default: the brush of a page for punch needle, and its smallest region is two
# loops by two. The research measured pages at 10 mm loops on A3 (a stated approximation: needles run from 3 to 12 mm).
LOOP_MM = 10.0
GLASS_LINE_ART = "glass-line-art"
# A color the painter always uses that isn't on the page (``Handling.always_use``): nothing in the picture is nearest
# it, or it is within the margin of another of them.
ALWAYS_UNUSED = "always-use-unused"
# Why a page asked to keep its subject in color is in its look throughout: ``IN_COLOR`` and one of the codes above.
IN_COLOR = "in-color-"
NOTICES = {
    MODEL_MISSING: "Leaving the background blank needs the subject model, which isn't here, so the background is kept "
                   "as is. Download it once: in the app, or with tessellatum-cli models download.",
    NO_SUBJECT: "No one subject stands out from this picture's background, so the background is kept as is. If the "
                "subject is small, crop to it (Frame) and leave the background blank again.",
    FILLS_FRAME: "The subject fills the picture: there is no background to leave blank, so it is kept as is.",
    LINE_ART: "Line art is drawn by its own lines, which a blank background would cut through, so the background is "
              "kept as is.",
    IN_COLOR + MODEL_MISSING: "Keeping the subject in color needs the subject model, which isn't here, so the whole "
                              "page is in the look. Download it once: in the app, or with tessellatum-cli models "
                              "download.",
    IN_COLOR + NO_SUBJECT: "No one subject stands out from this picture's background, so the whole page is in the "
                           "look. If the subject is small, crop to it (Frame) and try again.",
    IN_COLOR + FILLS_FRAME: "The subject fills the picture, so the whole page is in its colors' look: there is no "
                            "background to set apart.",
    IN_COLOR + LINE_ART: "Line art has no subject to cut out, so the whole page is in the look.",
    STRAIGHT_LINE_ART: "Line art is drawn by its own lines, which straight edges would leave, so this page's edges are "
                       "its own, as with Smooth.",
    GLASS_LINE_ART: "Line art is drawn by its own lines, which pieces of glass or loops of yarn would leave, so this page "
                    "is made to paint by numbers.",
    ALWAYS_UNUSED: "Some of the colors you always use aren't on this page: no part of the picture is near enough to "
                   "them, or two of them are too close to tell apart.",
}
# How far a subject kept in color fades into its background in the look: about a brush's edge, so the boundary
# makes no band of slivers between the two.
IN_COLOR_FEATHER_MM = 0.5
# A subject cut out covering less of the picture than this is no subject: a texture's stray patch, a speck. The
# subjectless photographs of the benchmark keep 0-1.7%; every subject at least 21% (blank-background T9).
MIN_KEPT_SHARE = 0.05
# And one covering more is the whole picture: nothing would be left blank but a sliver (the lion's close-up keeps 93%).
MAX_KEPT_SHARE = 0.97
# A cut-out unsure of this share of the picture or more, its map between ``UNSURE`` and 1 - ``UNSURE``, has found no
# one subject but a patch of a texture filling the frame: the brick facade's is 2.3%, every subject's at most 0.9% (T9).
MAX_UNSURE_SHARE = 0.015
UNSURE = 0.2

# A page is made with this many pixels across its brush, by default (see ``working_long_edge``): enough for the brush to
# tell a region as wide as itself from a sliver, and for the regions' edges to follow the picture's finer than the
# brush. At 2, a page is made at about the preview's 1100 px at every level (at most 1108 px), as every page was until
# 0.1.55.
BRUSH_PX = 4.0

# A pixel the letters ink at least this much (of 255: halfway, where their outline runs) is printed ink: it ends the
# lines crossing it, and no label point falls on it.
_LETTERING_PRINTED = 128

# On line art, how many times at most the regions whose numbers found no room are merged and the page drawn again. Once
# was always enough until the letters printed alone (T7.5): then a region merged beside a line of text could still
# find none, at Max on the postcard.
_MERGE_ROUNDS = 3

# Rough share of total generation time each stage takes, used to report real
# (if coarse-grained) percentage progress rather than a fake animation.
_STAGE_PROGRESS = {
    "resize": 2,
    "ink": 10,
    "quantize": 60,
    "regions": 80,
    "contours": 90,
    "render": 100,
}

# What each stage does, as ``StageEvent`` names it: a page made (``generate``) goes through them in this order, the ones
# a picture doesn't need skipped; a page drawn larger (``draw_page``) through "scale" and "render".
STAGES = {
    "resize": "Sizing the picture",
    "ink": "Looking for line art",
    "detect": "Finding faces and the subject",
    "quantize": "Choosing the colors",
    "text": "Finding text",
    "regions": "Building the regions",
    "straighten": "Straightening the edges",
    "cuttable": "Cutting the pieces",
    "edits": "Making your edits",
    "contours": "Outlining the regions",
    "render": "Placing the numbers and drawing the page",
    "scale": "Drawing the regions larger",
}

T = TypeVar("T")


@dataclass(frozen=True)
class StageEvent:
    """A stage of making a page starting, or done (see ``generate``'s ``stage_callback``).

    ``stage`` is its key in ``STAGES`` and ``label`` what it does. Done, ``seconds`` is how long it took, and
    ``cached`` whether everything it needed was in the stage cache (see ``_StageCache``), so that it took next to no
    time.
    """

    stage: str
    label: str
    done: bool = False
    seconds: float = 0.0
    cached: bool = False


class _Stages:
    """Tells ``callback``, if given, as each stage of a page starts and ends (see ``StageEvent``)."""

    def __init__(self, callback: Callable[[StageEvent], None] | None) -> None:
        self._callback = callback
        self._open: tuple[str, float, tuple[int, int]] | None = None

    def start(self, stage: str) -> None:
        """``stage`` starts, and the stage before it, if any, is done."""
        self.end()
        if self._callback is None:
            return
        self._open = (stage, time.perf_counter(), _cache.counts())
        self._callback(StageEvent(stage, STAGES[stage]))

    def end(self) -> None:
        """The stage under way, if any, is done."""
        if self._open is None:
            return
        stage, started, (hits, misses) = self._open
        self._open = None
        now_hits, now_misses = _cache.counts()
        self._callback(StageEvent(
            stage, STAGES[stage], done=True, seconds=time.perf_counter() - started,
            cached=now_misses == misses and now_hits > hits,
        ))


class PipelineCancelled(Exception):
    """Raised internally to unwind ``generate`` when the caller cancels it."""


@dataclass
class PageAnalysis:
    """What a generated page is made of, for measuring it (see ``generate``).

    Colors are indices into ``palette_bgr``. Its first ``legend_size`` colors
    are the legend's, in legend order, so color ``i`` is numbered ``i + 1`` on
    the page. The rest are quantized colors no drawn region has.

    Every region in ``region_id_map`` has an entry in ``regions``, and a
    number, a speck a pixel wide too (see ``regions.extract_regions``). The
    lines come from the region map, not from the regions.

    On line art, the pixels in no region (-1) are the bold printed ink, the
    seam down the middle of a thin line between two regions (or between two
    white areas of one color, kept apart), the bits of bare paper the ink
    encloses that are too small to paint, and the pockets no brush reaches
    against ink it may not go over, left as paper (see
    ``regions.leave_pockets``). The thin ink otherwise belongs to the regions
    whose paint goes over it (see ``regions.look_through_hatching`` and
    ``regions.paint_over_thin_ink``); it is printed all the same.
    """

    region_id_map: np.ndarray  # HxW int32: each pixel's region id, -1 for none
    region_color: np.ndarray  # color of each region id (merged-away ids keep an entry)
    palette_bgr: np.ndarray  # Kx3 uint8, legend colors first
    legend_size: int
    min_region_area_px: int  # merge threshold: smaller regions merge into a neighbor, if they have one
    # HxW bool: where a region may be half as large, each of its pixels there counting twice towards
    # min_region_area_px (see ``regions.build_regions``): the faces found and the subject, on a picture drawn from its
    # colors. The regions lying mostly in the faces are the ones whose tones are settled (see ``tones``). All False on
    # line art, and on a picture with neither.
    detail: np.ndarray
    # HxW bool: the picture's subject, found on it at preview size (see ``subject``), on a picture drawn from its colors;
    # all False on line art, where it isn't looked for.
    subject: np.ndarray
    min_paintable_width_px: float  # brush width: narrower parts of a region are given to a neighbor
    regions: list[Region]  # regions drawn on the page, in region-id order
    labels: list[Label]  # numbers drawn on the page
    # HxW uint8: the ink the lines and the printed ink put on the page, 0 = solid ink, 255 = bare paper.
    outlines: np.ndarray
    # Every line drawn, in drawing order: Nx2 float64 (x, y) points with pixel centers at integer coordinates.
    # One line per boundary between two regions, traced along the pixel cracks and smoothed off them
    # by at most boundaries.MAX_SHIFT_PX.
    # A closed line repeats its first point at the end.
    strokes: list[np.ndarray]
    # HxW uint8: the ink the leader lines of numbers written outside their regions put on the page, as in outlines.
    leaders: np.ndarray
    # Whether the picture is line art, decided on it at preview size (see ``ink``), and HxW bool: the pixels on its
    # ink lines, all False unless it is.
    line_art: ink.LineArt
    ink_lines: np.ndarray
    # HxW bool: the ink printed on the page, solid, in the gray ``ink_gray`` (0 black, 255 white): line art's ink lines,
    # and the patches in the ink's own color taken for it where it runs wider than a line (see ``regions.join_ink`` and
    # ``regions.settle_enclosed``), less the hatching cleared behind numbers written on it. Bold printed ink is in no
    # region, nor is bare paper the ink encloses too small to paint; thin printed ink is in the regions whose paint goes
    # over it. On a picture drawn from its colors, the detail marks printed in its faces, in their own gray (see
    # ``marks``), which lie in the regions around them; all False without faces. On every picture, inside the lines of
    # text found, the printed ink lying in a region is the letters, the pixels they ink at least halfway (see
    # ``lettering``), and no other; the printed ink in no region there is kept. On a picture drawn from its colors,
    # ``ink_gray`` is the gray of the picture under all of it, the faces' marks and the lines of text alike -- under a
    # line's darker side, which is its ground where its letters are light.
    printed_ink: np.ndarray
    ink_gray: int
    # The faces in the picture (see ``faces``), found on it at preview size and given in the page's pixels. On a picture
    # drawn from its colors, they are ``detail``; line art's page doesn't use them.
    faces: list[faces.Face]
    # The lines of text in the picture (see ``text``), found on it once and given in the page's pixels, on every picture.
    text: list[text.TextLine]
    # HxW bool: the pixels inside the lines of text found, where the page prints their letters in ``ink_gray``, their
    # ground bare paper, the lines running through, in place of the printed ink lying in a region (see
    # ``text.lettering`` and ``render.render_page``; printed ink in no region prints solid there too); and HxW uint8,
    # the ink the letters put on the page as ``outlines`` gives it, 0 = solid, 255 = bare paper (255 away from the
    # letters). The pixels they ink at least halfway are printed ink too: in ``printed_ink``, lying in the regions
    # around them, which are painted round them.
    lettering_area: np.ndarray
    lettering: np.ndarray


@dataclass(frozen=True)
class Handling:
    """What the pipeline does with what it finds in a picture, and how. Each switch is on by default.

    Turned off, the page is drawn as if nothing of the kind had been found.
    The subject and text are then not looked for, nor faces but by the
    analysis (as on line art); whether the picture is line art is still
    decided, but not used.

    ``line_art``: a picture found to be line art is drawn from its own ink, printed, and its regions are the areas the
    ink encloses (see ``ink``); off, it is drawn from its colors like any other picture. ``detail``: on a picture drawn
    from its colors, the subject and the faces found get more detail, a face's tones are settled and its thin dark marks
    printed (see ``subject``, ``faces``, ``tones`` and ``marks``). ``text``: the letters in the lines of text found are
    printed, and no number goes on them (see ``text``).

    The rest say how, on paper: on line art, paint goes over ink thinner than ``thin_ink_mm`` (see
    ``regions.look_through_hatching``), and gaps in its lines up to ``ink_gap_mm`` are closed (see ``ink.ink_lines``).
    In a face, a dark mark is printed if it is at least ``mark_contrast`` L* darker than around it and
    ``mark_length_mm`` long (see ``marks``), and a region joins a neighbor while that leaves its pixels less than
    ``face_tone_step_de00`` further from the picture (see ``tones``). A line of text taller than
    ``text_max_height_mm`` is lettering big enough to paint, and is not printed (see ``text.find_text``).

    ``background``, one of ``BACKGROUNDS``: how much detail the rest of a picture drawn from its colors gets beside its
    faces and subject. Simpler and Simplest make its regions at least twice and four times the smallest. Where neither
    a face nor a subject is found, there is no background to tell apart, and it changes nothing.

    ``strokes``, the painter's own (see ``strokes``), on a picture drawn from its colors: each moves the detail where it
    lies a step from what it was, from what the faces, subject and background give, in the order painted; an eraser
    stroke puts back what they give. Where strokes give more detail than those and than the rest, the regions' edges
    are smoothed less with each step (see ``_detail_levels``).

    ``edits``, the painter's own changes to the regions made (see ``edits``): recolors, merges and splits, made in
    order on every picture once its regions are, each where it still finds what it names.

    And how finely: a page is made with ``brush_px`` pixels across its brush on paper (see ``working_long_edge``).

    And with what: ``paints``, the painter's own, or none; and with ``mix_paints``, colors mixed from two of them as
    well, each where it brings the pixels it paints ``mix_gain_de00`` nearer on average and they are at least
    ``mix_min_share_pct`` of the picture (see ``quantize.mixed_palette``).

    ``edges``, one of ``EDGES``: how the regions' boundaries run. Smooth, as the picture draws them; Straight, each a
    few straight sides no further than ``straightness_mm`` from the boundary it replaces, the regions facets (see
    ``straight``). On a picture drawn from its colors; line art keeps its own lines.

    ``make``, one of ``MAKES``: what the page is made as. Paint by numbers, today's page; Stained glass, a pattern of
    pieces to cut from sheet glass, none narrower than ``narrowest_piece_mm`` or smaller than ``smallest_piece_mm2``
    (the brush and the smallest region where those are larger), and every piece with an inside curve deeper than
    ``deepest_curve`` of its opening, or a ring round another, cut in two (see ``glass``); Faux stained glass, the same
    page for painting on a pane, its pieces as the difficulty makes them, none cut; Punch needle, today's page with the
    loop of yarn, ``loop_mm`` tall, for its brush and two loops by two for its smallest region, printed mirrored (see
    ``render.mirrored``): it is worked from the back.

    And in what ``look`` (see ``looks``): the picture's colors mapped, after what is in it has been found, before its
    colors and regions are made of it; Colors, as it is. ``look_colors``, (name, RGB) each, are the colors the look is
    made with, as many as it takes (``looks.ANCHORS``): One paint's paint.
    """

    line_art: bool = True
    detail: bool = True
    text: bool = True
    thin_ink_mm: float = ink.THIN_INK_MM
    ink_gap_mm: float = ink.GAP_MM
    mark_contrast: float = marks.MIN_CONTRAST
    mark_length_mm: float = marks.MIN_LENGTH_MM
    face_tone_step_de00: float = tones.MIN_STEP_DE00
    text_max_height_mm: float = MAX_TEXT_HEIGHT_MM
    background: str = AS_IS
    strokes: tuple[DetailStroke, ...] = ()
    edits: tuple[RegionEdit, ...] = ()
    brush_px: float = BRUSH_PX
    edges: str = SMOOTH
    straightness_mm: float = STRAIGHTNESS_MM
    make: str = PAINT
    narrowest_piece_mm: float = NARROWEST_PIECE_MM
    smallest_piece_mm2: float = SMALLEST_PIECE_MM2
    deepest_curve: float = DEEPEST_CURVE
    loop_mm: float = LOOP_MM
    # The painter's own paints, (name, RGB) each: given, the palette is chosen from them (see ``quantize``) and the
    # legend calls them by their names. Empty, the colors are the picture's own.
    paints: tuple[tuple[str, tuple[int, int, int]], ...] = ()
    # With paints, colors mixed from two of them too, where a mix earns its place (see ``quantize.MixRule``).
    mix_paints: bool = False
    mix_gain_de00: float = MIX_GAIN_DE00
    mix_min_share_pct: float = MIX_MIN_SHARE * 100
    look: str = looks.COLORS
    look_colors: tuple[tuple[str, tuple[int, int, int]], ...] = ()
    # In a look, the subject cut out (as Leave blank cuts it) keeps its own colors, the background in the look.
    subject_in_color: bool = False
    # Colors the palette always has, exactly, (name, RGB) each, a picked color's name empty: the painter's Always use,
    # with the colors the picture's (no paints) and in Colors. K-means finds the rest around them (see ``quantize``).
    always_use: tuple[tuple[str, tuple[int, int, int]], ...] = ()

    def fixed_colors(self) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        """The colors the palette is held to (``always_use``): none with paints, which are all the painter's, nor in a
        look, which makes its colors itself."""
        return self.always_use if not self.paints and self.look == looks.COLORS else ()

    def named_colors(self) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        """The colors the legend calls by the painter's names for them: the paints, and the colors always used."""
        return self.paints + self.fixed_colors()

    def mix_rule(self) -> MixRule | None:
        """The rule mixed colors are chosen by, or None if none are to be."""
        if not (self.mix_paints and self.paints):
            return None
        return MixRule(self.mix_gain_de00, self.mix_min_share_pct / 100)


@dataclass
class PageModel:
    """What a page is made of, at the size it was made at, and with what settings: what ``draw_page`` draws it from at
    a larger size. The region map, colors and palette are as ``PageAnalysis`` gives them, legend colors first."""

    params: DifficultyParams
    style: PageStyle
    handling: Handling
    region_id_map: np.ndarray
    region_color: np.ndarray
    palette_bgr: np.ndarray
    palette_rgb: list[tuple[int, int, int]]
    legend_size: int
    printed_ink: np.ndarray  # HxW bool, as the page was made, before any was cleared behind a number
    clearable: np.ndarray | None  # HxW bool: the ink a number may clear, line art's hatching; None but on line art
    ink_gray: int
    strokes: list[np.ndarray]  # the lines, as the page draws them
    labels: list[Label]  # the numbers, as the page writes them
    line_art: ink.LineArt
    ink_lines: np.ndarray
    drawn_from_colors: bool  # not drawn from line art's ink
    # Each palette color's recipe as the legend writes it ("1 Ivory black" a line) if it is mixed from the paints, None
    # if not; empty with no mixing. Legend colors first, as the palette.
    mixes: list[list[str] | None] = field(default_factory=list)
    # Where the page has more detail and where less, as it was made: each pixel's detail level in steps of 2 from the
    # page's own (HxW int8, from ``strokes.LEAST_STEPS`` to ``strokes.MOST_STEPS``: +2 in the faces and subject on the
    # presets, -1 and -2 in a simpler and simplest background, and the strokes' steps), or None where every pixel is at
    # the page's own: what the app shows the painter as the detail areas. ``detail_base`` is the same without the
    # strokes, what the eraser puts back.
    detail_areas: np.ndarray | None = None
    detail_base: np.ndarray | None = None
    # How far the vote that settles the edges reaches at each pixel, in steps from the page's own, as the strokes moved
    # it (HxW int8, from ``strokes.LEAST_SMOOTHING`` to ``strokes.MOST_SMOOTHING``), or None where it is the page's own.
    smoothing_areas: np.ndarray | None = None
    # What became of each of the painter's region edits (``handling.edits``), in order (see ``edits.EditOutcome``),
    # and the pixels each one made changed (``edits.Footprint``; None for one not made).
    edit_outcomes: tuple[EditOutcome, ...] = ()
    edit_footprints: tuple[Footprint | None, ...] = ()
    # A page that leaves its background blank (``LEAVE_BLANK``): the background's sketch, as the page draws it, and
    # whether it was left blank (no region there, -1 on the map); empty and False on every other page.
    sketch: list[np.ndarray] = field(default_factory=list)
    left_blank: bool = False
    # Whether its subject was kept in color in its look (``Handling.subject_in_color``, the cut-out found).
    in_color: bool = False
    # Whether its regions are facets (``Handling.edges`` Straight, made: not on line art, which keeps its own lines).
    straight: bool = False
    # What each piece of a page of glass says (region id to its number and its glass's letter, "12B"), kept here so that
    # the page drawn larger numbers its pieces as the page it is drawn from does; empty on any other page.
    piece_text: dict = field(default_factory=dict)


@dataclass
class GeneratedPage:
    page: Image.Image
    legend: Image.Image
    palette_rgb: list[tuple[int, int, int]]
    num_colors_used: int
    num_regions: int
    analysis: PageAnalysis | None = None  # only with generate(..., collect_analysis=True)
    color_names: list[str] = field(default_factory=list)  # each legend color's name, as the legend writes it
    drawing: PageDrawing | None = None  # what ``page`` was drawn from, to draw it again off the pixel grid (see ``export``)
    painting: Painting | None = None  # what ``page`` is painted with, for its painted versions (see ``painting``)
    model: PageModel | None = None  # what ``page`` is made of, to draw it again larger (see ``draw_page``)
    # Each legend color's recipe if it is mixed from the painter's paints, None if it is one of them; empty with no
    # mixing (see ``Handling.mix_paints``). The legend lists the mixed colors after the paints.
    mixes: list[list[str] | None] = field(default_factory=list)
    lines: Image.Image | None = None  # "L": ``page`` without its numbers and leaders (the lines version)
    # Why a page asked to leave its background blank was made as is instead: a key of ``NOTICES``; None on any other.
    notice: str | None = None
    _images: dict[Version, Image.Image] = field(default_factory=dict, init=False, repr=False, compare=False)

    def image(self, version: Version = Version.PAGE) -> Image.Image:
        """``version`` of the page (see ``painting``): the page itself, or it painted in. Each is drawn once, when first
        asked for, and kept, so ``page`` and ``painting`` are not to be changed after that."""
        if version not in self._images:
            self._images[version] = render_version(version, self.page, self.painting, self.lines)
        return self._images[version]


class _StageCache:
    """Recent stage results for the most recently used source image.

    Tuning difficulty re-runs the pipeline on one image over and over, and
    the expensive early stages depend on only some parameters (smoothing and
    k-means don't care about the minimum region size, resizing only about the
    output size). Entries are tied to the image *object* through a weak
    reference, so a different or garbage-collected image never gets stale
    results. Image arrays must not be modified in place after being passed in.
    """

    def __init__(self, max_entries: int) -> None:
        self._lock = threading.Lock()
        self._image_ref: weakref.ref | None = None
        self._entries: OrderedDict[Hashable, object] = OrderedDict()
        self._max_entries = max_entries
        self._counts = threading.local()  # this thread's hits and misses (see ``counts``)

    def counts(self) -> tuple[int, int]:
        """How many lookups the calling thread has made that found their entry, and how many that didn't."""
        return getattr(self._counts, "hits", 0), getattr(self._counts, "misses", 0)

    def set_bypassed(self, bypassed: bool) -> None:
        """Whether the calling thread's lookups go past the cache: computed every time, nothing kept, and the
        entries kept for another image left as they are (see ``warm_up``)."""
        self._counts.bypassed = bypassed

    def _count(self, hit: bool) -> None:
        name = "hits" if hit else "misses"
        setattr(self._counts, name, getattr(self._counts, name, 0) + 1)

    def get_or_compute(self, image: np.ndarray, key: Hashable, compute: Callable[[], T]) -> T:
        if getattr(self._counts, "bypassed", False):
            return compute()
        with self._lock:
            if self._image_ref is None or self._image_ref() is not image:
                self._image_ref = weakref.ref(image)
                self._entries.clear()
            if key in self._entries:
                self._entries.move_to_end(key)
                self._count(True)
                return self._entries[key]  # type: ignore[return-value]
        self._count(False)

        value = compute()  # outside the lock: this is the slow part

        with self._lock:
            if self._image_ref() is image:
                self._entries[key] = value
                self._entries.move_to_end(key)
                while len(self._entries) > self._max_entries:
                    self._entries.popitem(last=False)
        return value

    def clear(self) -> None:
        with self._lock:
            self._image_ref = None
            self._entries.clear()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def set_max_entries(self, max_entries: int) -> None:
        with self._lock:
            self._max_entries = max_entries
            while len(self._entries) > max_entries:
                self._entries.popitem(last=False)


# One page touches 9 entries (two sizes of the picture, the line-art decision, its ink, its colors, its faces, subject
# and text, and its regions), so twice that keeps a page's stages while one setting at a time is tried, at a few tens of
# MB a preview.
ENTRIES_PER_PAGE = 9
DEFAULT_CACHE_PAGES = 2
_cache = _StageCache(max_entries=ENTRIES_PER_PAGE * DEFAULT_CACHE_PAGES)


def clear_cache() -> None:
    """Forget cached intermediate results (see ``_StageCache``)."""
    _cache.clear()


def cache_pages() -> int:
    """How many pages' intermediate results are kept."""
    return _cache.max_entries // ENTRIES_PER_PAGE


def set_cache_pages(pages: int) -> None:
    """Keep ``pages`` pages' intermediate results (at least one), forgetting the oldest beyond them now."""
    _cache.set_max_entries(ENTRIES_PER_PAGE * max(1, int(pages)))


def _mix_lines(recipe, paints: tuple[tuple[str, tuple[int, int, int]], ...]) -> list[str] | None:
    """A palette color's recipe from ``quantize`` -- None for a paint, else (paint, parts) each -- as the legend writes
    it: "1 Ivory black" a line."""
    if recipe is None:
        return None
    return mixing.recipe_lines(mixing.Recipe(tuple(recipe), (0, 0, 0), 0.0), paints)


def _paints_bgr(paints: tuple[tuple[str, tuple[int, int, int]], ...]) -> np.ndarray | None:
    """The painter's paints' colors as Mx3 uint8 BGR, or None for none."""
    if not paints:
        return None
    return np.array([rgb for _name, rgb in paints], dtype=np.uint8).reshape(-1, 3)[:, ::-1].copy()


def paintable_limits(model: PageModel) -> tuple[int, float]:
    """The smallest region and the narrowest part of one (in pixels) that ``model``'s page was held to, as the
    edits on it are: what a split's parts must keep."""
    h, w = model.region_id_map.shape
    return _paintable_limits(model.params, (w, h), model.style.paper_format)


def _paintable_limits(params: DifficultyParams, size: tuple[int, int], paper: PaperFormat = A4) -> tuple[int, float]:
    """The region stage's limits for a page of ``size`` (width, height) in pixels, made for ``paper``.

    The difficulty sets the smallest region and the narrowest part of one on
    the printed page -- the brush -- and no region is smaller than the brush's
    footprint, a disk as wide (see ``print_size``), nor than 4 pixels. The
    printed page's size follows the image's shape rather than its pixel
    count, so a preview and an export of one image are held to the same
    physical sizes.
    """
    scale = print_scale(size, paper)
    footprint_mm2 = math.pi * (max(params.min_width_mm, 0.0) / 2) ** 2
    min_area_px = max(4, int(round(scale.mm2_to_px(max(params.min_region_area_mm2, footprint_mm2)))))
    return min_area_px, scale.mm_to_px(max(params.min_width_mm, 0.0))


def export_long_edge(image_bgr: np.ndarray, paper: PaperFormat = A4) -> int:
    """The long edge a page of ``image_bgr`` is laid out at to print: 300 dpi on ``paper``, by the picture's shape (see
    ``print_size``), however many pixels the picture has. Every output is drawn from that layout (see ``draw_page``):
    the PDF, and a PNG at any resolution (see ``export.rasterize``)."""
    h, w = image_bgr.shape[:2]
    return long_edge_at_dpi((w, h), paper=paper)


def working_long_edge(
    image_bgr: np.ndarray, params: DifficultyParams, handling: Handling = Handling(), paper: PaperFormat = A4
) -> int:
    """The long edge a page of ``image_bgr`` is made at: where its brush, ``params.min_width_mm`` on paper, is
    ``handling.brush_px`` pixels across, so that a finer brush gets more pixels. Never less than the preview's 1100 px
    (``PREVIEW_LONG_EDGE``), at which the faces, the subject, the text and whether the picture is line art are found,
    nor more than the print layout's (see ``export_long_edge``), 300 dpi. All on ``paper``, the sheet the page is made
    for, so a larger sheet gets more pixels. A picture with fewer pixels is scaled up to it (see
    ``resize_to_long_edge``): a brush too few pixels across can't tell a region from a sliver, and leaves no room for
    the numbers. A page without a brush is made at the preview's size.

    A page asked for at a larger size is this page drawn there (see ``generate``). The printed page's size follows the
    picture's shape, so a squarer picture, which prints smaller, is made at fewer pixels.
    """
    h, w = image_bgr.shape[:2]
    long_edge = PREVIEW_LONG_EDGE
    if params.min_width_mm > 0 and handling.brush_px > 0:
        px_per_mm = handling.brush_px / params.min_width_mm
        long_edge = max(long_edge, long_edge_at_dpi((w, h), px_per_mm * MM_PER_INCH, paper))
    return min(export_long_edge(image_bgr, paper), long_edge)


def load_image_bgr(path: Path) -> np.ndarray:
    """Load any image format via Pillow, return an OpenCV-style BGR array."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        return cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)


def resize_to_long_edge(image_bgr: np.ndarray, long_edge: int, upscale: bool = False) -> np.ndarray:
    """``image_bgr`` with its long edge ``long_edge``, area-averaged down; a smaller picture as it is, or, with
    ``upscale``, scaled up (bicubic) -- as a page is made and drawn, at the pixels its paper asks for."""
    h, w = image_bgr.shape[:2]
    current_long_edge = max(h, w)
    if current_long_edge == long_edge or (current_long_edge < long_edge and not upscale):
        return image_bgr
    scale = long_edge / current_long_edge
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image_bgr, new_size, interpolation=interpolation)


# The stages a page is made in (see ``stages``): each result is kept, and keyed, by what it was made of. Each step
# calls what it uses through its module, as it runs, so a test can stand in for one.


def _picture(image_bgr: np.ndarray) -> Result:
    """The picture itself, as the result its page's stages are made of. The stage cache holds one picture's results
    (see ``_StageCache``), so its key says nothing more."""
    return Result(image_bgr, ("picture",))


def _page_size(picture: np.ndarray, long_edge: int) -> np.ndarray:
    return resize_to_long_edge(picture, long_edge, upscale=True)


def _preview_size(picture: np.ndarray) -> np.ndarray:
    return resize_to_long_edge(picture, PREVIEW_LONG_EDGE)


def _line_art(preview: Lazy) -> ink.LineArt:
    return ink.line_art(preview())


def _ink(line_art: Lazy, preview: Lazy, page: np.ndarray, gap_mm: float) -> tuple[ink.LineArt, np.ndarray]:
    """Whether the picture is line art, decided on it at preview size, and ``page``'s ink lines, gaps up to ``gap_mm``
    closed: at preview size, the picture measured once for both, and the decision kept as the line art stage's."""
    picture = preview()
    if picture is page:
        decision, lines = ink.find_ink(page, gap_mm=gap_mm)
        return line_art.keep(decision), lines
    decision = line_art()
    if not decision.is_line_art:
        return decision, np.zeros(page.shape[:2], dtype=bool)
    return decision, ink.ink_lines(page, gap_mm)


def _faces(preview: np.ndarray) -> list[faces.Face]:
    return faces.find_faces(preview)


def _subject(preview: np.ndarray) -> np.ndarray:
    return subject.find_subject(preview)


def _cutout(preview: Lazy) -> np.ndarray:
    return subject.find_cutout(preview())


def _text(preview: np.ndarray, picture: np.ndarray, max_height_mm: float) -> list[text.TextLine]:
    return text.find_text(preview, picture, max_height_mm)


def _look(page: np.ndarray, look: str, anchors: tuple) -> np.ndarray:
    """``page`` in ``look``, made with the colors ``anchors`` (RGB each): a look's colors, not their names, make it."""
    return looks.apply(look, page, tuple(("", rgb) for rgb in anchors))


def _look_in_color(page: np.ndarray, mapped: np.ndarray, kept: tuple) -> np.ndarray:
    """``mapped``, ``page`` in a look, with the subject ``kept`` cut out keeping ``page``'s colors, fading into the
    look over ``IN_COLOR_FEATHER_MM``."""
    in_color = kept[0]
    h, w = page.shape[:2]
    sigma = max(0.5, print_scale((w, h)).mm_to_px(IN_COLOR_FEATHER_MM) / 2)
    alpha = cv2.GaussianBlur(in_color.astype(np.float32), (0, 0), sigma)[..., None]
    return np.clip(np.rint(page * alpha + mapped * (1 - alpha)), 0, 255).astype(np.uint8)


def _made_elsewhere(*_inputs, **_values):
    """The step of a stage whose value is made through the functions the tests stand in for (``detect_cutout``,
    ``detect_faces``, ``detect_subject``) and keyed as its result with ``Stage.given``: never run."""
    raise NotImplementedError("this stage's value is made by its caller and keyed with Stage.given")


def _quantize(picture: np.ndarray, ink: tuple | None, keep, found: tuple | None, kept: tuple | None, *,
              halo_px: float, paints: tuple, mix: MixRule | None, fixed: tuple, params: DifficultyParams) -> tuple:
    """The quantize stage's step (see ``quantize``): ``picture`` in its look, line art's ``ink`` (the ink stage's value)
    or None, ``keep`` the detail kept (the found or detail levels stage's value), ``found`` the faces and subject found,
    ``kept`` the subject a page leaving its background blank keeps; the painter's ``paints``, ``fixed`` colors (RGB) and
    ``mix`` rule. Left blank, the background takes none of the colors: the subject has them all."""
    keep_mask = None if keep is None else keep.detail if isinstance(keep, _Detail) else keep[2]
    return quantize(
        picture, params.num_colors, params.blur_sigma, min_de00=params.palette_margin_de00,
        ink=None if ink is None else ink[1], halo_px=halo_px, paper_black_lstar=params.paper_black_lstar,
        keep=keep_mask, paints_bgr=_rgb_bgr(paints), mix=mix, faces=None if found is None else found[0],
        within=None if kept is None else kept[0], fixed_bgr=_rgb_bgr(fixed),
    )


def _rgb_bgr(colors: tuple[tuple[int, int, int], ...]) -> np.ndarray | None:
    """RGB ``colors`` as Mx3 uint8 BGR, or None for none (see ``_paints_bgr``)."""
    return _paints_bgr(tuple(("", rgb) for rgb in colors))


def _palette(quantized: tuple, plain: tuple | None, in_color: tuple | None, *, mixed: bool, handling: Handling,
             params: DifficultyParams) -> tuple:
    """The palette stage's step: the colors ``quantized`` found, each with its recipe as the legend writes it if it is
    ``mixed``, put on the look. With ``in_color`` (a kept subject's value), the subject keeps its own colors: in the
    painter's paints, with ``plain`` (the colors found without them) for the background's, or else as found."""
    labels, palette_bgr = quantized[:2]
    # Each palette color's recipe, as the legend writes it, if it is mixed: none without mixing.
    palette_mixes = [_mix_lines(recipe, handling.paints) for recipe in quantized[2]] if mixed else []
    # Exactly on the look, as chosen near it, and still the margin apart (see ``looks``).
    look, anchors = handling.look, handling.look_colors
    free = None  # which colors go on the look: all, unless the subject keeps its own
    subject_area = None if in_color is None else in_color[0]
    if plain is not None:
        # The subject in the painter's paints, the background in the look's steps as chosen without them: chosen from
        # the paints, a gray ground would get the few nearest them, white and black.
        labels, palette_bgr, palette_mixes, free = _paints_in_subject(
            labels, palette_bgr, palette_mixes, plain[:2], subject_area)
    elif subject_area is not None:
        labels, palette_bgr, free = _split_at_subject(labels, palette_bgr, subject_area)
    chosen_bgr, chosen_mixes = palette_bgr, palette_mixes
    labels, palette_bgr = looks.kept_apart(
        look, labels, looks.on_look(look, palette_bgr, anchors, free), params.palette_margin_de00, anchors, free
    )
    if palette_mixes and look != looks.COLORS:
        # A subject kept in color mixed from the paints: its colors keep their recipes, wherever the look moved them
        # in the palette; the look's, and any it averaged, have none.
        recipes = {tuple(int(v) for v in color): lines for color, lines in zip(chosen_bgr, chosen_mixes)}
        palette_mixes = [recipes.get(tuple(int(v) for v in color)) for color in palette_bgr]
        labels, palette_bgr, palette_mixes = _mixes_last(labels, palette_bgr, palette_mixes)
    return labels, palette_bgr, palette_mixes


def _regions(picture: np.ndarray, palette: tuple, ink: tuple | None, levels: _Detail | None, found: tuple | None,
             found_text: list | None, kept: tuple | None, *, halo_px: float, paper: PaperFormat, min_area_px: int,
             min_width_px: float, thin_px: float, params: DifficultyParams, handling: Handling,
             check_cancelled: Callable[[], None]) -> _PageRegions:
    """The regions stage's step (see ``_page_regions``): of ``picture`` in its look, in its ``palette`` (the palette
    stage's value), with line art's ``ink``, the detail ``levels`` (None on line art), the faces ``found``, the text and
    the subject ``kept``."""
    return _page_regions(
        picture, palette[0], palette[1], None if ink is None else ink[1], halo_px,
        levels if levels is not None else _Detail(None, None, None, None, None, None),
        None if found is None else found[0], found_text or [], params, handling, paper, min_area_px, min_width_px,
        thin_px, check_cancelled, None if kept is None else kept[0],
    )


def _edits_step(regions: _PageRegions, palette: tuple, picture: np.ndarray, *, min_area_px: int, min_width_px: float,
                handling: Handling, params: DifficultyParams) -> tuple:
    """The edits stage's step (see ``_edited``): the painter's edits made on ``regions``, in their ``palette``."""
    return _edited(handling, params, regions.region_id_map, regions.region_color, palette[1], regions.printed_ink,
                   picture, min_area_px, min_width_px)


def _straighten_step(
    regions: _PageRegions, levels: _Detail | None, *, tolerance_px: float, min_width_px: float, min_area_px: int,
    colors: int,
) -> _PageRegions:
    """The straighten stage's step (see ``straight.straighten_regions``): ``regions`` with straight sides, the rest of
    what the region stage made left as it was; a region cut below the smallest is merged as the region stage merges
    it, by the weights ``levels`` gives."""
    region_id_map, region_color = straighten_regions(
        regions.region_id_map, regions.region_color, colors, tolerance_px, min_width_px, min_area_px,
        None if levels is None else levels.weights,
    )
    _read_only(region_id_map, region_color)
    return replace(regions, region_id_map=region_id_map, region_color=region_color)


def piece_params(params: DifficultyParams, handling: Handling) -> DifficultyParams:
    """``params`` as a page made as Stained glass is made with them: the brush no narrower than the narrowest piece and the
    smallest region no smaller than the smallest piece (a coarser difficulty keeps its own), and no region smaller in the
    faces and subject, where a piece is as small as anywhere. ``params`` itself for any other page."""
    if handling.make == PUNCH:
        return replace(
            params, min_width_mm=max(params.min_width_mm, handling.loop_mm),
            min_region_area_mm2=max(params.min_region_area_mm2, 4.0 * handling.loop_mm ** 2), detail_weight=1,
        )
    if handling.make != GLASS:
        return params
    return replace(
        params, min_width_mm=max(params.min_width_mm, handling.narrowest_piece_mm),
        min_region_area_mm2=max(params.min_region_area_mm2, handling.smallest_piece_mm2), detail_weight=1,
    )


def _cuttable_step(regions: _PageRegions, *, rules: glass.CuttingRules, check_cancelled) -> _PageRegions:
    """The cuttable stage's step (see ``glass.cuttable``): ``regions`` with every piece that can't be cut from a sheet
    of glass cut in two, a line across each cut."""
    region_id_map, region_color, _cuts = glass.cuttable(regions.region_id_map, regions.region_color, rules, check_cancelled)
    _read_only(region_id_map, region_color)
    return replace(regions, region_id_map=region_id_map, region_color=region_color)


def _sketch_step(regions: _PageRegions, *, smoothing_px: float) -> list[np.ndarray]:
    """The sketch stage's step (see ``_sketch``): the lines of the background ``regions`` left blank."""
    return _sketch(regions.background, smoothing_px)


def _detail_step(found: tuple | None, page: np.ndarray, *, handling: Handling, params: DifficultyParams) -> _Detail:
    """The detail levels stage's step (see ``_detail_levels``): ``found`` the faces and subject found, on ``page``."""
    h, w = page.shape[:2]
    return _detail_levels(None if found is None else found[2], handling, params, (w, h))


PAGE_SIZE = Stage("page size", _page_size)
PREVIEW_SIZE = Stage("preview size", _preview_size)
LINE_ART_FOUND = Stage("line art", _line_art)
INK = Stage("ink", _ink)
FACES = Stage("faces", _faces)
SUBJECT = Stage("subject", _subject)
CUTOUT = Stage("cutout", _cutout)
TEXT = Stage("text", _text)
LOOK = Stage("look", _look)
LOOK_IN_COLOR = Stage("look in color", _look_in_color)
KEPT = Stage("kept subject", _made_elsewhere, cached=False)
# The faces' and subject's areas on the page, and both: (faces or None, subject, both or None).
FOUND = Stage("found", _made_elsewhere, cached=False)
DETAIL_LEVELS = Stage("detail levels", _detail_step, reads=frozenset(
    {"params.detail_weight", "handling.background", "handling.strokes"}), cached=False)
QUANTIZE = Stage("quantize", _quantize, reads=frozenset(
    {"params.num_colors", "params.blur_sigma", "params.palette_margin_de00", "params.paper_black_lstar"}))
PALETTE = Stage("palette", _palette, reads=frozenset(
    {"handling.look", "handling.look_colors", "handling.paints", "params.palette_margin_de00"}), cached=False)
# The lines of text found on the page, those in the subject kept only on a page leaving its background blank.
TEXT_ON_PAGE = Stage("text on page", _made_elsewhere, cached=False)
REGIONS = Stage("regions", _regions, reads=frozenset({
    "params.sharpest_corner_deg", "params.corner_contrast_de00", "params.edge_settling", "params.edge_color_step_de00",
    "params.detail_weight", "params.min_width_mm", "handling.face_tone_step_de00", "handling.mark_contrast",
    "handling.mark_length_mm", "handling.make",
}), cancellable=True)
EDITS = Stage("edits", _edits_step, reads=frozenset({
    "handling.edits", "handling.mix_paints", "handling.paints", "handling.mix_gain_de00", "handling.mix_min_share_pct",
    "params.palette_margin_de00",
}), cached=False)
STRAIGHTEN = Stage("straighten", _straighten_step)
CUTTABLE = Stage("cuttable", _cuttable_step, cancellable=True)
SKETCH = Stage("sketch", _sketch_step)



def detect_ink(
    image_bgr: np.ndarray, resized: np.ndarray, long_edge: int, gap_mm: float = ink.GAP_MM
) -> tuple[ink.LineArt, np.ndarray]:
    """Whether the picture is line art, and the ink lines of ``resized``, its page at ``long_edge``, gaps up to
    ``gap_mm`` closed.

    The decision is made once per picture, on it at preview size, so a
    preview and an export always agree; at preview size the picture is
    measured once for both. Both are cached per image object, as the other
    stages are.
    """
    picture = _picture(image_bgr)
    page = PAGE_SIZE.given(resized, picture, long_edge=long_edge)
    return _ink_of(image_bgr, page, gap_mm).value


def _ink_of(image_bgr: np.ndarray, page: Result, gap_mm: float) -> Result:
    """``detect_ink``'s result for ``page``, the picture's page size stage."""
    preview = PREVIEW_SIZE.lazy(_cache, image_bgr, _picture(image_bgr))
    return INK.run(_cache, image_bgr, LINE_ART_FOUND.lazy(_cache, image_bgr, preview), preview, page, gap_mm=gap_mm)


def detect_faces(image_bgr: np.ndarray, resized: np.ndarray) -> list[faces.Face]:
    """The faces in the picture, in the pixels of ``resized``, its page.

    They are found once per picture, on it at preview size, so a preview and
    an export always agree; that is cached per image object, as the other
    stages are.
    """
    preview = PREVIEW_SIZE.run(_cache, image_bgr, _picture(image_bgr))
    found = FACES.run(_cache, image_bgr, preview).value
    return faces.scaled(found, preview.value.shape[1::-1], resized.shape[1::-1])


def detect_subject(image_bgr: np.ndarray, resized: np.ndarray) -> np.ndarray:
    """The picture's subject, as the pixels of ``resized``, its page (see ``subject``).

    It is found once per picture, on it at preview size, so a preview and an
    export always agree; that is cached per image object, as the other stages
    are.
    """
    preview = PREVIEW_SIZE.run(_cache, image_bgr, _picture(image_bgr))
    probability = SUBJECT.run(_cache, image_bgr, preview).value
    return subject.mask(probability, resized.shape[1::-1])


def _cutout_map(image_bgr: np.ndarray) -> np.ndarray:
    """``subject.find_cutout``'s map of ``image_bgr``, found at preview size once per picture and kept."""
    preview = PREVIEW_SIZE.lazy(_cache, image_bgr, _picture(image_bgr))
    return CUTOUT.run(_cache, image_bgr, preview).value


def cutout_doubt(image_bgr: np.ndarray) -> float:
    """The share of the cut-out's map (see ``detect_cutout``) it is unsure of: between ``UNSURE`` and 1 - ``UNSURE``.
    Raises ``models.ModelMissing`` without its model."""
    probability = _cutout_map(image_bgr)
    return float(((probability > UNSURE) & (probability < 1 - UNSURE)).mean())


def detect_cutout(image_bgr: np.ndarray, resized: np.ndarray) -> np.ndarray:
    """The picture's subject cut out to its edge, for a page that leaves its background blank, as the pixels of
    ``resized``, its page (see ``subject.find_cutout``). Raises ``models.ModelMissing`` without its model.

    It is found once per picture, on it at preview size, as the subject is, and kept in the stage cache: any setting
    changed after uses it again.
    """
    return subject.mask(_cutout_map(image_bgr), resized.shape[1::-1])


def detect_text(
    image_bgr: np.ndarray, resized: np.ndarray, max_height_mm: float = text.MAX_BOX_HEIGHT_MM
) -> list[text.TextLine]:
    """The lines of text in the picture, at most ``max_height_mm`` tall, in the pixels of ``resized``, its page (see
    ``text``).

    They are found once per picture -- on it at half its preview size, and
    where that finds text, again at twice its preview size from the source's
    own pixels -- so a preview and an export always agree; that is cached per
    image object, as the other stages are.
    """
    picture = _picture(image_bgr)
    preview = PREVIEW_SIZE.run(_cache, image_bgr, picture)
    found = TEXT.run(_cache, image_bgr, preview, picture, max_height_mm=max_height_mm).value
    return text.scaled(found, preview.value.shape[1::-1], resized.shape[1::-1])


def warm_up() -> None:
    """Pay one-time start-up costs before the first real generation.

    Loads the compiled region kernels (compiling them if this is the first run
    since install, which takes a few seconds) and runs the whole pipeline once
    on a tiny synthetic image. Meant for a background thread at app start.

    It goes past the stage cache, which keeps one image's stages: a picture
    opened and previewed while it runs keeps its own, for the next preview.
    """
    kernels.warm_up()
    tiny = np.zeros((48, 64, 3), dtype=np.uint8)
    tiny[:, 32:] = (40, 160, 220)
    tiny[12:36, 8:24] = (200, 60, 60)
    _cache.set_bypassed(True)
    try:
        generate(tiny, DifficultyParams(num_colors=4, min_region_area_mm2=500.0, blur_sigma=1.0), long_edge=64)
    finally:
        _cache.set_bypassed(False)


def _scaled_label(label: Label, sx: float, sy: float, size: tuple[int, int], exact: bool = False) -> Label:
    """``label`` on a page ``sx`` x ``sy`` times as large: as large on paper, centered where it was, on the page. With
    ``exact``, in an exact size there (see ``labels.Label.exact``), else in whole pixels."""
    font_size = label.font_size * (sx + sy) / 2
    if not exact:
        font_size = max(1, round(font_size))
    box_width, box_height = text_box_size(label.text, font_size, exact)
    x0, y0, x1, y1 = label.box
    left = max(0, min(int(round((x0 + x1) / 2 * sx - box_width / 2)), size[0] - box_width))
    top = max(0, min(int(round((y0 + y1) / 2 * sy - box_height / 2)), size[1] - box_height))
    leader = None
    if label.leader is not None:
        leader = tuple(tuple(redraw.scaled_points(np.array([point]), sx, sy)[0]) for point in label.leader)
    box = (left, top, left + box_width, top + box_height)
    return replace(label, font_size=font_size, box=box, leader=leader, exact=exact)


def _with_room(
    rendered, page_labels: list[Label], sx: float, sy: float, size: tuple[int, int], exact: bool = False
) -> list[Label] | None:
    """``rendered``'s numbers, each that found no room taking the place ``page_labels`` gave it, scaled, where its box
    meets no line, no other region's own number and no leader of one; None if none does.

    Only a region's own number is moved so, and it comes first: the numbers on a pinched region's other sides (see
    ``labels.find_sides``), found for each size on its own, give way to it -- one whose box or leader the moved number
    meets is left out. ``exact`` is whether ``rendered``'s numbers are in exact sizes (see ``labels.Label.exact``).
    """
    found = {label.region_id: label for label in page_labels if not label.cramped and not label.side}
    labels = list(rendered.labels)
    cramped = [
        index for index, label in enumerate(labels) if label.cramped and not label.side and label.region_id in found
    ]
    if not cramped:
        return None
    leader_ink = rendered.leader_ink or {}

    def inks(label: Label, box: tuple[int, int, int, int]) -> bool:
        """Whether ``label``'s leader puts any ink in ``box`` (x0, y0, x1, y1)."""
        if label.leader is None or label.leader not in leader_ink:
            return False
        left, top, patch = leader_ink[label.leader]
        x0, y0, x1, y1 = box
        rows = slice(max(y0 - top, 0), max(y1 - top, 0))
        columns = slice(max(x0 - left, 0), max(x1 - left, 0))
        return bool(patch[rows, columns].any())

    lines = np.asarray(rendered.outlines) == PAPER
    changed = False
    dropped: set[int] = set()
    for index in cramped:
        moved = _scaled_label(found[labels[index].region_id], sx, sy, size, exact)
        box = tuple(int(v) for v in moved.box)
        x0, y0, x1, y1 = box
        if not lines[y0:y1, x0:x1].all():
            continue
        own = [(i, other) for i, other in enumerate(labels) if i != index and not other.side]
        if any(_overlap(moved.box, other.box) or inks(other, box) for _, other in own):
            continue
        labels[index] = moved
        changed = True
        dropped |= {
            i for i, other in enumerate(labels) if other.side and (_overlap(moved.box, other.box) or inks(other, box))
        }
    if not changed:
        return None
    return [label for i, label in enumerate(labels) if i not in dropped]


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def draw_page(
    page: GeneratedPage,
    image_bgr: np.ndarray,
    long_edge: int,
    progress_callback: Callable[[int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    collect_analysis: bool = False,
    vector: bool = False,
    stage_callback: Callable[[StageEvent], None] | None = None,
) -> GeneratedPage:
    """``page``, made of ``image_bgr`` at a smaller size, drawn at ``long_edge``: the page its preview shows, at print
    size.

    It has the same regions, colors, legend and numbering. The regions are filled inside their outlines, smoothed as
    the lines are (see ``redraw.scaled_regions``); the lines are the page's own, scaled; the printed ink is filled
    inside its smoothed outline (see ``redraw.scaled_ink``); and where the regions and the lines still part by a pixel,
    a dot of line goes on it, so that every region stays closed. The letters in the lines of text are taken again from
    the picture's own pixels at this size, and the numbers placed again, as small as the page's style lets them print
    here (see ``render.render_page``). ``progress_callback``, ``should_cancel``, ``collect_analysis``, ``vector`` and
    ``stage_callback`` are as for ``generate``, the analysis at this size; its stages are "resize", "text" (if the
    page looks for text), "scale" and "render".

    At the size ``page`` was made at, it is drawn from its own regions, lines and ink as they are, with its numbers
    placed again: for vectors, or as they are.

    Raises ValueError if ``page`` has no ``model`` (see ``GeneratedPage``), or ``long_edge`` would draw it smaller.
    """
    model = page.model
    if model is None:
        raise ValueError("the page has no model to draw it from")

    def check_cancelled() -> None:
        if should_cancel is not None and should_cancel():
            raise PipelineCancelled()

    stages = _Stages(stage_callback)
    check_cancelled()
    stages.start("resize")
    style, handling = model.style, model.handling
    page = PAGE_SIZE.run(_cache, image_bgr, _picture(image_bgr), long_edge=long_edge)
    resized = page.value
    h, w = resized.shape[:2]
    h1, w1 = model.region_id_map.shape
    if w < w1 or h < h1:
        raise ValueError(f"a page of {w1} x {h1} px is drawn at {w} x {h}: no smaller")
    sx, sy = w / w1, h / h1
    paper = style.paper_format
    min_area_px, min_width_px = _paintable_limits(model.params, (w, h), paper)
    same_size = (w, h) == (w1, h1)
    found_text = []
    if handling.text:  # the picture's own at this size, before the regions are drawn larger (it needs nothing of them)
        check_cancelled()
        stages.start("text")
        found_text = detect_text(image_bgr, resized, handling.text_max_height_mm)

    check_cancelled()
    stages.start("scale")
    if same_size:
        region_id_map, printed_ink, clearable = model.region_id_map, model.printed_ink, model.clearable
    else:
        region_id_map = redraw.scaled_regions(model.region_id_map, (w, h), style.smoothing_px((w1, h1)))
        printed_ink = redraw.scaled_ink(model.printed_ink, region_id_map, min_width_px / 2)
        clearable = None
    if model.clearable is not None and not same_size:
        # As the page drawn from finds it, here: the hatching a number may clear, but no line.
        thin_px = print_scale((w, h), paper).mm_to_px(handling.thin_ink_mm)
        clearable = detail_ink(region_id_map, printed_ink, thin_px / 2, style.line_width_px((w, h)))
    check_cancelled()
    if model.left_blank and found_text and not same_size:  # as the page drawn from: none in the blank background
        found_text = _lines_in(found_text, region_id_map >= 0)
    in_color = _kept_subject(image_bgr, page, False, handling.strokes) if model.in_color else None
    if in_color is not None and in_color.value[0] is None:
        in_color = None
    letters = (text.lettering(_in_look(image_bgr, page, handling, in_color).value, found_text) if found_text
               else None)
    if letters is not None and not same_size:  # the page drawn from has them so already
        # As ``generate`` prints them: inside a line of text, the letters in place of the ink lying in a region.
        in_no_region = printed_ink & (region_id_map < 0)
        printed_ink = np.where(letters.area, in_no_region | (letters.ink >= _LETTERING_PRINTED), printed_ink)
        if clearable is not None:
            clearable = clearable & ~letters.area
    if same_size:
        strokes, sketch = model.strokes, model.sketch
    else:
        strokes = [redraw.scaled_points(stroke, sx, sy) for stroke in model.strokes]
        sketch = [redraw.scaled_points(stroke, sx, sy) for stroke in model.sketch]
        # Where the regions and the lines still part by a pixel, nothing printed between two regions, a dot of line
        # goes on the pixel. (Inside a line of text, printed ink lying in a region doesn't print: the letters do.)
        solid = printed_ink if letters is None else printed_ink & ((region_id_map < 0) | ~letters.area)
        white = (ink_coverage((w, h), strokes, style.line_width_px((w, h))) == 0) & ~solid
        if letters is not None:
            white &= ~(letters.area & (letters.ink > 0))
        gap_points = np.argwhere(redraw.gaps(region_id_map, white))[:, ::-1].astype(np.float64)
        strokes += [np.repeat(point[None], 2, axis=0) for point in gap_points]
    if progress_callback is not None:
        progress_callback(_STAGE_PROGRESS["contours"])

    check_cancelled()
    stages.start("render")
    regions = extract_regions(
        region_id_map, model.region_color,
        printed=printed_ink if not model.drawn_from_colors or printed_ink.any() else None,
    )
    for region in regions:
        region.text = model.piece_text.get(region.region_id, "")
    printing = dict(
        ink=printed_ink, ink_gray=model.ink_gray, clearable=clearable, lettering=letters, min_side_area_px=min_area_px,
        vector=vector, sketch=sketch,
    )
    rendered = render_page(
        (w, h), regions, region_id_map, style, check_cancelled=check_cancelled, strokes=strokes, **printing
    )
    # A number that finds no room here, where its page found some, goes where its page put it, scaled, if nothing is
    # printed there: line art's regions with no room for a number are merged on the page drawn from, never here.
    labels = _with_room(rendered, model.labels, sx, sy, (w, h), vector)
    if labels is not None:
        rendered = render_page(
            (w, h), regions, region_id_map, style, check_cancelled=check_cancelled, strokes=strokes, labels=labels,
            reuse=rendered, **printing,
        )
    if rendered.printed_ink is not None:
        printed_ink = rendered.printed_ink  # less the hatching cleared behind numbers
    names = legend_names(model.palette_rgb[: model.legend_size], handling.named_colors())
    mixes = model.mixes[: model.legend_size]
    legend = render_legend(
        model.palette_bgr[: model.legend_size], width=w, px_per_mm=print_scale((w, h), paper).px_per_mm,
        detail=style.legend_detail, names=names, mixes=mixes or None, facts=_glass_codes(bool(model.piece_text), model.legend_size),
    )
    painting = Painting(
        region_id_map=region_id_map,
        region_color=model.region_color,
        palette_rgb=model.palette_rgb,
        ink=rendered.picture_ink,
        ink_gray=rendered.drawing.ink_gray,
        lead=_lead(style, (w, h), rendered.strokes),
    )
    if progress_callback is not None:
        progress_callback(_STAGE_PROGRESS["render"])

    analysis = None
    if collect_analysis:
        detail = in_subject = np.zeros((h, w), dtype=bool)
        if model.drawn_from_colors and handling.detail:
            found = detect_faces(image_bgr, resized)
            in_subject = detect_subject(image_bgr, resized)
            detail = in_subject | faces.mask(found, (w, h)) if found else in_subject
        if model.drawn_from_colors:
            stroked = _detail_levels(detail if detail.any() else None, handling, model.params, (w, h)).detail
            detail = stroked if stroked is not None else np.zeros((h, w), dtype=bool)
        analysis = PageAnalysis(
            region_id_map=region_id_map,
            region_color=model.region_color,
            palette_bgr=model.palette_bgr.copy(),
            legend_size=model.legend_size,
            min_region_area_px=min_area_px,
            detail=detail,
            subject=in_subject,
            min_paintable_width_px=min_width_px,
            regions=regions,
            labels=rendered.labels,
            outlines=np.asarray(rendered.outlines),
            strokes=rendered.strokes,
            leaders=np.asarray(rendered.leaders),
            line_art=model.line_art,
            ink_lines=redraw.scaled_up(model.ink_lines, (w, h)),
            printed_ink=printed_ink,
            ink_gray=model.ink_gray,
            faces=detect_faces(image_bgr, resized),
            text=found_text,
            lettering_area=letters.area if letters is not None else np.zeros((h, w), dtype=bool),
            lettering=PAPER - letters.ink if letters is not None else np.full((h, w), PAPER, dtype=np.uint8),
        )
    stages.end()
    return GeneratedPage(
        page=rendered.image,
        legend=legend,
        palette_rgb=model.palette_rgb[: model.legend_size],
        color_names=names,
        mixes=mixes,
        num_colors_used=model.legend_size,
        num_regions=len(regions),
        analysis=analysis,
        drawing=rendered.drawing,
        painting=painting,
        model=model,
        lines=rendered.lines,
    )


def generate(
    image_bgr: np.ndarray,
    params: DifficultyParams,
    long_edge: int,
    progress_callback: Callable[[int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    collect_analysis: bool = False,
    style: PageStyle = PageStyle(),
    handling: Handling = Handling(),
    vector: bool = False,
    stage_callback: Callable[[StageEvent], None] | None = None,
) -> GeneratedPage:
    """Run the full pipeline on ``image_bgr`` and produce a coloring page + legend.

    ``progress_callback``, if given, is called after each pipeline stage with
    a 0-100 percentage reflecting real work completed (not a fake animation).
    ``should_cancel``, if given, is polled between stages, and as the
    numbers are placed, one at a time; when it returns True,
    ``PipelineCancelled`` is raised and no more work is done.
    ``stage_callback``, if given, is told as each stage starts and ends,
    by name, with how long it took and whether the stage cache had it (see
    ``StageEvent`` and ``STAGES``).
    ``collect_analysis`` also returns what the page is made of in
    ``GeneratedPage.analysis`` (see ``PageAnalysis``), for benchmarks and
    tests, with the faces in the picture (on line art, looked for only then).
    The page itself is the same either way. ``style`` says how the page
    is drawn -- line width and the tone of the ink (see ``PageStyle``); it
    changes nothing about which regions the page has. ``handling`` can turn
    off what the pipeline does with the line art, the subject and faces, and
    the text it finds (see ``Handling``): the page is then drawn as if it had
    found nothing of the kind.

    Line art (see ``ink``) is drawn from its own ink: the ink is printed, in
    the artwork's own tone, and the regions are the areas it encloses, colored
    from the fills without the ink or its anti-aliased edge. Their paint goes
    over the ink's thin parts -- hatching, and fine lines as far as their
    middle -- but never over bold ink. Every other picture is drawn from its
    colors alone. Its regions' edges are settled by a vote that smooths them
    where the picture is textured and keeps them on its own edges (see
    ``texture``), and its subject and faces get more detail: a region inside
    the subject or a face the pipeline finds may be half the difficulty's
    smallest (see ``subject``, ``faces`` and ``regions.build_regions``). A
    face's regions are painted in the palette
    colors nearest them, those a faint step in tone from a neighbor joined to
    it (see ``tones``), and the thin dark marks there that no region keeps --
    pupils, eyelid and lip lines, whisker dots -- are printed, in their own
    tone (see ``marks``). The brush is the same everywhere.

    On every picture the letters in the lines of text found -- signs, titles,
    captions -- are printed solid in the ink's tone, and nothing else in their
    lines (see ``text``): dark letters and light letters alike as ink on bare
    paper. The regions are left as they are, and painted round them, and no
    number is written on them or right beside them (see ``labels``).

    Resizing, finding the ink, quantization and the regions are cached per
    image object, so regenerating the same image with a different minimum
    region size, or going back to earlier settings, skips straight to the
    region stages, and with different lines or numbers (anything but the
    paper in ``style``), straight to drawing the page.

    A page is made at its working size at most, where its brush is ``handling.brush_px`` pixels across (see
    ``working_long_edge``): the size the app previews it at. One asked for larger -- an export -- is that page drawn
    at ``long_edge`` (see ``draw_page``), so that an export always has the regions, colors and numbering its preview
    shows. A picture with fewer pixels is scaled up to it.

    With ``vector``, the page is laid out to be drawn as vectors, a PDF (see ``export.save_pdf``): its numbers as
    small as ``style.min_label_pt`` asks, at any fraction of a pixel (see ``render.render_page``). Its regions are
    the same: the page is made as without it, and its numbers placed again (see ``draw_page``).
    """
    working_edge = working_long_edge(image_bgr, params, handling, style.paper_format)
    drawn = long_edge > working_edge
    if drawn or vector:
        made_at = working_edge if drawn else long_edge
        working = _make_page(
            image_bgr, params, made_at,
            None if progress_callback is None else lambda percent: progress_callback(percent * 3 // 4),
            should_cancel, False, style, handling, stage_callback,
        )
        return draw_page(
            working, image_bgr, long_edge, progress_callback, should_cancel, collect_analysis, vector, stage_callback
        )
    return _make_page(
        image_bgr, params, long_edge, progress_callback, should_cancel, collect_analysis, style, handling, stage_callback
    )


@dataclass(frozen=True)
class _PageRegions:
    """What the region stage makes of a picture (see ``_page_regions``), kept in the stage cache, its arrays read-only:
    the regions, each region's color, the printed ink and its gray, and the letters of the lines of text found, if any.
    On line art, ``ink_unlettered`` is the printed ink before the letters took their place in it, from which what a
    number may clear is found (it depends on the line's width, which the regions don't); None on other pictures."""

    region_id_map: np.ndarray
    region_color: np.ndarray
    printed_ink: np.ndarray
    ink_gray: int
    letters: text.Lettering | None
    ink_unlettered: np.ndarray | None
    # A page that leaves its background blank: the background's regions, which the page only sketches (their ids, -1
    # elsewhere: on the subject, which ``region_id_map`` has alone); None on every other page.
    background: np.ndarray | None = None


def _read_only(*arrays) -> None:
    for array in arrays:
        if isinstance(array, np.ndarray):
            array.flags.writeable = False


@dataclass(frozen=True)
class _Detail:
    """How much detail each part of a picture drawn from its colors gets (see ``_detail_levels``).

    ``detail``: where it has more, the faces and subject found, less where strokes took some away, and where strokes
    gave more than the app chose (HxW bool), or None where nowhere: what the palette keeps the colors of
    (``quantize``'s ``keep``) and the analysis reports. ``weights``: the eighths each pixel counts toward its region's
    area (see ``regions.weight_map``), or None where every pixel counts once. ``easing``: in quarters, how far the vote
    that settles the regions' edges reaches at each pixel (HxW uint8: 4 the whole way, 0 not at all, 8 twice as far),
    or None where it reaches the whole way everywhere. ``areas`` and ``base``: ``PageModel.detail_areas`` and
    ``detail_base``; ``smoothing``: ``PageModel.smoothing_areas``."""

    detail: np.ndarray | None
    weights: np.ndarray | None
    easing: np.ndarray | None
    areas: np.ndarray | None
    base: np.ndarray | None
    smoothing: np.ndarray | None


def _detail_levels(
    found: np.ndarray | None, handling: Handling, params: DifficultyParams, size: tuple[int, int]
) -> _Detail:
    """How much detail a picture drawn from its colors gets, on a page ``size`` (width, height): ``found`` (the faces
    and subject, HxW bool, or None) at the difficulty's ``detail_weight``, the rest as ``handling.background`` says,
    and ``handling.strokes`` moving that, and the smoothing, by their strengths (see ``strokes``)."""
    w, h = size
    # With no face or subject found, the whole picture is the background, and is left as it is.
    elsewhere = BACKGROUNDS[handling.background] if found is not None else WEIGHT_UNIT
    base = weight_map((h, w), found, params.detail_weight, elsewhere)
    base_areas = None if base is None else _levels(base)
    if not any(stroke.kind not in brush.CUT_KINDS for stroke in handling.strokes):  # keep and blank move no detail
        return _Detail(found, base, None, base_areas, base_areas, None)
    chosen = base if base is not None else np.full((h, w), WEIGHT_UNIT, dtype=np.uint8)
    weights = brush.weights_with_strokes(handling.strokes, chosen, WEIGHT_UNIT)
    finer = weights > chosen
    detail = finer | (found & ~(weights < chosen)) if found is not None else finer
    smoothing = brush.smoothing_with_strokes(handling.strokes, size)
    easing = None
    if smoothing is not None:
        easing = brush.reach_quarters(smoothing)
        _read_only(easing, smoothing)
    _read_only(weights)
    return _Detail(detail if detail.any() else None, weights, easing, _levels(weights), base_areas, smoothing)


def _levels(weights: np.ndarray) -> np.ndarray | None:
    """``PageModel.detail_areas`` from the eighths each pixel counts: None where all are at the page's own."""
    levels = brush.levels_of(weights, WEIGHT_UNIT)
    if not levels.any():
        return None
    levels.flags.writeable = False
    return levels


def _page_regions(
    resized: np.ndarray,
    labels: np.ndarray,
    palette_bgr: np.ndarray,
    ink_mask: np.ndarray | None,
    halo_px: float,
    levels: _Detail,
    in_faces: np.ndarray | None,
    found_text: list,
    params: DifficultyParams,
    handling: Handling,
    paper: PaperFormat,
    min_area_px: int,
    min_width_px: float,
    thin_px: float,
    check_cancelled: Callable[[], None],
    kept: np.ndarray | None = None,
) -> _PageRegions:
    """The region stage of ``_make_page``: the regions of ``resized``, its page, from ``labels``, its quantized colors,
    as the difficulty and the handling ask, and the ink printed with them. ``found_text`` is the lines of text found in
    it, whose letters are printed. ``levels`` is how much detail each part of it gets (see ``_detail_levels``).

    ``kept`` (HxW bool), on a page that leaves its background blank, is the subject cut out: no region spans its edge,
    each side keeping the brush's rule and the smallest size, and the regions outside it are the page's background,
    left blank (``_PageRegions.background``). Picture drawn from its colors only."""
    h, w = resized.shape[:2]
    ink_gray = 0
    region_labels = labels
    printed_ink = labels >= len(palette_bgr)  # the ink quantize gave no color: all False unless the picture is line art
    if ink_mask is not None:
        ink_gray = ink.ink_gray(resized, printed_ink)
        off_edge = ~ink.near(ink_mask, halo_px)  # a fill's own colors, away from the ink's anti-aliased edge
        labels = join_ink(labels, len(palette_bgr), resized, (ink_gray,) * 3, min_area_px, off_edge)  # a new map
        # The regions are built through hatching, a hatched patch one run of its gaps' colors, but never through a
        # line between two areas a painter sees as two.
        region_labels, corners = look_through_hatching(labels, len(palette_bgr), thin_px, min_width_px)
        printed_ink = (labels >= len(palette_bgr)) | corners
    # The palette can be shorter than the difficulty asked for: colors too
    # close to tell apart are merged (see ``quantize``). Passing the count the
    # difficulty asked for gives the same regions -- the labeling only needs an
    # upper bound -- but not the same meaning, and it sizes its arrays for
    # colors that do not exist.
    # Asked to, a region's corners keep their points where the picture shows them plainly, rather than being rounded
    # to the brush; by default every corner is rounded.
    colors = len(palette_bgr)
    built_palette = palette_bgr
    if kept is not None:
        # Left blank, the background's colors are colors of their own, each one past the palette's: a region is the
        # subject's or the background's, never both, and the brush's rule holds on each side of the cut.
        region_labels = np.where(kept, region_labels, region_labels + colors).astype(np.int32)
        built_palette = np.vstack([palette_bgr, palette_bgr])
    corner_rule = None
    if params.sharpest_corner_deg < 180:
        corner_rule = CornerRule(params.sharpest_corner_deg, params.corner_contrast_de00, resized, built_palette)
    # How many times each pixel counts toward its region's area: more in the faces and subject, so their regions may
    # be smaller, less in the background if it is to be simpler, and as the strokes move it (see ``_detail_levels``).
    weights = levels.weights
    region_id_map, region_color = build_regions(
        region_labels, len(built_palette), min_area_px, min_width_px, corners=corner_rule, weights=weights
    )
    background = None
    if kept is not None:
        # The background's regions come off the page, which keeps the subject's alone; the sketch is drawn from them.
        behind = np.zeros(region_id_map.shape, dtype=bool)
        on_map = region_id_map >= 0
        behind[on_map] = region_color[region_id_map[on_map]] >= colors
        background = np.where(behind, region_id_map, -1).astype(np.int32)
        region_id_map = np.where(behind, -1, region_id_map).astype(np.int32)
    if ink_mask is None:
        # Fur, foliage and stone leave the regions ragged edges no brush can follow: they are settled by a vote of
        # the page around each pixel, held to the picture's own edges. Line art's edges are its ink.
        # Where the strokes asked for more detail than the app chose, the vote reaches less far.
        eased = {} if levels.easing is None else {"easing": levels.easing}
        built_color = region_color
        region_id_map, region_color = smooth_regions(
            resized, region_id_map, built_color, built_palette, min_area_px, min_width_px, levels.detail,
            params.edge_settling, params.edge_color_step_de00, params.detail_weight, corner_rule, weights, **eased,
        )
        if background is not None:  # the sketch's lines settled as the page's are: each side alone, the other none
            background, _ = smooth_regions(
                resized, background, built_color, built_palette, min_area_px, min_width_px, levels.detail,
                params.edge_settling, params.edge_color_step_de00, params.detail_weight, corner_rule, weights, **eased,
            )
    if kept is not None and handling.make in (GLASS, PUNCH):
        # Smoothing settles a region by a vote reaching as far as the brush, which on the broad brush of a piece of glass
        # (up to 25 mm) can carry the subject's regions past its edge, and the background's in. The pieces keep to the
        # subject, as a painted page's do to within a pixel or two, and the sketch to what is behind it.
        region_id_map = np.where(kept, region_id_map, -1).astype(np.int32)
        if background is not None:
            background = np.where(kept, -1, background).astype(np.int32)
    if kept is not None:
        region_color = np.where(region_color >= colors, region_color - colors, region_color).astype(region_color.dtype)
    if in_faces is not None:
        # A face's skin or fur is painted in a few large tones: each region there in the color nearest it, and the ones
        # a faint step from a neighbor joined to it.
        region_id_map, region_color = tones.settle_tones(
            resized, in_faces, region_id_map, region_color, palette_bgr, handling.face_tone_step_de00
        )
        # The thin dark marks in a face that no brush can paint -- pupils, eyelid and lip lines, whisker dots -- merge into
        # the regions around them. They are printed instead, in their own tone, and the regions' paint goes round them.
        printed_ink = marks.detail_marks(
            resized, in_faces, region_id_map, region_color, palette_bgr, print_scale((w, h), paper),
            params.min_width_mm, handling.mark_contrast, handling.mark_length_mm,
        )
        ink_gray = ink.ink_gray(resized, printed_ink)
    ink_unlettered = None
    if ink_mask is not None:
        region_id_map, inked = settle_enclosed(
            region_id_map, region_color, resized, (ink_gray,) * 3, min_width_px, off_edge
        )
        printed_ink |= inked
        # A brush goes over thin ink, which the regions beside it share; a number on hatching may clear it.
        region_id_map = paint_over_thin_ink(
            region_id_map, region_color, printed_ink, thin_px, resized, palette_bgr, off_edge
        )
        # What a brush still can't reach against ink it may not cross is left unpainted, and every white area a brush
        # fits in is a region of its own, with its own number.
        region_id_map = leave_pockets(region_id_map, region_color, printed_ink, min_width_px)
        region_id_map, region_color, corners = split_areas(
            region_id_map, region_color, printed_ink, min_width_px, min_area_px, len(palette_bgr)
        )
        printed_ink |= corners
        ink_unlettered = printed_ink
    # The letters of signs, titles and captions are printed, and nothing else in their lines; the regions are painted
    # round them, and no number may clear them.
    check_cancelled()
    letters = text.lettering(resized, found_text) if found_text else None
    if letters is not None:
        # Inside a line of text the letters take the place of the ink lying in a region, as the page prints them: what
        # is printed there is the letters, and the ink in no region, which keeps two regions apart.
        in_no_region = printed_ink & (region_id_map < 0)
        printed_ink = np.where(letters.area, in_no_region | (letters.ink >= _LETTERING_PRINTED), printed_ink)
        if ink_mask is None:
            # Line art prints in the artwork's own ink. Elsewhere the ink's gray is the picture's under the printed ink,
            # and in the lines of text under their darker side: light letters print in the tone of their dark ground.
            ink_gray = ink.ink_gray(resized, np.where(letters.area, in_no_region | letters.dark, printed_ink))
    _read_only(region_id_map, region_color, printed_ink, ink_unlettered, background)
    if letters is not None:
        _read_only(letters.area, letters.ink, letters.dark)
    return _PageRegions(region_id_map, region_color, printed_ink, ink_gray, letters, ink_unlettered, background)


def _in_look(image_bgr: np.ndarray, page: Result, handling: Handling, in_color: Result | None = None) -> Result:
    """``page``, the picture's page size stage, in ``handling``'s look (see ``looks``): itself in Colors, else mapped
    once and kept in the stage cache. With ``in_color`` (a kept subject stage's result, see ``_kept_subject``, that
    kept one), the subject keeps its colors, fading into the background in the look over ``IN_COLOR_FEATHER_MM``."""
    look, anchors = handling.look, handling.look_colors
    if look == looks.COLORS:
        return page
    mapped = LOOK.run(_cache, image_bgr, page, look=look, anchors=tuple(rgb for _name, rgb in anchors))
    if in_color is None:
        return mapped
    return LOOK_IN_COLOR.run(_cache, image_bgr, page, mapped, in_color)


def _split_at_subject(
    labels: np.ndarray, palette_bgr: np.ndarray, in_color: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``labels`` and ``palette_bgr`` with the subject ``in_color`` (HxW bool) kept in its colors: a color found on
    both sides of it becomes two, the subject's and the background's, so that the background's can go on the look
    (``looks.on_look``); and which colors go there, a bool each. A tan ground and a lion's tan fur are one color in
    the picture as mapped; the fur keeps it, the ground takes the look's."""
    count = len(palette_bgr)
    inside = np.bincount(labels[in_color].ravel(), minlength=count)[:count]
    outside = np.bincount(labels[~in_color].ravel(), minlength=count)[:count]
    both = np.flatnonzero((inside > 0) & (outside > 0))
    split = labels.copy()
    for offset, color in enumerate(both):
        split[(labels == color) & ~in_color] = count + offset
    palette = np.vstack([np.asarray(palette_bgr, dtype=np.uint8).reshape(-1, 3), np.asarray(palette_bgr)[both]])
    free = np.concatenate([inside == 0, np.ones(len(both), dtype=bool)])
    return split, palette.astype(np.uint8), free


def _paints_in_subject(
    labels: np.ndarray, palette_bgr: np.ndarray, mixes: list, plain: tuple, in_color: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list, np.ndarray]:
    """One palette of the subject ``in_color`` (HxW bool) in the colors chosen from the paints (``labels``,
    ``palette_bgr``, ``mixes``, a recipe or None each, or none without mixing) and the background in those chosen
    without them (``plain``: its labels and palette), the colors neither side uses dropped; and which go on the look,
    a bool each: the background's."""
    plain_labels, plain_bgr = plain
    count = len(palette_bgr)
    joined = np.where(in_color, labels, plain_labels + count)
    used = np.bincount(joined.ravel(), minlength=count + len(plain_bgr)) > 0
    new_index = np.cumsum(used) - 1
    palette = np.vstack([np.asarray(palette_bgr, dtype=np.uint8).reshape(-1, 3),
                         np.asarray(plain_bgr, dtype=np.uint8).reshape(-1, 3)])[used]
    free = np.concatenate([np.zeros(count, dtype=bool), np.ones(len(plain_bgr), dtype=bool)])[used]
    recipes = [lines for lines, kept in zip(list(mixes) + [None] * len(plain_bgr), used) if kept] if mixes else []
    return new_index[joined].astype(labels.dtype), palette, recipes, free


def _mixes_last(labels: np.ndarray, palette_bgr: np.ndarray, mixes: list) -> tuple[np.ndarray, np.ndarray, list]:
    """``labels``, ``palette_bgr`` and ``mixes`` (a recipe or None each) with the mixed colors after the rest, in
    order, as the legend lists them (``legend.mixed_from``); a label past the palette (line art's ink) stays."""
    order = [i for i, lines in enumerate(mixes) if lines is None] + [i for i, lines in enumerate(mixes) if lines]
    if order == list(range(len(mixes))):
        return labels, palette_bgr, mixes
    new_index = np.arange(max(int(labels.max()) + 1, len(order)), dtype=labels.dtype)
    new_index[order] = np.arange(len(order), dtype=labels.dtype)
    return new_index[labels], np.asarray(palette_bgr)[order], [mixes[i] for i in order]


def _cut_strokes(strokes: tuple[DetailStroke, ...]) -> tuple[DetailStroke, ...]:
    """The painter's strokes that move the cut-out: Keep and Blank, and the eraser strokes among them, which put back
    what they took (see ``strokes.cut_with_strokes``); none without a Keep or Blank stroke, which nothing moves."""
    if not any(stroke.kind in brush.CUT_KINDS for stroke in strokes):
        return ()
    return tuple(stroke for stroke in strokes if stroke.kind in brush.CUT_KINDS or stroke.kind == brush.ERASE)


def _kept_subject(image_bgr: np.ndarray, page: Result, line_art: bool, strokes: tuple[DetailStroke, ...] = ()) -> Result:
    """What a page that leaves its background blank keeps: the subject cut out (see ``detect_cutout``), as the pixels
    of ``page``, the picture's page size stage, and the painter's keep, blank and eraser ``strokes`` moving it (see
    ``strokes.cut_with_strokes``); or None and why not, a key of ``NOTICES``: ``line_art``, or the cut-out can't run
    here, or it finds no subject (too little of the picture, or, unless the painter has said where it is, a map too
    unsure of where it is), or one filling it. A result whose value is (the subject, or None; why not, or None)."""
    cut = _cut_strokes(strokes)
    preview = PREVIEW_SIZE.lazy(_cache, image_bgr, _picture(image_bgr))
    return KEPT.given(_kept_value(image_bgr, page.value, line_art, cut), CUTOUT.lazy(_cache, image_bgr, preview), page,
                      line_art=line_art, strokes=cut)


def _kept_value(image_bgr: np.ndarray, resized: np.ndarray, line_art: bool,
                strokes: tuple[DetailStroke, ...]) -> tuple[np.ndarray | None, str | None]:
    """``_kept_subject``'s value: made of the cut-out (``detect_cutout``, ``cutout_doubt``) and nothing its key
    doesn't hold."""
    if line_art:
        return None, LINE_ART
    if subject.cutout_state() != subject.READY:
        return None, MODEL_MISSING
    try:
        kept = detect_cutout(image_bgr, resized)
        doubt = cutout_doubt(image_bgr)
    except models.ModelMissing:  # the file won't load, though it is the published one
        return None, MODEL_MISSING
    painted = any(stroke.kind in brush.CUT_KINDS for stroke in strokes)
    if painted:
        kept = brush.cut_with_strokes(strokes, kept)
    share = float(kept.mean())
    if share < MIN_KEPT_SHARE or (doubt >= MAX_UNSURE_SHARE and not painted):
        return None, NO_SUBJECT
    if share > MAX_KEPT_SHARE:
        return None, FILLS_FRAME
    return kept, None


def _found(image_bgr: np.ndarray, page: Result, faces_asked: bool, kept: Result | None) -> Result:
    """The faces (if ``faces_asked``) and the subject on ``page``, the picture's page size stage: the subject found
    (``detect_subject``), or on a page leaving its background blank ``kept``, the subject it keeps (a kept subject
    stage's result), and only the faces in it. A result whose value is (the faces' area or None, the subject's, both
    or None where neither has any), keyed by what they were found from."""
    resized = page.value
    h, w = resized.shape[:2]
    in_faces = None
    if faces_asked:
        found = detect_faces(image_bgr, resized)
        if found:
            in_faces = faces.mask(found, (w, h))
    if kept is not None:  # the cut-out is the subject, and a face in the background is left blank with it
        in_subject = kept.value[0]
        if in_faces is not None:
            in_faces = in_faces & in_subject
            in_faces = in_faces if in_faces.any() else None
    else:
        in_subject = detect_subject(image_bgr, resized)
    both = in_subject | in_faces if in_faces is not None else in_subject
    preview = PREVIEW_SIZE.lazy(_cache, image_bgr, _picture(image_bgr))
    return FOUND.given(
        (in_faces, in_subject, both if both.any() else None),
        FACES.lazy(_cache, image_bgr, preview) if faces_asked else None,
        None if kept is not None else SUBJECT.lazy(_cache, image_bgr, preview), kept, page,
    )


def _text_on_page(image_bgr: np.ndarray, page: Result, max_height_mm: float, kept: Result | None) -> Result:
    """The lines of text on ``page``, the picture's page size stage, at most ``max_height_mm`` tall (``detect_text``),
    and with ``kept`` (a kept subject stage's result) only those in the subject kept, as a result keyed by them."""
    found = detect_text(image_bgr, page.value, max_height_mm)
    if kept is not None:
        found = _lines_in(found, kept.value[0])
    picture = _picture(image_bgr)
    preview = PREVIEW_SIZE.lazy(_cache, image_bgr, picture)
    return TEXT_ON_PAGE.given(found, TEXT.lazy(_cache, image_bgr, preview, picture, max_height_mm=max_height_mm),
                              page, kept)


def _ink_result(image_bgr: np.ndarray, page: Result, gap_mm: float, value: tuple) -> Result:
    """``value``, what ``detect_ink`` found on ``page`` with gaps up to ``gap_mm`` closed, as the ink stage's result."""
    preview = PREVIEW_SIZE.lazy(_cache, image_bgr, _picture(image_bgr))
    return INK.given(value, LINE_ART_FOUND.lazy(_cache, image_bgr, preview), preview, page, gap_mm=gap_mm)


def _lines_in(found_text: list, kept: np.ndarray) -> list:
    """The lines of ``found_text`` mostly in ``kept`` (HxW bool): a blank background prints no letters."""
    size = kept.shape[1::-1]
    inside = []
    for line in found_text:
        box = text.mask([line], size)
        if box.any() and np.count_nonzero(box & kept) * 2 >= np.count_nonzero(box):
            inside.append(line)
    return inside


def _sketch(background: np.ndarray, smoothing_px: float) -> list[np.ndarray]:
    """The lines between the regions of a background left blank (``_PageRegions.background``), smoothed by
    ``smoothing_px``: not along the subject's edge, which the page's own lines draw, nor the page's."""
    h, w = background.shape
    lines = trace_boundaries(background, smoothing_px=smoothing_px, ink=background < 0)
    inside = []
    for line in lines:
        on_edge = (line[:, 0] < 0.5) | (line[:, 0] > w - 1.5) | (line[:, 1] < 0.5) | (line[:, 1] > h - 1.5)
        if np.count_nonzero(on_edge) < 0.9 * len(line):
            inside.append(line)
    return inside


def _edited(handling: Handling, params: DifficultyParams, region_id_map, region_color, palette_bgr, printed_ink,
            resized: np.ndarray, min_area_px: int, min_width_px: float):
    """The regions after ``handling.edits`` (see ``edits.apply_edits``), each color they added's recipe as the legend
    writes it (None for a paint), with mixing on, and each color a change of color made another's, by palette index. A
    color added or changed to is what the paints mix to nearest it, with mixing on: a color the painter can make."""
    recipes: list = []
    new_color = None
    if handling.mix_rule() is not None:
        paints_rgb = [rgb for _name, rgb in handling.paints]

        def new_color(rgb):
            recipe = mixing.recipes([rgb], paints_rgb)[0]
            recipes.append(recipe)
            return recipe.rgb

    edited = apply_edits(
        handling.edits, region_id_map, region_color, palette_bgr, printed_ink, params.palette_margin_de00, new_color,
        resized, min_area_px, min_width_px,
    )
    added_mixes, changed_mixes = [], {}
    if recipes:
        made = {recipe.rgb: recipe for recipe in recipes}

        def lines(index: int):
            b, g, r = (int(v) for v in edited.palette_bgr[index])
            recipe = made[(r, g, b)]
            return None if len(recipe.parts) == 1 else mixing.recipe_lines(recipe, handling.paints)

        added_mixes = [lines(index) for index in edited.added]
        changed_mixes = {index: lines(index) for index in edited.changed}
    return edited, added_mixes, changed_mixes


@dataclass
class _Making:
    """One page being made: what it is made of (``image_bgr`` at ``long_edge``, the difficulty, the handling, which a
    page that can't leave its background blank changes to As is, and the style), and how its making is told and
    stopped (see ``_make_page``)."""

    image_bgr: np.ndarray
    params: DifficultyParams
    handling: Handling
    style: PageStyle
    long_edge: int
    stages: _Stages
    progress_callback: Callable[[int], None] | None
    should_cancel: Callable[[], bool] | None

    def settings(self) -> dict:
        """The settings the stages read, by the names they declare them under (see ``stages.Stage``)."""
        return dict(params=self.params, handling=self.handling)

    def check_cancelled(self) -> None:
        if self.should_cancel is not None and self.should_cancel():
            raise PipelineCancelled()

    def begin(self, stage: str) -> None:
        """``stage`` starts (see ``_Stages``), unless the page is cancelled."""
        self.check_cancelled()
        self.stages.start(stage)

    def report(self, stage: str) -> None:
        """``stage`` is done: the progress it brings the page to."""
        if self.progress_callback is not None:
            self.progress_callback(_STAGE_PROGRESS[stage])


@dataclass
class _Seen:
    """What ``_seen`` found on a page: the stages' results the colors and regions are made of, and what they say."""

    page: Result  # the picture at the page's size
    line_art: ink.LineArt
    ink_lines: np.ndarray
    ink_made: Result | None  # the ink stage's result where the page is drawn by line art's ink, else None
    halo_px: float
    kept_made: Result | None  # the subject a page leaving its background blank keeps, if it keeps one
    in_color_made: Result | None  # the subject kept in color in a look, if it is
    notice: str | None
    found_made: Result | None  # the faces and subject found, on a picture drawn from its colors that asks for them
    levels: _Detail
    levels_made: Result | None  # the detail levels, on a picture drawn from its colors
    keep_made: Result | None  # the detail the palette keeps

    @property
    def kept(self) -> np.ndarray | None:
        return None if self.kept_made is None else self.kept_made.value[0]

    @property
    def in_color(self) -> np.ndarray | None:
        return None if self.in_color_made is None else self.in_color_made.value[0]


def _seen(m: _Making) -> _Seen:
    """The resize, ink, subject and detection stages of ``m``'s page: the picture at the page's size, line art and its
    ink, the subject kept (left blank around it, or in color in a look), the faces and subject found, and how much
    detail each part gets."""
    m.begin("resize")
    page = PAGE_SIZE.run(_cache, m.image_bgr, _picture(m.image_bgr), long_edge=m.long_edge)
    resized = page.value
    h, w = resized.shape[:2]
    m.report("resize")

    m.begin("ink")
    # Through ``detect_ink``, the name the benchmark times the stage by (``benchmarks/bench_case.py``); its page is
    # keyed as ``page`` is.
    line_art, ink_lines = detect_ink(m.image_bgr, resized, m.long_edge, m.handling.ink_gap_mm)
    drawn_by_ink = bool(m.handling.line_art and line_art.is_line_art and ink_lines.any())
    notice = None
    ink_made = _ink_result(m.image_bgr, page, m.handling.ink_gap_mm, (line_art, ink_lines)) if drawn_by_ink else None
    # An anti-aliased edge is at least the pixels right beside the ink, however fine the page.
    halo_px = max(1.0, print_scale((w, h)).mm_to_px(ink.HALO_MM))
    m.report("ink")

    # Line art is drawn by its own lines, which straight edges would leave: its page is as with Smooth, and says so.
    if drawn_by_ink and m.handling.edges == STRAIGHT:
        m.handling = replace(m.handling, edges=SMOOTH)
        notice = STRAIGHT_LINE_ART
    # Line art is drawn by its own lines, which pieces of glass would leave: made to paint by numbers, and says so.
    if drawn_by_ink and m.handling.make != PAINT:
        m.handling = replace(m.handling, make=PAINT)
        notice = GLASS_LINE_ART
    # A piece of glass is no narrower than the glazier can cut it and no smaller than one can hold: the brush and the
    # smallest region are at least that, as the page's own rules say them (see ``piece_params``).
    m.params = piece_params(m.params, m.handling)
    # A pattern of pieces, of glass or faux, draws its lines at the lead's or the leading's width.
    m.style = replace(m.style, pattern=m.handling.make in (GLASS, FAUX_GLASS), mirror=m.handling.make == PUNCH)
    # A page that leaves its background blank keeps its subject, cut out to its edge; where it can't, it is made as
    # is, the same page, and says why (``GeneratedPage.notice``).
    kept_made = None
    if m.handling.background == LEAVE_BLANK:
        m.stages.start("detect")
        kept_made = _kept_subject(m.image_bgr, page, drawn_by_ink, m.handling.strokes)
        notice = kept_made.value[1]
        if kept_made.value[0] is None:
            kept_made = None
            m.handling = replace(m.handling, background=AS_IS)
    # In a look, a subject kept in color: cut out as Leave blank cuts it; where it can't be, the page is in the look
    # throughout, and says why.
    in_color_made = None
    if m.handling.subject_in_color and m.handling.look != looks.COLORS:
        if kept_made is not None:
            in_color_made = kept_made
        else:
            m.stages.start("detect")
            in_color_made = _kept_subject(m.image_bgr, page, drawn_by_ink, m.handling.strokes)
            if in_color_made.value[0] is None:
                if notice is None:
                    notice = IN_COLOR + in_color_made.value[1]
                in_color_made = None

    # A picture drawn from its colors spends more detail on its subject and its faces, and keeps their colors apart as
    # the screen shows them (see ``quantize``). Line art's are drawn by its own ink.
    found_made = None
    if not drawn_by_ink and (m.handling.detail or kept_made is not None):
        if kept_made is None:
            m.stages.start("detect")
        found_made = _found(m.image_bgr, page, m.handling.detail, kept_made)
    levels = _Detail(None, None, None, None, None, None)  # line art's detail is drawn by its own ink
    keep_made, levels_made = found_made, None  # the palette keeps the faces' and subject's colors, as strokes move them
    if not drawn_by_ink:
        levels_made = DETAIL_LEVELS.run(_cache, m.image_bgr, found_made, page, settings=m.settings())
        levels = levels_made.value
        if any(stroke.kind not in brush.CUT_KINDS for stroke in m.handling.strokes):
            keep_made = levels_made
    return _Seen(page, line_art, ink_lines, ink_made, halo_px, kept_made, in_color_made, notice, found_made, levels,
                 levels_made, keep_made)


def _colors(m: _Making, seen: _Seen) -> tuple[Result, Result]:
    """The quantize stage of ``m``'s page: the picture in its look, which its colors and regions are made of (what is
    in it was found on it as it is), and its palette (see ``_palette``)."""
    picture_made = _in_look(m.image_bgr, seen.page, m.handling, seen.in_color_made)
    m.begin("quantize")
    mix_rule, fixed = m.handling.mix_rule(), m.handling.fixed_colors()

    def quantized_with(paints: tuple, mix: MixRule | None) -> Result:
        return QUANTIZE.run(
            _cache, m.image_bgr, picture_made, seen.ink_made, seen.keep_made, seen.found_made, seen.kept_made,
            settings=m.settings(), halo_px=seen.halo_px, paints=tuple(rgb for _name, rgb in paints), mix=mix,
            fixed=tuple(rgb for _name, rgb in fixed),
        )

    plain_made = None  # the colors found without the paints, for the background of a subject kept in them
    if seen.in_color is not None and m.handling.paints and seen.kept is None and seen.ink_made is None:
        plain_made = quantized_with((), None)
    palette_made = PALETTE.run(
        _cache, m.image_bgr, quantized_with(m.handling.paints, mix_rule), plain_made, seen.in_color_made,
        settings=m.settings(), mixed=mix_rule is not None,
    )
    m.report("quantize")
    return picture_made, palette_made


@dataclass
class _Cut:
    """The regions ``_cut`` made of a page, after the painter's edits, with their palette and what is printed."""

    made: _PageRegions  # as the regions stage made them, before the edits
    regions_made: Result
    region_id_map: np.ndarray
    region_color: np.ndarray
    palette_bgr: np.ndarray
    palette_mixes: list
    edit_outcomes: tuple[EditOutcome, ...]
    edit_footprints: tuple[Footprint | None, ...]
    clearable: np.ndarray | None
    found_text: list
    min_area_px: int
    min_width_px: float
    thin_px: float


def _cut(m: _Making, seen: _Seen, picture_made: Result, palette_made: Result) -> _Cut:
    """The text, regions and edits stages of ``m``'s page."""
    w, h = seen.page.value.shape[1::-1]
    m.check_cancelled()
    paper = m.style.paper_format
    min_area_px, min_width_px = _paintable_limits(m.params, (w, h), paper)
    thin_px = print_scale((w, h), paper).mm_to_px(m.handling.thin_ink_mm)
    text_made = None
    if m.handling.text:
        m.stages.start("text")
        text_made = _text_on_page(m.image_bgr, seen.page, m.handling.text_max_height_mm, seen.kept_made)
    m.begin("regions")
    # The regions are made of the picture in its look, its palette, the ink, the detail, the faces, the text and the
    # subject kept, at the page's paintable sizes on its paper, and of nothing the page's style says but the paper:
    # kept, a change to the lines or the numbers draws the page again from here. The edits are made on the regions
    # after this stage, so an edit draws the page again from the regions kept.
    regions_made = REGIONS.run(
        _cache, m.image_bgr, picture_made, palette_made, seen.ink_made, seen.levels_made, seen.found_made, text_made,
        seen.kept_made, settings=m.settings(), check_cancelled=m.check_cancelled, halo_px=seen.halo_px, paper=paper,
        min_area_px=min_area_px, min_width_px=min_width_px, thin_px=thin_px,
    )
    _labels, palette_bgr, palette_mixes = palette_made.value
    if m.handling.edges == STRAIGHT:
        # The regions made, each boundary straightened and the brush's rule held again. The edits are made on the
        # facets, so a recolor or a merge is a facet's, and a split the painter's own line.
        m.begin("straighten")
        regions_made = STRAIGHTEN.run(
            _cache, m.image_bgr, regions_made, seen.levels_made, tolerance_px=print_scale((w, h), paper).mm_to_px(
                m.handling.straightness_mm), min_width_px=min_width_px, min_area_px=min_area_px,
            colors=len(palette_bgr),
        )
    if m.handling.make == GLASS:
        # The regions made, every piece that can't be cut from a sheet cut in two. The edits are made on the pieces, so a
        # painter's edit is respected, whatever it makes of a piece.
        m.begin("cuttable")
        scale = print_scale((w, h), paper)
        regions_made = CUTTABLE.run(
            _cache, m.image_bgr, regions_made, check_cancelled=m.check_cancelled,
            rules=glass.rules_for(min_area_px, scale.mm_to_px(1.0), m.handling.deepest_curve),
        )
    made = regions_made.value
    region_id_map, region_color = made.region_id_map, made.region_color
    edit_outcomes, edit_footprints = (), ()
    if m.handling.edits:
        m.begin("edits")
        edited, added_mixes, changed_mixes = EDITS.run(
            _cache, m.image_bgr, regions_made, palette_made, picture_made, settings=m.settings(),
            min_area_px=min_area_px, min_width_px=min_width_px,
        ).value
        region_id_map, region_color, palette_bgr = edited.region_id_map, edited.region_color, edited.palette_bgr
        edit_outcomes, edit_footprints = edited.outcomes, edited.footprints
        if palette_mixes:
            palette_mixes = list(palette_mixes) + added_mixes
            for index, lines in changed_mixes.items():
                palette_mixes[index] = lines
            # A color the edits made a paint, or a mix, where the legend has the other: in the legend's order again.
            region_color, palette_bgr, palette_mixes = _mixes_last(region_color, palette_bgr, palette_mixes)
    clearable = None
    if seen.ink_made is not None:
        # A number may clear hatching, but no line: not half of one between two areas, nor the ink left where two
        # regions meet under the strokes, a line's width of it; and never the letters.
        clearable = _clearable(region_id_map, made.ink_unlettered, made.letters, thin_px, m.style, (w, h))
    m.report("regions")
    return _Cut(made, regions_made, region_id_map, region_color, palette_bgr, palette_mixes, edit_outcomes,
                edit_footprints, clearable, [] if text_made is None else text_made.value, min_area_px, min_width_px,
                thin_px)


def _clearable(region_id_map: np.ndarray, ink_lines: np.ndarray, letters, thin_px: float, style: PageStyle,
               size: tuple[int, int]) -> np.ndarray:
    """The ink a number may clear on line art: hatching, not a line (see ``detail_ink``), and never the letters."""
    clearable = detail_ink(region_id_map, ink_lines, thin_px / 2, style.line_width_px(size))
    return clearable & ~letters.area if letters is not None else clearable


@dataclass
class _Drawn:
    """The page ``_drawn`` drew: its regions numbered, the rendering, and its legend."""

    region_id_map: np.ndarray  # as drawn: on line art, with the regions that found no room for a number merged
    regions: list[Region]
    used_color_indices: list[int]
    remap: dict[int, int]
    printing: dict  # what is printed with the regions, as it was given to the rendering
    printed_ink: np.ndarray  # less the hatching cleared behind numbers
    clearable: np.ndarray | None
    sketch: list
    rendered: RenderedPage
    legend: Image.Image
    names: list
    used_mixes: list


def _glass_codes(pieces: bool, colors: int) -> LegendFacts | None:
    """What the legend of a page of glass (``pieces``) has in place of its numbers: each swatch's glass letter; nothing on
    any other page."""
    if not pieces:
        return None
    return LegendFacts("", None, tuple(glass.color_code(index) for index in range(colors)))


def _lead(style: PageStyle, size: tuple[int, int], strokes) -> np.ndarray | None:
    """The finished lead of a pattern of pieces (see ``Painting.lead``): its lines drawn ``style.lead_mm`` wide; None on
    any other page."""
    return ink_coverage(size, strokes, style.lead_width_px(size)) if style.pattern and strokes else None


def _numbered(region_id_map: np.ndarray, region_color: np.ndarray, printed: np.ndarray | None, pieces: bool = False
              ) -> tuple[list[Region], list[int], dict[int, int]]:
    """The regions of ``region_id_map`` (see ``extract_regions``), their colors renumbered from 0 as they are used. With
    ``pieces``, pieces of glass: each numbered by its place on the page, its glass color's letter beside it."""
    regions = extract_regions(region_id_map, region_color, printed=printed)
    # Quantizing to more colors than the image actually has can leave some
    # k-means clusters with no (or a merged-away) region. Drop those from the
    # legend and renumber the rest contiguously so "1..N" always matches what
    # is actually drawn on the page.
    used_color_indices = sorted({r.color_index for r in regions})
    remap = {old: new for new, old in enumerate(used_color_indices)}
    for region in regions:
        region.color_index = remap[region.color_index]
    if pieces:
        order = glass.piece_order(region_id_map)
        for region in regions:
            region.text = f"{order[region.region_id]}{glass.color_code(region.color_index)}"
    return regions, used_color_indices, remap


def _drawn(m: _Making, seen: _Seen, cut: _Cut) -> _Drawn:
    """The contours and render stages of ``m``'s page: its regions numbered, the background's sketch, the page drawn
    (again for regions merged on line art), and its legend."""
    w, h = seen.page.value.shape[1::-1]
    made, line_art = cut.made, seen.ink_made is not None
    printed_ink, letters, region_id_map, clearable = made.printed_ink, made.letters, cut.region_id_map, cut.clearable
    printed = printed_ink if line_art or printed_ink.any() else None
    m.begin("contours")
    pieces = m.handling.make == GLASS
    regions, used_color_indices, remap = _numbered(region_id_map, cut.region_color, printed, pieces)
    sketch = []
    if made.background is not None:
        sketch = SKETCH.run(_cache, m.image_bgr, cut.regions_made, smoothing_px=m.style.smoothing_px((w, h))).value
    m.report("contours")

    m.begin("render")
    printing = dict(ink=printed_ink, ink_gray=made.ink_gray, lettering=letters, min_side_area_px=cut.min_area_px,
                    sketch=sketch)
    rendered = render_page(
        (w, h), regions, region_id_map, m.style, clearable=clearable, check_cancelled=m.check_cancelled, **printing
    )
    for _ in range(_MERGE_ROUNDS if line_art else 0):
        # On line art, a region whose number found no room anywhere joins the area beside it, and the page is drawn
        # again -- until every number has room, no region moves, or _MERGE_ROUNDS are done. Every other picture is
        # drawn once. The numbers on a pinched region's other sides move nothing: they go where room is left.
        cramped = sorted({label.region_id for label in rendered.labels if label.cramped and not label.side})
        merged = (merge_cramped(region_id_map, cut.region_color, printed_ink, cramped, cut.min_width_px) if cramped
                  else None)
        if merged is None:
            break
        region_id_map = merged
        clearable = _clearable(region_id_map, printed_ink, letters, cut.thin_px, m.style, (w, h))
        regions, used_color_indices, remap = _numbered(region_id_map, cut.region_color, printed, pieces)
        rendered = render_page(
            (w, h), regions, region_id_map, m.style, clearable=clearable, check_cancelled=m.check_cancelled, **printing
        )
    if rendered.printed_ink is not None:
        printed_ink = rendered.printed_ink  # less the hatching cleared behind numbers
    used_palette_bgr = cut.palette_bgr[used_color_indices]
    names = legend_names([(int(b[2]), int(b[1]), int(b[0])) for b in used_palette_bgr], m.handling.named_colors())
    used_mixes = [cut.palette_mixes[i] for i in used_color_indices] if cut.palette_mixes else []
    legend = render_legend(
        used_palette_bgr, width=w, px_per_mm=print_scale((w, h), m.style.paper_format).px_per_mm,
        detail=m.style.legend_detail, names=names, mixes=used_mixes or None,
        facts=_glass_codes(pieces, len(used_color_indices)),
    )
    m.report("render")
    return _Drawn(region_id_map, regions, used_color_indices, remap, printing, printed_ink, clearable, sketch, rendered,
                  legend, names, used_mixes)


def _assembled(m: _Making, asked: Handling, seen: _Seen, cut: _Cut, drawn: _Drawn,
               collect_analysis: bool) -> GeneratedPage:
    """``m``'s page as ``generate`` gives it: what it paints, what it is made of (``PageModel``), its notice, and with
    ``collect_analysis``, what the benchmark measures. ``asked`` is the handling it was asked for."""
    resized = seen.page.value
    h, w = resized.shape[:2]
    rendered, used, palette_bgr = drawn.rendered, drawn.used_color_indices, cut.palette_bgr
    # Legend colors first, so a color index means the same color in region_color as in the renumbered regions.
    order = used + [i for i in range(len(palette_bgr)) if i not in drawn.remap]
    new_index = np.empty(len(order), dtype=np.int32)
    new_index[order] = np.arange(len(order), dtype=np.int32)
    painting = Painting(
        region_id_map=drawn.region_id_map,
        region_color=new_index[cut.region_color],
        palette_rgb=[(int(b[2]), int(b[1]), int(b[0])) for b in palette_bgr[order]],
        ink=rendered.picture_ink,
        ink_gray=rendered.drawing.ink_gray,
        lead=_lead(m.style, (w, h), rendered.strokes),
    )
    palette_rgb = painting.palette_rgb[: len(used)]
    in_faces, in_subject, _both = (None, np.zeros((h, w), dtype=bool), None) if seen.found_made is None else \
        seen.found_made.value
    letters, ink_gray = cut.made.letters, cut.made.ink_gray

    analysis = None
    if collect_analysis:
        analysis = PageAnalysis(
            region_id_map=drawn.region_id_map,
            region_color=painting.region_color,
            palette_bgr=palette_bgr[order],  # a copy: palette_bgr belongs to the stage cache
            legend_size=len(used),
            min_region_area_px=cut.min_area_px,
            detail=seen.levels.detail if seen.levels.detail is not None else np.zeros((h, w), dtype=bool),
            subject=in_subject,
            min_paintable_width_px=cut.min_width_px,
            regions=drawn.regions,
            labels=rendered.labels,
            outlines=np.asarray(rendered.outlines),
            strokes=rendered.strokes,
            leaders=np.asarray(rendered.leaders),
            line_art=seen.line_art,
            ink_lines=seen.ink_lines.copy(),  # a copy: the mask belongs to the stage cache
            printed_ink=drawn.printed_ink,
            ink_gray=ink_gray,
            faces=detect_faces(m.image_bgr, resized),
            text=cut.found_text,
            lettering_area=letters.area if letters is not None else np.zeros((h, w), dtype=bool),
            lettering=PAPER - letters.ink if letters is not None else np.full((h, w), PAPER, dtype=np.uint8),
        )

    mixes = cut.palette_mixes
    model = PageModel(
        params=m.params, style=m.style, handling=asked, region_id_map=drawn.region_id_map,
        region_color=painting.region_color, palette_bgr=palette_bgr[order], palette_rgb=painting.palette_rgb,
        legend_size=len(used), printed_ink=drawn.printing["ink"], clearable=drawn.clearable, ink_gray=ink_gray,
        strokes=rendered.strokes, labels=rendered.labels, line_art=seen.line_art, ink_lines=seen.ink_lines,
        drawn_from_colors=seen.ink_made is None, mixes=[mixes[i] for i in order] if mixes else [],
        detail_areas=seen.levels.areas, detail_base=seen.levels.base, smoothing_areas=seen.levels.smoothing,
        edit_outcomes=cut.edit_outcomes, edit_footprints=cut.edit_footprints, sketch=drawn.sketch,
        left_blank=seen.kept is not None, in_color=seen.in_color is not None, straight=m.handling.edges == STRAIGHT,
        piece_text={r.region_id: r.text for r in drawn.regions if r.text},
    )
    m.stages.end()
    notice, fixed = seen.notice, m.handling.fixed_colors()
    if notice is None and fixed and not {tuple(rgb) for _name, rgb in fixed} <= {tuple(c) for c in palette_rgb}:
        notice = ALWAYS_UNUSED
    return GeneratedPage(
        page=rendered.image,
        legend=drawn.legend,
        palette_rgb=palette_rgb,
        color_names=drawn.names,
        mixes=drawn.used_mixes,
        notice=notice,
        num_colors_used=len(used),
        num_regions=len(drawn.regions),
        analysis=analysis,
        drawing=rendered.drawing,
        painting=painting,
        model=model,
        lines=rendered.lines,
    )


def _make_page(
    image_bgr: np.ndarray,
    params: DifficultyParams,
    long_edge: int,
    progress_callback: Callable[[int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    collect_analysis: bool = False,
    style: PageStyle = PageStyle(),
    handling: Handling = Handling(),
    stage_callback: Callable[[StageEvent], None] | None = None,
) -> GeneratedPage:
    """The page at ``long_edge``, made there: ``generate`` but for drawing a larger page from a smaller. Its stages, in
    order: the picture found on (``_seen``), its colors (``_colors``), its regions (``_cut``), drawn (``_drawn``)."""
    looks.check(handling.look, handling.look_colors)
    # A look's colors step along a ramp, kept a margin apart that keeps a gradient from banding (see ``looks``).
    margin = looks.margin_de00(handling.look, params.palette_margin_de00, params.look_margin_de00)
    if margin != params.palette_margin_de00:
        params = replace(params, palette_margin_de00=margin)
    m = _Making(image_bgr, params, handling, style, long_edge, _Stages(stage_callback), progress_callback,
                should_cancel)
    seen = _seen(m)
    picture_made, palette_made = _colors(m, seen)
    cut = _cut(m, seen, picture_made, palette_made)
    return _assembled(m, handling, seen, cut, _drawn(m, seen, cut), collect_analysis)
