"""Render the final coloring page: lines + numbers on a white canvas."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tessellatum.core.boundaries import SMOOTHING_MM, smoothing_length_px, trace_boundaries
from tessellatum.core.labels import (
    CROWDED_MIN_LABEL_PT,
    CROWDED_SIZE_RATIO,
    LEADER_REACH_MM,
    SPLIT_NECK_MM,
    TEXT_GAP_MM,
    Label,
    LabelSpacing,
    baseline_bbox,
    cleared,
    font,
    min_font_size,
    outline_bbox,
    place_labels,
    text_bbox,
)
from tessellatum.core.legend import DEFAULT_LEGEND_DETAIL
from tessellatum.core.print_size import (
    CUSTOM,
    MIN_LABEL_SIZE_PT,
    MIN_REGION_AREA_MM2,
    OUTLINE_WIDTH_MM,
    PAPERS,
    PaperFormat,
    PrintScale,
    custom_paper,
    print_scale,
)
from tessellatum.core.regions import Region
from tessellatum.core.text import Lettering

# A custom sheet's size to start from: the usual kit canvas's, 40 x 50 cm.
CUSTOM_WIDTH_MM = 400.0
CUSTOM_HEIGHT_MM = 500.0

# The page's ink, as a tone on white paper: 0 is black, 255 is invisible.
# Gray rather than black, so that a line disappears under the paint that is
# meant to cover it, and so that a number reads as part of the page's
# apparatus rather than as writing in the picture (QUALITY_BENCHMARKS.md).
# The user's pick (2026-11-23): the lines and the numbers inside their regions at L* 34, one gray,
# a number told from a line by its shape; the numbers written outside their regions, the leaders pointing them in and
# their dots at L* 70, a gray of their own, so that a number with a leader is told at a glance from one inside its
# region. Through 1.0.13 the numbers inside their regions were a step lighter than the lines: 38, 54 and 70.
LINE_GRAY = 0x50
LABEL_GRAY = 0x50
LEADER_GRAY = 0xAB
# A page that leaves its background blank sketches the background's regions in their lines, this share of the way from
# paper to the lines' gray: 202 with the medium tone, lighter than the leaders, so the sketch reads as a hint of where
# the subject stands, not as regions to paint (see ``PageStyle.sketch_gray``).
SKETCH_SHARE = 0.3

# The tones the app offers for the page's ink, (line gray, number gray, leader gray), lightest first. Medium is the
# grays above; Light and Dark are 15 L* lighter and darker, all three alike: 49 / 49 / 85 and 19 / 19 / 55.
TONES = {
    "Light": (0x74, 0x74, 0xD4),
    "Medium": (LINE_GRAY, LABEL_GRAY, LEADER_GRAY),
    "Dark": (0x2E, 0x2E, 0x84),
}
DEFAULT_TONE = "Medium"
# The ink's three grays, as ``PageStyle`` names them, in the order of a tone in ``TONES``.
TONE_FIELDS = ("line_gray", "label_gray", "leader_gray")
# The line widths the app offers, in mm on paper, and its step. 0.2 to 0.5 mm read well on the benchmark's pages; the
# app reaches past both, for a hairline or a bold page.
LINE_WIDTH_MM_RANGE = (0.1, 1.0)
LINE_WIDTH_MM_STEP = 0.05

# A line is never drawn thinner than this, whatever the paper asks for. A
# preview is made at as few as 1100 px, about 50 dpi on A2, where 0.2 mm is
# less than half a pixel and the line would come out too faint to follow.
MIN_LINE_WIDTH_PX = 1.0
# How wide the lines of a pattern of pieces print by default: lead came is about 1.6 mm on a pattern, copper foil 0.8.
PATTERN_LINE_MM = 1.6
# How wide the lead of a finished panel is, drawn over the colors of the color guide: lead came 4 mm (3/16 in) is common.
LEAD_MM = 4.0
# The gray the finished lead is drawn in: lead is a dark gray, not black.
LEAD_GRAY = 50

# The line layer is drawn on a grid this many times finer than the page and
# averaged back down. That is what anti-aliases it, and what lets a line be a
# fraction of a pixel wide; 4 is as fine as it can be without the page of an
# export costing hundreds of megabytes to draw.
_SUPERSAMPLE = 4
# Lines are smoothed off the pixel cracks they are traced from (see
# ``boundaries.smooth_boundaries``), by as little as a fraction of a pixel, so they
# are rasterized at 1/16 of a grid pixel: rounding them onto a coarser grid would
# put the staircase back. It is the precision the benchmark harness rasterizes with too.
_SUBPIXEL_BITS = 4

PAPER = 255  # the line layer where no ink falls at all

# A number written outside its region points into it with a leader: a line
# this wide on paper, in the leaders' gray, ending in a dot this many leader
# widths across (see ``labels``). Half the default line, so that a leader
# doesn't read as a boundary (D-002).
LEADER_WIDTH_MM = 0.1
LEADER_DOT_RATIO = 3.0


def lightness(gray: float) -> float:
    """The CIE L* of an sRGB ``gray`` (0 black, 255 white): 0 to 100, in equal steps to the eye."""
    value = gray / PAPER
    linear = value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
    f = linear ** (1 / 3) if linear > 216 / 24389 else (24389 / 27 * linear + 16) / 116
    return 116 * f - 16


@dataclass(frozen=True)
class PageStyle:
    """The page's ink: how its lines and numbers print.

    ``line_width_mm`` is a physical width, converted for each page by the
    print model, so a preview and an export of one image print the same line;
    ``leader_width_mm`` likewise for the leaders, which are never drawn
    thinner than ``min_line_width_px`` either. The grays are tones on white
    paper, 0 black and 255 invisible: ``line_gray`` the lines',
    ``label_gray`` the numbers' inside their regions, and ``leader_gray`` the
    leaders', their dots' and the numbers' they point from.
    ``line_smoothing_mm`` is how far along a line its pixel staircase is
    smoothed (see ``boundaries.smoothing_length_px``). ``min_label_pt`` is
    the smallest a number prints, ``leader_reach_mm`` how far from its region
    a number with a leader may go, ``text_gap_mm`` how far a number keeps
    from a line of text found, and ``split_neck_mm`` how narrow a region's
    paper may get between its lines before each side of it gets its number
    (see ``labels``). All are on paper: the sheet named ``paper``, one of
    ``print_size.PAPERS``, which the page is made for (see ``scale``), or
    ``print_size.CUSTOM``, a sheet ``custom_width_mm`` by ``custom_height_mm``
    (either way round; kept while another paper is chosen, for when Custom is
    chosen again).
    ``legend_detail`` is what the legend writes beside each swatch (see
    ``legend.swatch_texts``).

    The numbers' placement decides which of line art's regions have room for
    one, and a region with none joins the area beside it (see
    ``pipeline.generate``), so on line art the number settings can change the
    regions too.
    """

    line_width_mm: float = OUTLINE_WIDTH_MM
    # A pattern of pieces (a page made as stained glass, or faux): its lines are ``pattern_line_mm`` wide, the width of the
    # lead or the leading, in place of ``line_width_mm``. Set by the pipeline from what the page is made as.
    pattern_line_mm: float = PATTERN_LINE_MM
    pattern: bool = False
    lead_mm: float = LEAD_MM  # the finished lead, drawn over the color guide of a pattern (see ``painting.completed``)
    # A page for punch needle is worked from the back: what prints is its mirror image (see ``mirrored``), never what
    # is drawn on screen or the color guide, which are the front. Set by the pipeline from what the page is made as.
    mirror: bool = False
    min_line_width_px: float = MIN_LINE_WIDTH_PX
    line_gray: int = LINE_GRAY
    label_gray: int = LABEL_GRAY
    leader_gray: int = LEADER_GRAY
    leader_width_mm: float = LEADER_WIDTH_MM
    leader_dot_ratio: float = LEADER_DOT_RATIO
    line_smoothing_mm: float = SMOOTHING_MM
    min_label_pt: float = MIN_LABEL_SIZE_PT
    leader_reach_mm: float = LEADER_REACH_MM
    text_gap_mm: float = TEXT_GAP_MM
    split_neck_mm: float | None = SPLIT_NECK_MM  # None numbers every region once, as before 1.0.6
    paper: str = "A4"
    legend_detail: str = DEFAULT_LEGEND_DETAIL  # what the legend writes beside each swatch (``legend.LEGEND_DETAILS``)
    custom_width_mm: float = CUSTOM_WIDTH_MM
    custom_height_mm: float = CUSTOM_HEIGHT_MM

    @property
    def paper_format(self) -> PaperFormat:
        """The sheet the page is made for (see ``print_size.PAPERS`` and ``print_size.custom_paper``)."""
        if self.paper == CUSTOM:
            return custom_paper(self.custom_width_mm, self.custom_height_mm)
        return PAPERS[self.paper]

    def scale(self, size: tuple[int, int]) -> PrintScale:
        """How a page of ``size`` (width, height) pixels maps onto its sheet (see ``print_size.print_scale``)."""
        return print_scale(size, self.paper_format)

    def sketch_gray(self) -> int:
        """The gray a blank background's sketch prints in: ``SKETCH_SHARE`` of the way from paper to the lines' gray."""
        return int(round(PAPER - SKETCH_SHARE * (PAPER - self.line_gray)))

    @property
    def line_mm(self) -> float:
        """How wide the lines print on paper: the pattern's width on a pattern of pieces, else the page's."""
        return self.pattern_line_mm if self.pattern else self.line_width_mm

    def lead_width_px(self, size: tuple[int, int]) -> float:
        """How wide the finished lead is on a page of ``size`` (width, height) pixels."""
        return max(self.min_line_width_px, self.scale(size).mm_to_px(self.lead_mm))

    def line_width_px(self, size: tuple[int, int]) -> float:
        """How wide a line is on a page of ``size`` (width, height) pixels."""
        return max(self.min_line_width_px, self.scale(size).mm_to_px(self.line_mm))

    def leader_width_px(self, size: tuple[int, int]) -> float:
        """How wide a leader is on a page of ``size`` (width, height) pixels."""
        return max(self.min_line_width_px, self.scale(size).mm_to_px(self.leader_width_mm))

    def label_fill(self, label: Label) -> int:
        """The gray ``label`` prints in: the leaders' if it has one, else the numbers'."""
        return self.leader_gray if label.leader is not None else self.label_gray

    def smoothing_px(self, size: tuple[int, int]) -> float:
        """How far a line is smoothed along its length on a page of ``size`` (``boundaries.smoothing_length_px``)."""
        return smoothing_length_px(size, self.line_smoothing_mm, self.paper_format)

    @classmethod
    def from_settings(
        cls, line_width_mm: float = OUTLINE_WIDTH_MM, tone: str = DEFAULT_TONE, **more: float
    ) -> PageStyle:
        """The style for a line width in mm and one of ``TONES``, as the app offers them, and other fields by name: grays
        given in ``more`` take the place of the tone's."""
        fields = dict(zip(TONE_FIELDS, TONES[tone]))
        fields.update(more)
        return cls(line_width_mm=line_width_mm, **fields)


@dataclass
class PageDrawing:
    """What a page is drawn from, for drawing it again off the pixel grid (see ``export.save_pdf``).

    In the page's pixels, ``size`` (width, height) of them, with pixel centers
    at integer coordinates, as ``render_page`` draws it, in this order: the
    sketch of a blank background, ``sketch``, as wide as the lines, in ``style.sketch_gray()``; the
    lines, in ``style.line_gray``; the letters of the lines of text, the rings
    of ``lettering`` filled by the even-odd rule, solid in ``ink_gray``,
    darkening what is under them; the printed ink, solid in ``ink_gray`` over
    what is under it; the leaders, ``style.leader_width_mm`` wide, in
    ``style.leader_gray``, darkening what is under them; and the numbers, each
    in the gray ``style.label_fill`` gives it, at the size and the place
    ``number_origin`` gives. ``ink`` and ``lettering`` are None where the
    page has none.
    """

    size: tuple[int, int]
    style: PageStyle
    strokes: list[np.ndarray]
    labels: list[Label]
    ink: np.ndarray | None
    ink_gray: int
    lettering: list[np.ndarray] | None
    sketch: list[np.ndarray] = field(default_factory=list)


def mirrored(drawing: PageDrawing) -> PageDrawing:
    """``drawing`` as its mirror image, left for right, as a pattern worked from the back is printed: its lines, ink, letters,
    leaders and numbers' places are flipped, but a number's own text is not: it still reads left to right."""
    width = drawing.size[0]

    def flip(path: np.ndarray) -> np.ndarray:
        out = np.array(path, dtype=np.float64)
        out[:, 0] = (width - 1) - out[:, 0]  # pixel centers at integer coordinates
        return out

    def label(found: Label) -> Label:
        left, top, right, bottom = found.box
        leader = None if found.leader is None else tuple((float(width - 1 - x), float(y)) for x, y in found.leader)
        return replace(found, box=(width - right, top, width - left, bottom), leader=leader)

    return replace(
        drawing, strokes=[flip(s) for s in drawing.strokes], labels=[label(found) for found in drawing.labels],
        ink=None if drawing.ink is None else np.ascontiguousarray(drawing.ink[:, ::-1]),
        lettering=None if drawing.lettering is None else [flip(r) for r in drawing.lettering],
        sketch=[flip(s) for s in drawing.sketch],
    )


@dataclass
class RenderedPage:
    image: Image.Image  # RGB: outlines + numbers
    outlines: Image.Image  # "L": the ink the lines and the printed ink put on the page, 0 = solid, 255 = bare paper
    labels: list[Label]  # every number on the page, in drawing order
    strokes: list[np.ndarray]  # every line drawn, in drawing order: Nx2 float64 (x, y); a closed one returns to its first point
    leaders: Image.Image  # "L": the ink the numbers' leader lines put on the page, as in ``outlines``
    # HxW bool: the ink as printed, less the detail ink cleared behind numbers written on hatching; None without.
    printed_ink: np.ndarray | None = None
    drawing: PageDrawing | None = None  # what the page was drawn from
    # HxW uint8: the ink the page prints of the picture itself, 0 = bare paper, 255 = solid, in the drawing's
    # ``ink_gray``: the printed ink solid, and the letters in the lines of text in their own tones; none of the lines,
    # the numbers or their leaders: what still shows on the page painted in (see ``painting``).
    picture_ink: np.ndarray | None = None
    # "L": the page without its numbers and their leaders: its lines, letters and printed ink (the lines version, see
    # ``painting``).
    lines: Image.Image | None = None
    # What drawing the page again with other numbers takes from this one rather than drawing it again (see
    # ``render_page``'s ``reuse``): the ink of the lines alone, as ``ink_coverage`` gives it, and each leader's, by its
    # two points: the page's pixel its window starts at, and the ink in it.
    line_ink: np.ndarray | None = field(default=None, repr=False)
    leader_ink: dict[tuple, tuple[int, int, np.ndarray]] | None = field(default=None, repr=False)


def render_page(
    size: tuple[int, int],
    regions: list[Region],
    region_id_map: np.ndarray,
    style: PageStyle = PageStyle(),
    ink: np.ndarray | None = None,
    ink_gray: int = 0,
    clearable: np.ndarray | None = None,
    lettering: Lettering | None = None,
    check_cancelled: Callable[[], None] | None = None,
    strokes: list[np.ndarray] | None = None,
    labels: list[Label] | None = None,
    reuse: RenderedPage | None = None,
    min_side_area_px: float | None = None,
    vector: bool = False,
    sketch: list[np.ndarray] | None = None,
) -> RenderedPage:
    """Draw the boundaries of ``region_id_map`` + numbers for ``regions`` onto a white ``size`` canvas.

    Every boundary between two regions is drawn once, as the line its two
    regions share (see ``boundaries.trace_boundaries``), rather than as part
    of an outline around each of them. Every region in ``regions`` gets its
    number, printed at least as large as the paper needs and where no line
    runs through it (see ``labels.place_labels``). ``style`` says how wide the
    lines print and how dark they and the numbers are.

    ``ink`` (HxW bool) is line art's own ink, or the detail marks in a
    photograph's or a painting's faces (see ``marks``), printed solid in
    ``ink_gray``, their own tone (see ``ink.ink_gray``): part of the drawing,
    not something to paint. It is the line wherever it runs, so no line is drawn
    along it, and no number goes on it. ``clearable`` is the part of it a
    region's paint goes over whole, hatching (see ``regions.detail_ink``): a
    number with no room near its region but on that ink is written in the
    region with the ink under it, and a line's width round it, left unprinted
    (see ``labels.place_labels``).

    ``lettering`` is the letters in the lines of text found (see
    ``text.lettering``): inside the lines' boxes, ``lettering.area``, the page
    prints them in ``ink_gray``, as much as ``lettering.ink`` says -- the
    letters' own tones round their outline -- and the lines running through,
    in place of the printed ink lying in a region -- a scan's own ink would
    print its letters twice. The letters' ground is bare paper. Printed ink in no region, line art's bold ink and the
    seam down a line two regions share, keeps them apart, and still prints
    solid. No number goes in the lines' boxes, nor within
    ``style.text_gap_mm`` of them (see ``labels.place_labels``). The pixels
    the letters cover at least half of are in ``ink`` as well, which ends the
    lines crossing them and keeps label points off them. The page's drawing
    has the letters' outline, ``lettering.outline``.

    ``check_cancelled``, if given, is called as the numbers are placed, and
    stops the page by raising (see ``labels.place_labels``).

    A region pinched so thin that it reads as two regions gets its number on
    each side (see ``labels.find_sides``): where its paper narrows to less than
    ``style.split_neck_mm``, between sides of at least ``min_side_area_px``
    each, the smallest region the page keeps -- by default the brush's own
    footprint (``print_size.MIN_REGION_AREA_MM2``).

    With ``vector``, the numbers are placed for the page's drawing (see
    ``PageDrawing``), to be drawn again as vectors -- the PDF: at any fraction
    of a pixel, and as small as ``style.min_label_pt`` asks however few
    pixels that is here (see ``labels.min_font_size``). The page's own image
    draws them at those sizes too. Otherwise they are placed for this page's
    pixels, in whole pixels and never under ``labels.MIN_FONT_SIZE``.

    ``strokes`` and ``labels``, if given, are the lines and the numbers to draw, in this page's pixels, instead of
    tracing the lines from ``region_id_map`` and placing the numbers: a page drawn again at another size than it was
    made at draws its own (see ``pipeline.draw_page``). ``reuse`` is this page rendered before from those very
    ``strokes`` -- the same list -- at this size and in this ``style``, with other numbers: the ink of its lines, and of
    every leader the two pages share, is taken from it rather than drawn again.

    ``sketch`` is the lines of a background left blank (see ``pipeline.LEAVE_BLANK``), drawn as wide as the page's
    lines in ``style.sketch_gray()``, under them: nothing a number sees.

    Returns the page, plus what it was built from: the ink the lines and the
    printed ink put on it, the geometry each line was drawn from, where each
    number went, the ink of the leader lines that point a number written
    outside its region into it, the ink printed, and the ink the page prints of
    the picture itself, without the lines and numbers.
    """
    if reuse is not None and (
        reuse.strokes is not strokes or reuse.drawing.size != size or reuse.drawing.style != style
    ):
        raise ValueError("a page rendered before is reused only for the same strokes, size and style")
    inked = ink is not None and bool(ink.any())
    if strokes is None:
        # A pattern's line is the glazier's cut: it runs unbroken under the marks the page prints in a face, which a
        # painted page lets end a line, since the ink is one.
        strokes = trace_boundaries(
            region_id_map, smoothing_px=style.smoothing_px(size), ink=ink if inked and not style.pattern else None
        )
    line_width = style.line_width_px(size)
    lines_only = reuse.line_ink if reuse is not None else ink_coverage(size, strokes, line_width)
    lettered = lettering is not None and bool(lettering.area.any())
    lettering_area = lettering.area if lettered else None

    def solid(printed: np.ndarray | None) -> np.ndarray | None:
        """The printed ink that prints solid: all of it but, inside the lines of text, what lies in a region."""
        if not inked or not lettered:
            return printed if inked else None
        return printed & ((region_id_map < 0) | ~lettering_area)

    def all_ink(printed: np.ndarray | None) -> np.ndarray:
        """The ink the page puts down: the lines, the printed ink solid, and inside the lines of text their letters."""
        coverage = lines_only
        if lettered:
            coverage = np.where(lettering_area, np.maximum(lines_only, lettering.ink), coverage)
        if inked:
            coverage = np.where(solid(printed), np.uint8(PAPER), coverage)
        return coverage

    coverage = all_ink(ink)

    # The numbers are placed keeping as clear of a leader as of one drawn as wide as the lines, or wider if it is:
    # a thinner leader frees no room, so the numbers -- and line art's regions, which merge where a number finds none
    # (see ``pipeline.generate``) -- don't depend on how thin the leaders are drawn.
    leader_width = style.leader_width_px(size)
    leader_room = max(line_width, leader_width)
    spacing = LabelSpacing(
        min_font_size=min_font_size(size, style.min_label_pt, exact=vector, paper=style.paper_format),
        label_gap_px=line_width,
        leader_width_px=leader_room,
        leader_dot_px=leader_room * style.leader_dot_ratio,
        leader_reach_px=style.scale(size).mm_to_px(style.leader_reach_mm),
        text_gap_px=style.scale(size).mm_to_px(style.text_gap_mm),
        split_neck_px=None if style.split_neck_mm is None else style.scale(size).mm_to_px(style.split_neck_mm),
        min_side_px=(
            style.scale(size).mm2_to_px(MIN_REGION_AREA_MM2) if min_side_area_px is None else min_side_area_px
        ),
        exact=vector,
        crowded_font_size=(
            min_font_size(
                size,
                max(CROWDED_MIN_LABEL_PT, CROWDED_SIZE_RATIO * style.min_label_pt),
                exact=True,
                paper=style.paper_format,
            )
            if vector and style.min_label_pt > CROWDED_MIN_LABEL_PT
            else None
        ),
    )
    # A number goes on no printed ink, and a leader runs through none, whichever region's paint goes over it.
    seen = np.where(ink, -1, region_id_map) if inked else region_id_map
    detail = np.where(clearable, region_id_map, -1).astype(np.int32) if inked and clearable is not None else None
    if labels is None:
        labels = place_labels(
            regions, seen, coverage == 0, spacing, detail, text=lettering_area if lettered else None,
            check_cancelled=check_cancelled,
        )
    if detail is not None and any(label.clears for label in labels):
        ink = ink & ~cleared(labels, detail, spacing.label_gap_px)
        coverage = all_ink(ink)
    outlines = Image.fromarray(PAPER - coverage, "L")
    leader_coverage, leader_ink = _leader_coverage(
        size, labels, leader_width, leader_width * style.leader_dot_ratio,
        reuse.leader_ink if reuse is not None else None,
    )

    paper = paper_under(lines_only, style.line_gray)
    if sketch:
        np.minimum(paper, paper_under(ink_coverage(size, sketch, line_width), style.sketch_gray()), out=paper)
    if lettered:
        letters = np.minimum(paper, paper_under(lettering.ink, ink_gray))
        paper[lettering_area] = letters[lettering_area]
    if inked:
        paper[solid(ink)] = min(int(ink_gray), PAPER)
    lines = Image.fromarray(paper.copy(), "L")  # the page so far: without its leaders and numbers
    if any(label.leader is not None for label in labels):  # most pages have none, and white paper changes nothing
        np.minimum(paper, paper_under(leader_coverage, style.leader_gray), out=paper)
    page = Image.fromarray(paper, "L").convert("RGB")
    draw = ImageDraw.Draw(page)
    for label in labels:
        fill = (style.label_fill(label),) * 3
        if label.exact:
            draw.text(number_origin(label), label.text, fill=fill, font=font(label.font_size), anchor="ls")
        else:
            bbox = text_bbox(label.text, label.font_size)
            left, top = label.box[0], label.box[1]
            draw.text((left - bbox[0], top - bbox[1]), label.text, fill=fill, font=font(label.font_size))

    picture_ink = np.where(lettering_area, lettering.ink, 0).astype(np.uint8) if lettered else np.zeros_like(lines_only)
    if inked:
        picture_ink[solid(ink)] = PAPER

    drawing = PageDrawing(
        size=size,
        style=style,
        strokes=strokes,
        labels=labels,
        ink=solid(ink) if inked else None,
        ink_gray=min(int(ink_gray), PAPER),
        lettering=list(lettering.outline) if lettered else None,
        sketch=list(sketch) if sketch else [],
    )
    return RenderedPage(
        image=page,
        outlines=outlines,
        labels=labels,
        strokes=strokes,
        leaders=Image.fromarray(PAPER - leader_coverage, "L"),
        printed_ink=ink if inked else None,
        drawing=drawing,
        picture_ink=picture_ink,
        lines=lines,
        line_ink=lines_only,
        leader_ink=leader_ink,
    )


def number_origin(label: Label) -> tuple[float, float]:
    """Where ``render_page`` puts the start of a number's baseline, in the page's pixels.

    It writes the number so that its text box (``labels.text_bbox``) lands on
    ``label.box``, in ``labels.font`` at ``label.font_size``, an em of that
    many pixels; or, a number placed in exact sizes (``Label.exact``), its
    outline in the middle of ``label.box``.
    """
    if label.exact:
        x0, y0, x1, y1 = outline_bbox(label.text, label.font_size)
        box = label.box
        return (box[0] + box[2] - x0 - x1) / 2, (box[1] + box[3] - y0 - y1) / 2
    bbox = baseline_bbox(label.text, label.font_size)
    return label.box[0] - bbox[0], label.box[1] - bbox[1]


def _leader_coverage(
    size: tuple[int, int],
    labels: list[Label],
    width_px: float,
    dot_px: float,
    known: dict[tuple, tuple[int, int, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[tuple, tuple[int, int, np.ndarray]]]:
    """The ink the leader lines put on a ``size`` page: 0 = bare paper, 255 = solid; and each leader's own, by its two
    points, for drawing the page again (see ``RenderedPage.leader_ink``).

    Each leader is a line from its number to the point in the region it
    numbers, drawn with a round pen ``width_px`` across as the page's lines are, with a dot
    ``dot_px`` across at that point (see ``_leader_ink``). A leader in
    ``known`` -- this page's leaders drawn before, at this size and with these
    pens -- is taken from there.
    """
    width, height = size
    coverage = np.zeros((height, width), dtype=np.uint8)
    drawn: dict[tuple, tuple[int, int, np.ndarray]] = {}
    dots: dict[tuple, np.ndarray] = {}
    for label in labels:
        if label.leader is None:
            continue
        ink = drawn.get(label.leader)
        if ink is None and known is not None:
            ink = known.get(label.leader)
        if ink is None:
            ink = _leader_ink(size, label.leader, width_px, dot_px, dots)
        drawn[label.leader] = ink
        x0, y0, patch = ink
        window = coverage[y0 : y0 + patch.shape[0], x0 : x0 + patch.shape[1]]
        np.maximum(window, patch, out=window)
    return coverage, drawn


def _leader_ink(
    size: tuple[int, int], leader, width_px: float, dot_px: float, dots: dict[tuple, np.ndarray]
) -> tuple[int, int, np.ndarray]:
    """One leader's ink on a ``size`` page: the page's pixel its window starts at, and the ink in the window.

    The line and the dot are each drawn in a window of their own, as small as
    their pen lets it be (see ``_window``), which leaves every pixel's ink as
    it would be drawn on the whole page: a page may have thousands of leaders.
    A dot lying where one was drawn before -- at the same place in its pixel,
    with as much page round it -- is that one's ink (``dots``), as every
    number's dot is one size.
    """
    points = np.array(leader, dtype=np.float64)
    x0, y0, x1, y1 = _window(points, max(width_px, dot_px), size)
    patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    for stroke, pen_px, drawn in ((points, width_px, None), (points[1:].repeat(2, axis=0), dot_px, dots)):
        left, top, right, bottom = _window(stroke, pen_px, size)
        local = stroke - (left, top)
        key = (right - left, bottom - top, local.tobytes())
        ink = None if drawn is None else drawn.get(key)
        if ink is None:
            ink = ink_coverage((right - left, bottom - top), [local], pen_px)
            if drawn is not None:
                drawn[key] = ink
        part = patch[top - y0 : bottom - y0, left - x0 : right - x0]
        np.maximum(part, ink, out=part)
    return x0, y0, patch


def _window(points: np.ndarray, pen_px: float, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """The part of a ``size`` page a stroke through ``points`` inks with a pen ``pen_px`` across, as (x0, y0, x1, y1):
    every pixel within half the pen of the stroke, and two more."""
    width, height = size
    reach = int(math.ceil(pen_px / 2)) + 2
    x0 = max(0, int(math.floor(points[:, 0].min())) - reach)
    y0 = max(0, int(math.floor(points[:, 1].min())) - reach)
    x1 = min(width, int(math.ceil(points[:, 0].max())) + reach + 1)
    y1 = min(height, int(math.ceil(points[:, 1].max())) + reach + 1)
    return x0, y0, x1, y1


def ink_coverage(size: tuple[int, int], strokes: list[np.ndarray], width_px: float) -> np.ndarray:
    """How much ink each pixel of a ``size`` page gets from ``strokes``: 0 = bare paper, 255 = solid.

    A line is what a round pen ``width_px`` across leaves behind as it is
    dragged along its path: every point within half that width of the path.
    The pen is rasterized on a grid ``_SUPERSAMPLE`` times finer than the page
    and averaged back down, so a line that covers part of a pixel inks part of
    it -- which is what keeps a smooth line looking smooth, and what lets a
    line be thinner than a pixel.

    The pen's diameter on that grid is a whole number of grid pixels, so a
    width in between is drawn as a blend of the two diameters around it, rather
    than every line being rounded to the grid's own steps. Down a crack that
    lays down the asked-for width to a fraction of a percent. A line that
    follows neither a row nor a column is drawn along a staircase of grid
    pixels, which is not quite the line it stands for, so its band comes out
    within about a tenth of the width asked for -- a difference that shrinks
    with the grid, and that no page is drawn at a size where it can be seen.

    A line runs between pixels, not down the middle of them, so the pen is
    centered on the crack: an even diameter, reaching the same distance either
    way. The canvas has a margin, so that a line on the page edge -- whose
    other half falls off the paper -- is drawn rather than clipped away.
    """
    width, height = size
    grid = _SUPERSAMPLE
    margin = int(math.ceil(width_px / 2)) + 1
    canvas = np.zeros(((height + 2 * margin) * grid, (width + 2 * margin) * grid), np.uint8)
    if strokes:
        paths = [
            np.rint(((stroke + (margin + 0.5)) * grid - 0.5) * (1 << _SUBPIXEL_BITS)).astype(np.int32)
            for stroke in strokes
        ]
        cv2.polylines(canvas, paths, False, PAPER, thickness=1, lineType=cv2.LINE_8, shift=_SUBPIXEL_BITS)

    # Two grid pixels is the finest pen there is, so a style asking for a line
    # thinner than that gets the thinnest one the grid can draw.
    diameter = max(2.0, width_px * grid)
    thinner = 2 * int(diameter // 2)  # the widest even diameter the grid holds that is not too wide
    wider_share = (diameter - thinner) / 2
    band = np.empty_like(canvas)
    inked = _pen_coverage(canvas, band, thinner, size, margin)
    if wider_share > 0:
        wider = _pen_coverage(canvas, band, thinner + 2, size, margin)
        inked = (1 - wider_share) * inked + wider_share * wider
    return np.rint(inked).astype(np.uint8)


def _pen_coverage(
    canvas: np.ndarray, band: np.ndarray, diameter: int, size: tuple[int, int], margin: int
) -> np.ndarray:
    """``canvas``, a line one grid pixel wide, widened to ``diameter`` and averaged down to ``size``."""
    kernel, anchor = _pen(diameter)
    cv2.dilate(canvas, kernel, dst=band, anchor=anchor)
    width, height = size
    shrunk = cv2.resize(band, (width + 2 * margin, height + 2 * margin), interpolation=cv2.INTER_AREA)
    return shrunk[margin : margin + height, margin : margin + width].astype(np.float64)


@lru_cache(maxsize=None)
def _pen(diameter: int) -> tuple[np.ndarray, tuple[int, int]]:
    """A round pen ``diameter`` grid pixels across, and the anchor that centers it on a crack.

    The line it widens is one grid pixel wide and lies on the pixel right of or
    below its crack, so the pen has to reach one further up and left than down
    and right. That is what the anchor does; an even diameter is what lets the
    two halves be equal.
    """
    if diameter < 2 or diameter % 2:
        raise ValueError(f"the pen's diameter must be a positive even number of grid pixels, got {diameter}")
    half = diameter // 2
    reach = np.arange(-half, half) + 0.5  # how far each of the pen's pixels is from the crack
    dy, dx = np.meshgrid(reach, reach, indexing="ij")
    return (dx * dx + dy * dy <= half * half).astype(np.uint8), (half - 1, half - 1)


def paper_under(coverage: np.ndarray, gray: int) -> np.ndarray:
    """White paper with ``gray`` ink laid on it as thickly as ``coverage`` says."""
    return np.rint(PAPER - coverage * ((PAPER - gray) / PAPER)).astype(np.uint8)
