"""Difficulty presets: map a difficulty choice to pipeline parameters.

Harder difficulty -> more colors, smaller regions, less smoothing (so more of
the source image's detail survives into separate regions).

Sizes are set on the printed page, in square millimeters and millimeters (see
``print_size``): a page prints at the same physical size whatever its pixel
count, so a page is held to the same limits at whatever size it is made,
and a long, narrow picture, which prints smaller, gets fewer regions rather
than smaller ones. (From 0.1.53 a page is made once, and an export is that
page drawn at print size: see ``pipeline.draw_page``. From 0.1.56 it is made
where its brush is a few pixels across, so a finer level is made at more
pixels: see ``pipeline.working_long_edge``.)
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

from tessellatum.core.color import MIN_PALETTE_DE00
from tessellatum.core.print_size import CUSTOM, MIN_PAINTABLE_WIDTH_MM, PAPERS, PaperFormat, paper_size_text
from tessellatum.core.regions import CORNER_CONTRAST_DE00, SHARPEST_CORNER_DEG


# How many times smaller a region may be in the faces and the subject found, by default (see ``DifficultyParams``).
DETAIL_WEIGHT = 2
# The levels' paper black, in L* (see ``DifficultyParams.paper_black_lstar``): a little darker than plain office paper
# prints (black density 1.2-1.4, L* 27-30), so it errs toward keeping colors there, and a little lighter than a good
# laser or pigment inkjet and soft pencils reach (about 20, as the setting's tooltip says).
PAPER_BLACK_LSTAR = 25.0


# How far apart a look's colors keep, by default (see ``look_margin_de00``).
LOOK_MARGIN_DE00 = 4.0


@dataclass(frozen=True)
class DifficultyParams:
    """Parameters that control how granular the generated coloring page is.

    Attributes:
        num_colors: how many colors the palette looks for. The page keeps at
            most that many, every two at least ``palette_margin_de00`` apart
            (see ``quantize``), so a picture whose colors crowd together keeps
            fewer.
        min_region_area_mm2: the smallest region on the printed page, in square
            millimeters; smaller regions are merged into a neighbor. Never
            below the brush's footprint, a disk ``min_width_mm`` across.
            Inside the subject or a face found in a photograph or painting, a
            region may be ``detail_weight`` times smaller (see ``subject``,
            ``faces`` and ``regions.build_regions``).
        blur_sigma: bilateral-filter smoothing strength applied before
            quantization. Higher = smoother/simpler source, fewer stray
            regions.
        min_width_mm: the narrowest any part of a region may be on the printed
            page, in millimeters -- the brush the page is painted with; 0 sets
            no width at all, and then settles no edges either, since the vote
            reaches as far as the brush says (see ``edge_settling``).
        palette_margin_de00: the least CIEDE2000 difference between two of the
            palette's colors: closer ones are merged into one (see
            ``quantize``). 0 keeps every color found.
        edge_settling: how far the vote that settles the regions' edges
            reaches, as a multiple of its reach at this brush (a third of the
            brush to one sigma, see ``texture``); 0 settles nothing.
        edge_color_step_de00: how far a color may lie from a pixel's own, in
            L*a*b*, before it counts e times less in that vote: lower holds the
            edges closer to the picture's own, higher smooths them more.
        detail_weight: how many times smaller a region may be in the faces and
            the subject found than elsewhere (each pixel there counts that many
            times towards ``min_region_area_mm2``); 1 spends no more detail on
            them.
        sharpest_corner_deg: the sharpest corner, in degrees, whose point the
            brush rule keeps rather than rounding it to the brush; 180, the
            default, rounds every corner (see ``regions.CornerRule``).
        paper_black_lstar: the darkest black paper and paint show, in L*. Two
            colors darker than about that print alike, so they are held to the
            margin as printed too, except in the faces and the subject found
            (see ``quantize``); 0 holds them to it as the screen shows them.
        corner_contrast_de00: how much closer to its own color than to its
            neighbor's (CIEDE2000) a corner's point must be in the picture, on
            average, to be kept: the points of a picture's shapes stand apart,
            the spikes of fur and foliage don't. 0 keeps every corner sharp
            enough.
    """

    num_colors: int
    min_region_area_mm2: float
    blur_sigma: float
    min_width_mm: float = MIN_PAINTABLE_WIDTH_MM
    palette_margin_de00: float = MIN_PALETTE_DE00
    edge_settling: float = 1.0
    edge_color_step_de00: float = MIN_PALETTE_DE00
    detail_weight: int = DETAIL_WEIGHT
    sharpest_corner_deg: float = SHARPEST_CORNER_DEG
    corner_contrast_de00: float = CORNER_CONTRAST_DE00
    paper_black_lstar: float = 0.0
    look_margin_de00: float = LOOK_MARGIN_DE00


def _level(
    num_colors: int, min_region_area_mm2: float, min_width_mm: float, blur_sigma: float, look_margin_de00: float
) -> DifficultyParams:
    """A preset. The levels, which the user chose from their own pages, differ only in these four settings, and in
    how far apart a look's colors keep (``look_margin_de00``: see ``core.looks``)."""
    return DifficultyParams(
        num_colors=num_colors,
        min_region_area_mm2=min_region_area_mm2,
        blur_sigma=blur_sigma,
        min_width_mm=min_width_mm,
        palette_margin_de00=4.0,
        edge_settling=3.0,
        edge_color_step_de00=1.0,
        detail_weight=4,
        sharpest_corner_deg=180.0,
        corner_contrast_de00=0.0,
        paper_black_lstar=PAPER_BLACK_LSTAR,
        look_margin_de00=look_margin_de00,
    )


# From Beginner to Realistic, more colors, smaller regions, a finer brush and less smoothing; every level keeps
# colors 4 ΔE00 apart, as the screen shows them and as paper with a black of L* 25 does, settles the edges a long way while holding them to the picture's, gives faces and the subject
# a quarter of the smallest region, and rounds corners to the brush.
PRESETS: dict[str, DifficultyParams] = {
    "Beginner": _level(16, 10.0, 1.0, 1.2, 6.0),
    "Easy": _level(20, 8.0, 0.8, 1.0, 5.5),
    "Medium": _level(24, 6.0, 0.7, 0.9, 5.0),
    "Hard": _level(28, 4.0, 0.6, 0.8, 4.5),
    "Realistic": _level(32, 2.0, 0.5, 0.7, 4.0),
}
# A look's colors are steps of lightness alone (or nearly), so a picture whose detail is texture in lightness splits
# into more regions than its color page; spacing them further apart at the coarse levels gives fewer, clearer values.
# Measured on the 17 photos and paintings, One paint at Beginner against the color page: at 4 ΔE00 the median page
# had 18% more regions, 7 more than 20% more; at 6, 13% fewer, 2 more than 20% more (looks D-003).

# Bounds of the Custom settings, by field. The app's sliders and ``custom_params`` keep to them.
#
# At the 3 mm brush and 10 ΔE00, the finest region the sliders offered was 30 mm²: a round brush can't reach into a
# region's corners, and with smaller regions a detailed photograph had more than 1% of an A4 page in paint the brush
# can't put down without crossing a line (25 mm² left one page at 1.01%), and the scanned postcard's hatched areas got
# numbers with no room off its lines (20 mm²). That is still the benchmark's Max (``finest_params``). The sliders,
# and from 0.1.52 the presets, reach well past it -- smaller regions, a finer brush, closer colors -- for pages with
# more detail than those limits allow; how paintable such a page is, is the user's choice.
#
# They reach a 0.5 mm brush and 2 mm² regions, where a page is slower to draw, and half to nine tenths of a detailed
# photograph's numbers find no room off the lines: with every one at its finest (64 colors with no margin, the rest at
# their defaults), the lion's and the Palermo castle's previews have about 5,000 regions and take 3-4 s, the complex
# cartoon's 7 s (line art places its numbers again as the regions without room merge), most of it drawing the page
# and placing its numbers, which Abort stops between two of them; drawing one at print size, to export it, takes 2-4 s
# more.
CUSTOM_RANGES: dict[str, tuple[float, float]] = {
    "num_colors": (2, 64),
    "min_region_area_mm2": (2.0, 500.0),
    "blur_sigma": (0.0, 12.0),
    "min_width_mm": (0.5, 6.0),
    "palette_margin_de00": (0.0, 20.0),
    "edge_settling": (0.0, 3.0),
    "edge_color_step_de00": (1.0, 40.0),
    "detail_weight": (1, 4),
    "sharpest_corner_deg": (5.0, 180.0),
    "corner_contrast_de00": (0.0, 60.0),
    "paper_black_lstar": (0.0, 40.0),
    "look_margin_de00": (2.0, 20.0),
}
# The fields that take whole numbers.
_INTEGER_FIELDS = frozenset({"num_colors", "detail_weight"})
CUSTOM_COLORS_RANGE = CUSTOM_RANGES["num_colors"]
CUSTOM_MIN_REGION_AREA_MM2_RANGE = CUSTOM_RANGES["min_region_area_mm2"]
CUSTOM_BLUR_RANGE = CUSTOM_RANGES["blur_sigma"]

DEFAULT_PRESET = "Medium"

# What the page is colored with. Paper and paint have a darkest black and are told apart by eye, so a level keeps its
# colors apart as printed (``paper_black_lstar``) and by its margin. On a screen, a color is picked by its value with
# an eyedropper or a fill: there is no paper black, and the margin only needs to keep two neighboring regions apart,
# a little over the smallest difference an eye sees side by side, at most SCREEN_MARGIN_DE00.
PAPER_MEDIUM = "Paper and paint"
SCREEN_MEDIUM = "Screen"
MEDIA = (PAPER_MEDIUM, SCREEN_MEDIUM)
DEFAULT_MEDIUM = PAPER_MEDIUM
SCREEN_MARGIN_DE00 = 2.5


def for_medium(params: DifficultyParams, medium: str) -> DifficultyParams:
    """``params`` for a page colored on ``medium`` (one of ``MEDIA``): on a screen, no paper black, and the margin at
    most ``SCREEN_MARGIN_DE00``; on paper, as they are."""
    if medium != SCREEN_MEDIUM:
        return params
    return replace(params, paper_black_lstar=0.0, palette_margin_de00=min(params.palette_margin_de00, SCREEN_MARGIN_DE00))


def preset_names() -> list[str]:
    return [*PRESETS.keys(), "Custom"]


def params_for_preset(name: str) -> DifficultyParams:
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown difficulty preset: {name!r}") from exc


def custom_params(num_colors: int, min_region_area_mm2: float, blur_sigma: float, **more: float) -> DifficultyParams:
    """The parameters asked for, each held within its range in ``CUSTOM_RANGES``.

    ``more`` sets any of ``DifficultyParams``' other fields by name; those not
    given keep their defaults. Whole-number fields are rounded. Raises
    TypeError for a name that is not a field.
    """
    values = dict(num_colors=num_colors, min_region_area_mm2=min_region_area_mm2, blur_sigma=blur_sigma, **more)
    unknown = set(values) - set(CUSTOM_RANGES)
    if unknown:
        raise TypeError(f"not a difficulty setting: {', '.join(sorted(unknown))}")
    return DifficultyParams(**{name: clamp(name, value) for name, value in values.items()})


def clamp(name: str, value: float) -> float:
    """``value`` held within the range of the field ``name`` in ``CUSTOM_RANGES``, rounded if it takes whole numbers."""
    low, high = CUSTOM_RANGES[name]
    value = max(low, min(high, value))
    return int(round(value)) if name in _INTEGER_FIELDS else float(value)


def finest_params() -> DifficultyParams:
    """The benchmark's Max: 40 colors, regions of 30 mm², no smoothing, the 3 mm brush and 10 ΔE00.

    It was the finest page the Custom sliders could ask for until they reached
    past the 3 mm brush and 10 ΔE00. It is kept as it was, every setting
    spelled out, so that result sets of every version compare at it.
    """
    return DifficultyParams(
        num_colors=40,
        min_region_area_mm2=30.0,
        blur_sigma=0.0,
        min_width_mm=3.0,
        palette_margin_de00=10.0,
        edge_settling=1.0,
        edge_color_step_de00=10.0,
        detail_weight=2,
        sharpest_corner_deg=180.0,
        corner_contrast_de00=20.0,
    )


# The regions each built-in preset made on an A4 page, measured with the quality benchmark (``benchmarks/``) on its
# 22 pictures (from 2.0.6: photographs, paintings, faces, line art, lettering): the median, and the middle half.
# How many a picture gives depends on how busy it is, which the range says. On a larger sheet they are counted in
# proportion to its printable area, as the presets' limits are in millimeters: an approximation, not a measurement.
TYPICAL_REGIONS: dict[str, tuple[int, int, int]] = {
    "Beginner": (349, 204, 557),
    "Easy": (479, 275, 813),
    "Medium": (632, 389, 1193),
    "Hard": (903, 507, 1578),
    "Realistic": (1296, 810, 2686),
}


def _same(text: str) -> str:
    return text


# ``practical`` and ``describe`` phrase their sentences through ``tr``: the interface passes its translation (the core
# has no Qt), and ``packaging/update_translations.py`` collects every ``tr("...")`` here. A sentence is a template
# filled after it is translated, so a language can order it its own way.
def _about(count: float) -> int:
    return round(count / 50) * 50


def practical(name: str, paper: str | PaperFormat = "A4", tr: Callable[[str], str] = _same) -> str | None:
    """What the built-in preset ``name`` gives on a ``paper`` page (a paper's name, or the sheet itself), in regions to
    paint; None for any other."""
    if name not in TYPICAL_REGIONS:
        return None
    sheet = PAPERS[paper] if isinstance(paper, str) else paper
    width, height = sheet.printable_mm()
    a4_width, a4_height = PAPERS["A4"].printable_mm()
    scale = width * height / (a4_width * a4_height)
    median, low, high = (_about(count * scale) for count in TYPICAL_REGIONS[name])
    return tr("About {median:,} regions to paint on {paper} ({low:,} to {high:,} on most pictures).").format(
        median=median, paper=sheet_phrase(sheet), low=low, high=high)


def sheet_phrase(paper: PaperFormat) -> str:
    """``paper`` as a sentence names it: "A4 paper", "a 40 × 50 cm canvas", "a 300 × 400 mm sheet"."""
    named = sheet_name(paper)
    return f"{named} paper" if named == paper.name else named


def sheet_name(paper: PaperFormat) -> str:
    """``paper`` as "on ..." names it: "A4", "a 40 × 50 cm canvas", "a 300 × 400 mm sheet"."""
    if paper.name == CUSTOM:
        return f"a {paper_size_text(paper)} sheet"
    if paper.name.endswith("canvas"):
        return f"a {paper.name}"
    return paper.name


def describe_tiles(params: DifficultyParams, tile_mm: float, face_pct: float, paper: str | PaperFormat = "A4",
                   tr: Callable[[str], str] = _same) -> str:
    """The page of Edges: Mosaic in words, for the Difficulty's description: the tile and about how many of them make a
    ``paper`` page, and the colors."""
    sheet = PAPERS[paper] if isinstance(paper, str) else paper
    width, height = sheet.printable_mm()
    count = _about(width * height / (tile_mm * tile_mm))
    faces = (tr(" Tiles in a face are {pct:g}% of that.").format(pct=face_pct) if face_pct < 100 else "")
    return tr(
        "A mosaic of tiles {tile:g} mm wide: about {count:,} on {paper}. Up to {colors} colors, at least {margin:g} "
        "ΔE00 apart.{faces}"
    ).format(tile=tile_mm, count=count, paper=sheet_phrase(sheet), colors=params.num_colors,
             margin=params.palette_margin_de00, faces=faces)


def describe(params: DifficultyParams, tr: Callable[[str], str] = _same) -> str:
    """The settings in words, in the printed page's units, e.g. for a tooltip."""
    side_mm = math.sqrt(params.min_region_area_mm2)
    if params.detail_weight == 1:
        detail = tr("as much")
    elif params.detail_weight == 2:
        detail = tr("half that")
    else:
        detail = tr("1/{weight} of that").format(weight=params.detail_weight)
    corners = (
        tr("corners down to {degrees:g}° kept sharp").format(degrees=params.sharpest_corner_deg)
        if params.sharpest_corner_deg < 180
        else tr("corners rounded to the brush")
    )
    return tr(
        "Up to {colors} colors, at least {margin:g} ΔE00 apart. Regions of at least {area:.0f} mm² "
        "(about {side:.0f} × {side:.0f} mm; {detail} on a photograph's or painting's subject and faces) and "
        "{width:g} mm wide on the printed page, {corners}."
    ).format(
        colors=params.num_colors,
        margin=params.palette_margin_de00,
        area=params.min_region_area_mm2,
        side=side_mm,
        detail=detail,
        width=params.min_width_mm,
        corners=corners,
    )
