"""Page facts: how hard a page is to paint, roughly how long it takes, and how much paint each color needs.

- **Difficulty**, a score from 1 to 10 with what makes it so (see ``difficulty``).
- **Painting time**, a range of hours, a quick painter's to a slow one's, from the page as it is on its sheet: a moment
  for each region, its outline traced at a pace, and its area filled in at another, coat by coat (see
  ``painting_hours``); so a larger sheet, with larger regions, takes longer. Colored on a screen with a brush (no fill
  tool), a time for each region alone, as the painter zooms in to work. An estimate, never a measurement.
- **Paint**, in milliliters for each color: its area on paper in coats, at the paint's coverage, with some to spare
  (see ``paint_ml``); for a color mixed from the painter's paints, each paint's share of it by the recipe's parts
  (see ``paints_ml``).

Each number the time and the paint are worked out from is a setting (``FactsSettings``, ``core.settings``), its
default from published figures or stated as an assumption.

The score is built from what the page is made of, measured on paper: how many colors it has, how small its regions
are, and how many of its numbers are written outside their region, on a leader line. Each is a part from 0 to 1
between two anchors, the parts are weighed, and their sum is spread over the score's range. ``plans/page-facts``'
RESEARCH.md and the wiki's How-It-Works give the sources of the anchors: kit makers grade their kits by colors and by
how small the areas to paint are; the benchmark's pictures fix where the presets fall.

The module depends on NumPy only, never on the rest of the package, so that the benchmark can load it by its path and
score every version's pages with the same code (see ``benchmarks/bench_metrics.py``), as it does ``measures``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

# -- The difficulty score -------------------------------------------------------------------------------------------
SCORE_LOWEST, SCORE_HIGHEST = 1, 10

COLORS, REGION_SIZE, LEADERS = "colors", "region size", "leaders"
PARTS = (COLORS, REGION_SIZE, LEADERS)
# Each part's anchors: the value where it is 0 and the value where it is 1, held between them.
# - The colors: kit makers sell about 24 colors to beginners, 36 at an intermediate level and 48 or more to advanced
#   painters; 8 is a child's page. The presets keep 16 to 32.
# - The median region on paper, in mm², on a log scale (each halving counts alike): 100 mm², a 1 cm square, is a
#   coarse page; 2 mm² is the smallest region any setting keeps (``difficulty.CUSTOM_RANGES``). The presets' median
#   regions are about 19 mm² at Beginner and 4 mm² at Realistic.
# - The share of the regions numbered on a leader line, too small for their number inside: 10% to 70%. The presets
#   number about a third of their regions so at Beginner and half at Realistic.
ANCHORS: dict[str, tuple[float, float]] = {
    COLORS: (8.0, 48.0),
    REGION_SIZE: (100.0, 2.0),
    LEADERS: (0.1, 0.7),
}
LOG_PARTS = frozenset({REGION_SIZE})
# How much each part weighs in the score: the regions' size most, as kit makers grade by how small the areas are.
WEIGHTS: dict[str, float] = {COLORS: 0.3, REGION_SIZE: 0.45, LEADERS: 0.25}
# A part is named as one of what makes a page hard while it adds at least this much (of 1) to the score's value.
DRIVER_LEAST = 0.1
DRIVERS_NAMED = 2


@dataclass(frozen=True)
class Difficulty:
    """A page's difficulty: ``score``, ``SCORE_LOWEST`` to ``SCORE_HIGHEST``, from ``value``, 0 to 1; each part's own
    value, 0 to 1, in ``parts``; and what it was worked out from."""

    score: int
    value: float
    parts: dict[str, float]
    colors: int
    median_mm2: float
    leader_share: float

    def drivers(self, most: int = DRIVERS_NAMED) -> list[str]:
        """The parts that make the page hardest, at most ``most`` of them, the weightiest first: those adding at least
        ``DRIVER_LEAST`` to its value."""
        added = {part: WEIGHTS[part] * self.parts[part] for part in PARTS}
        ranked = sorted(PARTS, key=lambda part: (-added[part], PARTS.index(part)))
        return [part for part in ranked if added[part] >= DRIVER_LEAST][:most]


def _part(name: str, value: float) -> float:
    low, high = ANCHORS[name]
    if name in LOG_PARTS:
        value, low, high = (math.log(max(v, 1e-9)) for v in (value, low, high))
    return min(1.0, max(0.0, (value - low) / (high - low)))


def difficulty(colors: int, region_areas_mm2, leader_labels: int) -> Difficulty:
    """How hard a page of ``colors`` colors and regions of ``region_areas_mm2`` on paper (one area each), with
    ``leader_labels`` numbers on leader lines, is to paint (see ``Difficulty``)."""
    areas = np.asarray(region_areas_mm2, dtype=np.float64).ravel()
    areas = areas[areas > 0]
    regions = int(areas.size)
    median = float(np.median(areas)) if regions else 0.0
    leader_share = min(1.0, leader_labels / regions) if regions else 0.0
    parts = {
        COLORS: _part(COLORS, colors),
        REGION_SIZE: _part(REGION_SIZE, median) if regions else 0.0,
        LEADERS: _part(LEADERS, leader_share),
    }
    value = sum(WEIGHTS[part] * parts[part] for part in PARTS)
    score = SCORE_LOWEST + int(math.floor(value * (SCORE_HIGHEST - SCORE_LOWEST) + 0.5))
    return Difficulty(score=score, value=value, parts=parts, colors=int(colors), median_mm2=median,
                      leader_share=leader_share)


def page_difficulty(region_id_map, labels, colors: int, px_per_mm: float) -> Difficulty:
    """``difficulty`` of the page of ``region_id_map`` and its numbers ``labels`` (each with ``leader``, None inside its
    region), with ``colors`` legend colors, at ``px_per_mm`` on paper."""
    ids = np.asarray(region_id_map)
    areas = np.bincount(ids[ids >= 0].ravel()) if ids.size and ids.max() >= 0 else np.zeros(0)
    leaders = sum(getattr(label, "leader", None) is not None for label in labels)
    return difficulty(colors, areas / (px_per_mm * px_per_mm), leaders)


# -- Painting time and paint ----------------------------------------------------------------------------------------
# The defaults of ``FactsSettings``; ``plans/page-facts``' RESEARCH.md and the wiki's How-It-Works give the sources.
# - On paper, a quick painter's time: 5 s a region (finding its number, loading the brush: an assumption), its outline
#   traced at 11 cm a minute, both sides of every boundary, and its area filled in at 11 cm² a minute a coat; a slow
#   painter takes twice as long. The two paces are fitted, by least squares on the log of the hours, to what kit makers
#   state: 500-800 numbered sections 15-25 hours and 1,200-1,800 sections 30-50 hours on a 40 x 50 cm kit (their
#   outline from the shape of the benchmark's regions), and 2-6 hours for a 20 x 25 cm kit (the benchmark's 22 pictures
#   made at Beginner on that sheet standing for it). The claims disagree with each other by about a third either way,
#   which no choice of paces removes.
# - On a screen, with a brush and no fill tool, a quick painter's 12 s a region (picking its color, zooming to it,
#   tracing and filling it with a stylus; no paint to load or brush to rinse): an assumption, as nothing is published.
#   The sheet's size tells only through how many regions the page has, as the painter zooms in to work.
# - Paint covers 100 cm² a milliliter in a coat: an artists' acrylic of soft body, brushed (Liquitex states about 400
#   square feet a US gallon, 98 cm²/ml; Golden 250-400, 61-98 cm²/ml).
# - 2 coats: kit makers say the light colors take two over the printed lines and numbers.
# - 20% to spare, for the brush, the palette and the pot: the top of the 10-20% commonly advised.
REGION_SECONDS = 5.0
OUTLINE_CM_MIN = 11.0
FILL_CM2_MIN = 11.0
SLOW_FACTOR = 2.0
SCREEN_REGION_SECONDS = 12.0
COVERAGE_CM2_ML = 100.0
COATS = 2.0
SPARE_PCT = 20.0
GLASS_WASTE_PCT = 20.0  # more glass than the pieces take, for what the cuts leave (see ``glass.GlassFacts``)
STITCH_SPACING_MM = 2.0  # how far apart a punch needle's loops go (see ``yarn``)
YARN_SPARE_PCT = 20.0  # more yarn than the loops take


@dataclass(frozen=True)
class FactsSettings:
    """What the painting time and the paint are worked out from, each a setting (see ``core.settings``): on paper,
    ``region_seconds`` a region takes, its outline traced at ``outline_cm_min`` and its area filled in at
    ``fill_cm2_min`` a coat; on a screen, ``screen_region_seconds`` a region; a slow painter ``slow_factor`` times as
    long; ``coverage_cm2_ml`` a milliliter of paint covers in a coat, ``coats`` of it, and ``spare_pct`` more to spare;
    a page of glass ``glass_waste_pct`` more glass than its pieces take; a page for punch needle a loop every
    ``stitch_spacing_mm`` and ``yarn_spare_pct`` more yarn to spare; and whether the legend prints the facts
    (``on_legend``, see ``legend_text``)."""

    region_seconds: float = REGION_SECONDS
    outline_cm_min: float = OUTLINE_CM_MIN
    fill_cm2_min: float = FILL_CM2_MIN
    slow_factor: float = SLOW_FACTOR
    screen_region_seconds: float = SCREEN_REGION_SECONDS
    coverage_cm2_ml: float = COVERAGE_CM2_ML
    coats: float = COATS
    spare_pct: float = SPARE_PCT
    glass_waste_pct: float = GLASS_WASTE_PCT
    stitch_spacing_mm: float = STITCH_SPACING_MM
    yarn_spare_pct: float = YARN_SPARE_PCT
    on_legend: bool = False


def painting_hours(regions: int, outline_mm: float, painted_mm2: float, facts: FactsSettings = FactsSettings(),
                   screen: bool = False) -> tuple[float, float]:
    """How long a page of ``regions`` regions takes to paint, in hours, quick to slow: on paper, with ``outline_mm`` of
    outline to trace (every region's, so both sides of a boundary) and ``painted_mm2`` to fill in, coat by coat; on a
    ``screen``, region by region."""
    if screen:
        quick = regions * facts.screen_region_seconds
    else:
        outline = outline_mm / 10.0 / max(facts.outline_cm_min, 1e-9) * 60.0
        fill = painted_mm2 / 100.0 * facts.coats / max(facts.fill_cm2_min, 1e-9) * 60.0
        quick = regions * facts.region_seconds + outline + fill
    return (quick / 3600.0, quick * max(facts.slow_factor, 1.0) / 3600.0)


def paint_ml(area_mm2, facts: FactsSettings = FactsSettings()):
    """The paint an area of ``area_mm2`` on paper takes, in milliliters (a number, or an array of them)."""
    return np.asarray(area_mm2, dtype=np.float64) / 100.0 * facts.coats / facts.coverage_cm2_ml * (
        1.0 + facts.spare_pct / 100.0)


def recipe_parts(lines) -> list[tuple[int, str]]:
    """A recipe as the legend writes it ("3 Titanium white" a line, see ``mixing.recipe_lines``) as (parts, paint)
    each; a line that names no parts (how far off a closest mix is) is left out."""
    found = []
    for line in lines or ():
        count, _, paint = str(line).partition(" ")
        if count.isdigit() and paint:
            found.append((int(count), paint))
    return found


def paints_ml(color_ml, names, mixes) -> list[tuple[str, float]]:
    """Each paint the colors ``color_ml`` (milliliters, in legend order) are painted with, and how much of it: a color
    that is a paint (its recipe in ``mixes`` None, its name in ``names``) takes its own; a mixed one, each paint of its
    recipe its share by parts. In legend order, then the paints only mixed in, as their recipes first name them. Empty
    with no mixed color: every color is then its own paint."""
    mixes = list(mixes or ())
    if not any(mixes):
        return []
    totals: dict[str, float] = {}
    for index, ml in enumerate(color_ml):
        recipe = mixes[index] if index < len(mixes) else None
        if recipe is None:
            name = names[index] if index < len(names) else ""
            totals[name] = totals.get(name, 0.0) + float(ml)
            continue
        parts = recipe_parts(recipe)
        whole = sum(count for count, _paint in parts)
        for count, paint in parts:
            totals[paint] = totals.get(paint, 0.0) + float(ml) * count / whole
    return list(totals.items())


@dataclass(frozen=True)
class PageBasis:
    """What a page's facts are worked out from, measured once a page (see ``page_basis``): its ``difficulty``, its
    ``regions``, their outlines' length on paper (``outline_mm``, every region's, so both sides of a boundary), the
    area they paint (``painted_mm2``) and each legend color's (``color_mm2``)."""

    difficulty: Difficulty
    regions: int
    painted_mm2: float
    color_mm2: tuple[float, ...]
    outline_mm: float = 0.0


@dataclass(frozen=True)
class PageFacts:
    """What ``page_facts`` tells of a page: its ``difficulty``, its painting time in ``hours`` (quick, slow), the paint
    each legend color takes (``color_ml``, milliliters) and, with mixed colors, each paint (``paints``, name and
    milliliters)."""

    difficulty: Difficulty
    hours: tuple[float, float]
    color_ml: tuple[float, ...]
    paints: tuple[tuple[str, float], ...] = ()

    @property
    def total_ml(self) -> float:
        return float(sum(self.color_ml))


def page_basis(region_id_map, region_color, labels, colors: int, px_per_mm: float) -> PageBasis:
    """The page of ``region_id_map`` (each region's color ``region_color[id]``, -1 in no region) and its numbers
    ``labels``, with ``colors`` legend colors, measured on paper at ``px_per_mm`` for its facts: one pass over the
    region map, off the interface's thread."""
    ids = np.asarray(region_id_map)
    inside = ids >= 0
    areas = np.bincount(ids[inside].ravel()) if inside.any() else np.zeros(0, dtype=np.int64)
    present = np.flatnonzero(areas)
    mm2 = px_per_mm * px_per_mm
    leaders = sum(getattr(label, "leader", None) is not None for label in labels)
    color_of = np.asarray(region_color, dtype=np.int64)[present]
    count = max(int(colors), int(color_of.max()) + 1 if color_of.size else 0)
    color_mm2 = np.bincount(color_of, weights=areas[present], minlength=count)[:colors] / mm2
    return PageBasis(
        difficulty=difficulty(colors, areas[present] / mm2, leaders), regions=int(present.size),
        painted_mm2=float(areas.sum()) / mm2, color_mm2=tuple(float(area) for area in color_mm2),
        outline_mm=outline_mm(ids, px_per_mm),
    )


def outline_mm(region_id_map, px_per_mm: float) -> float:
    """How long the outlines of the regions of ``region_id_map`` (-1 in no region) are on paper, every region's: a
    boundary between two regions counts twice, as each is painted up to it, one with no region beyond it (the page's
    edge, a printed line) once. Counted along the pixels' sides, times pi/4, the mean ratio of a curve's length to its
    staircase's on a grid."""
    ids = np.asarray(region_id_map)
    sides = 0
    for first, second in ((ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:])):
        differ = first != second
        sides += int(np.count_nonzero(differ & (first >= 0))) + int(np.count_nonzero(differ & (second >= 0)))
    inside = ids >= 0
    sides += int(np.count_nonzero(inside[0])) + int(np.count_nonzero(inside[-1]))
    sides += int(np.count_nonzero(inside[:, 0])) + int(np.count_nonzero(inside[:, -1]))
    return sides * (np.pi / 4) / px_per_mm


def facts_of(basis: PageBasis, mixes=None, names=None, facts: FactsSettings = FactsSettings(),
             screen: bool = False) -> PageFacts:
    """The facts of the page measured as ``basis``, its colors called ``names`` and mixed as ``mixes`` say (each
    color's recipe lines, None for a paint), worked out with ``facts``, colored on paper or on a ``screen``: arithmetic
    only, quick enough for any thread."""
    color_ml = tuple(float(ml) for ml in paint_ml(np.asarray(basis.color_mm2, dtype=np.float64), facts))
    hours = painting_hours(basis.regions, basis.outline_mm, basis.painted_mm2, facts, screen)
    return PageFacts(
        difficulty=basis.difficulty, hours=hours, color_ml=color_ml,
        paints=tuple(paints_ml(color_ml, list(names or ()), mixes)),
    )


def page_facts(region_id_map, region_color, labels, colors: int, px_per_mm: float, mixes=None, names=None,
               facts: FactsSettings = FactsSettings(), screen: bool = False) -> PageFacts:
    """The facts of a page at once: ``facts_of`` its ``page_basis``."""
    basis = page_basis(region_id_map, region_color, labels, colors, px_per_mm)
    return facts_of(basis, mixes, names, facts, screen)


def shown_hours(hours: tuple[float, float]) -> tuple[int, int]:
    """A time range as shown: whole hours, the quick end rounded down and the slow end up, at least an hour apart; past
    20 hours, to fives. (0, 1) is under an hour."""
    low, high = hours
    if high < 1.0:
        return (0, 1)
    low, high = max(1, math.floor(low)), max(math.ceil(high), 1)
    if high > 20:
        low, high = max(5, 5 * math.floor(low / 5)), 5 * math.ceil(high / 5)
    return (low, max(high, low + 1))


def shown_ml(ml: float) -> float:
    """An amount of paint as shown, rounded up: to half a milliliter under 10, to whole ones under 100, then to fives;
    at least half a milliliter."""
    if ml < 10:
        return max(0.5, math.ceil(ml * 2 - 1e-9) / 2)
    if ml < 100:
        return float(math.ceil(ml - 1e-9))
    return float(5 * math.ceil(ml / 5 - 1e-9))


# ``hours_text``, ``ml_text``, ``driver_text`` and ``difficulty_text`` phrase their words through ``tr``: the interface
# passes its translation (the core has no Qt), and ``packaging/update_translations.py`` collects every ``tr("...")``
# here.
def _same(text: str) -> str:
    return text


def hours_text(hours: tuple[float, float], tr: Callable[[str], str] = _same) -> str:
    """A time range in words: "about 20–40 hours", "under an hour"."""
    low, high = shown_hours(hours)
    if (low, high) == (0, 1):
        return tr("under an hour")
    return tr("about {low}–{high} hours").format(low=low, high=high)


def ml_text(ml: float, tr: Callable[[str], str] = _same) -> str:
    """An amount of paint in words: "about 2.5 ml"."""
    shown = shown_ml(ml)
    return tr("about {ml} ml").format(ml=f"{shown:g}")


def driver_text(part: str, found: Difficulty, tr: Callable[[str], str] = _same) -> str:
    """What ``part`` of ``found`` says of the page, in words: "32 colors", "small regions (half under 4 mm²)"."""
    if part == COLORS:
        return tr("{colors} colors").format(colors=found.colors)
    if part == REGION_SIZE:
        return tr("small regions (half under {area:.0f} mm²)").format(area=max(found.median_mm2, 1.0))
    return tr("numbers beside their regions ({share:.0%})").format(share=found.leader_share)


def difficulty_text(found: Difficulty, tr: Callable[[str], str] = _same) -> str:
    """The score in words, with what makes the page hard: "6 of 10: small regions (half under 9 mm²), 24 colors"."""
    score = tr("{score} of {most}").format(score=found.score, most=SCORE_HIGHEST)
    drivers = [driver_text(part, found, tr) for part in found.drivers()]
    return tr("{score}: {drivers}").format(score=score, drivers=", ".join(drivers)) if drivers else score


# -- On the legend -----------------------------------------------------------------------------------------------------
# The legend prints in English, in plain ASCII (see ``legend.plain``), as its headings do: these are its words, not the
# interface's.
def _ascii(text: str) -> str:
    """``text`` as the legend prints it: "about 20-40 hours", "half under 9 sq mm"."""
    return text.replace("\u2013", "-").replace(" mm\u00b2", " sq mm")


def legend_text(facts: PageFacts, names=(), paint: bool = True) -> str:
    """The facts as the legend prints them above its swatches, one paragraph: the difficulty, the painting time (the
    coloring time on a screen) and, on ``paint`` (on paper), the paint in all, and the paints that are only mixed into
    the legend's colors (named ``names``)."""
    sentences = [f"Difficulty {difficulty_text(facts.difficulty)}."]
    sentences.append(f"{'Painting' if paint else 'Coloring'} time {hours_text(facts.hours)} (an estimate).")
    if paint:
        sentences.append(f"Paint {ml_text(facts.total_ml)} in all; each color's beside it.")
        listed = set(names or ())
        extra = [f"{name} ({ml_text(ml)})" for name, ml in facts.paints if name not in listed]
        if extra:
            sentences.append(f"Mixed in too: {', '.join(extra)}.")
    return _ascii(" ".join(sentences))


def glass_legend_text(glass: GlassFacts, lead: bool = True) -> str:
    """A page of glass's facts as the legend prints them above its swatches: what a piece's number says, the pieces, the
    glass to buy and the lead."""
    sentences = [
        "A piece's number is its place on the page, then its glass: 12B is the twelfth piece, cut from glass B.",
        f"{glass.pieces:,} pieces in {glass.glasses} glasses.",
        f"Glass {glass.buy_cm2:,.0f} sq cm to buy ({glass.piece_cm2:,.0f} sq cm of pieces and the waste of the cuts); "
        "each glass's beside it.",
    ]
    if lead:
        sentences.append(f"Lead {glass.lead_mm / 1000:.1f} m, the edge too.")
    return _ascii(" ".join(sentences))


def glass_swatch_texts(glass: GlassFacts) -> tuple[str, ...]:
    """Each legend glass's area to buy as the legend prints it beside its swatch: "120 sq cm"."""
    return tuple(f"{area:.0f} sq cm" for area in glass.color_cm2)


def yarn_legend_text(yarn: YarnFacts, loop_mm: float, spacing_mm: float, spare_pct: float) -> str:
    """A page for punch needle's facts as the legend prints them above its swatches: that it is worked from the back, and
    the yarn."""
    return _ascii(
        f"Worked from the back: this pattern is printed mirrored. Loops {loop_mm:g} mm, {spacing_mm:g} mm apart. "
        f"Yarn {yarn.total_m:,.0f} m in all, {spare_pct:g}% to spare; each color's beside it.")


def yarn_swatch_texts(yarn: YarnFacts) -> tuple[str, ...]:
    """Each legend color's yarn as the legend prints it beside its swatch: "45 m"."""
    return tuple(f"{m:.0f} m" for m in yarn.color_m)


def swatch_ml_texts(facts: PageFacts, mixes=None, names=()) -> tuple[str, ...]:
    """Each legend color's paint as the legend prints it beside its swatch: "2.5 ml"; a paint that is also mixed into
    other colors, all of it: "7 ml in all"."""
    mixes, names = list(mixes or ()), list(names or ())
    totals = dict(facts.paints)
    texts = []
    for index, ml in enumerate(facts.color_ml):
        is_paint = index >= len(mixes) or mixes[index] is None
        total = totals.get(names[index], ml) if is_paint and index < len(names) else ml
        if total > ml + 1e-9:
            texts.append(f"{shown_ml(total):g} ml in all")
        else:
            texts.append(f"{shown_ml(ml):g} ml")
    return tuple(texts)

