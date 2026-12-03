"""Page facts: how hard a page is to paint, as a score from 1 to 10 with what makes it so.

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


def _same(text: str) -> str:
    return text


# ``difficulty_text`` and ``driver_text`` phrase their words through ``tr``: the interface passes its translation (the
# core has no Qt), and ``packaging/update_translations.py`` collects every ``tr("...")`` here.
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
