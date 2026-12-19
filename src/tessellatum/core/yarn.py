"""The yarn of a page made as Punch needle (see ``pipeline.PUNCH``): how much each color takes, from its area.

A punch needle pushes a loop of yarn through the cloth every ``stitch_spacing_mm``, row after row, so a color's area
holds ``area / spacing²`` loops, and each takes the yarn of the loop up and down (twice its height, ``loop_mm``) and the
step along the row (``spacing``). That is an approximation (the yarn's own thickness, the cloth and the worker's hand
all move it) and a stated one: the spacing and the yarn to spare are settings (``page_facts.FactsSettings``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tessellatum.core.page_facts import STITCH_SPACING_MM, YARN_SPARE_PCT


@dataclass(frozen=True)
class YarnFacts:
    """What a page for punch needle takes: its ``loops``, the yarn in all (``total_m``, meters, the spare included) and
    each legend color's (``color_m``, in legend order)."""

    loops: int
    total_m: float
    color_m: tuple[float, ...]


def yarn_facts(region_id_map: np.ndarray, region_color: np.ndarray, px_per_mm: float, colors: int, loop_mm: float,
               spacing_mm: float = STITCH_SPACING_MM, spare_pct: float = YARN_SPARE_PCT) -> YarnFacts:
    """The yarn of the page of ``region_id_map`` (each region's color ``region_color[id]``, -1 in none), ``colors`` legend
    colors, on paper at ``px_per_mm``, worked with loops ``loop_mm`` tall ``spacing_mm`` apart and ``spare_pct`` more yarn
    to spare."""
    ids = np.asarray(region_id_map)
    inside = ids >= 0
    areas = np.bincount(ids[inside].ravel()) if inside.any() else np.zeros(0, dtype=np.int64)
    present = np.flatnonzero(areas)
    color_of = np.asarray(region_color, dtype=np.int64)[present]
    count = max(int(colors), int(color_of.max()) + 1 if color_of.size else 0)
    area_mm2 = np.bincount(color_of, weights=areas[present], minlength=count)[:colors] / (px_per_mm * px_per_mm)
    spacing = max(spacing_mm, 1e-6)
    loops = area_mm2 / (spacing * spacing)
    per_loop_m = (2.0 * loop_mm + spacing) / 1000.0
    color_m = loops * per_loop_m * (1.0 + max(0.0, spare_pct) / 100.0)
    return YarnFacts(int(round(float(loops.sum()))), float(color_m.sum()), tuple(float(m) for m in color_m))
