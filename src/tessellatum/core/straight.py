"""Straight edges: a page whose every region is a facet, a polygon with straight sides.

A page's regions come out of the picture with curved, ragged boundaries. For a painter who masks with tape, or who
likes the look of cut paper, each boundary between two regions can instead be a few straight sides. This is the stage
that does it, once the regions are made (see ``pipeline``):

1. each boundary between two regions, the path of cracks from one junction to the next, is simplified to the fewest
   straight sides that stay within the tolerance of it (``boundaries.straighten_boundaries``), the junctions held, so
   the two regions on its sides go on sharing it and the page stays closed;
2. the regions are filled again inside their straight outlines (``redraw.scaled_regions``): a pixel whose middle is
   inside takes the region, and one no outline covers, or whose region came out touching one it never touched, keeps
   the region it had;
3. the brush's rule holds again, as on every page (``regions.absorb_thin_parts``): straightening cuts corners off and
   fills others in, and a part that is narrower than the brush is given to the region beside it.

Pixels in no region (line art's ink, a background left blank) stay in none, and a boundary beside them is left as it
was: the cut of a subject is the subject's own, not a line to straighten.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tessellatum.core import redraw
from tessellatum.core.boundaries import straighten_boundaries
from tessellatum.core.regions import _regions_from_labels, absorb_thin_parts

# A side shorter than this is fiddly to mask with tape (about 15 mm; output-modes M8).
SHORT_SIDE_MM = 15.0
# How far a drawn line may stray from the straight sides that are counted in it, on the page's pixels: the staircase of
# a facet's side, which the page's lines are smoothed off, never more than a pixel from it.
_SIDE_PX = 1.0


def straighten_regions(
    region_id_map: np.ndarray,
    region_color: np.ndarray,
    num_colors: int,
    tolerance_px: float,
    min_width_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The regions of ``region_id_map`` (each ``region_color``'s color, of ``num_colors``) with straight sides: no side
    further than ``tolerance_px`` from the boundary it replaces, and no part narrower than ``min_width_px``.

    Returns the new HxW int32 region map and its regions' colors, numbered as ``regions.build_regions`` numbers them.
    The map is the same if ``tolerance_px`` is 0 or less.
    """
    ids = np.ascontiguousarray(region_id_map, dtype=np.int32)
    if tolerance_px <= 0 or not region_color.size:
        return region_id_map, region_color
    height, width = ids.shape
    straight = redraw.scaled_regions(ids, (width, height), 0.0, straight_px=tolerance_px)
    colors = np.asarray(region_color, dtype=np.int32)
    labels = np.where(straight >= 0, colors[np.maximum(straight, 0)], -1).astype(np.int32)
    if min_width_px > 0:
        widened = absorb_thin_parts(straight, colors, labels, min_width_px)
        if widened is not None:
            labels = widened
    return _regions_from_labels(labels, int(num_colors), 1)


@dataclass(frozen=True)
class Facets:
    """What a page of facets asks of a painter who masks them: how many straight ``sides`` its boundaries have, how many
    of them are ``short`` (under ``SHORT_SIDE_MM``, fiddly to tape), and ``tape_mm`` of masking tape along every
    boundary once, on paper."""

    sides: int
    short: int
    tape_mm: float


def facet_facts(strokes: list[np.ndarray], size: tuple[int, int], px_per_mm: float) -> Facets:
    """The facts of a page of facets, from the lines it draws (``PageModel.strokes``, in the page's pixels, ``size``
    (width, height)): each line is a boundary between two regions, once, so the tape along them all is every boundary
    masked once; its sides are the straight runs it makes within a pixel. The page's own edge is no boundary to tape."""
    width, height = size
    sides = short = 0
    tape_px = 0.0
    for stroke in strokes:
        if len(stroke) < 2:
            continue
        x, y = stroke[:, 0], stroke[:, 1]
        if (x <= 0.5).all() or (x >= width - 1.5).all() or (y <= 0.5).all() or (y >= height - 1.5).all():
            continue  # along the page's edge
        run = np.hypot(*np.diff(stroke, axis=0).T)
        if run.sum() < 1e-9:
            continue  # a dot
        tape_px += float(run.sum())
        simple = straighten_boundaries([stroke], _SIDE_PX)[0]
        lengths = np.hypot(*np.diff(simple, axis=0).T)
        sides += len(lengths)
        short += int(np.count_nonzero(lengths < SHORT_SIDE_MM * px_per_mm))
    return Facets(sides, short, tape_px / px_per_mm)
