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
3. the page's rules hold again, as on every page (``regions.build_regions``): straightening cuts corners off and
   fills others in, so a region left smaller than the smallest is merged into its neighbor, and a part that is
   narrower than the brush is given to the region beside it.

Pixels in no region (line art's ink, a background left blank) stay in none, and a boundary beside them is left as it
was: the cut of a subject is the subject's own, not a line to straighten.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tessellatum.core import redraw
from tessellatum.core.boundaries import straighten_boundaries
from tessellatum.core.regions import _regions_from_labels, absorb_thin_parts

# How far a drawn line may stray from the straight side counted in it, on the page's pixels: the page's lines are the
# facets' sides smoothed, which rounds each corner, so a tighter count would add a side at every one.
_SIDE_PX = 2.0


def straighten_regions(
    region_id_map: np.ndarray,
    region_color: np.ndarray,
    num_colors: int,
    tolerance_px: float,
    min_width_px: float,
    min_area_px: int = 1,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The regions of ``region_id_map`` (each ``region_color``'s color, of ``num_colors``) with straight sides: no side
    further than ``tolerance_px`` from the boundary it replaces, no part narrower than ``min_width_px`` and no region
    smaller than ``min_area_px`` (counted with ``weights``, as ``regions.build_regions`` counts them).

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
    # As ``regions.build_regions`` does it: a region cut below the smallest one is merged away, then the parts the
    # brush can't paint are given to a neighbor, and the regions made again.
    straight, colors = _regions_from_labels(labels, int(num_colors), min_area_px, weights)
    if min_width_px > 0 and colors.size:
        widened = absorb_thin_parts(straight, colors, labels, min_width_px)
        if widened is not None:
            straight, colors = _regions_from_labels(widened, int(num_colors), min_area_px, weights)
    return straight, colors


@dataclass(frozen=True)
class Facets:
    """What a page of facets asks of a painter who masks them: how many straight ``sides`` its boundaries have, how long
    the middle one is (``median_mm``, a short side is fiddly to tape), and ``tape_mm`` of masking tape along every
    boundary once, on paper."""

    sides: int
    median_mm: float
    tape_mm: float


def facet_facts(strokes: list[np.ndarray], size: tuple[int, int], px_per_mm: float) -> Facets:
    """The facts of a page of facets, from the lines it draws (``PageModel.strokes``, in the page's pixels, ``size``
    (width, height)): each line is a boundary between two regions, once, so the tape along them all is every boundary
    masked once; its sides are the straight runs it makes within a pixel. The page's own edge is no boundary to tape."""
    width, height = size
    lengths_px: list[np.ndarray] = []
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
        lengths_px.append(np.hypot(*np.diff(simple, axis=0).T))
    sides = np.concatenate(lengths_px) if lengths_px else np.zeros(0)
    median = float(np.median(sides)) / px_per_mm if sides.size else 0.0
    return Facets(int(sides.size), median, tape_px / px_per_mm)
