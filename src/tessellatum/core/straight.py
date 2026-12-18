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

import numpy as np

from tessellatum.core import redraw
from tessellatum.core.regions import _regions_from_labels, absorb_thin_parts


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
