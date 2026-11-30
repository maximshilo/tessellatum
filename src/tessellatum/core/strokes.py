"""The painter's detail strokes: where a page is to have more detail, or less, painted over the picture by hand.

A stroke is a round brush dragged through a list of points. Each pixel of a page has a detail level: how many times it
counts toward its region's area (see ``regions.weight_map``), so how small a region there may be. The app chooses a
level itself -- the faces and subject it finds get more detail, the background what the Background setting says --
and the strokes move it from there, a step at a time:

- a ``MORE`` stroke doubles the level wherever it covers, so a region there may be half the size it could before;
- a ``SIMPLER`` stroke halves it, so a region there must be twice the size;
- an ``ERASE`` stroke puts back the level the app chose, however many strokes lie under it.

Strokes add up in the order they were painted, each one clamped at once to the range: regions at most
``MOST_DETAIL`` times smaller than the page's own smallest, and at most ``LEAST_DETAIL`` times larger. So ten More
strokes over one place stop at the top, and one Simpler stroke after them moves a step back down. A stroke counts once
wherever it covers, however often it crosses itself.

Strokes are kept in the picture's own frame, whatever size the page is made at: each point as a share of the
picture's width and height (0 to 1), the brush's radius as a share of its long edge. So the same strokes cover the
same part of the picture on a preview and on an export, and a project keeps them as they were painted.

Qt-free: NumPy and OpenCV only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

MORE, SIMPLER, ERASE = "more", "simpler", "erase"
KINDS = (MORE, SIMPLER, ERASE)

# The range the strokes keep to: a region under them may be at most 16 times smaller than the page's own smallest, and
# need be at most 8 times larger; each stroke is one step of 2. At Medium, 16 times smaller is about where the brush's
# width (no region thinner than the paintbrush, at every level) stops anything finer, so further steps would not show.
MOST_DETAIL = 16
LEAST_DETAIL = 8
STEP = 2

# The range in steps from the page's own level, as ``PageModel.detail_areas`` holds them: -3 to +4.
MOST_STEPS = round(math.log2(MOST_DETAIL))
LEAST_STEPS = -round(math.log2(LEAST_DETAIL))

# The largest brush, as a share of the picture's long edge: half of it, a stroke wider than the picture.
MAX_RADIUS = 0.5

# Points are drawn to 1/16 px (OpenCV's fixed-point ``shift``), so a stroke lands in the same place at every size.
_SHIFT = 4


@dataclass(frozen=True)
class DetailStroke:
    """One stroke: its ``kind`` (``MORE``, ``SIMPLER`` or ``ERASE``), its brush's ``radius`` as a share of the
    picture's long edge, and its ``points``, (x, y) each as shares of the picture's width and height. A stroke of one
    point is a dab.

    Raises ValueError for a kind there isn't, a radius not above 0 and at most ``MAX_RADIUS``, no points, or a point
    off the picture.
    """

    kind: str
    radius: float
    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"a stroke is {', '.join(KINDS)}, not {self.kind!r}")
        if not (isinstance(self.radius, (int, float)) and 0 < self.radius <= MAX_RADIUS):
            raise ValueError(f"a stroke's radius is a share of the picture above 0 and at most {MAX_RADIUS}")
        if not self.points:
            raise ValueError("a stroke has at least one point")
        points = tuple((float(x), float(y)) for x, y in self.points)
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for point in points for v in point):
            raise ValueError("a stroke's points lie on the picture, each a share of it from 0 to 1")
        object.__setattr__(self, "points", points)


def footprint(stroke: DetailStroke, size: tuple[int, int]) -> tuple[slice, slice, np.ndarray] | None:
    """The pixels of a page ``size`` (width, height) that ``stroke`` covers: the rows and the columns of the box round
    them, and a bool mask of that box; None if it covers none."""
    w, h = size
    radius = max(stroke.radius * max(w, h), 0.5)
    # A point's share of the picture is its place on the page, with pixel centers at half-pixels.
    centers = [(x * w - 0.5, y * h - 0.5) for x, y in stroke.points]
    x0 = max(0, math.floor(min(x for x, _y in centers) - radius) - 1)
    x1 = min(w, math.ceil(max(x for x, _y in centers) + radius) + 2)
    y0 = max(0, math.floor(min(y for _x, y in centers) - radius) - 1)
    y1 = min(h, math.ceil(max(y for _x, y in centers) + radius) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    box = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    scale = 1 << _SHIFT
    points = [(round((x - x0) * scale), round((y - y0) * scale)) for x, y in centers]
    r = round(radius * scale)
    for x, y in points:
        cv2.circle(box, (x, y), r, 1, -1, cv2.LINE_8, _SHIFT)
    if len(points) > 1:
        # A thick line with round caps sweeps the brush from point to point.
        thickness = max(1, round(2 * radius))
        for start, end in zip(points[:-1], points[1:]):
            cv2.line(box, start, end, 1, thickness, cv2.LINE_8, _SHIFT)
    mask = box.view(bool)
    if not mask.any():
        return None
    return slice(y0, y1), slice(x0, x1), mask


def stroke_mask(strokes, size: tuple[int, int]) -> np.ndarray:
    """The pixels of a page ``size`` (width, height) any of ``strokes`` covers: HxW bool."""
    w, h = size
    covered = np.zeros((h, w), dtype=bool)
    for stroke in strokes:
        found = footprint(stroke, size)
        if found is not None:
            rows, cols, mask = found
            covered[rows, cols] |= mask
    return covered


def apply_strokes(
    strokes,
    base: np.ndarray,
    finer: Callable[[np.ndarray], np.ndarray],
    coarser: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """``base``, each pixel's level as the app chose it (HxW, the page's size), moved by ``strokes`` in the order they
    were painted: ``finer`` gives the levels a ``MORE`` stroke makes of those it covers, ``coarser`` a ``SIMPLER``
    one's, each clamping to its end of the range; an ``ERASE`` stroke puts back ``base``'s. Returns a new array."""
    levels = base.copy()
    h, w = base.shape[:2]
    for stroke in strokes:
        found = footprint(stroke, (w, h))
        if found is None:
            continue
        rows, cols, mask = found
        box = levels[rows, cols]  # a view: writing it writes ``levels``
        if stroke.kind == ERASE:
            box[mask] = base[rows, cols][mask]
        else:
            box[mask] = (finer if stroke.kind == MORE else coarser)(box[mask])
    return levels


def weights_with_strokes(strokes, base: np.ndarray, unit: int) -> np.ndarray:
    """``base``, the eighths each pixel counts toward its region's area (HxW uint8, see ``regions.weight_map``; ``unit``
    of them a whole count), moved by ``strokes`` (see ``apply_strokes``): each step doubles or halves them, within
    ``unit // LEAST_DETAIL`` (at least 1) and ``unit * MOST_DETAIL``. Returns a new array."""
    top, bottom = unit * MOST_DETAIL, max(1, unit // LEAST_DETAIL)

    def finer(weights: np.ndarray) -> np.ndarray:
        # Never below what it was, should it lie past the top.
        return np.maximum(np.minimum(weights.astype(np.uint16) * STEP, top), weights).astype(np.uint8)

    def coarser(weights: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(weights // STEP, bottom), weights).astype(np.uint8)

    return apply_strokes(strokes, np.asarray(base, dtype=np.uint8), finer, coarser)


def levels_with_strokes(strokes, base: np.ndarray) -> np.ndarray:
    """``base``, each pixel's detail level in steps from the page's own (HxW int8, as ``PageModel.detail_areas``),
    moved by ``strokes`` a step each, within ``LEAST_STEPS`` and ``MOST_STEPS`` (see ``apply_strokes``). Returns a new
    array."""

    def finer(levels: np.ndarray) -> np.ndarray:
        return np.maximum(np.minimum(levels + 1, MOST_STEPS), levels).astype(np.int8)

    def coarser(levels: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(levels - 1, LEAST_STEPS), levels).astype(np.int8)

    return apply_strokes(strokes, np.asarray(base, dtype=np.int8), finer, coarser)


def levels_of(weights: np.ndarray, unit: int) -> np.ndarray:
    """Each pixel's detail level in steps from the page's own, from the eighths it counts (``weights``, HxW uint8;
    ``unit`` of them a whole count): log2 of the count, rounded. HxW int8."""
    return np.rint(np.log2(np.asarray(weights, dtype=np.float32) / unit)).astype(np.int8)
