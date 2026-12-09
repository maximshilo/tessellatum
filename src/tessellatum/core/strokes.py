"""The painter's detail strokes: where a page is to have more detail, or less, painted over the picture by hand.

A stroke is a round brush dragged through a list of points. It moves two things wherever it covers, each a number of
steps its strength says (0 to ``MAX_STRENGTH``), so that a stroke can change one and leave the other:

- the *detail level*: how many times a pixel counts toward its region's area (see ``regions.weight_map``), so how
  small a region there may be. Each step halves or doubles it. The app chooses a level itself -- the faces and
  subject it finds get more detail, the background what the Background setting says -- and strokes move it from
  there, within regions at most ``MOST_DETAIL`` times smaller than the page's own smallest and at most
  ``LEAST_DETAIL`` times larger;
- the *smoothing level*: how far the vote that settles the regions' edges reaches there (see ``texture``). The app's is
  the page's own, 0; each step down takes a quarter of the reach away, to none at ``LEAST_SMOOTHING``, and each step up
  adds half of it, to twice the reach at ``MOST_SMOOTHING``.

A ``MORE`` stroke gives more detail and less smoothing, a ``SIMPLER`` one less detail and more smoothing; an ``ERASE``
stroke puts back what the app chose on both, however many strokes lie under it.

On a page that leaves its background blank, a ``KEEP`` stroke adds what it covers to the subject the app cut out, and a
``BLANK`` stroke leaves it blank (see ``cut_with_strokes``): they move neither level, and the eraser puts back the
app's own cut too. Elsewhere they change nothing. Strokes add up in the order they were
painted, each clamped at once to the range: ten More strokes over one place stop at the top, and one Simpler stroke
after them moves back down at once. A stroke counts once wherever it covers, however often it crosses itself.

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

MORE, SIMPLER, ERASE, KEEP, BLANK = "more", "simpler", "erase", "keep", "blank"
KINDS = (MORE, SIMPLER, ERASE, KEEP, BLANK)
DETAIL_KINDS = (MORE, SIMPLER)  # the strokes that move the detail and smoothing levels
CUT_KINDS = (KEEP, BLANK)  # the strokes that move a blank background's cut

# The range of the detail: a region under strokes may be at most 16 times smaller than the page's own smallest, and need
# be at most 8 times larger; each step is a factor of 2. At Medium, 16 times smaller is about where the brush's width
# (no region thinner than the paintbrush, at every level) stops anything finer, so further steps would not show.
MOST_DETAIL = 16
LEAST_DETAIL = 8
STEP = 2

# The range in steps from the page's own level, as ``PageModel.detail_areas`` holds them: -3 to +4.
MOST_STEPS = round(math.log2(MOST_DETAIL))
LEAST_STEPS = -round(math.log2(LEAST_DETAIL))

# The range of the smoothing, in steps from the page's own: down to no vote at all, up to twice its reach. A longer
# reach is slower and starts to merge what the picture shows apart.
LEAST_SMOOTHING, MOST_SMOOTHING = -4, 2

# How many steps a stroke moves each, at most; and by default (strokes kept from before strengths read so).
MAX_STRENGTH = 3
DEFAULT_STRENGTH = 1

# The largest brush, as a share of the picture's long edge: half of it, a stroke wider than the picture.
MAX_RADIUS = 0.5

# Points are drawn to 1/16 px (OpenCV's fixed-point ``shift``), so a stroke lands in the same place at every size.
_SHIFT = 4


@dataclass(frozen=True)
class DetailStroke:
    """One stroke: its ``kind`` (one of ``KINDS``), its brush's ``radius`` as a share of the
    picture's long edge, its ``points``, (x, y) each as shares of the picture's width and height (a stroke of one point
    is a dab), and how many steps it moves the detail (``regions``) and the smoothing (``smoothing``), 0 to
    ``MAX_STRENGTH`` each; the eraser's, the keep and blank strokes' strengths mean nothing.

    Raises ValueError for a kind there isn't, a radius not above 0 and at most ``MAX_RADIUS``, no points, a point off
    the picture, or a strength that isn't a whole number from 0 to ``MAX_STRENGTH``.
    """

    kind: str
    radius: float
    points: tuple[tuple[float, float], ...]
    regions: int = DEFAULT_STRENGTH
    smoothing: int = DEFAULT_STRENGTH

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
        for strength in (self.regions, self.smoothing):
            if isinstance(strength, bool) or not isinstance(strength, int) or not 0 <= strength <= MAX_STRENGTH:
                raise ValueError(f"a stroke's strengths are whole steps from 0 to {MAX_STRENGTH}")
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
    step: Callable[[np.ndarray, DetailStroke], np.ndarray],
    moves: Callable[[DetailStroke], bool] = lambda stroke: True,
    kinds: tuple[str, ...] = DETAIL_KINDS,
) -> np.ndarray:
    """``base``, each pixel's level as the app chose it (HxW, the page's size), moved by ``strokes`` in the order they
    were painted: ``step(levels, stroke)`` gives the levels a stroke of ``kinds`` makes of those it covers, clamped to
    the range; an ``ERASE`` stroke puts back ``base``'s. A stroke of other kinds, or one ``moves`` says moves nothing,
    is passed over. Returns a new array."""
    levels = base.copy()
    h, w = base.shape[:2]
    for stroke in strokes:
        if stroke.kind != ERASE and (stroke.kind not in kinds or not moves(stroke)):
            continue
        found = footprint(stroke, (w, h))
        if found is None:
            continue
        rows, cols, mask = found
        box = levels[rows, cols]  # a view: writing it writes ``levels``
        box[mask] = base[rows, cols][mask] if stroke.kind == ERASE else step(box[mask], stroke)
    return levels


def weights_with_strokes(strokes, base: np.ndarray, unit: int) -> np.ndarray:
    """``base``, the eighths each pixel counts toward its region's area (HxW uint8, see ``regions.weight_map``; ``unit``
    of them a whole count), moved by ``strokes`` (see ``apply_strokes``): each of a stroke's ``regions`` steps doubles
    or halves them, within ``unit // LEAST_DETAIL`` (at least 1) and ``unit * MOST_DETAIL``. Returns a new array."""
    top, bottom = unit * MOST_DETAIL, max(1, unit // LEAST_DETAIL)

    def step(weights: np.ndarray, stroke: DetailStroke) -> np.ndarray:
        factor = STEP ** stroke.regions
        if stroke.kind == MORE:
            # Never below what it was, should it lie past the top.
            return np.maximum(np.minimum(weights.astype(np.uint32) * factor, top), weights).astype(np.uint8)
        return np.minimum(np.maximum(weights // factor, bottom), weights).astype(np.uint8)

    return apply_strokes(strokes, np.asarray(base, dtype=np.uint8), step, lambda stroke: stroke.regions > 0)


def _stepped(levels: np.ndarray, steps: int, least: int, most: int) -> np.ndarray:
    """``levels`` moved ``steps`` (up if positive), clamped to ``least``..``most`` but never past where they were."""
    moved = np.clip(levels.astype(np.int16) + steps, least, most)
    kept = np.maximum(moved, levels) if steps > 0 else np.minimum(moved, levels)
    return kept.astype(np.int8)


def levels_with_strokes(strokes, base: np.ndarray) -> np.ndarray:
    """``base``, each pixel's detail level in steps from the page's own (HxW int8, as ``PageModel.detail_areas``),
    moved by each stroke's ``regions`` steps, within ``LEAST_STEPS`` and ``MOST_STEPS`` (see ``apply_strokes``).
    Returns a new array."""

    def step(levels: np.ndarray, stroke: DetailStroke) -> np.ndarray:
        steps = stroke.regions if stroke.kind == MORE else -stroke.regions
        return _stepped(levels, steps, LEAST_STEPS, MOST_STEPS)

    return apply_strokes(strokes, np.asarray(base, dtype=np.int8), step, lambda stroke: stroke.regions > 0)


def smoothing_with_strokes(strokes, size: tuple[int, int]) -> np.ndarray | None:
    """Each pixel's smoothing level on a page ``size`` (width, height), in steps from the page's own (HxW int8): a
    ``MORE`` stroke's ``smoothing`` steps down, a ``SIMPLER`` one's up, within ``LEAST_SMOOTHING`` and
    ``MOST_SMOOTHING``, the eraser back to 0. None where every pixel is at 0."""
    w, h = size

    def step(levels: np.ndarray, stroke: DetailStroke) -> np.ndarray:
        steps = -stroke.smoothing if stroke.kind == MORE else stroke.smoothing
        return _stepped(levels, steps, LEAST_SMOOTHING, MOST_SMOOTHING)

    if not any(stroke.kind in DETAIL_KINDS and stroke.smoothing > 0 for stroke in strokes):
        return None
    levels = apply_strokes(strokes, np.zeros((h, w), dtype=np.int8), step, lambda stroke: stroke.smoothing > 0)
    return levels if levels.any() else None


def cut_with_strokes(strokes, kept: np.ndarray) -> np.ndarray:
    """``kept``, the subject the app cut out on a page (HxW bool), moved by ``strokes`` in the order they were painted: a
    ``KEEP`` stroke adds what it covers, a ``BLANK`` one takes it away, an ``ERASE`` one puts back ``kept``'s. Returns
    a new array."""

    def step(box: np.ndarray, stroke: DetailStroke) -> np.ndarray:
        return np.full(box.shape, stroke.kind == KEEP)

    return apply_strokes(strokes, np.asarray(kept, dtype=bool), step, kinds=CUT_KINDS)


def reach_quarters(levels: np.ndarray) -> np.ndarray:
    """How far the edge vote reaches at each pixel, in quarters of its reach (HxW uint8), from its smoothing ``levels``:
    a quarter less for each step down (0 at ``LEAST_SMOOTHING``), half more for each step up (8 at ``MOST_SMOOTHING``)."""
    levels = np.asarray(levels, dtype=np.int16)
    return np.where(levels < 0, 4 + levels, 4 + 2 * levels).clip(0, 4 + 2 * MOST_SMOOTHING).astype(np.uint8)


def levels_of(weights: np.ndarray, unit: int) -> np.ndarray:
    """Each pixel's detail level in steps from the page's own, from the eighths it counts (``weights``, HxW uint8;
    ``unit`` of them a whole count): log2 of the count, rounded. HxW int8."""
    return np.rint(np.log2(np.asarray(weights, dtype=np.float32) / unit)).astype(np.int8)
