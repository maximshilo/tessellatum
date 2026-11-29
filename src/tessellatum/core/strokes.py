"""The painter's detail strokes: where a page is to have more detail, or less, painted over the picture by hand.

A stroke is a round brush dragged through a list of points. ``MORE`` gives the pixels it covers the detail the faces
and subject get (see ``regions.weight_map`` and ``pipeline``); ``SIMPLER`` takes them out of it, and makes them count
a quarter toward their region's area, so the regions there are at least four times the smallest.

Strokes are kept in the picture's own frame, whatever size the page is made at: each point as a share of the
picture's width and height (0 to 1), the brush's radius as a share of its long edge. So the same strokes cover the
same part of the picture on a preview and on an export, and a project keeps them as they were painted.

Qt-free: NumPy and OpenCV only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

MORE, SIMPLER = "more", "simpler"
KINDS = (MORE, SIMPLER)

# The largest brush, as a share of the picture's long edge: half of it, a stroke wider than the picture.
MAX_RADIUS = 0.5

# Points are drawn to 1/16 px (OpenCV's fixed-point ``shift``), so a stroke lands in the same place at every size.
_SHIFT = 4


@dataclass(frozen=True)
class DetailStroke:
    """One stroke: its ``kind`` (``MORE`` or ``SIMPLER``), its brush's ``radius`` as a share of the picture's long
    edge, and its ``points``, (x, y) each as shares of the picture's width and height. A stroke of one point is a dab.

    Raises ValueError for a kind there isn't, a radius not above 0 and at most ``MAX_RADIUS``, no points, or a point
    off the picture.
    """

    kind: str
    radius: float
    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"a stroke is {' or '.join(KINDS)}, not {self.kind!r}")
        if not (isinstance(self.radius, (int, float)) and 0 < self.radius <= MAX_RADIUS):
            raise ValueError(f"a stroke's radius is a share of the picture above 0 and at most {MAX_RADIUS}")
        if not self.points:
            raise ValueError("a stroke has at least one point")
        points = tuple((float(x), float(y)) for x, y in self.points)
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for point in points for v in point):
            raise ValueError("a stroke's points lie on the picture, each a share of it from 0 to 1")
        object.__setattr__(self, "points", points)


def stroke_kinds(strokes, size: tuple[int, int]) -> np.ndarray:
    """Which stroke covers each pixel of a page ``size`` (width, height): HxW uint8, 0 for none, else 1 + the index in
    ``KINDS`` of the kind of the last stroke covering it. Later strokes paint over earlier ones."""
    w, h = size
    kinds = np.zeros((h, w), dtype=np.uint8)
    long_edge = max(w, h)
    scale = 1 << _SHIFT
    for stroke in strokes:
        value = 1 + KINDS.index(stroke.kind)
        radius = max(stroke.radius * long_edge, 0.5)
        # A point's share of the picture is its place on the page, with pixel centers at half-pixels.
        points = np.array(
            [(round((x * w - 0.5) * scale), round((y * h - 0.5) * scale)) for x, y in stroke.points], dtype=np.int32
        )
        r = round(radius * scale)
        for x, y in points:
            cv2.circle(kinds, (int(x), int(y)), r, value, -1, cv2.LINE_8, _SHIFT)
        if len(points) > 1:
            # A thick line with round caps sweeps the brush from point to point.
            thickness = max(1, round(2 * radius))
            for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
                cv2.line(kinds, (int(x0), int(y0)), (int(x1), int(y1)), value, thickness, cv2.LINE_8, _SHIFT)
    return kinds


def stroke_masks(strokes, size: tuple[int, int]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The pixels of a page ``size`` (width, height) the ``strokes`` ask more detail of, and those they ask less of:
    two HxW bool masks, each None where no pixel is so (see ``stroke_kinds``)."""
    if not strokes:
        return None, None
    kinds = stroke_kinds(strokes, size)
    more = kinds == 1 + KINDS.index(MORE)
    simpler = kinds == 1 + KINDS.index(SIMPLER)
    return (more if more.any() else None), (simpler if simpler.any() else None)
