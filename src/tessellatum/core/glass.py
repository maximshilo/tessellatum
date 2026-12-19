"""Stained glass: a page whose every region is a piece of glass a glazier can cut.

A page's regions come out of the picture with the shapes it has. Sheet glass is cut along straight or gently curved
lines that run from edge to edge of the piece, so a piece is cuttable when it has no deep inside curve, no inside
corner a score line can't turn, and no hole: a ring of glass round another piece can't be cut from one sheet. Glass
designers' own fix for a piece that fails is to cut it in two and put a lead line across the cut (the cut becomes one
more line of the pattern), and that is what this stage does once the regions are made (see ``pipeline``):

1. a piece with a *deep inside curve* (a concavity of its outline deeper than ``CuttingRules.deep_ratio`` of its
   opening, and at least ``deep_min_px`` deep) gets a straight line from the deepest point of the curve to the
   outline beyond it, the shortest that stays inside the piece;
2. a piece with a *ring* (a hole, whatever fills it) gets two lines from the hole to the outline, on either side of it,
   so that no piece is left a C round the hole, which a map of pieces can't hold;
3. each cut is kept only if both its parts keep the smallest piece's area (``CuttingRules.min_area_px``), and the parts
   are looked at again, up to ``MAX_CUTS`` times for each piece of the page.

A line across a piece cuts between two regions of one color: they stay two pieces, each its own region, and the page
draws a line between them as it does between any two regions. Pixels in no region (line art's ink, a background left
blank) are no part of a piece, and a hole they make is a hole.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from tessellatum.core.page_facts import GLASS_WASTE_PCT

# The most cuts made of one piece of the page, parts and parts of parts together: a piece that still fails after them
# is left as it is, the rest of what the craft needs to be told by the painter.
MAX_CUTS = 12
# How much more glass than the pieces take to buy, for what the cuts leave: 20 to 30 % is usual for a pattern with curves.
WASTE_PCT = GLASS_WASTE_PCT
# How far from a concavity's deepest point, in mm, a cut may end on the outline (nearer is the same concavity's own
# side, which a cut there would not separate).
_NEAR_MM = 3.0
# An inside curve shallower than this, in mm, is a wiggle of the outline, not a curve a glass cutter must work round.
DEEP_MIN_MM = 5.0
# Contour points tried as the end of a cut, nearest first, and per side of a ring.
_ENDS_TRIED = 800
_RING_POINTS = 120
_OUTLINE_POINTS = 240
_RING_PAIRS_TRIED = 600
# A piece of the cut off by its line that is smaller than this, in pixels, is a speck the line leaves beside its end.
_SPECK_PX = 12
# The most ways of cutting a piece tried, when the best leaves a part smaller than the smallest piece.
_OPTIONS = 16


@dataclass(frozen=True)
class CuttingRules:
    """What a piece of glass must meet to be cut, on the page's pixels.

    ``min_area_px``: the smallest piece, whole pixels. ``deep_ratio``: how deep an inside curve may be as a share of
    its opening (0.5: no deeper than half as deep as it is wide); ``deep_min_px``: curves shallower than this are
    wiggles, not curves. ``near_px``: how close to a concavity's deepest point a cut may end.
    """

    min_area_px: int
    deep_ratio: float
    deep_min_px: float
    near_px: float


def rules_for(min_area_px: float, px_per_mm: float, deepest_curve: float, deep_min_mm: float = DEEP_MIN_MM
              ) -> CuttingRules:
    """The rules for a page printed at ``px_per_mm``: pieces of at least ``min_area_px``, inside curves no deeper than
    ``deepest_curve`` of their opening once they are ``deep_min_mm`` deep."""
    return CuttingRules(
        min_area_px=max(1, int(round(min_area_px))), deep_ratio=float(deepest_curve),
        deep_min_px=float(deep_min_mm) * px_per_mm, near_px=_NEAR_MM * px_per_mm,
    )


@dataclass(frozen=True)
class GlassFacts:
    """What a page of glass tells to the glazier: its ``pieces``, in ``glasses`` colors of glass; the area of the pieces
    (``piece_cm2``) and what to buy of it with the waste allowance (``buy_cm2``), each glass's too (``color_cm2``, to
    buy, in legend order); and the lead to cut and fit (``lead_mm``: every line once, and the panel's edge)."""

    pieces: int
    glasses: int
    piece_cm2: float
    buy_cm2: float
    lead_mm: float
    color_cm2: tuple[float, ...]


def glass_facts(region_id_map: np.ndarray, region_color: np.ndarray, strokes, size: tuple[int, int], px_per_mm: float,
                colors: int, waste_pct: float = WASTE_PCT) -> GlassFacts:
    """The facts of the page of ``region_id_map`` (each region's glass ``region_color[id]``, -1 in none), ``colors`` legend
    glasses, its lines ``strokes`` (see ``PageModel.strokes``), on paper at ``px_per_mm``: arithmetic on one pass over
    the map. The glass to buy is the pieces' area and ``waste_pct`` more, for what the cuts leave."""
    ids = np.asarray(region_id_map)
    inside = ids >= 0
    areas = np.bincount(ids[inside].ravel()) if inside.any() else np.zeros(0, dtype=np.int64)
    present = np.flatnonzero(areas)
    cm2 = 1.0 / (px_per_mm * px_per_mm * 100.0)
    color_of = np.asarray(region_color, dtype=np.int64)[present]
    count = max(int(colors), int(color_of.max()) + 1 if color_of.size else 0)
    per_color = np.bincount(color_of, weights=areas[present], minlength=count)[:colors] * cm2
    keep = 1.0 + max(0.0, waste_pct) / 100.0
    width, height = size
    lead_px = 2.0 * (width + height)  # the panel's edge is leaded too
    for stroke in strokes:
        if len(stroke) < 2:
            continue
        x, y = stroke[:, 0], stroke[:, 1]
        if (x <= 0.5).all() or (x >= width - 1.5).all() or (y <= 0.5).all() or (y >= height - 1.5).all():
            continue  # along the page's edge: counted with it
        lead_px += float(np.hypot(*np.diff(stroke, axis=0).T).sum())
    return GlassFacts(
        pieces=int(present.size), glasses=int(np.count_nonzero(per_color)), piece_cm2=float(areas.sum()) * cm2,
        buy_cm2=float(areas.sum()) * cm2 * keep, lead_mm=lead_px / px_per_mm, color_cm2=tuple(float(a) * keep for a in per_color),
    )


def color_code(index: int) -> str:
    """The code of glass color ``index`` (from 0), as a pattern letters it: A to Z, then AA, AB ..."""
    code, index = "", index + 1
    while index:
        index, rest = divmod(index - 1, 26)
        code = chr(65 + rest) + code
    return code


def piece_order(region_id_map: np.ndarray) -> dict[int, int]:
    """Each region's piece number, from 1: the order the pieces are met reading the page like a book, by the first
    pixel of each, so a cut piece is numbered beside its neighbors and not after the last."""
    flat = np.asarray(region_id_map).ravel()
    ids, first = np.unique(flat[flat >= 0], return_index=True)
    inside = np.flatnonzero(flat >= 0)
    order = np.argsort(inside[first], kind="stable")
    return {int(ids[k]): number for number, k in enumerate(order, start=1)}


def _boxes(ids: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """The box (x0, y0, x1, y1) round each region of ``ids``, found in one pass over it."""
    flat = ids.ravel()
    inside = np.flatnonzero(flat >= 0)
    if not inside.size:
        return {}
    labels = flat[inside]
    order = np.argsort(labels, kind="stable")
    labels, where = labels[order], inside[order]
    ys, xs = np.divmod(where, ids.shape[1])
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]])
    top, bottom = np.minimum.reduceat(ys, starts), np.maximum.reduceat(ys, starts)
    left, right = np.minimum.reduceat(xs, starts), np.maximum.reduceat(xs, starts)
    return {
        int(labels[start]): (int(l), int(t), int(r) + 1, int(b) + 1)
        for start, l, t, r, b in zip(starts, left, top, right, bottom)
    }


def _fault_info(mask: np.ndarray, rules: CuttingRules):
    """What keeps a piece (``mask``, uint8, in a box padded by a pixel or two) from being cut: its deep inside curves
    (each (start, end, deepest, depth) of the outline's points) and whether it rings a hole, with the contours."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return [], False, None
    rows = hierarchy[0]
    holes = any(row[3] != -1 for row in rows)
    outer_index = max((i for i in range(len(contours)) if rows[i][3] == -1), key=lambda i: len(contours[i]))
    outer = contours[outer_index]
    deep = []
    if len(outer) >= 5:
        hull = cv2.convexHull(outer, returnPoints=False)
        try:
            defects = cv2.convexityDefects(outer, hull)
        except cv2.error:
            defects = None
        if defects is not None:
            points = outer[:, 0, :]
            for start, end, far, d in defects.reshape(-1, 4):
                depth = d / 256.0
                opening = float(np.hypot(*(points[start] - points[end])))
                if depth >= rules.deep_min_px and depth >= rules.deep_ratio * max(opening, 1.0):
                    deep.append((int(start), int(end), int(far), depth))
    return deep, holes, (contours, rows, outer_index)


def _inside(mask: np.ndarray, p, q) -> bool:
    """Whether the straight line from ``p`` to ``q`` runs through the piece's pixels only."""
    n = int(max(abs(int(q[0]) - int(p[0])), abs(int(q[1]) - int(p[1])))) + 1
    xs = np.linspace(p[0], q[0], n).round().astype(int)
    ys = np.linspace(p[1], q[1], n).round().astype(int)
    return bool(mask[ys, xs].all())


def _cut_options(mask: np.ndarray, info, deep, holes: bool, rules: CuttingRules):
    """The ways to cut the piece, best first, each a list of lines ((x, y), (x, y)) that run inside the piece.

    Across a ring: two lines from the hole to the outline, the shortest, far apart round the hole. For an inside curve:
    one line from its deepest point to the outline beyond the curve, the shortest first, for the deepest curve and then
    for each other. At most ``_OPTIONS`` of them, the caller keeps the first that leaves both parts big enough."""
    contours, rows, outer_index = info
    outer = contours[outer_index][:, 0, :]
    n = len(outer)
    if holes:
        hole = max((contours[i] for i in range(len(contours)) if rows[i][3] != -1), key=len)[:, 0, :]
        a = hole[:: max(1, len(hole) // _RING_POINTS)]
        b = outer[:: max(1, n // _OUTLINE_POINTS)]
        d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
        along = np.arange(len(a))
        firsts = 0
        for flat in np.argsort(d, axis=None)[:_RING_PAIRS_TRIED]:
            i, j = (int(v) for v in np.unravel_index(flat, d.shape))
            if not _inside(mask, a[i], b[j]):
                continue
            far = np.minimum((along - i) % len(a), (i - along) % len(a)) >= len(a) / 3
            d2 = np.where(far[:, None], d, np.inf)
            for flat2 in np.argsort(d2, axis=None)[:_RING_PAIRS_TRIED]:
                i2, j2 = (int(v) for v in np.unravel_index(flat2, d2.shape))
                if np.isfinite(d2[i2, j2]) and _inside(mask, a[i2], b[j2]):
                    yield [(a[i], b[j]), (a[i2], b[j2])]
                    break
            firsts += 1
            if firsts >= _OPTIONS:
                return
        return
    shown = 0
    for start, end, far, _depth in sorted(deep, key=lambda t: -t[3]):
        p = outer[far]
        index = np.arange(n)
        in_arc = ((index - start) % n) <= ((end - start) % n)
        close = np.minimum((index - far) % n, (far - index) % n) < rules.near_px
        candidates = np.flatnonzero(~in_arc & ~close)
        if candidates.size == 0:
            continue
        distance = np.hypot(outer[candidates, 0] - p[0], outer[candidates, 1] - p[1])
        ends: list[int] = []  # the outline points a line has been offered to, so that the next is somewhere else
        for k in np.argsort(distance)[:_ENDS_TRIED]:
            at = int(candidates[k])
            if any(min((at - e) % n, (e - at) % n) < 2 * rules.near_px for e in ends):
                continue
            q = outer[at]
            if _inside(mask, p, q):
                ends.append(at)
                yield [(p, q)]
                shown += 1
                if shown >= _OPTIONS:
                    return


def _cut_piece(mask: np.ndarray, lines, min_area_px: int) -> np.ndarray | None:
    """The piece ``mask`` (uint8) cut along ``lines``: HxW int8, 1 for the first part and 2 for the second (0 outside the
    piece), or None unless the lines part it into exactly two, each of at least ``min_area_px``. A line's own pixels,
    and the specks of a few pixels it leaves cut off beside its ends, go to the side nearest them."""
    line = np.zeros_like(mask)
    for p, q in lines:
        cv2.line(line, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), 1, 1, lineType=cv2.LINE_8)
    parts = mask & (1 - line)
    count, labeled = cv2.connectedComponents(parts, connectivity=4)
    areas = np.bincount(labeled.ravel(), minlength=count)
    parts_found = [i for i in range(1, count) if areas[i] >= _SPECK_PX]
    if len(parts_found) != 2 or any(areas[i] < min_area_px for i in parts_found):
        return None
    out = np.zeros(mask.shape, dtype=np.int8)
    out[labeled == parts_found[0]] = 1
    out[labeled == parts_found[1]] = 2
    loose = (mask == 1) & (out == 0)
    grow = np.ones((3, 3), np.uint8)
    for _ in range(_SPECK_PX):
        if not loose.any():
            break
        near_one = cv2.dilate((out == 1).astype(np.uint8), grow).astype(bool)
        near_two = cv2.dilate((out == 2).astype(np.uint8), grow).astype(bool)
        out[loose & near_two & ~near_one] = 2
        out[loose & near_one] = 1
        loose = (mask == 1) & (out == 0)
    out[loose] = 1
    return out


def cuttable(
    region_id_map: np.ndarray,
    region_color: np.ndarray,
    rules: CuttingRules,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """``region_id_map`` with every piece that can't be cut from a sheet of glass cut in two, a line across each cut.

    Returns the HxW int32 map, the color of each of its regions (a piece cut keeps its color, and each new piece takes
    the next id) and the number of cuts made. Pieces that pass are left as they are, and so is one whose cut would
    leave a part smaller than ``rules.min_area_px``. ``check_cancelled``, if given, is called before each piece is
    looked at, and stops the stage by raising.
    """
    ids = np.array(region_id_map, dtype=np.int32, copy=True)
    colors = [int(c) for c in region_color]
    boxes = _boxes(ids)
    next_id = max(len(colors), (max(boxes) + 1) if boxes else 0)
    height, width = ids.shape
    cuts = 0
    pad = 2
    for first in sorted(boxes):
        if check_cancelled is not None:
            check_cancelled()
        queue = [first]
        tries = 0
        while queue and tries < MAX_CUTS:
            piece = queue.pop()
            box = boxes.get(piece)
            if box is None:
                continue
            x0, y0 = max(0, box[0] - pad), max(0, box[1] - pad)
            x1, y1 = min(width, box[2] + pad), min(height, box[3] + pad)
            mask = (ids[y0:y1, x0:x1] == piece).astype(np.uint8)
            deep, holes, info = _fault_info(mask, rules)
            if not deep and not holes:
                continue
            tries += 1
            parts = None
            for lines in _cut_options(mask, info, deep, holes, rules):
                parts = _cut_piece(mask, lines, rules.min_area_px)
                if parts is not None:
                    break
            if parts is None:
                continue
            window = ids[y0:y1, x0:x1]
            window[parts == 2] = next_id
            colors.append(colors[piece])
            for part_id in (piece, next_id):
                ys, xs = np.nonzero(window == part_id)
                boxes[part_id] = (int(xs.min()) + x0, int(ys.min()) + y0, int(xs.max()) + 1 + x0, int(ys.max()) + 1 + y0)
            queue += [piece, next_id]
            next_id += 1
            cuts += 1
    return ids, np.asarray(colors, dtype=region_color.dtype if region_color.size else np.int32), cuts


def failing_pieces(region_id_map: np.ndarray, rules: CuttingRules) -> np.ndarray:
    """The ids of the pieces of ``region_id_map`` that can't be cut from a sheet as they are: those with a deep inside
    curve or a ring (see the module's text). A page's pieces smaller than the smallest or narrower than the brush are
    no concern of this: the regions stage keeps them out."""
    ids = np.asarray(region_id_map, dtype=np.int32)
    height, width = ids.shape
    failing = []
    for piece, (x0, y0, x1, y1) in sorted(_boxes(ids).items()):
        x0, y0, x1, y1 = max(0, x0 - 2), max(0, y0 - 2), min(width, x1 + 2), min(height, y1 + 2)
        deep, holes, _info = _fault_info((ids[y0:y1, x0:x1] == piece).astype(np.uint8), rules)
        if deep or holes:
            failing.append(piece)
    return np.asarray(failing, dtype=np.int32)
