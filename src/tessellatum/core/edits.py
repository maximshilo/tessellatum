"""The painter's region edits: a page's regions changed by hand, after the pipeline made them.

An edit names the regions it changes by points in the picture, never by their ids: the ids are handed out as a page is
made, and change with any setting, stroke or picture. Each point is a share of the picture's width and height (0 to
1), as the detail strokes' are (see ``strokes``), so an edit finds the same part of the picture on a preview, an export
and a page made again with other settings.

- ``RECOLOR`` (one point, a color): the region there is painted in the palette color nearest the color, if one is
  within the page's palette margin of it; otherwise the color is added to the palette, a color of its own. The region
  then joins the regions of its new color that it touches, so that no line divides one color.
- ``MERGE`` (two points): the region at the first joins the region at the second, in its color, and so do the regions
  of that color it touches. They have to touch, along an edge no printed ink lies on: two areas line art's ink parts
  stay two.
- ``SPLIT`` (a line of two points or more): the region the line cuts across is cut along it, each part a region of
  its own in the palette color nearest its own pixels in the picture. If the line cuts across more than one, the one
  most of the line lies in. Each part has to be one a brush can paint: as large as the page's smallest region, and
  mostly as wide as its brush, or the split isn't made. A part then joins the regions of its color it touches, but
  never the other parts of its own split, which the painter asked to have apart.
- ``CHANGE_COLOR`` (one point, a color): the legend color of the region there becomes the color, on every region that
  has it, its legend number kept -- unless the color is within the page's palette margin of another legend color, when
  the two merge instead (``EditOutcome.merged``), as two colors that close can't both be on a legend. A color the
  paints mix (``new_color``) is what they mix to nearest it. Nothing else moves: no region changes shape.
- ``MERGE_COLORS`` (two points): the legend color of the region at the first point joins the color of the region at
  the second, on every region that has it, and those regions join the regions of the color they touch, so that no line
  divides one color. The legend is a color shorter.

The edits are made in the order they were made by the painter, each on the page the ones before it left, and each one
comes back with an outcome (``EditOutcome``): made, or not, and why not -- no region at its point (it falls on a line
the page prints, or on lettering), its two points in one region already, regions that don't touch, or a point the
picture's framing leaves out (see ``framing``: kept, and made again when it's framed wider). A page made
again after a change of settings is a new page, so an edit that applied before may no longer, and one that didn't may
now: nothing is dropped. Edits never make a region thinner, so a page's brush rule holds after them.

Each edit made also comes back with its footprint (``Footprint``): the pixels it changed -- the region it recolored,
the region its merge joined to another, the region its split cut -- as they were when it was made, before the regions
of their color joined them. It is where the painter made the edit, for the eraser to find it by.

Qt-free: NumPy and OpenCV only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from tessellatum.core.color import bgr_to_lab, ciede2000

RECOLOR, MERGE, SPLIT = "recolor", "merge", "split"
CHANGE_COLOR, MERGE_COLORS = "change color", "merge colors"  # a legend color, on every region that has it
KINDS = (RECOLOR, MERGE, SPLIT, CHANGE_COLOR, MERGE_COLORS)
COLORED = (RECOLOR, CHANGE_COLOR)  # the kinds that carry a color
# How many points each kind holds, at least and at most.
_POINTS = {RECOLOR: (1, 1), MERGE: (2, 2), SPLIT: (2, 4096), CHANGE_COLOR: (1, 1), MERGE_COLORS: (2, 2)}
# A split's part is paintable if a brush, kept inside it, can reach at least this share of it.
PAINTABLE_SHARE = 0.5

# Why an edit was not made, as ``EditOutcome.reason`` says it.
NO_REGION = "no region"  # its point falls on printed ink or lettering, in no region
SAME_REGION = "same region"  # a merge's two points are in one region
NOT_TOUCHING = "not touching"  # a merge's two regions don't share an edge free of printed ink
NOT_DIVIDED = "not divided"  # a split's line cuts no region in two
TOO_SMALL = "too small"  # a split would leave a part smaller than the page's smallest region
TOO_THIN = "too thin"  # a split would leave a part a brush can't paint
OUTSIDE_FRAME = "outside the frame"  # a point of it lies outside the picture's framing (see ``framing``)
SAME_COLOR = "same color"  # a merge of colors' two points are in regions of one color
# How far off the picture a point may lie and still count as on it: a point on the frame's edge, carried there and back.
_ON_PICTURE = 1e-9


@dataclass(frozen=True)
class RegionEdit:
    """One edit: its ``kind`` (one of ``KINDS``), its ``points``, (x, y) each as shares of the picture's width and
    height, and for a recolor or a change of color the color, ``rgb``.

    Raises ValueError for a kind there isn't, the wrong number of points, a point off the picture, or a recolor or
    change of color without an 8-bit RGB color (or another kind with one).
    """

    kind: str
    points: tuple[tuple[float, float], ...]
    rgb: tuple[int, int, int] | None = None

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"an edit is {', '.join(KINDS)}, not {self.kind!r}")
        points = tuple((float(x), float(y)) for x, y in self.points)
        least, most = _POINTS[self.kind]
        if not least <= len(points) <= most:
            raise ValueError(f"a {self.kind} edit has {least} to {most} point(s)" if least != most
                             else f"a {self.kind} edit has {least} point(s)")
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for point in points for v in point):
            raise ValueError("an edit's points lie on the picture, each a share of it from 0 to 1")
        object.__setattr__(self, "points", points)
        if self.kind in COLORED:
            rgb = self.rgb
            if not (isinstance(rgb, (tuple, list)) and len(rgb) == 3
                    and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in rgb)):
                raise ValueError(f"a {self.kind}'s color is three whole numbers from 0 to 255")
            object.__setattr__(self, "rgb", tuple(int(v) for v in rgb))
        elif self.rgb is not None:
            raise ValueError(f"a {self.kind} edit has no color")


@dataclass(frozen=True)
class EditOutcome:
    """What became of an edit on a page: ``applied``, or not and ``reason`` why (``NO_REGION``, ``SAME_REGION``,
    ``NOT_TOUCHING``, ``NOT_DIVIDED``, ``TOO_SMALL``, ``TOO_THIN``, ``OUTSIDE_FRAME``, ``SAME_COLOR``); for an applied
    recolor, ``new_color`` if its color was added to the palette; for an applied change of color, ``merged`` if it was
    within the margin of another legend color and merged into it."""

    applied: bool
    reason: str | None = None
    new_color: bool = False
    merged: bool = False


@dataclass(frozen=True)
class Footprint:
    """The pixels an edit changed, on the region map it was made on: ``mask`` (bool) over the box whose top left is
    (``top``, ``left``)."""

    top: int
    left: int
    mask: np.ndarray

    def touches(self, pixels: np.ndarray) -> bool:
        """Whether any of ``pixels`` (a bool map of the region map's size) is one of the footprint's."""
        h, w = self.mask.shape
        return bool((pixels[self.top: self.top + h, self.left: self.left + w] & self.mask).any())

    def paint(self, pixels: np.ndarray) -> None:
        """Set the footprint's pixels in ``pixels`` (a bool map of the region map's size)."""
        h, w = self.mask.shape
        pixels[self.top: self.top + h, self.left: self.left + w] |= self.mask


@dataclass
class EditedRegions:
    """A page's regions after its edits (see ``apply_edits``): the region map, each region's color, the palette (the
    page's own, then the colors the recolors added, in the order added), and each edit's outcome and footprint (None
    for one not made), in order."""

    region_id_map: np.ndarray
    region_color: np.ndarray
    palette_bgr: np.ndarray
    outcomes: tuple[EditOutcome, ...]
    added: list[int] = field(default_factory=list)  # the palette indices the recolors added
    footprints: tuple[Footprint | None, ...] = ()
    changed: list[int] = field(default_factory=list)  # the palette indices a change of color gave another color


def pixel_at(point: tuple[float, float], size: tuple[int, int]) -> tuple[int, int]:
    """The pixel (x, y) of a page ``size`` (width, height) that ``point``, a share of the picture, falls in."""
    w, h = size
    return min(w - 1, max(0, int(point[0] * w))), min(h - 1, max(0, int(point[1] * h)))


def point_of(pixel: tuple[float, float], size: tuple[int, int]) -> tuple[float, float]:
    """The share of the picture at the middle of ``pixel`` (x, y) of a page ``size``: what an edit keeps."""
    w, h = size
    x, y = pixel
    return min(1.0, max(0.0, (x + 0.5) / w)), min(1.0, max(0.0, (y + 0.5) / h))


def apply_edits(
    edits: Sequence[RegionEdit],
    region_id_map: np.ndarray,
    region_color: np.ndarray,
    palette_bgr: np.ndarray,
    printed: np.ndarray | None = None,
    margin_de00: float = 0.0,
    new_color: Callable[[tuple[int, int, int]], tuple[int, int, int]] | None = None,
    picture_bgr: np.ndarray | None = None,
    min_area_px: int = 1,
    min_width_px: float = 1.0,
    keep_apart: bool = False,
) -> EditedRegions:
    """``edits`` made, in order, on a page's regions: ``region_id_map`` (HxW int, -1 in no region), ``region_color``
    (each region's palette index), ``palette_bgr`` (Kx3 uint8). ``printed`` (HxW bool) is the ink the page prints,
    which no merge crosses. A recolor takes a palette color within ``margin_de00`` (CIEDE2000) of its color, the
    nearest; otherwise its color is added, as ``new_color`` makes it (what the painter's paints mix to, say), or as it
    is. A split colors its parts from ``picture_bgr`` (the picture at the page's size; without it, each part keeps the
    region's color), and keeps each at least ``min_area_px`` and ``min_width_px`` wide (see ``SPLIT``). With
    ``keep_apart`` (a mosaic's tiles) no region joins another of its color it touches: a recolor changes one tile's
    color, a merge joins only the two regions it names. The arrays given are not changed: the ones returned are new
    where an edit changed them."""
    join = (lambda *_args, **_kwargs: None) if keep_apart else _join_same_color
    ids = region_id_map
    colors = region_color
    palette = palette_bgr
    added: list[int] = []
    changed: list[int] = []
    outcomes = []
    footprints: list[Footprint | None] = []
    if not edits:
        return EditedRegions(ids, colors, palette, (), added)
    ids = np.array(region_id_map, dtype=np.int32, copy=True)
    colors = np.array(region_color, dtype=np.int32, copy=True)
    palette = np.array(palette_bgr, dtype=np.uint8, copy=True).reshape(-1, 3)
    h, w = ids.shape
    free = None if printed is None else ~np.asarray(printed, dtype=bool)
    boxes = _Boxes(ids)
    for edit in edits:
        if len(footprints) < len(outcomes):
            footprints.append(None)  # the edit before wasn't made
        if not all(-_ON_PICTURE <= v <= 1 + _ON_PICTURE for point in edit.points for v in point):
            outcomes.append(EditOutcome(False, OUTSIDE_FRAME))
            continue
        if edit.kind == SPLIT:
            split = _split(ids, boxes, edit.points, min_area_px, min_width_px)
            if isinstance(split, str):
                outcomes.append(EditOutcome(False, split))
                continue
            region, parts = split
            footprints.append(_footprint(ids, boxes, parts))
            colors = _colored_parts(ids, boxes, colors, palette, region, parts, picture_bgr)
            for part in parts:
                join(ids, boxes, colors, part, free, apart=set(parts))
            outcomes.append(EditOutcome(True))
            continue
        at = [ids[y, x] for x, y in (pixel_at(p, (w, h)) for p in edit.points)]
        if any(r < 0 for r in at):
            outcomes.append(EditOutcome(False, NO_REGION))
            continue
        if edit.kind in (CHANGE_COLOR, MERGE_COLORS):
            color = int(colors[at[0]])
            if edit.kind == MERGE_COLORS:
                into = int(colors[at[1]])
                if into == color:
                    outcomes.append(EditOutcome(False, SAME_COLOR))
                    continue
            else:
                made = tuple(int(v) for v in (new_color(edit.rgb) if new_color is not None else edit.rgb))
                into = _color_within(palette, _colors_used(boxes, colors) - {color}, made, margin_de00)
                if into is None:
                    footprints.append(_footprint(ids, boxes, _regions_of(boxes, colors, color)))
                    palette[color] = made[::-1]
                    if color not in changed:
                        changed.append(color)
                    outcomes.append(EditOutcome(True))
                    continue
            regions = _regions_of(boxes, colors, color)
            footprints.append(_footprint(ids, boxes, regions))
            colors[regions] = into
            for region in regions:
                join(ids, boxes, colors, region, free)
            outcomes.append(EditOutcome(True, merged=edit.kind == CHANGE_COLOR))
            continue
        if edit.kind == RECOLOR:
            (region,) = at
            index, adding = _palette_index(palette, edit.rgb, margin_de00, new_color)
            is_new = adding is not None
            if is_new:
                palette = np.vstack([palette, np.array(adding[::-1], dtype=np.uint8)[None]])
                added.append(index)
            footprints.append(_footprint(ids, boxes, [region]))
            colors[region] = index
            join(ids, boxes, colors, region, free)
            outcomes.append(EditOutcome(True, new_color=is_new))
        elif edit.kind == MERGE:
            region, into = at
            if region == into:
                outcomes.append(EditOutcome(False, SAME_REGION))
                continue
            if into not in _touching(ids, boxes.box(region, 1), region, free):
                outcomes.append(EditOutcome(False, NOT_TOUCHING))
                continue
            footprints.append(_footprint(ids, boxes, [region]))
            boxes.join(ids, into, region)
            join(ids, boxes, colors, into, free)
            outcomes.append(EditOutcome(True))
    if len(footprints) < len(outcomes):
        footprints.append(None)
    return EditedRegions(ids, colors, palette, tuple(outcomes), added, tuple(footprints), changed)


def _footprint(ids: np.ndarray, boxes: "_Boxes", regions: list[int]) -> Footprint:
    """The pixels of ``regions`` as they are now: an edit's footprint."""
    top, bottom, left, right = None, None, None, None
    for region in regions:
        rows, cols = boxes.box(region)
        top = rows.start if top is None else min(top, rows.start)
        bottom = rows.stop if bottom is None else max(bottom, rows.stop)
        left = cols.start if left is None else min(left, cols.start)
        right = cols.stop if right is None else max(right, cols.stop)
    crop = ids[top:bottom, left:right]
    return Footprint(top, left, np.isin(crop, regions))


def _regions_of(boxes: "_Boxes", colors: np.ndarray, color: int) -> list[int]:
    """The regions there are now in ``color`` (a palette index)."""
    return [region for region in boxes.regions() if colors[region] == color]


def _colors_used(boxes: "_Boxes", colors: np.ndarray) -> set[int]:
    """The palette indices some region there is now has."""
    return {int(colors[region]) for region in boxes.regions()}


def _color_within(palette: np.ndarray, among: set[int], rgb: tuple[int, int, int], margin_de00: float) -> int | None:
    """The palette color of ``among`` (indices) nearest ``rgb`` if it is within ``margin_de00`` of it (CIEDE2000),
    else None."""
    if not among:
        return None
    among = sorted(among)
    target = bgr_to_lab(np.array(rgb[::-1], dtype=np.uint8)[None])
    de00 = ciede2000(target, bgr_to_lab(palette[among]))
    nearest = int(np.argmin(de00))
    return among[nearest] if float(de00[nearest]) <= margin_de00 else None


def _palette_index(
    palette: np.ndarray, rgb: tuple[int, int, int], margin_de00: float, new_color
) -> tuple[int, tuple[int, int, int] | None]:
    """The palette index a recolor to ``rgb`` takes, and the color (RGB) to add at that index, or None if it is one of
    the palette's."""
    if len(palette):
        target = bgr_to_lab(np.array(rgb[::-1], dtype=np.uint8)[None])
        de00 = ciede2000(target, bgr_to_lab(palette))
        nearest = int(np.argmin(de00))
        if float(de00[nearest]) <= margin_de00:
            return nearest, None
    made = tuple(int(v) for v in (new_color(rgb) if new_color is not None else rgb))
    if len(palette):
        exact = np.flatnonzero((palette == np.array(made[::-1], dtype=np.uint8)).all(axis=1))
        if exact.size:
            return int(exact[0]), None
    return len(palette), made


def _box(ids: np.ndarray, region: int, grow: int = 0) -> tuple[slice, slice]:
    """The rows and columns of the box round ``region``, ``grow`` pixels larger on every side (within the page)."""
    ys, xs = np.nonzero(ids == region)
    h, w = ids.shape
    return (slice(max(0, int(ys.min()) - grow), min(h, int(ys.max()) + 1 + grow)),
            slice(max(0, int(xs.min()) - grow), min(w, int(xs.max()) + 1 + grow)))


class _Boxes:
    """The box round each region of a region map, found once in one pass over it, then kept as the edits change the
    map, so that an edit looks only at the pixels round the regions it changes, never the whole page (``_box`` for
    each of them would, many times an edit)."""

    def __init__(self, ids: np.ndarray):
        self.shape = ids.shape
        h, w = ids.shape
        flat = ids.ravel()
        inside = flat >= 0
        labels = flat[inside]
        self._boxes: dict[int, list[int]] = {}
        if not labels.size:
            return
        count = int(labels.max()) + 1
        where = np.flatnonzero(inside)
        ys, xs = np.divmod(where, w)
        top = np.full(count, h, dtype=np.int64)
        bottom = np.full(count, -1, dtype=np.int64)
        left = np.full(count, w, dtype=np.int64)
        right = np.full(count, -1, dtype=np.int64)
        np.minimum.at(top, labels, ys)
        np.maximum.at(bottom, labels, ys)
        np.minimum.at(left, labels, xs)
        np.maximum.at(right, labels, xs)
        for region in np.flatnonzero(bottom >= 0).tolist():
            self._boxes[region] = [int(top[region]), int(bottom[region]) + 1, int(left[region]), int(right[region]) + 1]

    def __contains__(self, region: int) -> bool:
        return region in self._boxes

    def regions(self) -> list[int]:
        """The regions there are now, by id."""
        return list(self._boxes)

    def copy(self) -> "_Boxes":
        """Boxes of their own, to change without changing these."""
        other = _Boxes.__new__(_Boxes)
        other.shape = self.shape
        other._boxes = {region: list(box) for region, box in self._boxes.items()}
        return other

    def next_id(self) -> int:
        """An id after every region's: what a new region takes, as ``ids.max() + 1`` would give it."""
        return max(self._boxes, default=-1) + 1

    def box(self, region: int, grow: int = 0) -> tuple[slice, slice]:
        """``_box`` of ``region``, from the boxes kept."""
        top, bottom, left, right = self._boxes[region]
        h, w = self.shape
        return (slice(max(0, top - grow), min(h, bottom + grow)), slice(max(0, left - grow), min(w, right + grow)))

    def join(self, ids: np.ndarray, into: int, region: int) -> None:
        """``region`` made part of ``into``, in ``ids`` (in place) and in the boxes."""
        rows, cols = self.box(region)
        crop = ids[rows, cols]
        crop[crop == region] = into
        a, b = self._boxes[into], self._boxes.pop(region)
        self._boxes[into] = [min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3])]

    def fit(self, region: int, rows: slice, cols: slice, mask: np.ndarray) -> None:
        """``region``'s box made the box round ``mask``: where it is in the crop ``rows``, ``cols``, which holds all
        of it."""
        ys, xs = np.nonzero(mask)
        self._boxes[region] = [rows.start + int(ys.min()), rows.start + int(ys.max()) + 1,
                               cols.start + int(xs.min()), cols.start + int(xs.max()) + 1]


def touching(ids: np.ndarray, region: int, printed: np.ndarray | None = None) -> dict[int, int]:
    """The regions ``region`` shares an edge with (pixels side by side, not corner to corner), each with how many
    pixel edges they share: both pixels free of ``printed`` ink (HxW bool), if given. What a merge may join."""
    return _touching(ids, _box(ids, region, 1), region, None if printed is None else ~np.asarray(printed, dtype=bool))


def _touching(ids: np.ndarray, box: tuple[slice, slice], region: int, free: np.ndarray | None) -> dict[int, int]:
    """``touching``, with ``box`` the box round ``region`` a pixel larger, and ``free`` the pixels free of printed
    ink (or None for all)."""
    rows, cols = box
    crop = ids[rows, cols]
    ok = None if free is None else free[rows, cols]
    found: dict[int, int] = {}
    for a, b, ok_a, ok_b in (
        (crop[:, :-1], crop[:, 1:], None if ok is None else ok[:, :-1], None if ok is None else ok[:, 1:]),
        (crop[:-1, :], crop[1:, :], None if ok is None else ok[:-1, :], None if ok is None else ok[1:, :]),
    ):
        for mine, other, ok_mine, ok_other in ((a, b, ok_a, ok_b), (b, a, ok_b, ok_a)):
            pair = (mine == region) & (other != region) & (other >= 0)
            if ok_mine is not None:
                pair &= ok_mine & ok_other
            values, counts = np.unique(other[pair], return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist()):
                found[value] = found.get(value, 0) + count
    return found


def anchor(ids: np.ndarray, region: int) -> tuple[float, float]:
    """The point an edit names ``region`` by: its pixel farthest from its edges (the first of them in reading order),
    as a share of the picture, so that a page made again with other settings most likely has the same part of the
    picture there."""
    rows, cols = _box(ids, region)
    mask = np.zeros((rows.stop - rows.start + 2, cols.stop - cols.start + 2), dtype=np.uint8)
    mask[1:-1, 1:-1] = ids[rows, cols] == region
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    h, w = ids.shape
    return point_of((cols.start + int(x), rows.start + int(y)), (w, h))


def _join_same_color(
    ids: np.ndarray, boxes: _Boxes, colors: np.ndarray, region: int, free: np.ndarray | None,
    apart: set[int] = frozenset(),
) -> None:
    """``region`` and every region of its color it touches (see ``_touching``) made one, in place, and so on from
    those, until none of its color touches it; never with those in ``apart``."""
    if region not in boxes:
        return  # joined into another already
    while True:
        same = [r for r in _touching(ids, boxes.box(region, 1), region, free)
                if colors[r] == colors[region] and r not in apart]
        if not same:
            return
        for other in same:
            boxes.join(ids, region, other)


def split_line(points: Sequence[tuple[float, float]], size: tuple[int, int]) -> np.ndarray:
    """The pixels of a page ``size`` (width, height) a split's line runs through (HxW bool): from point to point, each
    step to a pixel beside the last, never only corner to corner, so the line parts what it runs across."""
    w, h = size
    line = np.zeros((h, w), dtype=np.uint8)
    pixels = np.array([pixel_at(point, size) for point in points], dtype=np.int32).reshape(-1, 1, 2)
    cv2.polylines(line, [pixels], False, 1, 1, cv2.LINE_4)
    return line.astype(bool)


def _split(ids: np.ndarray, boxes: _Boxes, points, min_area_px: int, min_width_px: float):
    """The region ``points``' line cuts across, made two or more regions in ``ids`` (in place): (the region, its
    parts' ids, the region's own first), or why not (``NOT_DIVIDED``, ``TOO_SMALL``, ``TOO_THIN``), ``ids`` left as
    it was."""
    h, w = ids.shape
    line = split_line(points, (w, h))
    under = ids[line]
    under = under[under >= 0]
    if not under.size:
        return NOT_DIVIDED
    values, counts = np.unique(under, return_counts=True)
    refused = None
    for region in values[np.argsort(-counts, kind="stable")].tolist():
        rows, cols = boxes.box(region, 1)
        mine = ids[rows, cols] == region
        cut = line[rows, cols] & mine
        count, pieces = cv2.connectedComponents((mine & ~cut).astype(np.uint8), connectivity=4)
        if count <= 2:
            continue  # the line runs into it, or along it, but leaves it whole
        pieces = _grown_over(pieces, cut)
        reason = _unpaintable(pieces, count - 1, min_area_px, min_width_px)
        if reason is not None:
            refused = refused or reason
            continue
        # The largest part keeps the region's id; the others take new ones, after every id there is.
        areas = np.bincount(pieces[mine], minlength=count)
        order = [int(i) for i in np.argsort(-areas[1:], kind="stable") + 1]
        first_new = boxes.next_id()
        crop = ids[rows, cols]
        parts = [region]
        for offset, piece in enumerate(order[1:]):
            crop[pieces == piece] = first_new + offset
            parts.append(first_new + offset)
        for part in parts:  # the region's own: its part, and any speck the line covered whole
            boxes.fit(part, rows, cols, crop == part)
        return region, parts
    return refused or NOT_DIVIDED


@dataclass(frozen=True)
class SplitPreview:
    """What a split along a line would do (``split_preview``): the region it would cut and its parts, labeled 1, 2, ...
    (0 for neither) over the box whose top left is (``top``, ``left``); or, ``region`` None, why it would be refused
    (``NOT_DIVIDED``, ``TOO_SMALL``, ``TOO_THIN``)."""

    region: int | None
    top: int = 0
    left: int = 0
    parts: np.ndarray | None = None
    reason: str | None = None


def region_boxes(ids: np.ndarray) -> _Boxes:
    """The box round each region of ``ids``: for ``split_preview`` to reuse while lines are drawn on one map."""
    return _Boxes(ids)


def split_preview(ids: np.ndarray, points, min_area_px: int = 1, min_width_px: float = 1.0,
                  boxes: _Boxes | None = None) -> SplitPreview:
    """What a split along ``points`` (shares of the page) would make of ``ids`` (left as it is), as ``apply_edits``
    makes it there: the same region cut into the same parts, or refused for the same reason. ``boxes``
    (``region_boxes(ids)``), if given, saves finding them again; it is left as it is too."""
    if len(points) < 2:
        return SplitPreview(None, reason=NOT_DIVIDED)
    ids = np.array(ids, dtype=np.int32, copy=True)
    boxes = _Boxes(ids) if boxes is None else boxes.copy()
    split = _split(ids, boxes, points, min_area_px, min_width_px)
    if isinstance(split, str):
        return SplitPreview(None, reason=split)
    region, parts = split
    top, bottom, left, right = ids.shape[0], 0, ids.shape[1], 0
    for part in parts:
        rows, cols = boxes.box(part)
        top, bottom = min(top, rows.start), max(bottom, rows.stop)
        left, right = min(left, cols.start), max(right, cols.stop)
    crop = ids[top:bottom, left:right]
    labels = np.zeros(crop.shape, dtype=np.int32)
    for number, part in enumerate(parts, start=1):
        labels[crop == part] = number
    return SplitPreview(region, top, left, labels)


def _grown_over(pieces: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """``pieces`` (labels, 0 for none) with each pixel of ``cut`` given to a piece beside it, the line's pixels
    shared out between the parts it runs between."""
    pieces = pieces.copy()
    left = cut.copy()
    while left.any():
        grown = False
        for dy, dx in ((-1, 0), (0, -1), (1, 0), (0, 1)):
            beside = np.zeros_like(pieces)
            src = pieces[max(0, dy): pieces.shape[0] + min(0, dy), max(0, dx): pieces.shape[1] + min(0, dx)]
            beside[max(0, -dy): pieces.shape[0] + min(0, -dy), max(0, -dx): pieces.shape[1] + min(0, -dx)] = src
            take = left & (beside > 0)
            if take.any():
                pieces[take] = beside[take]
                left &= ~take
                grown = True
        if not grown:
            break  # line pixels with no part beside them: a speck of the region the line covers whole
    return pieces


def _unpaintable(pieces: np.ndarray, count: int, min_area_px: int, min_width_px: float) -> str | None:
    """Why a split into ``pieces`` (1 to ``count``) can't be made, or None if every part can be painted."""
    radius = min_width_px / 2
    for piece in range(1, count + 1):
        mask = pieces == piece
        area = int(mask.sum())
        if area < min_area_px:
            return TOO_SMALL
        padded = np.pad(mask, 1).astype(np.uint8)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_5)
        fits = distance > radius
        if not fits.any():
            return TOO_THIN
        reach = max(1, round(radius))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
        painted = cv2.dilate(fits.astype(np.uint8), disk).astype(bool)[1:-1, 1:-1] & mask
        if painted.sum() < PAINTABLE_SHARE * area:
            return TOO_THIN
    return None


def _colored_parts(ids, boxes: _Boxes, colors, palette, region: int, parts: list[int], picture_bgr) -> np.ndarray:
    """``colors`` with a color for each of ``parts`` (new ids added at its end): the palette's nearest each part's
    own pixels in ``picture_bgr``, or the region's own without it."""
    colors = np.concatenate([colors, np.full(max(0, max(parts) + 1 - len(colors)), colors[region], dtype=colors.dtype)])
    if picture_bgr is None or not len(palette):
        return colors
    palette_lab = bgr_to_lab(palette)
    for part in parts:
        rows, cols = boxes.box(part)
        mask = ids[rows, cols] == part
        mean = picture_bgr[rows, cols][mask].reshape(-1, 3).mean(axis=0)
        lab = bgr_to_lab(np.clip(np.round(mean), 0, 255).astype(np.uint8)[None])
        colors[part] = int(np.argmin(ciede2000(lab, palette_lab)))
    return colors
