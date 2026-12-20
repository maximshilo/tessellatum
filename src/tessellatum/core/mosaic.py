"""Mosaic tiles laid along the picture's edges: the page made of tiles of about one size instead of painted regions.

The page's regions, made with one tile as the brush, are the edges: they already follow the faces, the subject and a line
art's ink. Every tile lies inside one region and no tile crosses an edge. A direction field from the distance to the edges
turns each tile so a side runs along the nearest edge (the rows of a mosaic, its *andamento*), and Lloyd's algorithm, with
the Chebyshev metric in each tile's own turned frame (Hausner, "Simulating decorative mosaics", SIGGRAPH 2001: square
pyramids), settles the tiles to one size. Each tile takes the color of the legend nearest to its picture.

The result is a region map, one region per tile with a color each, so the numbers, the legend, the color guide, the
export and the edits that work on a region work on a tile.

Depends on NumPy, OpenCV and Numba only (plus ``core.color``), so that the benchmark can score it beside any version.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numba import njit

from tessellatum.core.color import bgr_to_lab, ciede2000

# Lloyd's iterations, and how far from its seed a tile's cell reaches (in tile sizes): past it the cell belongs to
# another seed of the region.
ITERATIONS = 10
REACH = 1.6
# A tile smaller than this share of the nominal tile is joined to the neighbor it shares most of its edge with, in the
# same region (a sliver an edge cut off a tile): the rows would show a stone no one would cut.
MIN_TILE_SHARE = 0.3
# The tiles in a face, as a share of the size elsewhere (a mosaic sets its finest stones in the faces).
FACE_TILE_SHARE = 0.5


@dataclass(frozen=True)
class TileLayout:
    """The tiles of a page: ``tile_id_map`` (HxW int32, -1 where the page has no region), ``region_of_tile`` (the region
    each tile lies in), ``sizes`` (each tile's nominal size in pixels, as laid out) and ``angles`` (the turn of its sides,
    radians, modulo a quarter turn)."""

    tile_id_map: np.ndarray
    region_of_tile: np.ndarray
    sizes: np.ndarray
    angles: np.ndarray


@njit(cache=True)
def _assign(seed_x, seed_y, cos_a, sin_a, inv_size, reach, region, ids, owner, best):
    """Every pixel's seed: the nearest, by the Chebyshev metric in the seed's own frame and size, among the seeds of
    its region within the seed's reach. Fills ``owner`` (-1 where none) and ``best``."""
    height, width = ids.shape
    owner[:, :] = -1
    best[:, :] = np.inf
    for k in range(seed_x.shape[0]):
        sx, sy, r = seed_x[k], seed_y[k], reach[k]
        x0, x1 = max(0, int(sx - r)), min(width, int(sx + r) + 2)
        y0, y1 = max(0, int(sy - r)), min(height, int(sy + r) + 2)
        ca, sa, inv, reg = cos_a[k], sin_a[k], inv_size[k], region[k]
        for y in range(y0, y1):
            for x in range(x0, x1):
                if ids[y, x] != reg:
                    continue
                dx, dy = x - sx, y - sy
                d = max(abs(dx * ca + dy * sa), abs(-dx * sa + dy * ca)) * inv
                if d < best[y, x]:
                    best[y, x] = d
                    owner[y, x] = k


def direction_field(region_id_map: np.ndarray, tile_px: float) -> tuple[np.ndarray, np.ndarray]:
    """The direction a tile's sides take at each pixel: along the nearest edge. Returns the angle (radians, a square's:
    modulo a quarter turn) and the edges (HxW bool)."""
    ids = region_id_map
    edge = np.zeros(ids.shape, np.uint8)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:, :] |= ids[1:, :] != ids[:-1, :]
    border = np.ones_like(edge)
    border[1:-1, 1:-1] = 0
    dist = cv2.distanceTransform(((edge | border) == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), tile_px / 3)
    gx = cv2.Sobel(dist, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dist, cv2.CV_32F, 0, 1, ksize=3)
    # The angles are a square's (modulo 90 degrees): averaged as 4x angle vectors, so that 0 and 90 agree.
    four = 4 * np.arctan2(gy, gx)
    c4 = cv2.GaussianBlur(np.cos(four), (0, 0), tile_px / 2)
    s4 = cv2.GaussianBlur(np.sin(four), (0, 0), tile_px / 2)
    return np.arctan2(s4, c4) / 4, edge.astype(bool)


def boxes_of(area: np.ndarray) -> list[tuple[int, int, int, int]]:
    """The (x, y, width, height) of each blob of ``area`` (HxW bool): the faces the pipeline found, as boxes again."""
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(area.astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in stats[i, :4]) for i in range(1, count)]


def fine_area(boxes, shape: tuple[int, int], margin: float = 0.2) -> np.ndarray:
    """HxW bool: the ellipses inscribed in ``boxes`` (x, y, width, height), each grown by ``margin`` of its size: where a
    mosaic sets its finest tiles, a face, without the corners of a box."""
    out = np.zeros(shape, np.uint8)
    for x, y, w, h in boxes:
        cv2.ellipse(out, (int(round(x + w / 2)), int(round(y + h / 2))),
                    (max(1, int(round(w / 2 * (1 + margin)))), max(1, int(round(h / 2 * (1 + margin))))), 0, 0, 360, 1, -1)
    return out.astype(bool)


def tile_sizes(shape: tuple[int, int], tile_px: float, fine_mask: np.ndarray | None, fine_share: float) -> np.ndarray:
    """The tile size at each pixel: ``tile_px``, and ``fine_share`` of it inside ``fine_mask``, in three steps (whole,
    in between, finest) over about a tile and a half, so the finer area fades into the rest as a mosaic's stones do."""
    size_map = np.full(shape, float(tile_px))
    if fine_mask is None or not fine_mask.any() or fine_share >= 1.0:
        return size_map
    soft = cv2.GaussianBlur(fine_mask.astype(np.float32), (0, 0), max(1.0, tile_px * 1.2))
    level = np.round(np.clip(soft * 2.0, 0.0, 1.0) * 2.0) / 2.0
    return np.maximum(2.0, tile_px * (1.0 - (1.0 - fine_share) * level))


def _first_seeds(ids: np.ndarray, size_map: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The seeds to start from: a jittered grid at each place's tile size (the fine grid where ``size_map`` is smaller),
    and one more for every region no grid point fell in, so that every region has a tile. Returns (x, y) and sizes."""
    height, width = ids.shape
    nominal = float(size_map.max())
    out_xy, out_size = [], []
    for size in np.unique(size_map):
        step = float(size)
        ys, xs = np.mgrid[step / 2:height:step, step / 2:width:step]
        xy = np.stack([xs.ravel(), ys.ravel()], 1) + rng.uniform(-step / 4, step / 4, (xs.size, 2))
        xy = np.clip(xy, 0, [width - 1, height - 1])
        ix, iy = xy[:, 0].astype(int), xy[:, 1].astype(int)
        keep = (size_map[iy, ix] == size) & (ids[iy, ix] >= 0)
        out_xy.append(xy[keep])
        out_size.append(np.full(int(keep.sum()), step))
    seeds = np.vstack(out_xy) if out_xy else np.zeros((0, 2))
    sizes = np.concatenate(out_size) if out_size else np.zeros(0)
    # A region with no seed: one at its middle pixel, at the tile size there.
    flat = ids.ravel()
    seeded = np.zeros(int(flat.max()) + 2, bool)
    if len(seeds):
        seeded[ids[seeds[:, 1].astype(int), seeds[:, 0].astype(int)] + 1] = True
    areas = np.bincount(flat[flat >= 0], minlength=int(flat.max()) + 1)
    lacking = [r for r in np.flatnonzero(areas) if not seeded[r + 1]]
    if lacking:
        order = np.argsort(flat, kind="stable")
        sorted_ids = flat[order]
        first = np.searchsorted(sorted_ids, np.asarray(lacking))
        middle = order[first + areas[np.asarray(lacking)] // 2]
        extra = np.stack([middle % width, middle // width], 1).astype(float)
        seeds = np.vstack([seeds, extra]) if len(seeds) else extra
        sizes = np.concatenate([sizes, size_map.ravel()[middle].astype(float)])
    return seeds, np.where(sizes > 0, sizes, nominal)


def _assignment(seeds: np.ndarray, sizes: np.ndarray, theta: np.ndarray, ids: np.ndarray):
    """The cells of ``seeds``: (owner map, the seeds' region, their angles)."""
    height, width = ids.shape
    sx = np.clip(seeds[:, 0], 0, width - 1)
    sy = np.clip(seeds[:, 1], 0, height - 1)
    region = ids[sy.astype(int), sx.astype(int)].astype(np.int32)
    angles = theta[sy.astype(int), sx.astype(int)].astype(np.float64)
    owner = np.empty(ids.shape, np.int32)
    best = np.empty(ids.shape, np.float32)
    _assign(sx.astype(np.float64), sy.astype(np.float64), np.cos(angles), np.sin(angles), 1.0 / sizes, REACH * sizes,
            region, ids, owner, best)
    return owner, region, angles


def lay_tiles(region_id_map: np.ndarray, tile_px: float, fine_mask: np.ndarray | None = None,
              fine_share: float = FACE_TILE_SHARE, seed: int = 0,
              check_cancelled: Callable[[], None] | None = None) -> TileLayout:
    """The tiles of the page ``region_id_map`` (its regions, -1 where it has none) with tiles ``tile_px`` wide, and
    ``fine_share`` of that where ``fine_mask`` (HxW bool) is set. Deterministic for a ``seed``."""
    ids = np.ascontiguousarray(region_id_map, dtype=np.int32)
    height, width = ids.shape
    rng = np.random.default_rng(seed)
    size_map = tile_sizes(ids.shape, tile_px, fine_mask, fine_share)
    theta, _edge = direction_field(ids, tile_px)
    seeds, sizes = _first_seeds(ids, size_map, rng)
    if len(seeds) == 0:
        return TileLayout(np.full(ids.shape, -1, np.int32), np.zeros(0, np.int32), np.zeros(0), np.zeros(0))
    yy, xx = np.indices(ids.shape)
    for _ in range(ITERATIONS):
        if check_cancelled is not None:
            check_cancelled()
        owner, region, _angles = _assignment(seeds, sizes, theta, ids)
        count_all = np.bincount(owner[owner >= 0], minlength=len(seeds)).astype(float)
        flat = owner.ravel()
        inside = flat >= 0
        cx = np.bincount(flat[inside], xx.ravel()[inside], len(seeds)) / np.maximum(count_all, 1)
        cy = np.bincount(flat[inside], yy.ravel()[inside], len(seeds)) / np.maximum(count_all, 1)
        moved = np.stack([cx, cy], 1)
        # A centroid outside its region (a bent cell) stays where it was; a seed with no pixels is dropped.
        landed = ids[np.clip(moved[:, 1], 0, height - 1).astype(int), np.clip(moved[:, 0], 0, width - 1).astype(int)]
        keep = count_all > 0
        seeds = np.where((keep & (landed == region))[:, None], moved, seeds)[keep]
        sizes = sizes[keep]
    owner, region, angles = _assignment(seeds, sizes, theta, ids)
    # Pixels no seed of their region reached: a seed of their own (one per region and pass), then the nearest tile.
    for _ in range(4):
        left = (owner < 0) & (ids >= 0)
        if not left.any():
            break
        lefty, leftx = np.nonzero(left)
        regions_left, first = np.unique(ids[lefty, leftx], return_index=True)
        seeds = np.vstack([seeds, np.stack([leftx[first], lefty[first]], 1).astype(float)])
        sizes = np.concatenate([sizes, size_map[lefty[first], leftx[first]]])
        owner, region, angles = _assignment(seeds, sizes, theta, ids)
    left = (owner < 0) & (ids >= 0)
    if left.any():
        _, near = cv2.distanceTransformWithLabels(left.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        valid = owner >= 0
        lut = np.zeros(int(near.max()) + 1, np.int32)
        lut[near[valid]] = owner[valid]
        owner = np.where(valid, owner, np.where(ids >= 0, lut[near], -1)).astype(np.int32)
    owner = np.where(ids >= 0, owner, -1).astype(np.int32)
    owner, region, sizes, angles = _join_slivers(owner, region, sizes, angles)
    return TileLayout(owner, region.astype(np.int32), sizes, angles)


def _join_slivers(owner: np.ndarray, region: np.ndarray, sizes: np.ndarray, angles: np.ndarray):
    """``owner`` with every tile under ``MIN_TILE_SHARE`` of its nominal area joined to the neighbor in its region it
    shares most of its edge with, and the tiles numbered from 0 (returns the map, each tile's region, size and angle)."""
    n = len(region)
    areas = np.bincount(owner[owner >= 0], minlength=n).astype(float)
    small = np.flatnonzero((areas > 0) & (areas < MIN_TILE_SHARE * sizes * sizes))
    parent = np.arange(n)
    if len(small):
        pairs = []
        for a, b in ((owner[:, 1:], owner[:, :-1]), (owner[1:, :], owner[:-1, :])):
            differ = (a != b) & (a >= 0) & (b >= 0)
            pairs.append(np.stack([a[differ], b[differ]], 1))
        pairs = np.vstack(pairs)
        pairs = pairs[region[pairs[:, 0]] == region[pairs[:, 1]]]
        both = np.vstack([pairs, pairs[:, ::-1]])
        keys, counts = np.unique(both[:, 0].astype(np.int64) * n + both[:, 1], return_counts=True)
        owner_tile, other_tile = keys // n, keys % n
        for tile in small[np.argsort(areas[small])]:
            mine = owner_tile == tile
            if not mine.any():
                continue
            # The neighbor sharing most of the edge; joined only to a tile that isn't itself joined away.
            order = np.argsort(-counts[mine])
            for pick in other_tile[mine][order]:
                if parent[pick] == pick:
                    parent[tile] = pick
                    break
    for tile in range(n):  # resolve chains
        root = tile
        while parent[root] != root:
            root = parent[root]
        parent[tile] = root
    used = np.unique(parent[np.unique(owner[owner >= 0])])
    renumber = np.full(n, -1, np.int32)
    renumber[used] = np.arange(len(used), dtype=np.int32)
    joined = np.where(owner >= 0, renumber[parent[np.maximum(owner, 0)]], -1).astype(np.int32)
    return joined, region[used], sizes[used], angles[used]


def tile_colors(picture_bgr: np.ndarray, tile_id_map: np.ndarray, palette_bgr: np.ndarray) -> np.ndarray:
    """The legend color (an index into ``palette_bgr``) nearest to each tile's mean in the picture: tiles of one region
    can take different colors, so shading inside a region is kept by the tiles' colors."""
    n = int(tile_id_map.max()) + 1 if tile_id_map.size and tile_id_map.max() >= 0 else 0
    if n == 0:
        return np.zeros(0, np.int32)
    flat = tile_id_map.ravel()
    inside = flat >= 0
    count = np.maximum(np.bincount(flat[inside], minlength=n), 1)[:, None]
    sums = np.stack([np.bincount(flat[inside], picture_bgr[..., c].ravel()[inside].astype(float), n) for c in range(3)], 1)
    mean = (sums / count).round().astype(np.uint8)
    tile_lab = bgr_to_lab(mean)
    palette_lab = bgr_to_lab(np.asarray(palette_bgr, np.uint8))
    nearest = np.empty(n, np.int32)
    for start in range(0, n, 4096):  # the distance matrix in parts: tiles x colors x 3 floats
        part = tile_lab[start:start + 4096]
        nearest[start:start + 4096] = np.argmin(ciede2000(part[:, None, :], palette_lab[None, :, :]), axis=1)
    return nearest


def alignment(layout: TileLayout, region_id_map: np.ndarray, tile_px: float) -> float:
    """How the tiles sit to the edges: 1 = a side of the tile along the nearest edge, 0 = at 45 degrees (0.5 at random).
    The share is taken over the pixels on an edge (the prototype's measure, ``om_mosaic.alignment``)."""
    theta, edge = direction_field(region_id_map, tile_px)
    if not edge.any():
        return 1.0
    owner = layout.tile_id_map[edge]
    keep = owner >= 0
    tangent = theta[edge][keep] + math.pi / 2
    turn = layout.angles[owner[keep]]
    d = np.abs(((turn - tangent) + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    return float((1 - d / (math.pi / 4)).mean())
