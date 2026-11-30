import math

import cv2
import numpy as np
import pytest

from tessellatum.core import ink as ink_module
from tessellatum.core import kernels
from tessellatum.core import regions as regions_module
from tessellatum.core.regions import (
    WEIGHT_UNIT,
    CornerRule,
    absorb_thin_parts,
    build_regions,
    corner_tips,
    extract_regions,
    weight_map,
)


def test_small_regions_get_merged_away():
    # A 20x20 field of color 0, with a single 2x2 speckle of color 1 in the middle.
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[9:11, 9:11] = 1

    region_id_map, region_color = build_regions(labels, num_colors=2, min_area_px=10)
    regions = extract_regions(region_id_map, region_color)

    # The speckle (area 4 < min_area_px 10) should have been merged into its
    # only neighbor, leaving a single region covering the whole image.
    assert len(regions) == 1
    assert regions[0].area == 400


def test_every_region_on_the_map_is_extracted_a_speck_a_pixel_wide_too():
    # The finest brush leaves regions a pixel wide -- a speck, a stroke -- whose outline encloses no area. Each still
    # gets its entry, with its label point on it, and so its number.
    ids = np.zeros((40, 60), dtype=np.int32)
    ids[10, 10] = 1  # a speck
    ids[20:35, 30] = 2  # a stroke a pixel wide
    ids[5:9, 40:44] = 3  # a square, which always had one
    for row in range(10):
        ids[25 + row, 45 + row] = 4  # a diagonal stroke

    regions = extract_regions(ids, np.arange(5, dtype=np.int32))

    assert [region.region_id for region in regions] == [0, 1, 2, 3, 4]
    assert [region.area for region in regions[1:]] == [1, 15, 16, 10]
    for region in regions:
        x, y = region.interior_point
        assert ids[y, x] == region.region_id and region.interior_radius >= 1.0


def test_large_regions_survive_merging():
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[:, 10:] = 1  # two equal halves, both well above threshold

    region_id_map, region_color = build_regions(labels, num_colors=2, min_area_px=10)
    regions = extract_regions(region_id_map, region_color)

    assert len(regions) == 2
    assert {r.area for r in regions} == {200, 200}


def test_a_region_in_the_detail_may_be_half_as_large():
    # A 5x5 speckle (25 px) in a field: under a smallest region of 40 px it merges away, unless it lies in the detail,
    # where it counts 50.
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[10:15, 10:15] = 1
    detail = np.zeros(labels.shape, dtype=bool)
    detail[5:20, 5:20] = True

    def speckle_kept(min_area_px, detail=None):
        ids, color = build_regions(labels, 2, min_area_px=min_area_px, detail=detail)
        return color[ids[12, 12]] == 1

    assert not speckle_kept(40)
    assert speckle_kept(40, detail)
    assert speckle_kept(50, detail)
    assert not speckle_kept(51, detail)


def test_a_region_partly_in_the_detail_counts_its_pixels_there_twice():
    # A 4x10 bar (40 px) whose last three columns (12 px) lie in the detail: it counts 52.
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[10:14, 10:20] = 1
    detail = np.zeros(labels.shape, dtype=bool)
    detail[5:25, 17:25] = True

    for min_area_px, kept in [(52, True), (53, False)]:
        ids, color = build_regions(labels, 2, min_area_px=min_area_px, detail=detail)
        assert (color[ids[11, 11]] == 1) == kept


def test_the_detail_decides_which_small_region_merges_first():
    # A 3x3 square (color 1) wrapped on three sides by a 16 px shape (color 2), in a field (color 0); the smallest
    # region is 20 px. Alone, the square is smaller and merges into the shape that wraps it, which then has 25 px and
    # stays. With the square in the detail it counts 18, so the shape merges first, into the field, and the square after.
    labels = np.zeros((25, 25), dtype=np.int32)
    labels[10:13, 10:13] = 1
    labels[9, 9:14] = 2
    labels[13, 9:17] = 2
    labels[10:13, 13] = 2
    assert (labels == 2).sum() == 16
    detail = np.zeros(labels.shape, dtype=bool)
    detail[10:13, 10:13] = True

    plain_ids, plain_color = build_regions(labels, 3, min_area_px=20)
    fine_ids, fine_color = build_regions(labels, 3, min_area_px=20, detail=detail)

    assert plain_color[plain_ids[11, 11]] == 2
    assert (fine_color[fine_ids] == 0).all()


def test_pixels_in_no_region_count_for_nothing_in_the_detail():
    # A 2x4 patch of color 0 (8 px; region 0, counting 16 in the detail) and a 5x6 block in no region, all in the detail;
    # the smallest region is 20 px. The block counts towards no region, so the patch still merges away.
    labels = np.ones((20, 20), dtype=np.int32)
    labels[2:4, 2:6] = 0
    labels[8:13, 8:14] = -1

    ids, color = build_regions(labels, 2, min_area_px=20, detail=np.ones(labels.shape, dtype=bool))

    assert (color[ids[ids >= 0]] == 1).all()
    assert (ids[8:13, 8:14] == -1).all()


def test_an_empty_detail_changes_nothing():
    labels = _blobby_labels(4, 6, shape=(60, 80))

    plain_ids, plain_color = build_regions(labels, 6, 60, 5.0)
    ids, color = build_regions(labels, 6, 60, 5.0, detail=np.zeros(labels.shape, dtype=bool))

    np.testing.assert_array_equal(ids, plain_ids)
    np.testing.assert_array_equal(color, plain_color)


def test_the_brush_is_the_same_in_the_detail():
    # A 3 px stripe, 120 px in all, well over the smallest region, still goes to its neighbors under a 5 px brush.
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[:, 19:22] = 1
    labels[:, 22:] = 2

    ids, color = build_regions(labels, 3, min_area_px=4, min_width_px=5.0, detail=np.ones(labels.shape, dtype=bool))

    assert sorted(color[np.unique(ids)]) == [0, 2]


def test_regions_have_valid_interior_points():
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[:, 15:] = 1

    region_id_map, region_color = build_regions(labels, num_colors=2, min_area_px=5)
    regions = extract_regions(region_id_map, region_color)

    for region in regions:
        x, y = region.interior_point
        assert 0 <= x < 30
        assert 0 <= y < 30
        assert region.interior_radius > 0


def _same_color_neighbor_pixels(region_id_map: np.ndarray, region_color: np.ndarray) -> int:
    """Pairs of 8-adjacent pixels in different regions of one color: 0 on a well-formed page."""
    ids = region_id_map.astype(np.int64)
    pairs = (
        (ids[:, :-1], ids[:, 1:]),
        (ids[:-1, :], ids[1:, :]),
        (ids[:-1, :-1], ids[1:, 1:]),
        (ids[:-1, 1:], ids[1:, :-1]),
    )
    return sum(
        int(np.count_nonzero(region_color[a[differ]] == region_color[b[differ]]))
        for a, b in pairs
        for differ in [(a != b) & (a >= 0) & (b >= 0)]
    )


def test_same_colored_neighbors_become_one_region():
    # Two halves of color 0 split by a column of color 1 too small to keep.
    # The column merges into the left half (a tie on shared boundary, broken
    # by region id), which then touches the right half in its own color.
    labels = np.zeros((20, 20), dtype=np.int32)
    labels[:, 10] = 1

    region_id_map, region_color = build_regions(labels, num_colors=2, min_area_px=25)
    regions = extract_regions(region_id_map, region_color)

    assert len(regions) == 1
    assert regions[0].area == 400
    assert _same_color_neighbor_pixels(region_id_map, region_color) == 0


def test_same_colored_neighbors_touching_only_diagonally_become_one_region():
    # `P` (color 2) merges into the big `A` region on its left, and its top
    # pixel then meets the `B` block, of A's color, at a corner only. Regions
    # are 8-connected, so that corner is a boundary between two same-colored
    # regions just as a shared edge would be.
    a = b = 0
    x, p = 1, 2
    labels = np.array(
        [
            [x, x, x, x, b, b, b],
            [a, a, a, p, x, b, b],
            [a, a, a, p, x, x, x],
            [a, a, a, p, x, x, x],
            [a, a, a, a, a, a, a],
        ],
        dtype=np.int32,
    )

    region_id_map, region_color = build_regions(labels, num_colors=3, min_area_px=4)
    regions = extract_regions(region_id_map, region_color)

    assert [(r.color_index, r.area) for r in regions] == [(0, 24), (1, 11)]
    assert np.array_equal(region_id_map == regions[0].region_id, labels != x)
    assert _same_color_neighbor_pixels(region_id_map, region_color) == 0


@pytest.mark.parametrize("seed, num_colors, min_area_px", [(0, 5, 30), (1, 12, 60), (2, 6, 100), (3, 8, 4)])
@pytest.mark.parametrize("min_width_px", [0.0, 5.0])
def test_no_two_neighboring_regions_share_a_color(seed, num_colors, min_area_px, min_width_px):
    labels = _blobby_labels(seed, num_colors)

    region_id_map, region_color = build_regions(labels, num_colors, min_area_px, min_width_px)

    assert _same_color_neighbor_pixels(region_id_map, region_color) == 0
    # Joining regions that touch keeps every region one 8-connected shape.
    for rid in np.unique(region_id_map):
        mask = (region_id_map == rid).astype(np.uint8)
        assert cv2.connectedComponents(mask, connectivity=8)[0] == 2  # background + the region


def _blobby_labels(seed: int, num_colors: int, shape: tuple[int, int] = (90, 120)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), 2.0)
    edges = np.quantile(field, np.linspace(0, 1, num_colors + 1)[1:-1])
    return np.digitize(field, edges).astype(np.int32)


def _painted(region_id_map: np.ndarray, region_color: np.ndarray) -> np.ndarray:
    """Each pixel's color index, -1 outside every region."""
    inside = region_id_map >= 0
    return np.where(inside, region_color[np.where(inside, region_id_map, 0)], -1)


def _brush_reach(region_id_map: np.ndarray) -> np.ndarray:
    """Per pixel, the distance to the nearest pixel of another region, counting off the page as one.

    The slow, obvious version: every pixel against every other pixel. A brush
    of radius r fits on the pixels whose reach is more than r.
    """
    h, w = region_id_map.shape
    ys, xs = np.mgrid[0:h, 0:w]
    reach = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            rid = region_id_map[y, x]
            if rid < 0:
                continue
            others = region_id_map != rid
            off_page = min(x + 1, y + 1, w - x, h - y)  # the nearest pixel outside the page
            nearest = np.hypot(ys - y, xs - x)[others].min() if others.any() else np.inf
            reach[y, x] = min(nearest, off_page)
    return reach


def _disk(radius: float) -> np.ndarray:
    span = np.arange(-int(radius), int(radius) + 1)
    return (np.hypot(*np.meshgrid(span, span)) <= radius).astype(np.uint8)


def test_a_region_narrower_than_the_brush_is_split_between_its_neighbors():
    # A 3 px stripe between two wide blocks, with a brush 5 px across.
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[:, 19:22] = 1
    labels[:, 22:] = 2

    region_id_map, region_color = build_regions(labels, 3, min_area_px=4, min_width_px=5.0)

    assert sorted(region_color[np.unique(region_id_map)]) == [0, 2]  # the stripe's color is gone
    left = region_id_map == region_id_map[0, 0]
    right = region_id_map == region_id_map[0, -1]
    assert (left | right).all() and not (left & right).any()
    # Both blocks keep everything they had, and share out the stripe.
    assert left[:, :19].all() and right[:, 22:].all()
    assert 0 < left[:, 19:22].sum() < left[:, 19:22].size


def test_a_region_as_wide_as_the_brush_survives():
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[:, 17:24] = 1
    labels[:, 24:] = 2

    region_id_map, region_color = build_regions(labels, 3, min_area_px=4, min_width_px=5.0)

    stripe = region_id_map[20, 20]
    assert region_color[stripe] == 1
    assert (region_id_map[:, 18:23] == stripe).all()  # it may lose its outermost pixel on each side


def test_the_thin_tail_of_a_region_is_handed_over_where_its_own_brush_stops_reaching():
    # A 20 px block of color 1 with a 3 px tail reaching 12 px into color 0.
    labels = np.zeros((40, 60), dtype=np.int32)
    labels[10:30, 10:30] = 1
    labels[19:22, 30:42] = 1

    region_id_map, region_color = build_regions(labels, 2, min_area_px=4, min_width_px=7.0)

    block = region_id_map[20, 20]
    assert region_color[block] == 1
    tail = region_id_map[20, 30:42] == block
    assert tail[0] and not tail[-1]  # the base stays, the far end goes to the neighbor
    assert (tail[:-1] >= tail[1:]).all()  # and it is handed over from one point on, not in patches


def test_nothing_moves_when_no_brush_fits_on_the_page():
    labels = np.zeros((4, 60), dtype=np.int32)
    labels[:, 20:40] = 1

    without_ids, without_color = build_regions(labels, 2, min_area_px=4)
    ids, color = build_regions(labels, 2, min_area_px=4, min_width_px=30.0)

    np.testing.assert_array_equal(ids, without_ids)
    np.testing.assert_array_equal(color, without_color)


@pytest.mark.parametrize("seed, num_colors, min_area_px, min_width_px", [(0, 5, 30, 5.0), (3, 8, 4, 7.0)])
def test_every_region_left_has_room_for_the_brush(seed, num_colors, min_area_px, min_width_px):
    labels = _blobby_labels(seed, num_colors, shape=(60, 80))

    region_id_map, _region_color = build_regions(labels, num_colors, min_area_px, min_width_px)

    reach = _brush_reach(region_id_map)
    for rid in np.unique(region_id_map[region_id_map >= 0]):
        assert reach[region_id_map == rid].max() > min_width_px / 2, f"no brush fits inside region {rid}"


@pytest.mark.parametrize("seed, min_width_px", [(1, 5.0), (3, 7.0)])
def test_what_a_regions_own_brush_covers_keeps_its_color(seed, min_width_px):
    labels = _blobby_labels(seed, 6, shape=(60, 80))
    region_id_map, region_color = build_regions(labels, 6, 30)

    widened = absorb_thin_parts(region_id_map, region_color, labels, min_width_px)

    # Where a region's own brush fits, it sweeps a disk that no other
    # region's core comes within a brush radius of, so every pixel under it
    # keeps its color and only the thin parts move.
    fits = _brush_reach(region_id_map) > min_width_px / 2
    swept = np.zeros(labels.shape, dtype=bool)
    for rid in np.unique(region_id_map[fits]):
        mine = region_id_map == rid
        swept |= mine & cv2.dilate((mine & fits).astype(np.uint8), _disk(min_width_px / 2)).astype(bool)
    assert swept.mean() > 0.2
    np.testing.assert_array_equal(widened[swept], _painted(region_id_map, region_color)[swept])
    assert not np.array_equal(widened, _painted(region_id_map, region_color))


def test_nearest_seed_within_goes_round_what_it_cannot_pass():
    # A wall down column 4, open only in the bottom row. Seed 7 top left, seed 9 bottom right.
    passable = np.ones((5, 9), dtype=bool)
    passable[:4, 4] = False
    seeds = np.full((5, 9), -1, dtype=np.int32)
    seeds[0, 0], seeds[4, 8] = 7, 9

    nearest = kernels.nearest_seed_within(seeds.reshape(-1), passable.reshape(-1), 5, 9).reshape(5, 9)

    # (0, 5) lies 5 steps from seed 7 in a straight line and about 5 from seed 9, but the way to 7 goes round the wall.
    assert nearest[0, 5] == 9
    assert nearest[0, 3] == 7
    assert (nearest[~passable] == -1).all()
    enclosed = passable.copy()
    enclosed[:, 4] = False  # the wall now runs the whole height: nothing on the right reaches seed 7
    split = kernels.nearest_seed_within(seeds.reshape(-1), enclosed.reshape(-1), 5, 9).reshape(5, 9)
    assert (split[:, :4] == 7).all() and (split[:, 5:] == 9).all()
    alone = enclosed.copy()
    alone[:, 8] = False  # and seed 9 is now walled off itself: its side reaches nothing
    assert (kernels.nearest_seed_within(seeds.reshape(-1), alone.reshape(-1), 5, 9).reshape(5, 9)[:, 5:8] == -1).all()


def _thin_arm_beside_the_ink() -> np.ndarray:
    """Fill 0 left of a line of ink (label 3) one pixel wide; right of it, a thin arm of fill 1 beside fill 2.

    The arm is 3 px wide, rows 0-24, and joins fill 1's block below. At the
    ink, fill 0's paintable core lies nearer the arm than fill 2's does.
    """
    labels = np.zeros((40, 60), dtype=np.int32)
    labels[:, 20] = 3
    labels[:, 21:] = 2
    labels[:25, 21:24] = 1
    labels[25:, 21:] = 1
    return labels


def test_a_thin_part_is_never_given_to_a_core_across_the_ink():
    labels = _thin_arm_beside_the_ink()
    ids, colors = regions_module._regions_from_labels(labels, 3, 1)

    widened = regions_module.absorb_thin_parts(ids, colors, labels, 8.0)

    assert (widened[:, 20] == 3).all()  # the ink stays ink
    arm = widened[:18, 21:24]
    assert not (arm == 0).any()  # nothing across the ink reaches it
    assert (arm == 2).all()  # the fill beside it, on its own side, does
    # With the ink a fill of color 0 instead, the arm's first column goes to fill 0, which is nearer.
    unfenced = labels.copy()
    unfenced[:, 20] = 0
    ids, colors = regions_module._regions_from_labels(unfenced, 3, 1)
    assert (regions_module.absorb_thin_parts(ids, colors, unfenced, 8.0)[:18, 21] == 0).all()


def test_a_thin_part_with_no_core_on_its_side_of_the_ink_keeps_its_color():
    labels = np.zeros((40, 60), dtype=np.int32)
    labels[:, 20] = labels[:, 25] = 3  # two lines of ink, 4 px apart
    labels[:, 21:25] = 1  # a strip of fill 1 between them, narrower than the brush
    labels[:, 26:] = 2
    ids, colors = regions_module._regions_from_labels(labels, 3, 1)

    widened = regions_module.absorb_thin_parts(ids, colors, labels, 8.0)

    assert (widened[:, 21:25] == 1).all()


BLACK_BGR = (0, 0, 0)
FILL_BGR = (200, 120, 40)


def _patches_between_ink_lines():
    """A fill (label 0) crossed by ink (label 2) in two horizontal lines 4 px apart, with patches of label 1 between them.

    Between the lines, from the left: a small black patch (A), a small dark
    gray one (B), a large black one (C). Below the lower line, a small black
    patch (D) that touches the ink only along its top. Label 1 is the same
    palette color for all four: what they are is in the image.
    """
    labels = np.zeros((40, 120), dtype=np.int32)
    image = np.full((40, 120, 3), FILL_BGR, dtype=np.uint8)
    labels[10:12, :] = labels[16:18, :] = 2
    image[10:12, :] = image[16:18, :] = BLACK_BGR
    patches = {"A": (slice(12, 16), slice(5, 16)), "B": (slice(12, 16), slice(25, 36)), "C": (slice(12, 16), slice(45, 75))}
    patches["D"] = (slice(18, 22), slice(90, 101))
    for name, where in patches.items():
        labels[where] = 1
        image[where] = (70, 70, 70) if name == "B" else BLACK_BGR
    return labels, image, patches


def test_a_small_patch_in_the_ink_s_color_mostly_edged_by_the_ink_joins_it():
    labels, image, patches = _patches_between_ink_lines()

    joined = regions_module.join_ink(labels, 2, image, BLACK_BGR, min_area_px=60)

    assert (joined[patches["A"]] == 2).all()  # 44 px, black, ink above and below: the ink running wide
    assert (joined[patches["B"]] == 1).all()  # dark gray is not the ink's color (L* 29 against 0)
    assert (joined[patches["C"]] == 1).all()  # 120 px: large enough to stay a region to paint
    assert (joined[patches["D"]] == 1).all()  # black, but mostly edged by the fill
    assert (joined[labels != 1] == labels[labels != 1]).all()
    assert (labels[patches["A"]] == 1).all()  # a new map: the one given is the stage cache's


def test_a_patch_s_color_is_its_own_away_from_the_ink_s_edge():
    labels, image, patches = _patches_between_ink_lines()
    rows, columns = patches["A"]
    image[rows, columns] = (68, 42, 24)  # dark navy: 17 from black in CIEDE2000
    image[rows.start, columns] = image[rows.stop - 1, columns] = BLACK_BGR  # its rows beside the ink anti-aliased to black
    off_edge = ~ink_module.near(labels == 2, 1.0)  # not the ink, nor the pixels right beside it

    assert (regions_module.join_ink(labels, 2, image, BLACK_BGR, 60)[rows, columns] == 2).all()  # half black, half navy
    assert (regions_module.join_ink(labels, 2, image, BLACK_BGR, 60, own=off_edge)[rows, columns] == 1).all()


def test_a_shape_the_ink_encloses_alone_keeps_its_number_if_a_brush_fits_whatever_its_size():
    ids = np.full((60, 120), -1, dtype=np.int32)  # the ink
    ids[5:25, 5:55] = 0  # a fill beside another: not enclosed alone
    ids[5:25, 55:110] = 1
    ids[35:45, 10:20] = 2  # enclosed alone, 10 x 10: a brush 8 px wide fits
    ids[35:39, 40:60] = 3  # enclosed alone, 4 px wide: no brush fits
    ids[35:45, 80:90] = 4  # enclosed alone, 10 x 10, black
    ids[25:28, 30:40] = 5  # black and 3 px wide, but beside region 0: not enclosed alone
    ids[40:50, 100:110] = 6  # black, and touching a pixel of region 1 only at a corner, diagonally: not alone either
    ids[39, 99] = 1
    image = np.full((60, 120, 3), FILL_BGR, dtype=np.uint8)
    image[ids == -1] = image[ids == 4] = image[ids == 5] = image[ids == 6] = BLACK_BGR
    colors = np.array([0, 1, 0, 0, 1, 1, 1], dtype=np.int32)

    settled, inked = regions_module.settle_enclosed(ids, colors, image, BLACK_BGR, 8.0)

    assert (settled[ids == 2] == 2).all()  # kept, 100 px, however small the difficulty's floor
    assert (settled[ids == 3] == -1).all() and not inked[ids == 3].any()  # bare paper: no brush fits
    assert (settled[ids == 4] == -1).all() and inked[ids == 4].all()  # the ink's own color: printed with it
    assert inked.sum() == 100
    assert (settled[ids <= 1] == ids[ids <= 1]).all()  # the regions with a neighbor are left as they are
    assert (settled[ids == 5] == 5).all() and not inked[ids == 5].any()  # however thin or dark
    assert (settled[ids == 6] == 6).all() and not inked[ids == 6].any()
    assert (ids[ids == 3] == 3).all()  # a new map


def test_a_patch_edged_by_the_ink_and_a_fill_alike_joins_the_ink():
    # A black patch 3 x 3 under a band of ink, with a stub of ink along its left side: its ring of 16 pixels is 8 ink
    # (the 5 above, the 3 on the left) and 8 fill (the 4 on the right, the 4 below).
    labels = np.zeros((20, 20), dtype=np.int32)
    image = np.full((20, 20, 3), FILL_BGR, dtype=np.uint8)
    labels[:4, :] = labels[4:7, 7] = 2
    labels[4:7, 8:11] = 1
    image[labels > 0] = BLACK_BGR
    ring = [labels[y, x] for y in range(3, 8) for x in range(7, 12) if not (4 <= y < 7 and 8 <= x < 11)]
    assert ring.count(2) == ring.count(0) == 8  # a tie

    assert (regions_module.join_ink(labels, 2, image, BLACK_BGR, 60)[4:7, 8:11] == 2).all()


def test_the_search_weighs_a_diagonal_step_as_the_longer_one():
    # From (4, 0), seed 1 lies 4 straight steps away (20) and seed 2 three diagonal ones (21): 4 against 4.24 px.
    seeds = np.full((8, 8), -1, dtype=np.int32)
    seeds[0, 0], seeds[1, 3] = 1, 2
    passable = np.ones((8, 8), dtype=bool)

    nearest = kernels.nearest_seed_within(seeds.reshape(-1), passable.reshape(-1), 8, 8).reshape(8, 8)

    assert nearest[4, 0] == 1


def _thin_ink_painted(ids, printed, max_width_px=6.0, image=None, palette=((200, 120, 40),), own=None):
    image = np.zeros(ids.shape + (3,), dtype=np.uint8) if image is None else image
    colors = np.zeros(int(ids.max()) + 1, dtype=np.int32)
    return regions_module.paint_over_thin_ink(
        ids, colors, printed, max_width_px, image, np.array(palette, dtype=np.uint8), own
    )


def _touching_pairs(ids: np.ndarray) -> int:
    """8-adjacent pairs of pixels in two different regions."""
    pairs = ((ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :]), (ids[:-1, :-1], ids[1:, 1:]), (ids[:-1, 1:], ids[1:, :-1]))
    return sum(int(((a != b) & (a >= 0) & (b >= 0)).sum()) for a, b in pairs)


def test_a_thin_line_between_two_regions_is_shared_down_its_middle_with_a_seam():
    ids = np.zeros((20, 30), dtype=np.int32)
    ids[:, 16:] = 1
    ids[:, 12:16] = -1  # a line 4 px wide, thinner than the 6 px the paint goes over
    printed = ids < 0

    painted = _thin_ink_painted(ids, printed)

    # Columns 12-13 are nearer region 0, 14-15 nearer region 1; where the two meet, the higher id steps back.
    assert (painted[:, :14] == 0).all() and (painted[:, 14] == -1).all() and (painted[:, 15:] == 1).all()
    assert _touching_pairs(painted) == 0  # the two regions still never touch: each keeps its own number
    assert (ids[:, 12:16] == -1).all()  # a new map


def test_a_stroke_with_one_region_all_round_it_becomes_part_of_it():
    ids = np.zeros((20, 20), dtype=np.int32)
    ids[5:15, 9:11] = -1  # a hatching stroke 2 px wide

    painted = _thin_ink_painted(ids, ids < 0)

    assert (painted == 0).all()


def test_bold_ink_is_never_painted():
    ids = np.zeros((20, 30), dtype=np.int32)
    ids[:, 20:] = 1
    ids[:, 10:20] = -1  # a band 10 px wide, bolder than the 6 px the paint goes over

    painted = _thin_ink_painted(ids, ids < 0)

    # A 6 px disk fits everywhere in it but at its corners on the page's edge, where a round brush cannot reach.
    assert (painted[3:17, 10:20] == -1).all()
    assert (painted[:, :10] == 0).all() and (painted[:, 20:] == 1).all()


def test_a_seam_keeps_two_regions_from_touching_across_a_diagonal_line():
    y, x = np.mgrid[0:30, 0:30]
    ids = np.where(x + y < 20, 0, 1).astype(np.int32)
    ids[(x + y >= 20) & (x + y < 23)] = -1  # a diagonal line about 2 px wide

    painted = _thin_ink_painted(ids, ids < 0)

    assert _touching_pairs(painted) == 0
    assert (painted >= 0).sum() > (ids >= 0).sum()  # most of the line is shared out


def test_a_bit_of_a_region_cut_off_from_its_own_pixels_is_dropped():
    ids = np.full((10, 10), -1, dtype=np.int32)
    ids[:, :3] = 0
    ids[6:8, 6:8] = 0  # joined ink of region 0 that no longer reaches it
    own = np.zeros(ids.shape, dtype=bool)
    own[:, :3] = True

    kept = regions_module._connected_to_own(ids, own, 1)

    assert (kept[:, :3] == 0).all() and (kept[3:, 3:] == -1).all()


def test_paper_between_strokes_joins_the_region_of_its_color_and_a_highlight_stays_paper():
    ids = np.zeros((30, 40), dtype=np.int32)
    image = np.full((30, 40, 3), FILL_BGR, dtype=np.uint8)
    printed = np.zeros(ids.shape, dtype=bool)
    for x0, fill in ((5, FILL_BGR), (25, (255, 255, 255))):  # two rings of thin ink, 2 px wide, round 2 x 2 of paper
        printed[5:11, x0 : x0 + 6] = True
        printed[7:9, x0 + 2 : x0 + 4] = False
        image[7:9, x0 + 2 : x0 + 4] = fill
    ids[5:11, :] = np.where(printed[5:11, :], -1, ids[5:11, :])
    ids[7:9, 7:9] = ids[7:9, 27:29] = -1  # bare paper, too small to paint

    painted = _thin_ink_painted(ids, printed, max_width_px=4.0, image=image, palette=(FILL_BGR,))

    assert (painted[printed] == 0).all()  # the thin rings are painted over
    assert (painted[7:9, 7:9] == 0).all()  # the fill showing between the strokes is painted with it
    assert (painted[7:9, 27:29] == -1).all()  # a white highlight is left as paper


def test_paper_edged_by_bold_ink_stays_paper():
    ids = np.zeros((30, 30), dtype=np.int32)
    printed = np.zeros(ids.shape, dtype=bool)
    printed[5:25, 5:25] = True  # a black square 20 px wide with a speck of paper in it
    printed[14:16, 14:16] = False
    ids[5:25, 5:25] = -1
    image = np.full((30, 30, 3), FILL_BGR, dtype=np.uint8)

    painted = _thin_ink_painted(ids, printed, image=image, palette=(FILL_BGR,))

    assert (painted[14:16, 14:16] == -1).all()


def test_detail_ink_is_the_ink_inside_one_region_away_from_everything_else():
    ids = np.zeros((20, 40), dtype=np.int32)
    ids[:, 20:] = 1
    ids[:, 19] = -1  # a seam
    printed = np.zeros(ids.shape, dtype=bool)
    printed[8:12, 5] = True  # a stroke deep in region 0
    printed[8:12, 17] = True  # a stroke of region 0 beside the seam
    printed[:, 18:21] = True  # the line between the two regions: its halves and the seam

    detail = regions_module.detail_ink(ids, printed, 3.0, 1.0)

    assert detail[8:12, 5].all()
    assert not detail[:, 16:22].any()  # neither the stroke beside the seam nor the line's halves
    assert not detail[~printed].any()


def test_hatching_across_a_change_of_color_is_detail_ink_but_for_a_line_s_width_of_it():
    ids = np.zeros((20, 40), dtype=np.int32)
    ids[:, 20:] = 1  # two regions meeting under the hatching, with no line or seam between them
    printed = np.zeros(ids.shape, dtype=bool)
    printed[8:10, 10:30] = True  # a stroke running on across the change of color

    detail = regions_module.detail_ink(ids, printed, 3.0, 2.0)

    assert detail[8:10, 10:18].all() and detail[8:10, 22:30].all()
    assert not detail[8:10, 18:22].any()  # the ink within 2 px of the other region stays: it is the line there


def test_a_thin_line_running_out_across_bare_paper_is_painted_only_near_its_region():
    ids = np.full((10, 12), -1, dtype=np.int32)
    ids[:, :4] = 0
    printed = np.zeros(ids.shape, dtype=bool)
    printed[5, 4:] = True  # a line 1 px wide from region 0 out across bare paper

    painted = _thin_ink_painted(ids, printed, max_width_px=4.0, image=np.full((10, 12, 3), 255, dtype=np.uint8))

    assert (painted[5, 4:8] == 0).all()  # within the thin ink's width of the region
    assert (painted[5, 8:] == -1).all()  # farther out, next to no region, it is left out


def test_thin_ink_cut_off_from_its_region_by_bare_paper_is_not_painted():
    ids = np.full((10, 12), -1, dtype=np.int32)
    ids[:, :4] = 0
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 4] = printed[:, 7] = True  # two strokes, bare white paper between them and beyond
    white = np.full((10, 12, 3), 255, dtype=np.uint8)

    painted = _thin_ink_painted(ids, printed, max_width_px=4.0, image=white)

    assert (painted[:, 4] == 0).all()
    assert (painted[:, 7] == -1).all()  # nearest region 0, 4 px away, but not joined to it: paper lies between


def test_paper_s_color_is_read_off_the_ink_s_anti_aliased_edge():
    ids = np.zeros((30, 30), dtype=np.int32)
    image = np.full((30, 30, 3), FILL_BGR, dtype=np.uint8)
    printed = np.zeros(ids.shape, dtype=bool)
    printed[10:20, 10:20] = True  # a ring of thin ink, 2 px wide, round 6 x 6 of paper
    printed[12:18, 12:18] = False
    ids[10:20, 10:20] = -1
    image[12:18, 12:18] = (40, 40, 40)  # the paper's edge, a mix of the ink and the fill
    image[13:17, 13:17] = FILL_BGR
    own = np.ones(ids.shape, dtype=bool)
    own[12:18, 12:18] = False
    own[13:17, 13:17] = True

    painted = _thin_ink_painted(ids, printed, image=image, palette=(FILL_BGR,), own=own)

    assert (painted[12:18, 12:18] == 0).all()  # off its edge, the paper is the fill's color: the fill between strokes


def test_paper_at_the_page_edge_joins_the_region_round_it():
    ids = np.zeros((20, 24), dtype=np.int32)
    image = np.full((20, 24, 3), FILL_BGR, dtype=np.uint8)
    printed = np.zeros(ids.shape, dtype=bool)
    printed[0:4, 8:16] = True  # thin ink, 2 px wide, round paper on three sides: the page's edge is the fourth
    printed[0:2, 10:14] = False
    ids[0:4, 8:16] = -1

    painted = _thin_ink_painted(ids, printed, image=image, palette=(FILL_BGR,))

    assert (painted[0:2, 10:14] == 0).all()


def test_paper_edged_partly_by_bold_ink_stays_paper():
    ids = np.zeros((30, 30), dtype=np.int32)
    image = np.full((30, 30, 3), FILL_BGR, dtype=np.uint8)
    printed = np.zeros(ids.shape, dtype=bool)
    printed[5:25, 0:10] = True  # a bold block
    printed[10:17, 10:15] = True  # thin ink round 3 x 3 of paper on the other three sides
    printed[12:15, 10:13] = False
    ids[printed] = -1
    ids[12:15, 10:13] = -1

    painted = _thin_ink_painted(ids, printed, image=image, palette=(FILL_BGR,))

    assert (painted[12:15, 10:13] == -1).all()  # not one region all round it


def test_a_region_s_label_point_is_off_the_ink_its_paint_goes_over():
    ids = np.zeros((21, 40), dtype=np.int32)
    ids[:, 30:] = 1
    ids[2:7, 32:37] = 2
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 9:12] = True  # a fold through region 0's middle, which its paint goes over
    printed[2:7, 32:37] = True  # region 2, the ink all over it (no page has one; the point stays in it)

    regions = {region.region_id: region for region in extract_regions(ids, np.arange(3, dtype=np.int32), printed=printed)}
    everywhere = {region.region_id: region for region in extract_regions(ids, np.arange(3, dtype=np.int32))}

    x, y = everywhere[0].interior_point
    assert printed[y, x]  # the middle of the whole region is on the fold
    x, y = regions[0].interior_point
    assert ids[y, x] == 0 and not printed[y, x]
    x, y = regions[2].interior_point
    assert ids[y, x] == 2


# --- T3.4b: hatched patches, white areas, pockets ---------------------------------------------------------------------

INK = 2  # the ink's label in the two-color label maps below


def _through(labels, thin_px=4.0, brush_px=6.0):
    return regions_module.look_through_hatching(np.asarray(labels, dtype=np.int32), INK, thin_px, brush_px)


def _region_count(labels) -> int:
    ids, colors = build_regions(np.asarray(labels, dtype=np.int32), INK, 1)
    return len(np.unique(ids[ids >= 0]))


def test_the_region_stage_looks_through_hatching_so_a_hatched_patch_is_one_run_of_its_gaps_color():
    labels = np.zeros((40, 60), dtype=np.int32)
    labels[10:30, 10:50] = 1  # a patch of color 1 on a field of color 0
    labels[10:30, 12:48:3] = INK  # hatched: a stroke 1 px wide every 3 px, the gaps 2 px wide

    region_labels, corners = _through(labels)

    assert not corners.any()
    assert (region_labels[12:28, 12:48:3] == 1).all()  # each stroke takes its gaps' color
    assert (region_labels[labels != INK] == labels[labels != INK]).all()  # nothing else changes
    assert _region_count(labels) > 2 and _region_count(region_labels) == 2  # a patchwork of gaps, now one patch


def test_a_thin_line_between_two_areas_a_brush_fits_in_stays_ink():
    labels = np.zeros((30, 41), dtype=np.int32)
    labels[:, 20] = INK  # one color on both sides

    region_labels, corners = _through(labels)

    assert (region_labels[:, 20] == INK).all() and not corners.any()
    assert _region_count(region_labels) == 2  # two areas, two numbers


def test_a_thin_line_between_two_areas_just_wide_enough_for_a_brush_stays_ink():
    labels = np.zeros((30, 17), dtype=np.int32)
    labels[:, 8] = INK  # two areas 8 px wide: a brush 6 px wide fits in each, with a pixel to spare

    region_labels, _corners = _through(labels, brush_px=6.0)

    assert (region_labels[:, 8] == INK).all()
    assert _region_count(region_labels) == 2


def test_a_gap_two_areas_reach_goes_wholly_to_the_one_that_reaches_most_of_it():
    labels = np.zeros((20, 40), dtype=np.int32)
    labels[:, 14:26] = INK  # a band of thin ink between two areas ...
    labels[5:15, 16:22] = 0  # ... round a gap too small for a brush, nearer the left area for most of it

    region_labels, corners = _through(labels, thin_px=20.0, brush_px=6.0)

    assert not corners[5:15, 16:22].any()  # the wall between the two claims runs through the ink, not the gap
    assert (region_labels[5:15, 15] == 0).all()  # the ink between the gap and the left area is looked through
    assert _region_count(region_labels) == 2


def test_two_areas_meeting_across_a_one_pixel_diagonal_line_are_kept_apart_at_every_corner():
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[np.arange(30), 29 - np.arange(30)] = INK  # a diagonal line one pixel wide, corner to corner
    assert _region_count(labels) == 1  # the two sides touch at the line's every step, diagonally

    region_labels, corners = _through(labels, brush_px=4.0)

    assert corners.any() and (region_labels[corners] == INK).all()  # a pixel at each step is taken for ink
    assert _region_count(region_labels) == 2


def test_bold_ink_is_never_looked_through():
    labels = np.zeros((30, 40), dtype=np.int32)
    labels[5:25, 10:30] = 1
    labels[5:25, 17:23] = INK  # a bar 6 px wide: bold, against a thin width of 4
    labels[10:20, 12:28:3] = INK  # and hatching either side of it

    region_labels, _corners = _through(labels)

    assert (region_labels[7:23, 17:23] == INK).all()  # all but its sharp corners, which a disk that wide misses
    assert (region_labels[12:18, 12:16:3] == 1).all()


def test_hatching_bold_ink_walls_in_is_looked_through_all_the_same():
    labels = np.zeros((30, 30), dtype=np.int32)
    labels[3:27, 3:27] = INK  # a bold frame 6 px wide ...
    labels[9:21, 9:21] = 1  # ... round a patch too small for a brush,
    labels[9:21, 10:21:2] = INK  # hatched every other column

    region_labels, _corners = _through(labels, brush_px=6.0)

    assert (region_labels[11:19, 10:19:2] == 1).all()  # clear of the frame: a stroke's end joins the bold ink it meets
    assert (region_labels[3:9, 6:24] == INK).all()  # the frame, but for its sharp outer corners


def test_a_pocket_against_ink_is_left_as_paper_and_a_corner_against_another_region_is_not():
    ids = np.full((36, 36), -1, dtype=np.int32)
    ids[3:33, 3:33] = 0  # a square fill in a printed frame
    printed = ids < 0

    left = regions_module.leave_pockets(ids, np.array([0], dtype=np.int32), printed, 10.0)

    gone = (left == -1) & (ids == 0)
    corners = np.zeros(ids.shape, dtype=bool)
    for rows in (slice(3, 9), slice(27, 33)):
        for columns in (slice(3, 9), slice(27, 33)):
            corners[rows, columns] = True
    assert gone[3:5, 3:5].any() and gone[31:33, 31:33].any()  # its corners, which no round brush reaches, go
    assert not (gone & ~corners).any()  # and nothing but its corners
    two = np.zeros((30, 30), dtype=np.int32)
    two[:, 15:] = 1  # no ink: the corners are against the page's edge and the other region
    assert (regions_module.leave_pockets(two, np.array([0, 1], dtype=np.int32), np.zeros_like(printed[:30, :30]), 10.0) == two).all()


def test_a_tip_between_ink_and_another_region_is_a_pocket_but_not_against_bare_paper():
    ids = np.ones((40, 60), dtype=np.int32)
    ys, xs = np.mgrid[0:40, 0:60]
    ids[(ys < 30) & (ys >= 30 - xs * 0.5)] = 0  # a wedge of region 0 between region 1 and ...
    ids[30:, :] = -1  # ... what lies below: ink, then bare paper
    colors = np.array([0, 1], dtype=np.int32)
    wedge = ids == 0

    on_ink = regions_module.leave_pockets(ids, colors, ids < 0, 10.0)
    on_paper = regions_module.leave_pockets(ids, colors, np.zeros(ids.shape, dtype=bool), 10.0)

    tip = wedge & (on_ink == -1)
    assert tip.any() and (xs[tip] < 30).all() and on_ink[25, 55] == 0  # its tip, where a brush can't reach, goes
    assert (on_paper == ids).all()  # walled by paper and a region, not ink, the tip is no pocket: it stays


def test_a_pocket_with_exactly_half_its_contacts_on_ink_is_left_as_paper():
    ids = np.ones((30, 50), dtype=np.int32)
    ids[:9, :] = 2
    ids[9, :] = -1  # ink above ...
    ids[10, :5] = -1
    ids[10, 5:45] = 0  # ... a strip one pixel tall no brush reaches, region 1 below: 121 contacts on ink, 121 not
    printed = ids < 0

    left = regions_module.leave_pockets(ids, np.array([0, 1, 2], dtype=np.int32), printed, 6.0)

    assert (left[10, 5:45] == -1).all()


def test_two_white_areas_of_one_region_joined_through_its_ink_become_two_regions_that_never_touch():
    ids = np.zeros((20, 41), dtype=np.int32)
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 20] = True  # a stroke region 0 paints over, joining its two squares

    split, colors, corners = regions_module.split_areas(ids, np.array([0], dtype=np.int32), printed, 6.0, 10, 1)

    assert split[10, 5] >= 0 and split[10, 35] >= 0 and split[10, 5] != split[10, 35]
    assert colors[split[10, 5]] == colors[split[10, 35]] == 0
    assert _touching_pairs(split) == 0  # the stroke holds a seam
    assert not corners.any()


def test_a_small_white_area_split_off_joins_the_region_its_white_shares_an_edge_with():
    ids = np.zeros((30, 50), dtype=np.int32)
    ids[:, 40:] = 1  # region 1, another color, right of ...
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 30] = True  # ... a stroke of region 0 that cuts off a strip 9 px wide, too small to stay

    split, colors, _corners = regions_module.split_areas(ids, np.array([0, 1], dtype=np.int32), printed, 6.0, 400, 2)

    assert colors[split[15, 35]] == 1 and split[15, 35] == split[15, 45]  # the strip is painted as region 1
    assert colors[split[15, 10]] == 0


def test_a_small_white_area_with_nothing_to_join_keeps_its_number_and_touches_no_region():
    ids = np.zeros((30, 50), dtype=np.int32)
    ids[:, 40:] = 1
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 30] = True  # region 0's stroke ...
    printed[:, 39:41] = True  # ... and ink between the strip and region 1: region 1's paint goes over its half
    ids[:, 39] = 0

    split, colors, _corners = regions_module.split_areas(ids, np.array([0, 1], dtype=np.int32), printed, 6.0, 400, 2)

    strip = split[15, 35]
    assert strip >= 0 and strip != split[15, 10] and colors[strip] == 0  # an area of its own, too small or not
    around = cv2.dilate((split == strip).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (split != strip)
    assert (split[around] == -1).all()  # a seam wherever its ink met another region's


@pytest.mark.parametrize("speck", [False, True])
def test_two_regions_of_one_color_brought_together_by_a_merge_stay_two_areas(speck):
    ids = np.zeros((30, 40), dtype=np.int32)
    ids[:, 15:20] = 1  # a small region between two of one color: its white shares an edge with the left one only ...
    ids[:, 20:] = 2
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 19:21] = True  # ... and its ink touches the right one's, a change of color under a stroke, no seam
    if speck:  # a region too small to keep somewhere else, alone in ink: the merge of small bits has work to do
        ids[0:4, 0:4] = -1
        printed[0:4, 0:4] = True
        ids[1:3, 1:3] = 3
    colors = np.array([0, 1, 0, 1], dtype=np.int32)

    split, colors, corners = regions_module.split_areas(ids, colors, printed, 6.0, 400, 2)

    left, right = split[15, 5], split[15, 30]
    assert split[15, 17] == left  # the small one joins the region its white touches
    assert left >= 0 and right >= 0 and left != right  # and the two of one color, touching now, stay two areas
    assert colors[left] == colors[right] == 0 and _touching_pairs(split) == 0


def test_a_small_area_touching_another_only_at_a_white_corner_gets_that_corner_printed():
    ids = np.full((30, 30), -1, dtype=np.int32)
    ids[:15, :] = 0  # a large region, ink below it ...
    ids[15, 5] = 0
    ids[16:26, 6:16] = 1  # ... and a small area in the ink, touching it at one white corner only
    printed = ids < 0

    split, colors, corners = regions_module.split_areas(ids, np.array([0, 1], dtype=np.int32), printed, 6.0, 400, 2)

    assert split[20, 10] >= 0 and split[20, 10] != split[5, 5]  # the small area keeps its number
    assert _touching_pairs(split) == 0 and corners.sum() == 1  # one of the corner's two pixels is taken for ink


def test_a_seam_round_a_small_region_cuts_it_off_through_ink_and_at_corners_but_not_along_a_drawn_boundary():
    ids = np.zeros((10, 20), dtype=np.int32)
    ids[:, 10:] = 1  # region 1, small: marked
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:5, 9:11] = True  # the two meet under a stroke along the top half, white to white along the bottom

    seamed, corners = regions_module._seams_round(ids, printed, np.array([False, True]))

    assert (seamed[5:, 9:11] == ids[5:, 9:11]).all() and not corners.any()  # white to white: the line the page draws
    assert (seamed[:4, 9:11] == -1).sum() == 4  # under the stroke, a seam: one of each two pixels that touch


def test_a_region_whose_two_white_areas_meet_at_a_corner_splits_there_with_the_corner_printed():
    ids = np.full((24, 24), -1, dtype=np.int32)
    ids[:12, :12] = 0
    ids[12:, 12:] = 0  # one region: two squares meeting at a single corner
    printed = ids < 0

    split, colors, corners = regions_module.split_areas(ids, np.array([0], dtype=np.int32), printed, 6.0, 10, 1)

    assert split[5, 5] >= 0 and split[18, 18] >= 0 and split[5, 5] != split[18, 18]
    assert corners.sum() == 1 and (split[corners] == -1).all() and _touching_pairs(split) == 0


def test_a_speck_of_white_no_brush_fits_in_is_no_area_of_its_own():
    ids = np.zeros((30, 50), dtype=np.int32)
    ids[:, 40:] = 1
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 30:40] = True  # region 0's ink, 10 px wide, all but ...
    printed[10:14, 33:36] = False  # ... a speck of white no brush fits in, cut off from region 0's white

    split, colors, _corners = regions_module.split_areas(ids, np.array([0, 1], dtype=np.int32), printed, 6.0, 400, 2)

    assert split[12, 34] == split[5, 10]  # part of region 0 still, not split off with a number of its own


def test_what_can_not_be_painted_is_dropped_all_ink_or_alone_with_no_white_room():
    ids = np.zeros((40, 40), dtype=np.int32)
    ids[5:15, 25:35] = 1  # region 1: all ink
    ids[25:33, 25:33] = 2  # region 2: alone, 8 x 8, with 2 x 2 of white
    ids[4:16, 24:36][ids[4:16, 24:36] == 0] = -1
    ids[24:34, 24:34][ids[24:34, 24:34] == 0] = -1
    printed = ids < 0
    printed[5:15, 25:35] = True
    printed[25:33, 25:33] = True
    printed[28:30, 28:30] = False

    split, colors, _corners = regions_module.split_areas(ids, np.array([0, 1, 2], dtype=np.int32), printed, 6.0, 100, 3)

    assert split[10, 30] == -1 and split[29, 29] == -1
    assert split[2, 2] >= 0


def test_a_cramped_region_joins_the_neighbor_its_white_shares_the_most_edge_with():
    ids = np.zeros((20, 30), dtype=np.int32)
    ids[5:15, 10:20] = 1
    ids[:, 25:] = 2
    colors = np.array([0, 1, 2], dtype=np.int32)
    printed = np.zeros(ids.shape, dtype=bool)

    merged = regions_module.merge_cramped(ids, colors, printed, [1], 6.0)

    assert (merged[5:15, 10:20] == 0).all() and (merged[:, 25:] == 2).all()
    assert regions_module.merge_cramped(ids, colors, printed, [], 6.0) is None


def test_a_cramped_region_with_room_for_a_brush_but_no_white_neighbor_stays():
    ids = np.zeros((30, 30), dtype=np.int32)
    ids[5:25, 5:25] = 1
    colors = np.array([0, 1], dtype=np.int32)
    printed = np.zeros(ids.shape, dtype=bool)
    printed[5:25, 5:25] = True
    printed[7:23, 7:23] = False  # its white, 16 x 16, holds a brush; its edge is ink, so no white edge is shared

    assert regions_module.merge_cramped(ids, colors, printed, [1], 6.0) is None
    printed[7:23, 7:23] = True
    printed[14:16, 14:16] = False  # no room for a brush in its white: hatching, painted across its strokes
    merged = regions_module.merge_cramped(ids, colors, printed, [1], 6.0)
    assert (merged == 0).all()  # joins through its ink


def test_a_cramped_region_joins_the_one_its_white_shares_an_edge_with_not_one_it_touches_at_corners():
    ids = np.full((10, 10), -1, dtype=np.int32)
    steps = np.arange(3)
    ids[4 + steps, 4 + steps] = 2  # the cramped region, a diagonal run of pixels
    ids[3 + steps, 5 + steps] = 0  # region 0 touches it at three corners only
    ids[7, 6] = 1  # region 1 shares one edge with it
    colors = np.array([0, 1, 2], dtype=np.int32)

    merged = regions_module.merge_cramped(ids, colors, np.zeros(ids.shape, dtype=bool), [2], 1.0)

    assert (merged[4 + steps, 4 + steps] == 1).all()


def test_cramped_regions_joining_one_another_in_a_chain_all_end_in_the_last():
    ids = np.full((10, 20), 2, dtype=np.int32)
    ids[:5, :3] = 0  # cramped: its best neighbor is region 1 ...
    ids[:, 3:6] = 1  # ... cramped too, whose best is region 2
    ids[5:, :3] = 3
    colors = np.array([0, 1, 2, 3], dtype=np.int32)

    merged = regions_module.merge_cramped(ids, colors, np.zeros(ids.shape, dtype=bool), [0, 1], 4.0)

    assert (merged[:, :6][ids[:, :6] < 3] == 2).all() and (merged[ids == 3] == 3).all()


def test_two_cramped_regions_that_would_join_each_other_join_once():
    ids = np.zeros((10, 20), dtype=np.int32)
    ids[:, 10:] = 1
    colors = np.array([0, 1], dtype=np.int32)

    merged = regions_module.merge_cramped(ids, colors, np.zeros(ids.shape, dtype=bool), [0, 1], 4.0)

    assert len(np.unique(merged)) == 1


def test_a_cramped_region_that_joins_brings_two_regions_of_one_color_together():
    ids = np.zeros((20, 30), dtype=np.int32)
    ids[:, 10:20] = 1
    ids[:, 20:] = 2
    colors = np.array([0, 1, 0], dtype=np.int32)  # 0 and 2 share a color, with 1 between them

    merged = regions_module.merge_cramped(ids, colors, np.zeros(ids.shape, dtype=bool), [1], 6.0)

    assert len(np.unique(merged)) == 1


def test_a_rebuild_merges_a_small_region_only_into_one_its_white_shares_an_edge_with():
    ids = np.full((12, 12), -1, dtype=np.int32)
    ids[:6, :6] = 0  # a large region ...
    ids[6:8, 6:8] = 1  # ... and a small one touching it at a corner only, in bare paper
    printed = np.zeros(ids.shape, dtype=bool)

    rebuilt, colors, grown = regions_module._rebuilt_by_white(ids, np.array([0, 1], dtype=np.int32), 2, 10, printed)

    assert rebuilt[7, 7] != rebuilt[0, 0] and not grown.any()  # two white areas touching at a corner are two areas
    ids[6, 5] = 0
    printed[6, 5] = True  # nor does ink make them neighbors: a stroke of the large one's, edge to edge with the small
    rebuilt, colors, grown = regions_module._rebuilt_by_white(ids, np.array([0, 1], dtype=np.int32), 2, 10, printed)
    assert rebuilt[7, 7] != rebuilt[0, 0]


def test_a_rebuild_says_which_regions_came_together_so_they_are_looked_at_again():
    ids = np.zeros((10, 20), dtype=np.int32)
    ids[:, 10:] = 1  # two regions of one color, touching under a stroke both paint over
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 9:11] = True

    rebuilt, colors, grown = regions_module._rebuilt_by_white(ids, np.array([0, 0], dtype=np.int32), 1, 10, printed)

    assert rebuilt[5, 2] == rebuilt[5, 17] and grown[rebuilt[5, 2]]  # one region now, and marked to be split again
    _rebuilt, _colors, bits_grown = regions_module._merged_bits(ids, np.array([0, 0], dtype=np.int32), printed, 3.0, 10, 1)
    assert bits_grown.any()


def test_merges_without_diagonals_do_not_count_a_corner_as_a_neighbor():
    ids = np.full((6, 6), -1, dtype=np.int32)
    ids[0:3, 0:3] = 0
    ids[3, 3] = 1  # a region of one pixel touching region 0 at a corner only
    for diagonals, expected in ((False, 1), (True, 0)):
        flat = ids.reshape(-1).copy()
        areas = np.array([9, 1], dtype=np.int64)
        kernels.merge_small_regions(flat, 6, 6, areas, 4, diagonals)
        assert flat.reshape(6, 6)[3, 3] == expected
    same = np.full((4, 4), -1, dtype=np.int32)
    same[0, 0], same[1, 1] = 0, 1  # two regions of one color, touching at a corner
    for diagonals, expected in ((False, 1), (True, 0)):
        flat = same.reshape(-1).copy()
        kernels.merge_same_color_neighbors(flat, 4, 4, np.array([5, 5], dtype=np.int32), np.array([1, 1], dtype=np.int64), diagonals)
        assert flat.reshape(4, 4)[1, 1] == expected


def test_how_much_smaller_a_region_may_be_in_the_detail_is_a_setting():
    # A 6 x 6 patch, 36 pixels, wholly in the detail, with 100 pixels the smallest region: it counts 72 at the default
    # weight of 2 and merges, 108 at 3 and stays; at 1 the detail counts for nothing.
    labels = np.zeros((40, 40), dtype=np.int32)
    labels[10:16, 10:16] = 1
    detail = np.zeros(labels.shape, dtype=bool)
    detail[5:25, 5:25] = True
    kept = {}
    for weight in (1, 2, 3):
        ids, color = build_regions(labels, 2, min_area_px=100, detail=detail, detail_weight=weight)
        kept[weight] = len(color) == 2 and (ids[10:16, 10:16] != ids[0, 0]).all()
    assert kept == {1: False, 2: False, 3: True}
    np.testing.assert_array_equal(
        build_regions(labels, 2, 100, detail=detail, detail_weight=1)[0], build_regions(labels, 2, 100)[0]
    )
    with pytest.raises(ValueError):
        build_regions(labels, 2, 100, detail=detail, detail_weight=0)



def _speckled(seed: int, shape: tuple[int, int] = (60, 80), colors: int = 4) -> np.ndarray:
    """Blocky random labels: 4 x 4 cells of random colors, so the page has regions of many sizes to merge."""
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, colors, size=(shape[0] // 4, shape[1] // 4), dtype=np.int32)
    return np.ascontiguousarray(np.kron(cells, np.ones((4, 4), dtype=np.int32)))


def test_a_pixel_counting_half_makes_a_region_there_need_twice_the_pixels():
    # Weighing every pixel at a half is the same as asking for twice the smallest region; at a quarter, four times;
    # at an eighth, eight.
    for seed in range(4):
        labels = _speckled(seed)
        for times in (2, 4, 8):
            weights = np.full(labels.shape, WEIGHT_UNIT // times, dtype=np.uint8)
            ids, color = build_regions(labels, 4, 24, weights=weights)
            expected_ids, expected_color = build_regions(labels, 4, 24 * times)
            np.testing.assert_array_equal(ids, expected_ids)
            np.testing.assert_array_equal(color, expected_color)


def test_a_half_weight_over_part_of_the_page_merges_its_regions_to_twice_the_size():
    labels = _speckled(7, (80, 80))
    simpler = np.zeros(labels.shape, dtype=bool)
    simpler[:, :40] = True
    weights = np.where(simpler, WEIGHT_UNIT // 2, WEIGHT_UNIT).astype(np.uint8)
    ids, _color = build_regions(labels, 4, 30, weights=weights)
    sizes = np.bincount(ids.reshape(-1))
    for region in np.unique(ids):
        inside = simpler[ids == region]
        if inside.all():
            assert sizes[region] >= 60  # wholly where it counts half: twice the smallest region
        elif not inside.any():
            assert sizes[region] >= 30
    # The other half of the page needs only the smallest region, and so keeps more of them.
    assert len(np.unique(ids[:, 40:])) > len(np.unique(ids[:, :40]))


def test_a_weight_map_of_whole_counts_gives_the_regions_the_detail_gave():
    for seed in range(4):
        labels = _speckled(seed)
        detail = np.zeros(labels.shape, dtype=bool)
        detail[10:40, 20:60] = True
        for weight in (1, 2, 3, 4):
            weights = weight_map(labels.shape, detail, weight)
            ids, color = build_regions(labels, 4, 30, 3.0, weights=weights)
            expected_ids, expected_color = build_regions(labels, 4, 30, 3.0, detail=detail, detail_weight=weight)
            np.testing.assert_array_equal(ids, expected_ids)
            np.testing.assert_array_equal(color, expected_color)
        once = np.full(labels.shape, WEIGHT_UNIT, dtype=np.uint8)
        np.testing.assert_array_equal(build_regions(labels, 4, 30, weights=once)[0], build_regions(labels, 4, 30)[0])


def test_a_light_weight_never_makes_a_region_thinner_than_the_brush():
    # A strip 3 px wide is too thin for a 7 px brush wherever it lies, at any weight: it goes into its neighbors.
    labels = np.zeros((60, 60), dtype=np.int32)
    labels[:, 30:33] = 1
    for eighths in (1, 2, WEIGHT_UNIT, 16 * WEIGHT_UNIT):
        weights = np.full(labels.shape, eighths, dtype=np.uint8)
        ids, color = build_regions(labels, 2, 4, 7.0, weights=weights)
        assert (color[ids] == 0).all()


def test_the_weight_map_is_none_where_every_pixel_counts_once():
    detail = np.zeros((10, 10), dtype=bool)
    assert weight_map((10, 10)) is None
    assert weight_map((10, 10), detail, 3) is None
    detail[2:5, 2:5] = True
    assert weight_map((10, 10), detail, 1) is None
    weights = weight_map((10, 10), detail, 3, elsewhere=2)
    assert weights.dtype == np.uint8 and weights[3, 3] == 3 * WEIGHT_UNIT and weights[0, 0] == 2
    with pytest.raises(ValueError):
        weight_map((10, 10), detail, 0)
    with pytest.raises(ValueError):
        weight_map((10, 10), elsewhere=0)
    with pytest.raises(ValueError):
        build_regions(np.zeros((10, 10), dtype=np.int32), 1, 4, weights=np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        build_regions(np.zeros((10, 10), dtype=np.int32), 1, 4, weights=np.ones((5, 5), dtype=np.uint8))


def _triangle(apex_deg: float) -> np.ndarray:
    """A triangle of color 1 on 0, 160 x 140: its point ``apex_deg`` sharp at row 80, column 125, its sides 70 px."""
    half = math.radians(apex_deg) / 2
    point = np.array([125.0, 80.0])
    corners = [point, point + (-70, -70 * math.tan(half)), point + (-70, 70 * math.tan(half))]
    labels = np.zeros((160, 140), dtype=np.int32)
    cv2.fillPoly(labels, [np.round(np.array(corners) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
    return labels


def test_a_corner_s_tip_is_as_deep_and_as_long_as_its_angle_says():
    # In brush radii: area over base, and how far the point lies beyond the circle the brush stops at.
    assert regions_module.tip_depth(90) == pytest.approx(0.137, abs=1e-3)
    assert regions_module.tip_depth(30) == pytest.approx(0.926, abs=1e-3)
    assert regions_module.tip_length(60) == pytest.approx(1.0)
    assert regions_module.tip_length(20) == pytest.approx(4.759, abs=1e-3)
    assert regions_module.tip_depth(180) == regions_module.tip_length(180) == 0
    with pytest.raises(ValueError):
        regions_module.tip_depth(0)


@pytest.mark.parametrize("apex_deg", [20, 30, 45, 60])
def test_a_corner_keeps_its_point_down_to_the_sharpest_corner_kept(apex_deg):
    labels = _triangle(apex_deg)
    triangle, point = labels == 1, (80, 125)

    rounded = _painted(*build_regions(labels, 2, 20, 10.0))
    kept = _painted(*build_regions(labels, 2, 20, 10.0, corners=CornerRule(apex_deg, 0.0)))
    blunter = _painted(*build_regions(labels, 2, 20, 10.0, corners=CornerRule(apex_deg + 15, 0.0)))

    assert rounded[point] == 0 and blunter[point] == 0  # a 10 px brush rounds the point off
    assert kept[point] == 1 and (triangle & (kept != 1)).sum() <= 1  # unless a corner that sharp is kept
    assert not (~triangle & (kept == 1)).any()  # which takes nothing from the region round it


def test_a_strip_narrower_than_half_the_brush_is_no_corner_however_sharp_the_corners_kept():
    # The thin tail of ``test_the_thin_tail_of_a_region_is_handed_over_where_its_own_brush_stops_reaching``: 3 px wide,
    # under half the 7 px brush, where it leaves its block.
    labels = np.zeros((40, 60), dtype=np.int32)
    labels[10:30, 10:30] = 1
    labels[19:22, 30:42] = 1

    region_id_map, region_color = build_regions(labels, 2, 4, 7.0, corners=CornerRule(5.0, 0.0))

    assert (_painted(region_id_map, region_color)[19:22, 38:42] == 0).all()


def test_a_needle_is_no_corner_however_wide_it_is_where_it_leaves_its_region():
    # A 2 px needle 40 px long, out of a block on a root that narrows from 14 px: a 20 degree corner's tip of the
    # 10 px brush ends 24 px beyond it.
    labels = np.zeros((80, 120), dtype=np.int32)
    labels[20:60, 10:50] = 1
    cv2.fillPoly(labels, [np.array([(50, 33), (50, 47), (58, 41), (58, 39)], dtype=np.int32)], 1)
    labels[39:41, 50:90] = 1

    painted = _painted(*build_regions(labels, 2, 20, 10.0, corners=CornerRule(20.0, 0.0)))

    assert (painted[39:41, 66:90] == 0).all()  # all but its root


def test_a_corner_the_picture_does_not_show_plainly_is_rounded_all_the_same():
    labels = _triangle(30)
    point = (80, 125)
    for triangle_bgr, kept in (((40, 40, 160), True), ((150, 150, 150), False)):
        palette = np.array([(160, 160, 160), triangle_bgr], dtype=np.uint8)  # 4 ΔE00 apart, or far
        picture = palette[labels]
        rule = CornerRule(20.0, regions_module.CORNER_CONTRAST_DE00, picture, palette)
        assert (_painted(*build_regions(labels, 2, 20, 10.0, corners=rule))[point] == 1) == kept
        # With no contrast asked for, the shape is enough.
        shape_only = CornerRule(20.0, 0.0, picture, palette)
        assert _painted(*build_regions(labels, 2, 20, 10.0, corners=shape_only))[point] == 1


def test_corner_tips_are_what_a_brush_can_not_reach_of_a_corner_s_point():
    labels = _triangle(30)

    tips = corner_tips(labels, 2, 10.0, 20.0)

    assert tips[80, 124] and not tips[80, 60]  # at the point, not in the middle
    # In the triangle, near its corners (its point, and the two 75 degree ones); round it, only in the page's corners.
    ys, xs = np.nonzero(tips & (labels == 1))
    corners = np.array([(80, 125), (61, 55), (99, 55)])
    assert (np.hypot(ys[:, None] - corners[:, 0], xs[:, None] - corners[:, 1]).min(axis=1) < 30).all()
    ys, xs = np.nonzero(tips & (labels == 0))
    assert (np.minimum(ys, 159 - ys) < 5).all() and (np.minimum(xs, 139 - xs) < 5).all()
    assert not corner_tips(labels, 2, 10.0, 180.0).any()
    assert corner_tips(labels, 2, 10.0, 45.0)[80, 124] == False  # noqa: E712 - a 30 degree point is too sharp for 45
