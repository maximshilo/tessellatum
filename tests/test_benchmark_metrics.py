"""Sanity checks for the benchmark harness's quality metrics."""

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench_metrics as bm  # noqa: E402
from tessellatum.core import difficulty, pipeline, render  # noqa: E402
from tessellatum.core.regions import extract_regions  # noqa: E402

# Reference pairs from Sharma, Wu & Dalal (2005), "The CIEDE2000 color-difference formula".
SHARMA_PAIRS = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]

# Pixels within 2.5 px of the center: a 5 x 5 square without its corner pixels.
BRUSH_5PX = 5.0


def test_ciede2000_matches_published_reference_values():
    lab1 = np.array([pair[0] for pair in SHARMA_PAIRS])
    lab2 = np.array([pair[1] for pair in SHARMA_PAIRS])
    expected = [pair[2] for pair in SHARMA_PAIRS]

    assert bm.ciede2000(lab1, lab2) == pytest.approx(expected, abs=1e-4)


def test_ssim_is_one_for_identical_images_and_drops_with_noise():
    rng = np.random.default_rng(0)
    gradient = np.linspace(40, 200, 64, dtype=np.float64)
    image = np.repeat(np.tile(gradient, (64, 1))[:, :, None], 3, axis=2).astype(np.uint8)
    noisy = np.clip(image.astype(np.int16) + rng.integers(-40, 40, size=image.shape), 0, 255).astype(np.uint8)

    assert bm.ssim_gray(image, image) == pytest.approx(1.0)
    assert bm.ssim_gray(image, noisy) < 0.9


def test_paint_fills_regions_with_their_palette_color():
    region_id_map = np.array([[0, 1], [1, 2]])
    region_color = np.array([2, 0, 1])
    palette_bgr = np.array([[0, 0, 0], [10, 20, 30], [255, 255, 255]], dtype=np.uint8)

    painted = bm.paint(region_id_map, region_color, palette_bgr)

    assert painted[0, 0].tolist() == [255, 255, 255]
    assert painted[0, 1].tolist() == [0, 0, 0]
    assert painted[1, 1].tolist() == [10, 20, 30]


def test_partition_identical_ignores_region_ids():
    a = np.array([[0, 0, 1], [2, 2, 1]])
    relabeled = np.array([[5, 5, 3], [4, 4, 3]])
    different = relabeled.copy()
    different[1, 0] = 5

    assert bm.partition_identical(a, relabeled)
    assert not bm.partition_identical(a, different)


def test_boundary_f1_tolerates_only_small_shifts():
    a = np.zeros((40, 40), dtype=np.int32)
    a[:, 20:] = 1
    shifted_1px = np.zeros_like(a)
    shifted_1px[:, 21:] = 1
    shifted_6px = np.zeros_like(a)
    shifted_6px[:, 26:] = 1

    assert bm.boundary_f1(a, a) == 1.0
    assert bm.boundary_f1(a, shifted_1px) == 1.0
    assert bm.boundary_f1(a, shifted_6px) == 0.0


def test_label_coverage_counts_the_regions_that_carry_a_number():
    regions = [
        SimpleNamespace(region_id=0, area=60),
        SimpleNamespace(region_id=3, area=30),
        SimpleNamespace(region_id=7, area=10),
    ]

    coverage = bm.label_coverage(regions, {3, 7}, total_px=200)

    assert coverage == pytest.approx({"labeled_region_fraction": 2 / 3, "labeled_area_fraction": 0.2})


def test_unlabeled_regions_are_counted_from_the_region_map():
    # Region 5 might be too small to get an outline, but it is on the page all the same.
    region_id_map = np.array([[0, 0, 2, 2], [5, 5, 2, 2]])

    assert bm.unlabeled_regions(region_id_map, {2, 9}) == {"unlabeled_regions": 2, "unlabeled_area_fraction": 0.5}


def test_label_sizes_are_judged_in_points_at_print_size():
    scale = bm.print_size.PrintScale(size_px=(800, 600), landscape=True, px_per_mm=2 * 72 / 25.4)  # 2 px per pt

    assert bm.label_sizes([26, 10, 13, 20], scale) == pytest.approx({"small_label_fraction": 0.25, "min_label_pt": 5.0})
    assert bm.label_sizes([], scale) == {"small_label_fraction": None, "min_label_pt": None}


def _page_with_a_line(column: int, ink: int = 0) -> np.ndarray:
    """A 20 x 40 line layer, bare paper but for a vertical line one pixel wide at ``column``, ``ink`` as dark."""
    lines = np.full((20, 40), 255, dtype=np.uint8)
    lines[:, column] = ink
    return lines


def test_a_number_with_any_line_ink_in_its_box_is_on_a_line():
    lines = _page_with_a_line(20)
    boxes = [
        (10, 0, 20, 4),  # ends just short of the line: its last pixel is column 19
        (15, 5, 25, 9),  # across it
        (20, 10, 26, 14),  # starts on it
        (21, 15, 30, 19),  # beside it
    ]

    assert bm.label_clearance(boxes, lines) == {"labels_on_lines": 2, "overlapping_labels": 0}


def test_the_faint_edge_of_a_line_is_the_line_for_a_number_too():
    # As for enclosure: an anti-aliased line's pale edge is the line, not bare paper.
    assert bm.label_clearance([(15, 5, 25, 12)], _page_with_a_line(20, ink=254))["labels_on_lines"] == 1


def test_a_box_covers_every_pixel_it_reaches_into():
    # Versions before 0.1.25 centred their numbers on half pixels.
    lines = _page_with_a_line(20)

    assert bm.label_clearance([(10.5, 5, 20.5, 12)], lines)["labels_on_lines"] == 1
    assert bm.label_clearance([(10.5, 5, 19.5, 12)], lines)["labels_on_lines"] == 0


def test_a_leader_line_counts_as_a_line_on_a_number():
    lines, leaders = _page_with_a_line(0, ink=255), _page_with_a_line(30)
    boxes = [(25, 5, 35, 12), (5, 5, 15, 12)]

    assert bm.label_clearance(boxes, lines)["labels_on_lines"] == 0
    assert bm.label_clearance(boxes, lines, leaders)["labels_on_lines"] == 1


def test_overlapping_labels_counts_each_number_overlapping_another():
    boxes = [
        (0, 0, 10, 8),
        (9, 7, 19, 15),  # overlaps the first by one pixel
        (19, 8, 29, 15),  # beside the second, sharing the edge down its right side: no overlap
        (40, 0, 50, 8),
        (42, 2, 48, 6),  # inside the fourth
    ]

    assert bm.label_clearance(boxes, None) == {"labels_on_lines": None, "overlapping_labels": 4}
    assert bm.label_clearance([], _page_with_a_line(20)) == {"labels_on_lines": 0, "overlapping_labels": 0}


def _bands(middle_rows: int) -> np.ndarray:
    """A page 30 px wide: an 8-row band, a band of ``middle_rows`` rows, and another 8-row band."""
    return np.repeat([10] * 8 + [20] * middle_rows + [30] * 8, 30).reshape(-1, 30)


def test_a_bar_as_wide_as_the_brush_loses_only_its_corners():
    wide, narrow = _bands(5), _bands(4)

    assert bm.sliver_mask(wide, BRUSH_5PX)[wide == 20].sum() == 4
    assert bm.sliver_mask(narrow, BRUSH_5PX)[narrow == 20].all()
    # 1 pixel at each corner of the outer bands, and all of the 4 x 30 bar.
    assert bm.sliver_share(narrow, BRUSH_5PX) == (8 + 120) / (20 * 30)


def test_a_ring_is_all_sliver_once_the_brush_is_wider_than_it():
    page = np.ones((20, 20), dtype=np.int32)
    page[5:15, 5:15] = 2  # a 10 x 10 square inside a square ring 5 px wide

    five, seven = bm.sliver_mask(page, BRUSH_5PX), bm.sliver_mask(page, 7.0)

    # A 5 px brush misses only the outer corner pixels of the ring and the corner pixels of the square.
    assert (five[page == 1].sum(), five[page == 2].sum()) == (4, 4)
    # A 7 px brush fits nowhere in the ring, and misses 3 pixels in each corner of the square.
    assert (seven[page == 1].sum(), seven[page == 2].sum()) == (400 - 100, 4 * 3)


def test_a_dumbbell_handle_is_sliver_except_where_the_brush_reaches_in_from_the_ends():
    page = np.zeros((15, 30), dtype=np.int32)
    page[3:12, 3:12] = 1  # two 9 x 9 squares...
    page[3:12, 18:27] = 1
    page[6:9, 12:18] = 1  # ...joined by a 3 px thick, 6 px long handle

    slivers = bm.sliver_mask(page, BRUSH_5PX)

    assert slivers[6:9, 13:17].all()
    assert not slivers[6:9, [12, 17]].any()  # a brush inside a square reaches 1 px into the handle
    assert slivers[page == 1].sum() == 2 * 4 + 3 * 4  # 4 corner pixels per square, and the handle's middle


def _brute_force_slivers(region_id_map: np.ndarray, width: float) -> np.ndarray:
    """``sliver_mask`` straight from its definition: try the brush at every pixel."""
    h, w = region_id_map.shape
    reach = int(width // 2)
    brush = [
        (dy, dx)
        for dy in range(-reach, reach + 1)
        for dx in range(-reach, reach + 1)
        if dy * dy + dx * dx <= (width / 2) ** 2
    ]
    painted = np.zeros((h, w), dtype=bool)
    for y, x in np.argwhere(region_id_map >= 0):
        spots = [(y + dy, x + dx) for dy, dx in brush]
        if all(0 <= sy < h and 0 <= sx < w and region_id_map[sy, sx] == region_id_map[y, x] for sy, sx in spots):
            for sy, sx in spots:
                painted[sy, sx] = True
    return (region_id_map >= 0) & ~painted


@pytest.mark.parametrize("seed", range(3))
def test_sliver_mask_matches_trying_the_brush_at_every_pixel(seed):
    rng = np.random.default_rng(seed)
    field = cv2.GaussianBlur(rng.random((30, 40)).astype(np.float32), (0, 0), 2.0)
    region_id_map = np.digitize(field, np.quantile(field, [0.25, 0.5, 0.75])).astype(np.int32) * 7
    region_id_map[rng.random(region_id_map.shape) < 0.02] = -1  # pixels in no region

    for width in (4.0, 5.0, rng.uniform(2.0, 10.0)):
        np.testing.assert_array_equal(bm.sliver_mask(region_id_map, width), _brute_force_slivers(region_id_map, width))


def test_gradient_slivers_are_the_share_of_the_gradient_areas_in_slivers():
    slivers = np.zeros((10, 20), dtype=bool)
    slivers[:, :2] = True  # 20 sliver pixels, in columns 0 and 1

    # Columns 0-3 hold all 20 of them in 40 pixels, columns 10-19 none in 100: 20 of 140 over both, half in the first.
    assert bm.gradient_slivers(slivers, [(0, 0, 4, 10), (10, 0, 10, 10)]) == {
        "gradient_sliver_fraction": pytest.approx(20 / 140),
        "gradient_sliver_fraction_max": 0.5,
    }
    # A pixel two boxes hold counts once over all of them, and in each box it is in.
    assert bm.gradient_slivers(slivers, [(0, 0, 4, 10), (0, 0, 2, 10)]) == {
        "gradient_sliver_fraction": 0.5,
        "gradient_sliver_fraction_max": 1.0,
    }
    # A box holds the pixels whose middle it holds: [0.6, 1.6) holds column 1 (1.5), [1.6, 2.6) column 2 (2.5).
    assert bm.gradient_slivers(slivers, [(0.6, 0.0, 1.0, 10.0)])["gradient_sliver_fraction"] == 1.0
    assert bm.gradient_slivers(slivers, [(1.6, 0.0, 1.0, 10.0)])["gradient_sliver_fraction"] == 0.0
    # A box off the page holds nothing, and does not count towards the largest share, listed first or last.
    assert bm.gradient_slivers(slivers, [(0, 0, 4, 10), (30, 0, 5, 5)])["gradient_sliver_fraction_max"] == 0.5
    assert bm.gradient_slivers(slivers, [(30, 0, 5, 5), (0, 0, 4, 10)])["gradient_sliver_fraction_max"] == 0.5
    none = {"gradient_sliver_fraction": None, "gradient_sliver_fraction_max": None}
    assert bm.gradient_slivers(slivers, []) == none
    assert bm.gradient_slivers(slivers, [(30, 0, 5, 5)]) == none
    # Wholly above or left of the page too, however far: an end before the page's start holds nothing.
    assert bm.gradient_slivers(slivers, [(0, -3, 5, 2), (-4, 0, 2, 3), (-1.2, 2, 1.6, 3)]) == none
    # A box reaching past the page's start holds what it covers of it: [-3, 1.6) holds columns 0 and 1.
    assert bm.gradient_slivers(slivers, [(-3.0, 0.0, 4.6, 10.0)])["gradient_sliver_fraction"] == 1.0


def _strip(rows: int, length: int, top: int = 20) -> np.ndarray:
    """A strip ``rows`` x ``length`` (region 1) lying in a 60 x 100 page of region 0, 10 px from its left edge."""
    page = np.zeros((60, 100), dtype=np.int32)
    page[top : top + rows, 10 : 10 + length] = 1
    return page


def test_a_band_is_a_region_no_wide_brush_fits_in_and_long_for_its_width():
    # The middle row of a 5-row strip lies 3 px from the rows outside it: a brush fits up to 6 px wide, as in
    # sliver_mask, where a brush covers the pixels within half its width of its middle.
    strip = _strip(5, 80)
    assert bm.band_regions(strip, 6.0) == {"band_regions": 1, "band_area_fraction": 400 / 6000}
    assert bm.band_regions(strip, 5.99) == {"band_regions": 0, "band_area_fraction": 0.0}
    assert bm.sliver_mask(strip, 6.0)[strip == 1].all() and not bm.sliver_mask(strip, 5.99)[strip == 1].all()
    # Four times as long as it is wide: an area of at least 4 x 6² = 144 px, 29 columns of 5 and not 28.
    assert bm.band_regions(_strip(5, 29), 6.0)["band_regions"] == 1
    assert bm.band_regions(_strip(5, 28), 6.0)["band_regions"] == 0
    assert bm.band_regions(_strip(5, 28), 6.0, min_elongation=3.8)["band_regions"] == 1  # 140 >= 3.8 x 36
    # A strip of 4 rows: its middle two are 2 px from the rows outside, so it is 4 px wide, and a band from an area of
    # exactly 4 x 4² = 64 px on: 16 columns, and not 15.
    assert bm.band_regions(_strip(4, 16), 4.0)["band_regions"] == 1
    assert bm.band_regions(_strip(4, 15), 4.0)["band_regions"] == 0
    # The page around the strip is 36 px wide below it (rows 25-59 are 18 px from row 24 and from the row off the
    # page), and long enough for that: a band too from 36 px on.
    assert bm.band_regions(strip, 35.9)["band_regions"] == 1
    assert bm.band_regions(strip, 36.0) == {"band_regions": 2, "band_area_fraction": 1.0}


def test_a_band_s_width_runs_to_the_page_edge_and_to_pixels_in_no_region():
    # A 3-row strip along the top edge: its middle row is 2 px from the row off the page and from the row below.
    top = _strip(3, 80, top=0)
    assert bm.band_regions(top, 4.0)["band_regions"] == 1
    assert bm.band_regions(top, 3.99)["band_regions"] == 0
    # The same strip walled by pixels in no region rather than by another region.
    walled = np.full((60, 100), -1, dtype=np.int32)
    walled[20:23, 10:90] = 1
    assert bm.band_regions(walled, 4.0) == {"band_regions": 1, "band_area_fraction": 240 / 6000}
    assert bm.band_regions(walled, 3.99)["band_regions"] == 0
    assert bm.band_regions(np.full((5, 5), -1, dtype=np.int32), 4.0) == {"band_regions": 0, "band_area_fraction": 0.0}


@pytest.mark.parametrize("seed", range(3))
def test_a_region_is_narrow_for_bands_where_the_brush_paints_none_of_it(seed):
    # With no length asked of it, a band is a region all slivers to a brush that wide: the brush sliver_mask tries.
    rng = np.random.default_rng(seed)
    field = cv2.GaussianBlur(rng.random((30, 40)).astype(np.float32), (0, 0), 1.5)
    levels = np.digitize(field, np.quantile(field, [0.2, 0.4, 0.6, 0.8])).astype(np.int32)
    count, region_id_map = 0, np.full(levels.shape, -1, dtype=np.int32)
    for level in range(5):  # each connected patch of a level is a region of its own
        n, labels = cv2.connectedComponents((levels == level).astype(np.uint8), connectivity=4)
        region_id_map[labels > 0] = labels[labels > 0] - 1 + count
        count += n - 1
    region_id_map[rng.random(region_id_map.shape) < 0.02] = -1  # pixels in no region

    for width in (3.0, 5.0, rng.uniform(2.0, 9.0)):
        slivers = bm.sliver_mask(region_id_map, width)
        ids = region_id_map[region_id_map >= 0]
        all_sliver = sum(slivers[region_id_map == r].all() for r in np.unique(ids))
        assert bm.band_regions(region_id_map, width, min_elongation=0)["band_regions"] == all_sliver


def test_compactness_of_rectangles_uses_the_crofton_perimeter():
    page = np.zeros((20, 30), dtype=np.int32)
    page[2:15, 2:15] = 1  # a 13 x 13 square
    page[17, 5:15] = 2  # a 1 x 10 bar

    def expected(width: int, height: int) -> float:
        # A rectangle crosses 2 lines per row and per column, and 2 (width + height - 1) along each diagonal.
        crossings = 2 * (width + height) + 2 * (2 * (width + height - 1)) * np.sqrt(0.5)
        return 4 * np.pi * width * height / (np.pi / 8 * crossings) ** 2

    assert bm.compactness(page)[1:] == pytest.approx([expected(13, 13), expected(10, 1)], rel=1e-12)


def test_compactness_is_near_one_for_a_disk_and_does_not_depend_on_orientation():
    yy, xx = np.mgrid[-45:46, -45:46]
    squared_radius = xx**2 + yy**2
    disk = (squared_radius <= 30**2).astype(np.int32)
    ring = ((squared_radius <= 40**2) & (squared_radius > 20**2)).astype(np.int32)
    square = ((np.abs(xx) <= 20) & (np.abs(yy) <= 20)).astype(np.int32)
    diamond = (np.abs(xx) + np.abs(yy) <= 29).astype(np.int32)  # about the same square, turned 45°

    assert bm.compactness(disk)[1] == pytest.approx(1.0, abs=0.03)
    assert bm.compactness(ring)[1] == pytest.approx((40 - 20) / (40 + 20), abs=0.01)  # 4πA/P² of an annulus
    assert bm.compactness(diamond)[1] == pytest.approx(bm.compactness(square)[1], rel=0.03)


def test_compactness_is_capped_at_one_for_tiny_regions():
    page = np.zeros((5, 5), dtype=np.int32)
    page[2, 2] = 1

    assert bm.compactness(page)[1] == 1.0


def test_paintability_metrics_of_a_page_without_regions():
    empty = np.full((4, 6), -1, dtype=np.int32)

    assert bm.sliver_share(empty, BRUSH_5PX) == 0.0
    assert bm.unlabeled_regions(empty, set()) == {"unlabeled_regions": 0, "unlabeled_area_fraction": 0.0}
    assert bm.compactness_stats(empty) == {"compactness_median": None, "compactness_p10": None}


def _drawn_lines(region_id_map: np.ndarray) -> list[np.ndarray]:
    """The lines today's renderer draws for a region map: one per boundary."""
    regions = extract_regions(region_id_map, np.arange(int(region_id_map.max()) + 1, dtype=np.int32))
    return render.render_page(region_id_map.shape[::-1], regions, region_id_map).strokes


def _outlines_of_every_region(region_id_map: np.ndarray) -> list[np.ndarray]:
    """What a renderer that outlines every region on its own would draw, as closed polylines."""
    regions = extract_regions(region_id_map, np.arange(int(region_id_map.max()) + 1, dtype=np.int32))
    contours = [r.contour.reshape(-1, 2).astype(np.float64) for r in regions]
    return [np.vstack([c, c[:1]]) for c in contours]


def test_two_outlines_along_a_boundary_count_double_and_one_shared_line_counts_once():
    image = np.full((40, 60, 3), 230, dtype=np.uint8)
    image[:, 30:] = 20
    params = difficulty.DifficultyParams(num_colors=2, min_region_area_mm2=500.0, blur_sigma=0.0)
    analysis = pipeline.generate(image, params, long_edge=60, collect_analysis=True).analysis

    lone_line = bm.boundary_lines(analysis.region_id_map, [np.array([[29.5, 0.0], [29.5, 39.0]])])
    assert lone_line["lines_per_boundary"] == lone_line["lines_per_boundary_clear"] == 1.0
    assert (lone_line["doubled_boundary_fraction"], lone_line["undrawn_boundary_fraction"]) == (0.0, 0.0)

    # Today's renderer draws that line once, plus the page edge on either side of
    # it. The two meet it at the top and bottom of the page, and a line counts
    # wherever it passes within a pixel, so the boundary's first and last pixel
    # edge see all three. That is what the clear count leaves out.
    assert len(analysis.strokes) == 3
    assert bm.boundary_lines(analysis.region_id_map, analysis.strokes) == {
        "lines_per_boundary": 1 + 2 * 2 / 40,
        "lines_per_boundary_clear": 1.0,
        "clear_boundary_fraction": 34 / 40,  # three pixel edges at each end of it lie within 2.5 px of a junction
        "doubled_boundary_fraction": 2 / 40,
        "undrawn_boundary_fraction": 0.0,
    }
    # Leaving junctions out must not hide the doubling it is there to catch:
    # an outline round each region still counts two, clear of them or not.
    doubled = bm.boundary_lines(analysis.region_id_map, _outlines_of_every_region(analysis.region_id_map))
    assert doubled["lines_per_boundary"] == doubled["lines_per_boundary_clear"] == 2.0
    assert doubled["doubled_boundary_fraction"] == 1.0
    # A page with no lines at all: every boundary undrawn, clear of junctions or not.
    assert bm.boundary_lines(analysis.region_id_map, []) == {
        "lines_per_boundary": 0.0,
        "lines_per_boundary_clear": 0.0,
        "clear_boundary_fraction": 34 / 40,
        "doubled_boundary_fraction": 0.0,
        "undrawn_boundary_fraction": 1.0,
    }


def test_the_page_is_enclosed_when_no_white_area_covers_two_regions():
    ids = np.zeros((9, 9), dtype=np.int32)
    ids[:, 4:] = 1
    outlines = np.asarray(render.render_page((9, 9), [], ids).outlines)

    assert bm.enclosure(ids, outlines) == {"unenclosed_area_fraction": 0.0, "unenclosed_areas": 0, "split_regions": 0}

    with_a_gap = outlines.copy()
    with_a_gap[4, 3:6] = bm.BARE_PAPER  # rub out the pixels of line between the regions

    leaked = bm.enclosure(ids, with_a_gap)
    assert leaked["unenclosed_areas"] == 1
    assert leaked["unenclosed_area_fraction"] == pytest.approx(
        (with_a_gap == bm.BARE_PAPER).sum() / ids.size
    )
    assert leaked["split_regions"] == 0


def test_the_faint_edge_of_an_anti_aliased_line_is_line_rather_than_a_gap_in_it():
    # A line thinner than a pixel inks every pixel it runs through only partly.
    # None of that is paper the paint can run across.
    ids = np.zeros((9, 9), dtype=np.int32)
    ids[:, 4:] = 1
    style = dataclasses.replace(render.PageStyle(), line_width_mm=0.05, min_line_width_px=0.5)
    outlines = np.asarray(render.render_page((9, 9), [], ids, style).outlines)

    assert 0 < outlines[4, 3] < bm.BARE_PAPER  # partly inked, which is what the test is about
    assert bm.enclosure(ids, outlines)["unenclosed_areas"] == 0


def test_a_region_pinched_shut_by_its_own_lines_is_split_but_still_enclosed():
    ids = np.zeros((15, 20), dtype=np.int32)
    ids[:5, 8:12] = 1  # two neighbors that leave region 0 a neck five pixels wide between them
    ids[10:, 8:12] = 2
    outlines = np.asarray(render.render_page((20, 15), [], ids).outlines)
    pinched = outlines.copy()
    pinched[5:10, 8:12] = 0  # ink the whole neck shut, as a wider line would

    assert bm.enclosure(ids, outlines)["split_regions"] == 0
    assert bm.enclosure(ids, pinched) == {
        "unenclosed_area_fraction": 0.0,
        "unenclosed_areas": 0,
        "split_regions": 1,
    }


def test_ink_counts_a_pale_pixel_for_as_much_of_it_as_is_covered():
    black_on_white = np.full((10, 10, 3), 255, dtype=np.uint8)
    black_on_white[:, :2] = 0  # a fifth of the page, solid

    assert bm.ink_fraction(black_on_white) == pytest.approx(0.2)

    half_covered = np.full((10, 10, 3), 255, dtype=np.uint8)
    half_covered[:, :2] = 128  # the same fifth, half as dark

    assert bm.ink_fraction(half_covered) == pytest.approx(0.2 * (255 - 128) / 255)
    assert bm.ink_fraction(np.full((10, 10, 3), 255, dtype=np.uint8)) == 0.0


def test_a_line_runs_along_a_boundary_within_a_pixel_of_it_and_counts_once():
    page = np.zeros((20, 20), dtype=np.int32)
    page[:, 10:] = 1  # the boundary lies between columns 9 and 10

    def lines_at(x: float) -> float:
        there_and_back = np.array([[x, 0.0], [x, 19.0], [x, 0.0]])
        return bm.boundary_lines(page, [there_and_back])["lines_per_boundary"]

    assert [lines_at(x) for x in (7, 8, 9, 10, 11, 12)] == [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]


def test_a_boundary_under_printed_ink_is_the_ink_s_and_ends_there_as_at_a_junction():
    page = np.zeros((40, 40), dtype=np.int32)
    page[:, 20:] = 1  # two regions, their boundary between columns 19 and 20 ...
    printed = np.zeros(page.shape, dtype=bool)
    printed[18:22, :] = True  # ... crossed by a stroke both paint over, where the page draws no line
    drawn = [np.array([[19.5, 0.0], [19.5, 17.0]]), np.array([[19.5, 22.0], [19.5, 39.0]])]  # ending at the ink

    as_regions = bm.boundary_lines(page, drawn)
    as_ink = bm.boundary_lines(page, drawn, printed=printed)

    assert as_regions["undrawn_boundary_fraction"] > 0  # the edges under the stroke, with no line drawn
    assert as_ink["undrawn_boundary_fraction"] == 0 and as_ink["lines_per_boundary_clear"] == 1.0
    assert as_ink["clear_boundary_fraction"] < as_regions["clear_boundary_fraction"]  # the ink ends the boundary


def test_the_page_edge_is_not_a_boundary():
    page = np.zeros((10, 10), dtype=np.int32)
    frame = np.array([[0.0, 0.0], [9.0, 0.0], [9.0, 9.0], [0.0, 9.0], [0.0, 0.0]])

    assert bm.boundary_lines(page, [frame]) == {
        "lines_per_boundary": None,
        "lines_per_boundary_clear": None,
        "clear_boundary_fraction": None,
        "doubled_boundary_fraction": None,
        "undrawn_boundary_fraction": None,
    }
    assert bm.same_color_boundary_share(page, np.array([0])) is None


def test_same_color_boundary_share_is_the_boundary_between_regions_of_one_color():
    stripes = np.repeat([[0] * 10 + [1] * 10 + [2] * 10], 12, axis=0)  # two boundaries of the same length

    assert bm.same_color_boundary_share(stripes, np.array([4, 4, 7])) == 0.5
    assert bm.same_color_boundary_share(stripes, np.array([4, 5, 7])) == 0.0


def _staircase(step: int, steps: int) -> np.ndarray:
    """A polyline going ``step`` px right, then ``step`` px down, ``steps`` times."""
    return np.array([[10 + step * ((k + 1) // 2), 10 + step * (k // 2)] for k in range(2 * steps + 1)], dtype=np.float64)


def test_jaggedness_is_one_for_a_straight_line_and_about_root_two_for_a_pixel_staircase():
    page = np.zeros((300, 300), dtype=np.int32)
    tilted = np.array([[10.0, 10.0], [250.0, 90.0]])

    assert bm.jaggedness([tilted], page, 2.0) == pytest.approx(1.0, abs=1e-12)
    assert bm.jaggedness([_staircase(1, 200)], page, 2.0) == pytest.approx(np.sqrt(2), abs=0.005)
    assert bm.jaggedness([_staircase(20, 10)], page, 2.0) == pytest.approx(1.063, abs=0.001)


def test_jaggedness_ignores_corners_where_regions_meet():
    three = np.zeros((100, 100), dtype=np.int32)
    three[:50, 50:] = 1
    three[50:, 50:] = 2  # the three regions meet at (49.5, 49.5)
    corner = np.array([[20.0, 49.5], [49.5, 49.5], [49.5, 90.0]])
    yy, xx = np.mgrid[:80, :80]
    grid = (yy // 20 * 4 + xx // 20).astype(np.int32)

    assert bm.jaggedness([corner], three, 2.0) == pytest.approx(1.0, abs=1e-12)
    # The same corner inside one region gets rounded off.
    assert bm.jaggedness([corner], np.zeros_like(three), 2.0) == pytest.approx(1.018, abs=0.001)
    assert bm.jaggedness(_drawn_lines(grid), grid, 2.0) == pytest.approx(1.0, abs=1e-12)


def test_jaggedness_smooths_a_closed_line_that_meets_no_junction_all_the_way_round():
    angles = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circle = np.column_stack([100 + 50 * np.cos(angles), 100 + 50 * np.sin(angles)])

    # Smoothing a circle by a Gaussian of standard deviation s shrinks it by a factor exp(-s² / 2r²).
    expected = np.exp(2.0**2 / (2 * 50**2))
    assert bm.jaggedness([np.vstack([circle, circle[:1]])], np.zeros((200, 200), dtype=np.int32), 2.0) == pytest.approx(
        expected, abs=1e-4
    )


def test_line_metrics_skip_empty_lines_and_lines_too_short_to_measure():
    page = np.zeros((40, 40), dtype=np.int32)
    page[:, 20:] = 1
    empty, dot, speck = np.zeros((0, 2)), np.array([[10.0, 10.0]]), np.array([[10.0, 10.0], [10.0001, 10.0]])
    straight = np.array([[5.0, 5.0], [30.0, 5.0]])

    assert bm.boundary_lines(page, [empty])["lines_per_boundary"] == 0.0
    # A line shorter than the 0.5 px resampling step is skipped rather than smoothed with a kernel sized to its length.
    assert bm.jaggedness([empty, dot, speck], page, 2.0) is None
    assert bm.jaggedness([empty, dot, speck, straight], page, 2.0) == pytest.approx(1.0, abs=1e-12)


def _two_halves(left_lab, right_lab) -> np.ndarray:
    """A 60 x 60 image in two halves of the given CIE Lab colors."""
    lab = np.empty((60, 60, 3), dtype=np.float32)
    lab[:, :30], lab[:, 30:] = left_lab, right_lab
    return np.clip(np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR) * 255), 0, 255).astype(np.uint8)


def test_source_edges_are_color_steps_above_the_threshold_in_lab_units():
    def edge_pixels(right_lab) -> int:
        return int(bm.source_edges(_two_halves((50, 0, 0), right_lab), 2.2, thresholds=(5.0, 10.0)).sum())

    assert (edge_pixels((59, 0, 0)), edge_pixels((61, 0, 0))) == (0, 60)  # an edge is one pixel per row
    # A change of hue at the same lightness is an edge too.
    assert (edge_pixels((50, 8, 0)), edge_pixels((50, 12, 0))) == (0, 60)


def test_edge_alignment_scores_boundaries_on_and_off_the_source_edges():
    image = np.full((100, 100, 3), 128, dtype=np.uint8)
    image[30:70, 30:70] = (128, 100, 160)
    square = np.zeros((100, 100), dtype=np.int32)
    square[30:70, 30:70] = 1
    one_region = np.zeros_like(square)
    edges, no_edges = bm.source_edges(image, 2.2), bm.source_edges(np.full_like(image, 128), 2.2)

    assert bm.edge_alignment(square, edges, 2.2) == {"edge_precision": 1.0, "edge_recall": 1.0, "edge_f1": 1.0}
    assert bm.edge_alignment(np.roll(square, 6, axis=(0, 1)), edges, 2.2)["edge_f1"] < 0.1
    assert bm.edge_alignment(one_region, edges, 2.2) == {"edge_precision": None, "edge_recall": 0.0, "edge_f1": 0.0}
    assert bm.edge_alignment(square, no_edges, 2.2) == {"edge_precision": 0.0, "edge_recall": None, "edge_f1": 0.0}
    assert bm.edge_alignment(one_region, no_edges, 2.2) == {"edge_precision": None, "edge_recall": None, "edge_f1": None}


def _gray_lightness(value: int) -> float:
    """CIE L* of the sRGB gray ``value``, from the sRGB and CIELAB definitions."""
    c = value / 255
    y = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return 116 * np.cbrt(y) - 16 if y > (6 / 29) ** 3 else y * (29 / 3) ** 3


def _gray_de00(value1: int, value2: int) -> float:
    """CIEDE2000 between two sRGB grays: without chroma, only the lightness term is left."""
    l1, l2 = _gray_lightness(value1), _gray_lightness(value2)
    mid = ((l1 + l2) / 2 - 50) ** 2
    return abs(l1 - l2) / (1 + 0.015 * mid / np.sqrt(20 + mid))


def test_exact_lab_conversion_gives_published_values_and_grays_without_chroma():
    red_green_blue_white_black = np.array([[0, 0, 255], [0, 255, 0], [255, 0, 0], [255, 255, 255], [0, 0, 0]], dtype=np.uint8)
    published = [(53.24, 80.09, 67.20), (87.73, -86.18, 83.18), (32.30, 79.19, -107.86), (100, 0, 0), (0, 0, 0)]
    grays = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)

    # Published values use the sRGB matrix unrounded; the standard's 4-digit one moves red's a* and b* by 0.02.
    assert bm.bgr_to_lab_exact(red_green_blue_white_black) == pytest.approx(np.array(published, dtype=np.float64), abs=0.05)
    lab = bm.bgr_to_lab_exact(grays)
    assert lab[:, 0] == pytest.approx([_gray_lightness(v) for v in range(256)], abs=1e-9)
    assert np.abs(lab[:, 1:]).max() < 1e-9


def test_palette_separation_is_the_smallest_color_difference_and_the_pairs_closer_than_the_minimum():
    grays = [0, 255, 100, 118, 128, 160]
    palette = np.repeat(np.array(grays, dtype=np.uint8)[:, None], 3, axis=1)

    # Closer than 10 ΔE00: 100 and 118 (7.0), 118 and 128 (3.9). Not: 128 and 160 (10.8), 100 and 128 (11.1).
    assert bm.palette_separation(palette) == pytest.approx(
        {"palette_min_de00": _gray_de00(118, 128), "palette_close_pairs": 2}, abs=1e-9
    )
    assert bm.palette_separation(palette, min_de00=11.0)["palette_close_pairs"] == 3


def test_palette_separation_counts_every_close_pair_including_identical_colors_and_needs_two_colors():
    gray, black = [128, 128, 128], [0, 0, 0]
    five_near_grays = np.array([[100 + i] * 3 for i in range(5)], dtype=np.uint8)

    assert bm.palette_separation(np.array([gray, black, gray], dtype=np.uint8)) == {"palette_min_de00": 0.0, "palette_close_pairs": 1}
    assert bm.palette_separation(five_near_grays)["palette_close_pairs"] == 10
    assert bm.palette_separation(np.array([gray], dtype=np.uint8)) == {"palette_min_de00": None, "palette_close_pairs": 0}
    assert bm.palette_separation(np.zeros((0, 3), dtype=np.uint8)) == {"palette_min_de00": None, "palette_close_pairs": 0}


def test_printed_lab_keeps_white_maps_black_to_the_paper_black_and_is_the_identity_at_a_black_of_zero():
    white, black, color = np.array([100.0, 0, 0]), np.array([0.0, 0, 0]), np.array([40.0, 20, -30])
    assert bm.printed_lab(white, 25) == pytest.approx(white, abs=1e-9)
    assert bm.printed_lab(black, 25) == pytest.approx([25, 0, 0], abs=1e-9)
    assert bm.printed_lab(color, 0) == pytest.approx(color)
    assert bm.lab_to_xyz(bm.xyz_to_lab(np.array([0.2, 0.3, 0.4]))) == pytest.approx([0.2, 0.3, 0.4])


def test_printed_distance_shrinks_near_black_pairs_and_leaves_light_ones_as_they_are():
    def share(low, high):
        a, b = np.array([low, 0.0, 0]), np.array([high, 0.0, 0])
        return float(bm.printed_de00(a, b, 25) / bm.ciede2000(a, b))

    assert bm.printed_shrink(25) == pytest.approx(0.81, abs=0.01)
    assert share(0, 10) == pytest.approx(0.47, abs=0.01)
    assert share(20, 30) == pytest.approx(0.85, abs=0.01)
    assert share(40, 45) == 1.0 and share(70, 74) == 1.0  # never farther than on screen
    # Dark chroma is squeezed too: a dark brown against the dark gray of its lightness.
    brown, gray = np.array([20.0, 8, 12]), np.array([20.0, 0, 0])
    assert bm.printed_de00(brown, gray, 25) < 0.75 * bm.ciede2000(brown, gray)


def test_printed_separation_counts_close_printed_pairs_and_the_dark_and_light_legend_colors():
    # L* 2.2, 11.3 and 19.9: 5.5 and 5.7 ΔE00 apart on screen, 2.6 and 3.7 on paper; the outer two 11.2 and 6.3.
    near_blacks = [[8] * 3, [30] * 3, [48] * 3]
    palette = np.array(near_blacks + [[128] * 3, [250] * 3], dtype=np.uint8)
    scores = bm.printed_separation(palette, min_de00=4.0)
    assert bm.palette_separation(palette, 4.0)["palette_close_pairs"] == 0
    assert scores["printed_close_pairs"] == 2
    assert scores["printed_min_de00"] < 4.0
    assert scores["dark_legend_colors"] == 3 and scores["light_legend_colors"] == 1
    assert bm.printed_separation(palette, 4.0, paper_black_lstar=0)["printed_close_pairs"] == 0


def test_a_color_mostly_in_the_faces_and_subject_is_kept_for_them():
    region_id_map = np.array([[0, 0, 1, 1], [2, 2, 3, 3]])
    region_color = [0, 1, 1, 2]  # color 0 in region 0, color 1 in regions 1 and 2, color 2 in region 3
    detail = np.array([[True, True, True, False], [True, False, False, False]])

    kept = bm.kept_for_detail(region_id_map, region_color, detail, colors=3)

    # Color 0: 2 of 2 pixels in the detail; color 1: 2 of 4, not more than half; color 2: none.
    assert kept.tolist() == [True, False, False]
    assert not bm.kept_for_detail(region_id_map, region_color, None, colors=3).any()
    assert bm.kept_for_detail(region_id_map, region_color, detail, colors=2).tolist() == [True, False]  # off the legend


def test_the_held_printed_min_leaves_out_the_pairs_with_a_kept_color():
    # The near-blacks of the separation test: 2.6 apart printed. Kept for a subject, the held pairs are the rest.
    palette = np.array([[8] * 3, [30] * 3, [48] * 3, [128] * 3, [250] * 3], dtype=np.uint8)
    everything = bm.printed_separation(palette, min_de00=4.0)["printed_min_de00"]

    none_kept = bm.printed_held_min(palette, np.zeros(5, dtype=bool))
    assert none_kept == {"printed_min_de00_held": pytest.approx(everything), "kept_pairs": 0}

    kept = bm.printed_held_min(palette, np.array([True, False, False, False, False]))
    assert kept["kept_pairs"] == 4 and kept["printed_min_de00_held"] > everything
    lab = bm.bgr_to_lab_exact(palette[1:])
    first, second = np.triu_indices(4, k=1)
    assert kept["printed_min_de00_held"] == pytest.approx(float(bm.printed_de00(lab[first], lab[second]).min()))

    assert bm.printed_held_min(palette, np.array([True, True, True, True, False]))["printed_min_de00_held"] is None


def test_vivid_fidelity_scores_the_most_colorful_tenth_of_the_pixels():
    source = np.full((10, 10, 3), 128, dtype=np.uint8)
    source[0] = (0, 0, 220)  # a red row: 10% of the pixels
    painted = source.copy()
    painted[1:] = 100  # the grays painted wrong, the red right
    assert bm.vivid_fidelity(source, painted)["vivid_de00_mean"] == pytest.approx(0, abs=1e-6)
    painted[0] = (0, 0, 150)
    assert bm.vivid_fidelity(source, painted)["vivid_de00_mean"] > 5
    assert bm.vivid_fidelity(np.zeros((4, 4, 3), np.uint8), painted[:4, :4])["vivid_de00_mean"] is None
    # A gray picture's chroma ties everywhere: still a tenth of its pixels, not all of them.
    gray = np.full((10, 10, 3), 128, dtype=np.uint8)
    wrong = gray.copy()
    wrong[:9] = 100  # all but the first tenth, in pixel order, painted wrong
    assert bm.vivid_fidelity(gray, wrong)["vivid_de00_mean"] > 5
    wrong[:9], wrong[9:] = 128, 100
    assert bm.vivid_fidelity(gray, wrong)["vivid_de00_mean"] == pytest.approx(0, abs=1e-6)


def _grating(first, second, size=120):
    image = np.empty((size, size, 3), dtype=np.uint8)
    image[:, ::2], image[:, 1::2] = first, second
    return image


def _mean_in_light(image):
    linear = ((image / 255 + 0.055) / 1.055) ** 2.4
    mean = linear.reshape(-1, 3).mean(axis=0)
    return np.broadcast_to(np.rint((1.055 * mean ** (1 / 2.4) - 0.055) * 255), image.shape).astype(np.uint8)


def test_scielab_leaves_uniform_areas_and_identical_images_alone():
    image = np.full((50, 70, 3), (40, 120, 200), dtype=np.uint8)
    assert bm.scielab_lab(image, 30.0)[25, 35] == pytest.approx(bm.bgr_to_lab_exact(image[0, 0]), abs=1e-3)
    assert bm.scielab_map(image, image, 30.0).max() == 0


def test_scielab_blurs_a_fine_red_green_grating_away_far_more_than_a_light_dark_one():
    red_green = _grating((0, 60, 200), (0, 160, 90))
    light_dark = _grating((60, 60, 60), (200, 200, 200))
    for grating, most in ((red_green, 0.15), (light_dark, 0.5)):
        plain = bm.ciede2000(bm.bgr_to_lab(grating), bm.bgr_to_lab(_mean_in_light(grating))).mean()
        seen = bm.scielab_map(grating, _mean_in_light(grating), 30.0).mean()
        assert seen < most * plain
    assert bm.scielab_map(red_green, _mean_in_light(red_green), 30.0).mean() < 0.5 * bm.scielab_map(
        light_dark, _mean_in_light(light_dark), 30.0
    ).mean()


def test_scielab_depends_on_the_viewing_angle_not_the_pixel_count():
    rng = np.random.default_rng(0)
    source = cv2.GaussianBlur((rng.random((200, 300, 3)) * 255).astype(np.uint8), (0, 0), 6)
    painted = cv2.GaussianBlur(source, (0, 0), 2) // 8 * 8

    def doubled(image):
        return cv2.resize(image, (600, 400), interpolation=cv2.INTER_NEAREST)

    once = bm.scielab_map(source, painted, 30.0).mean()
    assert bm.scielab_map(doubled(source), doubled(painted), 60.0).mean() == pytest.approx(once, rel=0.03)
    assert bm.px_per_degree(4.0) == pytest.approx(4.0 * 6.981, rel=1e-3)


WHITE, FILL, BLACK = (255, 255, 255), (90, 150, 230), (0, 0, 0)  # BGR


def test_source_ink_is_the_pixels_in_an_ink_color_narrower_than_the_widest_line():
    image = np.full((60, 90, 3), WHITE, dtype=np.uint8)
    image[10:50, 10:50] = BLACK
    image[16:44, 16:44] = FILL  # a fill inside a black outline 6 px wide
    image[10:50, 60:84] = BLACK  # a black shape 24 px wide: a fill drawn in the ink color
    outline = np.zeros(image.shape[:2], dtype=bool)
    outline[10:50, 10:50] = True
    outline[16:44, 16:44] = False

    ink = bm.source_ink(image, np.array([WHITE, FILL], dtype=np.uint8), np.array([BLACK], dtype=np.uint8), 15.0)

    np.testing.assert_array_equal(ink[:, :55], outline[:, :55])
    assert not ink[18:42, 68:76].any()  # a 15 px disk fits into the wide shape...
    assert ink[10, 60] and ink[49, 83]  # ...but can't reach its corners
    assert not bm.source_ink(image, np.array([WHITE, FILL], dtype=np.uint8), np.zeros((0, 3), dtype=np.uint8), 15.0).any()


def test_anti_aliasing_between_two_ink_colors_is_ink_even_where_a_flat_color_is_nearer():
    # The bold-line girl's colors: black and dark brown ink, and a dark brown fill close to both.
    flats = np.array([WHITE, (10, 20, 36)], dtype=np.uint8)  # #ffffff, #24140a
    inks = np.array([BLACK, (0, 17, 43)], dtype=np.uint8)  # #000000, #2b1100
    blend = np.array([0, 10, 25], dtype=np.uint8)  # #190a00, where the two inks meet
    image = np.full((20, 20, 3), WHITE, dtype=np.uint8)
    image[5:15, 5:8] = inks[0]
    image[5:15, 8] = blend
    image[5:15, 9:12] = inks[1]
    lab = bm.bgr_to_lab_exact(np.vstack([flats, inks, blend]))
    to_fill, to_black, to_brown = (float(bm.ciede2000(lab[4], lab[k])) for k in (1, 2, 3))

    assert to_fill < min(to_black, to_brown)  # 3.9 against 7.6 and 8.1
    assert bm.source_ink(image, flats, inks, 15.0)[5:15, 5:12].all()


def test_centerlines_thin_shapes_to_their_middle_one_pixel_wide():
    bar = np.zeros((25, 50), dtype=bool)
    bar[10:15, 10:40] = True  # 5 px wide
    blocks = np.zeros((20, 30), dtype=bool)
    blocks[3:5, 3:5] = True
    blocks[8:15, 15:22] = True
    yy, xx = np.mgrid[-30:31, -30:31]
    ring = (xx**2 + yy**2 > 14**2) & (xx**2 + yy**2 <= 20**2)

    # The middle row, shortened at each end as thinning eats into it.
    assert np.argwhere(bm.centerlines(bar)).tolist() == [[12, x] for x in range(12, 37)]
    assert np.argwhere(bm.centerlines(blocks)).tolist() == [[11, 18]]  # a 7 x 7 square thins to its center; 2 x 2 vanishes
    loop = bm.centerlines(ring)
    neighbors = cv2.filter2D(loop.astype(np.uint8), -1, np.ones((3, 3)), borderType=cv2.BORDER_CONSTANT) - loop
    assert (neighbors[loop] == 2).all()  # a closed loop
    assert np.abs(np.hypot(xx, yy)[loop] - 17).max() < 0.6  # halfway between the ring's radii
    assert not bm.centerlines(np.zeros((5, 5), dtype=bool)).any()


def test_ink_line_match_wants_lines_down_the_middle_of_the_ink_and_ignores_lines_away_from_it():
    ink = np.zeros((60, 80), dtype=bool)
    ink[20:31, 10:70] = True  # an ink line 11 px wide; its centerline is row 25, from x = 15 to 63
    middle, top_edge, bottom_edge, far_away = (np.array([[15.0, y], [63.0, y]]) for y in (25, 20, 30, 50))

    def match(strokes, ink=ink):
        return bm.ink_line_match(strokes, ink, 2.0)

    assert match([middle]) == {"ink_line_precision": 1.0, "ink_line_recall": 1.0, "ink_line_f1": 1.0}
    # A tube's outlines run along both edges of the line, 5 px from its middle.
    assert match([top_edge, bottom_edge]) == {"ink_line_precision": 0.0, "ink_line_recall": 0.0, "ink_line_f1": 0.0}
    # A line between two fills, 20 px from the ink, counts for nothing.
    assert match([middle, top_edge, bottom_edge, far_away]) == pytest.approx(
        {"ink_line_precision": 1 / 3, "ink_line_recall": 1.0, "ink_line_f1": 0.5}, abs=1e-12
    )
    assert match([far_away]) == {"ink_line_precision": None, "ink_line_recall": 0.0, "ink_line_f1": 0.0}
    assert match([middle], np.zeros_like(ink)) == {"ink_line_precision": None, "ink_line_recall": None, "ink_line_f1": None}


def test_found_ink_is_matched_to_the_artworks_pixel_by_pixel_within_the_tolerance():
    ink = np.zeros((60, 80), dtype=bool)
    ink[20:26, 10:70] = True  # an ink line 6 px wide and 60 long: 360 px
    wider = np.zeros_like(ink)
    wider[19:27, 10:70] = True  # found a pixel wider on each side, where an anti-aliased edge could go either way
    stray = ink.copy()
    stray[40:52, 10:70] = True  # and 720 px of something else, far from any ink line
    half = np.zeros_like(ink)
    half[20:26, 10:40] = True  # only the line's left half

    def match(found, ink=ink):
        return bm.found_ink_match(found, ink, 2.0)

    assert match(ink) == {"ink_found_precision": 1.0, "ink_found_recall": 1.0, "ink_found_f1": 1.0}
    assert match(wider) == {"ink_found_precision": 1.0, "ink_found_recall": 1.0, "ink_found_f1": 1.0}
    assert match(stray) == pytest.approx({"ink_found_precision": 1 / 3, "ink_found_recall": 1.0, "ink_found_f1": 0.5})
    # The right half's first two columns lie within 2 px of the left half.
    assert match(half) == pytest.approx({"ink_found_precision": 1.0, "ink_found_recall": 32 / 60, "ink_found_f1": 64 / 92})
    assert match(np.zeros_like(ink)) == {"ink_found_precision": None, "ink_found_recall": 0.0, "ink_found_f1": 0.0}
    assert match(ink, np.zeros_like(ink)) == {"ink_found_precision": 0.0, "ink_found_recall": None, "ink_found_f1": 0.0}


def test_a_face_is_found_by_a_box_holding_nine_tenths_of_it_of_which_it_is_a_third():
    face = (100, 100, 100, 100)

    def match(*found):
        return bm.found_faces_match(list(found), [face])

    # Exactly 90% of the face inside a box three times its size: found, if only just.
    exact = match((110, 100, 270, 100))  # holds 90 x 100 of the face
    assert exact["matches"][0]["cover"] == pytest.approx(0.9)
    assert exact["matches"][0]["share"] == pytest.approx(1 / 3) and exact["face_found_recall"] == 1.0
    assert exact["stray_faces"] == 0
    # A pixel less of the face, or a pixel more of box.
    assert match((111, 100, 269, 100))["face_found_recall"] == 0.0
    assert match((110, 100, 271, 100))["face_found_recall"] == 0.0
    # A head box twice the face, holding all of it: found, with an IoU of only a half.
    head = match((75, 75, 150, 400 / 3))
    assert head["face_found_recall"] == 1.0 and head["matches"][0]["iou"] == pytest.approx(0.5)
    # The best match is one that counts, even where another overlaps the face more.
    best = match((100, 100, 100, 80), (60, 60, 150, 150))
    assert best["matches"][0]["found_index"] == 1 and best["face_found_recall"] == 1.0
    assert best["stray_faces"] == 0  # the face is all of the first box
    # A box holding the whole face but ten times its size finds nothing, and is stray: the face is a tenth of it.
    loose = match((0, 0, 400, 250))
    assert loose["matches"][0]["cover"] == 1.0 and loose["matches"][0]["share"] == pytest.approx(0.1)
    assert loose["face_found_recall"] == 0.0 and loose["stray_faces"] == 1
    # A box on no annotated face is stray; a face with no box overlapping it has no match.
    none = match((300, 300, 50, 50))
    assert none["stray_faces"] == 1 and none["face_found_recall"] == 0.0
    assert none["matches"] == [{"found_index": None, "cover": 0.0, "share": 0.0, "iou": 0.0, "found": False}]
    # Without annotated faces there is no recall, and every face found is stray.
    assert bm.found_faces_match([(0, 0, 10, 10)], []) == {"matches": [], "face_found_recall": None, "stray_faces": 1}
    assert bm.found_faces_match([], []) == {"matches": [], "face_found_recall": None, "stray_faces": 0}


def test_recall_is_the_share_of_annotated_faces_found():
    faces = [(0, 0, 100, 100), (200, 0, 100, 100), (400, 0, 100, 100), (600, 0, 100, 100)]
    found = [(0, 0, 100, 100), (190, 0, 120, 100), (400, 0, 50, 100)]
    match = bm.found_faces_match(found, faces)
    assert match["face_found_recall"] == 0.5
    assert [m["found"] for m in match["matches"]] == [True, True, False, False]
    assert match["stray_faces"] == 0


def test_edge_alignment_on_line_art_scores_the_lines_the_page_shows():
    image = np.full((60, 80, 3), 200, dtype=np.uint8)
    image[:, 36:44] = 20  # a dark line 8 px wide: the source has an edge along each side of it
    edges = bm.source_edges(image, 1.0)
    printed = np.zeros((60, 80), dtype=bool)
    printed[:, 36:44] = True
    inside = np.zeros((60, 80), dtype=np.int32)  # a stroke one region's paint goes over
    shared = np.where(np.arange(80) < 40, 0, 1)[None, :].repeat(60, axis=0).astype(np.int32)
    shared[:, 40] = -1  # a line two regions share down its middle, with a seam

    # The region map alone has no boundary along a stroke inside a region, and one down the middle of a shared line.
    assert bm.edge_alignment(inside, edges, 1.5)["edge_recall"] == 0.0
    assert bm.edge_alignment(shared, edges, 1.5)["edge_precision"] == 0.0
    # With the printed ink, the lines are its edges, which lie on the source's, and nothing under it counts.
    for ids in (inside, shared):
        assert bm.edge_alignment(ids, edges, 1.5, printed) == {"edge_precision": 1.0, "edge_recall": 1.0, "edge_f1": 1.0}
    # Where the ink is in no region, as before 0.1.30, the reading is the same with it or without.
    left_out = np.where(printed, -1, shared)
    assert bm.edge_alignment(left_out, edges, 1.5, printed) == bm.edge_alignment(left_out, edges, 1.5)


def test_tube_regions_are_ink_lines_turned_into_shapes_to_paint():
    ink = np.zeros((60, 80), dtype=bool)
    ink[20:31, 20:60] = True  # an ink line 11 px wide and 40 px long
    own = np.ones(ink.shape, dtype=np.int32)
    own[31:] = 3
    own[ink] = 2  # the line is a region of its own, between two fills
    half = own.copy()
    half[31:42, 20:60] = 2  # ...with as much fill again
    split = np.ones(ink.shape, dtype=np.int32)
    split[26:] = 3  # the fills meet down the middle of the line
    left_out = np.where(ink, -1, own)  # the page keeps the line out of every region
    merged = np.full(ink.shape, 2, dtype=np.int32)
    merged[:, :20] = 1
    merged[ink] = 1  # the line sticks out of a wide fill

    def tubes(ids, ink=ink):
        return bm.tube_regions(ids, ink, 15.0)

    assert tubes(own) == {"tube_regions": 1, "tube_ink_fraction": 1.0}
    assert tubes(half)["tube_regions"] == 1
    assert tubes(split) == tubes(left_out) == {"tube_regions": 0, "tube_ink_fraction": 0.0}
    # No region of its own, but paint all the same, except where a disk inside the fill reaches into it.
    assert tubes(merged)["tube_regions"] == 0 and 0.9 < tubes(merged)["tube_ink_fraction"] < 1
    assert tubes(own, np.zeros_like(ink)) == {"tube_regions": 0, "tube_ink_fraction": None}


def test_printed_ink_a_region_s_paint_goes_over_is_no_tube():
    ink = np.zeros((40, 60), dtype=bool)
    ink[10:30, 20:26] = True  # a stroke 6 px wide, printed
    ids = np.zeros(ink.shape, dtype=np.int32)
    ids[10:30, 20:28] = 1  # a narrow region: 2 px of fill beside it, and the stroke under its paint
    ids[:, 28:] = 2

    assert bm.tube_regions(ids, ink, 15.0)["tube_regions"] == 1  # read as paint, the stroke is most of the region
    assert bm.tube_regions(ids, ink, 15.0, printed=ink) == {"tube_regions": 0, "tube_ink_fraction": 0.0}


def test_an_outline_too_wide_to_be_a_line_on_paper_becomes_a_tube():
    # At 160 px on A4 the outline, 8 px, prints 14 mm wide: a black fill to the pipeline, whose widest line is 5 mm.
    image = np.full((120, 160, 3), WHITE, dtype=np.uint8)
    image[20:100, 30:130] = BLACK
    image[28:92, 38:122] = FILL  # a flat fill inside a black outline 8 px wide
    params = difficulty.DifficultyParams(num_colors=3, min_region_area_mm2=50.0, blur_sigma=0.0)
    analysis = pipeline.generate(image, params, long_edge=160, collect_analysis=True).analysis
    ink = bm.source_ink(image, np.array([WHITE, FILL], dtype=np.uint8), np.array([BLACK], dtype=np.uint8), 15.0)
    one_line = np.array([[33.5, 23.5], [125.5, 23.5], [125.5, 95.5], [33.5, 95.5], [33.5, 23.5]])

    assert ink.sum() == 80 * 100 - 64 * 84
    # The outline becomes a region of its own, outlined along its edges, 3.5 px or more from its middle.
    assert bm.tube_regions(analysis.region_id_map, ink, 15.0) == {"tube_regions": 1, "tube_ink_fraction": 1.0}
    assert bm.ink_line_match(analysis.strokes, ink, 2.0) == {"ink_line_precision": 0.0, "ink_line_recall": 0.0, "ink_line_f1": 0.0}
    assert bm.ink_line_match([one_line], ink, 2.0) == {"ink_line_precision": 1.0, "ink_line_recall": 1.0, "ink_line_f1": 1.0}


def _grays(*values):
    return np.repeat(np.array(values, dtype=np.uint8)[:, None], 3, axis=1).reshape(-1, 3)


def test_flat_color_match_is_the_difference_from_each_flat_color_to_the_nearest_legend_color():
    grays = _grays
    assert bm.flat_color_match(grays(100, 200), grays(200, 110)) == pytest.approx(
        {
            "flat_color_de00_mean": _gray_de00(100, 110) / 2,
            "flat_color_de00_max": _gray_de00(100, 110),
            "flat_color_de00_best": None,  # only with a color count to measure the floor at
        },
        abs=1e-9,
    )
    nothing = {"flat_color_de00_mean": None, "flat_color_de00_max": None, "flat_color_de00_best": None}
    assert bm.flat_color_match(grays(), grays(100)) == bm.flat_color_match(grays(100), grays()) == nothing
    # With the difficulty's color count, the floor the legend is judged against comes too -- whatever the legend is.
    with_count = bm.flat_color_match(grays(100, 200), grays(200, 110), num_colors=2)
    assert with_count["flat_color_de00_best"] == 0.0  # two colors, and they stand apart: the legend can hold both
    assert bm.flat_color_match(grays(100, 200), grays(0), num_colors=2)["flat_color_de00_best"] == 0.0


def test_best_flat_color_match_is_the_closest_a_legend_of_that_many_of_the_artwork_s_own_colors_comes():
    grays = _grays
    # One color for two: the best is one of them, not the shade between -- a legend offers the artwork's own colors.
    one = bm.best_flat_color_match(grays(100, 200), num_colors=1)
    assert one == pytest.approx(_gray_de00(100, 200) / 2)
    assert bm.best_flat_color_match(grays(100, 200), num_colors=2) == 0.0
    # More colors than the artwork has changes nothing, and a legend of none has no floor.
    assert bm.best_flat_color_match(grays(100, 200), num_colors=40) == 0.0
    assert bm.best_flat_color_match(grays(), num_colors=6) is None
    assert bm.best_flat_color_match(grays(100), num_colors=0) is None
    # The margin holds: of three grays a step apart, no legend may carry all three, so asking for three gets two.
    ramp = grays(100, 118, 140)
    assert _gray_de00(100, 118) < bm.PALETTE_MIN_DE00 and _gray_de00(118, 140) < bm.PALETTE_MIN_DE00
    assert _gray_de00(100, 140) > bm.PALETTE_MIN_DE00
    assert bm.best_flat_color_match(ramp, num_colors=3) == bm.best_flat_color_match(ramp, num_colors=2) > 0.0
    # And the two it carries are the ends, which leave the middle nearest: the mean is a third of its distance.
    assert bm.best_flat_color_match(ramp, num_colors=2) == pytest.approx(
        min(_gray_de00(118, 100), _gray_de00(118, 140)) / 3
    )


def test_best_flat_color_match_can_be_a_smaller_legend_than_the_margin_leaves_room_for():
    grays = _grays
    # Three grays a step apart, and one gray on either side of them just inside the margin, the two standing apart. The
    # only legend of two that keeps the margin is the outer pair, which leaves the middle three far off; one gray from
    # the middle serves all five better. A floor read from the largest legend alone would sit above it.
    flats = grays(30, 59, 60, 61, 85)
    assert max(_gray_de00(30, gray) for gray in (59, 60, 61)) < bm.PALETTE_MIN_DE00
    assert max(_gray_de00(85, gray) for gray in (59, 60, 61)) < bm.PALETTE_MIN_DE00
    assert _gray_de00(30, 85) > bm.PALETTE_MIN_DE00
    outer_pair = np.mean([min(_gray_de00(gray, 30), _gray_de00(gray, 85)) for gray in (30, 59, 60, 61, 85)])

    floor = bm.best_flat_color_match(flats, num_colors=2)

    assert floor == bm.best_flat_color_match(flats, num_colors=1) < outer_pair - 1.0


def test_best_flat_color_match_greedy_fallback_matches_the_exhaustive_search(monkeypatch):
    rng = np.random.default_rng(7)
    flats = rng.integers(0, 256, size=(12, 3), dtype=np.uint8)

    exhaustive = bm.best_flat_color_match(flats, num_colors=5)
    monkeypatch.setattr(bm, "_MAX_SUBSETS", 1)  # too many to try: the greedy search with swaps takes over
    greedy = bm.best_flat_color_match(flats, num_colors=5)

    assert greedy == pytest.approx(exhaustive)


def test_face_fidelity_scores_the_painting_inside_the_face_boxes_and_counts_overlaps_once():
    source = np.full((60, 90, 3), 100, dtype=np.uint8)
    inside = source.copy()
    inside[10:30, 10:20] = 110  # the left half of the 20 x 20 face box
    both = inside.copy()
    both[:, 60:] = 200  # outside the face, beyond the reach of SSIM's window
    face, overlapping = (10, 10, 20, 20), (15, 15, 10, 10)
    one_pixel = float(bm.ciede2000(bm.bgr_to_lab(source[:1, :1]), bm.bgr_to_lab(inside[10:11, 10:11]))[0, 0])

    scores = bm.face_fidelity(source, inside, [face])
    assert scores["face_de00_mean"] == pytest.approx(one_pixel / 2, rel=1e-12)
    assert scores["face_ssim"] < 1
    assert bm.face_fidelity(source, both, [face]) == scores
    assert bm.face_fidelity(source, inside, [face, overlapping]) == scores
    assert bm.face_fidelity(source, source, [face]) == {"face_de00_mean": 0.0, "face_ssim": 1.0}
    assert bm.face_fidelity(source, inside, []) == {"face_de00_mean": None, "face_ssim": None}
    within = np.zeros(source.shape[:2], dtype=bool)
    within[:, 20:] = True  # the face box's right half, which the painting keeps
    assert bm.face_fidelity(source, inside, [face], within=within)["face_de00_mean"] == 0
    assert bm.face_fidelity(source, inside, [face], within=~np.ones_like(within)) == {"face_de00_mean": None, "face_ssim": None}


def test_ssim_gray_is_the_mean_of_the_ssim_map():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    b = np.clip(a.astype(np.int16) + rng.integers(-30, 30, size=a.shape), 0, 255).astype(np.uint8)

    assert bm.ssim_map(a, b).shape == (30, 40)
    assert bm.ssim_gray(a, b) == float(bm.ssim_map(a, b).mean())


def test_a_feature_survives_as_lines_along_its_edges_or_as_a_drawn_region_of_its_own():
    background = np.zeros((40, 60), dtype=np.int32)
    edges = np.zeros(background.shape, dtype=bool)
    edges[10, 10:20] = True  # 10 edge pixels inside the feature box
    box = (5, 5, 20, 10)  # 200 px

    def score(ids=background, strokes=(), drawn=(0,), edges=edges):
        return bm.feature_survival([box], ids, set(drawn), list(strokes), edges, 0.5)[0]

    assert score() == {"edge_recall": 0.0, "region_share": 0.0, "survived": False}
    # A line along 3 of the 10 edge pixels is enough, along 2 it isn't.
    assert score(strokes=[np.array([[10.0, 10.0], [12.0, 10.0]])]) == {"edge_recall": 0.3, "region_share": 0.0, "survived": True}
    assert score(strokes=[np.array([[10.0, 10.0], [11.0, 10.0]])])["survived"] is False

    eye = background.copy()
    eye[8:13, 8:18] = 1  # 50 px inside the box: a quarter of it
    small_eye = background.copy()
    small_eye[8:12, 8:18] = 1  # 40 px
    assert score(eye, drawn=(0, 1)) == {"edge_recall": 0.0, "region_share": 0.25, "survived": True}
    assert score(small_eye, drawn=(0, 1)) == {"edge_recall": 0.0, "region_share": 0.2, "survived": False}
    assert score(eye, drawn=(0,))["survived"] is False  # a region without an outline isn't on the page

    half_inside = background.copy()
    half_inside[5:15, 20:30] = 1  # 100 px, 50 of them inside the box
    more_outside = half_inside.copy()
    more_outside[20, 20] = 1
    assert score(half_inside, drawn=(0, 1))["region_share"] == 0.25
    assert score(more_outside, drawn=(0, 1))["region_share"] == 0.0

    no_edges = np.zeros_like(edges)
    assert score(eye, drawn=(0, 1), edges=no_edges) == {"edge_recall": None, "region_share": 0.25, "survived": True}
    assert score(edges=no_edges) == {"edge_recall": None, "region_share": 0.0, "survived": False}


def test_lost_features_counts_the_features_that_did_not_survive_and_averages_their_edge_recall():
    scores = [
        {"edge_recall": 0.5, "region_share": 0.0, "survived": True},
        {"edge_recall": None, "region_share": 0.0, "survived": False},
        {"edge_recall": 0.1, "region_share": 0.1, "survived": False},
    ]

    assert bm.lost_features(scores) == pytest.approx({"features_lost": 2, "feature_edge_recall": 0.3}, abs=1e-12)
    assert bm.lost_features(scores[1:2]) == {"features_lost": 1, "feature_edge_recall": None}
    assert bm.lost_features([]) == {"features_lost": None, "feature_edge_recall": None}


def test_todays_pipeline_loses_small_face_features_at_a_coarse_setting():
    background, skin, dark, nose, mouth = (230, 200, 150), (150, 190, 235), (40, 40, 40), (90, 120, 170), (60, 60, 190)
    image = np.full((240, 240, 3), background, dtype=np.uint8)
    cv2.circle(image, (120, 125), 95, skin, -1)
    for center in ((85, 105), (155, 105)):
        cv2.ellipse(image, center, (14, 8), 0, 0, 360, dark, -1)  # eyes of about 350 px
    cv2.ellipse(image, (120, 135), (6, 5), 0, 0, 360, nose, -1)  # about 95 px
    cv2.ellipse(image, (120, 170), (28, 8), 0, 0, 360, mouth, -1)  # about 700 px
    face, features = (25, 30, 190, 190), [(65, 92, 40, 26), (135, 92, 40, 26), (110, 126, 20, 18), (88, 158, 64, 24)]
    edges = bm.source_edges(image, 2.0)

    px_per_mm2 = bm.print_size.print_scale((240, 240)).px_per_mm ** 2

    def score(min_region_px):
        params = difficulty.DifficultyParams(num_colors=5, min_region_area_mm2=min_region_px / px_per_mm2, blur_sigma=0.0)
        analysis = pipeline.generate(image, params, long_edge=240, collect_analysis=True).analysis
        drawn = {region.region_id for region in analysis.regions}
        painted = bm.paint(analysis.region_id_map, analysis.region_color, analysis.palette_bgr)
        survival = bm.feature_survival(features, analysis.region_id_map, drawn, analysis.strokes, edges, 2.0)
        return [feature["survived"] for feature in survival], bm.face_fidelity(image, painted, [face])["face_de00_mean"]

    # The face is the picture's subject, where a pixel counts twice (D-048). Regions under 1,152 px counted -- 576 px of
    # the picture -- merge into a neighbor: the eyes and the nose melt into the skin. Under 58 px, they keep their shapes.
    coarse, coarse_de00 = score(1152)
    fine, fine_de00 = score(58)
    assert coarse == [False, False, False, True]
    assert fine == [True, True, True, True]
    assert coarse_de00 > fine_de00


def test_labels_on_boxes_counts_each_number_overlapping_a_box_once():
    eyes = [(10, 10, 20, 10), (40, 10, 20, 10)]
    labels = [
        (0.0, 0.0, 10.0, 10.0),  # touches the first eye's corner
        (29.5, 12.0, 40.5, 18.0),  # across both eyes
        (50.0, 19.0, 55.0, 25.0),  # 1 px into the second eye
        (60.0, 10.0, 70.0, 20.0),  # beside the second eye
    ]

    assert bm.labels_on_boxes(labels, eyes) == 2
    assert bm.labels_on_boxes(labels, []) == 0
    assert bm.labels_on_boxes([], eyes) == 0


def _edit_distance_by_table(a: str, b: str) -> int:
    table = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return table[-1][-1]


def test_edit_distance_counts_the_fewest_insertions_deletions_and_substitutions():
    assert bm.edit_distance("kitten", "sitting") == 3
    assert bm.edit_distance("flaw", "lawn") == 2
    assert bm.edit_distance("", "abc") == bm.edit_distance("abc", "") == 3
    assert bm.edit_distance("same", "same") == 0
    # Moving a word costs its length twice over: deleted in one place, inserted in another.
    assert bm.edit_distance("THE HOUSE AT", "AT THE HOUSE") == 6

    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = ("".join(rng.choice(list("abc "), size=rng.integers(0, 12))) for _ in range(2))
        assert bm.edit_distance(a, b) == _edit_distance_by_table(a, b)


def test_normalized_text_folds_typography_and_whitespace_but_keeps_case_and_punctuation():
    assert bm.normalized_text("“Follow me,”  she\nsaid — Lovekins’ bird…") == '"Follow me," she said - Lovekins\' bird...'
    assert bm.normalized_text("（COPYRIGHT， 1904）\t") == "(COPYRIGHT, 1904)"
    assert bm.normalized_text("ﬁne") == "fine"
    assert bm.normalized_text("M&M'S Peanut") == "M&M'S Peanut"


def _text_block_image() -> np.ndarray:
    """A white 60 x 100 image holding a 40 x 30 block of three "lines" at (10, 20): dark bars of different grays."""
    image = np.full((60, 100, 3), 255, dtype=np.uint8)
    for k, gray in enumerate((0, 60, 120)):
        image[20 + 10 * k + 2 : 20 + 10 * k + 8, 10:50] = gray
    return image


def test_text_lines_are_bands_one_line_high_overlapping_their_neighbors_inside_a_margin():
    bands = bm.text_lines(_text_block_image(), (10, 20, 40, 30), rotation=0, line_count=3)

    # Scaled 4.8 x so each line is 48 px tall, with a 24 px margin; each band reaches 7 px into its neighbors' lines.
    assert len(bands) == 3
    assert [band.shape for band in bands] == [(62, 192 + 48, 3)] * 3
    # The margin has the border's color (white), and every band is centered on its own bar.
    assert (bands[0][:7] == 255).all() and (bands[0][:, :24] == 255).all()
    assert [int(band[31, 120, 0]) for band in bands] == pytest.approx([0, 60, 120], abs=2)


def test_text_lines_undo_quarter_turns_exactly():
    image = _text_block_image()
    h, w = image.shape[:2]
    upright = bm.text_lines(image, (10, 20, 40, 30), rotation=0, line_count=3)

    # Turned counterclockwise a quarter and a half turn, with the block's box turned along.
    turned_90 = bm.text_lines(np.rot90(image, k=1), (20, w - 50, 30, 40), rotation=90, line_count=3)
    turned_180 = bm.text_lines(np.rot90(image, k=2), (w - 50, h - 50, 40, 30), rotation=180, line_count=3)

    for band, band_90, band_180 in zip(upright, turned_90, turned_180):
        np.testing.assert_array_equal(band, band_90)
        np.testing.assert_array_equal(band, band_180)


def test_text_legibility_sums_edit_distances_over_the_blocks():
    dark = np.zeros((40, 40, 3), dtype=np.uint8)
    light = np.full((40, 40, 3), 255, dtype=np.uint8)
    # Reads "AB" on every line that has ink.
    reader = bm.TextReader("fake", lambda line: "AB" if (line < 128).any() else "")
    blocks = [((0, 0, 20, 20), "AB\nAB", 0), ((20, 20, 20, 10), "ABC", 0)]

    scores = bm.text_legibility({"dark": dark, "light": light}, blocks, reader)

    # "AB AB" reads exactly and "ABC" misses a letter: 1 error in 8 characters. Reading nothing misses all 8.
    assert scores["cer"] == {"dark": 1 / 8, "light": 1.0}
    assert scores["blocks"][0] == {"string": "AB\nAB", "read": {"dark": "AB AB", "light": ""}, "cer": {"dark": 0.0, "light": 1.0}}
    assert scores["blocks"][1]["cer"] == {"dark": 1 / 3, "light": 1.0}
    assert bm.text_legibility({"dark": dark}, [], reader) == {"cer": {"dark": None}, "blocks": []}


def test_text_reader_is_none_without_the_ocr_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "rapidocr", None)  # makes importing it fail

    assert bm.text_reader() is None


def test_ocr_reads_upright_and_turned_text_but_not_a_page_without_it():
    pytest.importorskip("rapidocr")
    from PIL import Image, ImageDraw, ImageFont

    sign = Image.new("RGB", (400, 100), "white")
    draw = ImageDraw.Draw(sign)
    draw.multiline_text((10, 10), "PAINT BY\nNUMBERS", fill="black", font=ImageFont.load_default(size=30), spacing=8)
    x0, y0, x1, y1 = draw.multiline_textbbox((10, 10), "PAINT BY\nNUMBERS", font=ImageFont.load_default(size=30), spacing=8)
    sign = np.asarray(sign)[:, :, ::-1][y0 - 4 : y1 + 4, x0 - 4 : x1 + 4]
    sh, sw = sign.shape[:2]
    source = np.full((300, 600, 3), 255, dtype=np.uint8)
    source[20 : 20 + sh, 20 : 20 + sw] = sign
    source[20 : 20 + sw, 300 : 300 + sh] = np.rot90(sign, k=1)  # reads bottom to top
    source[200 : 200 + sh, 300 : 300 + sw] = np.rot90(sign, k=2)  # upside down
    blocks = [
        ((20, 20, sw, sh), "PAINT BY\nNUMBERS", 0),
        ((300, 20, sh, sw), "PAINT BY\nNUMBERS", 90),
        ((300, 200, sw, sh), "PAINT BY\nNUMBERS", 180),
    ]

    reader = bm.text_reader()
    scores = bm.text_legibility({"source": source, "blank": np.full_like(source, 255)}, blocks, reader)

    assert reader.name.startswith("rapidocr ")
    assert [block["read"]["source"] for block in scores["blocks"]] == ["PAINT BY NUMBERS"] * 3
    assert scores["cer"] == {"source": 0.0, "blank": 1.0}


def test_text_lines_turn_text_upright_only_by_quarter_turns():
    with pytest.raises(ValueError, match="quarter turns"):
        bm.text_lines(_text_block_image(), (10, 20, 40, 30), rotation=45, line_count=3)


def test_text_reader_names_onnxruntime_by_its_module_whatever_package_installed_it(monkeypatch):
    pytest.importorskip("rapidocr")
    import importlib.metadata

    import onnxruntime

    real_version = importlib.metadata.version

    def version(distribution):
        if distribution == "onnxruntime":  # as with onnxruntime-gpu, which installs the module under another name
            raise importlib.metadata.PackageNotFoundError(distribution)
        return real_version(distribution)

    monkeypatch.setattr(importlib.metadata, "version", version)

    assert bm.text_reader().name == f"rapidocr {real_version('rapidocr')}, onnxruntime {onnxruntime.__version__}"


def test_the_painting_keeps_what_the_page_prints():
    region_id_map = np.array([[0, -1, 1], [0, -1, -1]])
    region_color = np.array([1, 0])
    palette_bgr = np.array([[10, 20, 30], [200, 100, 50]], dtype=np.uint8)
    printed = np.array([[False, True, False], [False, True, False]])

    painted = bm.paint(region_id_map, region_color, palette_bgr, printed, ink_gray=40)

    assert painted[0, 0].tolist() == [200, 100, 50] and painted[0, 2].tolist() == [10, 20, 30]
    assert painted[0, 1].tolist() == painted[1, 1].tolist() == [40, 40, 40]  # the ink, in its gray
    assert painted[1, 2].tolist() == [255, 255, 255]  # no region and no ink: bare paper
    assert bm.paint(region_id_map, region_color, palette_bgr)[0, 1].tolist() == [255, 255, 255]


def test_the_painting_keeps_the_lettering_in_its_own_tone():
    region_id_map = np.array([[0, 0, 0, 1], [0, 0, 0, 1]])
    region_color = np.array([1, 0])
    palette_bgr = np.array([[10, 20, 30], [200, 100, 50]], dtype=np.uint8)
    printed = np.array([[True, True, False, True], [False, False, False, True]])
    area = np.array([[True, True, True, False], [True, True, True, False]])
    lettering = np.array([[0, 128, 200, 255], [0, 128, 200, 255]], dtype=np.uint8)  # as the line layer: 0 solid

    painted = bm.paint(region_id_map, region_color, palette_bgr, printed, 40, lettering, area)

    assert painted[0, 0].tolist() == [40] * 3  # solid lettering, in the ink's gray
    assert painted[0, 1].tolist() == [round(255 - 127 * 215 / 255)] * 3  # half inked: half way to it
    assert painted[0, 2].tolist() == [200, 100, 50]  # not printed: painted over, though the page inks it a little
    assert painted[1, 0].tolist() == [200, 100, 50]
    assert painted[0, 3].tolist() == [40] * 3  # printed ink outside the lettering: the ink's gray, solid
    walled = region_id_map.copy()
    walled[0, 1] = -1  # printed ink in no region: solid even inside the lettering, as the page prints it
    painted = bm.paint(walled, region_color, palette_bgr, printed, 40, lettering, area)
    assert painted[0, 1].tolist() == [40] * 3 and painted[0, 0].tolist() == [40] * 3
    np.testing.assert_array_equal(
        bm.paint(region_id_map, region_color, palette_bgr, printed, 40),
        bm.paint(region_id_map, region_color, palette_bgr, printed, 40, lettering, np.zeros_like(area)),
    )


def test_undersized_regions_are_those_with_a_neighbor_to_merge_into():
    ids = np.full((10, 20), -1)  # ink
    ids[:, :8] = 0
    ids[2:4, 8:10] = 1  # 4 px, beside region 0
    ids[6:8, 14:16] = 2  # 4 px, the ink all round it: nothing to merge into

    assert bm.count_undersized(ids, 10) == 1
    assert bm.count_undersized(np.where(ids == 2, 0, ids), 10) == 1


def test_a_region_in_the_detail_counts_its_pixels_there_twice_towards_the_threshold():
    ids = np.zeros((10, 20), dtype=np.int64)
    ids[2:5, 8:10] = 1  # 6 px beside region 0
    detail = np.zeros(ids.shape, dtype=bool)
    assert bm.count_undersized(ids, 10, detail) == 1

    detail[2:5, 8:10] = True  # it counts 12
    assert bm.count_undersized(ids, 12, detail) == 0
    assert bm.count_undersized(ids, 13, detail) == 1

    detail[2:5, 8] = False  # half of it in the detail: 3 + 2 * 3 = 9
    assert bm.count_undersized(ids, 9, detail) == 0
    assert bm.count_undersized(ids, 10, detail) == 1


def test_a_region_counts_toward_the_threshold_as_the_pipeline_weighs_it():
    # A region is undersized only by the weights its page was made with: the presets' faces and subject count 4 times,
    # and a simpler background half.
    ids = np.zeros((10, 20), dtype=np.int64)
    ids[2:5, 8:10] = 1  # 6 px beside region 0
    detail = np.zeros(ids.shape, dtype=bool)
    detail[2:5, 8:10] = True
    assert bm.count_undersized(ids, 24, detail, 4) == 0 and bm.count_undersized(ids, 25, detail, 4) == 1
    detail[:, :] = False
    detail[0, 0] = True  # region 1 wholly outside: 6 px at half
    assert bm.count_undersized(ids, 3, detail, 4, 0.5) == 0 and bm.count_undersized(ids, 4, detail, 4, 0.5) == 1


def test_background_regions_are_those_with_no_pixel_in_any_face_box():
    ids = np.full((10, 25), -1)
    for region in range(4):
        ids[:, 5 * region : 5 * region + 5] = region  # columns 20-24 in no region

    assert bm.background_regions(ids, []) == 4
    assert bm.background_regions(ids, [(4, 0, 2, 3)]) == 2  # columns 4 and 5: regions 0 and 1
    assert bm.background_regions(ids, [(4, 0, 2, 3), (21, 5, 3, 3)]) == 2  # a box over no region takes none
    # A fractional box holds the pixels whose middle it holds: [9.6, 10.4) holds neither 9.5 nor 10.5, [9.4, 9.6) holds 9.5.
    assert bm.background_regions(ids, [(9.6, 0.0, 0.8, 10.0)]) == 4
    assert bm.background_regions(ids, [(9.4, 0.0, 0.2, 10.0)]) == 3
    assert bm.background_regions(np.full((4, 4), -1), [(0, 0, 2, 2)]) == 0
    # A box wholly above or left of the page touches no region.
    assert bm.background_regions(ids, [(0, -5, 25, 3), (-6, 0, 4, 10)]) == 4


def test_face_regions_are_those_lying_mostly_inside_a_face_box():
    ids = np.full((10, 25), -1)
    for region in range(4):
        ids[:, 5 * region : 5 * region + 5] = region  # columns 20-24 in no region

    # Columns 3 to 12: two of region 0's five columns, all of region 1's, three of region 2's.
    scores = bm.face_regions(ids, [(3, 0, 10, 10)], px_per_mm=2.0)
    assert scores["face_regions"] == 2
    # 10 x 10 px is 5 x 5 mm of paper, 0.0025 of 100 cm².
    assert scores["face_regions_per_dm2"] == pytest.approx(2 / 0.0025)
    # Half a region inside is not most of it: rows 0-4 of region 0 are 25 of its 50 pixels, rows 0-5 are 30.
    assert bm.face_regions(ids, [(0, 0, 5, 5)], px_per_mm=1.0)["face_regions"] == 0
    assert bm.face_regions(ids, [(0, 0, 5, 6)], px_per_mm=1.0)["face_regions"] == 1
    # Two boxes count as the pixels either holds: a region mostly in both together is a face's, and the paper they
    # cover counts once.
    scores = bm.face_regions(ids, [(0, 0, 5, 3), (0, 3, 5, 3), (0, 0, 5, 6)], px_per_mm=1.0)
    assert scores == {"face_regions": 1, "face_regions_per_dm2": pytest.approx(1 / (30 / 10_000))}
    # A box holds the pixels whose middle it holds, as for the background regions.
    assert bm.face_regions(ids, [(0.0, 0.0, 5.0, 5.4)], px_per_mm=1.0)["face_regions"] == 0
    assert bm.face_regions(ids, [(0.0, 0.0, 5.0, 5.6)], px_per_mm=1.0)["face_regions"] == 1
    # A face on pixels in no region has no regions; without a face on the page there is nothing to count.
    assert bm.face_regions(ids, [(21, 5, 3, 3)], px_per_mm=1.0) == {"face_regions": 0, "face_regions_per_dm2": 0.0}
    assert bm.face_regions(ids, [], px_per_mm=1.0) == {"face_regions": None, "face_regions_per_dm2": None}
    assert bm.face_regions(ids, [(30, 0, 5, 5)], px_per_mm=1.0) == {"face_regions": None, "face_regions_per_dm2": None}


def test_printed_ink_is_matched_to_the_artworks_lines_for_recall_and_to_all_its_ink_for_precision():
    lines = np.zeros((60, 80), dtype=bool)
    lines[20:26, 10:70] = True  # an ink line 6 px wide and 60 long
    colored = lines.copy()
    colored[40:52, 10:70] = True  # and an area in the ink's color too wide to be a line
    printed = colored.copy()

    assert bm.printed_ink_match(printed, lines, 2.0, colored) == {
        "ink_print_precision": 1.0,
        "ink_print_recall": 1.0,
        "ink_print_f1": 1.0,
    }
    # Without the colors, the wide area printed would count as printing what isn't ink.
    assert bm.printed_ink_match(printed, lines, 2.0)["ink_print_precision"] == pytest.approx(1 / 3)
    half = np.zeros_like(lines)
    half[20:26, 10:40] = True
    assert bm.printed_ink_match(half, lines, 2.0, colored)["ink_print_recall"] == pytest.approx(32 / 60)
    assert bm.printed_ink_match(np.zeros_like(lines), lines, 2.0, colored) == {
        "ink_print_precision": None,
        "ink_print_recall": 0.0,
        "ink_print_f1": 0.0,
    }


def test_source_ink_colored_is_source_ink_before_it_keeps_only_the_lines():
    image = np.full((60, 90, 3), WHITE, dtype=np.uint8)
    image[10:50, 10:50] = BLACK
    image[16:44, 16:44] = FILL
    image[10:50, 60:84] = BLACK  # 24 px wide: not a line at 15 px
    flats, inks = np.array([WHITE, FILL], dtype=np.uint8), np.array([BLACK], dtype=np.uint8)

    colored = bm.source_ink_colored(image, flats, inks)

    assert (colored == (image == 0).all(axis=2)).all()
    assert (bm.source_ink(image, flats, inks, 15.0) == colored & bm.sliver_mask(colored.astype(np.int32), 15.0)).all()


def test_ink_the_page_prints_counts_as_a_line_down_its_own_middle():
    ink = np.zeros((60, 80), dtype=bool)
    ink[20:31, 10:70] = True  # an ink line 11 px wide
    printed = ink.copy()

    assert bm.ink_line_match([], ink, 2.0, printed) == {"ink_line_precision": 1.0, "ink_line_recall": 1.0, "ink_line_f1": 1.0}
    assert bm.ink_line_match([], ink, 2.0) == {"ink_line_precision": None, "ink_line_recall": 0.0, "ink_line_f1": 0.0}


def test_a_feature_drawn_in_printed_ink_is_still_on_the_page():
    edges = np.zeros((40, 40), dtype=bool)
    edges[10, 10:30] = edges[30, 10:30] = True  # the top and bottom edges of an eye drawn in ink
    ids = np.zeros((40, 40), dtype=np.int32)
    printed = np.zeros((40, 40), dtype=bool)
    printed[9:12, 10:30] = printed[29:32, 10:30] = True
    ids[printed] = -1

    def survived(printed=None):
        return bm.feature_survival([(8, 8, 24, 26)], ids, {0}, [], edges, 1.0, printed=printed)[0]

    assert survived(printed)["edge_recall"] == 1.0 and survived(printed)["survived"]
    assert survived()["edge_recall"] == 0.0 and not survived()["survived"]


def test_a_bold_outline_that_prints_as_a_line_is_printed_and_is_no_tube():
    # The same drawing at 800 px: the outline, 8 px, prints 2.6 mm wide, a line to print rather than a shape to paint.
    image = np.full((600, 800, 3), WHITE, dtype=np.uint8)
    image[100:500, 150:650] = BLACK
    image[108:492, 158:642] = FILL
    image[200:400, 300:500] = (40, 200, 120)  # a second fill, so that the picture's lines are deep against both
    params = difficulty.DifficultyParams(num_colors=4, min_region_area_mm2=50.0, blur_sigma=0.0)
    analysis = pipeline.generate(image, params, long_edge=800, collect_analysis=True).analysis
    scale = bm.print_size.print_scale((800, 600))
    flats, inks = np.array([WHITE, FILL, (40, 200, 120)], dtype=np.uint8), np.array([BLACK], dtype=np.uint8)
    ink = bm.source_ink(image, flats, inks, scale.mm_to_px(5.0))

    assert analysis.line_art.is_line_art
    assert bm.tube_regions(analysis.region_id_map, ink, scale.mm_to_px(5.0)) == {"tube_regions": 0, "tube_ink_fraction": 0.0}
    assert bm.printed_ink_match(analysis.printed_ink, ink, 1.0, bm.source_ink_colored(image, flats, inks)) == {
        "ink_print_precision": 1.0,
        "ink_print_recall": 1.0,
        "ink_print_f1": 1.0,
    }
    # The fill's four corners inside the square outline are pockets no round brush reaches, left as paper (Q22), each
    # outlined by a short line beside the ink rather than down its middle.
    paper = (analysis.region_id_map < 0) & ~analysis.printed_ink
    corners = [paper[108:110, 158:160], paper[108:110, 640:642], paper[490:492, 158:160], paper[490:492, 640:642]]
    assert paper.sum() == sum(corner.sum() for corner in corners) == 12
    line_match = bm.ink_line_match(analysis.strokes, ink, scale.mm_to_px(0.5), analysis.printed_ink)
    assert line_match["ink_line_recall"] == 1.0 and line_match["ink_line_f1"] > 0.99


# --- the subject (T5.3) -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_a_box_as_an_outline_marks_the_pixels_the_box_does(seed):
    # Either way round, partly or wholly off the page, at fractions of a pixel or on whole ones.
    rng = np.random.default_rng(seed)
    for _ in range(500):
        h, w = (int(v) for v in rng.integers(1, 30, 2))
        if rng.random() < 0.3:
            x, y = (float(v) for v in rng.integers(-5, 35, 2))
            bw, bh = (float(v) for v in rng.integers(1, 20, 2))
        else:
            (x, y), (bw, bh) = rng.uniform(-10, 40, 2), rng.uniform(0.1, 25, 2)
        corners = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
        expected = bm._pixels_in_boxes((h, w), [(x, y, bw, bh)])
        np.testing.assert_array_equal(bm.outline_pixels((h, w), [corners]), expected)
        np.testing.assert_array_equal(bm.outline_pixels((h, w), [corners[::-1]]), expected)


def test_an_outline_holds_the_pixels_whose_middle_it_holds_its_left_and_top_edges_included():
    # A right triangle: middles on the long edge, a right-hand edge, are out (c + r = 3); its legs hold row and column 0.
    expected = np.add.outer(np.arange(5), np.arange(5)) <= 2
    np.testing.assert_array_equal(bm.outline_pixels((5, 5), [[(0, 0), (4, 0), (0, 4)]]), expected)
    np.testing.assert_array_equal(bm.outline_pixels((5, 5), [[(0, 4), (4, 0), (0, 0)]]), expected)
    # A U, concave, is the three boxes it is made of; two outlines that overlap mark their union, not what only one holds.
    u = [(0, 0), (6, 0), (6, 6), (4, 6), (4, 2), (2, 2), (2, 6), (0, 6)]
    np.testing.assert_array_equal(
        bm.outline_pixels((7, 7), [u]), bm._pixels_in_boxes((7, 7), [(0, 0, 6, 2), (0, 0, 2, 6), (4, 0, 2, 6)])
    )
    squares = [[(0, 0), (4, 0), (4, 4), (0, 4)], [(2, 2), (6, 2), (6, 6), (2, 6)]]
    np.testing.assert_array_equal(
        bm.outline_pixels((7, 7), squares), bm._pixels_in_boxes((7, 7), [(0, 0, 4, 4), (2, 2, 4, 4)])
    )
    # Fewer than three points hold nothing.
    assert not bm.outline_pixels((5, 5), [[(0, 0), (4, 4)]]).any() and not bm.outline_pixels((5, 5), []).any()


def test_an_outline_s_vertex_on_a_row_of_middles_is_crossed_once():
    # A diamond with its four corners on pixel middles. Each edge holds its upper end and not its lower one, so the row
    # through the left and right corners is crossed twice, not four times: its middles from the left corner on, up to
    # the right one, are in. The top and bottom corners hold no pixel: the top one is crossed twice at one point, the
    # bottom one not at all. On the slanted edges the upper left and lower left ones hold their middles, the others not.
    expected = np.zeros((5, 5), dtype=bool)
    expected[1, 1:3] = expected[3, 1:3] = True
    expected[2, 0:4] = True
    diamond = [(2.5, 0.5), (4.5, 2.5), (2.5, 4.5), (0.5, 2.5)]
    np.testing.assert_array_equal(bm.outline_pixels((5, 5), [diamond]), expected)
    np.testing.assert_array_equal(bm.outline_pixels((5, 5), [diamond[::-1]]), expected)


def test_subject_detail_counts_each_region_by_its_share_of_each_part_per_area_on_paper():
    ids = np.array([[0, 0, 1, 1], [0, 0, 2, 2]], dtype=np.int32)
    px_per_mm = 0.01  # a pixel is 100 cm² on paper: a density is regions per pixel
    left = np.zeros(ids.shape, dtype=bool)
    left[:, :2] = True
    # Region 0 wholly in the subject; regions 1 and 2 wholly in the background.
    assert bm.subject_detail(ids, left, px_per_mm) == {
        "subject_density": pytest.approx(1 / 4),
        "background_density": pytest.approx(2 / 4),
        "subject_density_ratio": pytest.approx(0.5),
    }
    # Regions 1 and 2 half in each: the subject holds 1 + 1/2 + 1/2 regions in 6 px, the background 1/2 + 1/2 in 2 px.
    wider = np.zeros(ids.shape, dtype=bool)
    wider[:, :3] = True
    assert bm.subject_detail(ids, wider, px_per_mm) == {
        "subject_density": pytest.approx(2 / 6),
        "background_density": pytest.approx(1 / 2),
        "subject_density_ratio": pytest.approx(2 / 3),
    }
    # Pixels in no region count in neither part, nor in its area; and on paper, 100 cm² is 10,000 mm².
    holed = ids.copy()
    holed[0, 0] = -1
    assert bm.subject_detail(holed, left, 1.0)["subject_density"] == pytest.approx(1.0 / (3 / 10_000))
    # A part with no region's pixel has no density, and then there is no ratio.
    assert bm.subject_detail(ids, np.zeros(ids.shape, dtype=bool), px_per_mm) == {
        "subject_density": None,
        "background_density": pytest.approx(3 / 8),
        "subject_density_ratio": None,
    }
    assert bm.subject_detail(ids, np.ones(ids.shape, dtype=bool), px_per_mm)["subject_density_ratio"] is None
    only_ink = np.full(ids.shape, -1, dtype=np.int32)
    only_ink[:, 2:] = ids[:, 2:]
    assert bm.subject_detail(only_ink, left, px_per_mm)["subject_density"] is None


def test_subject_fidelity_scores_the_subject_as_face_fidelity_scores_a_box():
    rng = np.random.default_rng(3)
    source = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    painted = np.clip(source.astype(np.int16) + rng.integers(-30, 30, source.shape), 0, 255).astype(np.uint8)
    box = (12, 5, 30, 20)
    face = bm.face_fidelity(source, painted, [box])
    subject = bm.subject_fidelity(source, painted, bm._box_mask((40, 60), [box]))
    assert subject == {"subject_de00_mean": face["face_de00_mean"], "subject_ssim": face["face_ssim"]}
    assert bm.subject_fidelity(source, source, np.ones((40, 60), dtype=bool)) == {
        "subject_de00_mean": 0.0,
        "subject_ssim": pytest.approx(1.0),
    }
    assert bm.subject_fidelity(source, painted, np.zeros((40, 60), dtype=bool)) == {
        "subject_de00_mean": None,
        "subject_ssim": None,
    }


def _corner(apex_deg: float) -> np.ndarray:
    """A triangle of region 1 in region 0, 160 x 140, its point ``apex_deg`` sharp at row 80, column 125."""
    half = np.radians(apex_deg) / 2
    point = np.array([125.0, 80.0])
    corners = [point, point + (-70, -70 * np.tan(half)), point + (-70, 70 * np.tan(half))]
    page = np.zeros((160, 140), dtype=np.int32)
    cv2.fillPoly(page, [np.round(np.array(corners) * 16).astype(np.int32)], 1, cv2.LINE_8, shift=4)
    return page


@pytest.mark.parametrize("apex_deg", [15, 20, 30, 60])
def test_a_corner_s_tip_is_paintable_down_to_the_sharpest_corner_counted(apex_deg):
    from tessellatum.core import regions

    page = _corner(apex_deg)
    slivers = bm.sliver_mask(page, 10.0)
    tips = bm.corner_tips(page, 10.0)

    assert slivers[80, 124] and not (tips & ~slivers).any()  # its point is beyond the brush; tips are never reached
    assert tips[80, 124] == (apex_deg >= bm.CORNER_SHARPEST_DEG)  # a corner sharper than that is a sliver still
    # The pipeline keeps the same tips (``regions.corner_tips``), measured on its own.
    np.testing.assert_array_equal(tips, regions.corner_tips(page, 2, 10.0, bm.CORNER_SHARPEST_DEG))


def test_a_bar_or_a_ring_thinner_than_the_brush_has_no_corners_to_paint():
    narrow = _bands(4)
    ring = np.ones((40, 40), dtype=np.int32)
    ring[10:30, 10:30] = 2  # a square in a ring 10 px wide, which a 10 px brush fits nowhere along its sides

    assert not bm.corner_tips(narrow, BRUSH_5PX)[narrow == 20].any()
    tips = bm.corner_tips(ring, 10.0)
    assert not tips[12:28, :8].any() and not tips[:8, 12:28].any()


def test_a_painting_larger_than_its_source_is_area_averaged_down_to_it():
    # From 1.0.10 a page can be made of the picture scaled up: its painting is compared at the source's size with its
    # edges blended as the source's are, not sampled.
    painting = np.zeros((40, 60, 3), dtype=np.uint8)
    painting[:, 31:] = 200  # an edge through the middle of the source's column 15, at half the size
    down = bm.painting_at(painting, (30, 20))
    assert down.shape == (20, 30, 3) and down[0, 15, 0] == 100  # half and half
    same = np.zeros((20, 30, 3), dtype=np.uint8)
    assert bm.painting_at(same, (30, 20)) is same


def test_a_found_subject_is_scored_against_an_exact_mask_with_void_left_out():
    reference = np.zeros((100, 100), np.uint8)
    reference[20:80, 20:80] = bm.MASK_SUBJECT  # 3600 px of subject
    exact = bm.subject_mask_match(reference == bm.MASK_SUBJECT, reference)
    assert exact == {"subject_found_iou": 1.0, "subject_found_cutoff": 0.0, "subject_found_islands": 0.0,
                     "subject_found_edge_f": 1.0}
    # A tenth of the subject cut off, and as much background taken in: IoU 3240 / 3960.
    found = reference == bm.MASK_SUBJECT
    found[20:26, 20:80] = False
    found[80:86, 20:80] = True
    scores = bm.subject_mask_match(found, reference)
    assert scores["subject_found_iou"] == pytest.approx(3240 / 3960)
    assert scores["subject_found_cutoff"] == pytest.approx(0.1) and scores["subject_found_islands"] == pytest.approx(0.1)
    # Moved 6 px against a tolerance of 1.4 px: the moved edges miss, the two sides still meet.
    assert 0.3 < scores["subject_found_edge_f"] < 0.8
    # The same mistakes where the mask is void count for nothing.
    reference[14:26, 20:80] = bm.MASK_VOID
    reference[80:86, 20:80] = bm.MASK_VOID
    scores = bm.subject_mask_match(found, reference)
    assert scores["subject_found_cutoff"] == 0.0 and scores["subject_found_islands"] == 0.0
    assert scores["subject_found_iou"] == 1.0 and scores["subject_found_edge_f"] == 1.0
    # No subject in the mask, or a found subject of another size: nothing to score.
    assert set(bm.subject_mask_match(found, np.zeros_like(reference)).values()) == {None}
    assert set(bm.subject_mask_match(found[:50], reference).values()) == {None}


def _blobs(shape=(300, 400)) -> np.ndarray:
    """A label map of overlapping disks: regions with curved boundaries everywhere."""
    rng = np.random.default_rng(0)
    labels = np.zeros(shape, dtype=np.int32)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    for k in range(12):
        cx, cy, r = rng.integers(0, shape[1]), rng.integers(0, shape[0]), rng.integers(20, 80)
        labels[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = k + 1
    return labels


def _page_of(labels: np.ndarray, long_edge: int = 220) -> np.ndarray:
    h, w = labels.shape
    size = (round(w * long_edge / max(h, w)), round(h * long_edge / max(h, w)))
    return cv2.resize(labels.astype(np.float32), size, interpolation=cv2.INTER_NEAREST).astype(np.int32)


def test_a_picture_is_changed_in_its_lightness_by_the_l_asked_or_cut_or_resized():
    gray = np.full((50, 60, 3), 128, dtype=np.uint8)
    lightness = bm.bgr_to_lab_exact(gray)[0, 0, 0]
    for change in bm.PERTURBATIONS:
        changed = bm.perturb(gray, change)
        assert changed.dtype == np.uint8 and changed.flags.c_contiguous
        assert bm.bgr_to_lab_exact(changed)[0, 0, 0] - lightness == pytest.approx(change.lightness, abs=0.3)
    assert bm.perturb(gray, bm.Perturbation("shift", crop_px=1)).shape == (49, 59, 3)
    assert bm.perturb(gray, bm.Perturbation("scale", scale=0.5)).shape == (25, 30, 3)
    assert bm.perturb(gray, bm.Perturbation("jpeg", jpeg_quality=85)).shape == gray.shape
    # White stays white: lightness is clipped at L* 100.
    assert (bm.perturb(np.full((4, 4, 3), 255, dtype=np.uint8), bm.Perturbation("up", lightness=5)) == 255).all()


def test_a_page_of_the_picture_cut_or_resized_is_set_on_the_first_page_s_pixels():
    labels = _blobs()
    page = _page_of(labels)
    for crop_px, scale in ((1, 1.0), (40, 1.0), (0, 0.97), (0, 0.5)):
        changed = labels[crop_px:, crop_px:]
        if scale != 1.0:
            size = (round(changed.shape[1] * scale), round(changed.shape[0] * scale))
            changed = cv2.resize(changed.astype(np.float32), size, interpolation=cv2.INTER_NEAREST).astype(np.int32)
        first, other = bm.page_onto_page(page, labels.shape, _page_of(changed), changed.shape, crop_px)
        assert first.shape == other.shape
        assert bm.boundary_f1(first, other) > 0.99
    # Without being set on the first page's pixels, the page of a picture cut by 40 px lines up with nothing.
    cut = _page_of(labels[40:, 40:])
    assert bm.boundary_f1(page[: cut.shape[0], : cut.shape[1]], cut) < 0.5
    # The edges are left out, as far in as STABILITY_MARGIN_PX.
    first, _ = bm.page_onto_page(page, labels.shape, page, labels.shape)
    assert first.shape == (page.shape[0] - 2 * bm.STABILITY_MARGIN_PX, page.shape[1] - 2 * bm.STABILITY_MARGIN_PX)


def test_a_legend_color_is_kept_when_the_other_legend_has_one_close_paired_once():
    legend = np.array([[30, 60, 200], [200, 200, 200], [20, 20, 20], [90, 160, 40]], dtype=np.uint8)
    assert bm.colors_kept(legend, legend) == 1.0
    assert bm.colors_kept(legend, legend[:2]) == 0.5
    assert bm.colors_kept(legend[:1], np.repeat(legend[:1], 3, axis=0)) == 1.0
    # One color of the other legend keeps one of the first's, however close another is to it.
    grays = np.array([[100, 100, 100], [101, 101, 101]], dtype=np.uint8)
    assert bm.colors_kept(grays, grays[:1]) == 0.5
    assert bm.colors_kept(legend[:0], legend) is None and bm.colors_kept(legend, legend[:0]) == 0.0
    # The picture made lighter: its colors are expected that much lighter.
    lighter = bm.perturb(legend.reshape(1, -1, 3), bm.Perturbation("up", lightness=5)).reshape(-1, 3)
    assert bm.colors_kept(legend, lighter) < 1.0
    assert bm.colors_kept(legend, lighter, lightness=5) == 1.0


def test_stability_is_the_mean_of_the_changes_and_its_least_f1():
    labels = _blobs()
    page = _page_of(labels)
    legend = np.array([[30, 60, 200], [200, 200, 200]], dtype=np.uint8)
    same = bm.stability_change(page, labels.shape, 10, legend, page, labels.shape, 10, legend, bm.PERTURBATIONS[4])
    assert same == {"change": "JPEG 85", "boundary_f1": 1.0, "regions": 10, "regions_change": 0.0, "colors_kept": 1.0}
    changes = [
        {"boundary_f1": 0.9, "regions_change": -0.1, "colors_kept": 1.0},
        {"boundary_f1": 0.7, "regions_change": 0.3, "colors_kept": 0.5},
    ]
    scores = bm.stability_scores(changes)
    assert scores == pytest.approx(
        {"stability_boundary_f1": 0.8, "stability_boundary_f1_min": 0.7, "stability_regions_change": 0.2,
         "stability_colors_kept": 0.75}
    )
    assert set(bm.stability_scores([]).values()) == {None}
