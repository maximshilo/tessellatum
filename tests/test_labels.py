"""Where each region's number goes: inside it and clear of the lines, smaller if it must, or outside it with a leader."""

import dataclasses
import itertools
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tessellatum.core import kernels
from tessellatum.core import render as render_module
from tessellatum.core.boundaries import trace_boundaries
from tessellatum.core.labels import (
    FONT_SIZE_RADIUS_RATIO,
    MAX_FONT_SIZE,
    MIN_FONT_SIZE,
    Label,
    LabelSpacing,
    _LeaderRoom,
    _leader_end,
    _pixels_along,
    _roomiest_box,
    cleared,
    min_font_size,
    place_labels,
    text_box_size,
)
from tessellatum.core.print_size import MIN_LABEL_SIZE_PT, print_scale
from tessellatum.core.regions import extract_regions
from tessellatum.core.render import PAPER, ink_coverage, render_page

LINE_PX = 1.3  # a 0.3 mm line on a 3:4 preview
SPACING = LabelSpacing(
    min_font_size=10, label_gap_px=LINE_PX, leader_width_px=LINE_PX, leader_dot_px=3 * LINE_PX, leader_reach_px=35.0
)


def _page(ids: np.ndarray, colors=None):
    """The page's regions, and where its lines leave the paper bare."""
    colors = np.arange(ids.max() + 1, dtype=np.int32) if colors is None else np.asarray(colors, dtype=np.int32)
    regions = extract_regions(ids, colors)
    free = ink_coverage(ids.shape[::-1], trace_boundaries(ids), LINE_PX) == 0
    return regions, free


def _pixels(box) -> tuple[slice, slice]:
    x0, y0, x1, y1 = (int(v) for v in box)
    return slice(y0, y1), slice(x0, x1)


def _preferred(region) -> int:
    return max(SPACING.min_font_size, int(min(MAX_FONT_SIZE, region.interior_radius * FONT_SIZE_RADIUS_RATIO)))


@pytest.mark.parametrize("size", [(825, 1100), (1100, 825), (1100, 1100), (1800, 2400), (2048, 1366), (600, 450), (64, 48), (4000, 3000)])
def test_the_smallest_number_prints_at_least_its_points_and_is_never_under_ten_pixels(size):
    scale = print_scale(size)

    smallest = min_font_size(size)

    assert smallest >= MIN_FONT_SIZE
    assert smallest / scale.px_per_pt >= MIN_LABEL_SIZE_PT  # the arithmetic the benchmark measures a number with
    assert smallest == MIN_FONT_SIZE or (smallest - 1) / scale.px_per_pt < MIN_LABEL_SIZE_PT  # and no larger than that


def test_the_preview_keeps_its_ten_pixel_floor_and_an_export_gets_three_points():
    assert min_font_size((825, 1100)) == 10  # 3 pt is 4.6 px here
    assert min_font_size((1800, 2400)) == 11  # 3 pt is 10.03 px here: the whole pixel above it
    assert min_font_size((825, 1100), 6.0) == 10  # 6 pt is 9.2 px here
    assert min_font_size((1800, 2400), 6.0) == 21  # 6 pt is 20.05 px here


def test_a_roomy_region_keeps_its_number_at_its_middle_at_the_size_it_prefers():
    ids = np.zeros((200, 300), dtype=np.int32)
    ids[40:160, 60:240] = 1
    regions, free = _page(ids)
    inner = regions[1]

    label = next(label for label in place_labels(regions, ids, free, SPACING) if label.region_id == 1)

    width, height = text_box_size("2", _preferred(inner))
    x, y = inner.interior_point
    assert (label.text, label.font_size, label.leader) == ("2", _preferred(inner), None)
    assert label.box == (x - width // 2, y - height // 2, x - width // 2 + width, y - height // 2 + height)


def test_a_number_moves_off_a_line_through_the_middle_and_keeps_as_far_from_the_lines_as_it_can():
    ids = np.ones((60, 200), dtype=np.int32)
    ids[:, :1] = 0  # a sliver down the left edge, so the page has a line at all
    regions, free = _page(ids)
    wide = next(region for region in regions if region.region_id == 1)
    x, _y = wide.interior_point
    free[:, x - 2 : x + 3] = False  # something drawn down the middle of the region

    label = next(label for label in place_labels(regions, ids, free, SPACING) if label.region_id == 1)

    assert label.font_size == _preferred(wide) and label.leader is None
    rows, columns = _pixels(label.box)
    assert free[rows, columns].all() and (ids[rows, columns] == 1).all()
    # Well clear of what runs down the middle, and of the page's edges above and below.
    assert columns.stop <= x - 2 - 10 or columns.start >= x + 3 + 10
    assert rows.start >= 10 and rows.stop <= 50


def test_a_number_that_does_not_fit_at_the_size_it_prefers_is_made_smaller_but_never_under_the_smallest():
    ids = np.zeros((150, 150), dtype=np.int32)
    ids[20:130, 20:130] = 1
    regions, free = _page(ids)
    big = next(region for region in regions if region.region_id == 1)
    room = np.zeros_like(free)
    room[60:70, 50:63] = True  # a window 13 x 10 is all the room the region has
    free &= room | (ids == 0)

    label = next(label for label in place_labels(regions, ids, free, SPACING) if label.region_id == 1)

    assert SPACING.min_font_size <= label.font_size < _preferred(big)
    assert label.leader is None
    assert free[_pixels(label.box)].all() and room[_pixels(label.box)].all()
    for larger in range(label.font_size + 1, _preferred(big) + 1):  # the largest that fits: every larger one is too big
        width, height = text_box_size("2", larger)
        assert width > 13 or height > 10


def _small_squares(count: int, side: int, spacing: int) -> np.ndarray:
    """A 200 x 300 page of background with ``count`` squares ``side`` px wide in a row across its middle."""
    ids = np.zeros((200, 300), dtype=np.int32)
    for i in range(count):
        left = 150 - (count * (side + spacing)) // 2 + i * (side + spacing)
        ids[100 : 100 + side, left : left + side] = i + 1
    return ids


def test_a_region_too_small_for_its_number_gets_it_written_beside_it_with_a_leader_pointing_in():
    ids = _small_squares(1, side=8, spacing=0)
    regions, free = _page(ids, colors=[0, 11])  # the square is color 12: a two-digit number
    square = next(region for region in regions if region.region_id == 1)

    label = next(label for label in place_labels(regions, ids, free, SPACING) if label.region_id == 1)

    assert (label.text, label.font_size) == ("12", SPACING.min_font_size)
    rows, columns = _pixels(label.box)
    assert free[rows, columns].all() and (ids[rows, columns] == 0).all()  # in the neighbor, clear of its lines
    end, anchor = label.leader
    assert anchor == tuple(float(v) for v in square.interior_point)  # it points at the middle of the square
    # It stops short of the number, by half its own width and a pixel of anti-aliasing...
    x0, y0, x1, y1 = label.box
    gap = math.hypot(max(x0 - 0.5 - end[0], 0, end[0] - (x1 - 0.5)), max(y0 - 0.5 - end[1], 0, end[1] - (y1 - 0.5)))
    assert gap == pytest.approx(SPACING.leader_width_px / 2 + 1)
    # ...and runs through the square and the region the number is in, nowhere else, within reach. It can end
    # on the square's own line: the number is then just across it.
    path = _pixels_along(anchor, end)
    assert set(ids[path].tolist()) <= {0, 1}
    assert math.dist(anchor, end) <= SPACING.leader_reach_px + gap


def test_numbers_written_beside_their_regions_keep_clear_of_each_other_and_of_every_leader():
    ids = _small_squares(6, side=8, spacing=6)
    regions, free = _page(ids)

    labels = place_labels(regions, ids, free, SPACING)

    with_leaders = [label for label in labels if label.leader is not None]
    assert len(with_leaders) == 6 and labels[0].leader is None  # the background's own number goes first
    for one, other in itertools.combinations(labels, 2):
        a, b = one.box, other.box
        apart = max(b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])
        assert apart >= math.ceil(SPACING.label_gap_px)  # in whole pixels
    for label in with_leaders:
        path = _pixels_along(label.leader[1], label.leader[0])
        for other in labels:
            if other is not label:
                rows, columns = _pixels(other.box)
                assert not ((path[0] >= rows.start) & (path[0] < rows.stop) & (path[1] >= columns.start) & (path[1] < columns.stop)).any()


def test_a_leader_crosses_another_region_only_when_there_is_no_other_way_out():
    ids = np.zeros((200, 200), dtype=np.int32)
    ids[90:110, 90:110] = 2  # a ring too thin to hold a number...
    ids[96:104, 96:104] = 1  # ...around a square too small to hold one
    regions, free = _page(ids)

    labels = {label.region_id: label for label in place_labels(regions, ids, free, SPACING)}

    end, anchor = labels[1].leader
    assert 2 in set(ids[_pixels_along(anchor, end)].tolist())
    assert (ids[_pixels(labels[1].box)] == 0).all()


def test_with_no_room_anywhere_a_number_still_goes_at_the_middle_of_its_region():
    ids = _small_squares(1, side=30, spacing=0)
    regions, free = _page(ids)
    nowhere = np.zeros_like(free)

    labels = place_labels(regions, ids, nowhere, SPACING)

    assert [label.region_id for label in labels] == [0, 1]
    assert all(label.leader is None and label.font_size == SPACING.min_font_size for label in labels)
    assert all(label.cramped for label in labels)  # the last resort says so, for the pipeline to act on
    x, y = regions[1].interior_point
    x0, y0, x1, y1 = labels[1].box
    assert x0 <= x < x1 and y0 <= y < y1


def test_every_region_is_numbered_clear_of_the_lines_and_of_the_other_numbers():
    # Patches of five colors, some of them roomy and some not, with squares too small for a number among them.
    rng = np.random.default_rng(3)
    colors = np.repeat(np.repeat(rng.integers(0, 5, size=(10, 12)), 20, axis=0), 20, axis=1)
    for top, left in rng.integers(10, 180, size=(12, 2)):
        colors[top : top + 6, left : left + 6] = 5
    # One id per connected patch, as the region stage leaves them.
    patches = np.zeros(colors.shape, dtype=np.int32)
    next_id = 0
    for color in range(6):
        count, components = cv2.connectedComponents((colors == color).astype(np.uint8), connectivity=8)
        patches[components > 0] = components[components > 0] + next_id - 1
        next_id += count - 1
    regions, free = _page(patches, colors=np.arange(next_id) % 12)

    labels = place_labels(regions, patches, free, SPACING)

    assert sorted(label.region_id for label in labels) == sorted(region.region_id for region in regions)
    assert any(label.leader is not None for label in labels)
    for label in labels:
        assert free[_pixels(label.box)].all()
        assert label.font_size >= SPACING.min_font_size
    for one, other in itertools.combinations(labels, 2):
        a, b = one.box, other.box
        assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])
    assert place_labels(regions, patches, free, SPACING) == labels  # and the same page every time


def test_a_number_stays_inside_its_own_region_whatever_the_ink_leaves_free():
    # On a real page a line inks both pixels beside every crack, so a box free
    # of ink is inside one region anyway; place_labels promises it regardless.
    ids = _small_squares(1, side=6, spacing=0)
    regions, _free = _page(ids)
    no_lines = np.ones(ids.shape, dtype=bool)

    square = next(label for label in place_labels(regions, ids, no_lines, SPACING) if label.region_id == 1)

    # A 10 px number is 8 px tall: its box centred on the 6 px square would reach into the background.
    assert square.leader is not None
    assert (ids[_pixels(square.box)] == 0).all()


def test_a_leader_takes_the_long_way_round_rather_than_cross_another_region():
    ids = np.full((200, 300), 2, dtype=np.int32)
    ids[128:, :] = 0  # open room below
    ids[94:128, 140:158] = 3  # a wall too thin to hold a number, down to the open room...
    ids[106:128, 146:152] = 0  # ...with a corridor through it
    ids[100:106, 146:152] = 1  # a square too small for its number, walled in but for the corridor
    regions, free = _page(ids)

    square = next(label for label in place_labels(regions, ids, free, SPACING) if label.region_id == 1)

    # Across the wall is nearer, but the leader would cross it; down the corridor it stays in two regions.
    end, anchor = square.leader
    assert set(ids[_pixels_along(anchor, end)].tolist()) == {0, 1}
    assert (ids[_pixels(square.box)] == 0).all()
    assert math.dist(anchor, end) > 20


def _slivers(seed: int) -> np.ndarray:
    """A page of eight small squares dropped on top of each other, leaving slivers with no room for a number."""
    rng = np.random.default_rng(seed)
    ids = np.zeros((120, 160), dtype=np.int32)
    for i, (top, left) in enumerate(rng.integers(30, 90, size=(8, 2))):
        ids[top : top + 6, left : left + 6] = i + 1
    return ids


def _leader_ink(size: tuple[int, int], labels) -> np.ndarray:
    """Where the leaders' lines and dots put any ink, drawn as the renderer draws them."""
    ink = np.zeros(size[::-1], dtype=bool)
    for label in labels:
        if label.leader is not None:
            points = np.array(label.leader, dtype=np.float64)
            ink |= ink_coverage(size, [points], SPACING.leader_width_px) > 0
            ink |= ink_coverage(size, [points[1:].repeat(2, axis=0)], SPACING.leader_dot_px) > 0
    return ink


@pytest.mark.parametrize("seed", range(40))
def test_no_leader_s_line_or_dot_reaches_a_number_its_own_included(seed):
    ids = _slivers(seed)
    regions, free = _page(ids)

    labels = place_labels(regions, ids, free, SPACING)

    leader_ink = _leader_ink(ids.shape[::-1], labels)
    for label in labels:
        rows, columns = _pixels(label.box)
        if free[rows, columns].all():  # a number with no room anywhere goes on the lines regardless
            assert not leader_ink[rows, columns].any()


@pytest.mark.parametrize("size", [(1100, 825), (2400, 1800)])
def test_a_speck_or_a_stroke_a_pixel_wide_gets_its_number_beside_it_with_a_leader(size):
    # The finest brush leaves regions a pixel wide, whose outline encloses no area: they are numbered all the same.
    width, height = size
    ids = np.zeros((height, width), dtype=np.int32)
    ids[height // 2, width // 3] = 1
    ids[height // 3 : height // 3 + 40, 2 * width // 3] = 2
    regions = extract_regions(ids, np.array([0, 1, 2], dtype=np.int32))

    rendered = render_page(size, regions, ids)

    numbers = {label.region_id: label for label in rendered.labels}
    assert sorted(numbers) == [0, 1, 2]
    for region_id in (1, 2):
        _end, anchor = numbers[region_id].leader
        assert ids[int(anchor[1]), int(anchor[0])] == region_id
    _clear_of_everything(rendered)


def test_placing_the_numbers_can_be_stopped_before_any_of_them():
    # A page of thousands of regions takes seconds to number, so the caller is asked before each number is tried in
    # its region, and again before each that has no room there is written beside it; it stops the placement by raising.
    ids = _small_squares(3, side=6, spacing=30)
    regions, free = _page(ids)
    asked = []

    labels = place_labels(regions, ids, free, SPACING, check_cancelled=lambda: asked.append(True))

    leaders = sum(label.leader is not None for label in labels)
    assert len(labels) == len(regions) == 4 and leaders == 3 and len(asked) == len(regions) + leaders

    class Stop(Exception):
        pass

    def stop_before_the_last():
        if len(asked) == 2 * (len(regions) + leaders) - 1:
            raise Stop
        asked.append(True)

    with pytest.raises(Stop):
        place_labels(regions, ids, free, SPACING, check_cancelled=stop_before_the_last)


def test_a_leader_once_placed_holds_its_path_against_the_numbers_after_it():
    ids = _small_squares(1, side=6, spacing=0)
    regions, free = _page(ids)
    square = next(region for region in regions if region.region_id == 1)
    room = _LeaderRoom(ids, free, [], [square.interior_point], SPACING)

    label = room.place(square)

    end, anchor = label.leader
    assert room.leaders[_pixels_along(anchor, end)].all() and room.boxes[_pixels(label.box)].all()


def _clear_of_everything(rendered) -> None:
    """Every number's box holds no ink of a line or a leader, and overlaps no other number."""
    lines, leaders = np.asarray(rendered.outlines), np.asarray(rendered.leaders)
    for label in rendered.labels:
        rows, columns = _pixels(label.box)
        assert (lines[rows, columns] == PAPER).all() and (leaders[rows, columns] == PAPER).all(), label
    for one, other in itertools.combinations(rendered.labels, 2):
        a, b = one.box, other.box
        assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]), (one, other)


@pytest.mark.parametrize("size", [(1100, 825), (2400, 1800)])
def test_a_ring_and_the_square_it_walls_in_both_get_their_numbers_clear_of_everything(size):
    # Neither has room for its number, and the square's leader has to cross the ring: at print scale, where a
    # leader reaches 8 mm, the ring's number must not be crowded out by the square's.
    width, height = size
    ids = np.zeros((height, width), dtype=np.int32)
    ids[height // 2 - 7 : height // 2 + 7, width // 2 - 7 : width // 2 + 7] = 2
    ids[height // 2 - 4 : height // 2 + 4, width // 2 - 4 : width // 2 + 4] = 1
    regions = extract_regions(ids, np.array([0, 1, 11], dtype=np.int32))  # the ring's number has two digits

    rendered = render_page(size, regions, ids)

    numbers = {label.region_id: label for label in rendered.labels}
    assert numbers[1].leader is not None and numbers[2].leader is not None
    _clear_of_everything(rendered)


@pytest.mark.parametrize("size", [(1100, 825), (2400, 1800)])
def test_a_region_two_pixels_wide_gets_a_leader_that_stops_short_of_its_number(size):
    # Its middle is on its edge, so the nearest room is under a pixel away: too near for a leader, let alone a dot.
    width, height = size
    ids = np.zeros((height, width), dtype=np.int32)
    ids[height // 2 : height // 2 + 2, width // 2 - 40 : width // 2 + 40] = 1
    regions = extract_regions(ids, np.array([0, 1], dtype=np.int32))

    rendered = render_page(size, regions, ids)

    strip = next(label for label in rendered.labels if label.region_id == 1)
    end, anchor = strip.leader
    assert math.dist(end, anchor) > 0
    _clear_of_everything(rendered)


def _scattered(seed: int) -> np.ndarray:
    """A page of 6-13 rectangles 3-9 px across dropped on top of each other: regions too small for a number, touching."""
    rng = np.random.default_rng(seed)
    ids = np.zeros((120, 160), dtype=np.int32)
    for i in range(int(rng.integers(6, 14))):
        top, left = rng.integers(30, 90, size=2)
        height, width = rng.integers(3, 10, size=2)
        ids[top : top + height, left : left + width] = i + 1
    return ids


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_a_number_written_outside_its_region_stays_wholly_outside_it_whatever_the_ink_leaves_free(seed):
    # With lines drawn, a box free of ink cannot reach into its own region anyway; place_labels promises it regardless.
    ids = _scattered(seed)
    regions, _free = _page(ids)

    labels = place_labels(regions, ids, np.ones(ids.shape, dtype=bool), SPACING)

    for label in labels:
        if label.leader is not None:
            assert not (ids[_pixels(label.box)] == label.region_id).any()


@pytest.mark.parametrize("seed", [12, 15, 18])
def test_no_leader_s_line_runs_through_another_number(seed):
    ids = _scattered(seed)
    regions, free = _page(ids)

    labels = place_labels(regions, ids, free, SPACING)

    for label in labels:
        if label.leader is None:
            continue
        line = ink_coverage(ids.shape[::-1], [np.array(label.leader, dtype=np.float64)], SPACING.leader_width_px) > 0
        for other in labels:
            if other is not label:
                assert not line[_pixels(other.box)].any()


@pytest.mark.parametrize("seed", [0, 3, 5])
def test_with_a_dot_smaller_than_its_line_no_number_goes_too_near_for_a_leader_to_reach_it(seed):
    # The dot keeps every number farther from the point a leader starts from than the leader stops short of it; a
    # style with a small dot does not, and a number that near is passed over, not given a leader running backwards.
    ids = _scattered(seed)
    regions, free = _page(ids)
    small_dot = dataclasses.replace(SPACING, leader_dot_px=0.5)

    labels = place_labels(regions, ids, free, small_dot)

    for label in labels:
        if label.leader is not None:
            (x, y) = label.leader[1]
            x0, y0, x1, y1 = label.box
            near = (min(max(x, x0 - 0.5), x1 - 0.5), min(max(y, y0 - 0.5), y1 - 0.5))
            assert math.dist((x, y), near) > small_dot.leader_width_px / 2 + 1


def _hatched_page(hatch_left: bool = True):
    """Two regions side by side, 60 x 60 px each, hatched with a stroke on every other column (1 px of paper between).

    Returns the regions, the region map the numbers see (the strokes in no region), the free pixels, the strokes, and
    the detail ink a number may clear: the strokes more than 4 px from the other region, by region.
    """
    ids = np.zeros((60, 120), dtype=np.int32)
    ids[:, 60:] = 1
    regions, free = _page(ids)
    strokes = np.zeros(ids.shape, dtype=bool)
    strokes[:, 61::2] = True
    if hatch_left:
        strokes[:, 1:60:2] = True
    detail = np.where(strokes & (np.abs(np.arange(120) - 59.5) > 4)[None, :], ids, -1).astype(np.int32)
    return regions, np.where(strokes, -1, ids), free & ~strokes, strokes, detail


def test_a_number_with_no_room_but_on_hatching_clears_its_own_detail_ink():
    regions, seen, free, strokes, detail = _hatched_page()

    labels = place_labels(regions, seen, free, SPACING, detail)

    assert [label.clears for label in labels] == [True, True]
    assert all(label.leader is None and not label.cramped for label in labels)  # clearing found room: not the last resort
    gap = math.ceil(SPACING.label_gap_px)
    clear = cleared(labels, detail, SPACING.label_gap_px)
    for label in labels:
        x0, y0, x1, y1 = (int(v) for v in label.box)
        spaced = (slice(y0 - gap, y1 + gap), slice(x0 - gap, x1 + gap))
        assert (seen[spaced] == -1).any()  # there was ink under it
        assert ((detail[spaced] == label.region_id) | (free[spaced] & (seen[spaced] == label.region_id))).all()
        assert clear[spaced][strokes[spaced]].all()  # and after clearing, its box and the gap round it are bare
    assert not (clear & (detail < 0)).any()  # nothing but detail ink is cleared


def test_a_number_that_fits_or_has_room_for_a_leader_clears_nothing():
    regions, seen, free, _strokes, detail = _hatched_page(hatch_left=False)

    labels = place_labels(regions, seen, free, SPACING, detail)

    left, right = sorted(labels, key=lambda label: label.region_id)
    assert not left.clears and left.leader is None  # it fits in its own region
    assert not right.clears and right.leader is not None  # the hatched one points in from the room next door
    assert not cleared(labels, detail, SPACING.label_gap_px).any()
    assert not left.cramped and not right.cramped


def test_without_detail_ink_a_number_on_hatching_lands_on_the_ink_as_before():
    regions, seen, free, _strokes, _detail = _hatched_page()

    labels = place_labels(regions, seen, free, SPACING)

    assert not any(label.clears for label in labels)
    assert any(not free[_pixels(label.box)].all() for label in labels)


def _hatched_regions(ids: np.ndarray, margin: float = 4.0):
    """Every region hatched with a stroke on every other column; the strokes more than ``margin`` px from another
    region are its detail ink. Returns the regions, the map the numbers see, the free pixels and the detail ink."""
    regions, free = _page(ids)
    strokes = np.zeros(ids.shape, dtype=bool)
    strokes[:, 1::2] = True
    others = np.zeros(ids.shape, dtype=bool)
    for rid in np.unique(ids):
        near_other = cv2.dilate((ids != rid).astype(np.uint8), np.ones((2 * int(margin) + 1,) * 2, np.uint8)).astype(bool)
        others |= (ids == rid) & near_other
    detail = np.where(strokes & ~others, ids, -1).astype(np.int32)
    return regions, np.where(strokes, -1, ids), free & ~strokes, detail


def _clear_of_kept_ink(label, seen, free, detail) -> bool:
    """Whether a cleared number's box, and the gap round it, lie on its own region's free pixels and detail ink alone."""
    gap = math.ceil(SPACING.label_gap_px)
    x0, y0, x1, y1 = (int(v) for v in label.box)
    spaced = (slice(y0 - gap, y1 + gap), slice(x0 - gap, x1 + gap))
    own = (detail[spaced] == label.region_id) | (free[spaced] & (seen[spaced] == label.region_id))
    return bool(own.all())


def test_a_cleared_number_keeps_a_gap_from_the_ink_that_stays():
    ids = np.zeros((60, 120), dtype=np.int32)
    ids[:, 60:] = 1
    regions, seen, free, detail = _hatched_regions(ids)
    detail[:, 31] = -1  # a stroke through region 0's middle that is not its detail ink: it stays printed

    labels = place_labels(regions, seen, free, SPACING, detail)

    assert all(label.clears for label in labels)
    assert all(_clear_of_kept_ink(label, seen, free, detail) for label in labels)


def test_a_number_clears_no_other_region_s_hatching():
    ids = np.zeros((60, 120), dtype=np.int32)
    ids[:, 60:68] = 1  # too narrow to have detail ink 4 px from both its neighbors
    ids[:, 68:] = 2
    regions, seen, free, detail = _hatched_regions(ids)
    assert not (detail == 1).any()
    detail[15:45, 40:56] = 0  # and a solid block of region 0's, room enough for a number, in reach of region 1's
    seen[15:45, 40:56] = -1
    free[15:45, 40:56] = False

    labels = {label.region_id: label for label in place_labels(regions, seen, free, SPACING, detail)}

    assert not labels[1].clears  # its neighbors' hatching is theirs to clear: it lands on its own ink instead
    assert labels[0].clears and labels[2].clears
    assert all(_clear_of_kept_ink(label, seen, free, detail) for label in labels.values() if label.clears)


def test_cleared_takes_only_the_number_s_own_region_s_detail_ink():
    detail = np.full((20, 40), -1, dtype=np.int32)
    detail[:, 1:20:2] = 0
    detail[:, 21::2] = 1
    label = Label(1, "2", 10, (15, 5, 25, 13), clears=True)  # its box and gap reach into region 0's hatching

    clear = cleared([label], detail, 1.3)

    assert clear[3:15, 21:27].any() and not (clear & (detail != 1)).any()


def test_a_cleared_number_keeps_off_other_numbers_and_dots_and_takes_its_box():
    ids = np.zeros((60, 60), dtype=np.int32)
    ids[34:36, 28:30] = 1  # a region too small for anything, below region 0's middle
    strokes = np.zeros(ids.shape, dtype=bool)
    strokes[:, 1::2] = True
    strokes[ids == 1] = False
    seen = np.where(strokes, -1, ids)
    free = ~strokes
    detail = np.where(strokes, 0, -1).astype(np.int32)  # right up to the small region, so its dot is in reach
    placed = Label(5, "9", 10, (30, 20, 36, 28))  # a number placed before, beside region 0's middle
    anchors = [(31, 31), (28, 34)]
    room = _LeaderRoom(seen, free, [placed], anchors, SPACING, detail)

    label = room.place(SimpleNamespace(region_id=0, color_index=0, interior_point=anchors[0], interior_radius=1.0))

    assert label.clears
    gap = math.ceil(SPACING.label_gap_px)
    x0, y0, x1, y1 = (int(v) for v in label.box)
    spaced = np.zeros(ids.shape, dtype=bool)
    spaced[y0 - gap : y1 + gap, x0 - gap : x1 + gap] = True
    assert not spaced[_pixels(placed.box)].any()  # clear of the number already there
    ys, xs = np.nonzero(spaced)
    assert (np.hypot(xs - anchors[1][0], ys - anchors[1][1]) > room.dot_reach).all()  # and of the other's dot
    assert room.boxes[_pixels(label.box)].all() and room.spaced[y0 - gap : y1 + gap, x0 - gap : x1 + gap].all()


def test_numbers_see_the_ink_a_region_s_paint_goes_over_as_in_no_region(monkeypatch):
    ids = np.zeros((40, 60), dtype=np.int32)
    ids[:, 30:] = 1
    printed = np.zeros(ids.shape, dtype=bool)
    printed[5:35, 10:12] = True  # a stroke in region 0, which its paint goes over
    seen = {}
    real = render_module.place_labels

    def spy(regions, region_id_map, free, spacing, clearable=None, text=None, **kwargs):
        seen["ids"], seen["clearable"] = region_id_map, clearable
        return real(regions, region_id_map, free, spacing, clearable, text=text, **kwargs)

    monkeypatch.setattr(render_module, "place_labels", spy)
    regions = extract_regions(ids, np.arange(2, dtype=np.int32), printed=printed)
    render_page((60, 40), regions, ids, ink=printed, clearable=printed.copy())

    assert (seen["ids"][printed] == -1).all() and (seen["ids"][~printed] == ids[~printed]).all()
    assert (seen["clearable"][printed] == 0).all() and (seen["clearable"][~printed] == -1).all()


TEXT_SPACING = dataclasses.replace(SPACING, text_gap_px=2.0)


def _away_from(mask: np.ndarray) -> np.ndarray:
    """How far each pixel is from the nearest pixel of ``mask``, between pixel middles."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def test_no_number_goes_on_a_line_of_text_nor_within_its_gap_of_one():
    ids = np.zeros((200, 300), dtype=np.int32)
    ids[40:160, 60:240] = 1
    regions, free = _page(ids)
    text = np.zeros(ids.shape, dtype=bool)
    text[85:115, 90:210] = True  # a line of text across the region's middle, where its number goes
    plain = {label.region_id: label for label in place_labels(regions, ids, free, TEXT_SPACING)}
    assert text[_pixels(plain[1].box)].any()

    labels = place_labels(regions, ids, free, TEXT_SPACING, text=text)

    away = _away_from(text)
    for label in labels:
        rows, columns = _pixels(label.box)
        assert away[rows, columns].min() > TEXT_SPACING.text_gap_px and free[rows, columns].all()
    inner = next(label for label in labels if label.region_id == 1)
    assert inner.leader is None and (ids[_pixels(inner.box)] == 1).all()  # still in its own region
    assert place_labels(regions, ids, free, TEXT_SPACING, text=np.zeros_like(text)) == list(plain.values())


def test_a_region_lying_in_a_line_of_text_gets_its_number_outside_it_with_a_leader_across_the_text():
    ids = np.zeros((200, 300), dtype=np.int32)
    ids[92:108, 135:165] = 1  # room enough for its own number, were it not text
    regions, free = _page(ids)
    text = np.zeros(ids.shape, dtype=bool)
    text[85:115, 90:210] = True

    labels = {label.region_id: label for label in place_labels(regions, ids, free, TEXT_SPACING, text=text)}

    end, anchor = labels[1].leader
    assert text[_pixels_along(anchor, end)].any()  # the leader crosses the text to reach it
    assert _away_from(text)[_pixels(labels[1].box)].min() > TEXT_SPACING.text_gap_px


def test_a_number_on_hatching_clears_nothing_within_its_gap_of_a_line_of_text():
    regions, seen, free, strokes, detail = _hatched_page()
    text = np.zeros(seen.shape, dtype=bool)
    text[18:42, 12:48] = True  # a line of text over region 0's middle, where its number would clear the hatching
    plain = {label.region_id: label for label in place_labels(regions, seen, free, TEXT_SPACING, detail)}
    assert plain[0].clears and text[_pixels(plain[0].box)].any()

    labels = place_labels(regions, seen, free, TEXT_SPACING, detail, text=text)

    away = _away_from(text)
    near_text = away <= TEXT_SPACING.text_gap_px
    assert all(label.clears and not label.cramped for label in labels)
    for label in labels:
        assert away[_pixels(label.box)].min() > TEXT_SPACING.text_gap_px
    assert not (cleared(labels, detail, TEXT_SPACING.label_gap_px) & near_text).any()


def test_a_number_clearing_solid_detail_ink_keeps_its_gap_from_a_line_of_text():
    # Ink with no paper between its strokes leaves free pixels nowhere: the detail ink a number may clear has to keep
    # the gap from text by itself.
    ids = np.zeros((60, 120), dtype=np.int32)
    ids[:, 60:] = 1
    regions, free = _page(ids)
    solid = np.repeat((np.abs(np.arange(120) - 59.5) > 4)[None, :], 60, axis=0)  # all but 4 px each side of the line
    detail = np.where(solid, ids, -1).astype(np.int32)
    seen, free = np.where(solid, -1, ids), free & ~solid
    text = np.zeros(ids.shape, dtype=bool)
    text[18:42, 12:48] = True
    plain = {label.region_id: label for label in place_labels(regions, seen, free, TEXT_SPACING, detail)}
    assert plain[0].clears and text[_pixels(plain[0].box)].any()

    labels = place_labels(regions, seen, free, TEXT_SPACING, detail, text=text)

    away = _away_from(text)
    assert all(label.clears for label in labels)
    for label in labels:
        assert away[_pixels(label.box)].min() > TEXT_SPACING.text_gap_px
    assert not (cleared(labels, detail, TEXT_SPACING.label_gap_px) & (away <= TEXT_SPACING.text_gap_px)).any()


def _first_leader_as_looped(anchor, lefts, tops, box_width, box_height, clear_px, blocked, ids, region_id, region_of,
                            next_door, wx0, wy0):
    """The loop ``_LeaderRoom.place`` tried its leaders in before ``kernels.first_leader`` took it over: the index of
    the box it takes, -1 if none."""
    known_blocked = np.zeros(len(tops), dtype=bool)
    for crossing_others in (False, True):
        for k in range(len(tops)):
            if known_blocked[k] or not (crossing_others or next_door[k]):
                continue
            left, top = int(lefts[k]) + wx0, int(tops[k]) + wy0
            box = (left, top, left + box_width, top + box_height)
            end = _leader_end(anchor, box, clear_px)
            if end is None:
                continue
            rows, columns = _pixels_along(anchor, end)
            rows, columns = rows - wy0, columns - wx0
            if blocked[rows, columns].any():
                known_blocked[k] = True
                continue
            if not crossing_others:
                along = ids[rows, columns]
                if not ((along == region_id) | (along == region_of[k])).all():
                    continue
            return k
    return -1


def test_the_compiled_leader_search_takes_the_box_the_loop_took():
    rng = np.random.default_rng(11)
    taken = 0
    for _ in range(400):
        height, width = (int(v) for v in rng.integers(12, 90, size=2))
        wx0, wy0 = (int(v) for v in rng.integers(0, 3000, size=2))
        cells = rng.integers(0, 5, size=(height // 6 + 1, width // 6 + 1)).astype(np.int32)
        ids = np.ascontiguousarray(np.kron(cells, np.ones((6, 6), dtype=np.int32))[:height, :width])
        blocked = rng.random((height, width)) < rng.choice([0.0, 0.002, 0.02, 0.1])
        box_width, box_height = (int(v) for v in rng.integers(2, 9, size=2))
        ax, ay = int(rng.integers(0, width)), int(rng.integers(0, height))
        lefts = rng.integers(0, width - box_width + 1, size=int(rng.integers(0, 60))).astype(np.int64)
        tops = rng.integers(0, height - box_height + 1, size=lefts.size).astype(np.int64)
        region_of = ids[tops, lefts]
        next_door = rng.random(lefts.size) < 0.6
        region_id = int(ids[ay, ax])
        clear_px = float(rng.uniform(0.3, 4.0))
        anchor = (float(ax + wx0), float(ay + wy0))
        expected = _first_leader_as_looped(
            anchor, lefts, tops, box_width, box_height, clear_px, blocked, ids, region_id, region_of, next_door, wx0, wy0
        )
        found = kernels.first_leader(
            anchor[0], anchor[1], lefts, tops, box_width, box_height, clear_px, blocked, ids, region_id, region_of,
            next_door, wx0, wy0,
        )
        assert found == expected
        taken += found >= 0
    assert 50 < taken < 400  # both outcomes tried


def _walled_square(min_font_size: float, crowded_font_size: float | None):
    """A 14 px square region walled in by a line, no room for a leader anywhere, and the number it gets."""
    ids = np.zeros((80, 80), dtype=np.int32)
    ids[30:44, 30:44] = 1
    free = np.ones((80, 80), dtype=bool)
    free[28:46, 28:46] = False
    free[30:44, 30:44] = True  # the line round the square, 2 px wide
    spacing = dataclasses.replace(
        SPACING, min_font_size=min_font_size, leader_reach_px=1.0, exact=True, crowded_font_size=crowded_font_size
    )
    square = SimpleNamespace(region_id=1, color_index=0, interior_point=(37, 37), interior_radius=7.0)
    return _LeaderRoom(ids, free, [], [square.interior_point], spacing).place(square), free


def test_a_number_with_no_room_goes_smaller_in_its_region_rather_than_across_its_lines():
    # T2c: too large for its region and with no room for a leader, a number laid out for vectors shrinks inside its
    # region, down to the crowded size, before it is written across the lines.
    label, free = _walled_square(24.0, 10.0)
    assert not label.cramped and label.leader is None and 10.0 <= label.font_size < 24.0
    assert free[_pixels(label.box)].all()
    # Without a crowded size, or with none small enough to fit, it is written where the lines run through it.
    for crowded in (None, 22.0):
        label, free = _walled_square(24.0, crowded)
        assert label.cramped and label.font_size == 24.0 and not free[_pixels(label.box)].all()


def test_two_boxes_as_roomy_as_each_other_tie_though_the_distance_transform_differs_in_its_last_bit():
    """A precise distance transform's clearances are square roots worked out to within a float's last bit, which can
    differ from one call to the next on the same room: two boxes as roomy go to the first in reading order every time,
    whichever of them came out a bit larger (a number on Times Square at Medium, 2,400 px, moved a pixel between runs)."""
    clearance = np.zeros((6, 9), np.float32)
    root2 = np.float32(math.sqrt(2))
    clearance[1, 1] = root2
    clearance[4, 6] = np.nextafter(root2, np.float32(np.inf))  # later in reading order, a last bit larger
    assert _roomiest_box(clearance, 1, 1) == (1, 1)
    clearance[1, 1], clearance[4, 6] = clearance[4, 6], root2  # the other way round
    assert _roomiest_box(clearance, 1, 1) == (1, 1)
    clearance[4, 6] = np.float32(math.sqrt(3))  # roomier by a whole step still wins
    assert _roomiest_box(clearance, 1, 1) == (6, 4)
