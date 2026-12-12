import cv2
import numpy as np
import pytest

from tessellatum.app.snapshot import EDITS, EDITS_LABEL, DocumentSettings
from tessellatum.core import pipeline
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core import edits
from tessellatum.core.edits import (
    MERGE,
    NO_REGION,
    NOT_DIVIDED,
    NOT_TOUCHING,
    RECOLOR,
    SAME_REGION,
    SPLIT,
    TOO_SMALL,
    TOO_THIN,
    EditOutcome,
    RegionEdit,
    apply_edits,
    anchor,
    pixel_at,
    point_of,
    split_line,
    touching,
)
from tessellatum.core.measures import sliver_share, unlabeled_regions
from tessellatum.core.pipeline import Handling, generate

RED, GREEN, BLUE = (40, 40, 200), (40, 200, 40), (200, 40, 40)  # BGR


def test_an_edit_is_checked():
    RegionEdit(RECOLOR, ((0.5, 0.5),), (1, 2, 3))
    RegionEdit(MERGE, ((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(ValueError):
        RegionEdit("paint", ((0.5, 0.5),))
    with pytest.raises(ValueError):
        RegionEdit(RECOLOR, ((0.5, 0.5),))  # no color
    with pytest.raises(ValueError):
        RegionEdit(RECOLOR, ((0.5, 0.5),), (256, 0, 0))
    with pytest.raises(ValueError):
        RegionEdit(MERGE, ((0.5, 0.5),))  # one point
    with pytest.raises(ValueError):
        RegionEdit(MERGE, ((0.5, 0.5), (1.5, 0.5)))  # off the picture
    with pytest.raises(ValueError):
        RegionEdit(MERGE, ((0.5, 0.5), (0.2, 0.5)), (1, 2, 3))  # a merge has no color


def test_a_point_is_the_share_of_the_picture_at_a_pixel_s_middle():
    size = (400, 300)
    for pixel in [(0, 0), (399, 299), (123, 45)]:
        assert pixel_at(point_of(pixel, size), size) == pixel
    # The same point finds the same part of the picture at another size.
    assert pixel_at(point_of((123, 45), size), (800, 600)) == (247, 91)


def _three_bands():
    """Three regions side by side, 30 x 10 px: red, green, red; a palette of the three colors."""
    ids = np.zeros((10, 30), dtype=np.int32)
    ids[:, 10:20] = 1
    ids[:, 20:] = 2
    colors = np.array([0, 1, 0], dtype=np.int32)
    palette = np.array([RED, GREEN, BLUE], dtype=np.uint8)
    return ids, colors, palette


def _at(column: int) -> tuple[float, float]:
    return point_of((column, 5), (30, 10))


def test_a_recolor_takes_a_palette_color_and_joins_the_regions_of_that_color_it_touches():
    ids, colors, palette = _three_bands()
    edited = apply_edits([RegionEdit(RECOLOR, (_at(15),), RED[::-1])], ids, colors, palette)
    assert edited.outcomes == (EditOutcome(True),)
    # The green band is red now, and one region with the two red bands beside it: no line divides one color.
    assert len(np.unique(edited.region_id_map)) == 1
    assert edited.region_color[edited.region_id_map[0, 0]] == 0
    assert len(edited.palette_bgr) == 3 and not edited.added
    # What was given is left as it was.
    np.testing.assert_array_equal(ids, _three_bands()[0])
    np.testing.assert_array_equal(colors, _three_bands()[1])


def test_a_recolor_to_a_color_near_one_of_the_palette_s_takes_that_one():
    ids, colors, palette = _three_bands()
    near_blue = (BLUE[2] - 2, BLUE[1] + 1, BLUE[0])  # RGB
    edited = apply_edits([RegionEdit(RECOLOR, (_at(15),), near_blue)], ids, colors, palette, margin_de00=3.0)
    assert edited.region_color[edited.region_id_map[5, 15]] == 2
    # With no margin, it is a color of its own, added to the palette.
    edited = apply_edits([RegionEdit(RECOLOR, (_at(15),), near_blue)], ids, colors, palette, margin_de00=0.0)
    assert edited.outcomes == (EditOutcome(True, new_color=True),)
    assert edited.added == [3]
    assert tuple(edited.palette_bgr[3]) == near_blue[::-1]
    assert edited.region_color[edited.region_id_map[5, 15]] == 3


def test_a_new_color_is_what_new_color_makes_it():
    ids, colors, palette = _three_bands()
    edited = apply_edits([RegionEdit(RECOLOR, (_at(15),), (1, 2, 3))], ids, colors, palette,
                         new_color=lambda rgb: (9, 9, 9))
    assert tuple(edited.palette_bgr[-1]) == (9, 9, 9)
    # Made into a color the palette has, it takes that one.
    edited = apply_edits([RegionEdit(RECOLOR, (_at(15),), (1, 2, 3))], ids, colors, palette,
                         new_color=lambda rgb: BLUE[::-1])
    assert not edited.added and edited.region_color[edited.region_id_map[5, 15]] == 2


def test_a_merge_joins_a_region_to_the_one_beside_it_in_its_color():
    ids, colors, palette = _three_bands()
    edited = apply_edits([RegionEdit(MERGE, (_at(25), _at(15)))], ids, colors, palette)
    assert edited.outcomes == (EditOutcome(True),)
    assert edited.region_id_map[5, 25] == edited.region_id_map[5, 15] == 1
    assert edited.region_id_map[5, 5] == 0  # the other red band, which the green doesn't take
    assert edited.region_color[1] == 1


def test_a_merge_with_itself_or_a_region_it_doesn_t_touch_is_not_made():
    ids, colors, palette = _three_bands()
    edited = apply_edits([RegionEdit(MERGE, (_at(25), _at(22))), RegionEdit(MERGE, (_at(25), _at(5)))],
                         ids, colors, palette)
    assert [o.reason for o in edited.outcomes] == [SAME_REGION, NOT_TOUCHING]
    np.testing.assert_array_equal(edited.region_id_map, ids)


def test_no_merge_crosses_printed_ink_and_no_edit_is_made_where_there_is_no_region():
    ids, colors, palette = _three_bands()
    ids[:, 20] = -1  # a line in no region between the green and the right band
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 9:11] = True  # a line the green and the left band share
    edits = [
        RegionEdit(MERGE, (_at(25), _at(15))),
        RegionEdit(MERGE, (_at(5), _at(15))),
        RegionEdit(RECOLOR, (_at(20),), (0, 0, 0)),
    ]
    edited = apply_edits(edits, ids, colors, palette, printed)
    assert [o.reason for o in edited.outcomes] == [NOT_TOUCHING, NOT_TOUCHING, NO_REGION]
    # A recolor across the line is made, and joins nothing across it.
    edited = apply_edits([RegionEdit(RECOLOR, (_at(15),), RED[::-1])], ids, colors, palette, printed)
    assert edited.outcomes[0].applied
    assert len({edited.region_id_map[5, 5], edited.region_id_map[5, 15], edited.region_id_map[5, 25]}) == 3


def test_edits_are_made_in_order_each_on_the_page_the_ones_before_left():
    ids, colors, palette = _three_bands()
    # The right band joins the green, then the region there (both) is made blue: the left one stays red.
    edits = [RegionEdit(MERGE, (_at(25), _at(15))), RegionEdit(RECOLOR, (_at(25),), BLUE[::-1])]
    edited = apply_edits(edits, ids, colors, palette)
    assert all(o.applied for o in edited.outcomes)
    regions = edited.region_id_map
    assert regions[5, 15] == regions[5, 25] != regions[5, 5]
    assert edited.region_color[regions[5, 25]] == 2 and edited.region_color[regions[5, 5]] == 0
    # The other way round, the merge joins a blue band into the green: the color the merge gives is its target's.
    edited = apply_edits(edits[::-1], ids, colors, palette)
    assert edited.region_color[edited.region_id_map[5, 25]] == 1


# -- On pages ----------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def scene():
    picture = cv2.imread("tests/sample_images/scene.png")
    params = params_for_preset("Medium")
    pipeline.clear_cache()
    page = generate(picture, params, long_edge=600, collect_analysis=True)
    return picture, params, page


def _made(picture, params, *edits, **kwargs):
    return generate(picture, params, collect_analysis=True, handling=Handling(edits=edits), **{"long_edge": 600, **kwargs})


def _middle_of(ids: np.ndarray, region: int) -> tuple[int, int]:
    """A pixel of ``region`` far from its edges."""
    mask = np.pad((ids == region).astype(np.uint8), 1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
    return int(x), int(y)


def _region_and_neighbor(page):
    """A region of the page's and one it touches, in another color, each as the pixel at its middle."""
    ids, colors = page.analysis.region_id_map, page.analysis.region_color
    areas = np.bincount(ids[ids >= 0])
    for region in np.argsort(-areas)[1:]:
        ring = cv2.dilate((ids == region).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        beside = [int(v) for v in np.unique(ids[ring & (ids != region) & (ids >= 0)]) if colors[v] != colors[region]]
        if beside:
            return _middle_of(ids, int(region)), _middle_of(ids, beside[0])
    raise AssertionError("no region with a neighbor")


def test_without_edits_a_page_is_the_same(scene):
    picture, params, page = scene
    again = generate(picture, params, long_edge=600, collect_analysis=True, handling=Handling(edits=()))
    np.testing.assert_array_equal(np.asarray(page.page), np.asarray(again.page))
    assert page.model.edit_outcomes == ()


def test_a_recolor_on_a_page_paints_the_region_in_a_legend_color(scene):
    picture, params, page = scene
    ids = page.analysis.region_id_map
    (x, y), _ = _region_and_neighbor(page)
    size = ids.shape[::-1]
    was = page.analysis.region_color[ids[y, x]]
    to = (was + 1) % page.num_colors_used
    edited = _made(picture, params, RegionEdit(RECOLOR, (point_of((x, y), size),), page.palette_rgb[to]))
    assert edited.model.edit_outcomes == (EditOutcome(True),)
    region = edited.analysis.region_id_map[y, x]
    assert edited.palette_rgb[edited.analysis.region_color[region]] == page.palette_rgb[to]


def test_a_recolor_to_a_new_color_adds_it_to_the_legend_with_a_name(scene):
    picture, params, page = scene
    (x, y), _ = _region_and_neighbor(page)
    point = point_of((x, y), page.analysis.region_id_map.shape[::-1])
    edited = _made(picture, params, RegionEdit(RECOLOR, (point,), (255, 0, 255)))
    assert edited.model.edit_outcomes == (EditOutcome(True, new_color=True),)
    assert (255, 0, 255) in edited.palette_rgb
    index = edited.palette_rgb.index((255, 0, 255))
    assert edited.color_names[index]
    # Its legend number is the region's, on the page.
    region = edited.analysis.region_id_map[y, x]
    assert edited.analysis.region_color[region] == index


def test_a_color_left_with_no_region_leaves_the_legend(scene):
    picture, params, page = scene
    ids, colors = page.analysis.region_id_map, page.analysis.region_color
    # A color of one region only, recolored to another: the legend has one color fewer.
    counts = np.bincount(colors[np.unique(ids[ids >= 0])], minlength=page.num_colors_used)
    lone = [c for c in range(page.num_colors_used) if counts[c] == 1]
    assert lone, "the scene has a color of one region"
    region = int(np.flatnonzero(colors == lone[0])[0])
    x, y = _middle_of(ids, region)
    other = page.palette_rgb[(lone[0] + 1) % page.num_colors_used]
    edited = _made(picture, params, RegionEdit(RECOLOR, (point_of((x, y), ids.shape[::-1]),), other))
    assert edited.num_colors_used == page.num_colors_used - 1
    assert page.palette_rgb[lone[0]] not in edited.palette_rgb


def test_a_merge_on_a_page_leaves_its_rules_no_worse(scene):
    picture, params, page = scene
    ids = page.analysis.region_id_map
    size = ids.shape[::-1]
    here, there = _region_and_neighbor(page)
    edited = _made(picture, params, RegionEdit(MERGE, (point_of(here, size), point_of(there, size))))
    assert edited.model.edit_outcomes == (EditOutcome(True),)
    eids = edited.analysis.region_id_map
    assert eids[here[1], here[0]] == eids[there[1], there[0]]
    assert edited.num_regions < page.num_regions
    width = page.analysis.min_paintable_width_px
    assert sliver_share(eids, width) <= sliver_share(ids, width)
    labeled = lambda p: {label.region_id for label in p.analysis.labels}  # noqa: E731
    assert unlabeled_regions(eids, labeled(edited))["unlabeled_regions"] <= unlabeled_regions(ids, labeled(page))["unlabeled_regions"]


def test_an_export_and_a_vector_page_show_the_edits(scene):
    picture, params, page = scene
    here, _ = _region_and_neighbor(page)
    size = page.analysis.region_id_map.shape[::-1]
    edit = RegionEdit(RECOLOR, (point_of(here, size),), (255, 0, 255))
    for kwargs in ({"long_edge": 1800}, {"vector": True}):
        drawn = _made(picture, params, edit, **kwargs)
        assert (255, 0, 255) in drawn.palette_rgb
        assert drawn.model.edit_outcomes == (EditOutcome(True, new_color=True),)
        model = drawn.model
        w, h = model.region_id_map.shape[::-1]
        x, y = pixel_at(point_of(here, size), (w, h))
        assert model.palette_rgb[model.region_color[model.region_id_map[y, x]]] == (255, 0, 255)


def test_with_mixing_a_new_color_is_one_the_paints_mix_with_its_recipe(scene):
    picture, params, page = scene
    paints = (("Red", (200, 30, 30)), ("Yellow", (240, 220, 30)), ("Blue", (30, 60, 200)), ("White", (250, 250, 250)),
              ("Black", (20, 20, 20)))
    here, _ = _region_and_neighbor(page)
    size = page.analysis.region_id_map.shape[::-1]
    edit = RegionEdit(RECOLOR, (point_of(here, size),), (120, 200, 90))  # a green: blue and yellow
    made = generate(picture, params, long_edge=600, collect_analysis=True,
                    handling=Handling(paints=paints, mix_paints=True, edits=(edit,)))
    outcome = made.model.edit_outcomes[0]
    assert outcome.applied
    region = made.analysis.region_id_map[here[1], here[0]]
    rgb = made.model.palette_rgb[made.analysis.region_color[region]]
    index = made.palette_rgb.index(rgb)
    if outcome.new_color:
        assert made.mixes[index] and any("Yellow" in line for line in made.mixes[index])


def test_on_line_art_no_edit_is_made_on_its_lines_nor_a_merge_across_them():
    picture = np.full((300, 400, 3), 255, np.uint8)
    fills = [(60, 60, 220), (60, 200, 60), (220, 120, 40), (200, 200, 60), (180, 80, 180), (90, 200, 220)]
    for k, (r, c) in enumerate((r, c) for r in range(2) for c in range(3)):
        cv2.rectangle(picture, (c * 133, r * 150), (c * 133 + 133, r * 150 + 150), fills[k], -1)
    for x in (0, 133, 266, 399):
        cv2.line(picture, (x, 0), (x, 299), (0, 0, 0), 2)
    for y in (0, 150, 299):
        cv2.line(picture, (0, y), (399, y), (0, 0, 0), 2)
    params = params_for_preset("Medium")
    size = (400, 300)
    edits = (
        RegionEdit(RECOLOR, (point_of((133, 75), size),), (0, 0, 0)),  # on a line
        RegionEdit(MERGE, (point_of((60, 75), size), point_of((200, 75), size))),  # across one
        RegionEdit(RECOLOR, (point_of((60, 75), size),), (255, 0, 255)),
    )
    page = generate(picture, params, long_edge=400, collect_analysis=True, handling=Handling(edits=edits))
    assert page.analysis.line_art.is_line_art
    assert [o.reason for o in page.model.edit_outcomes] == [NO_REGION, NOT_TOUCHING, None]
    assert (255, 0, 255) in page.palette_rgb


def test_edits_are_named_among_the_changes_and_kept_by_the_document():
    edit = RegionEdit(MERGE, ((0.2, 0.5), (0.8, 0.5)))
    before = DocumentSettings()
    after = before.replace(edits=(edit,))
    assert after.handling().edits == (edit,)
    assert after.changed_entries(before) == (EDITS,)
    assert after.changes_from(before) == (EDITS_LABEL,)
    assert after.change_text(before) == EDITS_LABEL
    assert after.generation_key() != before.generation_key() and after != before
    assert hash(after) == hash(before.replace(edits=(RegionEdit(MERGE, ((0.2, 0.5), (0.8, 0.5))),)))
    with pytest.raises(ValueError):
        DocumentSettings(edits=[edit])


def test_an_edit_reuses_the_regions_kept(scene, monkeypatch):
    picture, params, page = scene
    here, _ = _region_and_neighbor(page)
    size = page.analysis.region_id_map.shape[::-1]
    generate(picture, params, long_edge=600)
    calls = []
    original = pipeline._page_regions
    monkeypatch.setattr(pipeline, "_page_regions", lambda *a, **k: calls.append(1) or original(*a, **k))
    _made(picture, params, RegionEdit(RECOLOR, (point_of(here, size),), (255, 0, 255)))
    assert calls == []


def test_the_regions_a_region_touches_and_the_point_it_is_named_by():
    ids, colors, palette = _three_bands()
    assert touching(ids, 1) == {0: 10, 2: 10}
    printed = np.zeros(ids.shape, dtype=bool)
    printed[:, 19] = True
    assert touching(ids, 1, printed) == {0: 10}
    # Its pixel farthest from its edges: the middle of the band, wherever the page is made.
    x, y = pixel_at(anchor(ids, 1), (30, 10))
    assert ids[y, x] == 1 and 13 <= x <= 16 and 3 <= y <= 6



# -- Split -------------------------------------------------------------------------------------------------------------


def _two_tone_block():
    """One region over a 40 x 20 px block whose picture is red on the left half and blue on the right; a palette of
    red, green and blue."""
    ids = np.zeros((20, 40), dtype=np.int32)
    colors = np.array([1], dtype=np.int32)
    palette = np.array([RED, GREEN, BLUE], dtype=np.uint8)
    picture = np.zeros((20, 40, 3), dtype=np.uint8)
    picture[:, :20] = RED
    picture[:, 20:] = BLUE
    return ids, colors, palette, picture


def _share(x, y, size=(40, 20)):
    return point_of((x, y), size)


def test_a_split_line_runs_pixel_to_pixel_side_by_side():
    line = split_line([(0.0, 0.0), (1.0, 1.0)], (40, 20))
    ys, xs = np.nonzero(line)
    assert line[0, 0] and line[19, 39]
    # Every pixel of the line has another beside it (not only at a corner), but its ends.
    beside = sum(1 for y, x in zip(ys, xs) if any(
        0 <= y + dy < 20 and 0 <= x + dx < 40 and line[y + dy, x + dx] for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0))))
    assert beside == len(ys)


def test_a_split_cuts_a_region_in_two_each_part_colored_from_the_picture():
    ids, colors, palette, picture = _two_tone_block()
    split = RegionEdit(SPLIT, (_share(20, -1 + 1), _share(20, 19)))
    edited = apply_edits([split], ids, colors, palette, picture_bgr=picture, min_area_px=20, min_width_px=4)
    assert edited.outcomes == (EditOutcome(True),)
    left, right = edited.region_id_map[10, 5], edited.region_id_map[10, 35]
    assert left != right
    assert edited.region_color[left] == 0 and edited.region_color[right] == 2  # red, blue
    assert set(np.unique(edited.region_id_map).tolist()) == {left, right}
    # Without the picture, the parts keep the region's color, and stay apart all the same.
    edited = apply_edits([split], ids, colors, palette, min_area_px=20, min_width_px=4)
    a, b = edited.region_id_map[10, 5], edited.region_id_map[10, 35]
    assert a != b and edited.region_color[a] == edited.region_color[b] == 1


def test_a_split_that_would_leave_a_sliver_or_a_speck_is_not_made():
    ids, colors, palette, picture = _two_tone_block()
    near_edge = RegionEdit(SPLIT, (_share(2, 0), _share(2, 19)))  # a part 2 px wide
    small = RegionEdit(SPLIT, (_share(0, 3), _share(3, 3), _share(3, 0)))  # a corner of at most 16 px
    edited = apply_edits([near_edge, small], ids, colors, palette, picture_bgr=picture, min_area_px=20,
                         min_width_px=4)
    assert [o.reason for o in edited.outcomes] == [TOO_THIN, TOO_SMALL]
    np.testing.assert_array_equal(edited.region_id_map, ids)


def test_a_line_that_cuts_nothing_across_is_not_a_split():
    ids, colors, palette, picture = _two_tone_block()
    into = RegionEdit(SPLIT, (_share(20, 0), _share(20, 10)))  # into the region, not across it
    edited = apply_edits([into], ids, colors, palette, picture_bgr=picture, min_area_px=20, min_width_px=4)
    assert edited.outcomes[0].reason == NOT_DIVIDED


def test_a_split_cuts_the_region_most_of_its_line_lies_in():
    ids, colors, palette = _three_bands()  # 30 x 10, bands 10 px wide
    picture = np.zeros((10, 30, 3), dtype=np.uint8)
    picture[:, 10:20] = GREEN
    picture[:5, 10:20] = BLUE  # the green band blue on top
    across = RegionEdit(SPLIT, (point_of((8, 5), (30, 10)), point_of((21, 5), (30, 10))))
    edited = apply_edits([across], ids, colors, palette, picture_bgr=picture, min_area_px=10, min_width_px=2)
    assert edited.outcomes[0].applied
    top, bottom = edited.region_id_map[1, 15], edited.region_id_map[8, 15]
    assert top != bottom and edited.region_color[top] == 2 and edited.region_color[bottom] == 1
    # The bands either side are as they were.
    assert edited.region_id_map[5, 2] == 0 and edited.region_id_map[5, 27] == 2


def test_a_part_joins_a_neighbor_of_its_color_but_never_its_other_part():
    ids, colors, palette = _three_bands()
    picture = np.zeros((10, 30, 3), dtype=np.uint8)
    picture[:, :15] = RED  # the green band's left half looks red, as the red band beside it
    picture[:, 15:] = GREEN
    down = RegionEdit(SPLIT, (point_of((15, 0), (30, 10)), point_of((15, 9), (30, 10))))
    edited = apply_edits([down], ids, colors, palette, picture_bgr=picture, min_area_px=10, min_width_px=2)
    regions = edited.region_id_map
    assert regions[5, 12] == regions[5, 3]  # the red half joined the red band
    assert regions[5, 17] != regions[5, 12] and edited.region_color[regions[5, 17]] == 1


def test_a_split_on_a_page_gives_two_paintable_regions_and_is_made_again(scene):
    picture, params, page = scene
    ids = page.analysis.region_id_map
    areas = np.bincount(ids[ids >= 0])
    region = int(np.argmax(areas))
    ys, xs = np.nonzero(ids == region)
    # A vertical line through the region's middle, from its top to its bottom.
    x = int(np.median(xs))
    column = ys[xs == x]
    size = ids.shape[::-1]
    line = (point_of((x, int(column.min()) - 2), size), point_of((x, int(column.max()) + 2), size))
    edited = _made(picture, params, RegionEdit(SPLIT, line))
    assert edited.model.edit_outcomes[0].applied, edited.model.edit_outcomes
    assert edited.num_regions > page.num_regions
    width = page.analysis.min_paintable_width_px
    assert sliver_share(edited.analysis.region_id_map, width) <= sliver_share(ids, width) + 0.002
    # At print size, the same line cuts the same region.
    big = _made(picture, params, RegionEdit(SPLIT, line), long_edge=1800)
    assert big.model.edit_outcomes[0].applied


def test_the_boxes_kept_through_joins_and_a_split_are_those_found_afresh():
    # Replay keeps a box round every region, found once, so that no edit scans the whole page: after every join and
    # split they are exactly the boxes the map has.
    rng = np.random.default_rng(3)
    ids = np.kron(np.arange(36, dtype=np.int32).reshape(6, 6), np.ones((8, 8), dtype=np.int32))
    ids[20, :] = -1  # a printed line, in no region
    colors = rng.integers(0, 3, 36).astype(np.int32)
    boxes = edits._Boxes(ids)
    assert boxes._boxes == edits._Boxes(ids)._boxes and boxes.next_id() == 36
    for region in range(36):
        edits._join_same_color(ids, boxes, colors, region, None)
        assert boxes._boxes == edits._Boxes(ids)._boxes
    largest = int(np.argmax(np.bincount(ids[ids >= 0])))
    rows, cols = boxes.box(largest)
    middle = (rows.start + rows.stop) // 2
    line = (point_of((cols.start - 1, middle), (48, 48)), point_of((cols.stop, middle), (48, 48)))
    split = edits._split(ids, boxes, line, 1, 1.0)
    assert not isinstance(split, str), split
    assert boxes._boxes == edits._Boxes(ids)._boxes
    assert split[1][1:] == list(range(boxes.next_id() - len(split[1]) + 1, boxes.next_id()))  # new ids after all


def test_each_edit_made_has_its_footprint_the_pixels_it_changed_when_made():
    ids, colors, palette = _three_bands()
    band = np.zeros((10, 30), dtype=bool)
    band[:, 10:20] = True
    edited = apply_edits([
        RegionEdit(RECOLOR, (_at(15),), RED[::-1]),  # the green band, which then joins the red bands beside it
        RegionEdit(MERGE, (_at(5), _at(5))),  # one region already: not made
        RegionEdit(SPLIT, ((point_of((0, 2), (30, 10))), point_of((29, 2), (30, 10)))),  # across the joined region
    ], ids, colors, palette)
    assert [o.applied for o in edited.outcomes] == [True, False, True]
    recolor, merge, split = edited.footprints
    assert merge is None
    # The recolor's is the green band alone, not the red bands it joined.
    whole = np.zeros((10, 30), dtype=bool)
    recolor.paint(whole)
    np.testing.assert_array_equal(whole, band)
    assert recolor.touches(band) and not recolor.touches(~band)
    # The split's is the region it cut, all of its parts: the whole page by then.
    whole[:] = False
    split.paint(whole)
    assert whole.all()
    # A merge's is the region joined to the other.
    edited = apply_edits([RegionEdit(MERGE, (_at(15), _at(5)))], ids, colors, palette)
    whole[:] = False
    edited.footprints[0].paint(whole)
    np.testing.assert_array_equal(whole, band)
    assert apply_edits([], ids, colors, palette).footprints == ()


@pytest.mark.parametrize("name", ["scene.png", "m-cartoon-bold-lines-girl.png",
                                  "l-painting-face-girl-with-a-pearl-earring.jpg"])
def test_a_split_s_preview_is_the_split_replay_makes(name):
    picture = cv2.imread(f"tests/sample_images/{name}")
    page = generate(picture, params_for_preset("Medium"), long_edge=600, collect_analysis=True)
    model = page.model
    ids = model.region_id_map
    h, w = ids.shape
    min_area_px, min_width_px = pipeline.paintable_limits(model)
    boxes = edits.region_boxes(ids)
    areas = np.bincount(ids[ids >= 0])
    lines = []
    for region in np.argsort(-areas)[:4].tolist():  # across the largest regions, each way, and a sliver off an edge
        x, y = _middle_of(ids, region)
        lines += [((x - 400, y), (x + 400, y)), ((x, y - 400), (x, y + 400)), ((x - 400, y - 2), (x + 400, y - 2))]
    seen = set()
    for (x0, y0), (x1, y1) in lines:
        points = (point_of((min(max(x0, 0), w - 1), min(max(y0, 0), h - 1)), (w, h)),
                  point_of((min(max(x1, 0), w - 1), min(max(y1, 0), h - 1)), (w, h)))
        preview = edits.split_preview(ids, points, min_area_px, min_width_px, boxes)
        edited = apply_edits([RegionEdit(SPLIT, points)], ids, model.region_color, model.palette_bgr,
                             min_area_px=min_area_px, min_width_px=min_width_px)
        outcome, = edited.outcomes
        if preview.region is None:
            assert not outcome.applied and outcome.reason == preview.reason
            seen.add(preview.reason)
            continue
        assert outcome.applied
        seen.add("made")
        # The parts cover what the split changed, its footprint, and no more; and there are two or more.
        whole = np.zeros((h, w), dtype=bool)
        edited.footprints[0].paint(whole)
        shown = np.zeros((h, w), dtype=bool)
        ph, pw = preview.parts.shape
        shown[preview.top: preview.top + ph, preview.left: preview.left + pw] = preview.parts > 0
        np.testing.assert_array_equal(shown, whole)
        assert preview.parts.max() >= 2
    assert "made" in seen
    # The map and the boxes given are left as they were.
    np.testing.assert_array_equal(ids, model.region_id_map)
    assert boxes.box(int(np.argmax(areas))) == edits._Boxes(ids).box(int(np.argmax(areas)))
    assert edits.split_preview(ids, points[:1]).reason == NOT_DIVIDED


# -- A legend color changed or merged on every region that has it (palette-tools T4, feature-research C25) ---------
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from tessellatum.core.edits import CHANGE_COLOR, MERGE_COLORS, SAME_COLOR  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import bench_metrics as bm  # noqa: E402


def _four_bands():
    """Four regions side by side, 40 x 10 px: red, green, red, blue; a palette of the three colors."""
    ids = np.repeat(np.arange(4, dtype=np.int32), 10)[None].repeat(10, axis=0)
    colors = np.array([0, 1, 0, 2], dtype=np.int32)
    palette = np.array([RED, GREEN, BLUE], dtype=np.uint8)
    return ids, colors, palette


def _at4(column: int) -> tuple[float, float]:
    return point_of((column, 5), (40, 10))


def test_a_color_edit_is_checked():
    RegionEdit(CHANGE_COLOR, ((0.5, 0.5),), (1, 2, 3))
    RegionEdit(MERGE_COLORS, ((0.1, 0.5), (0.9, 0.5)))
    with pytest.raises(ValueError):
        RegionEdit(CHANGE_COLOR, ((0.5, 0.5),))  # no color
    with pytest.raises(ValueError):
        RegionEdit(MERGE_COLORS, ((0.5, 0.5),), (1, 2, 3))


def test_a_changed_color_is_another_on_every_region_of_it_its_number_kept():
    ids, colors, palette = _four_bands()
    edited = apply_edits([RegionEdit(CHANGE_COLOR, (_at4(25),), (250, 0, 250))], ids, colors, palette,
                         margin_de00=4.0)
    assert edited.outcomes == (EditOutcome(True),) and edited.changed == [0] and not edited.added
    assert tuple(edited.palette_bgr[0]) == (250, 0, 250) and tuple(edited.palette_bgr[1]) == GREEN
    np.testing.assert_array_equal(edited.region_id_map, ids)  # no region moved
    np.testing.assert_array_equal(edited.region_color, colors)
    # Its footprint: both red bands.
    assert edited.footprints[0].touches(np.pad(np.ones((10, 1), bool), ((0, 0), (5, 34))))
    assert edited.footprints[0].touches(np.pad(np.ones((10, 1), bool), ((0, 0), (25, 14))))
    assert not edited.footprints[0].touches(np.pad(np.ones((10, 1), bool), ((0, 0), (15, 24))))


def test_a_color_changed_within_the_margin_of_another_merges_into_it():
    ids, colors, palette = _four_bands()
    near_green = (GREEN[2] + 2, GREEN[1] - 1, GREEN[0])  # RGB
    edited = apply_edits([RegionEdit(CHANGE_COLOR, (_at4(5),), near_green)], ids, colors, palette, margin_de00=4.0)
    assert edited.outcomes == (EditOutcome(True, merged=True),) and not edited.changed
    assert len(np.unique(edited.region_id_map[:, :30])) == 1  # red, green, red: one green region now
    assert edited.region_color[edited.region_id_map[5, 5]] == 1
    assert bm.same_color_boundary_share(edited.region_id_map, edited.region_color) in (0.0, None)


def test_a_merged_color_joins_another_on_every_region_and_none_is_divided():
    ids, colors, palette = _four_bands()
    edited = apply_edits([RegionEdit(MERGE_COLORS, (_at4(5), _at4(35)))], ids, colors, palette)
    assert edited.outcomes == (EditOutcome(True),)
    assert set(edited.region_color[np.unique(edited.region_id_map)].tolist()) == {1, 2}  # red is gone
    assert edited.region_id_map[5, 35] == edited.region_id_map[5, 25]  # the red beside the blue joined it
    assert bm.same_color_boundary_share(edited.region_id_map, edited.region_color) in (0.0, None)
    # Two points of one color: nothing to merge.
    edited = apply_edits([RegionEdit(MERGE_COLORS, (_at4(5), _at4(25)))], ids, colors, palette)
    assert edited.outcomes == (EditOutcome(False, SAME_COLOR),)


def test_a_changed_color_is_what_new_color_makes_it():
    ids, colors, palette = _four_bands()
    edited = apply_edits([RegionEdit(CHANGE_COLOR, (_at4(15),), (1, 2, 3))], ids, colors, palette,
                         new_color=lambda rgb: (9, 99, 199))
    assert tuple(edited.palette_bgr[1]) == (199, 99, 9)


def _largest_of(page, color: int) -> tuple[int, int]:
    ids, colors = page.analysis.region_id_map, page.analysis.region_color
    sizes = np.bincount(ids[ids >= 0])
    regions = [r for r in np.flatnonzero(sizes) if colors[r] == color]
    return _middle_of(ids, max(regions, key=lambda r: sizes[r]))


def test_a_changed_color_on_a_page_keeps_its_regions_and_its_colors_apart(scene):
    picture, params, page = scene
    size = page.analysis.region_id_map.shape[::-1]
    color = 0
    point = point_of(_largest_of(page, color), size)
    edited = _made(picture, params, RegionEdit(CHANGE_COLOR, (point,), (255, 0, 255)))
    assert edited.model.edit_outcomes == (EditOutcome(True),)
    assert (255, 0, 255) in edited.palette_rgb and page.palette_rgb[color] not in edited.palette_rgb
    assert edited.num_colors_used == page.num_colors_used
    np.testing.assert_array_equal(edited.analysis.region_id_map, page.analysis.region_id_map)  # no region moved
    found = bm.palette_separation(np.asarray(edited.palette_rgb, np.uint8)[:, ::-1])["palette_min_de00"]
    assert found >= min(params.palette_margin_de00, bm.palette_separation(
        np.asarray(page.palette_rgb, np.uint8)[:, ::-1])["palette_min_de00"]) - 0.1
    assert bm.same_color_boundary_share(edited.analysis.region_id_map, edited.analysis.region_color) in (0.0, None)


def test_a_merged_color_on_a_page_leaves_the_legend_a_color_shorter(scene):
    picture, params, page = scene
    size = page.analysis.region_id_map.shape[::-1]
    a, b = point_of(_largest_of(page, 1), size), point_of(_largest_of(page, 2), size)
    edited = _made(picture, params, RegionEdit(MERGE_COLORS, (a, b)))
    assert edited.model.edit_outcomes == (EditOutcome(True),)
    assert edited.num_colors_used == page.num_colors_used - 1 and page.palette_rgb[1] not in edited.palette_rgb
    assert bm.same_color_boundary_share(edited.analysis.region_id_map, edited.analysis.region_color) in (0.0, None)


def test_with_mixing_a_color_changed_to_a_mix_keeps_the_legend_s_order(scene):
    picture, params, page = scene
    paints = (("Red", (200, 30, 30)), ("Yellow", (240, 220, 30)), ("Blue", (30, 60, 200)), ("White", (250, 250, 250)),
              ("Black", (20, 20, 20)))
    plain = generate(picture, params, long_edge=600, collect_analysis=True,
                     handling=Handling(paints=paints, mix_paints=True))
    size = plain.analysis.region_id_map.shape[::-1]
    paint = next(i for i, lines in enumerate(plain.mixes) if lines is None)  # a paint's color...
    edit = RegionEdit(CHANGE_COLOR, (point_of(_largest_of(plain, paint), size),), (120, 200, 90))  # ...made a green
    made = generate(picture, params, long_edge=600, collect_analysis=True,
                    handling=Handling(paints=paints, mix_paints=True, edits=(edit,)))
    assert made.model.edit_outcomes[0].applied
    first_mix = next(i for i, lines in enumerate(made.mixes) if lines is not None)
    assert all(lines is not None for lines in made.mixes[first_mix:])  # mixed colors after the paints, as legends are
