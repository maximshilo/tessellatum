import cv2
import numpy as np
import pytest

from tessellatum.app.snapshot import STROKES, STROKES_LABEL, DocumentSettings
from tessellatum.core import faces, pipeline, subject
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.pipeline import Handling, generate
from tessellatum.core.regions import WEIGHT_UNIT
from tessellatum.core.strokes import (
    ERASE,
    LEAST_SMOOTHING,
    LEAST_STEPS,
    MAX_STRENGTH,
    MORE,
    MOST_SMOOTHING,
    MOST_DETAIL,
    MOST_STEPS,
    SIMPLER,
    DetailStroke,
    footprint,
    levels_with_strokes,
    reach_quarters,
    smoothing_with_strokes,
    stroke_mask,
    weights_with_strokes,
)


def test_a_stroke_is_checked():
    for kind, radius, points in (
        ("blur", 0.1, ((0.5, 0.5),)),
        (MORE, 0.0, ((0.5, 0.5),)),
        (MORE, 0.6, ((0.5, 0.5),)),
        (MORE, 0.1, ()),
        (MORE, 0.1, ((1.2, 0.5),)),
        (MORE, 0.1, ((float("nan"), 0.5),)),
    ):
        with pytest.raises(ValueError):
            DetailStroke(kind, radius, points)
    stroke = DetailStroke(SIMPLER, 0.05, ((0, 1), (0.5, 0.25)))
    assert stroke.points == ((0.0, 1.0), (0.5, 0.25)) and hash(stroke) == hash(DetailStroke(SIMPLER, 0.05, stroke.points))
    assert DetailStroke(ERASE, 0.05, ((0.5, 0.5),)).kind == ERASE


def test_a_dab_covers_a_disk_its_radius_a_share_of_the_long_edge():
    covered = stroke_mask([DetailStroke(MORE, 0.1, ((0.5, 0.5),))], (200, 100))
    assert abs(covered.sum() - np.pi * 20 ** 2) < 0.05 * np.pi * 20 ** 2  # 10% of 200 px: 20 px
    ys, xs = np.nonzero(covered)
    assert abs(xs.mean() - 99.5) < 0.5 and abs(ys.mean() - 49.5) < 0.5


def test_a_stroke_sweeps_the_brush_between_its_points_and_its_box_holds_it():
    line = DetailStroke(MORE, 0.05, ((0.1, 0.5), (0.9, 0.5)))
    covered = stroke_mask([line], (100, 100))
    assert covered[50, 12:88].all() and not covered[10, 50]
    rows, cols, mask = footprint(line, (100, 100))
    whole = np.zeros((100, 100), dtype=bool)
    whole[rows, cols] = mask
    np.testing.assert_array_equal(whole, covered)
    # At the picture's edge the box stops at it.
    rows, cols, _mask = footprint(DetailStroke(MORE, 0.2, ((0.0, 1.0),)), (100, 100))
    assert rows.start >= 0 and cols.start == 0 and rows.stop == 100


def test_the_same_strokes_cover_the_same_part_of_the_picture_at_any_size():
    strokes = [
        DetailStroke(MORE, 0.04, ((0.1, 0.2), (0.3, 0.6), (0.7, 0.5))),
        DetailStroke(SIMPLER, 0.08, ((0.8, 0.8), (0.9, 0.3))),
        DetailStroke(MORE, 0.02, ((0.5, 0.1),)),
    ]
    # A preview's size, and an export's at two and a half and seven times it: 99% of either's pixels are both's.
    small = stroke_mask(strokes, (1100, 733))
    for size in ((2750, 1832), (7810, 5204)):
        large = stroke_mask(strokes, size).astype(np.float32)
        b = cv2.resize(large, (1100, 733), interpolation=cv2.INTER_AREA) >= 0.5
        assert (small & b).sum() / (small | b).sum() >= 0.99


def _dabs(kind: str, times: int) -> list[DetailStroke]:
    return [DetailStroke(kind, 0.5, ((0.5, 0.5),))] * times  # over all but the corners of a 40 x 40 page


def test_strokes_add_up_a_step_each_within_the_range():
    base = np.zeros((40, 40), dtype=np.int8)
    middle = (20, 20)
    for times in range(1, 10):
        assert levels_with_strokes(_dabs(MORE, times), base)[middle] == min(times, MOST_STEPS)
        assert levels_with_strokes(_dabs(SIMPLER, times), base)[middle] == max(-times, LEAST_STEPS)
    # Ten strokes stop at the top; one the other way moves a step back at once.
    assert levels_with_strokes(_dabs(MORE, 10) + _dabs(SIMPLER, 1), base)[middle] == MOST_STEPS - 1
    assert levels_with_strokes(_dabs(SIMPLER, 10) + _dabs(MORE, 1), base)[middle] == LEAST_STEPS + 1
    # Away from the dab nothing moves.
    assert levels_with_strokes(_dabs(MORE, 3), base)[0, 0] == 0


def test_the_eraser_puts_back_the_level_the_app_chose():
    base = np.zeros((40, 40), dtype=np.int8)
    base[:, 20:] = 2  # the subject found
    stroked = levels_with_strokes(_dabs(MORE, 3) + _dabs(SIMPLER, 1), base)
    assert stroked[20, 10] == 2 and stroked[20, 30] == 3  # the subject's stopped at the top, then a step down
    np.testing.assert_array_equal(levels_with_strokes(_dabs(MORE, 3) + _dabs(ERASE, 1), base), base)
    # A stroke after the eraser starts again from what the app chose.
    assert levels_with_strokes(_dabs(SIMPLER, 3) + _dabs(ERASE, 1) + _dabs(MORE, 1), base)[20, 30] == 3


def test_a_stroke_counts_once_where_it_crosses_itself():
    there_and_back = DetailStroke(MORE, 0.1, ((0.2, 0.5), (0.8, 0.5), (0.2, 0.5), (0.5, 0.5)))
    levels = levels_with_strokes([there_and_back], np.zeros((40, 40), dtype=np.int8))
    assert set(np.unique(levels)) == {0, 1}


def test_the_weights_double_and_halve_within_the_range():
    unit = WEIGHT_UNIT
    base = np.full((40, 40), unit, dtype=np.uint8)
    base[:, 20:] = 4 * unit  # the subject, at the presets' detail
    more = weights_with_strokes(_dabs(MORE, 10), base, unit)
    assert more[20, 10] == more[20, 30] == unit * MOST_DETAIL
    simpler = weights_with_strokes(_dabs(SIMPLER, 10), base, unit)
    assert simpler[20, 10] == simpler[20, 30] == 1
    once = weights_with_strokes(_dabs(MORE, 1) + _dabs(SIMPLER, 1) + _dabs(SIMPLER, 1), base, unit)
    assert once[20, 10] == unit // 2 and once[20, 30] == 2 * unit
    # A weight off the steps (a face and subject detail of 3) keeps to the range too.
    odd = np.full((40, 40), 3 * unit, dtype=np.uint8)
    assert weights_with_strokes(_dabs(MORE, 2), odd, unit)[20, 20] == 12 * unit
    assert weights_with_strokes(_dabs(MORE, 3), odd, unit)[20, 20] == unit * MOST_DETAIL
    assert weights_with_strokes(_dabs(SIMPLER, 9), odd, unit)[20, 20] == 1


def test_a_stroke_s_strengths_say_how_many_steps_it_moves_the_detail_and_the_smoothing():
    with pytest.raises(ValueError):
        DetailStroke(MORE, 0.1, ((0.5, 0.5),), regions=MAX_STRENGTH + 1)
    with pytest.raises(ValueError):
        DetailStroke(MORE, 0.1, ((0.5, 0.5),), smoothing=-1)
    with pytest.raises(ValueError):
        DetailStroke(MORE, 0.1, ((0.5, 0.5),), regions=1.0)
    base = np.zeros((40, 40), dtype=np.int8)

    def dab(kind, regions, smoothing):
        return DetailStroke(kind, 0.5, ((0.5, 0.5),), regions, smoothing)

    middle = (20, 20)
    assert levels_with_strokes([dab(MORE, 3, 0)], base)[middle] == 3
    assert levels_with_strokes([dab(SIMPLER, 2, 3)], base)[middle] == -2
    assert levels_with_strokes([dab(MORE, 0, 3)], base)[middle] == 0  # the smoothing alone
    assert smoothing_with_strokes([dab(MORE, 3, 0)], (40, 40)) is None  # the regions alone
    assert smoothing_with_strokes([dab(MORE, 1, 3)], (40, 40))[middle] == -3
    assert smoothing_with_strokes([dab(SIMPLER, 0, 1)], (40, 40))[middle] == 1
    # Each within its range, and the eraser back to the page's own.
    assert smoothing_with_strokes([dab(MORE, 1, 3)] * 2, (40, 40))[middle] == LEAST_SMOOTHING
    assert smoothing_with_strokes([dab(SIMPLER, 1, 3)], (40, 40))[middle] == MOST_SMOOTHING
    assert smoothing_with_strokes([dab(SIMPLER, 1, 3), dab(ERASE, 1, 1)], (40, 40)) is None
    assert levels_with_strokes([dab(MORE, 3, 1)] * 2, base)[middle] == MOST_STEPS
    weights = weights_with_strokes([dab(MORE, 2, 0)], np.full((40, 40), WEIGHT_UNIT, dtype=np.uint8), WEIGHT_UNIT)
    assert weights[middle] == 4 * WEIGHT_UNIT


def test_the_vote_reaches_less_far_or_further_with_each_step_of_smoothing():
    levels = np.arange(LEAST_SMOOTHING, MOST_SMOOTHING + 1, dtype=np.int8).reshape(1, -1)
    np.testing.assert_array_equal(reach_quarters(levels), [[0, 1, 2, 3, 4, 6, 8]])
    params = params_for_preset("Medium")
    found = np.zeros((40, 80), dtype=bool)
    found[:, 40:] = True

    def eased(*strokes):
        return pipeline._detail_levels(found, Handling(strokes=strokes), params, (80, 40)).easing

    def dab(kind, x, regions=1, smoothing=1):
        return DetailStroke(kind, 0.05, ((x, 0.5),), regions, smoothing)

    left, right = (20, 20), (20, 60)
    assert eased() is None and eased(dab(MORE, 0.25, smoothing=0)) is None
    for times, quarters in ((1, 3), (2, 2), (4, 0), (6, 0)):
        assert eased(*[dab(MORE, 0.25)] * times)[left] == quarters
    # The same over the subject the app found: the smoothing doesn't follow the detail.
    assert eased(dab(MORE, 0.75))[right] == 3 and eased(dab(MORE, 0.25))[right] == 4
    assert eased(dab(SIMPLER, 0.25, regions=0))[left] == 6
    assert eased(dab(SIMPLER, 0.25, regions=0, smoothing=3))[left] == 8


def _patchwork() -> np.ndarray:
    """Patches of six colors, 300 x 400, in 4 px cells: runs of them make regions of many sizes, most below the
    smallest region on a page this size and many above a quarter of it."""
    rng = np.random.default_rng(3)
    colors = np.array([(40, 40, 200), (40, 200, 40), (200, 40, 40), (40, 200, 200), (200, 200, 40), (230, 230, 230)])
    cells = rng.integers(0, len(colors), size=(75, 100))
    return np.ascontiguousarray(colors[np.kron(cells, np.ones((4, 4), dtype=int))].astype(np.uint8))


def _regions_in(page, area: np.ndarray) -> int:
    ids = page.region_id_map
    return len(np.unique(ids[area & (ids >= 0)]))


def _made(picture, *strokes):
    pipeline.clear_cache()
    params = params_for_preset("Beginner")
    page = generate(picture, params, long_edge=400, collect_analysis=True, handling=Handling(strokes=strokes))
    pipeline.clear_cache()
    return page


def test_more_strokes_give_more_detail_each_and_simpler_ones_less(monkeypatch):
    monkeypatch.setattr(faces, "find_faces", lambda picture: [])
    monkeypatch.setattr(subject, "find_subject", lambda picture: np.zeros((40, 40), np.float32))
    picture = _patchwork()
    left = DetailStroke(MORE, 0.15, ((0.25, 0.5),))
    right = DetailStroke(SIMPLER, 0.15, ((0.75, 0.5),))
    plain = _made(picture).analysis
    once = _made(picture, left, right).analysis
    twice = _made(picture, left, right, left, right).analysis
    on_left, on_right = stroke_mask([left], (400, 300)), stroke_mask([right], (400, 300))
    assert _regions_in(plain, on_left) < _regions_in(once, on_left) < _regions_in(twice, on_left)
    assert _regions_in(plain, on_right) > _regions_in(once, on_right) > _regions_in(twice, on_right)
    assert once.detail[on_left].all() and not once.detail[on_right].any()
    # Away from both strokes, by more than a region's reach, the page is the same.
    away = np.zeros((300, 400), dtype=bool)
    away[:40, 180:220] = True
    np.testing.assert_array_equal(plain.region_color[plain.region_id_map][away], once.region_color[once.region_id_map][away])


def test_the_eraser_gives_back_the_page_without_strokes(monkeypatch):
    monkeypatch.setattr(faces, "find_faces", lambda picture: [])
    monkeypatch.setattr(subject, "find_subject", lambda picture: np.zeros((40, 40), np.float32))
    picture = _patchwork()
    more = DetailStroke(MORE, 0.15, ((0.4, 0.5),))
    erase = DetailStroke(ERASE, 0.5, ((0.5, 0.5),))
    plain, erased = _made(picture), _made(picture, more, more, erase)
    np.testing.assert_array_equal(plain.analysis.region_id_map, erased.analysis.region_id_map)
    assert erased.model.detail_areas is None


def _found_middle(monkeypatch):
    middle = np.zeros((40, 40), np.float32)
    middle[8:32, 8:32] = 1.0
    monkeypatch.setattr(faces, "find_faces", lambda picture: [])
    monkeypatch.setattr(subject, "find_subject", lambda picture: middle)


def test_strokes_over_the_subject_move_it_from_the_detail_it_was_found_with(monkeypatch):
    _found_middle(monkeypatch)
    picture = _patchwork()
    simpler = DetailStroke(SIMPLER, 0.12, ((0.5, 0.5),))
    more = DetailStroke(MORE, 0.12, ((0.5, 0.5),))
    found, finer = _made(picture).analysis, _made(picture, more).analysis
    less = _made(picture, simpler, simpler, simpler).analysis  # from 4 times the detail to half
    area = stroke_mask([simpler], (400, 300))
    assert found.detail[area].all() and not less.detail[area].any() and finer.detail[area].all()
    assert _regions_in(less, area) < _regions_in(found, area) <= _regions_in(finer, area)


def test_the_detail_areas_are_each_part_s_level(monkeypatch):
    _found_middle(monkeypatch)
    picture = _patchwork()
    more = DetailStroke(MORE, 0.05, ((0.5, 0.5),))
    simpler = DetailStroke(SIMPLER, 0.05, ((0.1, 0.1),))
    page = _made(picture, more, simpler)
    areas, base = page.model.detail_areas, page.model.detail_base
    assert areas.dtype == np.int8 and areas.shape == (300, 400)
    assert areas[150, 200] == 3 and areas[30, 40] == -1 and areas[150, 120] == 2 and areas[290, 390] == 0
    assert base[150, 200] == 2 and base[30, 40] == 0
    np.testing.assert_array_equal(levels_with_strokes((more, simpler), base), areas)
    assert _made(picture).model.detail_areas[150, 200] == 2


def test_strokes_are_named_among_the_changes_and_kept_by_the_document():
    stroke = DetailStroke(MORE, 0.05, ((0.5, 0.5),))
    before = DocumentSettings()
    after = before.replace(strokes=(stroke,))
    assert after.handling().strokes == (stroke,)
    assert after.changed_entries(before) == (STROKES,)
    assert after.changes_from(before) == (STROKES_LABEL,)
    assert after.change_text(before) == STROKES_LABEL
    assert after.generation_key() != before.generation_key() and after != before
    assert hash(after) == hash(before.replace(strokes=(DetailStroke(MORE, 0.05, ((0.5, 0.5),)),)))
    with pytest.raises(ValueError):
        DocumentSettings(strokes=[stroke])


def test_a_changed_detail_weight_under_strong_strokes_makes_the_page_as_a_fresh_start_would():
    # Strong strokes clip at the top and bottom of the range, so where a "more" and a "simpler" stroke overlap, the detail
    # left depends on where it started: the difficulty's detail weight. Its palette was once kept without it.
    from dataclasses import replace
    from pathlib import Path

    image = pipeline.load_image_bgr(Path(__file__).parent / "sample_images" / "l-photo-portrait-nicole-mann.jpg")
    more = DetailStroke(MORE, 0.35, ((0.5, 0.5),), regions=3)
    simpler = DetailStroke(SIMPLER, 0.35, ((0.5, 0.5),), regions=3)
    handling = Handling(strokes=(more, simpler))
    light, heavy = (replace(params_for_preset("Medium"), detail_weight=weight) for weight in (1, 4))
    pipeline.clear_cache()
    before = generate(image, light, 600, handling=handling, collect_analysis=True)
    warm = generate(image, heavy, 600, handling=handling, collect_analysis=True)
    pipeline.clear_cache()
    fresh = generate(image, heavy, 600, handling=handling, collect_analysis=True)
    assert before.palette_rgb != fresh.palette_rgb  # the weight moves the detail kept, and its palette with it
    assert warm.palette_rgb == fresh.palette_rgb
    assert np.array_equal(warm.analysis.region_id_map, fresh.analysis.region_id_map)
    assert np.array_equal(np.asarray(warm.page), np.asarray(fresh.page))
