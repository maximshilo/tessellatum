import cv2
import numpy as np
import pytest

from tessellatum.app.snapshot import STROKES, STROKES_LABEL, DocumentSettings
from tessellatum.core import faces, pipeline, subject
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.pipeline import Handling, generate
from tessellatum.core.strokes import MORE, SIMPLER, DetailStroke, stroke_kinds, stroke_masks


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


def test_a_dab_covers_a_disk_its_radius_a_share_of_the_long_edge():
    kinds = stroke_kinds([DetailStroke(MORE, 0.1, ((0.5, 0.5),))], (200, 100))
    covered = kinds == 1
    assert abs(covered.sum() - np.pi * 20 ** 2) < 0.05 * np.pi * 20 ** 2  # 10% of 200 px: 20 px
    ys, xs = np.nonzero(covered)
    assert abs(xs.mean() - 99.5) < 0.5 and abs(ys.mean() - 49.5) < 0.5


def test_a_stroke_sweeps_the_brush_between_its_points_and_a_later_one_paints_over_it():
    more = DetailStroke(MORE, 0.05, ((0.1, 0.5), (0.9, 0.5)))
    simpler = DetailStroke(SIMPLER, 0.1, ((0.5, 0.5),))
    kinds = stroke_kinds([more, simpler], (100, 100))
    assert (kinds[50, 12:38] == 1).all() and (kinds[50, 62:88] == 1).all()  # the line, either side of the dab
    assert kinds[50, 50] == 2 and kinds[10, 50] == 0
    assert stroke_kinds([simpler, more], (100, 100))[50, 50] == 1
    more_mask, simpler_mask = stroke_masks([more, simpler], (100, 100))
    assert more_mask[50, 20] and not more_mask[50, 50] and simpler_mask[50, 50]
    assert stroke_masks([], (100, 100)) == (None, None)
    assert stroke_masks([more], (100, 100))[1] is None


def test_the_same_strokes_cover_the_same_part_of_the_picture_at_any_size():
    strokes = [
        DetailStroke(MORE, 0.04, ((0.1, 0.2), (0.3, 0.6), (0.7, 0.5))),
        DetailStroke(SIMPLER, 0.08, ((0.8, 0.8), (0.9, 0.3))),
        DetailStroke(MORE, 0.02, ((0.5, 0.1),)),
    ]
    # A preview's size, and an export's at two and a half and seven times it: 99% of either's pixels are both's.
    small = stroke_kinds(strokes, (1100, 733))
    for size in ((2750, 1832), (7810, 5204)):
        large = stroke_kinds(strokes, size)
        for value in (1, 2):
            a = small == value
            b = cv2.resize((large == value).astype(np.float32), (1100, 733), interpolation=cv2.INTER_AREA) >= 0.5
            assert (a & b).sum() / (a | b).sum() >= 0.99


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


def test_a_more_stroke_gives_detail_where_nothing_was_found_and_a_simpler_one_takes_it(monkeypatch):
    monkeypatch.setattr(faces, "find_faces", lambda picture: [])
    monkeypatch.setattr(subject, "find_subject", lambda picture: np.zeros((40, 40), np.float32))
    picture = _patchwork()
    params = params_for_preset("Beginner")
    left = DetailStroke(MORE, 0.15, ((0.25, 0.5),))
    right = DetailStroke(SIMPLER, 0.15, ((0.75, 0.5),))

    def made(*strokes):
        pipeline.clear_cache()
        return generate(picture, params, long_edge=400, collect_analysis=True, handling=Handling(strokes=strokes)).analysis

    plain, stroked = made(), made(left, right)
    on_left, on_right = stroke_masks([left], (400, 300))[0], stroke_masks([right], (400, 300))[1]
    assert _regions_in(stroked, on_left) > _regions_in(plain, on_left)
    assert _regions_in(stroked, on_right) < _regions_in(plain, on_right)
    assert stroked.detail[on_left].all() and not stroked.detail[on_right].any()
    # Away from both strokes, by more than a region's reach, the page is the same.
    away = np.zeros((300, 400), dtype=bool)
    away[:40, 180:220] = True
    np.testing.assert_array_equal(
        plain.region_color[plain.region_id_map][away], stroked.region_color[stroked.region_id_map][away]
    )
    pipeline.clear_cache()


def test_a_simpler_stroke_over_the_subject_takes_its_detail(monkeypatch):
    middle = np.zeros((40, 40), np.float32)
    middle[8:32, 8:32] = 1.0
    monkeypatch.setattr(faces, "find_faces", lambda picture: [])
    monkeypatch.setattr(subject, "find_subject", lambda picture: middle)
    picture = _patchwork()
    params = params_for_preset("Beginner")
    over = DetailStroke(SIMPLER, 0.12, ((0.5, 0.5),))
    pipeline.clear_cache()
    found = generate(picture, params, long_edge=400, collect_analysis=True).analysis
    pipeline.clear_cache()
    stroked = generate(picture, params, long_edge=400, collect_analysis=True, handling=Handling(strokes=(over,))).analysis
    pipeline.clear_cache()
    area = stroke_masks([over], (400, 300))[1]
    assert found.detail[area].all() and not stroked.detail[area].any()
    assert _regions_in(stroked, area) < _regions_in(found, area)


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
