"""Background: Leave blank (blank-background T7-T8): the subject, cut out to its edge, is the page; the rest is paper,
sketched in light lines with no numbers. Where it can't be, the page is made as is and says why.

Most of these stand a disk in for the cut-out (``pipeline.detect_cutout``), so they need no model; the last ones use the
model where it is downloaded."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tessellatum import api
from tessellatum.core import pipeline, subject
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.export import _page_ops
from tessellatum.core.regions import WEIGHT_UNIT
from tessellatum.core.render import PAPER
from tessellatum.core.strokes import BLANK, ERASE, KEEP, DetailStroke, cut_with_strokes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench_metrics as bm  # noqa: E402

SAMPLES = Path(__file__).resolve().parent / "sample_images"
CENTER, RADIUS = (200, 150), 90  # the disk, in the picture's pixels (400 x 300)


def _picture(tmp_path) -> api.Picture:
    """A red disk with a dark ring on a blue-green ground of stripes: a subject on a background with lines of its own."""
    rng = np.random.default_rng(7)
    picture = np.zeros((300, 400, 3), dtype=np.uint8)
    for x in range(0, 400, 40):  # stripes, so the background has regions to sketch
        picture[:, x:x + 20] = (170, 120, 40)
        picture[:, x + 20:x + 40] = (120, 170, 60)
    cv2.circle(picture, CENTER, RADIUS, (40, 40, 200), -1)
    cv2.circle(picture, CENTER, 45, (20, 90, 120), -1)
    picture = np.clip(picture.astype(np.int16) + rng.integers(-6, 7, picture.shape), 0, 255).astype(np.uint8)
    path = tmp_path / "disk.png"
    cv2.imwrite(str(path), picture)
    return api.open_picture(path)


def _disk(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    sx, sy = w / 400, h / 300
    return ((xx + 0.5) / sx - CENTER[0]) ** 2 + ((yy + 0.5) / sy - CENTER[1]) ** 2 <= RADIUS ** 2


@pytest.fixture
def cut_out(monkeypatch):
    """The cut-out ready, finding the disk; the masks it gave, in order."""
    given = []

    def detect(image_bgr, resized):
        given.append(_disk(resized.shape[:2]))
        return given[-1]

    monkeypatch.setattr(subject, "cutout_state", lambda: subject.READY)
    monkeypatch.setattr(pipeline, "detect_cutout", detect)
    monkeypatch.setattr(pipeline, "cutout_doubt", lambda image_bgr: 0.0)
    return given


def _page(picture, background=pipeline.LEAVE_BLANK, preview=True, **more) -> api.Page:
    return api.make_page(picture, api.settings("Medium", background=background, **more), preview=preview)


def test_leave_blank_is_the_fourth_background_choice():
    assert list(pipeline.BACKGROUNDS) == ["As is", "Simpler", "Simplest", "Leave blank"]
    assert api.settings(background="Leave blank").handling().background == pipeline.LEAVE_BLANK


@pytest.mark.parametrize("state, code", [(subject.MISSING, pipeline.MODEL_MISSING),
                                         (subject.OLD_RUNTIME, pipeline.OLD_RUNTIME)])
def test_without_the_cut_out_the_page_is_as_is_and_says_why(tmp_path, monkeypatch, state, code):
    monkeypatch.setattr(subject, "cutout_state", lambda: state)
    picture = _picture(tmp_path)
    as_is, blank = _page(picture, pipeline.AS_IS), _page(picture)
    assert blank._page.notice == code and as_is._page.notice is None
    assert np.array_equal(np.asarray(blank.image("page")), np.asarray(as_is.image("page")))
    assert blank.regions == as_is.regions and blank.colors == as_is.colors
    warnings = blank.warnings("pdf")
    assert warnings[0].code == code and warnings[0].message == pipeline.NOTICES[code]
    assert all(w.code != code for w in as_is.warnings("pdf"))


def test_a_model_that_won_t_load_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "cutout_state", lambda: subject.READY)

    def broken(image_bgr, resized):
        raise subject.models.ModelMissing(subject.CUTOUT_MODEL)

    monkeypatch.setattr(pipeline, "detect_cutout", broken)
    monkeypatch.setattr(pipeline, "cutout_doubt", broken)
    assert _page(_picture(tmp_path))._page.notice == pipeline.MODEL_MISSING


@pytest.mark.parametrize("share, doubt, code", [
    (0.04, 0.0, pipeline.NO_SUBJECT), (0.99, 0.0, pipeline.FILLS_FRAME), (0.4, 0.02, pipeline.NO_SUBJECT),
    (0.06, 0.0, None), (0.96, 0.0, None), (0.4, 0.01, None),
])
def test_a_subject_too_small_unsure_or_filling_the_picture_leaves_the_background_as_is(tmp_path, monkeypatch, share,
                                                                                         doubt, code):
    monkeypatch.setattr(subject, "cutout_state", lambda: subject.READY)
    monkeypatch.setattr(pipeline, "cutout_doubt", lambda image_bgr: doubt)

    def detect(image_bgr, resized):
        kept = np.zeros(resized.shape[:2], dtype=bool)
        kept.reshape(-1)[: int(share * kept.size)] = True
        return kept

    monkeypatch.setattr(pipeline, "detect_cutout", detect)
    assert _page(_picture(tmp_path))._page.notice == code


def test_line_art_keeps_its_background():
    picture = api.open_picture(SAMPLES / "m-cartoon-bold-lines-girl.png")
    page = _page(picture)
    assert page._page.notice == pipeline.LINE_ART


def test_only_the_subject_is_painted_and_numbered(tmp_path, cut_out):
    page = _page(_picture(tmp_path))
    made = page._page
    assert made.notice is None and made.model.left_blank
    ids = made.model.region_id_map
    kept = cut_out[-1]
    # No region straddles the cut: the page's regions are the subject's, to within the brush's rule at its edge.
    assert np.mean(ids[kept] >= 0) > 0.97 and np.mean(ids[~kept] < 0) > 0.97
    for label in made.drawing.labels:  # every number is a subject's region's
        assert np.mean(kept[ids == label.region_id]) > 0.9
    # The legend has the colors painted, and only those: none of them is the background's blue or green.
    painted = {int(c) for c in made.model.region_color[np.unique(ids[ids >= 0])]}
    assert painted == set(range(made.model.legend_size)) and page.colors == made.model.legend_size
    for r, g, b in made.palette_rgb:
        assert r > b or (r < 60 and g < 110)  # the disk's red, its dark ring: no ground color was spent
    # Painted in, the background stays paper.
    done = np.asarray(page.image("completed"))
    far = cv2.erode((~kept).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert (done[far] == PAPER).mean() > 0.97


def test_the_detail_goes_to_the_subject_found_inside_the_cut_out(tmp_path, cut_out, monkeypatch):
    # The cut-out keeps the whole disk; the subject found is the picture's left half, half the disk and some ground. Only
    # the half disk gets the subject's detail, the rest of the disk is as is, and the ground is left blank.
    def found(image_bgr, resized):
        h, w = resized.shape[:2]
        mask = np.zeros((h, w), dtype=bool)
        mask[:, : w // 2] = True
        return mask

    monkeypatch.setattr(pipeline, "detect_subject", found)
    _picture(tmp_path)
    image = pipeline.load_image_bgr(tmp_path / "disk.png")
    blank = pipeline.Handling(background=pipeline.LEAVE_BLANK)
    result = pipeline.generate(image, params_for_preset("Medium"), pipeline.PREVIEW_LONG_EDGE, collect_analysis=True,
                               handling=blank)
    analysis, kept = result.analysis, cut_out[-1]
    assert result.notice is None and result.model.left_blank
    inside = found(None, np.empty(kept.shape)) & kept
    assert inside.any() and (kept & ~inside).any()
    assert np.array_equal(analysis.subject, inside) and np.array_equal(analysis.detail, inside)
    # Without more detail on faces and subject, as is gives the subject none: neither does Leave blank.
    plain = pipeline.generate(image, params_for_preset("Medium"), pipeline.PREVIEW_LONG_EDGE, collect_analysis=True,
                              handling=pipeline.Handling(background=pipeline.LEAVE_BLANK, detail=False))
    assert plain.model.left_blank and not plain.analysis.subject.any() and not plain.analysis.detail.any()


def test_left_blank_the_cut_out_s_rest_is_as_is_and_the_background_simplest():
    params = params_for_preset("Medium")
    kept = np.zeros((40, 80), dtype=bool)
    kept[:, 20:60] = True
    found = np.zeros_like(kept)
    found[:, 20:40] = True
    blank = pipeline.Handling(background=pipeline.LEAVE_BLANK)
    weights = pipeline._detail_levels(found, blank, params, (80, 40), kept).weights
    assert (weights[found] == params.detail_weight * WEIGHT_UNIT).all()
    assert (weights[kept & ~found] == WEIGHT_UNIT).all()
    assert (weights[~kept] == pipeline.BACKGROUNDS[pipeline.LEAVE_BLANK]).all()
    # With nothing found inside the cut-out, all of it is as is.
    weights = pipeline._detail_levels(None, blank, params, (80, 40), kept).weights
    assert (weights[kept] == WEIGHT_UNIT).all() and (weights[~kept] == pipeline.BACKGROUNDS[pipeline.LEAVE_BLANK]).all()


def test_the_background_is_sketched_lighter_than_the_lines(tmp_path, cut_out):
    page = _page(_picture(tmp_path))
    made = page._page
    sketch_gray = made.drawing.style.sketch_gray()
    assert made.model.sketch and made.drawing.sketch
    assert made.drawing.style.line_gray < sketch_gray < PAPER
    gray = np.asarray(page.image("page").convert("L"))
    kept = cut_out[-1]
    h, w = kept.shape
    far = cv2.erode((~kept).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    far[:8], far[-8:], far[:, :8], far[:, -8:] = False, False, False, False  # the page's frame
    assert gray[far].min() >= sketch_gray - 2  # the sketch, and nothing darker
    assert (gray[far] < PAPER).any()  # the stripes' edges are sketched
    assert gray[~far & kept].min() < sketch_gray  # the subject's lines are the page's own


def test_the_sketch_prints_in_every_format(tmp_path, cut_out):
    picture = _picture(tmp_path)
    page = _page(picture, preview=False)
    drawing = page._page.drawing
    assert drawing.sketch
    ops = _page_ops(drawing, 10.0)
    gray = f"{drawing.style.sketch_gray() / 255:.4g}"
    assert any(op.endswith(" G") and op.startswith(gray[:4]) for op in ops)
    api.save_pdf(page, tmp_path / "page.pdf")
    api.save_svg(page, tmp_path / "page.svg")
    api.save_png(page, tmp_path / "page.png")
    assert (tmp_path / "page.pdf").stat().st_size > 0 and (tmp_path / "page.png").stat().st_size > 0
    svg = (tmp_path / "page.svg").read_text(encoding="utf-8")
    shade = round(drawing.style.sketch_gray())
    assert f"rgb({shade},{shade},{shade})" in svg.replace(" ", "") or f"#{shade:02x}{shade:02x}{shade:02x}" in svg


def test_the_page_drawn_larger_keeps_its_blank_background(tmp_path, cut_out):
    picture = _picture(tmp_path)
    preview = _page(picture)
    full = _page(picture, preview=False)
    small, large = preview._page.model, full._page.model
    assert large.left_blank and small.left_blank and full._page.drawing.sketch
    assert full.colors == preview.colors


def test_the_other_choices_never_look_for_the_cut_out(tmp_path, monkeypatch):
    def never(*args):
        raise AssertionError("the cut-out ran")

    monkeypatch.setattr(pipeline, "detect_cutout", never)
    monkeypatch.setattr(subject, "find_cutout", never)
    picture = _picture(tmp_path)
    for background in (pipeline.AS_IS, pipeline.SIMPLER, pipeline.SIMPLEST):
        page = _page(picture, background)
        assert page._page.notice is None and not page._page.model.left_blank and not page._page.drawing.sketch


# -- With the model ---------------------------------------------------------------------------------------------------
needs_cutout = pytest.mark.skipif(
    not subject.cutout_available(), reason="the cut-out model isn't downloaded here (tessellatum-cli models download)"
)


@needs_cutout
@pytest.mark.parametrize("name, code", [
    ("l-photo-architecture-brick-facade.jpg", pipeline.NO_SUBJECT),  # a texture filling the frame
    ("l-photo-times-square.jpg", pipeline.NO_SUBJECT),
    ("l-photo-landscape-forest-valley.jpg", pipeline.NO_SUBJECT),
    ("l-photo-lion.jpg", None),  # a close-up: the ground under it is left blank
    ("l-photo-still-life-fruit.jpg", None),  # several subjects, all kept
    ("m-cartoon-bold-lines-reaper.png", pipeline.LINE_ART),
])
def test_the_safeguards_on_the_benchmark_s_pictures(name, code):
    page = _page(api.open_picture(SAMPLES / name))
    assert page._page.notice == code


@needs_cutout
def test_juan_s_hair_is_kept_apart_from_the_dark_ground():
    picture = api.open_picture(SAMPLES / "l-painting-face-juan-de-pareja.jpg")
    page = _page(picture)
    made = page._page
    assert made.notice is None and made.model.left_blank
    ids = made.model.region_id_map
    h, w = ids.shape
    mask = cv2.imread(str(SAMPLES / "subjects" / "l-painting-face-juan-de-pareja.png"), cv2.IMREAD_GRAYSCALE)
    exact = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    kept = ids >= 0
    iou = np.count_nonzero(kept & exact) / np.count_nonzero(kept | exact)
    assert iou > 0.9


# -- Keep and blank strokes (T10) ------------------------------------------------------------------------------------
def test_keep_and_blank_strokes_move_the_cut_in_order_and_the_eraser_puts_it_back():
    kept = np.zeros((100, 200), dtype=bool)
    kept[:, :100] = True
    keep = DetailStroke(KEEP, 0.05, ((0.75, 0.5),))  # a dab on the right half
    blank = DetailStroke(BLANK, 0.05, ((0.25, 0.5),))  # one on the left
    moved = cut_with_strokes((keep, blank), kept)
    assert moved[50, 150] and not moved[50, 50] and moved[5, 5] and not moved[5, 195]
    assert not kept[50, 150]  # a new array
    erased = cut_with_strokes((keep, blank, DetailStroke(ERASE, 0.5, ((0.5, 0.5),))), kept)
    assert np.array_equal(erased, kept)
    again = cut_with_strokes((keep, DetailStroke(BLANK, 0.05, ((0.75, 0.5),))), kept)
    assert not again[50, 150]  # the later stroke wins


def test_keep_and_blank_strokes_move_no_detail(tmp_path):
    picture = _picture(tmp_path)
    settings = api.settings("Medium")
    strokes = (DetailStroke(KEEP, 0.1, ((0.1, 0.1),)), DetailStroke(BLANK, 0.1, ((0.5, 0.5),)))
    plain = api.make_page(picture, settings, preview=True)
    stroked = api.make_page(picture, settings.replace(strokes=strokes), preview=True)
    assert np.array_equal(np.asarray(stroked.image("page")), np.asarray(plain.image("page")))
    assert stroked._page.model.detail_areas is None or np.array_equal(
        stroked._page.model.detail_areas, plain._page.model.detail_areas)


def test_the_painter_s_strokes_move_the_cut_on_the_page(tmp_path, cut_out):
    picture = _picture(tmp_path)
    base = api.settings("Medium", background=pipeline.LEAVE_BLANK)
    keep = DetailStroke(KEEP, 0.06, ((0.1, 0.15), (0.1, 0.4)))  # a strip of the ground, top left
    blank = DetailStroke(BLANK, 0.08, ((0.5, 0.5),))  # the disk's middle
    page = api.make_page(picture, base.replace(strokes=(keep, blank)), preview=True)
    ids = page._page.model.region_id_map
    h, w = ids.shape
    assert ids[int(0.25 * h), int(0.1 * w)] >= 0  # kept
    assert ids[h // 2, w // 2] < 0  # left blank
    assert cut_out[-1][h // 2, w // 2]  # though the cut-out kept it


def test_a_painted_cut_is_trusted_where_the_map_is_unsure(tmp_path, cut_out, monkeypatch):
    monkeypatch.setattr(pipeline, "cutout_doubt", lambda image_bgr: 0.05)
    picture = _picture(tmp_path)
    base = api.settings("Medium", background=pipeline.LEAVE_BLANK)
    assert api.make_page(picture, base, preview=True)._page.notice == pipeline.NO_SUBJECT
    painted = base.replace(strokes=(DetailStroke(BLANK, 0.02, ((0.02, 0.02),)),))
    assert api.make_page(picture, painted, preview=True)._page.notice is None


@needs_cutout
def test_the_lock_keeper_s_raft_and_pole_are_left_blank_in_two_strokes():
    # The worst of T5's twelve: the cut keeps the raft he stands on and the pole's lower end (0.78 of his mask).
    name = "l-photo-portrait-lock-keeper-1909"
    picture = api.open_picture(SAMPLES / f"{name}.jpg")
    mask = cv2.imread(str(SAMPLES / "subjects" / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    base = api.settings("Medium", background=pipeline.LEAVE_BLANK)

    def iou(page):
        ids = page._page.model.region_id_map
        h, w = ids.shape
        reference = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return bm.subject_mask_match(ids >= 0, reference)["subject_found_iou"]

    before = iou(_page(picture))
    pole = DetailStroke(BLANK, 0.082, ((0.148, 0.494), (0.148, 0.906)))
    raft = DetailStroke(BLANK, 0.059, ((0.347, 0.81), (0.694, 0.81)))
    after = iou(api.make_page(picture, base.replace(strokes=(pole, raft)), preview=True))
    assert before < 0.8 and after > 0.9
