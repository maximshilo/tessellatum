"""Always use (palette-tools T5, feature-research C31): colors the page always has with Colors from: The picture,
k-means finding the rest around them."""

import time

import cv2
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from tessellatum import api
from tessellatum.app import project as projects
from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core import looks, pipeline
from tessellatum.core import quantize as qm
from tessellatum.core import settings as registry
from tessellatum.core.color import bgr_to_lab, ciede2000, pairwise_de00
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.pipeline import Handling, generate
from tessellatum.core.settings import MY_PAINTS, PICTURE_COLORS
from tessellatum.gui import main_window
from tessellatum.gui.main_window import MainWindow

_app = QApplication.instance() or QApplication([])


def _blocks(seed: int = 0) -> np.ndarray:
    """Six flat blocks of color, a little noise on each (BGR, 120 x 180)."""
    rng = np.random.default_rng(seed)
    colors = [(40, 40, 200), (40, 200, 40), (200, 60, 40), (30, 200, 230), (120, 120, 120), (230, 230, 235)]
    picture = np.zeros((120, 180, 3), np.uint8)
    for i, color in enumerate(colors):
        y, x = divmod(i, 3)
        picture[y * 60:(y + 1) * 60, x * 60:(x + 1) * 60] = color
    noise = rng.normal(0, 3, picture.shape)
    return np.clip(picture + noise, 0, 255).astype(np.uint8)


def _has(palette_bgr: np.ndarray, color_bgr) -> bool:
    return bool((np.asarray(palette_bgr) == np.asarray(color_bgr, np.uint8)).all(axis=1).any())


def test_with_none_fixed_quantize_is_as_it_was():
    picture = _blocks()
    plain = qm.quantize(picture, 8, 1.0, min_de00=4.0, paper_black_lstar=25.0)
    for none in (None, np.zeros((0, 3), np.uint8)):
        again = qm.quantize(picture, 8, 1.0, min_de00=4.0, paper_black_lstar=25.0, fixed_bgr=none)
        np.testing.assert_array_equal(plain[0], again[0])
        np.testing.assert_array_equal(plain[1], again[1])


def test_fixed_colors_are_on_the_palette_exactly_and_painted_where_the_picture_is_nearest():
    picture = _blocks()
    fixed = np.array([(45, 35, 190), (128, 128, 128)], np.uint8)  # near the red block, near the gray one
    labels, palette = qm.quantize(picture, 8, 1.0, min_de00=4.0, fixed_bgr=fixed)
    for color in fixed:
        assert _has(palette, color)
    red = int(np.flatnonzero((palette == fixed[0]).all(axis=1))[0])
    assert (labels[:60, :60] == red).mean() > 0.95
    assert float(pairwise_de00(palette).min()) >= 4.0


def test_a_color_of_the_picture_within_the_margin_merges_into_the_fixed_one_which_stays():
    picture = _blocks()
    near_green = np.array([(46, 196, 44)], np.uint8)  # within 4 of the green block
    labels, palette = qm.quantize(picture, 8, 1.0, min_de00=4.0, fixed_bgr=near_green)
    assert _has(palette, near_green[0])
    lab = bgr_to_lab(palette)
    green = bgr_to_lab(np.array([(40, 200, 40)], np.uint8))
    assert (ciede2000(lab, green) < 4.0).sum() == 1  # the block's own green merged into the painter's


def test_fixed_colors_too_close_or_too_many_are_dropped_in_order():
    fixed = np.array([(10, 10, 10), (11, 10, 10), (200, 200, 200), (50, 50, 200)], np.uint8)
    kept = qm._fixed_colors(fixed, 2, 4.0)
    assert kept.tolist() == [[10, 10, 10], [200, 200, 200]]
    assert qm._fixed_colors(None, 8, 4.0) is None and qm._fixed_colors(fixed[:0], 8, 4.0) is None


def test_as_paper_shows_them_a_fixed_near_black_keeps_the_dark_colors_apart():
    # Dark blues and a near-black the paper's black would print alike: merged into the painter's black they would
    # all be painted in it.
    picture = np.zeros((60, 180, 3), np.uint8)
    picture[:, :60] = (70, 30, 20)
    picture[:, 60:120] = (90, 45, 25)
    picture[:, 120:] = (230, 230, 230)
    black = np.array([(32, 32, 34)], np.uint8)
    labels, palette = qm.quantize(picture, 6, 0.0, min_de00=4.0, paper_black_lstar=25.0, fixed_bgr=black)
    painted = palette[labels]
    assert not (painted[:, :120] == black[0]).all(axis=-1).any()


def test_on_line_art_a_fixed_color_takes_the_place_of_the_fills_near_it():
    picture = np.full((120, 180, 3), 255, np.uint8)
    cv2.rectangle(picture, (10, 10), (80, 100), (40, 40, 200), -1)
    cv2.rectangle(picture, (100, 10), (170, 100), (40, 200, 40), -1)
    for x0, x1 in ((10, 80), (100, 170)):
        cv2.rectangle(picture, (x0, 10), (x1, 100), (0, 0, 0), 3)
    ink = (picture == 0).all(axis=-1)
    fixed = np.array([(44, 38, 196), (200, 100, 20)], np.uint8)
    labels, palette = qm.quantize(picture, 6, 0.0, min_de00=4.0, ink=ink, halo_px=1.0, fixed_bgr=fixed)
    assert _has(palette, fixed[0]) and _has(palette, fixed[1])
    red = bgr_to_lab(np.array([(40, 40, 200)], np.uint8))
    assert (ciede2000(bgr_to_lab(palette), red) < 4.0).sum() == 1
    assert labels[50, 40] == int(np.flatnonzero((palette == fixed[0]).all(axis=1))[0])


@pytest.fixture(scope="module")
def scene():
    picture = cv2.imread("tests/sample_images/scene.png")
    params = params_for_preset("Medium")
    pipeline.clear_cache()
    return picture, params, generate(picture, params, long_edge=600)


def test_a_page_has_the_colors_always_used_by_their_names_and_says_when_one_isn_t_on_it(scene):
    picture, params, plain = scene
    near = plain.palette_rgb[0]
    mine = (near[0] + 3, max(near[1] - 2, 0), near[2])
    made = generate(picture, params, long_edge=600, handling=Handling(always_use=(("My color", mine),)))
    assert mine in made.palette_rgb and made.notice is None
    assert made.color_names[made.palette_rgb.index(mine)] == "My color"
    # A color nothing in the picture is near isn't on the page, and the page says so.
    made = generate(picture, params, long_edge=600, handling=Handling(always_use=(("", (255, 0, 255)),)))
    assert (255, 0, 255) not in made.palette_rgb and made.notice == pipeline.ALWAYS_UNUSED
    assert pipeline.NOTICES[pipeline.ALWAYS_UNUSED]


def test_the_colors_always_used_mean_nothing_with_paints_or_in_a_look():
    always = (("", (10, 20, 30)),)
    assert Handling(always_use=always).fixed_colors() == always
    assert Handling(always_use=always, paints=(("Red", (200, 0, 0)),)).fixed_colors() == ()
    assert Handling(always_use=always, look=looks.GRAYS).fixed_colors() == ()
    document = DocumentSettings(always_use=always)
    assert document.handling().always_use == always
    assert DocumentSettings(always_use=always, colors_from=MY_PAINTS,
                            paints=(("Red", (200, 0, 0)),)).handling().always_use == ()
    assert DocumentSettings(always_use=always, look=looks.GRAYS).handling().always_use == ()
    choice = registry.choice("always_use")
    assert choice.disabled_reason({"colors_from": PICTURE_COLORS, "look": looks.COLORS}) is None
    assert choice.disabled_reason({"colors_from": MY_PAINTS, "look": looks.COLORS})
    assert choice.disabled_reason({"colors_from": PICTURE_COLORS, "look": looks.SEPIA})


def _save(path, settings):
    image = np.full((40, 60, 3), 128, np.uint8)
    ok, data = cv2.imencode(".png", image)
    projects.save_project(path, settings, "picture.png", data.tobytes(), image)


def test_a_project_keeps_the_colors_always_used(tmp_path):
    always = (("Burnt sienna (PBr7)", (138, 68, 38)), ("", (1, 2, 3)))
    path = tmp_path / "always.tessellatum"
    _save(path, DocumentSettings(always_use=always))
    assert projects.read_project(path).settings.always_use == always
    plain = tmp_path / "plain.tessellatum"
    _save(plain, DocumentSettings())
    assert projects.read_project(plain).settings.always_use == ()


def test_the_api_names_them_as_it_names_a_look_s_colors():
    made = api.settings(always_use="burnt sienna; #112233")
    assert made.always_use == (("Burnt sienna (PBr7)", (138, 68, 38)), ("", (0x11, 0x22, 0x33)))


# -- The panel -----------------------------------------------------------------------------------------------------
def _settle(window):
    deadline = time.monotonic() + 120
    _app.processEvents()
    while not window.jobs.is_idle():
        _app.processEvents()
        assert time.monotonic() < deadline
        time.sleep(0.003)
    _app.processEvents()


@pytest.fixture
def window(monkeypatch, tmp_path):
    monkeypatch.setattr(main_window, "_warm_up_pipeline", lambda: None)
    window = MainWindow()
    window.resize(1400, 860)
    window.show()
    _app.processEvents()
    window.controls.colors_from_combo.setCurrentText(PICTURE_COLORS)
    window.controls.look_combo.setCurrentText(looks.COLORS)
    window.controls.set_always_use(())
    yield window
    window.controls.set_always_use(())
    window.close()
    _app.processEvents()


def test_the_panel_offers_always_use_only_with_the_picture_s_colors(window):
    controls = window.controls
    assert controls.always_use_button.isEnabled() and controls.always_use_button.text() == "None…"
    controls._paints = (("Red", (200, 0, 0)),)  # listed, so choosing My paints opens no dialog to list them
    controls.colors_from_combo.setCurrentText(MY_PAINTS)
    _app.processEvents()
    assert not controls.always_use_button.isEnabled()
    assert "Only with Colors from: The picture" in controls.always_use_button.toolTip()
    controls.colors_from_combo.setCurrentText(PICTURE_COLORS)
    controls.look_combo.setCurrentText(looks.GRAYS)
    _app.processEvents()
    assert not controls.always_use_button.isEnabled()
    controls.look_combo.setCurrentText(looks.COLORS)


def test_the_colors_set_are_the_document_s_one_step_to_undo_and_make_the_page_again(window, tmp_path):
    path = tmp_path / "blocks.png"
    Image.fromarray(_blocks()[:, :, ::-1]).save(path)
    window.files.open_path(path)
    window.pages.generate_preview()
    _settle(window)
    always = (("Burnt sienna (PBr7)", (138, 68, 38)), ("", (40, 40, 200)), ("", (1, 2, 3)))
    window.controls.set_always_use(always)
    _settle(window)
    assert window.controls.snapshot().always_use == always
    assert window.controls.always_use_button.text() == "Burnt sienna, #2828C8 and 1 more…"
    window.pages.generate_preview()
    _settle(window)
    assert (40, 40, 200) in window.current_page.palette_rgb
    window.undo()
    _settle(window)
    assert window.controls.snapshot().always_use == ()
