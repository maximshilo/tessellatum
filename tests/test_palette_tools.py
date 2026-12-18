"""The painter shapes the legend (plans: palette-tools): the page's colors used as the painter's paints for a series."""

import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tessellatum.core import looks, pipeline  # noqa: E402
from tessellatum.core.settings import MY_PAINTS, PICTURE_COLORS  # noqa: E402
from tessellatum.gui import main_window  # noqa: E402
from tessellatum.gui.main_window import MainWindow  # noqa: E402

_app = QApplication.instance() or QApplication([])

W, H = 240, 160


def _picture(seed: int = 0) -> np.ndarray:
    """Soft blobs of color over a gradient (RGB): more colors than a page of few keeps."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    picture = np.dstack([x * 255 // W, y * 255 // H, np.full((H, W), 120)]).astype(np.float32)
    for _ in range(6):
        cx, cy, r = rng.integers(20, W - 20), rng.integers(20, H - 20), rng.integers(15, 40)
        inside = (x - cx) ** 2 + (y - cy) ** 2 < r * r
        picture[inside] = rng.integers(0, 256, 3)
    return picture.astype(np.uint8)


def _settle(window):
    deadline = time.monotonic() + 120
    _app.processEvents()
    while not window.jobs.is_idle():
        _app.processEvents()
        assert time.monotonic() < deadline
        time.sleep(0.003)
    _app.processEvents()


def _open(window, tmp_path, seed: int) -> None:
    path = tmp_path / f"picture-{seed}.png"
    Image.fromarray(_picture(seed)).save(path)
    window.files.open_path(path)
    window.pages.generate_preview()
    _settle(window)


@pytest.fixture
def window(monkeypatch, tmp_path):
    monkeypatch.setattr(main_window, "_warm_up_pipeline", lambda: None)
    window = MainWindow()
    window.resize(1400, 860)
    window.show()
    _app.processEvents()
    window.controls.colors_from_combo.setCurrentText(PICTURE_COLORS)
    window.controls.mix_check.setChecked(False)
    window.controls.legend_combo.setCurrentIndex(0)
    _app.processEvents()
    yield window
    window.close()
    window.deleteLater()
    _app.processEvents()
    pipeline.clear_cache()


# -- Use these colors as my paints (T2, feature-research C34) ------------------------------------------------------
def test_without_a_page_there_are_no_colors_to_use(window):
    command = window.commands["use_colors_as_paints"]
    assert not command.isEnabled() and "Make a page first" in command.toolTip()


def test_the_page_s_colors_become_the_paints_and_the_next_page_takes_only_them(window, tmp_path):
    _open(window, tmp_path, 0)
    first = window.current_page
    colors = {tuple(int(v) for v in rgb) for rgb in first.palette_rgb}
    command = window.commands["use_colors_as_paints"]
    assert command.isEnabled()
    window.controls.mix_check.setChecked(True)  # mixing would make colors of its own: it goes off
    _app.processEvents()
    command.trigger()
    _app.processEvents()
    controls = window.controls
    assert controls.colors_from_combo.currentText() == MY_PAINTS and not controls.mix_check.isChecked()
    assert {rgb for _name, rgb in controls.listed_paints()} == colors
    assert len(controls.listed_paints()) == len(first.palette_rgb)
    # The next picture of the series, made in those colors only.
    _open(window, tmp_path, 1)
    assert {tuple(int(v) for v in rgb) for rgb in window.current_page.palette_rgb} <= colors


def test_using_the_colors_is_one_step_to_undo(window, tmp_path):
    _open(window, tmp_path, 0)
    before = window.controls.snapshot()
    window.edits.use_colors_as_paints()
    _app.processEvents()
    assert window.history.undo_text().endswith("Use These Colors as My Paints")
    window.undo()
    _app.processEvents()
    after = window.controls.snapshot()
    assert (after.paints, after.colors_from, after.mix) == (before.paints, before.colors_from, before.mix)


def test_the_paints_are_named_as_the_legend_names_them(window, tmp_path):
    _open(window, tmp_path, 0)
    paints = window.edits.page_colors_as_paints()
    names = [name for name, _rgb in paints]
    assert len(set(names)) == len(names)  # a name the legend gives twice is told apart by its hex
    page = window.current_page
    for (name, rgb), legend_name in zip(paints, page.color_names):
        assert name.startswith(legend_name) and rgb in [tuple(int(v) for v in c) for c in page.palette_rgb]


def test_in_a_look_the_colors_are_used_only_with_the_subject_in_color(window, tmp_path):
    # palette-tools D-003: offered where Colors from is.
    _open(window, tmp_path, 0)
    command = window.commands["use_colors_as_paints"]
    window.controls.look_combo.setCurrentText(looks.GRAYS)
    _app.processEvents()
    assert not command.isEnabled() and "look" in command.toolTip()
    window.controls.subject_color_check.setChecked(True)
    _app.processEvents()
    assert command.isEnabled()
    window.controls.look_combo.setCurrentText(looks.COLORS)
    _app.processEvents()
    assert command.isEnabled()


def test_a_color_s_menu_offers_it(window, tmp_path):
    _open(window, tmp_path, 0)
    assert window.commands["use_colors_as_paints"] in window.inspector.menu_actions


# -- Fewest paints (T3, feature-research C32) -----------------------------------------------------------------------
from tessellatum import api  # noqa: E402
from tessellatum.app.exporting import Recipes  # noqa: E402
from tessellatum.core.legend import NAME_RECIPE, render_legend  # noqa: E402
from tessellatum.core.paint_kits import kit  # noqa: E402

ACRYLICS = kit("Acrylics").paints


def test_fewest_paints_is_offered_with_the_legend_s_recipes(window):
    controls = window.controls
    controls.legend_combo.setCurrentText(NAME_RECIPE)
    assert controls.fewest_check.isEnabled()
    controls.legend_combo.setCurrentIndex(0)
    assert not controls.fewest_check.isEnabled() and "Name and recipe" in controls.fewest_check.toolTip()
    controls.fewest_check.setChecked(True)
    assert controls.snapshot().fewest_paints  # kept, for when the recipes come back


def test_the_api_s_legend_names_the_paints_needed(tmp_path):
    path = tmp_path / "picture.png"
    Image.fromarray(_picture(0)).save(path)
    made = api.settings(legend="Name and recipe", fewest_paints=True).replace(paints=ACRYLICS)
    page = api.make_page(api.open_picture(path), made)
    recipes = page._recipes()
    assert isinstance(recipes, Recipes) and recipes.needed.startswith("Paints needed: ")
    plain = api.make_page(api.open_picture(path), made.replace(fewest_paints=False))._recipes()
    assert plain.needed == "" and len(recipes) == len(plain)
    assert api.settings_text(made) != api.settings_text(made.replace(fewest_paints=False))  # it is a setting
    assert not made.changed_entries(made.replace(fewest_paints=False))  # the page itself is the same


def test_in_one_paint_its_paint_white_and_black_always_stay():
    made = api.settings(look=looks.ONE_PAINT, look_colors="ultramarine", legend="Name and recipe",
                        fewest_paints=True)
    assert made.recipe_kept() == 3 == len(made.recipe_paints())
    assert api.settings().recipe_kept() == 0


def test_the_paints_needed_print_over_the_legend():
    palette = np.array([[40, 60, 200], [200, 200, 200], [30, 30, 30]], dtype=np.uint8)  # BGR
    recipes = Recipes([["1 Ultramarine"], ["1 Titanium white"], ["1 Mars black"]])
    plain = render_legend(palette, 1200, 6.0, NAME_RECIPE, names=["red", "gray", "black"], recipes=recipes)
    recipes.needed = "Paints needed: Ultramarine, Titanium white, Mars black (3 of 12)."
    told = render_legend(palette, 1200, 6.0, NAME_RECIPE, names=["red", "gray", "black"], recipes=recipes)
    assert told.height > plain.height


# -- Change and merge a legend color (T4, feature-research C25) -----------------------------------------------------
from tessellatum.app import project as projects  # noqa: E402
from tessellatum.core.edits import CHANGE_COLOR, MERGE_COLORS  # noqa: E402


def test_changing_a_color_needs_a_page_and_a_color_picked(window, tmp_path):
    assert not window.commands["change_color"].isEnabled()
    _open(window, tmp_path, 0)
    assert not window.commands["change_color"].isEnabled() and "Pick a color" in window.commands["change_color"].toolTip()
    window.inspector.select(0)
    _app.processEvents()
    assert window.commands["change_color"].isEnabled() and window.commands["merge_color"].isEnabled()
    assert window.change_color_menu in window.inspector.menu_actions


def test_a_color_changed_is_another_on_the_page_its_number_kept_and_undone_in_one_step(window, tmp_path):
    _open(window, tmp_path, 0)
    before = window.current_page
    window.inspector.select(1)
    _app.processEvents()
    window.edits.change_color((255, 0, 255))
    _settle(window)
    page = window.current_page
    assert window.controls.edits()[-1].kind == CHANGE_COLOR
    assert tuple(page.palette_rgb[1]) == (255, 0, 255) and len(page.palette_rgb) == len(before.palette_rgb)
    assert np.array_equal(page.model.region_id_map, before.model.region_id_map)
    window.undo()
    _settle(window)
    window.pages.generate_preview()
    _settle(window)
    assert tuple(window.current_page.palette_rgb[1]) == tuple(before.palette_rgb[1])


def test_a_color_merged_into_another_leaves_the_legend_a_color_shorter(window, tmp_path):
    _open(window, tmp_path, 0)
    before = window.current_page
    window.inspector.select(0)
    _app.processEvents()
    window.edits._fill_merge_color_menu()
    assert len(window.merge_color_menu.actions()) == len(before.palette_rgb) - 1  # every other color
    window.edits.merge_color(2)
    _settle(window)
    assert window.controls.edits()[-1].kind == MERGE_COLORS
    assert len(window.current_page.palette_rgb) == len(before.palette_rgb) - 1
    assert tuple(before.palette_rgb[0]) not in {tuple(c) for c in window.current_page.palette_rgb}


def test_a_project_keeps_a_changed_color(window, tmp_path):
    _open(window, tmp_path, 0)
    window.inspector.select(1)
    _app.processEvents()
    window.edits.change_color((255, 0, 255))
    _settle(window)
    path = tmp_path / "colors.tessellatum"
    source = (tmp_path / "picture-0.png").read_bytes()
    projects.save_project(path, window.controls.snapshot(), "picture-0.png", source, window.current_image_bgr)
    loaded = projects.read_project(path)
    assert loaded.format_version == projects.FORMAT_VERSION == 8
    assert loaded.settings.edits[-1].kind == CHANGE_COLOR and loaded.settings.edits[-1].rgb == (255, 0, 255)
