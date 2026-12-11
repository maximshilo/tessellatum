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
    window.open_path(path)
    window.generate_preview()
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
    window.use_colors_as_paints()
    _app.processEvents()
    assert window.history.undo_text().endswith("Use These Colors as My Paints")
    window.undo()
    _app.processEvents()
    after = window.controls.snapshot()
    assert (after.paints, after.colors_from, after.mix) == (before.paints, before.colors_from, before.mix)


def test_the_paints_are_named_as_the_legend_names_them(window, tmp_path):
    _open(window, tmp_path, 0)
    paints = window.page_colors_as_paints()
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
