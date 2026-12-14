"""The region edits in the window: the region tools on the canvas, Recolor and Merge on the region picked, the list of
edits, undo."""

import dataclasses
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tessellatum.core import measures, pipeline  # noqa: E402
from tessellatum.core.edits import MERGE, NOT_TOUCHING, RECOLOR, RegionEdit, anchor, point_of  # noqa: E402
from tessellatum.gui import edit_controller, main_window  # noqa: E402
from tessellatum.gui.main_window import MainWindow  # noqa: E402

_app = QApplication.instance() or QApplication([])

COLORS = [(230, 60, 50), (40, 90, 200), (250, 220, 60), (30, 160, 70), (240, 240, 240), (90, 40, 120)]


def _picture_file(path, size=(180, 120)):
    """Six flat blocks of color, two rows of three: large regions, each touching its neighbors."""
    picture = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for index, color in enumerate(COLORS):
        x, y = (index % 3) * size[0] // 3, (index // 3) * size[1] // 2
        picture[y: y + size[1] // 2, x: x + size[0] // 3] = color
    Image.fromarray(picture).save(path)
    return path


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
    told = []
    window = MainWindow()
    window.notification.notified.connect(lambda level, text: told.append(text))
    window.told = told
    window.resize(1400, 860)
    window.show()
    _app.processEvents()
    window.files.open_path(_picture_file(tmp_path / "blocks.png"))
    window.pages.generate_preview()
    _settle(window)
    yield window
    window.close()
    window.deleteLater()
    _app.processEvents()
    pipeline.clear_cache()


def _region_of(window, rgb):
    """The region of the block colored ``rgb`` (the palette color nearest it), and its middle as a share."""
    page = window.current_page
    model = page.model
    color = int(np.argmin([sum((a - b) ** 2 for a, b in zip(c, rgb)) for c in page.palette_rgb]))
    stats = measures.region_stats(model.region_id_map)
    regions = [r for r in np.flatnonzero(stats.areas) if model.region_color[r] == color]
    region = max(regions, key=lambda r: stats.areas[r])
    return int(region)


def _color_at(window, point):
    model = window.current_page.model
    region = window.edits.region_at_point(point)
    return model.palette_rgb[int(model.region_color[region])]


def _menu_actions(menu):
    menu.aboutToShow.emit()
    return [action for action in menu.actions() if not action.isSeparator()]


def test_the_edits_wait_for_a_region_picked(window):
    inspector = window.region_inspector
    assert not window.commands["recolor_region"].isEnabled() and not window.commands["merge_region"].isEnabled()
    assert not window.commands["clear_edits"].isEnabled() and window.region_edits.isHidden()
    window.select_region(_region_of(window, COLORS[0]))
    assert window.commands["recolor_region"].isEnabled() and window.commands["merge_region"].isEnabled()
    assert window.regions_button.isEnabled() and window.commands["recolor_tool"].isEnabled()
    window.select_region(None)
    assert not window.commands["recolor_region"].isEnabled()


def test_recolor_to_a_legend_color_one_step_to_undo(window):
    region = _region_of(window, COLORS[0])
    window.select_region(region)
    actions = _menu_actions(window.recolor_menu)
    legend = window.current_page.palette_rgb
    assert len(actions) == len(legend) + 1 and actions[-1].text() == "Other Color…"
    own = int(window.current_page.model.region_color[region])
    assert actions[own].isChecked() and not actions[own].isEnabled()
    target = next(i for i in range(len(legend)) if i != own)
    wanted = legend[target]
    actions[target].trigger()
    _settle(window)
    edit, = window.controls.edits()
    assert edit.kind == RECOLOR and edit.rgb == wanted
    assert _color_at(window, edit.points[0]) == wanted
    assert window.history.undo_text() == "Recolor Region"
    # The region is picked again on the new page, and the list says what was done.
    assert window.selected_region() == window.edits.region_at_point(edit.points[0])
    row, = window.region_edits.rows()
    assert row.applied and row.color_number is not None
    assert window.region_edits.list.item(0).text().startswith("1. Recolor to #")
    window.undo()
    _settle(window)
    assert window.controls.edits() == () and window.region_edits.isHidden()


def test_recolor_to_a_color_of_one_s_own(window, monkeypatch):
    monkeypatch.setattr(edit_controller, "pick_color", lambda parent, initial, title: (255, 0, 255))
    window.select_region(_region_of(window, COLORS[2]))
    _menu_actions(window.recolor_menu)[-1].trigger()
    _settle(window)
    assert (255, 0, 255) in window.current_page.palette_rgb
    assert _color_at(window, window.controls.edits()[0].points[0]) == (255, 0, 255)


def test_merge_into_a_region_beside_it(window):
    region = _region_of(window, COLORS[0])
    window.select_region(region)
    before = window.current_page.num_regions
    actions = _menu_actions(window.merge_menu)
    # The blocks beside the top left one: the top middle and the bottom left at least.
    assert len(actions) >= 2 and all(action.text().startswith("Region ") for action in actions)
    actions[0].trigger()
    _settle(window)
    edit, = window.controls.edits()
    assert edit.kind == MERGE
    assert window.current_page.num_regions == before - 1
    assert window.edits.region_at_point(edit.points[0]) == window.edits.region_at_point(edit.points[1])
    assert window.history.undo_text() == "Merge Regions"


def test_an_edit_not_made_says_why_and_stays(window):
    model = window.current_page.model
    size = model.region_id_map.shape[::-1]
    # The top left and the bottom right blocks don't touch.
    corner = (2, 2)
    far = (size[0] - 3, size[1] - 3)
    window.controls.add_edit(RegionEdit(MERGE, (point_of(corner, size), point_of(far, size))), "Merge Regions")
    window.pages.generate_preview()
    _settle(window)
    row, = window.region_edits.rows()
    assert row.applied is False and row.reason == NOT_TOUCHING
    assert "Not made: the two regions don't touch now" in window.region_edits.list.item(0).text()
    assert window.region_edits.summary.text() == "1 edit isn't made on this page."
    assert any("region edit isn't made" in text for text in window.told)


def test_remove_and_clear_the_edits_each_one_step_to_undo(window):
    for rgb in (COLORS[0], COLORS[4]):
        window.select_region(_region_of(window, rgb))
        actions = _menu_actions(window.recolor_menu)
        next(a for a in actions[:-1] if a.isEnabled()).trigger()
        _settle(window)
    assert len(window.controls.edits()) == 2
    edits = window.region_edits
    edits.list.setCurrentRow(0)
    edits.list.setFocus()
    QTest.keyClick(edits.list, Qt.Key_Delete)
    _settle(window)
    assert len(window.controls.edits()) == 1 and window.history.undo_text() == "Remove Region Edit"
    edits.clear_button.click()
    _settle(window)
    assert window.controls.edits() == () and window.history.undo_text() == "Clear Region Edits"
    window.undo()
    _settle(window)
    assert len(window.controls.edits()) == 1


def test_picking_an_edit_picks_its_region(window):
    region = _region_of(window, COLORS[3])
    window.select_region(region)
    _menu_actions(window.recolor_menu)[0].trigger()
    _settle(window)
    window.select_region(None)
    window.region_edits.list.setCurrentRow(0)
    assert window.selected_region() == window.edits.region_at_point(window.controls.edits()[0].points[0])


def test_with_the_paints_alone_a_recolor_is_to_a_paint(window):
    paints = (("Red", COLORS[0]), ("Blue", COLORS[1]), ("Yellow", COLORS[2]), ("Green", COLORS[3]),
              ("White", COLORS[4]), ("Purple", COLORS[5]), ("Black", (10, 10, 10)))
    window.controls.set_paints(paints)
    window.pages.generate_preview()
    _settle(window)
    window.select_region(_region_of(window, COLORS[0]))
    texts = [action.text() for action in _menu_actions(window.recolor_menu)]
    assert "Other Color…" not in texts
    if (10, 10, 10) not in window.current_page.palette_rgb:
        assert texts[-1] == "Black"


def test_the_commands_open_the_menus_from_the_keyboard(window):
    window.select_region(_region_of(window, COLORS[1]))
    shown = []
    menu = window.merge_menu
    menu.aboutToShow.connect(lambda: shown.append(True))
    menu.aboutToShow.connect(lambda: QTimer.singleShot(0, menu.close))
    window.commands["merge_region"].trigger()
    assert shown


def test_the_split_tool_cuts_a_region_along_the_line_drawn(window):
    from tessellatum.core.edits import SPLIT

    split = window.commands["split_region"]
    assert split.isEnabled() and not split.isChecked()
    assert window.regions_island.tool_buttons["split_region"].text() == "Split"
    split.setChecked(True)
    assert window.preview.line_tool() and window.brushes.brush_kind() is None
    region = _region_of(window, COLORS[0])
    ids = window.current_page.model.region_id_map
    ys, xs = np.nonzero(ids == region)
    x = int(np.median(xs))
    size = ids.shape[::-1]
    before = window.current_page.num_regions
    window.preview.line_drawn.emit([point_of((x, 0), size), point_of((x, int(ys.max()) + 3), size)])
    _settle(window)
    edit, = window.controls.edits()
    assert edit.kind == SPLIT and window.history.undo_text() == "Split Region"
    assert window.current_page.model.edit_outcomes[0].applied
    assert window.current_page.num_regions == before + 1
    assert window.region_edits.list.item(0).text() == "1. Split along a line"
    # A line that cuts nothing across is listed, with why.
    window.preview.line_drawn.emit([point_of((x, int(ys.min()) + 2), size), point_of((x, int(ys.min()) + 6), size)])
    _settle(window)
    assert "Not made: the line doesn't cut across a region" in window.region_edits.list.item(1).text()
    # The brush turns the line tool off, and the line tool the brush.
    window.brushes.brush_on()
    assert not split.isChecked() and not window.preview.line_tool()
    split.setChecked(True)
    assert window.brushes.brush_kind() is None


def test_a_line_is_drawn_by_dragging_and_esc_drops_it(window):
    view = window.preview
    window.commands["split_region"].setChecked(True)
    drawn = []
    view.line_drawn.connect(drawn.append)
    viewport = view.viewport()
    start, end = viewport.rect().center() - viewport.rect().center() / 4, viewport.rect().center()
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    QTest.mouseMove(viewport, end)
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, end)
    assert len(drawn) == 1 and len(drawn[0]) >= 2
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    QTest.mouseMove(viewport, end)
    QTest.keyClick(view, Qt.Key_Escape)
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, end)
    assert len(drawn) == 1


def test_a_region_the_analysis_flags_is_offered_its_fix(monkeypatch, tmp_path):
    from tessellatum.gui.actions import ANALYSIS

    monkeypatch.setattr(main_window, "_warm_up_pipeline", lambda: None)
    rng = np.random.default_rng(5)
    picture = np.zeros((120, 160, 3), dtype=np.uint8)
    for _ in range(40):
        x, y = rng.integers(0, 160), rng.integers(0, 120)
        picture[max(0, y - 9): y + 9, max(0, x - 14): x + 14] = rng.integers(0, 256, 3)
    Image.fromarray(picture).save(tmp_path / "patches.png")
    window = MainWindow()
    try:
        window.resize(1400, 860)
        window.show()
        window.files.open_path(tmp_path / "patches.png")
        window.pages.generate_preview()
        _settle(window)
        window.show_activity(ANALYSIS)
        _settle(window)
        found = window.analysis.measures()
        # The pipeline leaves none too small: one said to be, as a page of other settings could have it.
        region = int(np.flatnonzero(np.bincount(window.current_page.model.region_id_map.ravel()))[-1])
        window.analysis.show_measures(dataclasses.replace(found, small=np.array([region])))
        window.select_region(region)
        inspector = window.region_inspector
        assert inspector.fix_row.isVisible() and inspector.fix_label.text()
        assert inspector.fix_button.text() == "Merge into Neighbor"
        into = window.edits._neighbor_to_merge(region)
        before = window.current_page.num_regions
        inspector.fix_button.click()
        _settle(window)
        edit, = window.controls.edits()
        assert edit.kind == MERGE and window.current_page.model.edit_outcomes[0].applied
        assert window.current_page.num_regions < before
        # A region with no issue says nothing.
        window.select_region(_largest(window))
        assert not window.region_inspector.fix_row.isVisible()
        del into
    finally:
        window.close()
        window.deleteLater()
        _app.processEvents()
        pipeline.clear_cache()


def _largest(window):
    stats = measures.region_stats(window.current_page.model.region_id_map)
    return int(np.argmax(stats.areas))


def test_a_merge_entry_hovered_points_its_region_out(window):
    region = _region_of(window, COLORS[0])
    window.select_region(region)
    menu = window.merge_menu
    menu.popup(window.mapToGlobal(window.rect().center()))
    _app.processEvents()
    actions = [action for action in menu.actions() if not action.isSeparator()]
    assert len(actions) >= 2
    for action in actions[:2]:
        menu.setActiveAction(action)  # as the pointer or the arrow keys do
        _app.processEvents()
        assert window.edits.hint() == (action.data(), 0)
        assert window.edits.hint()[0] != region
    QTest.keyClick(menu, Qt.Key_Down)  # from the keyboard too
    _app.processEvents()
    assert window.edits.hint()[0] == menu.activeAction().data()
    menu.close()
    _app.processEvents()
    assert window.edits.hint() == (None, 0)


def test_an_edit_pointed_at_in_the_list_points_its_region_out(window):
    window.select_region(_region_of(window, COLORS[3]))
    _menu_actions(window.recolor_menu)[0].trigger()
    _settle(window)
    model = window.current_page.model
    size = model.region_id_map.shape[::-1]
    window.controls.add_edit(RegionEdit(MERGE, (point_of((2, 2), size), point_of((size[0] - 3, size[1] - 3), size))),
                             "Merge Regions")  # two blocks that don't touch: not made
    window.pages.generate_preview()
    _settle(window)
    window.select_region(None)
    edits = window.region_edits
    made, missed = window.controls.edits()
    edits.list.itemEntered.emit(edits.list.item(0))
    assert window.edits.hint() == (window.edits.region_at_point(made.points[0]), 0)
    edits.list.itemEntered.emit(edits.list.item(1))
    assert window.edits.hint() == (None, 2)  # where the merge was asked, ringed (a light pen under the accent)
    QApplication.sendEvent(edits.list.viewport(), QEvent(QEvent.Leave))
    assert window.edits.hint() == (None, 0)


def _on_canvas(window, point):
    """Where ``point``, a share of the page, is on the canvas's viewport."""
    view = window.preview
    w, h = view.page_size()
    return view.mapFromScene(QPointF(point[0] * w, point[1] * h))


def _middle(window, rgb):
    """The middle of the block colored ``rgb``, as a share of the page."""
    return anchor(window.current_page.model.region_id_map, _region_of(window, rgb))


def test_the_regions_button_turns_the_region_tools_on_and_off(window):
    island, button = window.regions_island, window.regions_button
    assert button.isEnabled() and island.isHidden() and window.edits.region_tool() is None
    button.click()
    assert window.edits.region_tool() == "recolor_tool" and island.isVisible() and button.isChecked()
    assert window.preview.region_tool() and not window.preview.line_tool()
    assert window.edits.paint() == tuple(window.current_page.palette_rgb[0])  # no color picked: the legend's first
    assert island.color_button.text() == "Color 1"
    assert set(island.tool_buttons) == {"recolor_tool", "merge_tool", "split_region", "erase_edits"}
    window.commands["split_region"].setChecked(True)  # one tool at a time
    assert window.edits.region_tool() == "split_region" and window.preview.line_tool() and not window.preview.region_tool()
    window.brushes.brush_on()  # the brush and the region tools take turns
    assert window.edits.region_tool() is None and island.isHidden() and window.brushes.brush_kind() is not None
    button.click()
    assert window.edits.region_tool() == "split_region" and window.brushes.brush_kind() is None  # the tool used last
    island.done_button.click()
    assert window.edits.region_tool() is None and island.isHidden() and not button.isChecked()
    assert not window.preview.region_tool() and not window.preview.line_tool()


def test_recolor_paints_a_region_clicked_and_every_region_a_drag_crosses(window):
    legend = window.current_page.palette_rgb
    window.commands["recolor_tool"].setChecked(True)
    blue = tuple(legend[int(np.argmin([sum((a - b) ** 2 for a, b in zip(c, COLORS[1])) for c in legend]))])
    window.edits.set_paint(blue)
    viewport = window.preview.viewport()
    QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, _on_canvas(window, _middle(window, COLORS[0])))
    _settle(window)
    edit, = window.controls.edits()
    assert edit.kind == RECOLOR and edit.rgb == blue and window.history.undo_text() == "Recolor Region"
    assert tuple(_color_at(window, edit.points[0])) == blue
    # A drag across the bottom row: three regions, one step to undo.
    window.edits.set_paint((200, 30, 160))
    points = [_on_canvas(window, _middle(window, rgb)) for rgb in (COLORS[3], COLORS[4], COLORS[5])]
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, points[0])
    for point in points[1:]:
        QTest.mouseMove(viewport, point)
    assert len(window.edits.painting()) == 3 and window.preview.overlay(main_window.ANNOTATION, "painting") is not None
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, points[-1])
    _settle(window)
    assert len(window.controls.edits()) == 4 and window.history.undo_text() == "Recolor Regions"
    for edit in window.controls.edits()[1:]:
        assert tuple(_color_at(window, edit.points[0])) == (200, 30, 160)
    assert window.preview.overlay(main_window.ANNOTATION, "painting") is None  # the page shows them now
    window.undo()
    _settle(window)
    assert len(window.controls.edits()) == 1


def test_alt_click_takes_a_region_s_color_and_esc_drops_a_drag(window):
    window.commands["recolor_tool"].setChecked(True)
    viewport = window.preview.viewport()
    green = _on_canvas(window, _middle(window, COLORS[3]))
    QTest.mouseClick(viewport, Qt.LeftButton, Qt.AltModifier, green)
    model = window.current_page.model
    assert window.edits.paint() == tuple(model.palette_rgb[int(model.region_color[_region_of(window, COLORS[3])])])
    assert window.controls.edits() == ()
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, _on_canvas(window, _middle(window, COLORS[0])))
    assert window.edits.painting()
    QTest.keyClick(viewport, Qt.Key_Escape)
    assert window.edits.painting() is None
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, green)
    _settle(window)
    assert window.controls.edits() == ()


def test_a_color_picked_in_the_palette_is_painted_with(window):
    window.commands["recolor_tool"].setChecked(True)
    window.inspector.select(2)
    assert window.edits.paint() == tuple(window.current_page.palette_rgb[2])
    assert window.regions_island.color_button.text() == "Color 3"
    actions = _menu_actions(window.regions_island.color_menu)
    assert actions[2].isChecked() and actions[-1].text() == "Other Color…"
    actions[4].trigger()
    assert window.edits.paint() == tuple(window.current_page.palette_rgb[4])


def test_merge_by_dragging_from_a_region_into_one_beside_it(window):
    window.commands["merge_tool"].setChecked(True)
    assert window.preview.region_tool() and window.edits.region_tool() == "merge_tool"
    viewport = window.preview.viewport()
    first, beside, apart = (_on_canvas(window, _middle(window, rgb)) for rgb in (COLORS[0], COLORS[1], COLORS[5]))
    source, target = _region_of(window, COLORS[0]), _region_of(window, COLORS[1])
    before = window.current_page.num_regions
    # Over a region it doesn't touch: refused, nothing outlined; let go there, nothing is merged.
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, first)
    QTest.mouseMove(viewport, apart)
    assert window.edits.merging() == (source, None) and window.preview.tool_cursor() == Qt.ForbiddenCursor
    assert window.edits.hint() == (None, 0)
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, apart)
    assert window.edits.merging() == (None, None) and window.controls.edits() == ()
    # Esc drops a drag.
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, first)
    QTest.mouseMove(viewport, beside)
    QTest.keyClick(viewport, Qt.Key_Escape)
    assert window.edits.merging() == (None, None) and window.edits.hint() == (None, 0)
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, beside)
    assert window.controls.edits() == ()
    # Into a region beside it: outlined while the drag is over it, then merged, one step to undo.
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, first)
    QTest.mouseMove(viewport, beside)
    assert window.edits.merging() == (source, target) and window.edits.hint() == (target, 0)
    assert window.preview.tool_cursor() == Qt.PointingHandCursor
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, beside)
    assert window.preview.tool_cursor() is None and window.edits.hint() == (None, 0)
    _settle(window)
    edit, = window.controls.edits()
    assert edit.kind == MERGE and window.history.undo_text() == "Merge Regions"
    assert window.current_page.num_regions == before - 1


def test_an_edit_shows_at_once_until_its_page_is_made(window):
    from tessellatum.core.edits import SPLIT

    def shown():
        return window.preview.overlay(main_window.ANNOTATION, "pending") is not None

    window.select_region(_region_of(window, COLORS[0]))
    _menu_actions(window.recolor_menu)[1].trigger()
    assert window.edits.pending() and shown()  # before the page made with it
    _settle(window)
    assert not window.edits.pending() and not shown()
    # Two edits in a row both show, until the page has them; undo before then takes what showed away.
    window.select_region(_region_of(window, COLORS[4]))
    _menu_actions(window.recolor_menu)[0].trigger()
    window.select_region(_region_of(window, COLORS[5]))
    _menu_actions(window.recolor_menu)[0].trigger()
    assert window.edits.pending() and shown()
    window.undo()
    assert not window.edits.pending() and not shown()
    _settle(window)
    # A split's line shows at once too.
    ids = window.current_page.model.region_id_map
    ys, xs = np.nonzero(ids == _region_of(window, COLORS[2]))
    size = ids.shape[::-1]
    x = int(np.median(xs))
    window.commands["split_region"].setChecked(True)
    window.preview.line_drawn.emit([point_of((x, 0), size), point_of((x, int(ys.max()) + 3), size)])
    assert window.edits.pending() and len(window.preview.marks("pending")) == 2
    _settle(window)
    assert window.controls.edits()[-1].kind == SPLIT and not window.edits.pending()
    assert window.preview.marks("pending") == []


def test_the_eraser_takes_away_the_edits_it_paints_over(window):
    from tessellatum.gui.preview_widget import ERASE_EDITS

    # Two blocks apart, found by where they are before any edit: a recolor may give a block another's color.
    for point in (_middle(window, COLORS[0]), _middle(window, COLORS[5])):
        window.select_region(window.edits.region_at_point(point))
        next(a for a in _menu_actions(window.recolor_menu)[:-1] if a.isEnabled()).trigger()
        _settle(window)
    first, second = window.controls.edits()
    assert first.points != second.points
    window.commands["erase_edits"].setChecked(True)
    view = window.preview
    assert view.brush()[0] == ERASE_EDITS and not view.region_tool() and window.brush_island.isHidden()
    radius = view.brush()[1]
    QTest.keyClick(view.viewport(), Qt.Key_BracketRight)  # [ and ] size it
    assert view.brush()[1] > radius and view.brush()[0] == ERASE_EDITS
    # Where there's no edit: nothing to take away, no step to undo.
    view.stroke_painted.emit(ERASE_EDITS, 0.01, [_middle(window, COLORS[2])])
    assert window.controls.edits() == (first, second) and window.history.undo_text() == "Recolor Region"
    # Over the second: it alone goes, one step to undo.
    view.stroke_painted.emit(ERASE_EDITS, 0.01, [second.points[0]])
    _settle(window)
    assert window.controls.edits() == (first,) and window.history.undo_text() == "Erase Region Edits"
    window.undo()
    _settle(window)
    assert window.controls.edits() == (first, second)
    # A stroke across both takes both.
    view.stroke_painted.emit(ERASE_EDITS, 0.01, [first.points[0], second.points[0]])
    _settle(window)
    assert window.controls.edits() == ()
    window.commands["erase_edits"].setChecked(False)
    assert view.brush()[0] is None


def test_the_eraser_finds_a_recolor_where_it_was_made_not_in_the_region_it_joined(window):
    from tessellatum.gui.preview_widget import ERASE_EDITS

    beside = _middle(window, COLORS[1])
    window.select_region(_region_of(window, COLORS[0]))
    window.edits.recolor_region(tuple(_color_at(window, beside)))  # the top left block joins the one beside it
    _settle(window)
    edit, = window.controls.edits()
    assert window.edits.region_at_point(edit.points[0]) == window.edits.region_at_point(beside)
    window.commands["erase_edits"].setChecked(True)
    window.preview.stroke_painted.emit(ERASE_EDITS, 0.01, [beside])
    assert window.controls.edits() == (edit,)  # painted over the region it joined, not where it was made
    window.preview.stroke_painted.emit(ERASE_EDITS, 0.01, [edit.points[0]])
    assert window.controls.edits() == ()


def test_the_region_tools_fold_to_icons_then_two_rows_on_a_narrow_canvas(window):
    from PySide6.QtWidgets import QWidget
    from tessellatum.gui.regions_island import RegionsIsland

    holder = QWidget()
    holder.resize(2000, 400)
    anchor_widget = QWidget(holder)
    island = RegionsIsland(window.commands, holder)
    island.follow(anchor_widget)
    holder.show()
    try:
        widths, states = [], []
        for width in (1900, None, 2):  # names; icons on one row (just short of the names' room); two rows
            anchor_widget.setGeometry(0, 0, widths[0] if width is None else width, 300)
            _app.processEvents()
            widths.append(island.width())
            states.append((island.named(), island.wrapped()))
            done = island.done_button.geometry().translated(island.done_button.parentWidget().pos())
            assert island.rect().contains(done)  # Done stays on the island
        assert states == [(True, False), (False, False), (False, True)]
        assert widths[0] > widths[1] > widths[2]
        anchor_widget.setGeometry(0, 0, 1900, 300)  # room again: one row, named
        _app.processEvents()
        assert island.named() and not island.wrapped() and island.width() == widths[0]
    finally:
        holder.close()
        holder.deleteLater()


def test_show_edits_outlines_the_edits_made_and_rings_those_not_made(window):
    def shown():
        return window.preview.overlay(main_window.ANNOTATION, "edits")

    window.select_region(_region_of(window, COLORS[0]))
    next(a for a in _menu_actions(window.recolor_menu)[:-1] if a.isEnabled()).trigger()
    _settle(window)
    recolor, = window.controls.edits()
    inside = _middle(window, COLORS[2])
    window.controls.set_edits((recolor, RegionEdit(MERGE, (inside, inside))), "Merge Regions")  # one region: not made
    window.pages.generate_preview()
    _settle(window)
    assert window.edits.edit_marks() == (0, 0) and shown() is None  # only while the region tools are on
    window.edits.region_tools_on()
    assert window.commands["show_edits"].isChecked() and window.edits.edit_marks() == (1, 1)
    image = shown().pixmap().toImage()
    w, h = window.current_page.model.region_id_map.shape[::-1]
    footprint = window.current_page.model.edit_footprints[0]
    whole = np.zeros((h, w), dtype=bool)
    footprint.paint(whole)
    ys, xs = np.nonzero(whole)
    assert image.pixelColor(int(xs[len(xs) // 2]), int(ys[len(ys) // 2])).alpha() > 0  # the recolored region
    x, y = (int(v * s) for v, s in zip(_middle(window, COLORS[3]), (w, h)))
    assert image.pixelColor(x, y).alpha() == 0  # a region not edited
    assert len(window.preview.marks("edits")) == 2  # the ring, light under the accent
    assert "one region" in window.edits.edit_mark_text(*inside) and window.edits.edit_mark_text(*_middle(window, COLORS[3])) is None
    window.commands["show_edits"].setChecked(False)
    assert window.edits.edit_marks() == (0, 0) and shown() is None and window.preview.marks("edits") == []
    window.commands["show_edits"].setChecked(True)
    window.undo()  # the merge not made goes; its ring with it
    assert window.edits.edit_marks() == (1, 0)
    window.edits.region_tools_off()
    assert shown() is None and window.preview.marks("edits") == []


def test_a_split_line_shows_the_parts_it_would_make_as_it_is_drawn(window):
    ids = window.current_page.model.region_id_map
    size = ids.shape[::-1]
    ys, xs = np.nonzero(ids == _region_of(window, COLORS[2]))
    x, top, bottom = int(np.median(xs)), int(ys.min()), int(ys.max())
    view = window.preview
    window.commands["split_region"].setChecked(True)

    def shown_soon():
        """Wait for the preview's timer to fire, however slow the machine: a fixed wait failed on a CI runner."""
        for _ in range(500):
            if not window.edits._split_timer.isActive():
                return
            QTest.qWait(10)
        raise AssertionError("the split preview's timer never fired")

    def drawn(points):
        view.line_moved.emit(points)
        shown_soon()

    drawn([point_of((x, max(top - 3, 0)), size), point_of((x, (top + bottom) // 2), size)])
    assert not window.edits.split_preview_shown() and not view.line_refused()  # not across the region yet: nothing
    drawn([point_of((x, max(top - 3, 0)), size), point_of((x, min(bottom + 3, size[1] - 1)), size)])
    assert window.edits.split_preview_shown() and not view.line_refused()
    image = view.overlay(main_window.ANNOTATION, "splitting").pixmap().toImage()
    assert image.width() <= int(xs.max() - xs.min()) + 1  # over the region's box alone
    # A line just inside its edge would leave a sliver: refused, shown red, nothing tinted.
    left, right = int(xs.min()), int(xs.max())
    drawn([point_of((max(left - 3, 0), top + 1), size), point_of((min(right + 3, size[0] - 1), top + 1), size)])
    assert not window.edits.split_preview_shown() and view.line_refused()
    view.line_moved.emit(None)  # the line ends: nothing left
    assert not window.edits.split_preview_shown() and not view.line_refused()
    assert window.controls.edits() == ()  # drawing alone edits nothing
    # Drawn on the canvas, then dropped with Esc: the parts showed, and nothing is left.
    start, end = (x / size[0], 0.0), (x / size[0], min(bottom + 3, size[1] - 1) / size[1])
    QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, _on_canvas(window, start))
    for step in range(1, 11):
        at = (start[0], start[1] + (end[1] - start[1]) * step / 10)
        QTest.mouseMove(view.viewport(), _on_canvas(window, at))
    shown_soon()
    assert window.edits.split_preview_shown()
    QTest.keyClick(view.viewport(), Qt.Key_Escape)
    assert not window.edits.split_preview_shown() and not view.line_refused()
    QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, _on_canvas(window, end))
    assert window.controls.edits() == ()


def test_holding_the_key_shows_the_page_without_its_edits(window):
    from tessellatum.gui.preview_widget import WITHOUT_EDITS, pil_to_qimage

    view, command = window.preview, window.commands["without_edits"]
    QTest.keyPress(view, Qt.Key_Backslash)  # no edits: nothing happens
    assert not command.isChecked() and not command.isEnabled() and view.view() != WITHOUT_EDITS
    QTest.keyRelease(view, Qt.Key_Backslash)
    window.select_region(_region_of(window, COLORS[0]))
    next(a for a in _menu_actions(window.recolor_menu)[:-1] if a.isEnabled()).trigger()
    _settle(window)
    assert command.isEnabled()
    edited = window.current_page
    QTest.keyPress(view, Qt.Key_Backslash)
    _settle(window)  # made once
    assert command.isChecked() and window.edits.without_edits_shown()
    assert window.current_page is edited  # shown, not made the page
    QTest.keyRelease(view, Qt.Key_Backslash)
    assert not command.isChecked() and not window.edits.without_edits_shown() and view.view() == main_window.Version.PAGE
    assert WITHOUT_EDITS not in view.views()
    # The second time it is kept with the results: shown at once. The command does the same.
    command.setChecked(True)
    assert window.edits.without_edits_shown() and window.jobs.is_idle()
    shown = view._previews[WITHOUT_EDITS].copy()
    command.setChecked(False)
    assert not window.edits.without_edits_shown()
    # The page without edits is the page made without them.
    window.controls.set_edits((), "Clear Region Edits")
    window.pages.generate_preview()
    _settle(window)
    assert shown == pil_to_qimage(window.current_page.image(main_window.Version.PAGE))
    assert not command.isEnabled()


def _open_repeated(window, tmp_path):
    """Blocks as the fixture's, but the first color three times (top left, top right, bottom right): one legend color
    in regions apart."""
    layout = [COLORS[0], COLORS[1], COLORS[0], COLORS[3], COLORS[4], COLORS[0]]
    picture = np.zeros((120, 180, 3), dtype=np.uint8)
    for index, color in enumerate(layout):
        x, y = (index % 3) * 60, (index // 3) * 60
        picture[y: y + 60, x: x + 60] = color
    path = tmp_path / "repeated.png"
    Image.fromarray(picture).save(path)
    window.files.open_path(path)
    window.pages.generate_preview()
    _settle(window)
    return [((column + 0.5) / 3, (row + 0.5) / 2) for row in range(2) for column in range(3)]  # each block's middle


def _colors_of(window, points):
    return [tuple(int(v) for v in _color_at(window, point)) for point in points]


def test_shift_click_with_recolor_paints_every_region_of_the_color(window, tmp_path):
    from tessellatum.core.edits import CHANGE_COLOR

    points = _open_repeated(window, tmp_path)
    colors = _colors_of(window, points)
    assert colors[0] == colors[2] == colors[5] and len(set(colors)) == 4
    window.commands["recolor_tool"].setChecked(True)
    window.edits.set_paint((200, 30, 160))
    viewport = window.preview.viewport()
    at = _on_canvas(window, points[2])
    QTest.mousePress(viewport, Qt.LeftButton, Qt.ShiftModifier, at)
    model = window.current_page.model
    assert window.edits.changing() == int(model.region_color[window.edits.region_at_point(points[2])])
    assert window.edits.painting() is None and window.preview.overlay(main_window.ANNOTATION, "painting") is not None
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.ShiftModifier, at)
    assert window.edits.changing() is None
    _settle(window)
    edit, = window.controls.edits()
    assert edit.kind == CHANGE_COLOR and edit.rgb == (200, 30, 160) and window.history.undo_text() == "Change Color"
    after = _colors_of(window, points)
    assert after[0] == after[2] == after[5] == (200, 30, 160)
    assert [after[i] for i in (1, 3, 4)] == [colors[i] for i in (1, 3, 4)]
    window.undo()
    _settle(window)
    assert window.controls.edits() == () and _colors_of(window, points) == colors
    # On a region of the color painted with already: nothing to change.
    window.edits.set_paint(colors[1])
    QTest.mouseClick(viewport, Qt.LeftButton, Qt.ShiftModifier, _on_canvas(window, points[1]))
    _settle(window)
    assert window.edits.changing() is None and window.controls.edits() == ()
    # Esc drops it.
    QTest.mousePress(viewport, Qt.LeftButton, Qt.ShiftModifier, at)
    assert window.edits.changing() is not None
    QTest.keyClick(viewport, Qt.Key_Escape)
    assert window.edits.changing() is None and window.preview.overlay(main_window.ANNOTATION, "painting") is None
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.ShiftModifier, at)
    _settle(window)
    assert window.controls.edits() == ()


def test_shift_drag_with_merge_joins_a_whole_color_to_another_anywhere(window, tmp_path):
    from tessellatum.core.edits import MERGE_COLORS

    points = _open_repeated(window, tmp_path)
    colors = _colors_of(window, points)
    legend = len(window.current_page.palette_rgb)
    window.commands["merge_tool"].setChecked(True)
    viewport = window.preview.viewport()
    start, same, apart = (_on_canvas(window, points[i]) for i in (0, 2, 4))
    source, target = window.edits.region_at_point(points[0]), window.edits.region_at_point(points[4])

    def overlay(name):
        return window.preview.overlay(main_window.ANNOTATION, name)

    # Over a region of its own color: nothing to join, and no refusal either.
    QTest.mousePress(viewport, Qt.LeftButton, Qt.ShiftModifier, start)
    assert overlay("merging") is not None
    QTest.mouseMove(viewport, same)
    assert window.edits.merging() == (source, None) and window.preview.tool_cursor() is None
    assert overlay("merge target") is None
    # Over a region it doesn't touch: its color is pointed out, and dropping there merges the whole color into it.
    QTest.mouseMove(viewport, apart)
    assert window.edits.merging() == (source, target) and window.preview.tool_cursor() == Qt.PointingHandCursor
    assert overlay("merge target") is not None and window.edits.hint() == (None, 0)
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.ShiftModifier, apart)
    assert window.edits.merging() == (None, None) and overlay("merge target") is None and overlay("merging") is None
    _settle(window)
    edit, = window.controls.edits()
    assert edit.kind == MERGE_COLORS and window.history.undo_text() == "Merge Colors"
    after = _colors_of(window, points)
    assert after[0] == after[2] == after[5] == after[4] == colors[4]
    assert len(window.current_page.palette_rgb) == legend - 1
    window.undo()
    _settle(window)
    assert window.controls.edits() == () and _colors_of(window, points) == colors
    # Esc drops a Shift-drag too.
    QTest.mousePress(viewport, Qt.LeftButton, Qt.ShiftModifier, start)
    QTest.mouseMove(viewport, apart)
    QTest.keyClick(viewport, Qt.Key_Escape)
    assert window.edits.merging() == (None, None) and overlay("merge target") is None
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.ShiftModifier, apart)
    _settle(window)
    assert window.controls.edits() == ()
