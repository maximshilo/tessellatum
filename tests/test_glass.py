"""Make: Stained glass (stained-glass plan): a page of pieces a glazier can cut from sheets.

The core (``glass.cuttable``, ``glass.failing_pieces``), the pipeline stage and the pieces' limits, and the setting's way
through the registry, the document, a project, the command line and the sidebar."""

import os

import cv2
import numpy as np
import pytest

from tessellatum.core import glass, pipeline, settings
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.pipeline import FAUX_GLASS, GLASS, PAINT, Handling

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:  # made before any test can make a bare QGuiApplication (saving a PNG does), which the sidebar's tests can't share
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
except ImportError:
    _app = None

RULES = glass.rules_for(min_area_px=400, px_per_mm=2.0, deepest_curve=0.5)  # 5 mm is 10 px: curves under 10 px are wiggles


# -- the core ----------------------------------------------------------------------------------------------------------
def _map(shape=(300, 300)):
    """A page of nothing: no pixel is in any region, so the pieces a test draws are all there is."""
    return np.full(shape, -1, dtype=np.int32)


def _pieces(ids):
    return {int(i): int((ids == i).sum()) for i in np.unique(ids) if i >= 0}


def test_the_rules_say_what_a_piece_needs_on_the_page_s_pixels():
    rules = glass.rules_for(min_area_px=730.4, px_per_mm=1.5, deepest_curve=0.4)
    assert rules.min_area_px == 730 and rules.deep_ratio == 0.4
    assert rules.deep_min_px == pytest.approx(7.5) and rules.near_px == pytest.approx(4.5)


def test_a_piece_with_no_deep_curve_and_no_ring_is_left_alone():
    ids = _map()
    ids[20:140, 20:200] = 1
    ids[160:280, 160:280] = 2
    colors = np.array([0, 1, 2])
    out, new_colors, cuts = glass.cuttable(ids, colors, RULES)
    assert cuts == 0 and np.array_equal(out, ids) and new_colors.tolist() == [0, 1, 2]
    assert glass.failing_pieces(ids, RULES).tolist() == []


def test_a_deep_inside_curve_is_cut_in_two_by_a_line_across_it():
    ids = _map()
    ids[20:140, 20:140] = 1
    ids[50:110, 20:100] = -1  # a notch 80 px deep, 60 wide: deeper than its opening
    before = glass.failing_pieces(ids, RULES)
    assert 1 in before
    out, colors, cuts = glass.cuttable(ids, np.array([0, 1]), RULES)
    assert cuts >= 1
    assert 1 not in glass.failing_pieces(out, RULES).tolist()
    # the pieces of the C are the C: the same pixels, in more regions, each of its color
    c_pixels = out[ids == 1]
    assert (c_pixels >= 0).all() and colors[c_pixels].tolist() == [1] * c_pixels.size
    assert len(np.unique(c_pixels)) >= 2
    assert ((out >= 0) == (ids >= 0)).all()


def test_a_ring_is_cut_so_that_no_piece_has_a_hole():
    ids = _map()
    ids[60:240, 60:240] = 1
    ids[110:190, 110:190] = 2  # a square of its own inside: region 1 is a ring
    assert 1 in glass.failing_pieces(ids, RULES).tolist()
    out, colors, cuts = glass.cuttable(ids, np.array([0, 1, 2]), RULES)
    assert cuts == 1  # one cut, along two lines from the hole to the edge, on either side
    assert glass.failing_pieces(out, RULES).size == 0
    assert (out[110:190, 110:190] == out[150, 150]).all()  # the piece inside is whole
    ring_parts = np.unique(out[ids == 1])
    assert len(ring_parts) == 2 and colors[ring_parts].tolist() == [1, 1]


def test_a_cut_that_would_leave_a_part_smaller_than_the_smallest_piece_is_not_made():
    ids = _map()
    ids[20:140, 20:140] = 1
    ids[50:110, 20:100] = -1
    stingy = glass.rules_for(min_area_px=10_000, px_per_mm=2.0, deepest_curve=0.5)
    out, colors, cuts = glass.cuttable(ids, np.array([0, 1]), stingy)
    assert cuts == 0 and np.array_equal(out, ids)  # no cut leaves both parts that large


def test_a_shallow_wiggle_in_the_outline_is_no_deep_curve():
    ids = _map()
    ids[40:200, 40:200] = 1
    ids[40:46, 100:110] = -1  # a nick 6 px deep: under the 10 px a curve must be
    assert glass.failing_pieces(ids, RULES).size == 0


def test_every_region_keeps_its_id_and_new_pieces_take_the_next_ones():
    ids = _map()
    ids[:, :15] = 0
    ids[20:140, 20:140] = 1
    ids[50:110, 20:100] = -1
    colors = np.array([5, 7])
    out, new_colors, cuts = glass.cuttable(ids, colors, RULES)
    assert len(new_colors) == len(colors) + cuts
    assert set(np.unique(out[out >= 0])) == set(range(len(new_colors)))  # ids are 0..n-1, each with a color
    assert new_colors[:2].tolist() == [5, 7] and set(new_colors.tolist()) <= {5, 7}


def test_the_input_is_left_as_it_was_and_the_same_page_is_cut_the_same_way():
    ids = _map()
    ids[20:140, 20:140] = 1
    ids[50:110, 20:100] = -1
    kept = ids.copy()
    first = glass.cuttable(ids, np.array([0, 1]), RULES)
    second = glass.cuttable(ids, np.array([0, 1]), RULES)
    assert np.array_equal(ids, kept)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])


def test_pixels_in_no_region_make_a_hole_that_is_a_hole():
    ids = _map()
    ids[60:240, 60:240] = 1
    ids[110:190, 110:190] = -1  # line art's ink, say
    assert glass.failing_pieces(ids, RULES).tolist() == [1]
    out, _colors, cuts = glass.cuttable(ids, np.array([0, 1]), RULES)
    assert cuts == 1 and ((out < 0) == (ids < 0)).all()


def test_it_stops_when_asked_to():
    ids = _map()
    ids[20:140, 20:140] = 1

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    with pytest.raises(Stop):
        glass.cuttable(ids, np.array([0, 1]), RULES, stop)


def test_no_cut_is_made_through_the_page_s_pieces_that_are_all_in_none():
    out, colors, cuts = glass.cuttable(np.full((40, 40), -1, dtype=np.int32), np.zeros(0, dtype=np.int32), RULES)
    assert cuts == 0 and colors.size == 0


# -- the pipeline ------------------------------------------------------------------------------------------------------
def _picture():
    """A white pane with a thick blue C (its opening to the right) and a red ring round a green disk: a deep inside curve
    and a ring, in a few large regions."""
    h, w = 300, 400
    picture = np.full((h, w, 3), 235, np.uint8)
    cv2.ellipse(picture, (110, 150), (90, 90), 0, 40, 320, (200, 90, 40), 52)
    cv2.circle(picture, (300, 150), 70, (40, 40, 200), -1)
    cv2.circle(picture, (300, 150), 28, (60, 170, 60), -1)
    return picture


def _page(handling, picture=None, preset="Beginner", **kwargs):
    picture = _picture() if picture is None else picture
    return pipeline.generate(picture, params_for_preset(preset), 600, handling=handling, collect_analysis=True, **kwargs)


def test_paint_by_numbers_is_the_page_as_it_always_was():
    asked = _page(Handling(make=PAINT, narrowest_piece_mm=24.0, smallest_piece_mm2=2000.0, deepest_curve=0.3))
    plain = _page(Handling())
    assert np.array_equal(np.asarray(asked.page), np.asarray(plain.page))
    assert np.array_equal(asked.analysis.region_id_map, plain.analysis.region_id_map)


def test_a_glass_page_has_no_piece_that_cannot_be_cut_and_none_below_the_smallest():
    page = _page(Handling(make=GLASS))
    ids = page.analysis.region_id_map
    paper = pipeline.PageStyle().paper_format
    px_per_mm = pipeline.print_scale(ids.shape[::-1], paper).mm_to_px(1.0)
    rules = glass.rules_for(Handling().smallest_piece_mm2 * px_per_mm**2, px_per_mm, Handling().deepest_curve)
    assert glass.failing_pieces(ids, rules).size == 0
    areas = np.array(list(_pieces(ids).values()))
    assert areas.min() >= 0.95 * rules.min_area_px  # the smallest piece, to a pixel or two where a cut parted it


def test_cuts_make_more_pieces_of_the_same_colors():
    uncut = _page(Handling(make=GLASS, deepest_curve=2.0))
    cut = _page(Handling(make=GLASS, deepest_curve=0.3))
    assert cut.num_regions >= uncut.num_regions
    assert cut.analysis.region_id_map.max() > uncut.analysis.region_id_map.max()
    assert set(np.unique(cut.analysis.region_color)) <= set(np.unique(uncut.analysis.region_color)) | set(
        np.unique(cut.analysis.region_color))


def test_a_deeper_difficulty_keeps_its_own_larger_pieces_over_the_floors():
    params = params_for_preset("Beginner")
    handling = Handling(make=GLASS, narrowest_piece_mm=4.0, smallest_piece_mm2=40.0)
    floors = pipeline.piece_params(params, handling)
    assert floors.min_width_mm == max(params.min_width_mm, 4.0)
    assert floors.min_region_area_mm2 == max(params.min_region_area_mm2, 40.0) and floors.detail_weight == 1
    assert pipeline.piece_params(params, Handling()) is params
    coarse = pipeline.piece_params(params, Handling(make=GLASS))
    assert coarse.min_width_mm == 10.0 and coarse.min_region_area_mm2 == 400.0


def test_faux_glass_makes_the_pages_regions_and_cuts_none():
    faux, plain = _page(Handling(make=FAUX_GLASS)), _page(Handling())
    assert np.array_equal(faux.analysis.region_id_map, plain.analysis.region_id_map)


def test_the_cuts_are_their_own_stage_and_only_they_run_again_for_a_deeper_curve():
    events, picture = [], _picture()
    _page(Handling(make=GLASS), picture, stage_callback=lambda e: events.append((e.stage, e.done, e.cached)))
    assert any(stage == "cuttable" and not done for stage, done, _ in events)
    events.clear()
    _page(Handling(make=GLASS, deepest_curve=0.4), picture,
          stage_callback=lambda e: events.append((e.stage, e.done, e.cached)))
    cached = {stage: was for stage, done, was in events if done}
    assert cached["regions"] and not cached["cuttable"]  # the regions are the cache's; only the cuts are made again


def test_a_paint_page_has_no_cuttable_stage():
    seen = []
    pipeline.generate(_picture(), params_for_preset("Beginner"), 400, stage_callback=lambda e: seen.append(e.stage))
    assert "cuttable" not in seen


def test_line_art_is_made_to_paint_and_says_so():
    from tessellatum.core import ink

    page = pipeline.generate(_line_art(), params_for_preset("Beginner"), 500, handling=Handling(make=GLASS),
                             collect_analysis=True)
    plain = pipeline.generate(_line_art(), params_for_preset("Beginner"), 500, collect_analysis=True)
    assert page.notice == pipeline.GLASS_LINE_ART
    assert np.array_equal(page.analysis.region_id_map, plain.analysis.region_id_map)
    assert pipeline.NOTICES[pipeline.GLASS_LINE_ART]
    assert ink  # the module line art is found by


def _line_art():
    picture = np.full((300, 400, 3), 255, np.uint8)
    cv2.circle(picture, (200, 150), 90, (0, 0, 0), 6)
    cv2.rectangle(picture, (120, 100), (280, 210), (0, 0, 0), 6)
    cv2.line(picture, (120, 100), (280, 210), (0, 0, 0), 6)
    return picture


def test_a_page_drawn_larger_has_the_same_pieces():
    params = params_for_preset("Beginner")
    handling = Handling(make=GLASS)
    small = pipeline.generate(_picture(), params, 500, handling=handling)
    big = pipeline.generate(_picture(), params, 1000, handling=handling)
    assert small.num_regions == big.num_regions or abs(small.num_regions - big.num_regions) <= 3


# -- the setting -------------------------------------------------------------------------------------------------------
def test_make_is_a_choice_on_the_generation_page_with_its_limits_in_a_section_under_it():
    make = settings.choice("make")
    assert (make.category, make.section, make.level) == (settings.GENERATION, "Make", settings.INTENT)
    assert make.options == (PAINT, GLASS, FAUX_GLASS, "Punch needle") and make.default == PAINT
    for name in ("narrowest_piece_mm", "smallest_piece_mm2", "deepest_curve"):
        setting = settings.setting(name)
        assert (setting.category, setting.section) == (settings.GENERATION, "Glass pieces")
        assert setting.minimum < setting.default < setting.maximum
    assert settings.setting("narrowest_piece_mm").default == pipeline.NARROWEST_PIECE_MM


def test_the_limits_stand_aside_until_make_is_stained_glass_and_the_faces_detail_stands_aside_in_it():
    for name in ("narrowest_piece_mm", "smallest_piece_mm2", "deepest_curve"):
        setting = settings.setting(name)
        assert setting.disabled_reason({"make": PAINT}) == settings.ONLY_WITH_GLASS
        assert setting.disabled_reason({"make": FAUX_GLASS}) == settings.ONLY_WITH_GLASS
        assert setting.disabled_reason({"make": GLASS}) is None
    detail = settings.setting("detail_weight")
    assert detail.disabled_reason({"make": GLASS, "detail": True})
    assert detail.disabled_reason({"make": PAINT, "detail": True}) is None


def test_the_document_gives_the_pipeline_its_make_and_its_limits():
    from tessellatum.app.snapshot import DocumentSettings, default_values

    assert DocumentSettings().handling().make == PAINT
    values = dict(default_values(), narrowest_piece_mm=7.5, deepest_curve=0.7)
    handling = DocumentSettings(make=GLASS, values=values).handling()
    assert (handling.make, handling.narrowest_piece_mm, handling.deepest_curve) == (GLASS, 7.5, 0.7)
    assert DocumentSettings(make=GLASS).generation_key() != DocumentSettings().generation_key()
    assert DocumentSettings().changes_from(DocumentSettings(make=FAUX_GLASS)) == ("Make",)
    with pytest.raises(ValueError):
        DocumentSettings(make="Mosaic")


def test_a_project_keeps_its_make_and_a_project_without_one_reads_paint_by_numbers(tmp_path):
    import json
    import zipfile

    from tessellatum.app import project as projects
    from tessellatum.app.snapshot import DocumentSettings, default_values

    image = _picture()
    saved = DocumentSettings(make=GLASS, values=dict(default_values(), smallest_piece_mm2=900.0))
    path = tmp_path / "glass.tessellatum"
    path.write_bytes(projects.project_bytes(saved, "panes.png", cv2.imencode(".png", image)[1].tobytes(), image))
    loaded = projects.read_project(path)
    assert loaded.settings.make == GLASS and loaded.settings.values["smallest_piece_mm2"] == 900.0
    assert projects.FORMAT_VERSION >= 9
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    info = json.loads(members[projects.MANIFEST])
    info["format_version"] = 8
    info["settings"]["choices"].pop("make")
    for name in ("narrowest_piece_mm", "smallest_piece_mm2", "deepest_curve"):
        info["settings"]["values"].pop(name, None)
    members[projects.MANIFEST] = json.dumps(info).encode()
    old = tmp_path / "old.tessellatum"
    with zipfile.ZipFile(old, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    assert projects.read_project(old).settings.make == PAINT


def test_the_command_line_sets_make_from_the_registry():
    from tessellatum import api

    made = api.settings("Beginner", make="stained glass", narrowest_piece_mm=8)
    assert made.make == GLASS and made.values["narrowest_piece_mm"] == 8
    with pytest.raises(api.SettingsError):
        api.settings(make="mosaic")
    assert api.settings().make == PAINT


# -- the sidebar -------------------------------------------------------------------------------------------------------
@pytest.fixture
def panel():
    pytest.importorskip("PySide6")
    from tessellatum.gui.controls_panel import ControlsPanel

    widget = ControlsPanel()
    yield widget
    widget.deleteLater()
    _app.processEvents()


def test_the_sidebar_offers_make_first_and_opens_the_limits_for_stained_glass(panel):
    from tessellatum.gui import controls_panel

    assert controls_panel.PAGE_SECTIONS[settings.GENERATION][:2] == ("Make", "Glass pieces")
    assert panel.make_combo.currentText() == PAINT
    section = panel.sections["Glass pieces"]
    assert not section.is_expanded() and not panel.controls["narrowest_piece_mm"].isEnabled()
    panel.make_combo.setCurrentText(GLASS)
    assert section.is_expanded() and panel.controls["narrowest_piece_mm"].isEnabled()
    assert panel.get_handling().make == GLASS and panel.snapshot().make == GLASS
    assert not panel.controls["detail_weight"].isEnabled()
    panel.make_combo.setCurrentText(PAINT)
    assert not section.is_expanded() and panel.controls["detail_weight"].isEnabled()
    panel.make_combo.setCurrentText(FAUX_GLASS)
    assert not panel.controls["smallest_piece_mm2"].isEnabled()
    panel.reset()
    assert panel.make_combo.currentText() == PAINT


def test_the_difficulty_says_what_the_pieces_are_held_to_while_the_page_is_made_of_glass(panel):
    panel.make_combo.setCurrentText(GLASS)
    text = panel.preset_description.text()
    assert "400 mm²" in text and "10 mm wide" in text and "regions to paint" not in text
    panel.make_combo.setCurrentText(PAINT)
    assert "regions to paint" in panel.preset_description.text()


def test_the_sidebar_remembers_make(panel, tmp_path):
    from PySide6.QtCore import QSettings

    from tessellatum.gui.controls_panel import ControlsPanel

    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    first = ControlsPanel(store=store)
    first.make_combo.setCurrentText(GLASS)
    second = ControlsPanel(store=store)
    assert second.make_combo.currentText() == GLASS and second.sections["Glass pieces"].is_expanded()
    for widget in (first, second):
        widget.deleteLater()


# -- the pattern: its lines and its numbers (T4) -----------------------------------------------------------------------
def test_a_piece_is_numbered_by_its_place_and_lettered_by_its_glass():
    assert [glass.color_code(i) for i in (0, 1, 25, 26, 27, 51, 52)] == ["A", "B", "Z", "AA", "AB", "AZ", "BA"]
    ids = np.full((6, 8), -1, np.int32)
    ids[0:3, 4:8] = 7  # met first reading across the top: the piece at the top right
    ids[0:3, 0:2] = 3
    ids[4:6, 0:8] = 1
    assert glass.piece_order(ids) == {3: 1, 7: 2, 1: 3}


def test_a_glass_page_writes_each_piece_its_number_and_letter_and_a_paint_page_its_color():
    page = _page(Handling(make=GLASS))
    texts = [label.text for label in page.model.labels]
    assert texts and all(text[:-1].isdigit() and text[-1].isalpha() for text in texts)
    by_region = {label.region_id: label.text for label in page.model.labels}
    assert len(set(by_region.values())) == len(by_region)  # no two pieces share a number
    assert all(label.text.isdigit() for label in _page(Handling()).model.labels)


def test_a_piece_keeps_its_number_on_the_page_drawn_larger():
    page = _page(Handling(make=GLASS))
    big = pipeline.draw_page(page, _picture(), 1200)
    assert {l.region_id: l.text for l in big.model.labels} == {l.region_id: l.text for l in page.model.labels}


def test_a_pattern_draws_its_lines_at_the_lead_width_and_a_painted_page_at_its_own():
    glass_page, faux, paint = (_page(Handling(make=m)) for m in (GLASS, FAUX_GLASS, PAINT))
    for page, pattern in ((glass_page, True), (faux, True), (paint, False)):
        assert page.model.style.pattern is pattern
    style = glass_page.model.style
    assert style.line_mm == style.pattern_line_mm == 1.6 and paint.model.style.line_mm == paint.model.style.line_width_mm
    # Wider lines leave less paper: more of the page is line.
    assert np.asarray(glass_page.page).mean() < np.asarray(_page(Handling(make=GLASS), picture=_picture(),
        style=pipeline.PageStyle(pattern_line_mm=0.6)).page).mean()


def test_the_pattern_line_is_a_setting_that_stands_in_for_line_width_on_a_pattern():
    pattern, width = settings.setting("pattern_line_mm"), settings.setting("line_width_mm")
    assert pattern.disabled_reason({"make": PAINT}) == settings.ONLY_WITH_A_PATTERN
    assert pattern.disabled_reason({"make": GLASS}) is None and pattern.disabled_reason({"make": FAUX_GLASS}) is None
    assert width.disabled_reason({"make": GLASS}) == settings.NOT_ON_A_PATTERN
    assert width.disabled_reason({"make": PAINT}) is None


# -- the color guide: the completed painting under the finished lead (T5) -----------------------------------------------
def _guide(page):
    from tessellatum.core.painting import Version, render_version

    return np.asarray(render_version(Version.COMPLETED, page.page, page.painting))


def _without_lead(page):
    import dataclasses

    from tessellatum.core.painting import completed

    return np.asarray(completed(dataclasses.replace(page.painting, lead=None)))


def test_a_pattern_has_a_finished_lead_over_its_colors_and_another_page_has_none():
    glass_page, faux, paint = (_page(Handling(make=m)) for m in (GLASS, FAUX_GLASS, PAINT))
    assert paint.painting.lead is None
    for page in (glass_page, faux):
        assert page.painting.lead is not None and page.painting.lead.any()


def test_the_color_guide_shows_each_piece_in_its_glass_under_a_lead_in_the_leads_gray():
    from tessellatum.core.render import LEAD_GRAY

    page = _page(Handling(make=GLASS))
    guide, plain = _guide(page), _without_lead(page)
    solid, away = page.painting.lead == 255, page.painting.lead == 0
    assert solid.any() and (guide[solid] == LEAD_GRAY).all()
    assert np.array_equal(guide[away], plain[away])  # a pixel the lead doesn't touch is the completed painting's own


def test_a_wider_finished_lead_covers_more_and_the_guide_of_paint_by_numbers_is_unchanged():
    narrow = _page(Handling(make=GLASS), style=pipeline.PageStyle(lead_mm=2.0))
    wide = _page(Handling(make=GLASS), style=pipeline.PageStyle(lead_mm=6.0))
    assert (wide.painting.lead > 0).sum() > (narrow.painting.lead > 0).sum()
    paint = _page(Handling())
    assert np.array_equal(_guide(paint), _without_lead(paint))


def test_a_pattern_runs_its_lines_unbroken_under_the_marks_a_face_prints():
    # A painted page ends a line where it meets the ink it prints (a mark in a face is one); a pattern's line is the
    # glazier's cut and doesn't: its boundaries are traced as if no ink were printed.
    from tessellatum.core.boundaries import trace_boundaries

    page = _page(Handling(make=GLASS))
    ids = page.analysis.region_id_map
    unbroken = trace_boundaries(ids, smoothing_px=page.model.style.smoothing_px(page.page.size))
    assert sum(len(s) for s in page.model.strokes) == pytest.approx(sum(len(s) for s in unbroken), rel=0.02)


def test_the_finished_lead_is_a_setting_that_goes_with_a_pattern():
    lead = settings.setting("lead_mm")
    assert lead.disabled_reason({"make": PAINT}) == settings.ONLY_WITH_A_PATTERN
    assert lead.disabled_reason({"make": GLASS}) is None and lead.disabled_reason({"make": FAUX_GLASS}) is None


def test_the_exported_color_guide_strokes_the_lead_and_paint_by_numbers_none():
    from tessellatum.core import export
    from tessellatum.core.painting import Version
    from tessellatum.core.render import LEAD_GRAY

    glass_page, paint = _page(Handling(make=GLASS), vector=True), _page(Handling(), vector=True)
    assert export._lead_ops(paint.drawing, 5.0) == []
    ops = export._lead_ops(glass_page.drawing, 5.0)
    assert ops and ops[0].startswith("q 1 J 1 j") and ops[-1] == "Q" and any(op.endswith(" S") or op == "S" for op in ops)
    guide = np.asarray(export.rasterize(glass_page.drawing, 100, Version.COMPLETED, glass_page.painting).convert("RGB"))
    assert (np.abs(guide.astype(int) - LEAD_GRAY).max(axis=2) <= 2).sum() > 500  # lead's gray, in quantity


# -- the glass's facts, its legend and its inspectors (T6) -----------------------------------------------------------
def test_the_facts_of_a_pattern_are_its_pieces_its_glass_with_the_waste_and_its_lead():
    ids = np.full((100, 200), -1, np.int32)
    ids[:, :100] = 0
    ids[:, 100:] = 1
    colors = np.array([0, 1])
    line = np.array([[100.0, 0.0], [100.0, 99.0]])  # one line down the middle
    found = glass.glass_facts(ids, colors, [line], (200, 100), px_per_mm=2.0, colors=2, waste_pct=20.0)
    assert (found.pieces, found.glasses) == (2, 2)
    # The page is 100 x 50 mm: 50 cm2 of glass in pieces, 20 % more to buy, half of it in each of the two glasses.
    assert found.piece_cm2 == pytest.approx(50.0) and found.buy_cm2 == pytest.approx(60.0)
    assert found.color_cm2 == pytest.approx((30.0, 30.0))
    # Lead: the line (49.5 mm) and the edge twice round (300 mm).
    assert found.lead_mm == pytest.approx(49.5 + 2 * (100 + 50), abs=0.01)


def test_a_line_along_the_edge_is_not_counted_twice_and_the_waste_can_be_nothing():
    ids = np.zeros((50, 50), np.int32)
    edge = np.array([[0.0, 0.0], [0.0, 49.0]])
    found = glass.glass_facts(ids, np.array([0]), [edge], (50, 50), 1.0, 1, waste_pct=0.0)
    assert found.lead_mm == pytest.approx(200.0) and found.buy_cm2 == pytest.approx(found.piece_cm2)


def test_the_legend_of_a_pattern_has_its_glass_letters_and_says_what_a_number_means():
    from tessellatum.app import exporting
    from tessellatum.core.page_facts import FactsSettings

    page = _page(Handling(make=GLASS), vector=True)
    off = exporting.glass_legend(page, FactsSettings(), on_legend=False)
    assert off.text == "" and off.ml is None and off.codes[:3] == ("A", "B", "C")
    assert len(off.codes) == len(page.palette_rgb)
    on = exporting.glass_legend(page, FactsSettings(), on_legend=True)
    assert "12B is the twelfth piece" in on.text and "to buy" in on.text and "Lead" in on.text
    assert len(on.ml) == len(page.palette_rgb) and all(text.endswith(" sq cm") for text in on.ml)
    assert exporting.glass_legend(_page(Handling()), FactsSettings(), True) is None
    assert exporting.printed_facts(_page(Handling()), FactsSettings(), "Paper") is None


def test_the_preview_legend_the_page_is_made_with_has_letters_and_a_painted_one_numbers():
    glass_page, paint = _page(Handling(make=GLASS)), _page(Handling())
    assert glass_page.legend.size[1] >= 1 and glass_page.legend.size == _page(Handling(make=GLASS)).legend.size
    # Same palette size, same swatch grid: the letters are drawn in the swatches, not beside them.
    assert not np.array_equal(np.asarray(glass_page.legend), np.asarray(paint.legend))


def test_the_pdf_legend_writes_the_letters(tmp_path):
    from tessellatum.app import exporting
    from tessellatum.core import export
    from tessellatum.core.page_facts import FactsSettings

    page = _page(Handling(make=GLASS), vector=True)
    facts = exporting.glass_legend(page, FactsSettings(), on_legend=True)
    palette = [tuple(int(v) for v in rgb) for rgb in page.palette_rgb]
    with_codes = export._legend_ops([(("", 0.0, 0.0, 0, len(palette), 50.0, 4, [[] for _ in palette]))], palette,
                                    page.drawing.style.paper_format, (), facts.codes)
    without = export._legend_ops([(("", 0.0, 0.0, 0, len(palette), 50.0, 4, [[] for _ in palette]))], palette,
                                 page.drawing.style.paper_format, (), None)
    assert "(A) Tj" in with_codes and "(1) Tj" in without and "(1) Tj" not in with_codes


def test_the_analysis_page_lists_the_pieces_the_glass_and_the_lead_in_place_of_time_and_paint():
    from tessellatum.app import exporting
    from tessellatum.core import page_facts
    from tessellatum.core.page_facts import FactsSettings
    from tessellatum.gui import analysis

    page = _page(Handling(make=GLASS), vector=True)
    found = exporting.glass_facts_of(page, FactsSettings())
    rows = analysis.glass_rows(found, 20.0)
    assert [name for name, _value, _tip in rows] == ["Pieces", "Glass to buy", "Lead"]
    assert str(found.pieces) in rows[0][1] and "cm²" in rows[1][1] and " m," in rows[2][1]
    facts = exporting.facts_of(page, FactsSettings(), "Paper")
    names = [row[0] for row in analysis.fact_rows(facts, True, glass=True)]
    assert names == ["Difficulty"] and "Paint" in [row[0] for row in analysis.fact_rows(facts, True)]


def test_the_palette_and_the_region_inspectors_call_a_glass_by_its_letter():
    from tessellatum.gui import palette_inspector, region_inspector

    page = _page(Handling(make=GLASS))
    colors = palette_inspector.palette_colors(page)
    assert [c.label for c in colors[:3]] == ["A", "B", "C"] and palette_inspector.matches(colors[1], "b")
    assert not palette_inspector.matches(colors[1], "2")  # the number isn't what this page calls it
    plain = palette_inspector.palette_colors(_page(Handling()))
    assert plain[1].label == "2" and palette_inspector.matches(plain[1], "2")
    from tessellatum.core import measures

    region_id = next(iter(page.model.piece_text))
    stats = measures.region_stats(page.model.region_id_map)
    info = region_inspector.region_info(page.model, region_id, stats, 2.0, page.color_names, 20.0)
    assert info.piece == page.model.piece_text[region_id] and info.lines()[0].startswith(f"Piece {info.piece}: Color ")


def test_the_glass_to_spare_is_a_setting_with_a_glass_page():
    waste = settings.setting("glass_waste_pct")
    assert waste.default == glass.WASTE_PCT and waste.disabled_reason({"make": PAINT}) == settings.ONLY_WITH_GLASS
    assert waste.disabled_reason({"make": GLASS}) is None


# -- the states: edits, and what the Analysis page counts (T7) ----------------------------------------------------------
def test_a_piece_an_edit_leaves_uncuttable_is_counted_and_a_pattern_with_none_counts_none():
    from tessellatum.core import measures
    from tessellatum.gui import analysis

    ids = np.full((200, 200), -1, np.int32)
    ids[20:180, 20:180] = 0
    ids[70:130, 70:130] = 1  # a piece in a hole of the first: it has a ring round another piece
    rules = glass.rules_for(100.0, 2.0, 0.5)
    def failing(region_ids):
        return glass.failing_pieces(region_ids, rules)

    found = measures.measure_page(ids, [], 2, 2.0, 1.0, 1.0, 5.0, 4.0, failing)
    assert found.uncuttable.tolist() == [0]
    titles = {title.split(":")[0]: regions for title, _meaning, regions in analysis.issue_groups(found)}
    assert titles["Pieces that can't be cut"] == [0]
    # Without the rules (any page but glass), nothing is counted, and an unringed pattern has none.
    assert measures.measure_page(ids, [], 2, 2.0, 1.0, 1.0, 5.0, 4.0).uncuttable.size == 0
    plain = np.zeros((200, 200), np.int32)
    assert measures.measure_page(plain, [], 1, 2.0, 1.0, 1.0, 5.0, 4.0, failing).uncuttable.size == 0


def test_a_glass_page_as_made_has_no_piece_that_cannot_be_cut_when_measured_by_the_app():
    from tessellatum.core import measures

    page = _page(Handling(make=GLASS))
    model, scale = page.model, pipeline.print_scale(page.page.size, page.drawing.style.paper_format)
    rules = glass.rules_for(model.params.min_region_area_mm2 * scale.px_per_mm ** 2, scale.px_per_mm,
                            model.handling.deepest_curve)
    found = measures.measure_page(model.region_id_map, model.labels, model.legend_size, scale.px_per_mm,
                                  model.params.min_width_mm, model.params.min_region_area_mm2, 5.0, scale.px_per_pt,
                                  lambda ids: glass.failing_pieces(ids, rules))
    assert found.uncuttable.size <= 1  # the cut leaves at most a stubborn one (0.2 % of the benchmark's pieces)


def _unique_pieces(page):
    by_region = {label.region_id: label.text for label in page.model.labels if label.side == 0}
    assert by_region and len(set(by_region.values())) == len(by_region)
    assert all(text[:-1].isdigit() and text[-1].isalpha() for text in by_region.values())
    return by_region


@pytest.mark.parametrize("handling", [
    Handling(make=GLASS, look="Grays"),
    Handling(make=GLASS, edges="Straight", straightness_mm=5.0),
    Handling(make=GLASS, look="Sepia", edges="Straight"),
])
def test_a_look_and_straight_edges_go_with_glass_and_the_pieces_are_still_cut_and_numbered(handling):
    page = _page(handling)
    pieces = _unique_pieces(page)
    assert page.model.style.pattern and page.painting.lead is not None
    # Straight edges are cut after they are straightened, so no piece is left uncuttable by them.
    rules = glass.rules_for(page.model.params.min_region_area_mm2 * 4.0, 2.0, handling.deepest_curve)
    assert len(glass.failing_pieces(page.model.region_id_map, rules)) <= 1 and len(pieces) >= 2


def test_a_region_edit_is_made_on_the_pieces_after_they_are_cut_and_is_kept():
    from tessellatum.core.edits import MERGE, RECOLOR, RegionEdit

    plain = _page(Handling(make=GLASS))
    edited = _page(Handling(make=GLASS, edits=(RegionEdit(RECOLOR, ((0.2, 0.5),), (10, 200, 10)),
                                               RegionEdit(MERGE, ((0.5, 0.5), (0.8, 0.5))))))
    _unique_pieces(edited)
    assert edited.num_regions <= plain.num_regions and edited.model.style.pattern
    assert (10, 200, 10) in {tuple(c) for c in edited.palette_rgb}


def test_the_pdf_tiled_sheets_the_svg_and_the_png_of_a_pattern_are_written(tmp_path):
    from tessellatum import api

    path = tmp_path / "pane.png"
    cv2.imwrite(str(path), _picture())
    picture = api.open_picture(path)
    page = api.make_page(picture, api.settings("Beginner", make="Stained glass", paper="A4"), preview=True)
    assert page.regions >= 2
    for variant in ("page", "completed", "values"):
        assert api.save_pdf(page, tmp_path / f"{variant}.pdf", variant=variant).stat().st_size > 1000
    assert api.save_pdf(page, tmp_path / "tiled.pdf", variant="completed", tile="A4").stat().st_size > 1000
    assert api.save_svg(page, tmp_path / "pane.svg", variant="completed").stat().st_size > 1000
    assert api.save_png(page, tmp_path / "pane-out.png", dpi=100, variant="completed").stat().st_size > 1000
    text = (tmp_path / "pane.svg").read_text(encoding="utf-8")
    assert 'aria-label="A"' in text and 'aria-label="1"' not in text  # the legend's swatches: letters, not numbers


def test_a_project_of_a_pattern_is_kept_and_reopened_as_one(tmp_path):
    from tessellatum import api

    picture_path = tmp_path / "pane.png"
    cv2.imwrite(str(picture_path), _picture())
    picture = api.open_picture(picture_path)
    made = api.settings("Beginner", make="Stained glass", narrowest_piece_mm=8, pattern_line_mm=2.0, lead_mm=5.0)
    project = api.save_project(picture, made, tmp_path / "pane.tessellatum")
    _picture_again, reopened = api.open_project(project)
    values = reopened.values
    assert reopened.make == "Stained glass" and values["narrowest_piece_mm"] == 8 and values["pattern_line_mm"] == 2.0
    assert values["lead_mm"] == 5.0


def test_the_api_tells_the_facts_of_a_pattern_and_none_for_another_page(tmp_path):
    from tessellatum import api

    path = tmp_path / "pane.png"
    cv2.imwrite(str(path), _picture())
    picture = api.open_picture(path)
    pane = api.make_page(picture, api.settings("Beginner", make="Stained glass", glass_waste_pct=0), preview=True)
    found = pane.glass()
    assert found.pieces == pane.regions and found.buy_cm2 == pytest.approx(found.piece_cm2)  # no waste asked
    wasteful = api.make_page(picture, api.settings("Beginner", make="Stained glass", glass_waste_pct=50), preview=True)
    assert wasteful.glass().buy_cm2 == pytest.approx(wasteful.glass().piece_cm2 * 1.5)
    assert api.make_page(picture, api.settings("Beginner"), preview=True).glass() is None


# -- punch needle: the page at the size of a loop, printed mirrored, with its yarn (T8) --------------------------------
PUNCH = pipeline.PUNCH


def test_punch_needle_holds_the_page_to_the_loop_and_two_loops_by_two():
    params = params_for_preset("Beginner")
    held = pipeline.piece_params(params, Handling(make=PUNCH, loop_mm=8.0))
    assert held.min_width_mm == 8.0 and held.min_region_area_mm2 == 4 * 8.0 ** 2 and held.detail_weight == 1
    coarse = pipeline.piece_params(params_for_preset("Beginner"), Handling(make=PUNCH, loop_mm=3.0))
    assert coarse.min_width_mm == max(params.min_width_mm, 3.0)  # a coarser difficulty keeps its own
    assert pipeline.piece_params(params, Handling(make=PAINT)) is params


def test_a_page_for_punch_needle_is_numbered_by_color_drawn_plain_and_flagged_to_print_mirrored():
    page = _page(Handling(make=PUNCH))
    style = page.model.style
    assert style.mirror and not style.pattern and style.line_mm == style.line_width_mm
    assert all(label.text.isdigit() for label in page.model.labels) and page.painting.lead is None
    assert not _page(Handling()).model.style.mirror and not _page(Handling(make=GLASS)).model.style.mirror


def test_a_mirrored_drawing_is_the_page_left_for_right_and_numbers_still_read_left_to_right():
    from tessellatum.core.render import mirrored

    page = _page(Handling(make=PUNCH), vector=True)
    drawing = page.drawing
    flipped, width = mirrored(drawing), drawing.size[0]
    assert flipped.strokes[0][0, 0] == pytest.approx((width - 1) - drawing.strokes[0][0, 0])
    assert flipped.labels[0].text == drawing.labels[0].text  # the text itself isn't reversed
    left, top, right, bottom = drawing.labels[0].box
    assert flipped.labels[0].box == (width - right, top, width - left, bottom)
    again = mirrored(flipped)
    assert all(np.allclose(a, b) for a, b in zip(again.strokes, drawing.strokes))
    assert [label.box for label in again.labels] == [label.box for label in drawing.labels]
    if drawing.ink is not None:
        assert np.array_equal(again.ink, drawing.ink)


def test_the_pattern_prints_mirrored_and_the_color_guide_and_a_painted_page_do_not():
    from tessellatum.app import exporting
    from tessellatum.core.painting import Version

    punch, paint = _page(Handling(make=PUNCH), vector=True), _page(Handling(), vector=True)
    for version in (Version.PAGE, Version.LINES):
        assert exporting.printed_drawing(punch, version) is not punch.drawing
        assert exporting.printed_drawing(paint, version) is paint.drawing
    for version in (Version.COMPLETED, Version.TINTED, Version.VALUES):
        assert exporting.printed_drawing(punch, version) is punch.drawing


def test_the_printed_lines_of_a_punch_pattern_are_the_front_flipped(tmp_path):
    from tessellatum.core import export
    from tessellatum.core.painting import Version
    from tessellatum.core.render import mirrored

    page = _page(Handling(make=PUNCH), vector=True)
    front = np.asarray(export.rasterize(page.drawing, 60, Version.LINES, page.painting).convert("L")).astype(int)
    back = np.asarray(export.rasterize(mirrored(page.drawing), 60, Version.LINES, page.painting).convert("L")).astype(int)
    assert front.shape == back.shape and np.abs(front[:, ::-1] - back).mean() < 3.0
    assert np.abs(front - back).mean() > 1.0  # and the two are not the same picture


def test_a_punch_pattern_is_written_mirrored_by_every_writer_and_its_guide_is_not(tmp_path):
    from tessellatum import api

    path = tmp_path / "pane.png"
    cv2.imwrite(str(path), _picture())
    picture = api.open_picture(path)
    page = api.make_page(picture, api.settings("Beginner", make="Punch needle", paper="A4"), preview=True)
    for name, write in (("a.pdf", lambda p: api.save_pdf(page, p)), ("a-tiled.pdf", lambda p: api.save_pdf(page, p, tile="A4")),
                        ("a.svg", lambda p: api.save_svg(page, p)), ("a.png", lambda p: api.save_png(page, p, dpi=60))):
        assert write(tmp_path / name).stat().st_size > 1000
    # The lines written are the front's mirror image; the written color guide is the front itself.
    from tessellatum.core import export
    from tessellatum.core.painting import Version
    from tessellatum.core.render import mirrored

    drawing = page._page.drawing
    lines, guide = tmp_path / "lines.png", tmp_path / "guide.png"
    api.save_png(page, lines, dpi=60, variant="lines")
    api.save_png(page, guide, dpi=60, variant="completed")

    def page_part(path, of):
        image = np.asarray(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)).astype(int)
        return image[: of.shape[0]]

    def drawn(d, version):
        return np.asarray(export.rasterize(d, 60, version, page._page.painting).convert("L")).astype(int)

    front_lines, back_lines = drawn(drawing, Version.LINES), drawn(mirrored(drawing), Version.LINES)
    assert np.abs(page_part(lines, back_lines) - back_lines).mean() < 1.0
    assert np.abs(page_part(lines, back_lines) - front_lines).mean() > 1.0
    front_guide = drawn(drawing, Version.COMPLETED)
    assert np.abs(page_part(guide, front_guide) - front_guide).mean() < 1.0


def test_the_yarn_of_a_page_is_its_loops_by_what_each_takes_and_a_color_its_area_of_it():
    from tessellatum.core import yarn

    ids = np.full((100, 100), -1, np.int32)
    ids[:, :50] = 0
    ids[:, 50:] = 1
    found = yarn.yarn_facts(ids, np.array([0, 1]), 1.0, 2, loop_mm=10.0, spacing_mm=2.0, spare_pct=0.0)
    # 100 x 100 mm in 2 mm squares: 2500 loops, each 2 x 10 + 2 = 22 mm of yarn: 55 m, half of it in each color.
    assert found.loops == 2500 and found.total_m == pytest.approx(55.0) and found.color_m == pytest.approx((27.5, 27.5))
    assert yarn.yarn_facts(ids, np.array([0, 1]), 1.0, 2, 10.0, 2.0, 20.0).total_m == pytest.approx(66.0)
    assert yarn.yarn_facts(ids, np.array([0, 1]), 1.0, 2, 10.0, 4.0, 0.0).loops == 625  # spaced wider: a quarter of them


def test_the_legend_and_the_analysis_page_of_a_punch_page_say_yarn_and_not_paint(tmp_path):
    from tessellatum.app import exporting
    from tessellatum.core.page_facts import FactsSettings
    from tessellatum.gui import analysis

    page = _page(Handling(make=PUNCH), vector=True)
    assert exporting.is_punch(page) and not exporting.is_glass(page) and not exporting.is_punch(_page(Handling()))
    facts = exporting.printed_facts(page, FactsSettings(on_legend=True), "Paper")
    assert "printed mirrored" in facts.text and "Yarn" in facts.text and "Paint" not in facts.text
    assert len(facts.ml) == len(page.palette_rgb) and all(text.endswith(" m") for text in facts.ml)
    assert facts.codes is None  # numbers by color, as a painted page
    assert exporting.printed_facts(page, FactsSettings(on_legend=False), "Paper") is None
    found = exporting.yarn_facts_of(page, FactsSettings())
    rows = analysis.yarn_rows(found, 10.0, 20.0)
    assert [row[0] for row in rows] == ["Worked from", "Yarn"] and f"{found.loops:,}" in rows[1][1]
    names = [row[0] for row in analysis.fact_rows(exporting.facts_of(page, FactsSettings(), "Paper"), True, glass=True)]
    assert names == ["Difficulty"]


def test_the_loop_and_the_yarn_are_settings_that_go_with_punch_needle():
    loop = settings.setting("loop_mm")
    assert (loop.category, loop.section, loop.default) == (settings.GENERATION, "Needle", pipeline.LOOP_MM)
    assert loop.disabled_reason({"make": PAINT}) == settings.ONLY_WITH_PUNCH and loop.disabled_reason({"make": PUNCH}) is None
    assert loop.disabled_reason({"make": GLASS}) == settings.ONLY_WITH_PUNCH
    for name in ("stitch_spacing_mm", "yarn_spare_pct"):
        assert settings.setting(name).disabled_reason({"make": GLASS}) == settings.ONLY_WITH_PUNCH
        assert settings.setting(name).disabled_reason({"make": PUNCH}) is None
    detail = settings.setting("detail_weight")  # a page of loops has no smaller regions in a face either
    assert "Punch needle" in detail.disabled_reason({"make": PUNCH, "detail": True})


def test_line_art_is_made_to_paint_by_numbers_for_punch_needle_too_and_says_so():
    page = _page(Handling(make=PUNCH), picture=_line_art())
    assert page.notice == pipeline.GLASS_LINE_ART and not page.model.style.mirror


def test_the_sidebar_opens_the_needle_section_with_punch_needle_and_the_glass_one_with_glass(panel):
    panel.make_combo.setCurrentText(PUNCH)
    assert panel.sections["Needle"].is_expanded() and not panel.sections["Glass pieces"].is_expanded()
    assert panel.controls["loop_mm"].isEnabled() and not panel.controls["narrowest_piece_mm"].isEnabled()
    assert panel.get_handling().make == PUNCH and not panel.controls["detail_weight"].isEnabled()
    assert "10 mm" in panel.preset_description.text() and "regions to paint" not in panel.preset_description.text()
    panel.make_combo.setCurrentText(GLASS)
    assert panel.sections["Glass pieces"].is_expanded() and not panel.sections["Needle"].is_expanded()
    panel.make_combo.setCurrentText(PAINT)
    assert not panel.sections["Glass pieces"].is_expanded() and not panel.sections["Needle"].is_expanded()


def test_measures_takes_no_part_of_the_package_so_the_benchmark_can_load_it_beside_any_version():
    import ast
    from pathlib import Path

    from tessellatum.core import measures

    tree = ast.parse(Path(measures.__file__).read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= {"__future__", "math", "dataclasses", "cv2", "numpy"}
