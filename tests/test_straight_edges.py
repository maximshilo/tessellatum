"""Edges: Straight (straight-edges plan): every region a facet, each boundary a few straight sides.

The core (``boundaries.straighten_boundaries``, ``straight.straighten_regions``), the pipeline stage, and the setting's
way through the registry, the document, a project and the sidebar."""

import os

import cv2
import numpy as np
import pytest

from tessellatum.core import boundaries, pipeline, redraw, settings, straight
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.pipeline import SMOOTH, STRAIGHT, Handling
from tessellatum.core.regions import absorb_thin_parts
from tessellatum.core.render import PageStyle

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:  # made before any test can make a bare QGuiApplication (saving a PNG does), which the sidebar's tests can't share
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
except ImportError:
    _app = None


# -- the boundaries ----------------------------------------------------------------------------------------------------
def _wavy(length=60, amplitude=3.0, period=12.0):
    x = np.arange(length, dtype=np.float64)
    return np.column_stack([x, amplitude * np.sin(2 * np.pi * x / period)])


def _distance_to_polyline(points, line):
    """The nearest distance from each of ``points`` to the segments of ``line``."""
    best = np.full(len(points), np.inf)
    for a, b in zip(line[:-1], line[1:]):
        ab = b - a
        t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
        best = np.minimum(best, np.hypot(*(points - (a + t[:, None] * ab)).T))
    return best


def test_a_path_keeps_its_ends_and_every_point_it_leaves_out_is_within_the_tolerance():
    path = _wavy()
    straight_path, = boundaries.straighten_boundaries([path], 1.0)
    assert len(straight_path) < len(path) // 2
    assert (straight_path[0] == path[0]).all() and (straight_path[-1] == path[-1]).all()
    assert _distance_to_polyline(path, straight_path).max() <= 1.0 + 1e-9


def test_a_larger_tolerance_leaves_fewer_sides():
    path = _wavy()
    sides = [len(boundaries.straighten_boundaries([path], tolerance)[0]) for tolerance in (0.3, 1.0, 2.5, 8.0)]
    assert sides == sorted(sides, reverse=True) and sides[-1] == 2


def test_no_tolerance_leaves_the_paths_as_they_are():
    paths = [_wavy()]
    assert boundaries.straighten_boundaries(paths, 0) is paths


def test_a_fixed_path_stays_as_traced():
    path = _wavy()
    kept, = boundaries.straighten_boundaries([path], 5.0, fixed=np.array([True]))
    assert (kept == path).all()


def test_an_island_is_straightened_to_its_own_size_and_stays_an_island():
    angle = np.linspace(0, 2 * np.pi, 80)
    ring = np.column_stack([20 + 8 * np.cos(angle), 20 + 8 * np.sin(angle)])
    ring[-1] = ring[0]
    island, = boundaries.straighten_boundaries([ring], 15.0)  # a tolerance larger than the island
    assert len(island) >= 5 and (island[0] == island[-1]).all()
    assert boundaries._enclosed_area(island) > 0.5 * boundaries._enclosed_area(ring)


# -- the regions -------------------------------------------------------------------------------------------------------
def _blobs(size=(160, 220)):
    """Four regions with ragged edges: a grid of cells, their borders wobbled by a smooth field."""
    h, w = size
    rng = np.random.default_rng(3)
    field = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 6) * 40
    yy, xx = np.mgrid[:h, :w]
    ids = (((xx + field) > w / 2).astype(np.int32) + 2 * ((yy + 3 * field) > h / 2)).astype(np.int32)
    return ids, np.arange(4, dtype=np.int32)


def _corners(ids):
    """How many places the boundary of ``ids`` turns: a count of the changes of direction along its cracks."""
    return int((np.diff(ids, axis=1) != 0).sum() + (np.diff(ids, axis=0) != 0).sum())


def test_straight_regions_fill_the_page_touch_as_before_and_have_fewer_turns():
    ids, colors = _blobs()
    new, new_colors = straight.straighten_regions(ids, colors, 4, 12.0, 0.0)
    assert new.shape == ids.shape and (new >= 0).all()
    assert redraw.contacts(new) <= redraw.contacts(ids)  # no two regions meet that did not
    straight_lines = boundaries.trace_boundaries(new, smoothing_px=0)
    assert sum(len(line) for line in straight_lines) <= sum(len(line) for line in boundaries.trace_boundaries(ids, 0))
    # the facets' sides are long: most of the crack steps lie along a few straight runs
    sides = boundaries.straighten_boundaries(boundaries.trace_boundaries(new, smoothing_px=0), 1.0)
    assert sum(len(side) for side in sides) < 0.25 * sum(len(line) for line in straight_lines)
    assert set(np.unique(new_colors[new])) <= set(colors.tolist())


def test_no_tolerance_is_the_same_regions():
    ids, colors = _blobs()
    same, same_colors = straight.straighten_regions(ids, colors, 4, 0.0, 3.0)
    assert same is ids and same_colors is colors


def test_pixels_in_no_region_stay_in_none_and_the_boundary_beside_them_is_left_as_it_was():
    ids, colors = _blobs()
    ids = ids.copy()
    ids[60:100, 90:130] = -1  # a hole: line art's ink, or a blank background
    new, _ = straight.straighten_regions(ids, colors, 4, 12.0, 0.0)
    assert ((new < 0) == (ids < 0)).all()


def test_the_brush_rule_holds_again_after_straightening():
    ids, colors = _blobs()
    brush = 7.0
    new, new_colors = straight.straighten_regions(ids, colors, 4, 14.0, brush)
    labels = np.where(new >= 0, new_colors[np.maximum(new, 0)], -1).astype(np.int32)
    again = absorb_thin_parts(new, new_colors, labels, brush)
    # nothing left for the rule to take: the parts too thin to paint were given away
    assert again is None or (again != labels).mean() < 0.002


# -- the pipeline ------------------------------------------------------------------------------------------------------
def _picture():
    """Blobs of six colors with a little noise: a page of a dozen regions at Beginner."""
    rng = np.random.default_rng(11)
    h, w = 300, 400
    field = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 6) * 90
    yy, xx = np.mgrid[:h, :w]
    cell = (((xx + field) // 70).astype(int) % 6) + 6 * (((yy + field) // 70).astype(int) % 5)
    palette = rng.integers(30, 230, size=(12, 3))
    picture = palette[cell % 12].astype(np.int16) + rng.integers(-5, 6, (h, w, 3))
    return np.clip(picture, 0, 255).astype(np.uint8)


def _page(handling, picture=None, preset="Beginner", **kwargs):
    picture = _picture() if picture is None else picture
    return pipeline.generate(picture, params_for_preset(preset), 400, handling=handling, collect_analysis=True, **kwargs)


def test_smooth_is_the_page_as_it_always_was():
    asked = _page(Handling(edges=SMOOTH, straightness_mm=9.0))
    plain = _page(Handling())
    assert np.array_equal(np.asarray(asked.page), np.asarray(plain.page))
    assert np.array_equal(asked.analysis.region_id_map, plain.analysis.region_id_map)


def test_straight_makes_facets_with_no_more_regions_and_the_same_colors():
    smooth, facets = _page(Handling()), _page(Handling(edges=STRAIGHT, straightness_mm=5.0))
    assert not np.array_equal(np.asarray(smooth.page), np.asarray(facets.page))
    assert 0 < facets.num_regions <= smooth.num_regions
    assert facets.notice is None
    # a facet's sides are long: the lines have far fewer turns than the smooth page's
    def turns(page):
        return sum(len(boundaries.straighten_boundaries([s], 0.9)[0]) for s in page.analysis.strokes)
    assert turns(facets) < turns(smooth)


def test_a_larger_straightness_makes_fewer_sides():
    sides = []
    for mm in (2.0, 5.0, 12.0):
        page = _page(Handling(edges=STRAIGHT, straightness_mm=mm))
        sides.append(sum(len(boundaries.straighten_boundaries([s], 0.9)[0]) for s in page.analysis.strokes))
    assert sides[0] > sides[1] > sides[2]


def test_going_back_to_smooth_gives_the_smooth_page_again():
    first = _page(Handling())
    _page(Handling(edges=STRAIGHT))
    again = _page(Handling())
    assert np.array_equal(np.asarray(first.page), np.asarray(again.page))


def test_every_region_is_numbered_painted_and_closed():
    page = _page(Handling(edges=STRAIGHT, straightness_mm=6.0))
    ids = page.analysis.region_id_map
    assert (ids >= 0).all()
    assert len(page.analysis.regions) == page.num_regions == len(np.unique(ids))
    assert {label.region_id for label in page.analysis.labels} == set(np.unique(ids).tolist())


def test_a_page_drawn_larger_has_the_same_facets():
    picture = _picture()
    params, handling = params_for_preset("Beginner"), Handling(edges=STRAIGHT, straightness_mm=6.0)
    working = pipeline.working_long_edge(picture, params, handling, PageStyle().paper_format)
    small = pipeline.generate(picture, params, working, handling=handling)
    big = pipeline.generate(picture, params, 2 * working, handling=handling)
    assert big.page.size[0] == 2 * small.page.size[0] and big.num_regions == small.num_regions
    assert big.painting.region_id_map.shape == big.page.size[::-1]


def test_the_stage_is_reported_only_for_a_straight_page():
    seen = []
    pipeline.generate(_picture(), params_for_preset("Beginner"), 400, handling=Handling(edges=STRAIGHT),
                      stage_callback=lambda event: seen.append(event.stage))
    assert "straighten" in seen and seen.index("regions") < seen.index("straighten")
    seen.clear()
    pipeline.generate(_picture(), params_for_preset("Beginner"), 400, stage_callback=lambda e: seen.append(e.stage))
    assert "straighten" not in seen


def test_a_recolor_and_a_merge_are_made_on_the_facets():
    from tessellatum.core.edits import MERGE, RECOLOR, RegionEdit

    base = _page(Handling(edges=STRAIGHT, straightness_mm=6.0))
    ids = base.model.region_id_map
    h, w = ids.shape

    def point(region):  # a pixel of the region, as a share of the picture
        y, x = np.argwhere(ids == region)[0]
        return ((x + 0.5) / w, (y + 0.5) / h)

    a, b = sorted(redraw.contacts(ids))[0]
    other = next(r for r in np.unique(ids) if r not in (a, b))
    edits = (RegionEdit(RECOLOR, (point(other),), (200, 30, 30)), RegionEdit(MERGE, (point(a), point(b))))
    edited = _page(Handling(edges=STRAIGHT, straightness_mm=6.0, edits=edits))
    assert [o.applied for o in edited.model.edit_outcomes] == [True, True]
    assert edited.num_regions <= base.num_regions
    assert (200, 30, 30) in {tuple(c) for c in edited.palette_rgb}


@pytest.mark.parametrize("name", ["m-cartoon-bold-lines-girl.png"])
def test_line_art_keeps_its_own_lines_and_says_so(name):
    from pathlib import Path

    path = Path(__file__).resolve().parent / "sample_images" / name
    if not path.exists():
        pytest.skip("the sample image isn't here")
    picture = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    params = params_for_preset("Beginner")
    smooth = pipeline.generate(picture, params, 500, handling=Handling())
    facets = pipeline.generate(picture, params, 500, handling=Handling(edges=STRAIGHT))
    assert facets.notice == pipeline.STRAIGHT_LINE_ART and pipeline.NOTICES[facets.notice]
    assert np.array_equal(np.asarray(smooth.page), np.asarray(facets.page))


def test_a_straight_page_exports_as_vectors(tmp_path):
    from tessellatum import api

    cv2.imwrite(str(tmp_path / "blobs.png"), _picture())
    picture = api.open_picture(tmp_path / "blobs.png")
    page = api.make_page(picture, api.settings("Beginner", edges="Straight", straightness_mm=6), preview=True)
    api.save_svg(page, tmp_path / "page.svg")
    api.save_pdf(page, tmp_path / "page.pdf")
    api.save_png(page, tmp_path / "page.png", pixels=900)
    for name in ("page.svg", "page.pdf", "page.png"):
        assert (tmp_path / name).stat().st_size > 1000, name
    assert page.regions > 0


# -- the setting ---------------------------------------------------------------------------------------------------------
def test_edges_is_a_choice_on_the_generation_page_with_its_slider_beside_it():
    edges, straightness = settings.choice("edges"), settings.setting("straightness_mm")
    assert (edges.category, edges.section, edges.level) == (settings.GENERATION, "Shape", settings.INTENT)
    assert (straightness.category, straightness.section) == (settings.GENERATION, "Shape")
    assert edges.options == (SMOOTH, STRAIGHT, "Mosaic") and edges.default == SMOOTH
    assert straightness.default == pipeline.STRAIGHTNESS_MM and straightness.minimum < straightness.default
    assert straightness.default < straightness.maximum


def test_straightness_stands_aside_until_edges_is_straight():
    straightness = settings.setting("straightness_mm")
    assert straightness.disabled_reason({"edges": SMOOTH}) == settings.ONLY_WITH_STRAIGHT
    assert straightness.disabled_reason({"edges": STRAIGHT}) is None


def test_the_document_gives_the_pipeline_its_edges_and_a_straightness():
    from tessellatum.app.snapshot import DocumentSettings, default_values

    assert DocumentSettings().handling().edges == SMOOTH
    values = dict(default_values(), straightness_mm=7.5)
    handling = DocumentSettings(edges=STRAIGHT, values=values).handling()
    assert (handling.edges, handling.straightness_mm) == (STRAIGHT, 7.5)
    assert DocumentSettings(edges=STRAIGHT).generation_key() != DocumentSettings().generation_key()
    assert DocumentSettings().changes_from(DocumentSettings(edges=STRAIGHT)) == ("Edges",)
    with pytest.raises(ValueError):
        DocumentSettings(edges="Round")


def test_a_project_keeps_its_edges_and_a_project_without_them_reads_smooth(tmp_path):
    from tessellatum.app import project as projects
    from tessellatum.app.snapshot import DocumentSettings, default_values

    image = _picture()
    values = dict(default_values(), straightness_mm=6.5)
    saved = DocumentSettings(edges=STRAIGHT, values=values)
    path = tmp_path / "facets.tessellatum"
    path.write_bytes(projects.project_bytes(saved, "blobs.png", cv2.imencode(".png", image)[1].tobytes(), image))
    loaded = projects.read_project(path)
    assert loaded.settings.edges == STRAIGHT and loaded.settings.values["straightness_mm"] == 6.5
    assert projects.FORMAT_VERSION >= 8
    # a project made before the choice existed: format 7, with no Edges in it
    import io
    import json
    import zipfile

    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    info = json.loads(members[projects.MANIFEST])
    info["format_version"] = 7
    info["settings"]["choices"].pop("edges")
    info["settings"]["values"].pop("straightness_mm", None)
    members[projects.MANIFEST] = json.dumps(info).encode()
    old = tmp_path / "old.tessellatum"
    with zipfile.ZipFile(old, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    assert projects.read_project(old).settings.edges == SMOOTH


def test_the_command_line_sets_edges_from_the_registry():
    from tessellatum import api

    made = api.settings("Beginner", edges="straight", straightness_mm=7)
    assert made.edges == STRAIGHT and made.values["straightness_mm"] == 7
    with pytest.raises(api.SettingsError):
        api.settings(edges="round")
    assert api.settings().edges == SMOOTH


# -- the sidebar ---------------------------------------------------------------------------------------------------------
@pytest.fixture
def panel():
    pytest.importorskip("PySide6")
    from tessellatum.gui.controls_panel import ControlsPanel

    widget = ControlsPanel()
    yield widget
    widget.deleteLater()
    _app.processEvents()


def test_the_sidebar_offers_edges_on_the_generation_page_and_hands_it_to_the_pipeline(panel):
    from tessellatum.gui import controls_panel

    assert settings.choice("edges").section in controls_panel.PAGE_SECTIONS[settings.GENERATION]
    assert panel.edges_combo.currentText() == SMOOTH
    assert not panel.controls["straightness_mm"].isEnabled()
    panel.edges_combo.setCurrentText(STRAIGHT)
    assert panel.controls["straightness_mm"].isEnabled()
    assert panel.get_handling().edges == STRAIGHT and panel.snapshot().edges == STRAIGHT
    panel.reset()
    assert panel.edges_combo.currentText() == SMOOTH and not panel.controls["straightness_mm"].isEnabled()


def test_the_sidebar_remembers_edges_and_reset_puts_it_back(panel, tmp_path):
    from PySide6.QtCore import QSettings

    from tessellatum.gui.controls_panel import ControlsPanel

    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    first = ControlsPanel(store=store)
    first.edges_combo.setCurrentText(STRAIGHT)
    second = ControlsPanel(store=store)
    assert second.edges_combo.currentText() == STRAIGHT
    for widget in (first, second):
        widget.deleteLater()


# -- the facts of a page of facets --------------------------------------------------------------------------------------
def test_the_tape_and_the_sides_are_counted_along_every_boundary_once_but_the_page_s_edge():
    size = (200, 100)
    edge = np.array([[0.0, 0.0], [199.0, 0.0]])  # the page's own edge: no boundary
    long_side = np.array([[10.0, 10.0], [110.0, 60.0]])  # 111.8 px
    wavy = np.column_stack([np.arange(10.0, 70.0), 40 + 0.3 * np.sin(np.arange(60) / 2)])  # one straight side, 59 px
    corner = np.array([[20.0, 20.0], [20.0, 40.0], [30.0, 40.0]])  # two sides: 20 px and 10 px
    dot = np.repeat(np.array([[50.0, 50.0]]), 2, axis=0)
    facets = straight.facet_facts([edge, long_side, wavy, corner, dot], size, px_per_mm=2.0)
    assert facets.sides == 1 + 1 + 2
    assert facets.median_mm == pytest.approx((10.0 + 29.0) / 2, abs=1.0)  # 5, 10, 29 and 56 mm: the middle two
    assert facets.tape_mm == pytest.approx((111.80 + wavy_length(wavy) + 30.0) / 2.0, rel=1e-3)


def wavy_length(line):
    return float(np.hypot(*np.diff(line, axis=0).T).sum())


def test_a_straight_page_knows_it_is_straight_and_a_smooth_or_line_art_page_does_not():
    assert _page(Handling(edges=STRAIGHT)).model.straight
    assert not _page(Handling()).model.straight


def test_the_facets_are_listed_as_rows_with_no_tape_on_a_screen():
    pytest.importorskip("PySide6")
    from tessellatum.gui.analysis import facet_rows

    facets = straight.Facets(sides=120, median_mm=4.25, tape_mm=3456.0)
    rows = facet_rows(facets)
    assert [name for name, _value, _tip in rows] == ["Straight sides", "Masking tape"]
    assert rows[0][1] == "120 (the middle one 4.2 mm long)" and rows[1][1] == "about 3.5 m"
    assert [name for name, _value, _tip in facet_rows(facets, paint=False)] == ["Straight sides"]  # no tape on a screen


def test_a_region_left_below_the_smallest_is_merged_into_a_neighbor():
    ids = np.zeros((40, 60), dtype=np.int32)
    ids[:, 30:] = 1
    ids[18:21, 28:32] = 2  # 12 px, on the boundary between the two
    colors = np.array([0, 1, 2], dtype=np.int32)
    kept, _ = straight.straighten_regions(ids, colors, 3, 1.0, 0.0, min_area_px=1)
    merged, merged_colors = straight.straighten_regions(ids, colors, 3, 1.0, 0.0, min_area_px=40)
    assert len(np.unique(kept)) == 3 and len(np.unique(merged)) == 2
    assert merged_colors[np.unique(merged)].tolist() == [0, 1]
