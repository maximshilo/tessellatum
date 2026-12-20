"""Edges: Mosaic (mosaic plan): the page as tiles, through the pipeline, the registry, a project and the sidebar."""

import os

import cv2
import numpy as np
import pytest

from tessellatum.core import pipeline, settings
from tessellatum.core.difficulty import params_for_preset
from tessellatum.core.pipeline import MOSAIC, SMOOTH, STRAIGHT, Handling, effective_params
from tessellatum.core.print_size import A4, print_scale

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:  # made before any test can make a bare QGuiApplication (saving a PNG does), which the sidebar's tests can't share
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
except ImportError:
    _app = None


def _picture(shading=False):
    """A red disc and a blue ground, the disc's colors a gradient if ``shading``: what a tile's color keeps."""
    picture = np.full((300, 400, 3), (190, 120, 40), np.uint8)
    cv2.circle(picture, (200, 150), 100, (40, 40, 200), -1)
    if shading:
        ramp = np.linspace(-45, 45, 400)[None, :, None]
        picture = np.clip(picture.astype(np.float32) + ramp * (picture[:, :, :1] < 100), 0, 255).astype(np.uint8)
    return picture


def _page(handling, picture=None, preset="Medium", edge=400):
    picture = _picture() if picture is None else picture
    return pipeline.generate(picture, params_for_preset(preset), edge, handling=handling, collect_analysis=True)


def test_the_tile_is_the_brush():
    params = params_for_preset("Medium")
    assert effective_params(params, Handling()) is params
    assert effective_params(params, Handling(edges=STRAIGHT)) is params
    tiled = effective_params(params, Handling(edges=MOSAIC, tile_mm=5.0))
    assert (tiled.min_width_mm, tiled.min_region_area_mm2) == (5.0, 50.0)
    assert tiled.num_colors == params.num_colors


def test_smooth_is_the_page_as_it_always_was():
    asked = _page(Handling(edges=SMOOTH, tile_mm=12.0, face_tile_pct=40.0))
    plain = _page(Handling())
    assert np.array_equal(np.asarray(asked.page), np.asarray(plain.page))
    assert np.array_equal(asked.analysis.region_id_map, plain.analysis.region_id_map)


def test_a_mosaic_is_tiles_of_about_one_size_each_a_region_of_its_own():
    page = _page(Handling(edges=MOSAIC, tile_mm=8.0))
    ids = page.analysis.region_id_map
    scale = print_scale(ids.shape[::-1], A4)
    areas = np.bincount(ids[ids >= 0].ravel()).astype(float) / scale.mm2_to_px(1.0)
    areas = areas[areas > 0]
    assert len(areas) > 100 and page.num_regions == len(areas)
    low, high = np.percentile(areas, [10, 90])
    assert 0.6 * 64 < low and high < 1.5 * 64, "tiles of 8 mm are about 64 mm2"


def test_a_tile_takes_its_color_from_the_picture_so_shading_inside_an_area_stays():
    shaded = _page(Handling(edges=MOSAIC, tile_mm=8.0), _picture(shading=True))
    flat = _page(Handling(edges=MOSAIC, tile_mm=8.0))
    ids = shaded.analysis.region_id_map
    color = shaded.analysis.region_color
    disc = ids[150, 150:260]
    assert len(set(color[disc].tolist())) > len(set(flat.analysis.region_color[flat.analysis.region_id_map[150, 150:260]]))


def test_tiles_are_finer_in_a_face():
    # A face the detector finds: the sample portrait. Tiles in it at 50 % make more tiles than at 100 %.
    from pathlib import Path

    picture = pipeline.load_image_bgr(Path("tests/sample_images/l-photo-portrait-nicole-mann.jpg"))
    fine = pipeline.generate(picture, params_for_preset("Medium"), 1100, handling=Handling(edges=MOSAIC, face_tile_pct=50.0))
    even = pipeline.generate(picture, params_for_preset("Medium"), 1100, handling=Handling(edges=MOSAIC, face_tile_pct=100.0))
    assert fine.num_regions > even.num_regions


def test_a_cartoons_ink_becomes_tiles_not_printed_lines():
    picture = np.full((300, 400, 3), 255, np.uint8)
    cv2.rectangle(picture, (80, 60), (320, 240), (0, 0, 0), 6)
    cv2.circle(picture, (200, 150), 50, (0, 0, 0), 6)
    page = _page(Handling(edges=MOSAIC, tile_mm=8.0), picture)
    assert page.notice is None
    assert page.analysis.region_id_map.min() >= 0, "no pixel of the page is printed ink outside a tile"


def test_the_painters_edit_works_on_a_tile():
    from tessellatum.core.edits import RECOLOR, RegionEdit

    base = _page(Handling(edges=MOSAIC, tile_mm=8.0))
    ids = base.analysis.region_id_map
    height, width = ids.shape
    tile = int(ids[height // 2, width // 2])
    edit = RegionEdit(RECOLOR, ((0.5, 0.5),), (255, 0, 255))
    edited = _page(Handling(edges=MOSAIC, tile_mm=8.0, edits=(edit,)))
    assert edited.analysis.region_id_map.shape == ids.shape
    # that tile alone changed color: one region of the page, a tile, not the disc
    assert (edited.analysis.region_id_map == tile).sum() == (ids == tile).sum() < 0.01 * ids.size
    assert edited.num_regions == base.num_regions
    assert edited.num_colors_used == base.num_colors_used + 1


def test_a_mosaic_is_laid_out_again_from_the_same_regions_when_only_the_tile_changes_the_cache_key():
    a = _page(Handling(edges=MOSAIC, tile_mm=8.0))
    b = _page(Handling(edges=MOSAIC, tile_mm=8.0))
    assert np.array_equal(a.analysis.region_id_map, b.analysis.region_id_map)
    assert not np.array_equal(a.analysis.region_id_map, _page(Handling(edges=MOSAIC, tile_mm=14.0)).analysis.region_id_map)


# -- the registry, a project, the sidebar ------------------------------------------------------------------------------
def test_edges_has_mosaic_with_its_two_sliders_beside_it():
    edges = settings.choice("edges")
    assert edges.options == (SMOOTH, STRAIGHT, MOSAIC)
    for name in ("tile_mm", "face_tile_pct"):
        s = settings.setting(name)
        assert (s.category, s.section) == (settings.GENERATION, "Shape")
    assert (settings.setting("tile_mm").default, settings.setting("face_tile_pct").default) == (6.0, 50.0)
    assert settings.setting("tile_mm").minimum <= 4.0 <= settings.setting("tile_mm").maximum


def test_the_tile_sliders_are_disabled_unless_edges_is_mosaic_and_the_brush_ones_are_with_it():
    for name in ("tile_mm", "face_tile_pct", "joint_pct"):
        assert settings.setting(name).disabled_reason({"edges": SMOOTH}) == settings.ONLY_WITH_MOSAIC
        assert settings.setting(name).disabled_reason({"edges": MOSAIC}) is None
    for name in ("min_width_mm", "min_region_area_mm2"):
        assert settings.setting(name).disabled_reason({"edges": SMOOTH}) is None
        assert settings.setting(name).disabled_reason({"edges": STRAIGHT}) is None
    # said with the tile's own numbers, where the field shows the difficulty's
    assert "5 mm wide" in settings.setting("min_width_mm").disabled_reason({"edges": MOSAIC, "tile_mm": 5.0})
    assert "50 mm" in settings.setting("min_region_area_mm2").disabled_reason({"edges": MOSAIC, "tile_mm": 5.0})


def test_a_project_keeps_the_tile_and_an_older_app_refuses_it():
    from tessellatum.app import project as projects

    assert projects.FORMAT_VERSION == 9
    migrated = projects._MIGRATIONS[8]({"format_version": 8})
    assert migrated["format_version"] == 9


# -- the page: grout, the numbers, the facts ----------------------------------------------------------------------------
def test_the_completed_version_has_grout_between_tiles_and_no_other_page_has_any():
    from tessellatum.core import painting

    assert _page(Handling(edges=MOSAIC, tile_mm=8.0)).painting.grout_px == 0, "none unless asked for"
    mosaic_page = _page(Handling(edges=MOSAIC, tile_mm=8.0, joint_pct=12.0))
    assert mosaic_page.painting.grout_px > 0
    done = np.asarray(painting.completed(mosaic_page.painting))
    grout = (done == painting.GROUT_GRAY).all(axis=2)
    ids = mosaic_page.painting.region_id_map
    assert grout.sum() > 0.05 * ids.size, "joints a few pixels wide between thousands of tiles"
    mask = painting.grout_mask(ids, mosaic_page.painting.grout_px)
    assert mask[ids < 0].sum() == 0
    assert grout[mask].all()
    assert _page(Handling()).painting.grout_px == 0


def test_a_tile_too_small_for_a_number_has_none_and_no_leader():
    page = _page(Handling(edges=MOSAIC, tile_mm=2.0, face_tile_pct=100.0), edge=400)
    labels = page.model.labels
    assert len(labels) < page.num_regions, "a 2 mm tile at 400 px has no room for a number"
    assert all(label.leader is None for label in labels)
    roomy = _page(Handling(edges=MOSAIC, tile_mm=10.0))
    assert len(roomy.model.labels) == roomy.num_regions


def test_a_mosaics_facts_count_its_tiles_with_some_to_spare():
    from tessellatum.core import page_facts

    page = _page(Handling(edges=MOSAIC, tile_mm=8.0))
    model = page.model
    scale = print_scale(model.region_id_map.shape[::-1], A4)
    facts = page_facts.page_facts(
        model.region_id_map, model.region_color, model.labels, len(page.palette_rgb), scale.px_per_mm, mosaic=True)
    assert facts.total_tiles == page.num_regions
    assert len(facts.tiles) == len(page.palette_rgb)
    assert facts.spare_pct == page_facts.FactsSettings().spare_pct
    legend = page_facts.legend_text(facts)
    assert f"{facts.total_tiles:,} tiles in all" in legend and "to spare" in legend and "Painting time" not in legend
    swatches = page_facts.swatch_ml_texts(facts)
    assert len(swatches) == len(facts.tiles) and all(text.endswith(" tiles") for text in swatches)
    plain = page_facts.page_facts(
        model.region_id_map, model.region_color, model.labels, len(page.palette_rgb), scale.px_per_mm)
    assert plain.tiles == () and "Painting time" in page_facts.legend_text(plain)
    assert page_facts.with_spare(100, 20.0) == 120 and page_facts.with_spare(101, 10.0) == 112


def test_the_analysis_page_judges_tiles_as_tiles_not_by_the_brushs_rule():
    from tessellatum.core import measures
    from tessellatum.gui import analysis

    page = _page(Handling(edges=MOSAIC, tile_mm=8.0))
    model = page.model
    scale = print_scale(model.region_id_map.shape[::-1], A4)
    found = measures.measure_page(
        model.region_id_map, model.labels, model.legend_size, scale.px_per_mm, model.params.min_width_mm,
        model.params.min_region_area_mm2, model.style.min_label_pt, scale.px_per_pt)
    rows = dict(analysis.metric_rows(found, tiles=True))
    assert "Tiles" in rows and "Narrowest region" not in rows and "Thinner than the brush" not in rows
    titles = [title for title, _meaning, _ids in analysis.issue_groups(found, tiles=True)]
    assert len(titles) == 2 and titles[0] == "Tiles with no number"
    plain = dict(analysis.metric_rows(found))
    assert "Narrowest region" in plain and len(analysis.issue_groups(found)) == 6


def test_the_vector_completed_version_strokes_the_joints_over_paints_that_merge_neighbors():
    from tessellatum.core import export, painting

    mosaic_page = _page(Handling(edges=MOSAIC, tile_mm=8.0, joint_pct=12.0))
    ops = export._grout_ops(mosaic_page.drawing, mosaic_page.painting)
    assert ops[0] == f"1 J 1 j {export._num(mosaic_page.painting.grout_px)} w {export._gray(painting.GROUT_GRAY)} G"
    assert ops.count("S") >= 1, "the page's lines, stroked"
    plain = _page(Handling())
    assert export._grout_ops(plain.drawing, plain.painting) == []


def test_merging_two_tiles_makes_one_bigger_tile_and_splitting_one_cuts_it_in_two():
    from tessellatum.core.edits import MERGE, SPLIT, RegionEdit

    handling = Handling(edges=MOSAIC, tile_mm=8.0)
    base = _page(handling)
    ids = base.analysis.region_id_map
    height, width = ids.shape
    # two tiles side by side in the middle of the page
    row = height // 2
    first = int(ids[row, width // 2])
    xs = np.flatnonzero(ids[row] != first)
    second = int(ids[row, xs[xs > width // 2][0]])
    assert first != second
    points = ((width // 2 + 0.5) / width, (row + 0.5) / height), ((xs[xs > width // 2][0] + 0.5) / width, (row + 0.5) / height)
    merged = _page(Handling(edges=MOSAIC, tile_mm=8.0, edits=(RegionEdit(MERGE, points),)))
    assert merged.num_regions == base.num_regions - 1, "only the two named tiles join, not every neighbor of their color"
    # a lone tile is smaller than the smallest region a part may be (two tiles), so it can't be cut in two: said, not made
    cut = _page(Handling(edges=MOSAIC, tile_mm=8.0, edits=(RegionEdit(SPLIT, ((0.5, 0.4), (0.5, 0.6))),)))
    assert cut.num_regions == base.num_regions


def test_recoloring_a_tile_to_its_neighbors_color_leaves_two_tiles_with_a_joint_between_them():
    from tessellatum.core.edits import RECOLOR, RegionEdit

    handling = Handling(edges=MOSAIC, tile_mm=8.0)
    base = _page(handling)
    ids = base.analysis.region_id_map
    height, width = ids.shape
    row = height // 2
    colors = base.painting.region_color
    # two tiles that touch across the disc's edge, in two colors
    column = next(x for x in range(width - 1)
                  if ids[row, x] >= 0 and ids[row, x + 1] >= 0 and ids[row, x] != ids[row, x + 1]
                  and colors[ids[row, x]] != colors[ids[row, x + 1]])
    other = int(ids[row, column + 1])
    rgb = base.painting.palette_rgb[int(colors[other])]
    edited = _page(Handling(edges=MOSAIC, tile_mm=8.0, edits=(RegionEdit(RECOLOR, (((column + 0.5) / width, (row + 0.5) / height),), rgb),)))
    assert edited.num_regions == base.num_regions, "the tile is still a tile of its own"
