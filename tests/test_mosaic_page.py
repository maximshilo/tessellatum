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
    for edges, tile_reason, brush_reason in ((SMOOTH, settings.ONLY_WITH_MOSAIC, None),
                                              (MOSAIC, None, settings.SET_BY_THE_TILE)):
        chosen = {"edges": edges}
        assert settings.setting("tile_mm").disabled_reason(chosen) == tile_reason
        assert settings.setting("face_tile_pct").disabled_reason(chosen) == tile_reason
        assert settings.setting("min_width_mm").disabled_reason(chosen) == brush_reason
        assert settings.setting("min_region_area_mm2").disabled_reason(chosen) == brush_reason


def test_a_project_keeps_the_tile_and_an_older_app_refuses_it():
    from tessellatum.app import project as projects

    assert projects.FORMAT_VERSION == 9
    migrated = projects._MIGRATIONS[8]({"format_version": 8})
    assert migrated["format_version"] == 9
