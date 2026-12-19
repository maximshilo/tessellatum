"""The mosaic's tile layout (``core.mosaic``): tiles of about one size, each inside one region, along the edges."""

import cv2
import numpy as np
import pytest

from tessellatum.core import mosaic


def _two_regions(height=240, width=320):
    ids = np.zeros((height, width), np.int32)
    ids[:, width // 2:] = 1
    return ids


def _disc_on_paper(size=300):
    ids = np.zeros((size, size), np.int32)
    cv2.circle(ids, (size // 2, size // 2), size // 3, 1, -1)
    return ids


def test_every_pixel_is_in_one_tile_and_no_tile_crosses_a_region():
    ids = _disc_on_paper()
    layout = mosaic.lay_tiles(ids, 18.0)
    owner = layout.tile_id_map
    assert owner.min() >= 0
    for tile in range(owner.max() + 1):
        assert len(np.unique(ids[owner == tile])) == 1, "a tile lies in two regions"
    assert (layout.region_of_tile[owner] == ids).all()


def test_pixels_in_no_region_are_in_no_tile():
    ids = _two_regions()
    ids[:30] = -1
    layout = mosaic.lay_tiles(ids, 20.0)
    assert (layout.tile_id_map[:30] == -1).all()
    assert (layout.tile_id_map[30:] >= 0).all()


def test_tiles_are_about_one_size():
    ids = _disc_on_paper(400)
    tile = 20.0
    layout = mosaic.lay_tiles(ids, tile)
    areas = np.bincount(layout.tile_id_map.ravel()).astype(float) / tile ** 2
    low, high = np.percentile(areas, [10, 90])
    assert 0.7 < low and high < 1.35
    assert abs(len(areas) - ids.size / tile ** 2) < 0.15 * ids.size / tile ** 2


def test_a_region_smaller_than_a_tile_still_has_one():
    ids = _two_regions()
    ids[100:104, 40:44] = 2
    layout = mosaic.lay_tiles(ids, 30.0)
    assert 2 in layout.region_of_tile


def test_the_layout_is_the_same_every_time_and_follows_the_seed():
    ids = _disc_on_paper()
    a = mosaic.lay_tiles(ids, 18.0, seed=3).tile_id_map
    assert (a == mosaic.lay_tiles(ids, 18.0, seed=3).tile_id_map).all()
    assert not (a == mosaic.lay_tiles(ids, 18.0, seed=4).tile_id_map).all()


def test_the_rows_follow_an_edge():
    ids = _two_regions()
    assert mosaic.alignment(mosaic.lay_tiles(ids, 20.0), ids, 20.0) > 0.8


def test_finer_tiles_in_an_area_make_more_tiles_there_and_fade_out():
    ids = np.zeros((300, 400), np.int32)
    fine = mosaic.fine_area([(140, 90, 90, 120)], ids.shape)
    layout = mosaic.lay_tiles(ids, 24.0, fine, 0.5)
    coarse = mosaic.lay_tiles(ids, 24.0)
    assert len(layout.sizes) > len(coarse.sizes)
    assert sorted(set(np.round(layout.sizes, 1))) == [12.0, 18.0, 24.0]
    inside = layout.tile_id_map[150:200, 160:200]
    assert np.median(layout.sizes[inside]) == 12.0
    assert np.median(layout.sizes[layout.tile_id_map[:40, :40]]) == 24.0


def test_a_tile_takes_the_legend_color_nearest_its_picture_not_its_regions():
    ids = np.zeros((60, 120), np.int32)
    picture = np.zeros(ids.shape + (3,), np.uint8)
    picture[:, :60] = (200, 30, 30)
    picture[:, 60:] = (30, 30, 200)
    palette = np.array([(200, 30, 30), (30, 30, 200)], np.uint8)
    layout = mosaic.lay_tiles(ids, 20.0)
    colors = mosaic.tile_colors(picture, layout.tile_id_map, palette)
    assert set(colors.tolist()) == {0, 1}, "one region, two tile colors"
    left = layout.tile_id_map[:, :50]
    assert (colors[np.unique(left)] == 0).all()


def test_the_layout_is_cancellable():
    ids = _disc_on_paper()

    def stop():
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        mosaic.lay_tiles(ids, 18.0, check_cancelled=stop)
