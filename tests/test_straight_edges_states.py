"""Edges: Straight with everything it can meet (straight-edges T4): a blank background, a look, the detail brush, a
tiled export, a face. Each state of the plan's interactions table (plans/straight-edges/UX.md) that isn't a
settings test."""

import numpy as np
import pytest

from tessellatum import api
from tessellatum.core import pipeline, redraw
from tessellatum.core.strokes import MORE, DetailStroke

from test_leave_blank import _picture, cut_out  # noqa: F401 - the disk, and the cut-out standing in for the model


def _page(picture, *, preview=True, **more) -> api.Page:
    return api.make_page(picture, api.settings("Medium", **more), preview=preview)


def test_next_to_a_blank_background_the_cut_stays_as_it_was_cut(tmp_path, cut_out):
    picture = _picture(tmp_path)
    smooth = _page(picture, background="Leave blank")
    facets = _page(picture, background="Leave blank", edges="Straight")
    assert facets._page.model.left_blank and facets._page.model.straight
    # the blank is the same pixels, so the subject's edge is the cut itself
    assert np.array_equal(facets._page.model.region_id_map < 0, smooth._page.model.region_id_map < 0)
    assert facets._page.model.sketch and len(facets._page.model.sketch) == len(smooth._page.model.sketch)
    # the facets inside the subject are not the smooth page's
    assert not np.array_equal(facets._page.model.region_id_map, smooth._page.model.region_id_map)


def test_in_a_look_the_facets_are_made_of_the_look_s_colors(tmp_path):
    picture = _picture(tmp_path)
    grays = _page(picture, look="Grays", edges="Straight")
    assert grays._page.model.straight
    for r, g, b in grays._page.palette_rgb:
        assert r == g == b


def test_the_detail_brush_still_moves_the_facets(tmp_path):
    import cv2

    from test_straight_edges import _picture as blobs

    cv2.imwrite(str(tmp_path / "blobs.png"), blobs())
    picture = api.open_picture(tmp_path / "blobs.png")
    base = api.settings("Hard", edges="Straight")
    stroked = base.replace(strokes=(DetailStroke(MORE, 0.4, ((0.5, 0.5),), regions=3, smoothing=3),))
    plain, more = api.make_page(picture, base, preview=True), api.make_page(picture, stroked, preview=True)
    assert more.regions > plain.regions  # more detail where it was painted
    assert more._page.model.straight


def test_a_straight_page_is_closed_and_numbered_at_print_size(tmp_path):
    picture = _picture(tmp_path)
    page = _page(picture, edges="Straight", preview=False)
    model = page._page.model
    ids = page._page.painting.region_id_map
    assert ids.shape[1] > model.region_id_map.shape[1]  # drawn larger than the page it was made at
    assert (ids >= 0).all() and len(np.unique(ids)) == page.regions
    # no two regions meet at print size that did not meet on the page made
    assert redraw.contacts(ids) <= redraw.contacts(model.region_id_map)


def test_a_straight_page_prints_on_sheets(tmp_path):
    picture = _picture(tmp_path)
    page = _page(picture, edges="Straight", paper="A3")
    api.save_pdf(page, tmp_path / "tiled.pdf", tile="A4")
    assert (tmp_path / "tiled.pdf").stat().st_size > 2000


def test_the_notice_for_line_art_is_shown_with_the_page(tmp_path):
    from pathlib import Path

    import cv2

    path = Path(__file__).resolve().parent / "sample_images" / "m-cartoon-bold-lines-girl.png"
    if not path.exists():
        pytest.skip("the sample image isn't here")
    page = api.make_page(api.open_picture(path), api.settings("Beginner", edges="Straight"), preview=True)
    assert page._page.notice == pipeline.STRAIGHT_LINE_ART and not page._page.model.straight
