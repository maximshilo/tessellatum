"""Tiled printing (``core/tiling.py``): a page larger than the printer's sheet cut into overlapping windows of the
sheet's printable area, the fewest; each sheet its window of the page at the page's size, a number its edge crosses
printed whole; the assembly map first, the legend last. Checked by rendering, never by printing."""

import re

import cv2
import numpy as np
import pytest

from tessellatum.core import export, tiling
from tessellatum.core.painting import Painting, Version
from tessellatum.core.print_size import A1, A4, LETTER, TABLOID, PaperFormat, print_scale
from tessellatum.core.regions import extract_regions
from tessellatum.core.render import PageStyle, render_page

import pdf_reading
from pdf_reading import PT_PER_MM

PALETTE = [(200, 40, 40), (40, 160, 60), (230, 210, 120), (20, 20, 120)]
PX_PER_MM = 4.0  # the renders': with the page below, every window's edge falls on a whole pixel
# On A2, 1435 x 900 px prints 574 x 360 mm, 2.5 px a millimeter: on landscape A4 sheets, 3 by 2 windows of 277 x 190 mm,
# the grid reaching 118.5 mm past the page's left edge and 5 mm past its top.
SIZE = (1435, 900)


def _page(size=SIZE, paper="A2"):
    """A page of circles in four colors, each numbered, made for ``paper``, laid out as an export lays it out."""
    width, height = size
    ids = np.full((height, width), 0, np.int32)
    region = 1
    for y in range(45, height, 110):
        for x in range(45, width, 110):
            cv2.circle(ids, (x, y), 42, region, -1)
            region += 1
    colors = (np.arange(region) % len(PALETTE)).astype(np.int32)
    regions = extract_regions(ids, colors)
    rendered = render_page(size, regions, ids, PageStyle(paper=paper), vector=True)
    return rendered, Painting(ids, colors, PALETTE, rendered.picture_ink, rendered.drawing.ink_gray)


def _bare_page(drawing, version=Version.PAGE, painting=None) -> np.ndarray:
    """The page alone, as a sheet its printed size, rendered: what each window is cut from."""
    document = export._Document()
    export._page_sheet(document, drawing, document.font(export._number_font()), version, painting, bare=True)
    return document.to_bytes()


def _render_bytes(tmp_path, data: bytes, index: int, name: str) -> np.ndarray:
    path = tmp_path / name
    path.write_bytes(data)
    return pdf_reading.render(path, index, PX_PER_MM)


def test_the_grid_is_the_fewest_sheets_centered_on_the_page_neighbors_overlapping():
    grid = tiling.tile_grid((574.0, 360.0), A4)
    assert (grid.landscape, grid.columns, grid.rows) == (True, 3, 2)  # upright, it would be 4 by 2
    windows = [grid.window(c, r) for r in range(grid.rows) for c in range(grid.columns)]
    assert windows[0][:2] == pytest.approx((-118.5, -5.0)) and windows[0][2:] == pytest.approx((277.0, 190.0))
    # Each overlaps the next by the overlap, and the grid reaches as far past the page on each side.
    assert windows[0][0] + 277 - windows[1][0] == pytest.approx(10.0)
    assert windows[0][1] + 190 - windows[3][1] == pytest.approx(10.0)
    last = windows[-1]
    assert last[0] + last[2] - 574 == pytest.approx(-windows[0][0])
    assert last[1] + last[3] - 360 == pytest.approx(-windows[0][1])
    # An A1 page on A4, Letter and Tabloid; a page that fits a sheet takes one.
    a1 = print_scale((2000, 2828), A1).printed_size_mm
    assert tiling.tile_grid(a1, A4).count == 15 and tiling.tile_grid(a1, TABLOID).count == 6  # 3 by 5; 3 by 2
    assert tiling.tile_grid(a1, LETTER).count >= 15
    assert tiling.tile_grid((180.0, 250.0), A4).count == 1
    assert tiling.fits_one_sheet((250.0, 180.0), A4) and not tiling.fits_one_sheet((300.0, 180.0), A4)
    with pytest.raises(ValueError, match="overlap"):
        tiling.tile_grid((574.0, 360.0), A4, overlap_mm=100)


def test_sheets_are_named_by_column_letter_and_row_number():
    assert [tiling.column_name(c) for c in (0, 1, 25, 26, 27, 51, 52)] == ["A", "B", "Z", "AA", "AB", "AZ", "BA"]
    assert tiling.tile_name(1, 0) == "B1"


@pytest.mark.parametrize("version", list(Version))
def test_each_sheet_prints_its_window_of_the_page_at_the_page_s_size(tmp_path, version):
    rendered, painting = _page()
    drawing = rendered.drawing
    path = tmp_path / "tiles.pdf"
    grid = tiling.save_tiled_pdf(drawing, PALETTE, path, A4, version=version, painting=painting)
    assert (grid.columns, grid.rows, grid.landscape) == (3, 2, True)
    sheets = pdf_reading.sheets(path.read_bytes())
    assert len(sheets) == 1 + grid.count + 1  # the map, the sheets, the legend
    boxes = re.findall(rb"/MediaBox \[0 0 (\S+) (\S+)\]", path.read_bytes())
    for w, h in boxes[: 1 + grid.count]:  # the map and the sheets: landscape A4
        assert (float(w), float(h)) == (pytest.approx(297 * PT_PER_MM, abs=0.01), pytest.approx(210 * PT_PER_MM, abs=0.01))

    page = _render_bytes(tmp_path, _bare_page(drawing, version, painting), 0, "bare.pdf")
    width_px, height_px = round(277 * PX_PER_MM), round(190 * PX_PER_MM)
    paper = _paper(grid, page)
    # The pixels just past the page's edges: PDFium rounds the clip that cuts the edge's line in half out to whole
    # pixels, by a hair's breadth, on a sheet the page is moved on; not the page's own.
    left0, top0 = (round(-v * PX_PER_MM) for v in grid.window(0, 0)[:2])
    edge = np.zeros(paper.shape[:2], bool)
    edge[[top0 - 1, top0 + page.shape[0]], :] = True
    edge[:, [left0 - 1, left0 + page.shape[1]]] = True
    margin = round(10 * PX_PER_MM)
    for row in range(grid.rows):
        for column in range(grid.columns):
            sheet = pdf_reading.render(path, 1 + row * grid.columns + column, PX_PER_MM)
            x, y = (round((v - grid.window(0, 0)[i]) * PX_PER_MM) for i, v in enumerate(grid.window(column, row)[:2]))
            window = sheet[margin : margin + height_px, margin : margin + width_px]
            expected = paper[y : y + height_px, x : x + width_px]
            difference = np.abs(window - expected).max(axis=2)
            difference[edge[y : y + height_px, x : x + width_px]] = 0
            assert difference.mean() < 0.3, (column, row)
            assert (difference > 32).mean() < 0.001, (column, row)


def _paper(grid, page):
    """The page rendered on white paper as far as the grid reaches, in render pixels from the grid's top left corner."""
    left0, top0 = (round(-v * PX_PER_MM) for v in grid.window(0, 0)[:2])
    paper = np.full((top0 + page.shape[0] + top0 + 4, left0 + page.shape[1] + left0 + 4, 3), 255.0)
    paper[top0 : top0 + page.shape[0], left0 : left0 + page.shape[1]] = page
    return paper


def test_a_number_a_sheet_s_edge_crosses_prints_whole_on_it(tmp_path):
    rendered, _ = _page()
    drawing = rendered.drawing
    path = tmp_path / "tiles.pdf"
    grid = tiling.save_tiled_pdf(drawing, PALETTE, path, A4)
    paper = _paper(grid, _render_bytes(tmp_path, _bare_page(drawing), 0, "bare.pdf"))
    px_per_mm = print_scale(drawing.size, drawing.style.paper_format).px_per_mm
    margin = round(10 * PX_PER_MM)
    crossed = 0
    for row in range(grid.rows):
        for column in range(grid.columns):
            left, top, width, height = grid.window(column, row)
            sheet = pdf_reading.render(path, 1 + row * grid.columns + column, PX_PER_MM)
            x, y = (round((v - grid.window(0, 0)[i]) * PX_PER_MM) for i, v in enumerate((left, top)))
            for label in drawing.labels:
                if not tiling._crosses(label.box, left, top, width, height, px_per_mm):
                    continue
                crossed += 1
                # The number's box, on the sheet from the window's corner and on the page from the grid's: alike,
                # out in the margin as well as in the window.
                x0, y0, x1, y1 = (round((v / px_per_mm - (left, top)[i % 2]) * PX_PER_MM) for i, v in enumerate(label.box))
                on_sheet = sheet[margin + y0 : margin + y1, margin + x0 : margin + x1]
                on_page = paper[y + y0 : y + y1, x + x0 : x + x1]
                assert (on_page.min(axis=2) < 128).sum() > 10  # the number's ink
                difference = np.abs(on_sheet - on_page).max(axis=2)
                assert difference.mean() < 2 and (difference > 64).mean() < 0.01, (label.text, column, row)
    assert crossed >= 4


def test_the_margins_name_the_sheet_and_its_neighbors_and_carry_the_bar_and_the_map_names_every_sheet(tmp_path):
    rendered, _ = _page()
    path = tmp_path / "tiles.pdf"
    grid = tiling.save_tiled_pdf(rendered.drawing, PALETTE, path, A4)
    sheets = pdf_reading.sheets(path.read_bytes())
    texts = [[re.sub(r"\\(.)", r"\1", text) for text in re.findall(r"\(((?:\\.|[^\\)])*)\) Tj", sheet["content"])]
             for sheet in sheets]
    assert texts[0][0] == "6 sheets of A4: 3 columns by 2 rows, each overlapping the next by 10 mm"
    assert {"A1", "B1", "C1", "A2", "B2", "C2"} <= set(texts[0])
    b1 = texts[1 + 1]
    assert "B1: column B of 3, row 1 of 2" in b1 and "50 mm" in b1
    assert any(t.startswith("Print at 100% (Actual size)") for t in b1)
    assert {"A1", "C1", "B2"} <= set(b1) and "B0" not in b1
    assert path.read_bytes() == (tiling.save_tiled_pdf(rendered.drawing, PALETTE, tmp_path / "again.pdf", A4) and
                                 (tmp_path / "again.pdf").read_bytes())


def test_a_sheet_sized_in_inches_measures_2_inches():
    sheet = tiling._Sheet((LETTER.width_mm, LETTER.height_mm))
    tiling._measuring_bar(sheet, True, 25.0, 270.0)
    assert any("(2 in) Tj" in op for op in sheet.ops)
    lines = [op for op in sheet.ops if op.endswith(" l S")]
    x = [float(re.search(r"w (\S+) \S+ m (\S+)", op).group(2)) for op in lines]
    assert max(x) - min(x) == pytest.approx(2 * 72, abs=0.01)  # 2 in: 144 pt


def test_a_custom_sheet_and_the_legend_on_the_tile_sheet(tmp_path):
    rendered, _ = _page()
    path = tmp_path / "tiles.pdf"
    tiling.save_tiled_pdf(rendered.drawing, PALETTE, path, PaperFormat("Small", 150.0, 200.0, 10.0), overlap_mm=20)
    boxes = re.findall(rb"/MediaBox \[0 0 (\S+) (\S+)\]", path.read_bytes())
    legend_w, legend_h = (float(v) / PT_PER_MM for v in boxes[-1])
    assert (legend_w, legend_h) == (pytest.approx(150, abs=0.01), pytest.approx(200, abs=0.01))
