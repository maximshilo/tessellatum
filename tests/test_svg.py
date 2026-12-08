"""The SVG export (``core/svg.py``): the PDF's drawing translated, so rendered it is the page the PDF prints; its legend
under it, its regions as hidden shapes by color, no text as text, the same bytes for the same page."""

import io
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image, ImageDraw

from tessellatum.core import export, svg
from tessellatum.core.legend import SWATCH_GAP_MM, SWATCH_MM, cell_mm
from tessellatum.core.painting import Version
from tessellatum.core.print_size import MM_PER_INCH, legend_paper, print_scale

from test_export import ALIGNED, PALETTE, _away_from_edges, _drawn, _full_page, _painted_full_page, _split

resvg_py = pytest.importorskip("resvg_py")
NS = {"svg": "http://www.w3.org/2000/svg"}


def _render(data: bytes, dpi: float) -> np.ndarray:
    """The SVG rendered by resvg at ``dpi``, on white: HxWx3 int."""
    png = bytes(resvg_py.svg_to_bytes(svg_string=data.decode("utf-8"), dpi=dpi, background="white"))
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)


@pytest.mark.parametrize("version", list(Version))
def test_rendered_the_svg_s_page_is_the_pdf_s(version):
    rendered, painting = _painted_full_page()
    drawing = rendered.drawing
    dpi = 150
    data = svg.svg_bytes(drawing, PALETTE, version, painting)

    image = _render(data, dpi)
    page = np.asarray(export.rasterize(drawing, dpi, version, painting)).astype(int)
    height, width = page.shape[:2]
    assert image.shape[1] == width  # the page as wide as the drawing, the legend under it
    difference = np.abs(image[:height] - page).max(axis=2)[1:-1, 1:-1]
    # Two renderers anti-alias an edge each its own way, and agree everywhere else; the page's last row and column are
    # part of a pixel, which each covers its own way.
    assert difference.mean() < 0.5
    assert (difference > 32).mean() < 0.002


def test_the_legend_is_under_the_page_its_swatches_in_their_colors_its_words_labelled():
    drawing = _full_page().drawing
    names = ["scarlet", "emerald", "sandy", "dark royal blue"]
    data = svg.svg_bytes(drawing, PALETTE, names=names)
    px_per_mm = 4.0
    image = _render(data, px_per_mm * MM_PER_INCH)

    page_w, page_h = print_scale(drawing.size, drawing.style.paper_format).printed_size_mm
    legend_w = legend_paper(drawing.style.paper_format).printable_mm()[0]
    left, top = (max(page_w, legend_w) - legend_w) / 2, page_h + export.LEGEND_GAP_MM
    width = cell_mm(drawing.style.legend_detail)
    for index, rgb in enumerate(PALETTE):  # one row: a swatch's corner, inside its frame, is its color
        x = left + SWATCH_GAP_MM + index * width + 1.5
        y = top + SWATCH_GAP_MM + 1.5
        assert tuple(image[round(y * px_per_mm), round(x * px_per_mm)]) == rgb
    assert image.shape[0] == pytest.approx((top + SWATCH_GAP_MM + SWATCH_MM + SWATCH_GAP_MM) * px_per_mm, abs=2)
    labels = re.findall(r'aria-label="([^"]*)"', data.decode("utf-8"))
    for name in names:
        assert name in labels
    assert "#C82828  RGB 200 40 40" in labels
    assert [str(i) for i in range(1, len(PALETTE) + 1)] == [label for label in labels if label.isdigit()][-4:]


def test_it_holds_no_text_no_image_and_the_same_page_gives_the_same_bytes():
    rendered, painting = _painted_full_page()
    data = svg.svg_bytes(rendered.drawing, PALETTE, Version.PAGE, painting)

    root = ET.fromstring(data)
    tags = {element.tag.split("}")[1] for element in root.iter()}
    assert "text" not in tags and "image" not in tags and "pattern" not in tags
    assert tags <= {"svg", "title", "rect", "defs", "path", "clipPath", "g", "use"}
    assert root.get("width").endswith("mm") and root.get("height").endswith("mm")
    assert data == svg.svg_bytes(rendered.drawing, PALETTE, Version.PAGE, painting)


def test_its_regions_are_hidden_shapes_by_color_and_shown_filled_they_are_the_painting():
    rendered, painting = _painted_full_page()
    drawing = rendered.drawing
    data = svg.svg_bytes(drawing, PALETTE, Version.PAGE, painting)
    root = ET.fromstring(data)
    regions = root.find("svg:g[@id='regions']", NS)
    assert regions.get("display") == "none"
    ids = painting.region_id_map
    found = {}
    for group in regions.findall("svg:g", NS):
        paint = int(group.get("id").removeprefix("color-")) - 1
        for shape in group.findall("svg:path", NS):
            found[int(shape.get("id").removeprefix("region-")) - 1] = paint
    assert found == {int(r): int(painting.region_color[r]) for r in np.unique(ids[ids >= 0])}

    # Shown, each group filled with its paint and the page and legend taken away: the painting, region for region.
    regions.attrib.pop("display")
    for group in regions.findall("svg:g", NS):
        paint = int(group.get("id").removeprefix("color-")) - 1
        group.set("fill", "#%02x%02x%02x" % PALETTE[paint])
    for name in ("page", "legend"):
        root.remove(root.find(f"svg:g[@id='{name}']", NS))
    dpi = print_scale(drawing.size, drawing.style.paper_format).dpi
    image = _render(ET.tostring(root), dpi)[: ids.shape[0], : ids.shape[1]]
    away = _away_from_edges(ids)
    np.testing.assert_array_equal(image[away], painting.paint()[away])


@pytest.mark.parametrize("char", [chr(c) for c in range(33, 127)])
def test_each_character_s_outline_is_the_font_s_glyph(char):
    em = 200
    glyph = svg._glyph_of(ord(char))
    scale = em / svg._number_font().units_per_em
    document = (f'<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300"><path fill="#000" '
                f'd="{svg._glyph_data(glyph)}" transform="matrix({scale} 0 0 {-scale} 50 230)"/></svg>')
    ours = _render(document.encode(), 96)[:, :, 0] < 128
    pillow = Image.new("L", (300, 300), 255)
    ImageDraw.Draw(pillow).text((50, 230), char, fill=0, font=export.font(em), anchor="ls")
    theirs = np.asarray(pillow) < 128
    # Pillow puts a glyph on whole pixels, so it may lie a pixel or two off: the best of the shifts within two.
    shifts = [np.roll(ours, (dy, dx), axis=(0, 1)) for dy in range(-2, 3) for dx in range(-2, 3)]
    assert max((shifted & theirs).sum() / max(1, (shifted | theirs).sum()) for shifted in shifts) > 0.9


def test_an_operator_it_does_not_know_is_refused():
    writer = svg._Writer(export._Document(keep=True))
    with pytest.raises(ValueError, match="doesn't know the PDF operator 'sh'"):
        writer.run("q /Sh0 sh Q", {})


def test_a_page_without_numbers_ink_or_lettering_or_a_painting_still_makes_a_valid_file():
    data = svg.svg_bytes(_drawn(ALIGNED, _split(ALIGNED), [0, 1]).drawing, PALETTE[:2])
    root = ET.fromstring(data)
    assert root.find("svg:g[@id='regions']", NS) is None
    assert root.find("svg:g[@id='page']", NS) is not None
