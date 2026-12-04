"""The page facts on the legend (``legend.LegendFacts``): a paragraph over the swatches, and each color's paint beside
its swatch, on the raster legend and on the PDF's legend sheets of every paper."""

import re

import numpy as np
import pytest

from tessellatum.core import export, page_facts
from tessellatum.core import legend as legend_module
from tessellatum.core.legend import (
    FACTS_PT,
    LEGEND_DETAILS,
    ML_COLUMN_MM,
    NAME_HEX_RGB,
    NUMBER_ONLY,
    SWATCH_GAP_MM,
    SWATCH_MM,
    TEXT_COLUMN_MM,
    TEXT_GAP_MM,
    LegendFacts,
    cell_mm,
    facts_height_mm,
    facts_lines,
    plain,
    render_legend,
    swatch_texts,
    text_width_mm,
)
from tessellatum.core.print_size import CUSTOM_MAX_MM, CUSTOM_MIN_MM, PAPERS, custom_paper, legend_paper

import pdf_reading

_MM_PER_PT = legend_module._MM_PER_PT
PALETTE = [(i * 4, 100, 255 - i * 4) for i in range(64)]
NAMES = [f"color number {i + 1} of the page" for i in range(64)]  # long enough to wrap beside the paint
FACTS = page_facts.PageFacts(
    page_facts.difficulty(30, np.full(500, 4.0), 200), (25.0, 48.0), tuple(0.4 + i * 1.7 for i in range(64)), ()
)
SHOWN = LegendFacts(page_facts.legend_text(FACTS, NAMES), page_facts.swatch_ml_texts(FACTS, None, NAMES))
_TEXT_OP = re.compile(r"BT /F1 (\S+) Tf 1 0 0 -1 (\S+) (\S+) Tm \(((?:[^\\)]|\\.)*)\) Tj ET")


def test_the_facts_text_is_plain_and_each_color_s_paint_short():
    assert SHOWN.text.startswith("Difficulty 7 of 10: small regions (half under 4 sq mm)"), SHOWN.text
    assert "about 25-50 hours (an estimate)" in SHOWN.text and plain(SHOWN.text) == SHOWN.text  # ASCII, as it prints
    assert SHOWN.ml[:3] == ("0.5 ml", "2.5 ml", "4 ml") and SHOWN.ml[-1] == "110 ml"
    assert max(text_width_mm(text, legend_module.DETAIL_PT * _MM_PER_PT) for text in SHOWN.ml) <= ML_COLUMN_MM


@pytest.mark.parametrize("detail", LEGEND_DETAILS)
def test_each_color_s_paint_is_on_its_name_s_line_right_aligned_the_cell_as_high(detail):
    size = legend_module.DETAIL_PT * _MM_PER_PT
    plain_texts = swatch_texts(PALETTE, detail, NAMES)
    texts = swatch_texts(PALETTE, detail, NAMES, ml=SHOWN.ml)
    for lines, before, ml in zip(texts, plain_texts, SHOWN.ml):
        paint = [line for line in lines if line.text == ml]
        assert len(paint) == 1
        if detail == NUMBER_ONLY:
            assert before == [] and lines == paint and paint[0].x_mm == SWATCH_MM + TEXT_GAP_MM
            continue
        right = SWATCH_MM + TEXT_GAP_MM + TEXT_COLUMN_MM
        assert paint[0].x_mm + text_width_mm(ml, size) == pytest.approx(right)
        assert paint[0].baseline_mm == lines[0].baseline_mm  # on the name's line
        assert lines[0].x_mm + text_width_mm(lines[0].text, lines[0].size_mm) + TEXT_GAP_MM <= paint[0].x_mm + 1e-6
        # The block stays within the swatch's height, as it was without the paint.
        cap = legend_module._cap_height()
        assert min(line.baseline_mm - cap * line.size_mm for line in lines) >= 0
        assert max(line.baseline_mm for line in lines) <= SWATCH_MM
    assert cell_mm(detail, ml=True) == (SWATCH_MM + SWATCH_GAP_MM + TEXT_GAP_MM + ML_COLUMN_MM
                                         if detail == NUMBER_ONLY else cell_mm(detail))


@pytest.mark.parametrize("detail", LEGEND_DETAILS)
def test_the_raster_legend_prints_the_facts_over_its_swatches(detail):
    px_per_mm = 11.81  # 300 dpi
    width = round(190 * px_per_mm)
    palette_bgr = np.array([rgb[::-1] for rgb in PALETTE], dtype=np.uint8)
    without = np.asarray(render_legend(palette_bgr, width, px_per_mm, detail, NAMES))
    with_facts = np.asarray(render_legend(palette_bgr, width, px_per_mm, detail, NAMES, facts=SHOWN))
    lines = facts_lines(SHOWN.text, 190 - 2 * SWATCH_GAP_MM)
    assert len(lines) == 2
    strip = round(facts_height_mm(lines) * px_per_mm)
    if detail != NUMBER_ONLY:  # the same cells, under the facts
        assert with_facts.shape[0] == without.shape[0] + strip
    ink = (with_facts[:strip] < 128).any(axis=2)
    rows, columns = np.nonzero(ink)
    assert rows.min() > SWATCH_GAP_MM * px_per_mm and rows.max() < strip  # two lines of text, inside the strip
    assert columns.min() >= SWATCH_GAP_MM * px_per_mm - 2 and columns.max() < width - SWATCH_GAP_MM * px_per_mm


def _papers():
    named = [paper for paper in PAPERS.values()]
    return named + [custom_paper(CUSTOM_MIN_MM, CUSTOM_MIN_MM), custom_paper(CUSTOM_MIN_MM, CUSTOM_MAX_MM)]


def _sheets(paper, detail=NAME_HEX_RGB, facts=SHOWN, mixes=None, names=NAMES):
    document = export._Document()
    numbers = document.font(export._number_font())
    export._legend_sheet(document, PALETTE, numbers, legend_paper(paper), detail, names, None, mixes, facts)
    return document.to_bytes()


@pytest.mark.parametrize("paper", _papers(), ids=lambda paper: f"{paper.name}-{paper.width_mm:g}x{paper.height_mm:g}")
def test_every_paper_s_legend_sheets_fit_the_facts_and_each_color_s_paint(paper):
    sheet = legend_paper(paper)
    area_w, area_h = sheet.printable_mm()
    found = pdf_reading.sheets(_sheets(paper))
    written = []
    for index, page in enumerate(found):
        for size, x, y, text in _TEXT_OP.findall(page["content"]):
            text = re.sub(r"\\(.)", r"\1", text)
            size, x, y = float(size), float(x), float(y)
            written.append((index, size, x, y, text))
            assert x >= 0 and x + text_width_mm(text, size) <= area_w + 1e-3, (text, x)
            assert 0 < y <= area_h
    # The paragraph: the 8 pt lines at the sheet's left, before any swatch, on the first sheet only.
    facts = [(index, y, text) for index, size, x, y, text in written
             if size == pytest.approx(FACTS_PT * _MM_PER_PT, abs=1e-3) and x == pytest.approx(SWATCH_GAP_MM)]
    assert " ".join(text for *_, text in facts) == plain(SHOWN.text)
    assert {index for index, *_ in facts} == {0}
    for ml in SHOWN.ml:
        assert ml in [text for *_, text in written]
    # The first swatch's top below the facts' last line.
    first = re.search(r"rg (\S+) (\S+) \S+ \S+ re f", found[0]["content"])
    assert float(first.group(2)) > max(y for _, y, _ in facts) + 1.0


def test_the_facts_print_on_the_a4_legend_sheet_read_back(tmp_path):
    pytest.importorskip("PySide6.QtPdf")
    path = tmp_path / "legend.pdf"
    path.write_bytes(_sheets(PAPERS["A4"]))
    sheet = pdf_reading.render(path, 0, 4.0).mean(axis=2)
    margin = PAPERS["A4"].margin_mm
    top = round(margin * 4)
    strip = sheet[top : top + round(facts_height_mm(facts_lines(SHOWN.text, 184)) * 4)]
    rows = np.nonzero((strip < 128).any(axis=1))[0]
    assert rows.size and rows.min() > SWATCH_GAP_MM * 4  # the paragraph's ink, under the gap


def test_with_mixed_colors_a_paint_s_amount_counts_its_mixes():
    palette = PALETTE[:3]
    mixes = [None, None, ["2 color number 1 of the page", "1 color number 2 of the page"]]
    facts = page_facts.facts_of(
        page_facts.PageBasis(FACTS.difficulty, 300, 30_000.0, (1000.0, 500.0, 1500.0)), mixes, NAMES[:3]
    )
    ml = page_facts.swatch_ml_texts(facts, mixes, NAMES[:3])
    own = [page_facts.shown_ml(value) for value in facts.color_ml]
    assert ml[2] == f"{own[2]:g} ml"
    assert ml[0].endswith("ml in all") and ml[1].endswith("ml in all")
    shown = LegendFacts(page_facts.legend_text(facts, NAMES[:3]), ml)
    document = export._Document()
    numbers = document.font(export._number_font())
    export._legend_sheet(document, palette, numbers, PAPERS["A4"], NAME_HEX_RGB, NAMES[:3], None, mixes, shown)
    content = pdf_reading.sheets(document.to_bytes())[0]["content"]
    assert all(f"({text})" in content for text in ml)


def test_on_a_screen_the_facts_are_the_difficulty_and_the_coloring_time():
    text = page_facts.legend_text(FACTS, NAMES, paint=False)
    assert text.startswith("Difficulty 7 of 10") and "Coloring time about 25-50 hours" in text and "ml" not in text
    mixed = page_facts.PageFacts(FACTS.difficulty, (1.0, 2.0), (1.0, 2.0), (("a", 1.0), ("b", 1.5), ("Mars black", 0.5)))
    assert page_facts.legend_text(mixed, ["a", "b"]).endswith("Mixed in too: Mars black (about 0.5 ml).")
