"""Print a page larger than the printer's sheet over several sheets: tiles that overlap, to be joined into the page.

A page made for a large paper -- A2, A1, a canvas, a custom size -- keeps its size: it is the same page, cut into
windows the printable area of an ordinary sheet (A4, Letter, A3, Tabloid), each overlapping its neighbors by
``overlap_mm``, so the joined sheets hold the page with nothing lost at a join. The grid takes the fewest sheets,
upright or turned, and is centered on the page, so what the windows hold past the page is shared out evenly.

The PDF (``save_tiled_pdf``) holds, in order:

- **the assembly map**: the page drawn small, the windows over it, each named by its column letter and row number
  ("B2"), and how the sheets go together;
- **the sheets**, row by row, each its window of the page, at the page's own size. A number a window's edge crosses
  prints whole, out into the margin, so it is never cut (its other sheet holds it too, wholly or in part). In the
  margins: the sheet's name and place, its neighbors' names by the edges they share, marks at both ends of each
  overlap (where the neighbor's edge lies, and where its own does), and a 50 mm bar (2 in on a sheet sized in inches)
  to measure before painting, as a print dialog set to fit the page to the sheet shrinks it;
- **the legend**, on sheets of the same paper.

The page is drawn once, as a form the map and every sheet place, so the file holds it once. Nothing is an image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from tessellatum.core.export import (
    _Document,
    _gray,
    _legend_sheet,
    _num,
    _number_font,
    _number_ops,
    _page_content,
    _PT_PER_MM,
    _text,
)
from tessellatum.core.legend import LegendFacts, text_width_mm
from tessellatum.core.painting import Painting, Version
from tessellatum.core.print_size import A3, A4, LETTER, MM_PER_INCH, PT_PER_INCH, TABLOID, PaperFormat, print_scale
from tessellatum.core.render import PageDrawing

# The sheets a page can be tiled onto: what home printers take.
TILE_SHEETS = {sheet.name: sheet for sheet in (A4, LETTER, A3, TABLOID)}
OVERLAP_MM = 10.0  # how much of the page two neighbors both print, by default
MIN_OVERLAP_MM, MAX_OVERLAP_MM = 0.0, 50.0

# The margins' text and marks, on paper.
TEXT_PT = 8.0
TOP_BASELINE_MM = 4.5  # above the window: the top margin's text
BOTTOM_BASELINE_MM = 5.0  # below the window: the bottom margin's
NEIGHBOR_GRAY = 110
MARK_FROM_MM, MARK_TO_MM = 0.5, 3.0  # a mark's ends, from the window's edge out into the margin
MARK_WIDTH_MM = 0.2
BAR_MM, BAR_IN = 50.0, 2.0  # the measuring bar: 50 mm, or 2 in on a sheet sized in inches
BAR_Y_MM = 3.5  # below the window
BAR_AFTER_MM = 5.0  # past the left overlap's marks
BAR_TICK_MM, BAR_END_TICK_MM = 1.2, 2.4
MAP_TITLE_PT, MAP_TEXT_PT, MAP_NAME_PT = 11.0, 8.0, 14.0
MAP_LINE_MM = 0.3
_MM_PER_PT = MM_PER_INCH / PT_PER_INCH


@dataclass(frozen=True)
class TileGrid:
    """A page of ``page_mm`` (its printed size) cut into ``columns`` by ``rows`` windows, each the printable area of
    ``sheet`` (turned, if ``landscape``), neighbors overlapping by ``overlap_mm``."""

    page_mm: tuple[float, float]
    sheet: PaperFormat
    landscape: bool
    overlap_mm: float
    columns: int
    rows: int

    @property
    def count(self) -> int:
        return self.columns * self.rows

    @property
    def sheet_mm(self) -> tuple[float, float]:
        """The sheet's size as it is printed, (width, height)."""
        return (self.sheet.height_mm, self.sheet.width_mm) if self.landscape else (self.sheet.width_mm,
                                                                                    self.sheet.height_mm)

    @property
    def window_mm(self) -> tuple[float, float]:
        return self.sheet.printable_mm(self.landscape)

    def window(self, column: int, row: int) -> tuple[float, float, float, float]:
        """Window (``column``, ``row``) from 0, as (left, top, width, height) in millimeters on the page from its top
        left corner: the grid centered on the page."""
        (w, h), o = self.window_mm, self.overlap_mm
        left = (self.page_mm[0] - (self.columns * w - (self.columns - 1) * o)) / 2
        top = (self.page_mm[1] - (self.rows * h - (self.rows - 1) * o)) / 2
        return left + column * (w - o), top + row * (h - o), w, h


def tile_grid(page_mm: tuple[float, float], sheet: PaperFormat, overlap_mm: float = OVERLAP_MM) -> TileGrid:
    """The grid of ``sheet``s a page printed ``page_mm`` (width, height) large is cut into: the fewest sheets, upright
    or turned (upright when it is as few)."""
    best = None
    for landscape in (False, True):
        window_w, window_h = sheet.printable_mm(landscape)
        if not 0 <= overlap_mm < min(window_w, window_h) / 2:
            raise ValueError(f"an overlap of {overlap_mm:g} mm leaves too little of a {sheet.name} sheet")
        columns, rows = _across(page_mm[0], window_w, overlap_mm), _across(page_mm[1], window_h, overlap_mm)
        if best is None or columns * rows < best.count:
            best = TileGrid((float(page_mm[0]), float(page_mm[1])), sheet, landscape, float(overlap_mm), columns, rows)
    return best


def _across(span: float, window: float, overlap: float) -> int:
    """How many windows of ``window``, each overlapping the next by ``overlap``, cover ``span``."""
    if span <= window + 1e-9:
        return 1
    return math.ceil((span - overlap) / (window - overlap) - 1e-9)


def default_sheet(paper: PaperFormat) -> PaperFormat:
    """The sheet a page made for ``paper`` is tiled onto unless another is asked for: Letter where the paper is sized
    in inches, A4 otherwise."""
    return LETTER if paper.inches else A4


def tile_sheet(name: str) -> PaperFormat:
    """The sheet named ``name`` (any case) a page can be tiled onto (see ``TILE_SHEETS``). Raises ValueError."""
    for sheet_name, sheet in TILE_SHEETS.items():
        if sheet_name.lower() == str(name).strip().lower():
            return sheet
    raise ValueError(f"there is no sheet {name!r} to tile onto: {', '.join(TILE_SHEETS)}")


def fits_one_sheet(page_mm: tuple[float, float], sheet: PaperFormat) -> bool:
    """Whether a page printed ``page_mm`` large fits the printable area of one ``sheet``, either way round."""
    return any(page_mm[0] <= w + 1e-9 and page_mm[1] <= h + 1e-9 for w, h in (sheet.printable_mm(False),
                                                                              sheet.printable_mm(True)))


def column_name(column: int) -> str:
    """Column ``column`` (from 0) by letter: A to Z, then AA, AB..."""
    name = ""
    column += 1
    while column:
        column, rest = divmod(column - 1, 26)
        name = chr(ord("A") + rest) + name
    return name


def tile_name(column: int, row: int) -> str:
    """A sheet's name: its column's letter and its row's number from 1 ("B2")."""
    return f"{column_name(column)}{row + 1}"


def save_tiled_pdf(
    drawing: PageDrawing,
    palette_rgb: Sequence[tuple[int, int, int]],
    path: Path,
    sheet: PaperFormat,
    overlap_mm: float = OVERLAP_MM,
    version: Version = Version.PAGE,
    painting: Painting | None = None,
    names: Sequence[str] | None = None,
    recipes: Sequence[Sequence[str]] | None = None,
    mixes: Sequence[Sequence[str] | None] | None = None,
    facts: LegendFacts | None = None,
) -> TileGrid:
    """Save ``version`` of the page laid out in ``drawing`` as a PDF of ``sheet``s it is tiled over, ``overlap_mm``
    apart (see the module's docstring), its legend with ``names``, ``recipes``, ``mixes`` and ``facts`` (as
    ``export.save_pdf`` prints it). Returns the grid."""
    scale = print_scale(drawing.size, drawing.style.paper_format)
    grid = tile_grid(scale.printed_size_mm, sheet, overlap_mm)
    document = _Document()
    numbers = document.font(_number_font())
    content, resources = _page_content(document, drawing, numbers, version, painting)
    page = document.form((0, 0, *drawing.size), "\n".join(content), resources)
    pt_per_px = _PT_PER_MM / scale.px_per_mm
    sheet_resources = {"Font": {"F1": numbers}, "XObject": {"Pf": page}}

    document.page(grid.sheet_mm, "\n".join(_map_ops(grid, drawing, pt_per_px)), sheet_resources)
    whole = version in (Version.PAGE, Version.TINTED)  # the versions with numbers
    for row in range(grid.rows):
        for column in range(grid.columns):
            ops = _tile_ops(grid, column, row, drawing, pt_per_px, scale.px_per_mm, whole)
            document.page(grid.sheet_mm, "\n".join(ops), sheet_resources)
    _legend_sheet(document, palette_rgb, numbers, sheet, drawing.style.legend_detail, names, recipes, mixes, facts)
    Path(path).write_bytes(document.to_bytes())
    return grid


# -- A sheet ---------------------------------------------------------------------------------------------------------
class _Sheet:
    """Drawing on a sheet of ``size_mm`` in millimeters from its top left corner, y down, as PDF operators."""

    def __init__(self, size_mm: tuple[float, float]) -> None:
        self.height = size_mm[1]
        self.ops: list[str] = []

    def x(self, mm: float) -> str:
        return _num(mm * _PT_PER_MM)

    def y(self, mm: float) -> str:
        return _num((self.height - mm) * _PT_PER_MM)

    def rect(self, left: float, top: float, width: float, height: float) -> str:
        return f"{self.x(left)} {self.y(top + height)} {_num(width * _PT_PER_MM)} {_num(height * _PT_PER_MM)} re"

    def line(self, x0: float, y0: float, x1: float, y1: float, width_mm: float, gray: int = 0) -> None:
        self.ops.append(f"{_gray(gray)} G {_num(width_mm * _PT_PER_MM)} w {self.x(x0)} {self.y(y0)} m "
                        f"{self.x(x1)} {self.y(y1)} l S")

    def text(self, text: str, x: float, baseline: float, size_pt: float, gray: int = 0, align: str = "left") -> None:
        width = text_width_mm(text, size_pt * _MM_PER_PT)
        x -= {"left": 0.0, "center": width / 2, "right": width}[align]
        self.ops.append(f"{_gray(gray)} g BT /F1 {_num(size_pt)} Tf 1 0 0 1 {self.x(x)} {self.y(baseline)} Tm "
                        f"{_text(text)} Tj ET")

    def place_page(self, left: float, top: float, mm_per_px: float) -> str:
        """The page's form placed with its top left corner at (``left``, ``top``), ``mm_per_px`` a pixel."""
        a = mm_per_px * _PT_PER_MM
        return f"q {_num(a, 8)} 0 0 {_num(-a, 8)} {self.x(left)} {self.y(top)} cm"


def _tile_ops(grid: TileGrid, column: int, row: int, drawing: PageDrawing, pt_per_px: float, px_per_mm: float,
              whole: bool) -> list[str]:
    """Sheet (``column``, ``row``): its window of the page, the numbers its edges cross whole, its margins."""
    sheet = _Sheet(grid.sheet_mm)
    margin = grid.sheet.margin_mm
    left, top, width, height = grid.window(column, row)
    origin = (margin - left, margin - top)  # where the page's top left corner lies on the sheet
    mm_per_px = 1 / px_per_mm
    sheet.ops += ["q", f"{sheet.rect(margin, margin, width, height)} W n", sheet.place_page(*origin, mm_per_px),
                  "/Pf Do", "Q", "Q"]
    if whole:
        crossed = [label for label in drawing.labels if _crosses(label.box, left, top, width, height, px_per_mm)]
        if crossed:  # drawn again outside the window, so each prints whole
            sheet_w, sheet_h = grid.sheet_mm
            sheet.ops += ["q", f"{sheet.rect(0, 0, sheet_w, sheet_h)} {sheet.rect(margin, margin, width, height)} W* n",
                          sheet.place_page(*origin, mm_per_px), *_number_ops(drawing, crossed), "Q", "Q"]
    _margins(sheet, grid, column, row)
    return sheet.ops


def _crosses(box: Sequence[float], left: float, top: float, width: float, height: float, px_per_mm: float) -> bool:
    """Whether a number's ``box`` (page pixels) lies partly in the window (millimeters on the page), partly out."""
    x0, y0, x1, y1 = (v / px_per_mm for v in box)
    inside = left <= x0 and x1 <= left + width and top <= y0 and y1 <= top + height
    meets = x1 > left and x0 < left + width and y1 > top and y0 < top + height
    return meets and not inside


def _margins(sheet: _Sheet, grid: TileGrid, column: int, row: int) -> None:
    """A sheet's margins: its name and place, its neighbors' names, the overlaps' marks, the measuring bar."""
    margin, overlap = grid.sheet.margin_mm, grid.overlap_mm
    width, height = grid.window_mm
    right, bottom = margin + width, margin + height
    sheet_w, _ = grid.sheet_mm
    name = tile_name(column, row)
    top_baseline = margin - TOP_BASELINE_MM
    sheet.text(f"{name}: column {column_name(column)} of {grid.columns}, row {row + 1} of {grid.rows}", margin,
               top_baseline, TEXT_PT)
    bar = f"{BAR_IN:g} in" if grid.sheet.inches else f"{BAR_MM:g} mm"
    sheet.text(f"Print at 100% (Actual size): the bar below is {bar}", right, top_baseline, TEXT_PT, align="right")
    # The neighbors, by the edges they share; and at each such edge, marks where the overlap starts and ends.
    neighbors = {
        "left": (column - 1, row) if column > 0 else None,
        "right": (column + 1, row) if column < grid.columns - 1 else None,
        "top": (column, row - 1) if row > 0 else None,
        "bottom": (column, row + 1) if row < grid.rows - 1 else None,
    }
    middle_x, middle_y = margin + width / 2, margin + height / 2
    size_mm = TEXT_PT * _MM_PER_PT
    for side, neighbor in neighbors.items():
        if neighbor is None:
            continue
        other = tile_name(*neighbor)
        if side == "left":
            sheet.text(other, margin - 1.5, middle_y + size_mm / 3, TEXT_PT, NEIGHBOR_GRAY, align="right")
            across = (margin, margin + overlap)
        elif side == "right":
            sheet.text(other, right + 1.5, middle_y + size_mm / 3, TEXT_PT, NEIGHBOR_GRAY)
            across = (right - overlap, right)
        elif side == "top":
            sheet.text(other, middle_x, top_baseline, TEXT_PT, NEIGHBOR_GRAY, align="center")
            down = (margin, margin + overlap)
        else:
            sheet.text(other, middle_x, bottom + BOTTOM_BASELINE_MM, TEXT_PT, NEIGHBOR_GRAY, align="center")
            down = (bottom - overlap, bottom)
        if side in ("left", "right"):
            for x in across:  # in the top and bottom margins
                sheet.line(x, margin - MARK_FROM_MM, x, margin - MARK_TO_MM, MARK_WIDTH_MM)
                sheet.line(x, bottom + MARK_FROM_MM, x, bottom + MARK_TO_MM, MARK_WIDTH_MM)
        else:
            for y in down:  # in the left and right margins
                sheet.line(margin - MARK_FROM_MM, y, margin - MARK_TO_MM, y, MARK_WIDTH_MM)
                sheet.line(right + MARK_FROM_MM, y, right + MARK_TO_MM, y, MARK_WIDTH_MM)
    _measuring_bar(sheet, grid.sheet.inches, margin + overlap + BAR_AFTER_MM, bottom + BAR_Y_MM)


def _measuring_bar(sheet: _Sheet, inches: bool, left: float, y: float) -> None:
    """A bar 50 mm long (2 in where the sheet is sized in inches), ticked along, its length written after it."""
    length = BAR_IN * MM_PER_INCH if inches else BAR_MM
    step = length / (4 if inches else 5)  # half inches, or centimeters
    sheet.line(left, y, left + length, y, MARK_WIDTH_MM)
    for i in range(round(length / step) + 1):
        tick = BAR_END_TICK_MM if i in (0, round(length / step)) else BAR_TICK_MM
        sheet.line(left + i * step, y - tick / 2, left + i * step, y + tick / 2, MARK_WIDTH_MM)
    label = f"{BAR_IN:g} in" if inches else f"{BAR_MM:g} mm"
    sheet.text(label, left + length + 2.0, y + TEXT_PT * _MM_PER_PT / 3, TEXT_PT)


# -- The assembly map ------------------------------------------------------------------------------------------------
def _map_ops(grid: TileGrid, drawing: PageDrawing, pt_per_px: float) -> list[str]:
    """The first sheet: how the sheets go together, then the page drawn small with the windows over it, named."""
    sheet = _Sheet(grid.sheet_mm)
    margin = grid.sheet.margin_mm
    area_w, area_h = grid.window_mm
    title = (f"{grid.count} sheets of {grid.sheet.name}: {grid.columns} columns by {grid.rows} rows, "
             f"each overlapping the next by {grid.overlap_mm:g} mm")
    lines = _wrapped(
        "Print at 100% (Actual size), and check each sheet's measuring bar. Join the sheets in the order of the map: "
        "lay each on its neighbor so the page matches across the overlap, between the marks in the margins, and tape "
        "it from the back.",
        area_w, MAP_TEXT_PT,
    )
    baseline = margin + MAP_TITLE_PT * _MM_PER_PT
    sheet.text(title, margin, baseline, MAP_TITLE_PT)
    for line in lines:
        baseline += MAP_TEXT_PT * _MM_PER_PT * 1.4
        sheet.text(line, margin, baseline, MAP_TEXT_PT)
    top = baseline + 4.0
    # The windows' extent, which may reach past the page: the map shows all of it.
    first, last = grid.window(0, 0), grid.window(grid.columns - 1, grid.rows - 1)
    span_left, span_top = min(0.0, first[0]), min(0.0, first[1])
    span_w = max(grid.page_mm[0], last[0] + last[2]) - span_left
    span_h = max(grid.page_mm[1], last[1] + last[3]) - span_top
    k = min(area_w / span_w, (margin + area_h - top) / span_h)  # map millimeters a page millimeter
    x0 = margin + (area_w - span_w * k) / 2 - span_left * k
    y0 = top - span_top * k
    page_w, page_h = grid.page_mm
    sheet.ops += [sheet.place_page(x0, y0, k * page_w / drawing.size[0]), "/Pf Do", "Q"]
    sheet.ops.append(f"{_gray(0)} G {_num(MAP_LINE_MM * _PT_PER_MM)} w {sheet.rect(x0, y0, page_w * k, page_h * k)} S")
    for row in range(grid.rows):
        for column in range(grid.columns):
            left, top_mm, width, height = grid.window(column, row)
            sheet.ops.append(f"{_gray(NEIGHBOR_GRAY)} G {_num(MAP_LINE_MM * _PT_PER_MM)} w "
                             f"{sheet.rect(x0 + left * k, y0 + top_mm * k, width * k, height * k)} S")
            sheet.text(tile_name(column, row), x0 + (left + width / 2) * k,
                       y0 + (top_mm + height / 2) * k + MAP_NAME_PT * _MM_PER_PT / 3, MAP_NAME_PT, 0, align="center")
    return sheet.ops


def _wrapped(text: str, width_mm: float, size_pt: float) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and text_width_mm(candidate, size_pt * _MM_PER_PT) > width_mm:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + [line] if line else lines
