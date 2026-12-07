"""Save a page as SVG: the vector art its PDF prints, for Inkscape, a browser, a cutting machine's software or a print
shop.

The SVG is drawn from what the PDF writer draws (see ``export``): its sheets, as the content it writes for them, are
translated operator by operator into SVG. So the SVG and the PDF are one drawing, and the SVG keeps everything the
PDF's docstring promises -- the lines stroked with a round pen of their width on paper, the printed ink and the
letters as filled outlines, the paints along the page's lines, nothing an image -- by construction. The translation
covers the operators the PDF writer uses and refuses any other.

The file holds, top to bottom:

- the page, ``version`` of it, the printed area alone (no margins), at its printed size in millimeters;
- its legend under it, ``export.LEGEND_GAP_MM`` below, as the PNG's: the swatches across the printable width of the
  paper the PDF prints the legend on, in one piece rather than over sheets;
- hidden, under the page, each region as a closed shape (filled by the even-odd rule, so its holes are holes), grouped
  by paint (``color-1`` is the legend's color 1): to color the page in on a screen, or to cut it. Shown, they are
  white, under the page's lines and numbers; filling one colors that region.

No text is text: the numbers and the legend's words are the font's outlines, each glyph defined once and reused, so
they look the same in every program (Inkscape and cutting machines' software replace a font they are given, and
some refuse text), and each run of them is labelled with its text for a screen reader. The Darken and Multiply blend
modes the page uses are CSS ``mix-blend-mode``, which browsers and Inkscape read; a program that doesn't draws the
leaders over the lines and the tinted version's page over its wash.

The same page gives the same bytes.
"""

from __future__ import annotations

import re
import struct
from functools import lru_cache
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import quoteattr

import numpy as np

from tessellatum.core.boundaries import region_outlines, smoothing_length_px
from tessellatum.core.export import (
    FIRST_CHAR,
    LAST_CHAR,
    LEGEND_GAP_MM,
    _Document,
    _legend_sheet,
    _num,
    _number_font,
    _page_sheet,
    _path,
    _PT_PER_MM,
)
from tessellatum.core.legend import SWATCH_GAP_MM, LegendFacts
from tessellatum.core.painting import Painting, Version
from tessellatum.core.print_size import PaperFormat, legend_paper, print_scale
from tessellatum.core.render import PageDrawing

# The legend's sheet, as tall as any legend needs, so it is drawn in one piece (see ``export._legend_sheet``).
_LEGEND_SHEET_MM = 100_000.0
_BLENDS = {"Darken": "darken", "Multiply": "multiply", "Normal": None}
_CAPS = {0: "butt", 1: "round", 2: "square"}
_JOINS = {0: "miter", 1: "round", 2: "bevel"}
# A run of the lines a path's points are written in, "x y m" and "x y l" (see ``export._path``): translated at once.
_POINT_RUN = re.compile(r"(?:^-?[\d.]+ -?[\d.]+ [ml]$\n?)+", re.M)
_MOVE = re.compile(r"(-?[\d.]+) (-?[\d.]+) m")
# A content stream's words: a string, a name, or a number or operator.
_WORD = re.compile(r"\((?:\\.|[^\\)])*\)|/[^\s/\[\]()<>]+|[^\s()/\[\]<>]+")


def save_svg(
    drawing: PageDrawing,
    palette_rgb: Sequence[tuple[int, int, int]],
    path: Path,
    version: Version = Version.PAGE,
    painting: Painting | None = None,
    names: Sequence[str] | None = None,
    recipes: Sequence[Sequence[str]] | None = None,
    mixes: Sequence[Sequence[str] | None] | None = None,
    facts: LegendFacts | None = None,
) -> None:
    """Save ``version`` of the page laid out in ``drawing`` as an SVG, its legend under it and, with ``painting``, its
    regions' shapes hidden under it (see the module's docstring); the legend as ``export.save_pdf`` prints it, of
    ``palette_rgb``, ``names``, ``recipes``, ``mixes`` and ``facts``."""
    Path(path).write_bytes(svg_bytes(drawing, palette_rgb, version, painting, names, recipes, mixes, facts))


def svg_bytes(
    drawing: PageDrawing,
    palette_rgb: Sequence[tuple[int, int, int]],
    version: Version = Version.PAGE,
    painting: Painting | None = None,
    names: Sequence[str] | None = None,
    recipes: Sequence[Sequence[str]] | None = None,
    mixes: Sequence[Sequence[str] | None] | None = None,
    facts: LegendFacts | None = None,
) -> bytes:
    """The SVG ``save_svg`` writes."""
    document = _Document(keep=True)
    numbers = document.font(_number_font())
    _page_sheet(document, drawing, numbers, version, painting, bare=True)
    paper = legend_paper(drawing.style.paper_format)
    tall = PaperFormat(paper.name, paper.width_mm, _LEGEND_SHEET_MM, paper.margin_mm, paper.inches)
    (legend_mm,) = _legend_sheet(
        document, palette_rgb, numbers, tall, drawing.style.legend_detail, names, recipes, mixes, facts
    )
    (page_mm, page_ops, page_resources), (_, legend_ops, legend_resources) = document.sheets
    page_w, page_h = page_mm
    legend_w, legend_h = tall.printable_mm()[0], legend_mm + SWATCH_GAP_MM
    width, height = max(page_w, legend_w), page_h + LEGEND_GAP_MM + legend_h

    writer = _Writer(document)
    page_x, legend_x, legend_y = (width - page_w) / 2, (width - legend_w) / 2, page_h + LEGEND_GAP_MM
    if painting is not None:
        writer.out.append(_region_shapes(drawing, painting, page_x))
    # Each sheet as the PDF draws it, y up from its bottom left corner, turned y down where it goes on the drawing.
    writer.group(f"matrix(1 0 0 -1 {_pt(page_x)} {_pt(page_h)})", 'id="page"')
    writer.run(page_ops, page_resources)
    writer.close()
    shift_x, shift_y = _pt(legend_x - tall.margin_mm), _pt(legend_y - tall.margin_mm + _LEGEND_SHEET_MM)
    writer.group(f"matrix(1 0 0 -1 {shift_x} {shift_y})", 'id="legend"')
    writer.run(legend_ops, legend_resources)
    writer.close()

    head = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
        f'width="{_num(width)}mm" height="{_num(height)}mm" viewBox="0 0 {_pt(width)} {_pt(height)}">',
        "<title>Coloring page</title>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    defs = writer.defs()
    return "\n".join([*head, *defs, *writer.out, "</svg>", ""]).encode("utf-8")


def _pt(mm: float) -> str:
    return _num(mm * _PT_PER_MM)


def _region_shapes(drawing: PageDrawing, painting: Painting, page_x: float) -> str:
    """Each of the painting's regions as a closed shape, in its paint's group, all hidden: the page's regions in its
    pixels, placed as the page sheet places them."""
    size = drawing.size
    paper = drawing.style.paper_format
    pt_per_px = _PT_PER_MM / print_scale(size, paper).px_per_mm
    smoothing_px = smoothing_length_px(size, drawing.style.line_smoothing_mm, paper)
    region_color = np.asarray(painting.region_color)
    by_paint: dict[int, list[str]] = {}
    for region, rings in sorted(region_outlines(painting.region_id_map, smoothing_px).items()):
        d = _path_data(_path(rings, offset=0.5))
        by_paint.setdefault(int(region_color[region]), []).append(f'<path id="region-{region + 1}" d="{d}"/>')
    out = [
        f'<g id="regions" display="none" fill="#ffffff" fill-rule="evenodd" '
        f'transform="matrix({_num(pt_per_px, 8)} 0 0 {_num(pt_per_px, 8)} {_pt(page_x)} 0)">'
    ]
    for paint in sorted(by_paint):
        out.append(f'<g id="color-{paint + 1}">')
        out += by_paint[paint]
        out.append("</g>")
    out.append("</g>")
    return "\n".join(out)


def _path_data(construction: str) -> str:
    """A PDF path's construction operators (m, l, c, re, h), as SVG path data."""
    out = []
    at = 0
    for run in _POINT_RUN.finditer(construction):
        out += _words_to_data(_WORD.findall(construction[at : run.start()]))
        out.append(_points_to_data(run.group()))
        at = run.end()
    out += _words_to_data(_WORD.findall(construction[at:]))
    return " ".join(part for part in out if part)


def _points_to_data(run: str) -> str:
    """A run of "x y m" and "x y l" lines as path data: a move starts each subpath, the points after it are lines."""
    return _MOVE.sub(r"M\1 \2", run).replace(" l", "").replace("\n", " ").strip()


def _words_to_data(words: list[str]) -> list[str]:
    out, operands = [], []
    for word in words:
        if word in ("m", "l", "c", "re", "h"):
            out.append(_construct(word, operands))
            operands = []
        else:
            operands.append(word)
    if operands:
        raise ValueError(f"a path left unfinished: {' '.join(operands)!r}")
    return out


def _construct(op: str, operands: list[str]) -> str:
    if op == "m":
        return f"M{operands[0]} {operands[1]}"
    if op == "l":
        return f"L{operands[0]} {operands[1]}"
    if op == "c":
        return "C" + " ".join(operands)
    if op == "h":
        return "Z"
    x, y, w, h = (float(v) for v in operands)  # re
    return f"M{_num(x)} {_num(y)}H{_num(x + w)}V{_num(y + h)}H{_num(x)}Z"


class _Writer:
    """Draws a PDF writer's content streams as SVG: the graphics state they set, and each path, clip, text and form
    they paint, as elements in ``out``."""

    def __init__(self, document: _Document) -> None:
        self.document = document
        self.out: list[str] = []
        self.glyphs: dict[int, str] = {}  # each glyph used, by its number in the font: its outline
        self.clips: list[str] = []
        self.opened = [0]  # the groups opened at each level of the graphics state's stack
        self.state = [_State()]

    def group(self, transform: str | None = None, attributes: str = "") -> None:
        parts = [attributes] if attributes else []
        if transform:
            parts.append(f'transform="{transform}"')
        self.out.append(f"<g {' '.join(parts)}>" if parts else "<g>")
        self.opened[-1] += 1

    def close(self) -> None:
        self.out.append("</g>")
        self.opened[-1] -= 1

    def defs(self) -> list[str]:
        if not self.glyphs and not self.clips:
            return []
        glyphs = [f'<path id="glyph-{number}" d="{d}"/>' for number, d in sorted(self.glyphs.items()) if d]
        return ["<defs>", *glyphs, *self.clips, "</defs>"]

    def run(self, content: str, resources: dict[str, dict[str, int]]) -> None:
        """Draw ``content``, a content stream the PDF writer wrote, with its ``resources``."""
        operands: list[str] = []
        path: list[str] = []
        clip: str | None = None
        text_matrix = None
        font_size = 0.0
        at = 0
        segments = []
        for run in _POINT_RUN.finditer(content):
            segments.append((content[at : run.start()], None))
            segments.append((None, run.group()))
            at = run.end()
        segments.append((content[at:], None))
        for words, points in segments:
            if points is not None:
                if operands:
                    raise ValueError(f"operands before a path's points: {operands!r}")
                path.append(_points_to_data(points))
                continue
            for word in _WORD.findall(words):
                if not _is_operator(word):
                    operands.append(word)
                    continue
                state = self.state[-1]
                if word in ("m", "l", "c", "re", "h"):
                    path.append(_construct(word, operands))
                elif word in ("S", "f", "f*", "B", "B*", "n"):
                    if word == "n" and clip is not None:
                        self._clip(" ".join(path), clip)
                        clip = None
                    elif word != "n":
                        self._paint(" ".join(path), word, state)
                    path = []
                elif word in ("W", "W*"):
                    clip = "evenodd" if word == "W*" else "nonzero"
                elif word == "q":
                    self.state.append(state.copy())
                    self.opened.append(0)
                elif word == "Q":
                    for _ in range(self.opened.pop()):
                        self.out.append("</g>")
                    self.state.pop()
                elif word == "cm":
                    self.group(f"matrix({' '.join(operands)})")
                elif word == "g":
                    state.fill = _rgb([operands[0]] * 3)
                elif word == "G":
                    state.stroke = _rgb([operands[0]] * 3)
                elif word == "rg":
                    state.fill = _rgb(operands)
                elif word == "RG":
                    state.stroke = _rgb(operands)
                elif word == "w":
                    state.width = operands[0]
                elif word == "J":
                    state.cap = _CAPS[int(operands[0])]
                elif word == "j":
                    state.join = _JOINS[int(operands[0])]
                elif word == "gs":
                    state.blend = self._blend(resources["ExtGState"][operands[0][1:]])
                elif word == "BT":
                    text_matrix = None
                elif word == "ET":
                    text_matrix = None
                elif word == "Tf":
                    if operands[0][1:] not in resources.get("Font", {}):
                        raise ValueError(f"no such font: {operands[0]}")
                    font_size = float(operands[1])
                elif word == "Tm":
                    text_matrix = [float(v) for v in operands]
                elif word == "Tj":
                    if text_matrix is None:
                        raise ValueError("text shown with no place set")
                    self._text(_unescape(operands[0]), text_matrix, font_size, state)
                elif word == "Do":
                    self._form(resources["XObject"][operands[0][1:]], state)
                else:
                    raise ValueError(f"the SVG writer doesn't know the PDF operator {word!r}")
                operands = []
        if operands or path:
            raise ValueError("a content stream left unfinished")

    def _paint(self, d: str, op: str, state: _State) -> None:
        attributes = []
        if op in ("f", "f*", "B", "B*"):
            attributes.append(f'fill="{state.fill}"')
            if op in ("f*", "B*"):
                attributes.append('fill-rule="evenodd"')
        else:
            attributes.append('fill="none"')
        if op in ("S", "B", "B*"):
            attributes += [f'stroke="{state.stroke}"', f'stroke-width="{state.width}"']
            if state.cap != "butt":
                attributes.append(f'stroke-linecap="{state.cap}"')
            if state.join != "miter":
                attributes.append(f'stroke-linejoin="{state.join}"')
            else:
                attributes.append('stroke-miterlimit="10"')  # a PDF's, where SVG's is 4
        if state.blend:
            attributes.append(f'style="mix-blend-mode:{state.blend}"')
        self.out.append(f'<path d="{d}" {" ".join(attributes)}/>')

    def _clip(self, d: str, rule: str) -> None:
        number = len(self.clips) + 1
        rule_attribute = ' clip-rule="evenodd"' if rule == "evenodd" else ""
        self.clips.append(f'<clipPath id="clip-{number}"><path d="{d}"{rule_attribute}/></clipPath>')
        self.group(None, f'clip-path="url(#clip-{number})"')

    def _blend(self, number: int) -> str | None:
        found = re.search(rb"/BM /(\w+)", self.document.body(number))
        name = found.group(1).decode() if found else "Normal"
        if name not in _BLENDS:
            raise ValueError(f"the SVG writer doesn't know the blend mode {name}")
        return _BLENDS[name]

    def _form(self, number: int, state: _State) -> None:
        """A form XObject drawn here, as its own group: isolated if it says so, blended into what is under it."""
        entries, data = self.document.streams[number]
        styles = []
        if "/I true" in entries:
            styles.append("isolation:isolate")
        if state.blend:
            styles.append(f"mix-blend-mode:{state.blend}")
        self.group(None, f'style="{";".join(styles)}"' if styles else "")
        self.state.append(_State())
        self.opened.append(0)
        self.run(data.decode("latin-1"), _form_resources(entries))
        for _ in range(self.opened.pop()):
            self.out.append("</g>")
        self.state.pop()
        self.close()

    def _text(self, text: str, matrix: list[float], size: float, state: _State) -> None:
        """``text`` in the numbers' font at ``size``, set by the text ``matrix`` (a, b, c, d, e, f): each glyph its
        outline, moved along by the font's advances, as a PDF reader sets it."""
        face = _number_font()
        a, b, c, d, e, f = matrix
        scale = size / face.units_per_em
        x = 0.0
        uses = []
        for char in text:
            code = ord(char)
            if not FIRST_CHAR <= code <= LAST_CHAR:
                raise ValueError(f"the SVG writer writes printable ASCII only, got {text!r}")
            glyph = _glyph_of(code)
            if char != " " and glyph not in self.glyphs:
                self.glyphs[glyph] = _glyph_data(glyph)
            if self.glyphs.get(glyph):
                m = [a * scale, b * scale, c * scale, d * scale, a * x + e, b * x + f]
                uses.append(f'<use xlink:href="#glyph-{glyph}" transform="matrix({" ".join(_num(v, 6) for v in m)})"/>')
            x += face.advances[code - FIRST_CHAR] * scale
        blend = f' style="mix-blend-mode:{state.blend}"' if state.blend else ""
        self.out.append(f'<g aria-label={quoteattr(text)} fill="{state.fill}"{blend}>' + "".join(uses) + "</g>")


class _State:
    """The part of a PDF's graphics state the PDF writer sets."""

    def __init__(self) -> None:
        self.fill = "#000000"
        self.stroke = "#000000"
        self.width = "1"
        self.cap = "butt"
        self.join = "miter"
        self.blend: str | None = None

    def copy(self) -> _State:
        copied = _State()
        copied.__dict__.update(self.__dict__)
        return copied


def _is_operator(word: str) -> bool:
    return word[0].isalpha() or word in ("f*", "B*", "W*")


def _rgb(components: Sequence[str]) -> str:
    return "#" + "".join(f"{round(float(v) * 255):02x}" for v in components)


def _unescape(string: str) -> str:
    """A PDF string's text (see ``export._text``)."""
    return re.sub(r"\\(.)", r"\1", string[1:-1])


def _form_resources(entries: str) -> dict[str, dict[str, int]]:
    """A form XObject's resources, as its dictionary's entries name them: "/Font << /F1 5 0 R >> ..."."""
    resources: dict[str, dict[str, int]] = {}
    for kind, inner in re.findall(r"/(\w+) << ((?:/\w+ \d+ 0 R ?)+)>>", entries):
        resources[kind] = {name: int(number) for name, number in re.findall(r"/(\w+) (\d+) 0 R", inner)}
    return resources


# -- The font's outlines ---------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _font_tables() -> tuple[bytes, dict[str, int], int]:
    data = _number_font().data
    tables = {}
    for i in range(struct.unpack(">H", data[4:6])[0]):
        tag, _checksum, offset, _length = struct.unpack(">4sIII", data[12 + 16 * i : 28 + 16 * i])
        tables[tag.decode("latin-1")] = offset
    long_offsets = struct.unpack(">h", data[tables["head"] + 50 : tables["head"] + 52])[0] == 1
    return data, tables, long_offsets


@lru_cache(maxsize=None)
def _glyph_of(code: int) -> int:
    from tessellatum.core.export import _cmap_bmp

    data, tables, _ = _font_tables()
    return _cmap_bmp(data, tables["cmap"]).get(code, 0)


def _glyph_span(glyph: int) -> tuple[int, int]:
    data, tables, long_offsets = _font_tables()
    loca = tables["loca"]
    if long_offsets:
        start, end = struct.unpack(">II", data[loca + 4 * glyph : loca + 4 * glyph + 8])
    else:
        start, end = (2 * v for v in struct.unpack(">HH", data[loca + 2 * glyph : loca + 2 * glyph + 4]))
    return tables["glyf"] + start, end - start


@lru_cache(maxsize=None)
def _glyph_contours(glyph: int) -> tuple[tuple[tuple[float, float, bool], ...], ...]:
    """Glyph ``glyph``'s contours in font units, y up: each a ring of (x, y, on the curve) points; a composite glyph's
    parts placed as it says."""
    data, _, _ = _font_tables()
    at, length = _glyph_span(glyph)
    if length == 0:
        return ()
    contours = struct.unpack(">h", data[at : at + 2])[0]
    at += 10
    if contours >= 0:
        ends = struct.unpack(f">{contours}H", data[at : at + 2 * contours])
        at += 2 * contours
        at += 2 + struct.unpack(">H", data[at : at + 2])[0]  # past the instructions
        count = ends[-1] + 1 if ends else 0
        flags = []
        while len(flags) < count:
            flag = data[at]
            at += 1
            repeat = 0
            if flag & 8:
                repeat = data[at]
                at += 1
            flags += [flag] * (1 + repeat)
        coordinates = []
        for short, same in ((2, 16), (4, 32)):  # x, then y
            value, values = 0, []
            for flag in flags:
                if flag & short:
                    delta = data[at]
                    at += 1
                    value += delta if flag & same else -delta
                elif not flag & same:
                    value += struct.unpack(">h", data[at : at + 2])[0]
                    at += 2
                values.append(value)
            coordinates.append(values)
        points = [(x, y, bool(flag & 1)) for x, y, flag in zip(*coordinates, flags)]
        rings, start = [], 0
        for end in ends:
            rings.append(tuple(points[start : end + 1]))
            start = end + 1
        return tuple(rings)
    rings = []
    while True:  # a composite: its parts, each moved and scaled
        flags, part = struct.unpack(">HH", data[at : at + 4])
        at += 4
        if flags & 1:
            dx, dy = struct.unpack(">hh", data[at : at + 4])
            at += 4
        else:
            dx, dy = struct.unpack(">bb", data[at : at + 2])
            at += 2
        if not flags & 2:
            raise ValueError("a composite glyph placed by its points, which the SVG writer doesn't do")
        xx, xy, yx, yy = 1.0, 0.0, 0.0, 1.0
        if flags & 8:
            xx = yy = struct.unpack(">h", data[at : at + 2])[0] / 16384
            at += 2
        elif flags & 0x40:
            xx, yy = (v / 16384 for v in struct.unpack(">hh", data[at : at + 4]))
            at += 4
        elif flags & 0x80:
            xx, xy, yx, yy = (v / 16384 for v in struct.unpack(">hhhh", data[at : at + 8]))
            at += 8
        for ring in _glyph_contours(part):
            rings.append(tuple((xx * x + yx * y + dx, xy * x + yy * y + dy, on) for x, y, on in ring))
        if not flags & 0x20:
            return tuple(rings)


def _glyph_data(glyph: int) -> str:
    """Glyph ``glyph``'s outline as path data, in font units, y up: quadratic curves, a point between two off the
    curve taken as on it, as TrueType draws them. Empty for a glyph with no outline."""
    out = []
    for ring in _glyph_contours(glyph):
        if not ring:
            continue
        points = list(ring)
        start = next((i for i, p in enumerate(points) if p[2]), None)
        if start is None:  # all off the curve: start between the first two, and go round from the second
            (x0, y0, _), (x1, y1, _) = points[0], points[1 % len(points)]
            points = [((x0 + x1) / 2, (y0 + y1) / 2, True), *points[1:], points[0]]
        else:
            points = points[start:] + points[:start]
        x, y, _ = points[0]
        parts = [f"M{_num(x)} {_num(y)}"]
        control = None
        for px, py, on in points[1:] + [points[0]]:
            if on:
                parts.append(f"Q{_num(control[0])} {_num(control[1])} {_num(px)} {_num(py)}" if control else
                             f"L{_num(px)} {_num(py)}")
                control = None
            elif control is None:
                control = (px, py)
            else:
                mx, my = (control[0] + px) / 2, (control[1] + py) / 2
                parts.append(f"Q{_num(control[0])} {_num(control[1])} {_num(mx)} {_num(my)}")
                control = (px, py)
        parts.append("Z")
        out.append("".join(parts))
    return "".join(out)

