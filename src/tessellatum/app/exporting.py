"""Writing a made page to files: the one export path the window's Export, the Python API (``tessellatum.api``) and the
command line share. Qt-free (a PNG is drawn by ``export.rasterize``, which imports QtGui and QtPdf itself).

What the legend prints besides the colors is worked out here from the page and the document's settings: the recipes
that mix each color from the painter's paints (``mix_recipes``), the page facts (``legend_facts``), and the names a
palette file gives the colors (``palette_names``). ``export_warnings`` says what is wrong with an export before it is
written, as data (a code, an English sentence and its numbers), which the window words in its own language.

Every file is written to a temporary name beside it and renamed into place (``write_pdf``, ``write_png``,
``write_palette``), so a file is never left half written by a failure or a stop.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping

from tessellatum.core import difficulty, export, glass, mixing, page_facts, render, svg, swatches, tiling, yarn
from tessellatum.core.color_names import hex_code
from tessellatum.core.legend import NAME_RECIPE, LegendFacts
from tessellatum.core.painting import Version
from tessellatum.core.pipeline import GeneratedPage
from tessellatum.core.print_size import MM_PER_INCH, print_scale

LOW_DPI = 150  # under this, a PNG's lines and numbers print soft
SMALL_NUMBER_PT = 3.0  # under this, numbers are for a screen, zoomed in, rather than for paper
LOW, SMALL_NUMBERS, PROCREATE_SPLIT, ONE_SHEET = "low-dpi", "small-numbers", "procreate-split", "one-sheet"


@dataclass(frozen=True)
class Warning:  # noqa: A001 - an export's warning, by its own name in the API
    """What an export gets warned of: ``code`` (one of ``LOW``, ``SMALL_NUMBERS``, ``PROCREATE_SPLIT``, ``ONE_SHEET``), the warning in
    English (``message``), and the numbers it states (``values``)."""

    code: str
    message: str
    values: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))


def export_warnings(fmt: str, dpi: float | None, palette_format: str, colors: int, smallest_pt: float,
                    on_screen: bool, tiled: tuple[str, tuple[float, float]] | None = None) -> tuple[Warning, ...]:
    """The warnings an export of ``fmt`` ("PNG", "PDF", "SVG", "Palette") gets: at ``dpi`` (a PNG's), as ``palette_format``
    (a palette's), of a page of ``colors`` colors whose numbers print down to ``smallest_pt``, colored on a screen or on
    paper; ``tiled``, a PDF's (sheet's name, the page's printed size in mm) if it is tiled."""
    found = []
    if fmt == "PDF" and tiled is not None and tiling.fits_one_sheet(tiled[1], tiling.tile_sheet(tiled[0])):
        found.append(Warning(ONE_SHEET, f"The page fits on one sheet of {tiled[0]}: it needs no tiling (Print on: "
                                        "Its paper)."))
    if fmt == "PNG" and dpi is not None and dpi < LOW_DPI:
        found.append(Warning(LOW, f"Under {LOW_DPI} dpi, the lines and numbers print soft: {dpi:.0f} dpi is for a "
                                  "screen.", MappingProxyType({"dpi": float(dpi), "low_dpi": float(LOW_DPI)})))
    if fmt == "Palette" and palette_format == swatches.PROCREATE and colors > swatches.PROCREATE_MAX_SWATCHES:
        files = -(-colors // swatches.PROCREATE_MAX_SWATCHES)
        found.append(Warning(
            PROCREATE_SPLIT, f"Procreate holds {swatches.PROCREATE_MAX_SWATCHES} colors a palette: the {colors} colors "
                             f"are written as {files} files, each named for the colors it holds.",
            MappingProxyType({"colors": float(colors), "files": float(files),
                              "most": float(swatches.PROCREATE_MAX_SWATCHES)})))
    if fmt != "Palette" and not on_screen and smallest_pt < SMALL_NUMBER_PT:
        found.append(Warning(
            SMALL_NUMBERS, f"Numbers as small as {smallest_pt:g} pt are hard to read on paper; {SMALL_NUMBER_PT:g} pt "
                           "or more reads well (Smallest number, on the Document page).",
            MappingProxyType({"smallest_pt": float(smallest_pt), "small_pt": SMALL_NUMBER_PT})))
    return tuple(found)


# -- What the legend prints ------------------------------------------------------------------------------------------
class Recipes(list):
    """The legend's recipes, each color's lines, and ``needed``: with Fewest paints, the sentence that says which
    paints they're mixed from, over the legend's swatches (see ``legend.paragraph``); else empty."""

    needed: str = ""


def mix_recipes(palette_rgb, paints, fewest: bool = False, keep: int = 0) -> Recipes:
    """How to mix each of the colors ``palette_rgb`` from ``paints`` ((name, RGB) each), as the legend writes it: up to
    a second with many paints, so off a window's GUI thread. With ``fewest``, from as few of the paints as still mix
    them (``mixing.fewest_paints``, the first ``keep`` always among them: a few seconds), and the paints they're mixed
    from said."""
    paints = tuple(paints)
    if fewest:
        paints_rgb = [rgb for _name, rgb in paints]
        mixed_from = tuple(paints[i] for i in mixing.fewest_paints(palette_rgb, paints_rgb, keep))
    else:
        mixed_from = paints
    found = mixing.recipes(palette_rgb, [rgb for _name, rgb in mixed_from])
    made = Recipes(mixing.recipe_lines(recipe, mixed_from) for recipe in found)
    if fewest and found:
        used = sorted({paint for recipe in found for paint, _parts in recipe.parts})
        names = ", ".join(mixed_from[i][0] or hex_code(mixed_from[i][1]) for i in used)
        made.needed = f"Paints needed: {names} ({len(used)} of {len(paints)})."
    return made


def wants_recipes(legend: str, paints) -> bool:
    """Whether a legend of ``legend`` detail prints recipes mixed from ``paints``."""
    return legend == NAME_RECIPE and bool(paints)


def is_glass(page: GeneratedPage) -> bool:
    """Whether ``page`` is a pattern of pieces of glass, its pieces numbered by place and glass (see ``glass``)."""
    model = getattr(page, "model", None)
    return model is not None and bool(getattr(model, "piece_text", None))


def is_punch(page: GeneratedPage) -> bool:
    """Whether ``page`` is made for punch needle: worked from the back, its pattern printed mirrored."""
    model = getattr(page, "model", None)
    return model is not None and bool(getattr(getattr(model, "style", None), "mirror", False))


def yarn_facts_of(page: GeneratedPage, facts_settings: page_facts.FactsSettings) -> yarn.YarnFacts:
    """The yarn of ``page``, made for punch needle (made with a model), as its legend and the Analysis page tell it."""
    model = page.model
    height, width = model.region_id_map.shape
    px_per_mm = print_scale((width, height), page.drawing.style.paper_format).px_per_mm
    return yarn.yarn_facts(
        model.region_id_map, model.region_color, px_per_mm, len(page.palette_rgb), model.handling.loop_mm,
        facts_settings.stitch_spacing_mm, facts_settings.yarn_spare_pct,
    )


def yarn_legend(page: GeneratedPage, facts_settings: page_facts.FactsSettings) -> LegendFacts:
    """What the legend of ``page``, made for punch needle, prints of its facts when they are on it: that it is worked from
    the back, and the yarn, each color's beside its swatch."""
    found = yarn_facts_of(page, facts_settings)
    text = page_facts.yarn_legend_text(
        found, page.model.handling.loop_mm, facts_settings.stitch_spacing_mm, facts_settings.yarn_spare_pct)
    return LegendFacts(text, page_facts.yarn_swatch_texts(found))


def color_label(page: GeneratedPage, index: int) -> int | str:
    """What ``page``'s legend calls its color ``index``: its number, or on a pattern of glass its letter."""
    return glass.color_code(index) if is_glass(page) else index + 1


def glass_facts_of(page: GeneratedPage, facts_settings: page_facts.FactsSettings) -> glass.GlassFacts:
    """The facts of ``page``, a pattern of glass (made with a model), as its legend and the Analysis page tell them."""
    model = page.model
    height, width = model.region_id_map.shape
    px_per_mm = print_scale((width, height), page.drawing.style.paper_format).px_per_mm
    return glass.glass_facts(
        model.region_id_map, model.region_color, model.strokes, (width, height), px_per_mm, len(page.palette_rgb),
        facts_settings.glass_waste_pct,
    )


def glass_legend(page: GeneratedPage, facts_settings: page_facts.FactsSettings, on_legend: bool) -> LegendFacts | None:
    """What the legend of ``page`` prints of a pattern of glass: each swatch's glass letter always, and with ``on_legend``
    the facts too (what a number says, the pieces, the glass and the lead, each glass's area beside it); None for any
    other page."""
    if not is_glass(page):
        return None
    codes = tuple(glass.color_code(index) for index in range(len(page.palette_rgb)))
    if not on_legend:
        return LegendFacts("", None, codes)
    found = glass_facts_of(page, facts_settings)
    return LegendFacts(page_facts.glass_legend_text(found), page_facts.glass_swatch_texts(found), codes)


def legend_facts(facts: page_facts.PageFacts, page: GeneratedPage, paint: bool) -> LegendFacts:
    """``facts`` as ``page``'s legend prints them: the paragraph, and on ``paint`` (on paper) each color's paint."""
    names = list(page.color_names or ())
    ml = page_facts.swatch_ml_texts(facts, page.mixes, names) if paint else None
    return LegendFacts(page_facts.legend_text(facts, names, paint), ml)


def facts_of(page: GeneratedPage, facts_settings: page_facts.FactsSettings, medium: str) -> page_facts.PageFacts:
    """The page facts of ``page`` (made with a model), colored on ``medium``, as the Analysis page tells them."""
    model = page.model
    height, width = model.region_id_map.shape
    px_per_mm = print_scale((width, height), page.drawing.style.paper_format).px_per_mm
    return page_facts.page_facts(
        model.region_id_map, model.region_color, model.labels, len(page.palette_rgb), px_per_mm, page.mixes,
        page.color_names, facts_settings, screen=medium == difficulty.SCREEN_MEDIUM,
    )


def printed_facts(page: GeneratedPage, facts_settings: page_facts.FactsSettings, medium: str) -> LegendFacts | None:
    """What ``page``'s legend prints of its facts, if the settings put them on it, else None."""
    if page.model is None:
        return None
    if is_glass(page):
        return glass_legend(page, facts_settings, facts_settings.on_legend)
    if not facts_settings.on_legend:
        return None
    if is_punch(page):
        return yarn_legend(page, facts_settings)
    return legend_facts(facts_of(page, facts_settings, medium), page, medium != difficulty.SCREEN_MEDIUM)


def palette_names(page: GeneratedPage) -> list[str] | None:
    """The names a palette file gives ``page``'s colors: the legend's, a mixed color's with its recipe after it,
    "gray (1 Ivory black + 1 Titanium white)"."""
    if not page.color_names:
        return None
    if not page.mixes:
        return list(page.color_names)
    return [
        name if lines is None else f"{name} ({' + '.join(lines)})" for name, lines in zip(page.color_names, page.mixes)
    ]


def dpi_for_pixels(page: GeneratedPage, pixels: int) -> float:
    """The resolution a PNG of ``page`` is drawn at to be ``pixels`` along its long edge."""
    printed_long_mm = max(print_scale(page.page.size, page.drawing.style.paper_format).printed_size_mm)
    return pixels * MM_PER_INCH / printed_long_mm


# -- Writing ---------------------------------------------------------------------------------------------------------
def _atomic(path: Path, write: Callable[[Path], object]):
    """``write`` a file at a temporary name beside ``path`` (with its suffix), then rename it to ``path``."""
    path = Path(path)
    handle, temp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(handle)
    try:
        result = write(Path(temp))
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
    return result


def printed_drawing(page: GeneratedPage, version: Version):
    """What ``version`` of ``page`` prints from: its drawing, or on a page for punch needle, which is worked from the back,
    its mirror image for the pattern (the page and its lines), never for the color guide or the picture shown, which are
    the front (see ``render.mirrored``)."""
    drawing = page.drawing
    return render.mirrored(drawing) if drawing.style.mirror and version in (Version.PAGE, Version.LINES) else drawing


def write_pdf(page: GeneratedPage, path: Path, version: Version = Version.PAGE, recipes=None,
              facts: LegendFacts | None = None, tile: str | None = None,
              overlap_mm: float = tiling.OVERLAP_MM) -> tuple[int, int]:
    """``version`` of ``page`` (made as vectors) as a PDF at ``path``, its legend with ``recipes`` and ``facts``: on its
    paper, or with ``tile`` (a sheet's name, see ``tiling.TILE_SHEETS``) over sheets of it, overlapping by
    ``overlap_mm`` (see ``tiling``). Returns the page's pixels (width, height)."""
    if tile is None:
        _atomic(path, lambda temp: export.save_pdf(
            printed_drawing(page, version), page.palette_rgb, temp, version=version, painting=page.painting,
            names=page.color_names or None, recipes=recipes, mixes=page.mixes or None, facts=facts,
        ))
    else:
        sheet = tiling.tile_sheet(tile)
        _atomic(path, lambda temp: tiling.save_tiled_pdf(
            printed_drawing(page, version), page.palette_rgb, temp, sheet, overlap_mm, version=version, painting=page.painting,
            names=page.color_names or None, recipes=recipes, mixes=page.mixes or None, facts=facts,
        ))
    return page.page.size


def tile_grid(page: GeneratedPage, tile: str, overlap_mm: float = tiling.OVERLAP_MM) -> tiling.TileGrid:
    """The sheets of ``tile`` ``page`` prints on, overlapping by ``overlap_mm``."""
    paper = page.drawing.style.paper_format
    return tiling.tile_grid(print_scale(page.drawing.size, paper).printed_size_mm, tiling.tile_sheet(tile), overlap_mm)


def write_svg(page: GeneratedPage, path: Path, version: Version = Version.PAGE, recipes=None,
              facts: LegendFacts | None = None) -> tuple[int, int]:
    """``version`` of ``page`` (made as vectors) as an SVG at ``path``, its legend under it with ``recipes`` and
    ``facts``, its regions' shapes hidden under it (see ``svg``). Returns the page's pixels (width, height)."""
    _atomic(path, lambda temp: svg.save_svg(
        printed_drawing(page, version), page.palette_rgb, temp, version=version, painting=page.painting,
        names=page.color_names or None, recipes=recipes, mixes=page.mixes or None, facts=facts,
    ))
    return page.page.size


def write_png(page: GeneratedPage, path: Path, dpi: float, version: Version = Version.PAGE, recipes=None,
              facts: LegendFacts | None = None) -> tuple[int, int]:
    """``version`` of ``page`` (made as vectors) drawn as a PNG at ``dpi`` at ``path`` (see ``export.export_png``).
    Returns the PNG's page's pixels (width, height)."""
    return _atomic(path, lambda temp: export.export_png(
        printed_drawing(page, version), page.palette_rgb, temp, dpi, version, page.painting, names=page.color_names or None,
        recipes=recipes, mixes=page.mixes or None, facts=facts,
    ))


def write_palette(page: GeneratedPage, path: Path) -> list[Path]:
    """``page``'s colors as a palette file at ``path``, its format by its suffix (see ``swatches``): one file, or
    Procreate's several (``swatches.palette_files``). Returns the files written."""
    path = Path(path)
    folder = Path(tempfile.mkdtemp(prefix=f".{path.stem}-", dir=path.parent))
    try:
        swatches.save_palette(folder / path.name, page.palette_rgb, names=palette_names(page))
        written = swatches.palette_files(path, len(page.palette_rgb))
        for target in written:
            os.replace(folder / target.name, target)
        return written
    finally:
        shutil.rmtree(folder, ignore_errors=True)
