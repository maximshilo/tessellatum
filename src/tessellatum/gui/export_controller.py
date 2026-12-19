"""The export: the dialog's state, writing a page or a palette, and the preview's page laid out to print.

``ExportController`` runs the export for the main window, which builds it and hands it the jobs it started: a page
made afresh to export (``EXPORT``), the preview's page laid out at print size (``PRINT_LAYOUT``, for the zoom as well),
the file written (``SAVE``) and the legend's recipes mixed (``RECIPES``). It reads the window through ``ExportHost``:
the panel, the jobs, the page shown, the status bar, the notifications and the two questions only a dialog can ask (the
file to write, and whether to replace a palette's other files), so a test can stand a fake in for the window.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from tessellatum.app import exporting
from tessellatum.app.exporting import (
    glass_legend, is_glass, is_punch, legend_facts, mix_recipes, printed_facts, yarn_legend,
)
from tessellatum.app.jobs import EXPORT, PRINT_LAYOUT, RECIPES, SAVE, Job, page_task
from tessellatum.core import difficulty, export, pipeline, swatches, tiling
from tessellatum.core.difficulty import SCREEN_MEDIUM
from tessellatum.core.legend import NAME_RECIPE, LegendFacts
from tessellatum.core.painting import Version
from tessellatum.core.pipeline import GeneratedPage
from tessellatum.core.print_size import MM_PER_INCH, legend_paper, print_scale
from tessellatum.gui.controls_panel import DPI, PALETTE
from tessellatum.gui.export_dialog import ExportState, palette_pixmap, pixmap_of, warnings_for
from tessellatum.gui.i18n import translate
from tessellatum.gui.notifications import ERROR, SUCCESS, WARNING, show_in_folder
from tessellatum.gui.status import BUSY, CANCELLED, DONE, FAILED

NOT_MIXED = object()  # recipes asked for but not mixed yet (see ExportController.recipes)


class ExportHost(Protocol):
    """What the export reads of the window: a test's fake needs only the members its export reaches."""

    controls: Any  # the settings panel (``ControlsPanel``)
    jobs: Any  # the window's ``JobManager``
    document: Any
    preview: Any  # the canvas: it asks for the page at print size past its own pixels, and shows it
    results: Any  # the pages kept (``ResultCache``)
    export_dialog: Any
    files: Any  # the document's files (``FileController``): the folder a file is asked for in
    pages: Any  # the pages made (``PageController``): whether one is being made, the picture it is of, its key
    current_page: GeneratedPage | None
    current_image_bgr: np.ndarray | None

    def _say(self, text: str, state: str = ...) -> None: ...
    def notify(self, kind: str, text: str, actions: Any = ...) -> None: ...
    def _details(self) -> tuple[str, object]: ...
    def _refresh_compare(self) -> None: ...
    def _on_worker_failed(self, message: str) -> None: ...
    def ask_export_path(self, start: str, file_filter: str) -> str: ...
    def confirm_replace(self, paths: list[Path]) -> bool: ...


@dataclass(frozen=True)
class PendingExport:
    """An export asked for, waiting for its page: the file, the format, the version and the PNG's resolution as the
    panel asked for it."""

    path: Path
    fmt: str
    version: Version
    resolution: tuple[str, int]
    drawn: bool = False  # whether it waits for the preview's page drawn at print size


class ExportController:
    def __init__(self, host: ExportHost) -> None:
        self.host = host
        self.pending: PendingExport | None = None
        self.last: tuple | None = None  # the last export's file and options, for Retry
        # The preview's page drawn at print size: what the zoom shows past the preview's own pixels, and what the
        # export saves. Drawn in the background when either first asks for it, and dropped with the preview.
        self.print_page: GeneratedPage | None = None
        self._recipes_for: tuple | None = None  # what the recipes kept were mixed for, and them (see recipes)

    # -- State ------------------------------------------------------------
    def exporting(self) -> bool:
        """Whether an export is under way: waiting for its page, or writing its file."""
        return self.pending is not None or self.host.jobs.is_running(SAVE)

    @property
    def waits_for_print_page(self) -> bool:
        """Whether an export waits for the preview's page drawn at print size: that drawing then tells its progress,
        and cancelling stops it."""
        return self.pending is not None and self.pending.drawn

    def last_file(self) -> tuple[Path | None, str | None]:
        """The last export's file and format, for what a failure to write it says."""
        return (self.last[0], self.last[1]) if self.last else (None, None)

    def clear_pending(self) -> None:
        self.pending = None

    # -- The legend's recipes and facts -------------------------------------------
    def legend_facts(self, page: GeneratedPage) -> LegendFacts | None:
        """The page facts ``page``'s legend prints, if Page facts on the legend is on and the page shown is measured
        (see ``page_facts``); on a screen, no paint."""
        host = self.host
        chosen = host.controls.snapshot()
        if is_glass(page):  # its letters on the swatches always; its facts where the page facts are on the legend
            return glass_legend(page, chosen.facts_settings(), chosen.legend_facts)
        if is_punch(page):  # the yarn, not the paint: worked out from the page's loops
            return yarn_legend(page, chosen.facts_settings()) if chosen.legend_facts else None
        facts = host.pages.page_facts() if chosen.legend_facts and page is host.current_page else None
        return None if facts is None else legend_facts(facts, page, chosen.medium != difficulty.SCREEN_MEDIUM)

    def recipes(self, page: GeneratedPage):
        """What ``page``'s legend recipes are mixed for, and them: (None, None) if the legend shows none; the mixed
        ones kept, as the legend is drawn again and again; or ``NOT_MIXED`` if they aren't yet."""
        controls = self.host.controls
        chosen = controls.snapshot()
        paints = chosen.recipe_paints()  # in One paint, its paint, white and black
        if controls.get_legend_detail() != NAME_RECIPE or not paints:
            return None, None
        key = (tuple(page.palette_rgb), paints, chosen.fewest_paints, chosen.recipe_kept())
        if self._recipes_for is not None and self._recipes_for[0] == key:
            return key, self._recipes_for[1]
        return key, NOT_MIXED

    def mix_recipes(self, key: tuple) -> None:
        """Mix the recipes for ``key`` (the palette and the paints) in the background: up to a second with many
        paints."""
        jobs = self.host.jobs
        job = jobs.current(RECIPES)
        if job is not None and job.context == key:
            return
        palette, paints, fewest, keep = key
        jobs.start(RECIPES, lambda _progress, _should_cancel: mix_recipes(palette, paints, fewest, keep), context=key,
                   label=translate("main_window", "Recipes from {0} paints").format(len(paints)))

    def recipes_mixed(self, key: tuple, recipes) -> None:
        """Keep the recipes mixed for ``key``: the legend is drawn with them from now on."""
        self._recipes_for = (key, recipes)

    # -- The dialog -------------------------------------------------------------------
    def open_export_dialog(self) -> None:
        """The export's options beside what they will write (see ``export_dialog``); Export there asks for the file."""
        host = self.host
        if host.current_image_bgr is None:
            host.pages.no_picture()
            return
        if host.pages.making() or host.jobs.is_running(SAVE):
            return
        self.show_export_state()
        host.export_dialog.open_for_export()

    def show_export_state(self) -> None:
        if hasattr(self.host, "export_dialog"):
            self.host.export_dialog.show_state(self.export_state())

    def export_state(self) -> ExportState:
        """What the export dialog shows for the options as they are: what will be written, its warnings, whether the
        preview is out of date, and its thumbnail."""
        host = self.host
        page = host.current_page
        if page is None or host.current_image_bgr is None:
            return ExportState(translate("main_window", "Generate a preview first: the export writes the page it "
                                                        "shows."),
                               blocked=translate("main_window", "Generate a preview first."))
        controls = host.controls
        now = controls.snapshot()
        fmt = now.export.format
        version = now.export.version
        made_with = host.document.result_settings()
        changed = () if made_with is None else now.changes_from(made_with)
        height, width = host.current_image_bgr.shape[:2]
        paper = controls.get_page_style().paper_format
        width_mm, height_mm = print_scale((width, height), paper).printed_size_mm
        on_paper = translate("main_window", "{width_mm:.0f} × {height_mm:.0f} mm on {0}").format(
            difficulty.sheet_name(paper), width_mm=width_mm, height_mm=height_mm
        )
        dpi = None
        if fmt == PALETTE:
            suffix = now.export.palette_format
            title = swatches.FORMATS[suffix].split(" (")[0]
            summary = translate("main_window", "The legend's {0} colors as a {title} palette, named as on the "
                                               "legend.").format(len(page.palette_rgb), title=title)
            thumbnail = palette_pixmap(page.palette_rgb)
        else:
            what = {
                Version.PAGE: translate("main_window", "page"),
                Version.COMPLETED: translate("main_window", "completed"),
                Version.TINTED: translate("main_window", "tinted"),
                Version.LINES: translate("main_window", "lines"),
                Version.VALUES: translate("main_window", "values"),
            }[version]
            if fmt == "PNG":
                dpi = controls.get_export_dpi(max(width_mm, height_mm))
                pixels = tuple(max(1, round(mm * dpi / MM_PER_INCH)) for mm in (width_mm, height_mm))
                summary = translate(
                    "main_window",
                    "A PNG of the {what}: {0:,} × {1:,} px at {dpi:.0f} dpi, "
                    "printing {on_paper}, with its legend under it.",
                ).format(pixels[0], pixels[1], what=what, dpi=dpi, on_paper=on_paper)
                if controls.resolution_capped():
                    summary += " " + translate("main_window", "The most a PNG takes is {0:,} px along a side.").format(
                        export.MAX_RASTER_LONG_EDGE
                    )

            elif fmt == "SVG":
                summary = translate(
                    "main_window",
                    "An SVG of the {what}: vector art {on_paper}, with its legend under it and its regions as shapes "
                    "to color in.",
                ).format(what=what, on_paper=on_paper)
            elif now.export.tile is not None:
                grid = tiling.tile_grid((width_mm, height_mm), tiling.tile_sheet(now.export.tile),
                                        now.export.overlap_mm)
                summary = translate(
                    "main_window",
                    "A PDF of the {what} over {0} sheets of {sheet}, {columns} × {rows}, joined into vector art "
                    "{on_paper}; with a map to join them, and its legend on {sheet} paper.",
                ).format(grid.count, what=what, sheet=grid.sheet.name, columns=grid.columns, rows=grid.rows,
                         on_paper=on_paper)
            elif legend_paper(paper) == paper:
                summary = translate(
                    "main_window",
                    "A PDF of the {what}: vector art printing {on_paper}, sharp "
                    "at any size, with its legend on a sheet of its own.",
                ).format(what=what, on_paper=on_paper)
            else:  # a poster's or a canvas's legend, on an ordinary sheet (see ``print_size.legend_paper``)
                summary = translate(
                    "main_window",
                    "A PDF of the {what}: vector art printing {on_paper}, sharp "
                    "at any size, with its legend on {legend} paper.",
                ).format(what=what, on_paper=on_paper, legend=legend_paper(paper).name)
            thumbnail = pixmap_of(page.image(version))
        warnings = warnings_for(
            fmt, dpi, now.export.palette_format, len(page.palette_rgb), now.values["min_label_pt"],
            now.medium == SCREEN_MEDIUM,
            tiled=None if now.export.tile is None else (now.export.tile, (width_mm, height_mm)),
        )
        return ExportState(summary, warnings, changed, thumbnail)

    # -- Exporting --------------------------------------------------------------------
    def export_page(self, previewed: bool = False) -> None:
        """Ask for the file, and write the page to it with the export's options: the page as previewed if
        ``previewed``, else made with the settings as they are now (the preview's own page when they are the same)."""
        host = self.host
        if host.current_image_bgr is None:
            host.pages.no_picture()
            return
        if host.pages.making() or host.jobs.is_running(SAVE):
            return

        controls = host.controls
        fmt = controls.get_output_format()
        version = controls.get_export_version()
        source = host.document.source()
        stem = Path(source.name).stem if source is not None and source.name else "coloring_page"
        if fmt == PALETTE:
            suffix = controls.get_palette_format()
            file_filter = swatches.FORMATS[suffix]
            name = f"{stem}_palette"
        else:
            suffix = {"PNG": ".png", "SVG": ".svg"}.get(fmt, ".pdf")
            file_filter = {
                "PNG": translate("main_window", "PNG image (*.png)"),
                "SVG": translate("main_window", "SVG drawing (*.svg)"),
            }.get(fmt) or translate("main_window", "PDF document (*.pdf)")
            name = f"{stem}_page" if version is Version.PAGE else f"{stem}_{version.value.lower()}"
        start = f"{name}{suffix}"
        folder = host.files.folder()
        if folder:
            start = str(Path(folder) / start)  # beside the project, or the picture
        path_str = host.ask_export_path(start, file_filter)
        if not path_str:
            return
        path = Path(path_str)
        if path.suffix.lower() != suffix:
            path = path.with_suffix(suffix)
        self._start_export(path, fmt, version, controls.get_export_resolution(), previewed)

    def retry_export(self) -> None:
        """The last export again, to the same file with the same options."""
        if self.last is not None and not (self.host.pages.making() or self.host.jobs.is_running(SAVE)):
            self._start_export(*self.last)

    def _start_export(self, path: Path, fmt: str, version: Version, resolution: tuple[str, int],
                      previewed: bool) -> None:
        host = self.host
        self.last = (path, fmt, version, resolution, previewed)
        self.pending = PendingExport(path, fmt, version, resolution)
        host.controls.set_busy(True)
        host._say(translate("main_window", "Rendering the {fmt} at print resolution…").format(fmt=fmt), BUSY)

        # Every export is drawn from the page's print layout: the preview's page laid out at 300 dpi on its paper, its
        # numbers placed once, as small as the style asks (see ``pipeline.draw_page``), drawn once for the zoom and
        # the export alike; made first if the settings changed since, unless the page as previewed was asked for.
        # The PDF draws it as vectors, the PNG draws the same vectors in pixels.
        if previewed and host.current_page is not None and host.current_page.model is not None:
            preview = host.current_page
        else:
            long_edge = pipeline.export_long_edge(host.current_image_bgr, host.controls.get_page_style().paper_format)
            preview = self._preview_to_draw(long_edge)
        if preview is not None and fmt == PALETTE:
            self.page_ready(preview)  # the preview's legend: nothing to draw
            return
        if preview is not None:
            if self.print_page is not None:
                self.page_ready(self.print_page)
            else:
                self.pending = dataclasses.replace(self.pending, drawn=True)
                self.draw_print_page()  # saved once drawn (see print_page_ready)
            return
        settings = host.controls.snapshot()
        long_edge = pipeline.export_long_edge(host.current_image_bgr, settings.page_style().paper_format)
        host.jobs.start(
            EXPORT, page_task(
                host.current_image_bgr, settings.difficulty_params(), long_edge, settings.page_style(),
                settings.handling(), vector=True,
            ),
            label=translate("main_window", "Page to export at {long_edge} px").format(long_edge=long_edge),
        )

    def page_ready(self, page: GeneratedPage) -> None:
        """The page the export waited for: write it, in the background."""
        host = self.host
        pending = self.pending
        self.clear_pending()
        if pending is None:
            host.controls.set_busy(False)
            return
        path, fmt, version, resolution = pending.path, pending.fmt, pending.version, pending.resolution
        # The legend as the panel asks for it now: changing it doesn't make the page again (see _preview_to_draw).
        drawing = page.drawing
        style = dataclasses.replace(drawing.style, legend_detail=host.controls.get_legend_detail())
        page = dataclasses.replace(page, drawing=dataclasses.replace(drawing, style=style))
        # Its recipes, as kept, or mixed as the file is written, off the GUI thread.
        key, recipes = self.recipes(page)

        def legend_recipes():
            return mix_recipes(*key) if recipes is NOT_MIXED else recipes

        # The page facts, if the legend prints them: worked out for the page written, as the file is.
        chosen = host.controls.snapshot()

        def legend_page_facts():
            return printed_facts(page, chosen.facts_settings(), chosen.medium)

        # A palette written as several files: the save dialog asked about the name chosen, not about the others. Asked
        # here, of the page written: made again with the settings now, it can have more colors than the one shown.
        if fmt == PALETTE:
            others = [p for p in swatches.palette_files(path, len(page.palette_rgb)) if p != path and p.exists()]
            if others and not host.confirm_replace(others):
                host.controls.set_busy(False)
                host._say(translate("main_window", "Not exported: no file was replaced."), CANCELLED)
                return
        # Written in the background, and not stopped once started: at 600 dpi on A2 the PNG takes seconds.
        host.controls.set_busy(True, cancellable=False)
        if fmt == PALETTE:
            host._say(translate("main_window", "Writing the palette…"), BUSY)
            host.jobs.start(
                SAVE,
                lambda _p, _c: exporting.write_palette(page, path),
                cancellable=False,
                context=self._palette_saved,
                label=translate("main_window", "Palette {0}").format(path.name),
            )
            return
        if fmt in ("PDF", "SVG"):
            host._say(translate("main_window", "Writing the {0}…").format(fmt), BUSY)
            write = exporting.write_pdf if fmt == "PDF" else exporting.write_svg

            options = host.controls.snapshot().export
            tiled = {"tile": options.tile, "overlap_mm": options.overlap_mm} if fmt == "PDF" and options.tile else {}

            def save_vector(_progress, _should_cancel):
                return write(page, path, version, recipes=legend_recipes(), facts=legend_page_facts(), **tiled)

            host.jobs.start(
                SAVE, save_vector, cancellable=False, label=f"{fmt} {path.name}",
                context=lambda size: self._page_saved(page, path, size),
            )
            return

        # The vector page drawn in pixels, as the PDF prints it (see ``export.rasterize``), at the resolution asked
        # for.
        unit, value = resolution
        dpi = value if unit == DPI else exporting.dpi_for_pixels(page, value)
        host._say(translate("main_window", "Drawing the PNG at {dpi:.0f} dpi…").format(dpi=dpi), BUSY)
        host.jobs.start(
            SAVE,
            lambda _p, _c: exporting.write_png(
                page, path, dpi, version, recipes=legend_recipes(), facts=legend_page_facts(),
            ),
            cancellable=False, label=translate("main_window", "PNG {0} at {dpi:.0f} dpi").format(path.name, dpi=dpi),
            context=lambda size: self._page_saved(page, path, size),
        )

    def _page_saved(self, page: GeneratedPage, path: Path, size: tuple[int, int]) -> None:
        host = self.host
        host.controls.set_busy(False)
        if host.preview.wants_detail():
            self.draw_print_page()  # asked for by a zoom while the export was made
        paper = page.drawing.style.paper_format
        width, height = size
        dpi = print_scale(size, paper).dpi
        printed = translate("main_window", "{width:,} × {height:,} px, {dpi:.0f} dpi on {0}").format(
            paper.name, width=width, height=height, dpi=dpi
        )
        host._say(translate("main_window", "Exported to {path} ({printed})").format(path=path, printed=printed), DONE)
        host.notify(
            SUCCESS,
            translate("main_window", "Exported {0}: {printed}.").format(path.name, printed=printed),
            [(translate("main_window", "Show in Folder"), lambda: show_in_folder(path))],
        )

    def _palette_saved(self, written: list[Path]) -> None:
        host = self.host
        host.controls.set_busy(False)
        if host.preview.wants_detail():
            self.draw_print_page()  # asked for by a zoom while the export was made
        note = (
            translate("main_window", "{0} palettes of at most {1} colors").format(
                len(written), swatches.PROCREATE_MAX_SWATCHES
            )
            if len(written) > 1
            else ""
        )
        host._say(
            translate("main_window", "Exported the palette to {0}").format(written[0]) + (f" ({note})" if note else ""),
            DONE,
        )
        names = ", ".join(path.name for path in written)
        host.notify(
            SUCCESS,
            translate("main_window", "Exported {names}").format(names=names) + (f": {note}." if note else "."),
            [(translate("main_window", "Show in Folder"), lambda: show_in_folder(written[0]))],
        )

    def save_failed(self, message: str) -> None:
        host = self.host
        host.controls.set_busy(False)
        host._say(translate("main_window", "Export failed."), FAILED)
        host.notify(ERROR, message, [(translate("main_window", "Retry"), self.retry_export), host._details()])

    def _preview_to_draw(self, long_edge: int) -> GeneratedPage | None:
        """The page previewed, if an export at ``long_edge`` is drawn from it, or is it: it is no larger, and made with
        the panel's settings as they are now. None if not, and the export is made of the picture itself."""
        host = self.host
        page = host.current_page
        if page is None or page.model is None or long_edge < max(page.page.size):
            return None
        model = page.model
        # What the legend writes doesn't change the page: the export writes the panel's (see page_ready).
        style = dataclasses.replace(host.controls.get_page_style(), legend_detail=model.style.legend_detail)
        current = (host.controls.get_difficulty_params(), style, host.controls.get_handling())
        return page if (model.params, model.style, model.handling) == current else None

    def job_dropped(self, job: Job) -> bool:
        """``job`` superseded, or made of a picture since replaced: whether the export waited for it, and ended with it.
        An export waits for its page made afresh, or for the preview's laid out to print."""
        waited = job.kind == EXPORT or (job.kind == PRINT_LAYOUT and self.waits_for_print_page)
        if waited:
            if self.pending is not None:
                self.host._say(translate("main_window", "Export stopped."), CANCELLED)
                self.host.notify(WARNING, translate("main_window", "The export was stopped: another picture was opened "
                                                                   "before its page was ready. "
                                                                   "Export again to write the new picture's page."))
            self.clear_pending()
        return waited

    # -- The preview's page at print size -------------------------------------
    def print_long_edge(self) -> int | None:
        """The long edge the preview's page is laid out at to print (see ``pipeline.export_long_edge``); None if there
        is no page."""
        host = self.host
        page = host.current_page
        if page is None or page.model is None or host.pages.previewed_image is None:
            return None
        return max(pipeline.export_long_edge(host.pages.previewed_image, page.drawing.style.paper_format), *page.page.size)

    def draw_print_page(self) -> None:
        """Lay the preview's page out to print, in the background, unless it is drawn or being drawn: for the zoom,
        which shows it past the preview's own pixels, and for the export, which draws it. Not while a page is being
        made: a preview, which will replace this one, or an export with other settings."""
        host = self.host
        long_edge = self.print_long_edge()
        if long_edge is None or self.print_page is not None or host.jobs.is_running(PRINT_LAYOUT) or host.pages.making():
            return
        page = host.current_page
        model = page.model
        host.jobs.start(
            PRINT_LAYOUT,
            page_task(host.pages.previewed_image, model.params, long_edge, model.style, model.handling,
                      versions=tuple(Version), drawn_from=page, vector=True),
            accept=lambda _job, page=page: host.current_page is page,  # not of a preview since replaced
            label=translate("main_window", "Print layout at {long_edge} px").format(long_edge=long_edge),
        )
        if self.pending is None:
            host._say(translate("main_window", "Drawing the page as it prints, for the zoom…"), BUSY)

    def drop_print_page(self) -> None:
        """Forget the preview's page at print size, and stop drawing it: the preview is about to change."""
        self.print_page = None
        self.host.jobs.drop(PRINT_LAYOUT)

    # Each of these is the export's, if it waits for the page; else the zoom's alone, telling nothing over an export
    # with other settings that may be under way.
    def print_page_ready(self, drawn: GeneratedPage) -> None:
        host = self.host
        self.print_page = drawn
        host.results.attach_print_page(host.pages.result_key(host.document.result_settings()), host.current_page, drawn)
        host.preview.show_detail({version: drawn.image(version) for version in Version})
        host._refresh_compare()
        if self.waits_for_print_page:
            self.page_ready(drawn)
        elif self.pending is None:
            host._say(host.pages.ready_message, DONE)

    def print_page_failed(self, message: str) -> None:
        if self.waits_for_print_page:
            self.host._on_worker_failed(message)
        elif self.pending is None:
            self.host._say(message, FAILED)

    def print_page_cancelled(self) -> None:
        if self.waits_for_print_page:
            self.host.pages.worker_cancelled()
        elif self.pending is None:
            self.host._say(self.host.pages.ready_message, DONE)

