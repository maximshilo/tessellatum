"""The pages made, for the main window: starting a page, cancelling it and what each job comes to; whether the
page shown is the one the settings make (its freshness), redrawn or made again by itself after a change; the
pages kept for undo and redo; the notices and the reasons a page went wrong; the page facts and the analysis.

``PageController`` reads the window as its host: the document, the jobs, the panel, the canvas and the status
bar, which the window builds. ``wire_jobs`` connects the jobs' signals where the window makes them.
"""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QPalette

from tessellatum.app import errors
from tessellatum.app.exporting import glass_facts_of, is_glass, is_punch, yarn_facts_of
from tessellatum.app.history import SETTINGS
from tessellatum.app.jobs import ANALYSIS as ANALYSIS_JOB
from tessellatum.app.jobs import EXPORT, INSPECTION, PREVIEW, PRINT_LAYOUT, RECIPES, SAVE, Job, page_task
from tessellatum.app.jobs import WITHOUT_EDITS as WITHOUT_EDITS_JOB
from tessellatum.app.results import ResultKey
from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core import difficulty, glass, measures, models, page_facts, pipeline, straight, subject
from tessellatum.core import settings as registry
from tessellatum.core.painting import Version
from tessellatum.core.pipeline import IN_COLOR, LEAVE_BLANK, MODEL_MISSING, NOTICES, GeneratedPage
from tessellatum.core.print_size import print_scale
from tessellatum.gui import analysis
from tessellatum.gui import freshness, preferences, theme
from tessellatum.gui.actions import ANALYSIS
from tessellatum.gui.i18n import term, translate
from tessellatum.gui.notifications import INFO, WARNING
from tessellatum.gui.overlays import diagnostic_image, highlight_image, leader_image
from tessellatum.gui.preview_widget import ANNOTATION, DIAGNOSTICS, ORIGINAL
from tessellatum.gui.status import BUSY, CANCELLED, DONE
from tessellatum.gui.theme.tokens import COLORS, LIGHT

DIAGNOSTIC_ALPHA = 150  # the analysis's overlays over the page
STALE_NAMED = 3  # how many changed settings the out-of-date status names



class PageController:
    """Making pages, what the jobs come to, the page shown and its freshness, the pages kept."""

    def __init__(self, host) -> None:
        self.host = host
        self.previewed_image: np.ndarray | None = None  # the picture current_page is of
        self.ready_message = ""  # the status of the preview shown
        self._stale = False  # whether the status bar says the preview is out of date
        # How the last preview asked for ended, if it was cancelled or failed and nothing has changed since.
        self._outcome: str | None = None
        self._step = ""  # what the page being made is doing now: its stage, as the status bar says it
        self._percent = 0
        self._last_full_s: float | None = None  # how long the picture's last page made afresh took (not a redraw)
        self.last_restore_ms: float | None = None  # how long the last page shown from the results took to show
        self._analyzed = None  # the page the analysis shown is of
        self._told_notice: tuple | None = None  # the notice told for the picture, told once (see ``_tell_notice``)
        # A change to the lines, numbers or tone draws the preview again by itself, this long after the last one.
        self._redraw_timer = QTimer(host)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.timeout.connect(self._redraw)
        # A change that makes the page again makes it by itself, if the preferences say so, a second after the last.
        self._auto_timer = QTimer(host)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._auto_generate)

    def wire_jobs(self) -> None:
        """Connect the jobs' signals (``app.jobs``), as the window makes them: before the diagnostics watch them."""
        jobs = self.host.jobs
        jobs.succeeded.connect(self._on_job_succeeded)
        jobs.failed.connect(self._on_job_failed)
        jobs.cancelled.connect(self._on_job_cancelled)
        jobs.dropped.connect(self._on_job_dropped)
        jobs.progress.connect(self._on_job_progress)
        jobs.stage.connect(self._on_job_stage)
        jobs.started.connect(self._on_job_started)
        # A page kept or a redraw that waited for an export goes ahead once it is done.
        jobs.finished.connect(self._on_job_finished)

    def settings_changed(self, _settings=None) -> None:
        if self.host._restoring:
            return  # once the settings restored are all shown (see _restore_settings)
        self._outcome = None  # a cancelled or failed preview's label holds until something changes
        self._restore_cached()
        self.schedule_redraw()
        self.show_freshness()
        self.host.edits.sync_palette_commands()  # a look can take the paints away

    def source_changed(self) -> None:
        # Another picture, however it came: no redraw of the last one's page, no label of its outcome, and no time
        # known for its pages.
        self._redraw_timer.stop()
        self._auto_timer.stop()
        self._last_full_s = None
        self._outcome = None
        self.show_freshness()

    def _preview_basis(self) -> DocumentSettings | None:
        """The settings of the page the preview shows or is about to: the one being made, else the one shown; None
        with neither."""
        job = self.host.jobs.current(PREVIEW)
        if job is not None:
            return job.settings
        return self.host.document.result_settings() if self.host.current_page is not None else None

    def _redraw_pending(self) -> bool:
        """Whether the settings changed since the preview's page only in ways that draw it again (the lines, the
        numbers, the tone), and the preferences have that done by itself: it then is, in a moment."""
        delay = self.host.preferences.redraw_after_ms() if hasattr(self.host, "preferences") else None
        basis = self._preview_basis()
        if delay is None or basis is None or self.host.current_image_bgr is None:
            return False
        changed = self.host.controls.snapshot().changed_entries(basis)
        return bool(changed) and registry.update_policy(changed) == registry.DEBOUNCED

    def _explicit_change(self) -> bool:
        """Whether the settings changed since the preview's page (or the one being made) in a way that makes it
        again: the registry's explicit policy."""
        basis = self._preview_basis()
        if basis is None or self.host.current_image_bgr is None:
            return False
        changed = self.host.controls.snapshot().changed_entries(basis)
        return bool(changed) and registry.update_policy(changed) == registry.EXPLICIT

    def _auto_pending(self) -> bool:
        """Whether the settings changed in a way that makes the page again, and the preferences have that done by
        itself (always, or while the picture's last page was quick): it then is, in a second."""
        mode = self.host.preferences.auto_generate() if hasattr(self.host, "preferences") else preferences.OFF
        if mode == preferences.OFF or not self._explicit_change():
            return False
        return mode == preferences.ALWAYS or self._quick()

    def _quick(self) -> bool:
        """Whether the picture's last page made afresh took under ``preferences.QUICK_S``."""
        return self._last_full_s is not None and self._last_full_s < preferences.QUICK_S

    def _waits_for_slow_page(self) -> bool:
        """Whether a change that makes the page again waits for Generate Preview only because the picture's last page
        was slow (When it's quick)."""
        return (hasattr(self.host, "preferences") and self.host.preferences.auto_generate() == preferences.QUICK
                and self._last_full_s is not None and not self._quick() and self._explicit_change())

    def schedule_redraw(self) -> None:
        """Draw the preview again a moment after the last change, if it only draws it again (see
        ``_redraw_pending``), or make it again a second after, if the preferences have that done by itself (see
        ``_auto_pending``); otherwise forget what waited: Generate Preview makes the page."""
        if self._redraw_pending():
            self._redraw_timer.start(self.host.preferences.redraw_after_ms())
        else:
            self._redraw_timer.stop()
        if self._auto_pending():
            self._auto_timer.start(preferences.AUTO_AFTER_MS)
        else:
            self._auto_timer.stop()

    def _auto_generate(self) -> None:
        """The page made by itself, a second after the last change that makes it again. It supersedes a preview
        being made; it waits for an export to finish (which schedules it again)."""
        if not self._auto_pending() or self.host.exporter.exporting() or self.host.jobs.is_running(EXPORT):
            return
        self._start_preview(auto=True)

    def _redraw(self) -> None:
        """The redraw due: the preview made again with the settings as they are, the stage cache keeping its regions
        (see ``pipeline``). It supersedes a preview being made; it waits for an export to finish."""
        if not self._redraw_pending() or self.host.exporter.exporting() or self.host.jobs.is_running(EXPORT):
            return
        self._start_preview(redraw=True)

    def show_freshness(self) -> None:
        """Show the preview's state on the canvas's bar (see ``gui.freshness``), and say in the status bar when the
        preview shown isn't made with the settings as they are, naming what changed, and that it is ready again once
        they are back. The status bar is left alone while a page is being made, or after one was cancelled or failed,
        which it says."""
        made_with = self.host.document.result_settings()
        has_page = self.host.current_page is not None and made_with is not None
        now = self.host.controls.snapshot()
        changed = now.changes_from(made_with) if has_page else ()
        state = freshness.preview_state(has_page, self.host.jobs.is_running(PREVIEW), changed, self._outcome)
        redraw, auto, slow = self._redraw_pending(), self._auto_pending(), self._waits_for_slow_page()
        names = ", ".join(changed[:STALE_NAMED])
        if len(changed) > STALE_NAMED:
            names += translate("main_window", " and {0} more").format(len(changed) - STALE_NAMED)
        took = (
            translate("main_window", "the last page took {0:.1f} s, too long to make by itself").format(
                self._last_full_s
            )
            if slow
            else ""
        )
        then = (
            translate("main_window", "It is drawn again in a moment.")
            if redraw
            else (
                translate("main_window", "It is made again in a moment.")
                if auto
                else (
                    translate("main_window", "Generate Preview (F5) makes it again: {took}.").format(took=took)
                    if slow
                    else translate("main_window", "Generate Preview (F5) makes it again.")
                )
            )
        )
        detail = {
            freshness.NO_PREVIEW: (
                translate("main_window", "No page made yet: Generate Preview (F5) makes one of the picture.")
                if self.host.current_image_bgr is not None
                else translate("main_window", "Open a picture to make a page of it.")
            ),
            freshness.CURRENT: translate("main_window", "The page shown is the one the settings make."),
            freshness.MODIFIED: translate(
                "main_window", "Changed since the page shown was made: {names}. {then}"
            ).format(names=names, then=then),
            freshness.PROCESSING: translate(
                "main_window", "A page is being made; the one shown stays until it is ready."
            ),
            freshness.CANCELLED: (
                translate("main_window", "The last preview was cancelled; the page shown is the one made before it.")
                if has_page
                else translate("main_window", "The last preview was cancelled.")
            ),
            freshness.FAILED: (
                translate(
                    "main_window",
                    "The last preview failed (see View > Diagnostics); the page shown is the one made before it.",
                )
                if has_page
                else translate("main_window", "The last preview failed (see View > Diagnostics).")
            ),
        }[state]
        self.host.freshness.set_state(state, detail, has_page)
        if self.making() or state not in (freshness.MODIFIED, freshness.CURRENT):
            return
        if changed:
            self._stale = True
            then = (
                translate("main_window", "it is drawn again in a moment")
                if redraw
                else (
                    translate("main_window", "it is made again in a moment")
                    if auto
                    else (
                        translate("main_window", "Generate Preview to see the page with them")
                        if len(changed) > 1
                        else translate("main_window", "Generate Preview to see the page with it")
                    )
                    + (f" ({took})" if slow else "")
                )
            )
            self.host._say(
                translate("main_window", "The preview is out of date ({names} changed): {then}.").format(
                    names=names, then=then
                )
            )
        elif self._stale:
            self._stale = False
            self.host._say(self.ready_message, DONE)

    def restore_source(self, source) -> None:
        """Work on ``source`` again (a ``Source``, or None), an Open undone or redone: its page shown at once if it is
        kept for the settings as they are, else made again in the background if it had one."""
        self.host.document.restore_source(source)
        self.host._source_shown()
        self._restore_cached()
        self.regenerate_if_made()

    def result_key(self, settings: DocumentSettings | None = None) -> ResultKey | None:
        """The key of the page ``settings`` (by default the panel's) make of the picture; None without a picture or
        before its hash is known."""
        source = self.host.document.source()
        if source is None:
            return None
        return ResultKey.of(source.content_hash, settings if settings is not None else self.host.controls.snapshot())

    def _shown_is_current(self, now: DocumentSettings) -> bool:
        made = self.host.document.result_settings()
        return self.host.current_page is not None and made is not None and made.generation_key() == now.generation_key()

    def _restore_cached(self) -> bool:
        """Show the page the settings as they are make, if it is kept: at once, with no page made. A preview being
        made with other settings is dropped (as it is when the page shown is already the one they make). Not while an
        export waits for its page or is written: it goes ahead after. True if a page kept was shown."""
        if self.host.current_image_bgr is None or self.host.exporter.exporting() or self.host.jobs.is_running(EXPORT):
            return False
        now = self.host.controls.snapshot()
        job = self.host.jobs.current(PREVIEW)
        stale_job = job is not None and job.settings.generation_key() != now.generation_key()
        if self._shown_is_current(now):
            if stale_job:
                self.host.jobs.drop(PREVIEW)
                self.host.controls.set_busy(False)
                self.host._say(self.ready_message or translate("main_window", "Preview ready."), DONE)
            return False
        entry = self.host.results.get(self.result_key(now))
        if entry is None:
            return False
        started = time.perf_counter()
        if job is not None:
            self.host.jobs.drop(PREVIEW)
        self._redraw_timer.stop()
        self._outcome = None
        self.host.document.set_settings(now)
        self._show_result(entry.page, now, translate("main_window", "Preview ready: the page made before with "
                                                                    "these settings."), entry.print_page)
        self.last_restore_ms = (time.perf_counter() - started) * 1000
        return True

    def regenerate_if_made(self) -> None:
        """A state put back that had a page, no longer kept: make it again in the background, the page shown kept
        and labeled out of date meanwhile."""
        if self.host.current_image_bgr is None or self.host.exporter.exporting() or self.host.jobs.is_running(EXPORT):
            return
        now = self.host.controls.snapshot()
        job = self.host.jobs.current(PREVIEW)
        if self._shown_is_current(now) or (job is not None and job.settings.generation_key() == now.generation_key()):
            return
        if self.host.results.was_made(self.result_key(now)):
            self._start_preview(again=True)

    def protect_results(self) -> None:
        """Keep the page shown and the pages of the states undo and redo go to, whatever the cache's budget."""
        if self.host._moving:
            return
        source = self.host.document.source()
        digest = source.content_hash if source is not None else None
        keys = []
        made = self.host.document.result_settings()
        if self.host.current_page is not None and made is not None:
            keys.append(ResultKey.of(digest, made))
        if self.host.history.count():
            now = self.host.controls.snapshot()
            for kind, state in self.host.history.neighbors():
                if kind == SETTINGS:
                    keys.append(ResultKey.of(digest, state))
                elif state is not None:
                    keys.append(ResultKey.of(state.content_hash, now))
        self.host.results.protect(keys)

    def source_identified(self, _digest: str) -> None:
        """The picture's hash, worked out: a page made before it was is kept now, and a page kept for it shown."""
        host = self.host
        if host.current_page is not None:
            key = self.result_key(host.document.result_settings())
            host.results.put(key, host.current_page, host.exporter.print_page)
        self.protect_results()
        self._restore_cached()

    def _on_job_finished(self, job: Job) -> None:
        if job.kind in (EXPORT, SAVE) and not self.host.exporter.exporting() and not self.host.jobs.is_running(EXPORT):
            self._restore_cached()  # a page kept, asked for while the export was under way
            self.schedule_redraw()

    def _show_history(self) -> None:
        """Edit > Undo and Redo, named for what they would do ("Undo Brush width"), on when there is something."""
        history, commands = self.host.history, self.host.commands
        commands["undo"].setEnabled(history.can_undo())
        commands["redo"].setEnabled(history.can_redo())
        commands["undo"].setText(translate("main_window", "&Undo {change}").format(change=history.undo_text())
                                 if history.can_undo() else translate("actions", "&Undo"))
        commands["redo"].setText(translate("main_window", "&Redo {change}").format(change=history.redo_text())
                                 if history.can_redo() else translate("actions", "&Redo"))

    def making(self) -> bool:
        """Whether a page is being made: a preview, or a page to export made afresh."""
        return self.host.jobs.is_running(PREVIEW) or self.host.jobs.is_running(EXPORT)

    def no_picture(self) -> None:
        self.host.notify(INFO, translate("main_window", "Open a picture first."),
                    [(translate("main_window", "Open Image…"), self.host.commands["open"].trigger)])

    def generate_preview(self) -> None:
        if self.host.current_image_bgr is None:
            self.no_picture()
            return
        if self.making() or self.host.exporter.exporting():
            return
        self._start_preview()

    def _start_preview(self, redraw: bool = False, again: bool = False, auto: bool = False) -> None:
        """Make the preview with the settings as the panel shows them: asked for (Generate Preview); with ``redraw``,
        by itself after a change that only draws the page again; with ``again``, a state put back whose page is no
        longer kept; with ``auto``, by itself after a change that makes it again (Preferences). Any of those supersedes
        a preview being made."""
        self._redraw_timer.stop()
        self._auto_timer.stop()
        self._outcome = None
        self.host.exporter.drop_print_page()  # the zoom asks for the new page's
        self.host.document.set_settings(self.host.controls.snapshot())  # as the panel shows them, to the last edit
        settings = self.host.document.settings()
        self.host.controls.set_busy(True)
        self.host._say(
            (
                translate("main_window", "Drawing the preview again…")
                if redraw
                else (
                    translate("main_window", "Making the page again: it is no longer kept…")
                    if again
                    else (
                        translate("main_window", "Generating the preview by itself…")
                        if auto
                        else translate("main_window", "Generating preview…")
                    )
                )
            ),
            BUSY,
        )

        # The page at its working size, where its level's brush is a few pixels across: what an export draws larger.
        image = self.host.current_image_bgr
        params, style, handling = settings.difficulty_params(), settings.page_style(), settings.handling()
        long_edge = pipeline.working_long_edge(image, params, handling, style.paper_format)
        self.host.jobs.start(
            PREVIEW, page_task(image, params, long_edge, style, handling, versions=tuple(Version)),
            label=(translate("main_window", "Redraw at {long_edge} px") if redraw
                   else translate("main_window", "Made again at {long_edge} px") if again
                   else translate("main_window", "Automatic preview at {long_edge} px") if auto
                   else translate("main_window", "Preview at {long_edge} px")).format(long_edge=long_edge),
            context=None if redraw else "full",  # a page made afresh: its time says whether the next is quick
        )
        self.show_freshness()

    def abort_generation(self) -> None:
        # An export of the preview's page waits for it to be drawn at print size.
        jobs = self.host.jobs
        if self.host.exporter.waits_for_print_page:
            kind = PRINT_LAYOUT
        else:
            kind = EXPORT if jobs.is_running(EXPORT) else PREVIEW
        job = self.host.jobs.current(kind)
        if job is not None and job.cancellable and self.host.jobs.cancel(kind):
            # It stops at the pipeline's next stage: the button stays off meanwhile, against a second press. Said at
            # once, in this turn of the event loop, with what it is finishing.
            self.host.controls.abort_button.setEnabled(False)
            step = f" ({self._step.lower()})" if self._step else ""
            self.host._say(
                translate("main_window", "Cancelling: it stops after the current step{step}…").format(step=step), BUSY
            )

    def _on_job_succeeded(self, job: Job, result) -> None:
        if job.kind == PREVIEW:
            if job.context == "full" and job.seconds() is not None:
                self._last_full_s = job.seconds()
            self._on_preview_ready(result, job.settings)
        elif job.kind == EXPORT:
            self.host.exporter.page_ready(result)
        elif job.kind == PRINT_LAYOUT:
            self.host.exporter.print_page_ready(result)
        elif job.kind == SAVE:
            job.context(result)  # what the file written reports
        elif job.kind == RECIPES:
            self.host.exporter.recipes_mixed(job.context, result)
            self.host._show_legend()
        elif job.kind == WITHOUT_EDITS_JOB:
            self.host.results.put(job.context, result)  # kept with the results, until they let it go
            if self.host.commands["without_edits"].isChecked() and job.context == self.host.edits.without_edits_key():
                self.host.edits.show_without_edits(result)
        elif job.kind == ANALYSIS_JOB:
            if job.context is self.host.current_page:
                self._analyzed = job.context
                self.host.analysis.show_measures(result)
                self.show_analysis_overlays()
                self.host.edits.show_region_fix()
        elif job.kind == INSPECTION:
            if job.context is self.host.current_page:
                coverage, stats, basis = result
                self.host._stats = (job.context, stats)
                self.host._facts_basis = (job.context, basis) if basis is not None else None
                self.host.inspector.set_coverage(coverage, self.host._page_px_per_mm())
                self.show_facts()

    def _explain(self, job: Job) -> str:
        """``job``'s failure in words that say what to try (see ``app.errors``)."""
        paper = job.settings.paper if job.settings is not None else registry.DEFAULT_PAPER
        if job.kind == SAVE:
            path, fmt = self.host.exporter.last_file()
            return errors.explain(errors.WRITING, job.error_type, job.error, paper, fmt,
                                  path.name if path is not None else "")
        return errors.explain(errors.MAKING, job.error_type, job.error, paper)

    def _on_job_failed(self, job: Job, _message: str) -> None:
        if job.kind == PREVIEW:
            self._outcome = freshness.FAILED
        text = self._explain(job)
        if job.kind in (PREVIEW, EXPORT):
            self.host._on_worker_failed(text)
        elif job.kind == PRINT_LAYOUT:
            self.host.exporter.print_page_failed(text)
        elif job.kind == SAVE:
            self.host.exporter.save_failed(text)
        elif job.kind == ANALYSIS_JOB and job.context is self.host.current_page:
            self.host.analysis.show_measures(None, empty=translate("main_window", "The page couldn't be measured: "
                                                                             "{_message}").format(_message=_message))

    def _on_job_cancelled(self, job: Job) -> None:
        if job.kind == PREVIEW:
            self._outcome = freshness.CANCELLED
        if job.kind in (PREVIEW, EXPORT):
            self.worker_cancelled()
        if job.kind == PREVIEW:
            self.show_freshness()
        elif job.kind == PRINT_LAYOUT:
            self.host.exporter.print_page_cancelled()

    def _on_job_dropped(self, job: Job) -> None:
        # Superseded, or made of a picture since replaced: whatever waited for it alone is over, an export included.
        waited = self.host.exporter.job_dropped(job)
        if (job.kind in (PREVIEW, EXPORT) or waited) and not self.making() and not self.host.exporter.exporting():
            self.host.controls.set_busy(False)
        if job.kind == PREVIEW:
            self.show_freshness()

    def _tells_progress(self, job: Job) -> bool:
        # The zoom's drawing tells nothing, unless an export waits for it.
        return job.kind in (PREVIEW, EXPORT) or (job.kind == PRINT_LAYOUT and self.host.exporter.waits_for_print_page)

    def _on_job_started(self, job: Job) -> None:
        if self._tells_progress(job):
            self._step, self._percent = "", 0

    def _on_job_progress(self, job: Job, percent: int) -> None:
        if self._tells_progress(job):
            self._percent = percent
            self.host.controls.set_progress(percent)
            self.host.status.set_progress(percent)
            self._say_step()

    def _on_job_stage(self, job: Job, event) -> None:
        """A stage of the page being made starting: the status bar says what it is doing ("Finding faces and the
        subject… 42%")."""
        if self._tells_progress(job) and not event.done:
            self._step = term(event.label)
            self.host.controls.progress_bar.setToolTip(self._step)
            self._say_step()

    def _say_step(self) -> None:
        if self._step and self.host.status.state() == BUSY:
            self.host.status.set_text(f"{self._step}… {self._percent}%")

    def worker_cancelled(self) -> None:
        self.host.controls.set_busy(False)
        self.host.exporter.clear_pending()
        self.host._say(translate("main_window", "Cancelled."), CANCELLED)

    def _on_preview_ready(self, page: GeneratedPage, made_with: DocumentSettings) -> None:
        self._show_result(page, made_with, translate("main_window", "Preview ready."))
        self.host.results.put(self.result_key(made_with), page)  # kept for undo, redo and a setting put back

    def _show_result(self, page: GeneratedPage, made_with: DocumentSettings, message: str, print_page=None) -> None:
        """Show ``page``, made with ``made_with``: just made, or kept (with its print layout, if drawn)."""
        # A new page of the picture shown is shown as far in and in the same place, to compare the two.
        same_picture = self.host.current_page is not None and self.previewed_image is self.host.current_image_bgr
        # The page shown until now, kept as the previous version, to compare with: another picture's isn't.
        before = self.host.document.result_settings() if same_picture else None
        if before is not None and before.generation_key() != made_with.generation_key():
            self.host._previous = (self.result_key(before), before)
        elif not same_picture:
            self.host._previous = None
        self.host.exporter.drop_print_page()  # any drawn of the last page, for a zoom while this one was made
        self.host.document.set_result(page, made_with)
        self.previewed_image = self.host.current_image_bgr
        self.host.controls.set_busy(False)
        self.host.controls.set_export_enabled(True)
        if page.model is not None:
            self.host.controls.set_picture_reading(page.model.line_art.is_line_art)
        # Its colors, regions and size are in the status bar's own fields (see _show_page_status).
        self.ready_message = message
        self._stale = False
        self._outcome = None
        self.host._say(self.ready_message, DONE)
        self.show_freshness()  # out of date at once if the settings moved on while it was made
        versions = {version: page.image(version) for version in Version}
        long_edge = self.host.exporter.print_long_edge()
        original = self.host._original_view(page, long_edge)
        if original is not None:
            versions[ORIGINAL] = original
        print_scale = 1.0 if long_edge is None else long_edge / max(page.page.size)
        legend, legend_scale = self.host._preview_legend(page)
        self.host.preview.show_page(
            versions, legend, self.host.version_bar.version(), print_scale, keep_view=same_picture,
            paper=page.drawing.style.paper_format, legend_scale=legend_scale,
        )
        self.host.version_bar.setEnabled(True)
        if print_page is not None:
            self.host.exporter.print_page = print_page
            self.host.preview.show_detail({version: print_page.image(version) for version in Version})
        self.host._show_previous_state()
        self.host._refresh_compare()
        self.host._sync_commands()
        self.host.brushes.show_detail_areas()
        self._tell_notice(page)

    def _tell_notice(self, page: GeneratedPage) -> None:
        """Why ``page``, asked to leave its background blank or keep its subject in color, couldn't, in the banner:
        once a picture and reason, with the subject model's download offered where it is missing."""
        notice = page.notice
        told = (id(self.host.current_image_bgr), notice)
        if notice is None or told == self._told_notice:
            if notice is None:
                self._told_notice = None
            return
        self._told_notice = told
        actions = []
        if notice in (MODEL_MISSING, IN_COLOR + MODEL_MISSING):
            size = models.model(subject.CUTOUT_MODEL).size_mb
            actions.append((translate("main_window", "Download ({size} MB)").format(size=size),
                            lambda: self.host.files.download_subject_model(start=True)))
        self.host.notify(WARNING, translate("main_window", NOTICES[notice]), actions)

    def let_go_of_the_cutout(self) -> None:
        """The subject model's memory let go while Background isn't Leave blank (see ``subject.release_cutout``)."""
        if self.host.controls.background_combo.currentText() != LEAVE_BLANK:
            subject.release_cutout()

    def generate_after_stroke(self) -> None:
        if self.host.commands["generate"].isEnabled() and self.host.current_image_bgr is not None:
            self.generate_preview()

    def page_facts(self) -> page_facts.PageFacts | None:
        """The page shown's facts (``core.page_facts``) with the document's page facts settings, once it is measured;
        None until then, and with no page."""
        page = self.host.current_page
        if self.host._facts_basis is None or self.host._facts_basis[0] is not page or page is None:
            return None
        chosen = self.host.controls.snapshot()
        screen = chosen.medium == difficulty.SCREEN_MEDIUM
        basis = self.host._facts_basis[1]
        return page_facts.facts_of(basis, page.mixes, page.color_names, chosen.facts_settings(), screen)

    def show_facts(self) -> None:
        """The page facts on the Analysis page, and each color's paint in the palette inspector: the paint on paper
        only, as colored on a screen there is none, and the time timed for a screen there. Worked out again at once
        from what the page was measured as (``_facts_basis``) when a setting changes."""
        facts = self.page_facts()
        paint = self.host.controls.snapshot().medium != difficulty.SCREEN_MEDIUM
        page = self.host.current_page
        facets = None
        if facts is not None and page is not None and page.model is not None and page.model.straight:
            height, width = page.model.region_id_map.shape
            facets = straight.facet_facts(page.model.strokes, (width, height), self.host._page_px_per_mm())
        glass = yarn = None
        chosen = self.host.controls.snapshot().facts_settings()
        if facts is not None and page is not None and is_glass(page):
            glass = glass_facts_of(page, chosen)
        if facts is not None and page is not None and is_punch(page):
            yarn = yarn_facts_of(page, chosen)
        self.host.analysis.show_facts(
            facts, paint, facets, glass, chosen.glass_waste_pct, yarn,
            page.model.handling.loop_mm if yarn is not None else 0.0, chosen.yarn_spare_pct)
        self.host.inspector.set_paint(facts.color_ml if facts is not None and paint else None)
        page = self.host.current_page
        shown = self.host._legend_facts_shown
        if page is not None and page.drawing is not None and self.host.exporter.legend_facts(page) != shown:
            self.host._show_legend()  # the legend prints the facts, and they changed

    def analysis_shown(self) -> bool:
        return self.host.controls.category() == ANALYSIS and self.host.sidebar_visible()

    def analyze_page(self) -> None:
        """Measure the page shown for the Analysis page, in the background, if that page is shown and hasn't measured
        it yet; a new page puts the measures away (and their overlays) until then."""
        page = self.host.current_page
        running = self.host.jobs.current(ANALYSIS_JOB)
        measuring = running is not None and running.context is page
        if self._analyzed is not page and self._analyzed is not None or running is not None and not measuring:
            self._analyzed = None
            self.host.jobs.drop(ANALYSIS_JOB)
            self.host.analysis.show_measures(None)
            self.show_analysis_overlays()
        if page is None or page.model is None or self._analyzed is page or measuring or not self.analysis_shown():
            return
        model, paper = page.model, page.drawing.style.paper_format
        height, width = model.region_id_map.shape
        scale = print_scale((width, height), paper)
        params = model.params
        uncuttable_of = None
        if is_glass(page):  # a pattern of glass: its pieces are measured against the cutting rules too
            rules = glass.rules_for(params.min_region_area_mm2 * scale.px_per_mm ** 2, scale.px_per_mm,
                                    model.handling.deepest_curve)
            uncuttable_of = lambda ids: glass.failing_pieces(ids, rules)  # noqa: E731

        def measure(_progress, _should_cancel):
            return measures.measure_page(
                model.region_id_map, model.labels, model.legend_size, scale.px_per_mm, params.min_width_mm,
                params.min_region_area_mm2 / max(params.detail_weight, 1), model.style.min_label_pt, scale.px_per_pt,
                uncuttable_of)

        self.host.analysis.set_measuring()
        self.host.jobs.start(ANALYSIS_JOB, measure, context=page, label=translate("main_window", "Analyzing the page"))

    def show_analysis_overlays(self) -> None:
        """The overlays asked for on the Analysis page, in the canvas's diagnostics layer (and the one compared with).
        Never exported: an export draws the page from its own data."""
        found = self.host.analysis.measures() if self._analyzed is self.host.current_page else None
        page = self.host.current_page
        wanted = self.host.analysis.overlays() if found is not None and page is not None else set()
        images = {key: None for key in analysis.OVERLAYS}
        if wanted:
            ids = page.model.region_id_map
            manager = theme.current()
            colors = manager.colors() if manager is not None else COLORS[LIGHT]
            if analysis.NARROW_PARTS in wanted:
                images[analysis.NARROW_PARTS] = diagnostic_image(found.slivers, colors.error, DIAGNOSTIC_ALPHA)
            if analysis.SMALL_REGIONS in wanted:
                small = np.zeros(int(ids.max()) + 1, dtype=bool)
                small[found.small] = True
                mask = np.zeros(ids.shape, dtype=bool)
                inside = ids >= 0
                mask[inside] = small[ids[inside]]
                images[analysis.SMALL_REGIONS] = diagnostic_image(mask, colors.warning, DIAGNOSTIC_ALPHA, outline=True)
            if analysis.LEADERS in wanted:
                images[analysis.LEADERS] = leader_image(ids.shape, found.leaders, colors.info)
        for view in (self.host.preview, self.host.compare_view):
            for key, image in images.items():
                view.set_overlay(DIAGNOSTICS, key, image)
        self.show_issue_highlight()

    def show_issue_highlight(self) -> None:
        """Highlight the regions of the issue chosen on the Analysis page, on the canvas (the annotation layer)."""
        page = self.host.current_page
        regions = self.host.analysis.chosen_issue() if self._analyzed is page and page is not None else None
        image = None
        if regions:
            ids = page.model.region_id_map
            chosen = np.zeros(int(ids.max()) + 1, dtype=bool)
            chosen[regions] = True
            mask = np.zeros(ids.shape, dtype=bool)
            inside = ids >= 0
            mask[inside] = chosen[ids[inside]]
            accent = self.host.palette().color(QPalette.Highlight)
            image = highlight_image(mask, (accent.red(), accent.green(), accent.blue()), False)
        for view in (self.host.preview, self.host.compare_view):
            view.set_overlay(ANNOTATION, "issue", image)
