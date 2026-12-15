"""The export controller on its own: a fake window stands in for ``ExportHost`` (the window's export is tested end to
end in ``test_main_window``, ``test_export_dialog`` and ``test_notifications``)."""

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from tessellatum.app.jobs import EXPORT, PREVIEW, PRINT_LAYOUT, SAVE, Job  # noqa: E402
from tessellatum.core.painting import Version  # noqa: E402
from tessellatum.gui.controls_panel import DPI  # noqa: E402
from tessellatum.gui.export_controller import ExportController, PendingExport  # noqa: E402
from tessellatum.gui.notifications import WARNING  # noqa: E402
from tessellatum.gui.status import CANCELLED, DONE, FAILED  # noqa: E402


class _Jobs:
    def __init__(self, running=()):
        self.running = set(running)
        self.started = []
        self.dropped = []

    def is_running(self, kind):
        return kind in self.running

    def start(self, kind, *args, **kwargs):
        self.started.append(kind)

    def drop(self, kind):
        self.dropped.append(kind)


class _Pages:
    """What the export reads of the pages made (``PageController``), and what it tells them."""

    def __init__(self, window):
        self.window = window
        self.previewed_image = None
        self.ready_message = "Preview ready."

    def no_picture(self):
        self.window.calls.append("no picture")

    def making(self):
        return self.window.jobs.is_running(PREVIEW) or self.window.jobs.is_running(EXPORT)

    def worker_cancelled(self):
        self.window.calls.append("cancelled")


class _Window:
    """What the export reads of the window, and what it tells it."""

    def __init__(self, jobs=None):
        self.jobs = jobs or _Jobs()
        self.pages = _Pages(self)
        self.current_page = None
        self.current_image_bgr = None
        self.said = []
        self.notified = []
        self.asked = []
        self.calls = []

    def _say(self, text, state=""):
        self.said.append((str(text), state))

    def notify(self, kind, text, actions=()):
        self.notified.append((kind, str(text)))

    def _on_worker_failed(self, message):
        self.calls.append(("failed", message))

    def ask_export_path(self, start, file_filter):
        self.asked.append(start)
        return ""


def _pending(drawn=False):
    return PendingExport(Path("page.png"), "PNG", Version.PAGE, (DPI, 300), drawn=drawn)


def test_without_a_picture_the_export_asks_for_one_and_for_no_file():
    window = _Window()
    exporter = ExportController(window)
    exporter.export_page()
    exporter.open_export_dialog()
    assert window.calls == ["no picture", "no picture"] and window.asked == []
    assert exporter.pending is None and not exporter.exporting()


def test_without_a_page_the_dialog_says_to_make_one_first():
    state = ExportController(_Window()).export_state()
    assert state.blocked and state.summary.startswith("Generate a preview first")


def test_an_export_is_under_way_while_it_waits_for_its_page_or_writes_its_file():
    window = _Window()
    exporter = ExportController(window)
    exporter.pending = _pending()
    assert exporter.exporting() and not exporter.waits_for_print_page
    exporter.clear_pending()
    assert not exporter.exporting()
    window.jobs.running.add(SAVE)
    assert exporter.exporting()


def test_nothing_to_retry_before_an_export():
    window = _Window()
    exporter = ExportController(window)
    exporter.retry_export()
    assert exporter.pending is None and window.jobs.started == [] and exporter.last_file() == (None, None)


@pytest.mark.parametrize("kind, drawn, waited", [
    (EXPORT, False, True),  # its page made afresh
    (PRINT_LAYOUT, True, True),  # the preview's page laid out to print, for it
    (PRINT_LAYOUT, False, False),  # the same, for the zoom alone
    (PREVIEW, False, False),
])
def test_a_page_dropped_ends_the_export_only_if_it_waited_for_it(kind, drawn, waited):
    window = _Window()
    exporter = ExportController(window)
    exporter.pending = _pending(drawn)
    assert exporter.job_dropped(Job(kind, lambda *_: None)) is waited
    assert (exporter.pending is None) is waited
    assert window.notified == ([(WARNING, window.notified[0][1])] if waited else [])
    assert window.said == ([("Export stopped.", CANCELLED)] if waited else [])


def test_the_print_layout_failing_or_cancelled_ends_the_export_waiting_for_it_or_tells_the_zoom():
    window = _Window()
    exporter = ExportController(window)
    exporter.print_page_failed("No room")
    exporter.print_page_cancelled()
    assert window.said == [("No room", FAILED), ("Preview ready.", DONE)] and window.calls == []
    exporter.pending = _pending(drawn=True)
    exporter.print_page_failed("No room")
    exporter.print_page_cancelled()
    assert window.calls == [("failed", "No room"), "cancelled"]


def test_dropping_the_print_page_forgets_it_and_stops_drawing_it():
    window = _Window()
    exporter = ExportController(window)
    exporter.print_page = object()
    exporter.drop_print_page()
    assert exporter.print_page is None and window.jobs.dropped == [PRINT_LAYOUT]
    exporter.draw_print_page()  # no page shown: nothing to lay out
    assert window.jobs.started == []
