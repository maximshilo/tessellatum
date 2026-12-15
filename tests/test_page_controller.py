"""The pages made, on their own: a fake window stands in for the host (making pages, their freshness and the pages kept
are tested end to end in ``test_main_window``, ``test_freshness``, ``test_auto_generate``, ``test_results`` and
``test_progress``)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tessellatum.app.jobs import ANALYSIS, EXPORT, PREVIEW, PRINT_LAYOUT, SAVE, Job  # noqa: E402
from tessellatum.app.results import ResultKey  # noqa: E402
from tessellatum.app.snapshot import DocumentSettings  # noqa: E402
from tessellatum.gui import preferences  # noqa: E402
from tessellatum.gui.page_controller import PageController  # noqa: E402
from tessellatum.gui.status import BUSY, DONE  # noqa: E402

_app = QApplication.instance() or QApplication([])


class _Status:
    def __init__(self):
        self.shown_state, self.text = DONE, ""

    def state(self):
        return self.shown_state

    def set_text(self, text):
        self.text = text


class _Document:
    def __init__(self):
        self.picture = None

    def source(self):
        return self.picture


class _Window(QObject):
    """What the pages read of the window: its document, panel, status bar and export. A QObject, as the window is: the
    pages' timers are its children. No preferences: as before ``_build_commands`` makes them."""

    def __init__(self, waits_for_print_page=False):
        super().__init__()
        self.document = _Document()
        self.controls = SimpleNamespace(snapshot=DocumentSettings)
        self.status = _Status()
        self.exporter = SimpleNamespace(waits_for_print_page=waits_for_print_page)


def test_a_page_is_quick_only_once_the_pictures_last_page_was_timed_under_the_limit():
    pages = PageController(_Window())
    assert not pages._quick()  # nothing timed yet
    pages._last_full_s = preferences.QUICK_S - 0.1
    assert pages._quick()
    pages._last_full_s = preferences.QUICK_S
    assert not pages._quick()


def test_before_the_preferences_are_made_no_page_waits_for_being_slow():
    """The window asks while it starts, before ``_build_commands`` makes the preferences."""
    pages = PageController(_Window())
    pages._last_full_s = preferences.QUICK_S * 10
    assert not pages._waits_for_slow_page()


@pytest.mark.parametrize(("kind", "waits", "told"), [
    (PREVIEW, False, True), (EXPORT, False, True), (PRINT_LAYOUT, False, False), (PRINT_LAYOUT, True, True),
    (SAVE, False, False), (ANALYSIS, False, False),
])
def test_the_status_bar_follows_a_page_being_made_and_the_zoom_only_while_an_export_waits(kind, waits, told):
    pages = PageController(_Window(waits_for_print_page=waits))
    assert pages._tells_progress(Job(kind, lambda *_: None)) is told


def test_a_page_is_keyed_by_its_pictures_hash_and_by_none_before_that_is_known():
    window = _Window()
    pages = PageController(window)
    assert pages.result_key() is None  # no picture
    window.document.picture = SimpleNamespace(content_hash=None)
    assert pages.result_key() is None  # its hash not known yet
    window.document.picture = SimpleNamespace(content_hash="abc")
    settings = DocumentSettings()
    assert pages.result_key(settings) == ResultKey.of("abc", settings)


def test_the_step_is_said_only_while_the_status_bar_is_busy():
    window = _Window()
    pages = PageController(window)
    pages._step, pages._percent = "Finding the regions", 40
    pages._say_step()
    assert window.status.text == ""
    window.status.shown_state = BUSY
    pages._say_step()
    assert window.status.text == "Finding the regions… 40%"
