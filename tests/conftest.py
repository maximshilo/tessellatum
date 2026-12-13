import gc
import sys
import threading

import numpy as np
import pytest

try:  # numbers shown and typed in the fields follow the locale: the tests' is US English, whatever the machine's
    from PySide6.QtCore import QLocale

    QLocale.setDefault(QLocale(QLocale.English, QLocale.UnitedStates))
except ImportError:
    pass


def pytest_configure(config):
    config.addinivalue_line("markers", "system_paper: the panel starts on the system's paper (Letter in US units)")


@pytest.fixture(autouse=True)
def _a4_on_a_first_run(request, monkeypatch):
    """The tests' locale is US English, for its numbers, where a first run starts on Letter
    (``controls_panel.default_paper``): the tests start on A4, the core's default, unless marked ``system_paper``."""
    panel = sys.modules.get("tessellatum.gui.controls_panel")
    if panel is not None and request.node.get_closest_marker("system_paper") is None:
        monkeypatch.setattr(panel, "default_paper", lambda locale=None: "A4")
    yield


@pytest.fixture(autouse=True)
def _no_warm_up_left_running():
    """A window starts warming the pipeline up in a thread of its own, which can outlive the test that opened it (on a
    cold machine it loads the models first). It calls ``pipeline.generate``: left running, it would call the next
    test's fake instead. Each test starts once any such thread is done."""
    for thread in threading.enumerate():
        if thread.name == "pipeline-warm-up":
            thread.join(timeout=300)
    yield


@pytest.fixture(autouse=True)
def _unsaved_changes_let_go(monkeypatch):
    """A window closed with unsaved changes asks what to do in a modal dialog, which would wait for ever in a test:
    every test lets them go, unless it answers itself (``MainWindow._ask_unsaved``)."""
    window = sys.modules.get("tessellatum.gui.main_window")
    if window is not None:
        monkeypatch.setattr(window.MainWindow, "_ask_unsaved", lambda self, name: window.DISCARD_CHANGES)
    yield


@pytest.fixture(autouse=True)
def _windows_freed(_unsaved_changes_let_go):
    """Every window a test opens is closed and freed once it ends. A window's own fixture closes it and calls
    ``deleteLater``, but ``processEvents`` outside an event loop never runs a deferred delete: each window (its page,
    its pictures, its dialogs) stayed alive to the end of the run, some 100-400 MB a test, until a 16 GB CI runner ran
    out of memory. Windows open before the test (a module fixture's, shared by its tests), and the dialogs a test
    gives them, are left to that fixture, whose deletion runs at the next test's start. Torn down before
    ``_unsaved_changes_let_go``, so closing never asks about unsaved changes."""
    widgets = sys.modules.get("PySide6.QtWidgets")
    app = widgets.QApplication.instance() if widgets is not None else None
    if app is not None:
        _delete_deferred()
    before = _top_level_widgets()
    yield
    import shiboken6

    for key, widget in _top_level_widgets().items():
        parent = widget.parentWidget()
        if key not in before and (parent is None or shiboken6.getCppPointer(parent)[0] not in before):
            widget.close()
            widget.deleteLater()
    _delete_deferred()


def _top_level_widgets() -> dict:
    """The application's top-level widgets by their C++ object (a Python wrapper can be made anew each time)."""
    widgets = sys.modules.get("PySide6.QtWidgets")
    app = widgets.QApplication.instance() if widgets is not None else None
    if not isinstance(app, widgets.QApplication if widgets is not None else ()):
        return {}  # none, or a QGuiApplication (the self-test's), which has no widgets
    import shiboken6

    return {shiboken6.getCppPointer(w)[0]: w for w in app.topLevelWidgets()}


def _delete_deferred() -> None:
    """Run the deletions ``deleteLater`` scheduled, which ``processEvents`` outside an event loop never does."""
    if "PySide6.QtWidgets" not in sys.modules:
        return
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()


@pytest.fixture
def sample_image_bgr() -> np.ndarray:
    """A synthetic 200x200 image with a few flat-colored blocks plus noise."""
    rng = np.random.default_rng(42)
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:100, :100] = (200, 30, 30)     # blue-ish block (BGR)
    img[:100, 100:] = (30, 180, 30)     # green block
    img[100:, :100] = (30, 30, 200)     # red block
    img[100:, 100:] = (200, 200, 30)    # cyan-ish block
    noise = rng.integers(-10, 10, size=img.shape, dtype=np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


@pytest.fixture
def speckled_image_bgr() -> np.ndarray:
    """Dark and light halves sprinkled with single gray pixels.

    Quantized to 3 colors, the specks get a color of their own, but merging
    folds them into their neighbors, so that color never reaches the legend.
    """
    img = np.full((60, 80, 3), 230, dtype=np.uint8)
    img[:, :40] = 20
    img[5::10, 5::10] = 128
    return img
