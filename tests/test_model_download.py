"""The subject model's download dialog (``gui.model_download``): it downloads only when asked, shows its progress, says
why a download failed and offers it again, and stops one when cancelled."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from tessellatum.core import models, subject  # noqa: E402
from tessellatum.gui.model_download import ModelDownloadDialog  # noqa: E402

_app = QApplication.instance() or QApplication([])


def _until(condition, seconds: float = 10.0) -> None:
    import time

    end = time.monotonic() + seconds
    while not condition():
        _app.processEvents()
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


@pytest.fixture
def dialog():
    widget = ModelDownloadDialog(subject.CUTOUT_MODEL, "Leaving the background blank")
    yield widget
    widget.close()
    widget.deleteLater()
    _app.processEvents()


def test_it_says_what_the_model_is_for_and_its_size_and_downloads_nothing_until_asked(dialog, monkeypatch):
    asked = []
    monkeypatch.setattr(models, "download", lambda *args, **kwargs: asked.append(1))
    text = dialog.message.text()
    assert text.startswith("Leaving the background blank needs the subject model")
    assert f"{models.model(subject.CUTOUT_MODEL).size_mb} MB" in text
    assert dialog.bar.isHidden() and asked == []


def test_a_download_shows_its_progress_and_accepts(dialog, monkeypatch, tmp_path):
    seen = []

    def download(key, progress=None, should_cancel=None, folder=None):
        progress(30, 100)
        return tmp_path / "m.onnx"

    monkeypatch.setattr(models, "download", download)
    dialog.bar.valueChanged.connect(seen.append)
    finished = []
    dialog.finished.connect(finished.append)
    dialog.start()
    _until(lambda: finished)
    assert finished == [QDialog.Accepted] and 30 in seen


def test_a_failed_download_says_why_and_offers_it_again(dialog, monkeypatch):
    def download(key, progress=None, should_cancel=None, folder=None):
        raise models.DownloadError(models.OFFLINE, "The model couldn't be reached: check the connection (no route).")

    monkeypatch.setattr(models, "download", download)
    dialog.start()
    _until(lambda: dialog.download_button.isEnabled())
    assert "check the connection" in dialog.message.text()
    assert dialog.download_button.text() == "Try Again" and dialog.bar.isHidden()


def test_cancel_stops_a_download_and_rejects(dialog, monkeypatch):
    import threading

    started = threading.Event()

    def download(key, progress=None, should_cancel=None, folder=None):
        started.set()
        while not should_cancel():
            pass
        raise models.DownloadError(models.CANCELLED, "cancelled")

    monkeypatch.setattr(models, "download", download)
    finished = []
    dialog.finished.connect(finished.append)
    dialog.start()
    assert started.wait(5)
    dialog.cancel()
    assert finished == [QDialog.Rejected]
