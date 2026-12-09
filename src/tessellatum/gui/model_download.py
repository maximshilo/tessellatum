"""The dialog that downloads a model the app's source doesn't hold (see ``core.models``), when a choice needs it.

It says what the model is for and how large it is, and downloads it only when asked: **Download** fetches it in the
background, with a progress bar, into the app's data folder, checked against its published SHA-256 before it is used.
**Cancel** stops a download and closes the dialog; a failed one says why in plain words, with **Try again**. Nothing is
downloaded unless the painter asks. The download runs in a thread of its own, so the window stays live.
"""

from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from tessellatum.core import models
from tessellatum.gui.i18n import translate


class _Fetch(QThread):
    """``models.download(key)``, off the GUI thread: its progress and its end as signals."""

    progressed = Signal(int, int)  # bytes fetched, the file's size
    fetched = Signal(str)  # where it was saved
    failed = Signal(str, str)  # the reason (``models.OFFLINE`` ...) and the message

    def __init__(self, key: str, parent=None):
        super().__init__(parent)
        self._key = key
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        try:
            path = models.download(self._key, lambda done, total: self.progressed.emit(done, total), self._stop.is_set)
        except models.DownloadError as error:
            self.failed.emit(error.reason, error.message)
        else:
            self.fetched.emit(str(path))


class ModelDownloadDialog(QDialog):
    """Offers to download model ``key`` for ``what`` needs it (a sentence's start: "Leaving the background blank"),
    and does, when asked. Accepted once it is downloaded and checked; rejected if cancelled."""

    def __init__(self, key: str, what: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._key = key
        self._fetch: _Fetch | None = None
        entry = models.model(key)
        self.setWindowTitle(translate("model_download", "Download the Subject Model"))
        self.message = QLabel(translate(
            "model_download",
            "{what} needs the subject model ({size} MB), which this copy of the app doesn't have. It is downloaded "
            "once from the project's GitHub page and checked before it is used; nothing else is sent or "
            "downloaded.").format(what=what, size=entry.size_mb))
        self.message.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(True)
        self.bar.hide()
        self.buttons = QDialogButtonBox()
        self.download_button = QPushButton(translate("model_download", "Download"))
        self.download_button.setDefault(True)
        self.buttons.addButton(self.download_button, QDialogButtonBox.AcceptRole)
        self.cancel_button = self.buttons.addButton(QDialogButtonBox.Cancel)
        self.download_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.cancel)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        layout.addWidget(self.bar)
        layout.addWidget(self.buttons)
        self.setMinimumWidth(420)

    def start(self) -> None:
        """Download the model, in the background."""
        if self._fetch is not None:
            return
        self.download_button.setEnabled(False)
        self.bar.setValue(0)
        self.bar.show()
        self._fetch = _Fetch(self._key, self)
        self._fetch.progressed.connect(self._progressed)
        self._fetch.fetched.connect(self._fetched)
        self._fetch.failed.connect(self._failed)
        self._fetch.start()

    def cancel(self) -> None:
        """Stop a download under way, if any, and close."""
        if self._fetch is not None:
            self._fetch.stop()
            self._fetch.wait()
            self._fetch = None
        self.reject()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt's name
        if self._fetch is not None:
            self._fetch.stop()
            self._fetch.wait()
            self._fetch = None
        super().closeEvent(event)

    def _progressed(self, done: int, total: int) -> None:
        self.bar.setValue(int(100 * done / total) if total else 0)

    def _fetched(self, _path: str) -> None:
        self._end()
        self.accept()

    def _failed(self, reason: str, message: str) -> None:
        self._end()
        if reason == models.CANCELLED:
            return
        self.message.setText(message)
        self.bar.hide()
        self.download_button.setText(translate("model_download", "Try Again"))
        self.download_button.setEnabled(True)

    def _end(self) -> None:
        if self._fetch is not None:
            self._fetch.wait()
            self._fetch = None
