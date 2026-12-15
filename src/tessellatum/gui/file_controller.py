"""The document's life, for the main window: opening a picture (a file, an example, a paste, a drop) or a project,
saving it, closing it, the unsaved work asked about, crash recovery, the recent projects and pictures, the
window's title, and the subject model's download.

``FileController`` reads the window as its host: the document, the panel, the recovery store, and the dialogs it
asks through the window (``ask_open_path``, ``ask_save_path``, ``_ask_unsaved``, ``_run_recovery_dialog``), which
tests answer in its place.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QDialog
from tessellatum.app import errors
from tessellatum.app import project as projects
from tessellatum.app.jobs import PREVIEW
from tessellatum.app.recovery import Snapshot
from tessellatum.core import subject
from tessellatum.core import framing as framings
from tessellatum.gui.notifications import ERROR, INFO
from tessellatum.gui.status import DONE, FAILED
from tessellatum.gui.i18n import translate
from tessellatum.gui.model_download import ModelDownloadDialog

log = logging.getLogger(__name__)

SAVE_CHANGES, DISCARD_CHANGES, KEEP_WORKING = "save", "discard", "cancel"  # unsaved work (see settle_unsaved)
IMAGE_PATTERNS = "*.png *.jpg *.jpeg *.bmp *.webp *.tiff *.gif"


def image_filter() -> str:
    """The file dialogs' filters, in the interface's language."""
    return translate("main_window", "Images ({patterns})").format(patterns=IMAGE_PATTERNS)


def project_filter() -> str:
    return translate("main_window", "Tessellatum projects ({patterns})").format(patterns=f"*{projects.SUFFIX}")


def open_filter() -> str:
    both = translate("main_window", "Pictures and projects ({patterns})").format(
        patterns=f"*{projects.SUFFIX} {IMAGE_PATTERNS}")
    return f"{both};;{image_filter()};;{project_filter()}"


RECENT_KEY = "recent/projects"
RECENT_PICTURES_KEY = "recent/pictures"
PASTED_NAME = "Pasted picture.png"
PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif", ".gif")
RECENT_MAX = 10


def _keep_bytes(source) -> None:
    """Give a picture that came from no file (pasted, say) bytes to keep in a project: a PNG, lossless."""
    if source.data is None:
        out = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(source.image[:, :, ::-1])).save(out, "PNG")
        source.data = out.getvalue()
        source.name = f"{Path(source.name or 'picture').stem}.png"



class FileController:
    """Opening, saving and closing the document, recovery, and the recent lists."""

    def __init__(self, host) -> None:
        self.host = host
        self._recovery_revision: int | None = None  # the document's revision the last snapshot was of
        self._recent_kept: dict[str, list[str]] = {}  # the recent projects and pictures, without a store
        self.model_dialog: ModelDownloadDialog | None = None  # the subject model's download, while it is open

    def open_image(self) -> None:
        """File > Open: a picture, or a project saved before."""
        path_str = self.host.ask_open_path(translate("main_window", "Open"), self.folder(), open_filter())
        if path_str:
            self.open_path(Path(path_str))

    def open_path(self, path: Path) -> None:
        """Open ``path``: a project (``.tessellatum``) in place of the document, or a picture into it, as one step
        to undo. A file that can't be read says why and leaves the work as it was."""
        path = Path(path)
        if path.suffix.lower() == projects.SUFFIX:
            self.open_project(path)
            return
        if path.suffix.lower() not in PICTURE_SUFFIXES:
            self._open_failed(path, ValueError("Tessellatum opens pictures (PNG, JPEG, BMP, WebP, TIFF, GIF) and "
                                               f"projects ({projects.SUFFIX})"))
            return
        try:
            if path.stat().st_size > projects.MAX_SOURCE:  # refused before it is read
                raise projects.ProjectError("it is larger than Tessellatum opens")
            data = path.read_bytes()
            # As from the file itself, its bytes kept for a project, and checked as a project's picture is: whatever
            # opens can be saved and recovered.
            image = projects.decode_image(data, "it")
        except Exception as exc:  # noqa: BLE001
            self._open_failed(path, exc)
            return
        self._open_picture(image, path, data, None)
        self._remember_recent(path, RECENT_PICTURES_KEY)

    def _open_failed(self, path: Path, exc: Exception) -> None:
        text = translate("main_window", "Could not open {0}: {exc}").format(path.name, exc=exc)
        self.host.diagnostics.add(ERROR, text)
        self.host._say(text, FAILED)
        self.host.notify(ERROR, text)

    def folder(self) -> str:
        """Where a file dialog starts: the project's folder, else the picture's; empty for the dialog's own."""
        project = self.host.document.project_path()
        source = self.host.document.source()
        if project is not None:
            return str(project.parent)
        if source is not None and source.path is not None:
            return str(source.path.parent)
        return ""

    def has_unsaved_work(self) -> bool:
        """Whether closing the picture would lose changes: it changed since it was opened or saved."""
        if self.host._record_scheduled:
            self.host._record_settings()
        return self.host.current_image_bgr is not None and not self.host.history.is_clean()

    def document_name(self) -> str:
        project = self.host.document.project_path()
        if project is not None:
            return project.name
        source = self.host.document.source()
        return source.name if source is not None and source.name else translate("main_window", "Untitled")

    def settle_unsaved(self) -> bool:
        """Before the work is replaced or closed: True if it may be (nothing unsaved, saved now, or let go), False if
        the user cancelled or the save didn't happen."""
        if not self.has_unsaved_work():
            return True
        answer = self.host._ask_unsaved(self.document_name())
        if answer == SAVE_CHANGES:
            return self.save_project()
        return answer == DISCARD_CHANGES

    def _busy_with_file(self) -> bool:
        if self.host.exporter.exporting():
            self.host.notify(INFO, translate("main_window", "Wait for the export to finish first."))
            return True
        return False

    def open_project(self, path: Path) -> bool:
        """Open the project at ``path`` in place of the document (asking first about unsaved changes) and make its
        page. A project that can't be read says why and leaves the work as it was. True if it was opened."""
        path = Path(path)
        if self._busy_with_file() or not self.settle_unsaved():
            return False
        try:
            loaded = projects.read_project(path)
        except (projects.ProjectError, OSError) as exc:
            self._open_failed(path, exc)
            return False
        self._load_project(loaded, path)
        self._remember_recent(path)
        self.host._say(translate("main_window", "Opened {0}.").format(path.name))
        self.host.pages.generate_preview()  # its page, made again: projects keep the picture and the settings, not pages
        return True

    def _load_project(self, loaded: projects.Project, path: Path | None) -> None:
        """Make ``loaded`` the work, saved in ``path``: its settings shown, its picture open, nothing to undo."""
        self.host._restoring = True
        try:
            self.host.controls.show_settings(loaded.settings)
        finally:
            self.host._restoring = False
        self.host.controls.edit_label = None
        self.host._show_source(loaded.image, None, loaded.source_bytes, loaded.source_name)
        self.host.preview.clear_page()
        self.host._original_kept = None
        self.host._previous = None
        self.host._show_previous_state()
        self.host._refresh_compare()
        self.host._recorded = self.host.controls.snapshot()
        self.host.history.clear()
        self.host.history.set_clean()
        self.host.document.mark_saved()
        self.host.document.set_project_path(path)
        if self.host.recovery is not None:
            self.host.recovery.clear()  # the work now is what the project holds

    def save_project(self) -> bool:
        """Save the document in its project, or ask where (Save As) if it has none. True if it was saved."""
        path = self.host.document.project_path()
        if path is None:
            return self.save_project_as()
        return self._write_project(path)

    def save_project_as(self) -> bool:
        """Ask where, and save the document there as a project; the one it was in stays as it is."""
        if self.host.current_image_bgr is None:
            self.host.pages.no_picture()
            return False
        stem = Path(self.document_name()).stem
        start = f"{stem}{projects.SUFFIX}"
        if self.folder():
            start = str(Path(self.folder()) / start)
        path_str = self.host.ask_save_path(translate("main_window", "Save Project"), start, project_filter())
        if not path_str:
            return False
        path = Path(path_str)
        if path.suffix.lower() != projects.SUFFIX:
            path = path.with_name(path.name + projects.SUFFIX)
        return self._write_project(path)

    def _write_project(self, path: Path) -> bool:
        source = self.host.document.source()
        if source is None:
            self.host.pages.no_picture()
            return False
        if self.host._record_scheduled:
            self.host._record_settings()
        _keep_bytes(source)
        try:
            projects.save_project(path, self.host.controls.snapshot(), source.name or "picture.png", source.data,
                                  source.image)
        except (OSError, projects.ProjectError) as exc:
            text = errors.explain(errors.WRITING, type(exc), str(exc), file_name=path.name)
            self.host.diagnostics.add(
                ERROR, translate("main_window", "Saving {path} failed: {exc}").format(path=path, exc=exc)
            )
            self.host._say(translate("main_window", "Couldn't save {0}.").format(path.name), FAILED)
            retry = (translate("main_window", "Retry"), lambda: self._write_project(path))
            self.host.notify(ERROR, text, [retry, self.host._details()])
            return False
        self.host.history.set_clean()
        self.host.document.mark_saved()
        self.host.document.set_project_path(path)
        self._remember_recent(path)
        if self.host.recovery is not None:
            self.host.recovery.clear()  # saved: nothing to recover
        self.host._say(translate("main_window", "Saved {0}.").format(path.name), DONE)
        return True

    def close_document(self) -> bool:
        """Close the picture and its project (asking first about unsaved changes): the window as it starts, the
        settings kept. True if it was closed."""
        if self._busy_with_file() or not self.settle_unsaved():
            return False
        self.host.jobs.drop(PREVIEW)
        self.host._show_source(None, None)
        self.host.preview.clear_page()
        self.host._original_kept = None
        self.host._previous = None
        self.host._show_previous_state()
        self.host._refresh_compare()
        self.host.history.clear()
        self.host.history.set_clean()
        self.host._recorded = self.host.controls.snapshot()
        self.host.document.mark_saved()
        self.host.document.set_project_path(None)
        self.host.controls.set_busy(False)
        if self.host.recovery is not None:
            self.host.recovery.clear()  # closed: let go
        return True

    def keep_for_recovery(self, force: bool = False) -> bool:
        """Write the work's snapshot if it has unsaved changes not kept yet (or with ``force``); remove it once there
        are none. True if one was written."""
        if self.host.recovery is None:
            return False
        if not self.has_unsaved_work():
            if self.host.recovery.has_snapshot():
                self.host.recovery.clear()
            self._recovery_revision = None
            return False
        revision = self.host.document.revision()
        if revision == self._recovery_revision and not force:
            return False
        source = self.host.document.source()
        _keep_bytes(source)
        try:
            host = self.host
            host.recovery.write(host.controls.snapshot(), source.name or "picture.png", source.data, source.image,
                                self.document_name(), host.document.project_path())
        except OSError as exc:
            log.warning("keeping the work for recovery failed: %s", exc)
            return False
        self._recovery_revision = revision
        return True

    def offer_recovery(self) -> None:
        """As the app starts: the work a crash left, if any, offered back (see ``gui.recovery_dialog``)."""
        if self.host.recovery is None:
            return
        self.host.recovery.prune()
        pending = self.host.recovery.pending()
        if not pending:
            return
        from tessellatum.gui.recovery_dialog import RecoveryDialog

        dialog = RecoveryDialog(pending, self.host.recovery, self.host)
        if self.host._run_recovery_dialog(dialog) and dialog.chosen is not None:
            self.restore_snapshot(dialog.chosen)

    def restore_snapshot(self, snapshot: Snapshot) -> bool:
        """Make ``snapshot`` the work: unsaved, saying where it came from, kept again as this session's before the
        snapshot is let go. True if it was restored."""
        if self._busy_with_file() or not self.settle_unsaved():
            return False
        try:
            loaded = projects.read_project(snapshot.path)
        except (projects.ProjectError, OSError) as exc:
            self._open_failed(snapshot.path, exc)
            return False
        self._load_project(loaded, snapshot.project)
        self.host.history.mark_unsaved()
        self.keep_for_recovery(force=True)
        self.host.recovery.discard(snapshot)
        from tessellatum.gui.recovery_dialog import when

        text = translate("main_window", "Recovered {0} as it was {1}. It isn't saved: Save Project keeps it.").format(
            snapshot.name, when(snapshot.saved_at)
        )
        self.host._say(text)
        self.host.notify(INFO, text)
        self.host.pages.generate_preview()
        return True

    def show_title(self) -> None:
        if self.host.current_image_bgr is None and self.host.document.project_path() is None:
            self.host.setWindowTitle(translate("main_window", "Tessellatum"))
            self.host.setWindowModified(False)
            return
        self.host.setWindowTitle(translate("main_window", "{0}[*] — Tessellatum").format(self.document_name()))
        self.host.setWindowModified(self.host.current_image_bgr is not None and not self.host.history.is_clean())

    def _recent(self, key: str) -> list[Path]:
        if self.host._store is None:
            kept = self._recent_kept.get(key, [])
        else:
            kept = self.host._store.value(key, [])
            kept = [kept] if isinstance(kept, str) else list(kept or [])
        return [Path(p) for p in kept if isinstance(p, str) and p]

    def _set_recent_list(self, key: str, paths: list[Path]) -> None:
        kept = [str(p) for p in paths[:RECENT_MAX]]
        if self.host._store is None:
            self._recent_kept[key] = kept
        else:
            self.host._store.setValue(key, kept)
        self.show_welcome_recent()

    def recent_projects(self) -> list[Path]:
        """The projects opened or saved last, the latest first (whether or not they are still there)."""
        return self._recent(RECENT_KEY)

    def recent_pictures(self) -> list[Path]:
        """The pictures opened last, the latest first (whether or not they are still there)."""
        return self._recent(RECENT_PICTURES_KEY)

    def _remember_recent(self, path: Path, key: str = RECENT_KEY) -> None:
        path = Path(path).absolute()
        self._set_recent_list(key, [path] + [p for p in self._recent(key) if p != path])

    def forget_recent(self, path: Path) -> None:
        """Take ``path`` off the recent lists (Remove, on the welcome page)."""
        for key in (RECENT_KEY, RECENT_PICTURES_KEY):
            self._set_recent_list(key, [p for p in self._recent(key) if p != path])

    def clear_recent(self) -> None:
        for key in (RECENT_KEY, RECENT_PICTURES_KEY):
            self._set_recent_list(key, [])

    def show_recent(self) -> None:
        """File > Open Recent as it opens: the recent projects, then the pictures, still there; and Clear."""
        menu = self.host.recent_menu
        menu.clear()
        shown = 0
        for paths, open_one in ((self.recent_projects(), self.open_project), (self.recent_pictures(), self.open_path)):
            there = [p for p in paths if p.is_file()]
            if there and shown:
                menu.addSeparator()
            for path in there:
                action = menu.addAction(path.name)
                action.setToolTip(str(path))
                action.setStatusTip(str(path))
                action.triggered.connect(lambda _checked=False, p=path, o=open_one: o(p))
            shown += len(there)
        if not shown:
            menu.addAction(translate("main_window", "No recent files")).setEnabled(False)
        menu.addSeparator()
        clear = menu.addAction(translate("main_window", "&Clear Recent"))
        clear.setEnabled(bool(self.recent_projects() or self.recent_pictures()))
        clear.triggered.connect(self.clear_recent)

    def show_welcome_recent(self) -> None:
        if getattr(self.host, "welcome", None) is not None:
            self.host.welcome.set_recent(self.recent_projects(), self.recent_pictures())

    def open_picture_dialog(self) -> None:
        path_str = self.host.ask_open_path(translate("main_window", "Open Picture"), self.folder(), image_filter())
        if path_str:
            self.open_path(Path(path_str))

    def open_project_dialog(self) -> None:
        path_str = self.host.ask_open_path(translate("main_window", "Open Project"), self.folder(),
                                           project_filter())
        if path_str:
            self.open_project(Path(path_str))

    def open_example(self, path: Path) -> bool:
        """Open the example picture ``path`` (``gui.welcome``) and make its page: as a picture from no folder, so
        that saving and exporting never suggest the app's own."""
        try:
            data = Path(path).read_bytes()
            image = projects.decode_image(data)
        except (OSError, projects.ProjectError) as exc:
            self._open_failed(Path(path), exc)
            return False
        self._open_picture(image, None, data, Path(path).name)
        self.host.pages.generate_preview()
        return True

    def _open_picture(self, image: np.ndarray, path: Path | None, data: bytes | None, name: str | None) -> None:
        """Make ``image`` the picture: into the work open as one step to undo, the settings kept."""
        old = self.host.document.source()
        if self.host.controls.strokes():
            # The strokes were painted on the last picture: they mean nothing on this one. Taken away first, so that
            # undoing the Open shows the last picture with them gone, and undoing again brings them back.
            self.host.controls.set_strokes((), translate("main_window", "Clear Detail Strokes"))
            if self.host._record_scheduled:
                self.host._record_settings()
        if self.host.controls.edits():
            # Likewise the region edits, which name the last picture's parts.
            self.host.controls.set_edits((), translate("main_window", "Clear Region Edits"))
            if self.host._record_scheduled:
                self.host._record_settings()
        # And the framing, made for the last picture: this one is framed as its camera held it (its EXIF tag).
        height, width = image.shape[:2]
        upright = framings.from_exif(framings.exif_orientation(data), (width, height)) if data else framings.IDENTITY
        if self.host.controls.framing() != upright:
            self.host.controls.set_framing(upright, translate("main_window", "Frame Picture"))
            if self.host._record_scheduled:
                self.host._record_settings()
        self.host._show_source(image, path, data, name)
        if not upright.is_identity:
            loaded = translate("main_window", "Loaded {name}, turned as its camera held it. Click \"Generate "
                                              "Preview\".")
            self.host._say(loaded.format(name=name or translate("main_window", "the picture")))
        if old is not None:  # a picture replaced in an open document: undoable, the loads kept with their hashes
            source = self.host.document.source()
            self.host.history.record_source(old, source, translate("main_window", "Open {0}").format(source.name))

    def open_image_data(self, image: QImage, name: str = PASTED_NAME) -> bool:
        """Open a picture handed over as an image (pasted, or dropped from another app): on white where it is
        transparent, kept as a PNG. True if it was opened."""
        if image.isNull() or image.width() * image.height() > projects.MAX_PIXELS:
            self.host.notify(ERROR, translate("main_window", "That picture can't be opened: it is empty, or larger "
                                                             "than Tessellatum opens."))
            return False
        flat = QImage(image.size(), QImage.Format_RGB888)
        flat.fill(Qt.white)
        painter = QPainter(flat)
        painter.drawImage(0, 0, image)
        painter.end()
        width, height, line = flat.width(), flat.height(), flat.bytesPerLine()
        rows = np.frombuffer(flat.constBits(), np.uint8, count=line * height).reshape(height, line)
        rgb = rows[:, : width * 3].reshape(height, width, 3)
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, "PNG")
        self._open_picture(np.ascontiguousarray(rgb[:, :, ::-1]), None, out.getvalue(), name)
        return True

    @staticmethod
    def handed_over(mime, text_paths: bool = False):
        """What a drop or the clipboard holds: ("file", path), ("image", QImage), or None. A file named in text counts
        only with ``text_paths`` (a path copied as text, then pasted)."""
        for url in mime.urls() if mime.hasUrls() else ():
            if url.isLocalFile():
                return "file", Path(url.toLocalFile())
        if mime.hasImage():
            image = mime.imageData()
            if isinstance(image, QImage) and not image.isNull():
                return "image", image
            if isinstance(image, QPixmap) and not image.isNull():
                return "image", image.toImage()
        if text_paths and mime.hasText():
            text = mime.text().strip().strip('"').strip("'")
            if text and "\n" not in text:
                path = Path(text[7:] if text.startswith("file://") else text)
                if path.is_file():
                    return "file", path
        return None

    def take(self, handed) -> None:
        kind, value = handed
        if kind == "file":
            self.open_path(value)
        else:
            self.open_image_data(value)

    def paste(self) -> None:
        """Edit > Paste Picture: the picture copied, or the picture or project whose file (or path) was copied."""
        handed = self.handed_over(QApplication.clipboard().mimeData(), text_paths=True)
        if handed is None:
            self.host.notify(INFO, translate("main_window", "There's no picture to paste: copy a picture, or a "
                                                            "picture's file, then paste."))
            return
        self.take(handed)

    def download_subject_model(self, start: bool = False) -> None:
        """Offer the subject model's download (see ``ModelDownloadDialog``), started at once with ``start``; once it is
        here, the page is made again."""
        if self.model_dialog is not None:
            self.model_dialog.raise_()
            return
        dialog = ModelDownloadDialog(subject.CUTOUT_MODEL, translate("main_window", "Leaving the background blank"),
                                     self.host)
        self.model_dialog = dialog

        def done(result: int) -> None:
            self.model_dialog = None
            dialog.deleteLater()
            if result == QDialog.Accepted:
                self.host.pages._told_notice = None
                self.host._say(translate("main_window", "The subject model is downloaded."), DONE)
                if self.host.current_image_bgr is not None:
                    self.host.pages.generate_preview()

        dialog.finished.connect(done)
        dialog.open()
        if start:
            dialog.start()
