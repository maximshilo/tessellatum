"""The document: the picture being worked on, its settings, and the page made of them, apart from any widget.

What the user edits lives here, once: the panel shows it and writes its edits into it, the window reads the settings
to make and export pages from it, and later undo, projects and recovery (H1, H3) save and restore it. The workspace
(zoom, the version shown, panels) is not part of it.

Every change of the settings is one ``settings_changed`` with the new revision; an edit that changes nothing emits
nothing. The picture's content hash, its identity for caches and stale-result checks, is worked out off the GUI
thread and announced with ``source_identified``.

The page is made of the picture framed as the settings say (``framed_image``, see ``core.framing``); the picture
itself, its bytes and its hash stay as read, and the framing is in the settings' generation key, so the result cache
tells framings apart without hashing framed pixels.
"""

from __future__ import annotations

import hashlib
import itertools
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core.framing import Framing

_tokens = itertools.count(1)
FRAMED_KEPT = 2  # framed pictures kept per picture: the framing now and the one before, for an undo


class _Hashes(QObject):
    """Where the hashing threads report, for every document: an object that outlives them all, so that a thread never
    emits from a document deleted while it hashed (which raises in the thread, and races the deletion). A document
    deleted meanwhile is simply no longer connected; each takes only its own picture's hash, by its token."""

    found = Signal(int, str)  # a load's token and its picture's hash


_hashes: _Hashes | None = None


def _hash_reports() -> _Hashes:
    global _hashes
    if _hashes is None:
        _hashes = _Hashes()  # made on the GUI thread, by the first document, and kept for the process
    return _hashes


@dataclass(eq=False)
class Source:
    """The picture: its pixels (BGR), where it came from, its file's bytes as read (what a project keeps), its file
    name, and its content hash once worked out."""

    image: np.ndarray
    path: Path | None = None
    token: int = field(default_factory=lambda: next(_tokens))  # this load of it, whatever its content
    content_hash: str | None = None
    data: bytes | None = None  # the file's bytes, as read; None for a picture that came from no file
    name: str | None = None  # its file's name, the path's if it has one
    # The picture framed, by framing, the latest last: one array per framing, so that the pipeline's stage cache,
    # which knows a picture by its array, finds the stages it made of it.
    _framed: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.name is None and self.path is not None:
            self.name = self.path.name

    def framed(self, framing: Framing) -> np.ndarray:
        """The picture framed by ``framing``: the picture itself for the identity, or one made for another size;
        the same array each time for the same framing while it is one of the last ``FRAMED_KEPT``."""
        height, width = self.image.shape[:2]
        if framing.is_identity or not framing.for_size((width, height)):
            return self.image
        image = self._framed.pop(framing, None)
        if image is None:
            image = framing.apply(self.image)
            image.flags.writeable = False  # shared by every page made of it, as the picture is
        self._framed[framing] = image
        while len(self._framed) > FRAMED_KEPT:
            del self._framed[next(iter(self._framed))]
        return image


def content_hash(image: np.ndarray) -> str:
    """A hash of the picture's pixels and shape: equal for equal pictures, wherever they came from."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(repr((image.shape, image.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(image).data)
    return digest.hexdigest()


class Document(QObject):
    settings_changed = Signal(int)  # the new revision
    source_changed = Signal()
    source_identified = Signal(str)  # the picture's content hash, once worked out
    result_changed = Signal()
    dirty_changed = Signal(bool)
    project_changed = Signal()  # the project file it is saved in

    def __init__(self, settings: DocumentSettings | None = None, parent: QObject | None = None):
        super().__init__(parent)
        self._settings = settings if settings is not None else DocumentSettings()
        self._revision = 0
        self._saved_revision = 0
        self._source: Source | None = None
        self._result = None
        self._result_settings: DocumentSettings | None = None
        self._project_path: Path | None = None
        _hash_reports().found.connect(self._on_hashed)  # queued: the threads emit it

    # -- Settings ---------------------------------------------------------------
    def settings(self) -> DocumentSettings:
        return self._settings

    def revision(self) -> int:
        """How many changes the document has had: settings and pictures alike."""
        return self._revision

    def set_settings(self, settings: DocumentSettings) -> bool:
        """Make ``settings`` the document's; True if they differ from what it had (and ``settings_changed`` was
        emitted), False if they're the same."""
        if settings == self._settings:
            return False
        was_dirty = self.is_dirty()
        self._settings = settings
        self._revision += 1
        self.settings_changed.emit(self._revision)
        self._dirty_maybe_changed(was_dirty)
        return True

    # -- The picture ------------------------------------------------------------
    def source(self) -> Source | None:
        return self._source

    def set_source(self, image: np.ndarray | None, path: Path | None = None, data: bytes | None = None,
                   name: str | None = None) -> Source | None:
        """Work on ``image`` (BGR) now, read from ``path`` (or from a file named ``name``, whose bytes are
        ``data``) if it was; None for no picture. The result made of the last picture is dropped. Its hash is worked
        out in the background (``source_identified``)."""
        return self.restore_source(None if image is None else Source(image, path, data=data, name=name))

    def restore_source(self, source: Source | None) -> Source | None:
        """Work on ``source`` again, a picture this document held before (an Open undone or redone), as it was: the
        same load, its hash kept if it was worked out (else worked out again). The result made of the last picture
        is dropped."""
        was_dirty = self.is_dirty()
        self._source = source
        self._revision += 1
        self.set_result(None)
        self.source_changed.emit()
        self._dirty_maybe_changed(was_dirty)
        # A hash kept is the source's already, so nothing is announced: ``source_identified`` is for a hash found now.
        if source is not None and source.content_hash is None:
            threading.Thread(
                target=lambda reports=_hash_reports(): reports.found.emit(source.token, content_hash(source.image)),
                name="source-hash", daemon=True,
            ).start()
        return source

    def _on_hashed(self, token: int, digest: str) -> None:
        source = self._source
        if source is None or source.token != token or source.content_hash is not None:
            return  # a picture since replaced, or identified already
        source.content_hash = digest
        self.source_identified.emit(digest)

    # -- The page made ----------------------------------------------------------
    def result(self):
        """The page last made of the picture (a ``GeneratedPage``), or None."""
        return self._result

    def result_settings(self) -> DocumentSettings | None:
        """The settings the result was made with."""
        return self._result_settings

    def set_result(self, page, settings: DocumentSettings | None = None) -> None:
        """``page``, made of the current picture with ``settings`` (by default, the document's own), or None."""
        if page is None and self._result is None:
            return
        self._result = page
        self._result_settings = None if page is None else (settings if settings is not None else self._settings)
        self.result_changed.emit()

    def result_is_current(self) -> bool:
        """Whether the result is what the settings would make now (the legend and export options aside)."""
        if self._result is None or self._result_settings is None:
            return False
        return self._result_settings.generation_key() == self._settings.generation_key()

    # -- The project ------------------------------------------------------------------
    def project_path(self) -> Path | None:
        """The project file the document was opened from or last saved to, or None."""
        return self._project_path

    def set_project_path(self, path: Path | None) -> None:
        self._project_path = None if path is None else Path(path)
        self.project_changed.emit()

    # -- Saved or not ---------------------------------------------------------------
    def is_dirty(self) -> bool:
        """Whether it changed since it was last saved (or made)."""
        return self._revision != self._saved_revision

    def mark_saved(self) -> None:
        was_dirty = self.is_dirty()
        self._saved_revision = self._revision
        self._dirty_maybe_changed(was_dirty)

    def _dirty_maybe_changed(self, was_dirty: bool) -> None:
        if self.is_dirty() != was_dirty:
            self.dirty_changed.emit(self.is_dirty())
