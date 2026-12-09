"""Models too large to keep in the repository: what each is, where it is looked for, and fetching it.

The small models the app runs (``resources/MODELS.md``) are in the repository and in every copy of the app. A larger
one is published as a file of a GitHub release of the project instead (``resources/models.json`` says which file, of
what size and SHA-256, from where): the app's own builds include it, so a downloaded app has it, but a copy run from
the source doesn't until it is fetched, once, into the user's data folder (``set_user_folder``).

A model is looked for in the app's resources first, then in that folder (``locate``). Each file is checked against
its SHA-256 the first time it is found in a process: a file that doesn't match -- damaged, cut short, or not the
published one -- is never used, and the model counts as missing. ``download`` fetches one, over HTTPS, into a
temporary file beside the place it goes, checks its size and SHA-256 and only then moves it into place, so a download
stopped part way, or a wrong file, leaves nothing behind. Nothing is ever downloaded but by ``download``.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import ssl
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from tessellatum.core.faces import RESOURCES_DIR

MANIFEST = RESOURCES_DIR / "models.json"
FOLDER = "models"  # the models' folder in the app's data folder

# How a download failed (``DownloadError.reason``), each said plainly by ``DownloadError.message``.
OFFLINE, HTTP, CHECKSUM, DISK, CANCELLED = "offline", "http", "checksum", "disk", "cancelled"
_TIMEOUT_S = 30  # without a byte for this long, a download counts as offline
_BLOCK = 1 << 20


@dataclass(frozen=True)
class Model:
    """A model the app can download: its ``key``, the ``file`` it is, ``size`` in bytes and ``sha256``, the ``url`` it
    comes from, and what it is, what uses it, its license and source, and what rebuilds it (from the manifest)."""

    key: str
    file: str
    size: int
    sha256: str
    url: str
    what: str
    used_by: str
    license: str
    source: str
    rebuild: str

    @property
    def size_mb(self) -> int:
        """Its size in whole megabytes, as the app says it."""
        return round(self.size / 1e6)


class ModelMissing(Exception):
    """Model ``key`` is needed but isn't here, or its file isn't the published one (see ``locate``)."""

    def __init__(self, key: str) -> None:
        super().__init__(f"The model {key!r} isn't here: download it first (see tessellatum.core.models).")
        self.key = key


class DownloadError(Exception):
    """A download that failed, and why: ``reason`` is one of ``OFFLINE``, ``HTTP``, ``CHECKSUM``, ``DISK`` and
    ``CANCELLED``; the message says it in plain words."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


_lock = threading.Lock()
_user_folder: Path | None = None
_folder_finder: Callable[[], Path | None] | None = None
_checked: dict[tuple[str, int, int], bool] = {}  # (path, size, mtime) -> whether its SHA-256 is the manifest's


def manifest() -> dict[str, Model]:
    """Every downloadable model, by key."""
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {key: Model(key=key, **entry) for key, entry in entries.items()}


def model(key: str) -> Model:
    """The downloadable model ``key`` (``KeyError`` if there is none)."""
    return manifest()[key]


def set_user_folder(folder: Path | None) -> None:
    """Where models are downloaded to and looked for after the app's resources: the ``models`` folder in the app's data
    folder, set by the app and its command line at start; None, only the app's resources."""
    global _user_folder
    _user_folder = None if folder is None else Path(folder)


def set_user_folder_finder(finder: Callable[[], Path | None] | None) -> None:
    """How to find the user's models folder if none is set, asked the first time it is needed (the Python API's: it
    finds the app's data folder with QtCore, which it imports for nothing else)."""
    global _folder_finder
    _folder_finder = finder


def user_folder() -> Path | None:
    """Where models are downloaded to, or None if nowhere is set or can be found."""
    global _user_folder
    if _user_folder is None and _folder_finder is not None:
        found = _folder_finder()
        with _lock:
            if _user_folder is None:
                _user_folder = None if found is None else Path(found)
    return _user_folder


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _sound(path: Path, entry: Model) -> bool:
    """Whether ``path`` is ``entry``'s file: its size and SHA-256 (checked once per file as it is now)."""
    try:
        stat = path.stat()
    except OSError:
        return False
    if stat.st_size != entry.size:
        return False
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _lock:
        known = _checked.get(key)
    if known is None:
        try:
            known = _sha256(path) == entry.sha256
        except OSError:
            known = False
        with _lock:
            _checked[key] = known
    return known


def places(key: str) -> list[Path]:
    """Where model ``key`` is looked for, in order: the app's resources, then the user's models folder."""
    entry = model(key)
    found = [RESOURCES_DIR / entry.file]
    folder = user_folder()
    if folder is not None:
        found.append(folder / entry.file)
    return found


def locate(key: str) -> Path | None:
    """Model ``key``'s file, if one is in its places and is the published file; None if not (missing or damaged)."""
    entry = model(key)
    for path in places(key):
        if _sound(path, entry):
            return path
    return None


def available(key: str) -> bool:
    """Whether model ``key`` can be used here."""
    return locate(key) is not None


def download(
    key: str,
    progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    folder: Path | None = None,
) -> Path:
    """Fetch model ``key`` into ``folder`` (by default the user's models folder) and return its path.

    ``progress`` is told the bytes fetched so far and the file's size as they come; ``should_cancel``, polled between
    blocks, stops the download when it returns True. The file is written beside its place under a temporary name,
    checked against the manifest's size and SHA-256, and only then moved into place. Raises ``DownloadError`` (the
    temporary file removed) if it can't be fetched, is cancelled, or isn't the published file.
    """
    entry = model(key)
    target_folder = folder if folder is not None else user_folder()
    if target_folder is None:
        raise DownloadError(DISK, "There's no folder to download the model to.")
    if not entry.url.startswith("https://"):
        raise DownloadError(HTTP, f"The model's address isn't HTTPS: {entry.url}")
    target = Path(target_folder) / entry.file
    partial = target.with_name(target.name + ".part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DownloadError(DISK, f"The folder for the model can't be made ({exc.strerror or exc}).") from None
    digest = hashlib.sha256()
    fetched = 0
    request = urllib.request.Request(entry.url, headers={"User-Agent": "Tessellatum"})
    try:
        with (urllib.request.urlopen(request, timeout=_TIMEOUT_S, context=_tls()) as response,
              partial.open("wb") as out):
            while True:
                if should_cancel is not None and should_cancel():
                    raise DownloadError(CANCELLED, "The download was cancelled.")
                block = response.read(_BLOCK)
                if not block:
                    break
                out.write(block)
                digest.update(block)
                fetched += len(block)
                if fetched > entry.size:
                    break
                if progress is not None:
                    progress(fetched, entry.size)
    except DownloadError:
        _remove(partial)
        raise
    except urllib.error.HTTPError as exc:
        _remove(partial)
        raise DownloadError(HTTP, f"The server answered {exc.code} ({exc.reason}).") from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
        _remove(partial)
        reason = getattr(exc, "reason", exc)
        raise DownloadError(OFFLINE, f"The model couldn't be reached: check the connection ({reason}).") from None
    except OSError as exc:
        _remove(partial)
        raise DownloadError(DISK, f"The model couldn't be saved ({exc.strerror or exc}): is the disk full?") from None
    if fetched != entry.size or digest.hexdigest() != entry.sha256:
        _remove(partial)
        raise DownloadError(CHECKSUM, "The file downloaded isn't the published model (its checksum differs): try "
                                      "again later.")
    try:
        os.replace(partial, target)
    except OSError as exc:
        _remove(partial)
        raise DownloadError(DISK, f"The model couldn't be saved ({exc.strerror or exc}).") from None
    return target


def _tls() -> ssl.SSLContext:
    """HTTPS verified against the system's certificates and Mozilla's (``certifi``), either enough: a system store
    missing an intermediate certificate, as a Windows one can be, then still reaches the download."""
    context = ssl.create_default_context()
    try:
        import certifi

        context.load_verify_locations(cafile=certifi.where())
    except (ImportError, OSError, ssl.SSLError):
        pass
    return context


def _remove(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass
