"""A failure said so the user can act on it: what went wrong, in words, and what to try. Qt-free.

The window says ``explain(...)`` in its notification; the exception's own message and traceback go to the
diagnostics, behind the notification's Details.
"""

from __future__ import annotations

import errno

class TessellatumError(Exception):
    """A failure the API (``tessellatum.api``) and the command line report: ``code`` names its kind, as the command
    line's JSON does, and the message says what went wrong in words."""

    code = "internal"

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code


class PictureError(TessellatumError):
    """A picture that can't be opened: missing, unreadable, or too large."""

    code = "unreadable"


class SettingsError(TessellatumError):
    """Settings that can't be made: an unknown setting or preset, a value out of range, a settings file that is wrong."""

    code = "bad-settings"


class WriteError(TessellatumError):
    """A file that can't be written."""

    code = "cannot-write"


class Cancelled(TessellatumError):
    """Work stopped because the caller asked (``cancel`` returned True)."""

    code = "cancelled"


# What failed, as the window asks for it: making a page (a preview, a page to export, its print layout) or writing a
# file.
MAKING, WRITING = "making", "writing"

# A page that ran out of memory on one of these papers is offered the next smaller of its kind: A1, A2, A3, A4;
# Tabloid or Legal, Letter; and the canvases down to the smallest in their units. On a custom sheet, a smaller size.
_SMALLER = {
    "A1": "A2", "A2": "A3", "A3": "A4", "Tabloid": "Letter", "Legal": "Letter",
    "60 × 75 cm canvas": "50 × 65 cm canvas", "50 × 65 cm canvas": "40 × 50 cm canvas",
    "40 × 50 cm canvas": "30 × 40 cm canvas", "18 × 24 in canvas": "16 × 20 in canvas",
    "16 × 20 in canvas": "12 × 16 in canvas",
}

_MEMORY_WORDS = ("out of memory", "insufficient memory", "cannot allocate", "unable to allocate", "bad_alloc")


def is_memory_error(error_type: type | None, message: str) -> bool:
    """Whether a failure was running out of memory: a ``MemoryError`` (NumPy's included), or an OpenCV or other error
    saying so."""
    if error_type is not None and issubclass(error_type, MemoryError):
        return True
    return any(words in message.lower() for words in _MEMORY_WORDS)


def explain(
    what: str,
    error_type: type | None,
    message: str,
    paper: str = "A4",
    file_format: str | None = None,
    file_name: str = "",
) -> str:
    """The failure of ``what`` (``MAKING`` or ``WRITING``), an ``error_type`` saying ``message``, in words that say
    what to try. ``paper`` is the page's; ``file_format`` ("PNG", "PDF", "Palette") and ``file_name`` the file being
    written, if one was."""
    smaller = _SMALLER.get(paper)
    smaller = "a smaller size, or A4" if paper == "Custom" else f"a smaller paper ({smaller})" if smaller else None
    if is_memory_error(error_type, message):
        if what == WRITING and file_format == "PNG":
            tip = f"a lower resolution, or {smaller}" if smaller else "a lower resolution"
            return f"There wasn't enough memory to draw the PNG at this size. Try {tip}."
        tip = f"{smaller}, " if smaller else ""
        on = "a custom sheet" if paper == "Custom" else paper
        large = " A page on A1 needs about 6 GB at Medium and 9 GB at Realistic." if paper == "A1" else ""
        return (f"There wasn't enough memory to make the page on {on}.{large} Try {tip}an easier difficulty, or "
                f"fewer pixels across the brush (Generation > Advanced > Resolution); closing other apps can help too.")
    if what == WRITING and error_type is not None and issubclass(error_type, OSError):
        name = file_name or "the file"
        code = _errno(message)
        if issubclass(error_type, PermissionError) or code in (errno.EACCES, errno.EPERM):
            return (f"Couldn't write {name}: it may be open in another app, or the folder may not allow it. Close it, "
                    f"or export to another folder.")
        if code == errno.ENOSPC or "no space" in message.lower():
            return f"Couldn't write {name}: the disk is full. Free some space, or export to another drive."
        if issubclass(error_type, FileNotFoundError) or code == errno.ENOENT:
            return f"Couldn't write {name}: its folder no longer exists. Export to another folder."
        return f"Couldn't write {name}: {message}"
    if what == WRITING:
        return f"Couldn't write {file_name or 'the file'}: {message}"
    return f"The page couldn't be made: {message}"


def _errno(message: str) -> int | None:
    """The error number an OSError's message starts with ("[Errno 13] ..."), if it does."""
    if message.startswith("[Errno ") and "]" in message:
        try:
            return int(message[len("[Errno "): message.index("]")])
        except ValueError:
            return None
    if message.startswith("[WinError ") and "]" in message:
        code = message[len("[WinError "): message.index("]")]
        return {"5": errno.EACCES, "112": errno.ENOSPC, "3": errno.ENOENT}.get(code)
    return None
