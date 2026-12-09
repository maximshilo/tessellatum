"""Where the app keeps its files in the user's folders, found with QtCore alone (no window needed)."""

from __future__ import annotations

from pathlib import Path


def app_folder(kind: str) -> Path | None:
    """The app's own folder of ``kind`` ("AppDataLocation", "AppConfigLocation"), as the window finds it under its
    organization and application names (``main``), or None where it can't be found (no PySide6, or no such folder)."""
    try:
        from PySide6.QtCore import QCoreApplication, QStandardPaths
    except ImportError:
        return None
    names = QCoreApplication.applicationName(), QCoreApplication.organizationName()
    QCoreApplication.setApplicationName("Tessellatum")
    QCoreApplication.setOrganizationName("Tessellatum")
    try:
        folder = QStandardPaths.writableLocation(getattr(QStandardPaths.StandardLocation, kind))
    finally:  # put back: a process that runs the command line in itself (a test) keeps its own
        QCoreApplication.setApplicationName(names[0])
        QCoreApplication.setOrganizationName(names[1])
    return Path(folder) if folder else None


def models_folder() -> Path | None:
    """Where models are downloaded to (see ``core.models``): ``models`` in the app's data folder."""
    from tessellatum.core.models import FOLDER

    data = app_folder("AppDataLocation")
    return data / FOLDER if data is not None else None
