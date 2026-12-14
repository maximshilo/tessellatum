"""Tessellatum entry point: the window, or the command line's commands (see ``cli``), handed over before Qt is
imported, so they start quickly and need no display."""

from __future__ import annotations

import sys
from pathlib import Path

RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
APP_ICON_DIR = RESOURCES_DIR / "app-icon"  # the logo at each size, the small ones simplified (packaging/icons)
APP_ICON_SIZES = (16, 20, 24, 32, 48, 64, 128, 256, 512)


def window_icon():
    """The app's icon (a ``QIcon``) at every size it was drawn at, so the title bar and taskbar take the drawing made
    for their size (a 16 px icon is the simplified logo, not the large one shrunk)."""
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QIcon

    icon = QIcon()
    for size in APP_ICON_SIZES:
        path = APP_ICON_DIR / f"{size}.png"
        if path.is_file():
            icon.addFile(str(path), QSize(size, size))
    return icon


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--self-test":  # a check of a build (see ``selftest``), no window
        from tessellatum import selftest  # imported here: it imports this module, and only a build's check needs it

        sys.exit(selftest.run(Path(sys.argv[2])))

    from tessellatum import cli

    if is_cli_build():  # the console executable of a standalone build: always the command line
        sys.exit(cli.main(sys.argv[1:]))
    if cli.is_command(sys.argv[1:]):
        if sys.stdout is None:  # a windowed build (``tessellatum-cli`` is the console one): nowhere to print
            sys.exit(_no_console())
        sys.exit(cli.main(sys.argv[1:]))
    _window()


def is_cli_build() -> bool:
    """Whether this is a standalone build's ``tessellatum-cli`` executable (``packaging/tessellatum.spec``)."""
    return bool(getattr(sys, "frozen", False)) and Path(sys.executable).stem.casefold() == cli_name()


def cli_name() -> str:
    from tessellatum.cli import PROG

    return PROG


def _no_console() -> int:
    """Say, in a message box, where the command line is, for a command given to the windowed app."""
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication(sys.argv[:1])  # noqa: F841 - the message box's
    QMessageBox.information(None, "Tessellatum", "The command line is tessellatum-cli, in the same folder as "
                                                 "Tessellatum: run it from a terminal, e.g. tessellatum-cli --help.")
    from tessellatum import cli

    return cli.EXIT_USAGE


def _window() -> None:
    from PySide6.QtCore import QCoreApplication, QSettings, QStandardPaths, QTimer
    from PySide6.QtWidgets import QApplication

    from tessellatum.app import jobs, recovery
    from tessellatum.core import models
    from tessellatum.app.presets import FILE_NAME as PRESETS_FILE
    from tessellatum.app.presets import PresetStore
    from tessellatum.gui import i18n, preferences, theme
    from tessellatum.gui.main_window import MainWindow

    # The names first, so that the preferences can be read before the application exists: the interface's scale
    # applies only as it starts.
    QCoreApplication.setApplicationName("Tessellatum")
    QCoreApplication.setOrganizationName("Tessellatum")
    preferences.apply_scale_at_start(QSettings())
    app = QApplication(sys.argv)
    app.setWindowIcon(window_icon())
    # The interface's language: the system's, where a translation ships (or the pseudo-locale, if asked for).
    i18n.install(app)

    # The panel's settings and the theme picked are kept between runs, under the organization and application names
    # above.
    theme.install(app, QSettings())
    # Presets of one's own, in a file of their own in the app's preferences folder.
    config = Path(QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation))
    # Unsaved work kept for recovery, in the app's data folder (see ``app.recovery``).
    data = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation))
    try:
        keeper = recovery.RecoveryStore(data / recovery.FOLDER)
    except OSError:
        keeper = None  # nowhere to keep it: the app works without
    # The models the app downloads rather than ships in its source (``core.models``) go to its data folder too: a copy
    # run from the source fetches them there; the app's own builds have them in their resources.
    models.set_user_folder(data / models.FOLDER)
    window = MainWindow(store=QSettings(), presets=PresetStore(config / PRESETS_FILE), recovery=keeper)
    window.show()
    # What a crash left, offered once the window is up.
    QTimer.singleShot(0, window.files.offer_recovery)
    # Closing the window stops its jobs without waiting for them; quitting waits for them, bounded (see ``app.jobs``).
    app.aboutToQuit.connect(lambda: jobs.wait_for_all())

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
