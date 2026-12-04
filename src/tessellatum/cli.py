"""The command line, ``tessellatum-cli``: paint-by-numbers pages made and written as files without the window.

    tessellatum-cli convert cat.jpg dog.png --preset Beginner,Medium
    tessellatum-cli settings --preset Hard --set num_colors=30 > hard.json
    tessellatum-cli settings --list

It is built on the Python API (``tessellatum.api``), imported only once the command line is read, so ``--help``,
``--version`` and a mistyped argument answer at once. Human messages go to stderr; what a script reads goes to
stdout (a settings file, ``--json``), as UTF-8 bytes whatever the console's code page. It never asks a question.

Exit codes: 0 done; 1 something failed (the rest still done); 2 the command line or a settings file is wrong, found
before any work; 130 stopped by Ctrl-C. ``main`` returns the code rather than exiting, so tests run it in process.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tessellatum import __version__

PROG = "tessellatum-cli"
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
COMMANDS = ("settings",)
HELP_WIDTH = 100  # the help's width, whatever the terminal's: the same text everywhere (and in the tests)


class UsageError(Exception):
    """A command line, or a settings file, that is wrong: said on stderr, exit 2."""


def is_command(argv: list[str]) -> bool:
    """Whether ``argv`` (the arguments, without the program) asks the command line rather than the window: a
    command, or the program's help or version."""
    return bool(argv) and argv[0] in (*COMMANDS, "-h", "--help", "--version")


# -- The parser ------------------------------------------------------------------------------------------------------
def _formatter(prog):
    return argparse.HelpFormatter(prog, width=HELP_WIDTH, max_help_position=30)


def _setting(text: str) -> tuple[str, str]:
    name, sep, value = text.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError(f"{text!r}: give NAME=VALUE, e.g. num_colors=20")
    return name.strip(), value.strip()


def _add_settings_arguments(parser: argparse.ArgumentParser, levels: bool) -> None:
    group = parser.add_argument_group("settings (each over the one before)")
    group.add_argument("-s", "--settings", metavar="FILE", type=Path,
                       help="a settings file (tessellatum-cli settings writes one), or a project, whose settings are "
                            "taken")
    group.add_argument("-p", "--preset", metavar="NAME[,NAME...]" if levels else "NAME",
                       help="a difficulty preset: Beginner, Easy, Medium, Hard, Realistic, or one of your own"
                            + ("; several, or all, make several levels of each picture" if levels else ""))
    group.add_argument("--paper", metavar="PAPER",
                       help='a paper by name (A4, Letter, "40 x 50 cm canvas") or a size: 210x297mm, 8.5x11in')
    group.add_argument("--set", metavar="NAME=VALUE", type=_setting, action="append", default=[], dest="values",
                       help="any setting by name (tessellatum-cli settings --list), repeatable")


def parser() -> argparse.ArgumentParser:
    """The command line's parser: the program and its commands."""
    main = argparse.ArgumentParser(
        prog=PROG, formatter_class=_formatter,
        description="Make paint-by-numbers pages of pictures and write them as files, as the Tessellatum app's "
                    "Export does.",
        epilog="Run tessellatum-cli COMMAND --help for a command's arguments.",
    )
    main.add_argument("--version", action="version", version=f"{PROG} {__version__}")
    commands = main.add_subparsers(dest="command", metavar="COMMAND", title="commands")
    commands.required = True

    settings = commands.add_parser(
        "settings", formatter_class=_formatter,
        help="print the settings the arguments make, as a settings file; or list every setting and preset",
        description="Print the settings these arguments make, layered as convert layers them, as a settings file "
                    "(JSON) to keep, edit and pass back with --settings. With --list, every setting, choice, paper "
                    "and preset instead.",
    )
    _add_settings_arguments(settings, levels=False)
    shown = settings.add_argument_group("listing")
    shown.add_argument("--list", action="store_true", help="list every setting, choice, paper and preset")
    shown.add_argument("--json", action="store_true", help="with --list: as one JSON document")
    for each in (main, settings):
        if sys.version_info >= (3, 14):
            each.suggest_on_error = True
    return main


# -- Running ---------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Run the command line ``argv`` (the arguments, without the program; ``sys.argv[1:]`` if None); the exit code."""
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        args = parser().parse_args(argv)
    except SystemExit as stop:  # --help, --version, or a usage error, said by argparse
        return EXIT_OK if stop.code in (None, 0) else EXIT_USAGE
    try:
        if args.command == "settings":
            return _settings_command(args)
    except UsageError as error:
        _error(str(error))
        return EXIT_USAGE
    except KeyboardInterrupt:
        _error("stopped")
        return EXIT_INTERRUPTED
    raise AssertionError(args.command)


def _error(message: str) -> None:
    print(f"{PROG}: error: {message}", file=sys.stderr, flush=True)


def _write_out(text: str) -> None:
    """``text`` on stdout as UTF-8 bytes, whatever the console's code page (a name in any script survives a pipe)."""
    stream = getattr(sys.stdout, "buffer", None)
    if stream is None:
        sys.stdout.write(text)
    else:
        sys.stdout.flush()
        stream.write(text.encode("utf-8"))
        stream.flush()


def presets_file() -> Path | None:
    """Where the app keeps the user's own presets (``app.presets``), or None if it can't be found (no PySide6): the
    app's preferences folder, found with QtCore alone."""
    try:
        from PySide6.QtCore import QCoreApplication, QStandardPaths
    except ImportError:
        return None
    from tessellatum.app.presets import FILE_NAME

    names = QCoreApplication.applicationName(), QCoreApplication.organizationName()
    QCoreApplication.setApplicationName("Tessellatum")  # as the app sets them (``main``), for its folder
    QCoreApplication.setOrganizationName("Tessellatum")
    try:
        folder = QStandardPaths.writableLocation(QStandardPaths.AppConfigLocation)
    finally:  # put back: a process that runs the command line in itself (a test) keeps its own
        QCoreApplication.setApplicationName(names[0])
        QCoreApplication.setOrganizationName(names[1])
    return Path(folder) / FILE_NAME if folder else None


def _needs_presets_file(names: list[str]) -> bool:
    from tessellatum import api

    built_in = {name.casefold() for name in (*api.PRESETS, "custom")}
    return any(name.strip().casefold() not in built_in for name in names)


def preset_names(text: str | None) -> list[str]:
    """The presets ``--preset`` names: one, a comma list, or all (the built-in ones)."""
    if text is None:
        return []
    from tessellatum import api

    if text.strip().casefold() == "all":
        return list(api.PRESETS)
    names = [name.strip() for name in text.split(",")]
    if not all(names):
        raise UsageError(f"--preset {text!r}: a name between each comma")
    return names


def layered(args, preset: str | None):
    """The settings ``args`` make with ``preset``: the defaults, or ``--settings``'s; the preset; the paper; each
    ``--set``. Raises ``UsageError``."""
    from tessellatum import api

    try:
        base = api.read_settings(args.settings) if args.settings is not None else None
        values = dict(args.values)
        if len(values) != len(args.values):
            raise UsageError("a setting is --set twice")
        file = presets_file() if preset is not None and _needs_presets_file([preset]) else None
        return api.settings(preset, base=base, paper=args.paper, presets_file=file, **values)
    except api.SettingsError as error:
        raise UsageError(str(error)) from None


def _settings_command(args) -> int:
    from tessellatum import api

    if args.json and not args.list:
        raise UsageError("--json goes with --list")
    if args.list:
        _write_out(_listing(args.json))
        return EXIT_OK
    names = preset_names(args.preset)
    if len(names) > 1:
        raise UsageError("settings takes one preset (convert takes several)")
    _write_out(api.settings_text(layered(args, names[0] if names else None)))
    return EXIT_OK


def _listing(as_json: bool) -> str:
    from tessellatum import api
    from tessellatum.app.presets import PresetStore

    file = presets_file()
    own = PresetStore(file).names() if file is not None else []
    infos = api.setting_names()
    if as_json:
        document = {
            "presets": list(api.PRESETS), "own_presets": own, "papers": list(api.PAPERS),
            "settings": [
                {k: v for k, v in vars(info).items() if v not in ((), None, "") or k in ("name", "kind")}
                for info in infos
            ],
        }
        return json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n"
    lines = ["Presets: " + ", ".join(api.PRESETS) + (f"; your own: {', '.join(own)}" if own else ""),
             "Papers: " + ", ".join(api.PAPERS) + ", or a size: 210x297mm, 21x29.7cm, 8.5x11in", ""]
    numbers = [i for i in infos if i.kind == "number"]
    width = max(len(i.name) for i in infos)
    lines.append("Numbers (--set NAME=VALUE; * set by the presets):")
    for info in numbers:
        span = f"{info.minimum:g} to {info.maximum:g}" + (f" {info.unit}" if info.unit else "")
        mark = "*" if info.preset_owned else " "
        lines.append(f"  {info.name:<{width}} {mark} {span}, default {info.default:g}: {info.label}")
    lines += ["", "Choices:"]
    for info in infos:
        if info.kind == "choice":
            lines.append(f"  {info.name:<{width}}   {' | '.join(info.options)}: {info.label}")
        elif info.kind == "switch":
            lines.append(f"  {info.name:<{width}}   on | off: {info.label}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
