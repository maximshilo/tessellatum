"""The command line, ``tessellatum-cli``: paint-by-numbers pages made and written as files without the window.

    tessellatum-cli convert cat.jpg dog.png --preset Beginner,Medium
    tessellatum-cli settings --preset Hard --set num_colors=30 > hard.json
    tessellatum-cli settings --list
    tessellatum-cli models download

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
COMMANDS = ("convert", "settings", "models")
FORMATS = ("pdf", "png", "svg", "palette", "project")
VARIANTS = ("page", "completed", "tinted", "lines", "values")
PALETTE_FORMATS = ("gpl", "ase", "swatches")
TILE_SHEETS = ("a4", "letter", "a3", "tabloid")  # ``core.tiling.TILE_SHEETS``, by name, any case
MAX_OVERLAP = 50.0  # mm (``core.tiling.MAX_OVERLAP_MM``)
TURNS = (90, 180, 270)
MAX_ANGLE = 45.0  # the straightening's most, either way (``core.framing.MAX_ANGLE``, not imported: it loads NumPy)
PICTURES = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".gif")  # what Open takes, by extension
PROJECT = ".tessellatum"
JSON_SCHEMA = 1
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


def _listed(allowed: tuple[str, ...]):
    """An argument's type: a comma list of ``allowed`` names, each once, in the order given."""
    def parse(text: str) -> list[str]:
        names = [name.strip().casefold() for name in text.split(",")]
        wrong = [name for name in names if name not in allowed]
        if wrong or not names:
            raise argparse.ArgumentTypeError(f"{text!r}: give one or more of {', '.join(allowed)}, by commas")
        return list(dict.fromkeys(names))
    return parse


def _crop(text: str) -> tuple[float, float, float, float]:
    try:
        left, top, right, bottom = (float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: give LEFT,TOP,RIGHT,BOTTOM, shares from 0 to 1") from None
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise argparse.ArgumentTypeError(f"{text!r}: shares from 0 to 1, left before right and top before bottom")
    return left, top, right, bottom


def _angle(text: str) -> float:
    try:
        angle = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a number of degrees") from None
    if not -MAX_ANGLE <= angle <= MAX_ANGLE:
        raise argparse.ArgumentTypeError(f"{text}: from -{MAX_ANGLE:g} to {MAX_ANGLE:g} degrees")
    return angle


def _positive(kind):
    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} isn't a number") from None
        if value <= 0:
            raise argparse.ArgumentTypeError(f"{text}: more than 0")
        return value
    return parse


def _overlap(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} isn't a number") from None
    if not 0 <= value <= MAX_OVERLAP:
        raise argparse.ArgumentTypeError(f"{text}: 0 to {MAX_OVERLAP:g} mm")
    return value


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

    convert = commands.add_parser(
        "convert", formatter_class=_formatter,
        help="make paint-by-numbers pages of pictures or projects and write them as files",
        description="Make a paint-by-numbers page of each picture or project and write it as files, as the app's "
                    "Export does. Each file goes beside its input unless -o says where; a file that exists is "
                    "skipped unless --overwrite. Exit 0 when every file is written or skipped, 1 when any failed "
                    "(the rest are still written), 2 when the command line or a settings file is wrong.",
    )
    convert.add_argument("inputs", metavar="INPUT", nargs="+",
                         help="a picture, a project (.tessellatum), a folder of them, or a pattern such as *.jpg")
    convert.add_argument("-r", "--recursive", action="store_true", help="folders include their subfolders")
    out = convert.add_argument_group("output")
    out.add_argument("-o", "--output", metavar="PATH", type=Path,
                     help="a folder to write into (made if missing), or a file name when one file is written; by "
                          "default beside each input")
    out.add_argument("-f", "--format", metavar="LIST", type=_listed(FORMATS), default=["pdf"],
                     help="pdf, png, svg, palette, project, by commas (default: pdf)")
    out.add_argument("--variant", metavar="LIST", type=_listed(VARIANTS), default=["page"],
                     help="page, completed (painted in), tinted (the painting guide), lines (without numbers), values "
                          "(painted in grays), by commas, for PDFs, PNGs and SVGs (default: page)")
    size = out.add_mutually_exclusive_group()
    size.add_argument("--dpi", type=_positive(float), default=600.0, help="a PNG's resolution (default: 600)")
    size.add_argument("--pixels", metavar="N", type=_positive(int), help="instead: a PNG's long edge in pixels")
    out.add_argument("--tile", metavar="SHEET", nargs="?", const="auto", type=str.lower,
                     choices=(*TILE_SHEETS, "auto"),
                     help="print a PDF's page over sheets of a4, letter, a3 or tabloid that overlap, to tape together, "
                          "after a map of how they join; alone, letter for a paper sized in inches, else a4")
    out.add_argument("--overlap", metavar="MM", type=_overlap, default=10.0,
                     help="how much of the page neighboring tiled sheets both print, in mm (default: 10)")
    out.add_argument("--palette-format", choices=PALETTE_FORMATS, default="gpl",
                     help="gpl (GIMP, Krita, Inkscape), ase (Adobe), swatches (Procreate) (default: gpl)")
    out.add_argument("--overwrite", action="store_true", help="replace files that exist")
    out.add_argument("-n", "--dry-run", action="store_true", help="say what would be written, and write nothing")
    _add_settings_arguments(convert, levels=True)
    frame = convert.add_argument_group("framing (after the camera's turn; replaces a project's framing)")
    frame.add_argument("--mirror", action="store_true", help="flip left to right")
    frame.add_argument("--turn", type=int, choices=TURNS, metavar="DEGREES", help="90, 180 or 270, clockwise")
    frame.add_argument("--straighten", metavar="DEGREES", type=_angle,
                       help=f"turn by up to {MAX_ANGLE:g} degrees, counterclockwise for more")
    frame.add_argument("--crop", metavar="L,T,R,B", type=_crop,
                       help="keep this part, as shares (0 to 1) of the picture turned: 0.1,0,0.9,1")
    frame.add_argument("--no-exif", action="store_true", help="ignore the camera's orientation tag")
    told = convert.add_argument_group("reporting")
    told.add_argument("--json", action="store_true",
                      help="a JSON line on stdout for each file (and each input that failed); errors alone on stderr")
    loud = told.add_mutually_exclusive_group()
    loud.add_argument("-q", "--quiet", action="store_true", help="only errors on stderr")
    loud.add_argument("-v", "--verbose", action="store_true", help="also say each page as it is made")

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

    models = commands.add_parser(
        "models", formatter_class=_formatter,
        help="list the models the app downloads rather than ships in its source, or download them",
        description="List the models Tessellatum downloads rather than keeps in its source, and whether each is here; "
                    "or download them, once, into the app's data folder (or --to FOLDER). The app's own builds "
                    "already include them. Each download is checked against its published SHA-256.",
    )
    models.add_argument("action", nargs="?", choices=("list", "download"), default="list",
                        help="list (default) or download")
    models.add_argument("--to", metavar="FOLDER", type=Path,
                        help="download into this folder instead of the app's data folder")
    models.add_argument("-q", "--quiet", action="store_true", help="only errors on stderr")
    for each in (main, convert, settings, models):
        if sys.version_info >= (3, 14):
            each.suggest_on_error = True
    return main


# -- Running ---------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """Run the command line ``argv`` (the arguments, without the program; ``sys.argv[1:]`` if None); the exit code."""
    argv = sys.argv[1:] if argv is None else list(argv)
    try:  # a name the console's code page lacks is shown as "?", not a crash (data goes to stdout as UTF-8)
        sys.stderr.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    try:
        args = parser().parse_args(argv)
    except SystemExit as stop:  # --help, --version, or a usage error, said by argparse
        return EXIT_OK if stop.code in (None, 0) else EXIT_USAGE
    from tessellatum.core import models

    if models.user_folder() is None:  # where the app keeps the models it downloads, for convert and models alike
        from tessellatum.app.datadir import models_folder

        models.set_user_folder(models_folder())
    try:
        if args.command == "models":
            return _models_command(args)
        if args.command == "settings":
            return _settings_command(args)
        if args.command == "convert":
            from tessellatum import convert  # imported here: convert imports this module's names

            return convert.run(args)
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
    from tessellatum.app.datadir import app_folder
    from tessellatum.app.presets import FILE_NAME

    folder = app_folder("AppConfigLocation")
    return folder / FILE_NAME if folder is not None else None


def _models_command(args: argparse.Namespace) -> int:
    """``models``: each downloadable model and whether it is here; or download those that aren't."""
    from tessellatum.core import models

    found = models.manifest()
    if args.action == "list":
        for entry in found.values():
            where = models.locate(entry.key)
            state = f"here ({where})" if where is not None else "not here: tessellatum-cli models download"
            _write_out(f"{entry.key}: {entry.file}, {entry.size_mb} MB, for {entry.used_by}; {state}\n")
        return EXIT_OK
    failed = False
    for entry in found.values():
        if args.to is None and models.available(entry.key):
            if not args.quiet:
                print(f"{entry.key}: already here ({models.locate(entry.key)})", file=sys.stderr, flush=True)
            continue
        shown = [-1]

        def progress(done: int, total: int, shown=shown, entry=entry) -> None:
            tenth = done * 10 // max(total, 1)
            if not args.quiet and tenth != shown[0]:
                shown[0] = tenth
                print(f"{entry.key}: {tenth * 10}% of {entry.size_mb} MB", file=sys.stderr, flush=True)

        try:
            path = models.download(entry.key, progress, folder=args.to)
        except models.DownloadError as error:
            _error(f"{entry.key}: {error.message}")
            failed = True
            continue
        if not args.quiet:
            print(f"{entry.key}: downloaded to {path}", file=sys.stderr, flush=True)
    return EXIT_FAILED if failed else EXIT_OK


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


def layered(args, preset: str | None, base=None):
    """The settings ``args`` make with ``preset``: over ``base`` if given (a project's own), else the defaults or
    ``--settings``'s; the preset; the paper; each ``--set``. Raises ``UsageError``."""
    from tessellatum import api

    try:
        if base is None and args.settings is not None:
            base = api.read_settings(args.settings)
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
