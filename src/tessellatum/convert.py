"""``tessellatum-cli convert``: pages made of pictures and projects, written as files (see ``cli`` for the command
line, ``api`` for what it calls).

A run goes in two passes. First everything that can be wrong with the command line is found before any page is made:
the inputs (files, projects, folders, patterns, expanded here on every system, since Windows' shells leave ``*.jpg``
as it is), each level's settings, and every output's name, with two inputs that would write one file refused. Then
each input is opened, framed and made once per level, and its files written, each whole or not at all
(``app.exporting``); a failure is reported and the run goes on to the next. A file that exists is skipped unless
``--overwrite``, so a run made again makes only what is missing.

Each file is reported as it is done: a line on stderr, and with ``--json`` a JSON line on stdout (``record``).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from tessellatum import api
from tessellatum.app.exporting import dpi_for_pixels
from tessellatum.cli import (
    EXIT_FAILED, EXIT_INTERRUPTED, EXIT_OK, JSON_SCHEMA, PALETTE_FORMATS, PICTURES, PROJECT, UsageError, _write_out,
    layered, preset_names,
)
from tessellatum.core import page_facts, swatches
from tessellatum.core.framing import IDENTITY, Framing

EXTENSIONS = {"pdf": ".pdf", "png": ".png", "svg": ".svg", "project": PROJECT}
VARIANT_FORMATS = ("pdf", "png", "svg")  # the formats a variant other than the page is written in
_WILDCARDS = set("*?[")


@dataclass
class Input:
    """A picture or project to make pages of: its ``path``, and the folder it was found in (``found_in``), whose
    subfolders an ``--output`` folder repeats; or why it can't be (``error``, a code and a message)."""

    path: Path
    found_in: Path | None = None
    error: tuple[str, str] | None = None
    outputs: list = field(default_factory=list)


@dataclass
class Output:
    path: Path
    format: str
    variant: str
    level: str | None


# -- Inputs ----------------------------------------------------------------------------------------------------------
def _takes(path: Path) -> bool:
    return path.suffix.lower() in (*PICTURES, PROJECT) and not path.name.startswith(".")


def _in_folder(folder: Path, recursive: bool) -> list[Path]:
    found = []
    for root, folders, files in os.walk(folder):
        folders[:] = sorted(f for f in folders if not f.startswith("."))
        found += [Path(root) / name for name in files if _takes(Path(name))]
        if not recursive:
            break
    return found


def find_inputs(arguments: list[str], recursive: bool) -> list[Input]:
    """The inputs ``arguments`` name, each once, sorted; an argument naming nothing is an input in error."""
    found: list[Input] = []
    for argument in arguments:
        path = Path(argument)
        if path.is_dir():
            found += [Input(p, found_in=path) for p in _in_folder(path, recursive)]
        elif path.is_file():
            found.append(Input(path))
        elif _WILDCARDS & set(argument):
            matches = sorted(glob.glob(argument, recursive=True))
            files = [Path(m) for m in matches if Path(m).is_file() and _takes(Path(m))]
            if files:
                found += [Input(f) for f in files]
            else:
                found.append(Input(path, error=("not-found", f"{argument}: no picture or project matches it")))
        else:
            found.append(Input(path, error=("not-found", f"{argument} doesn't exist")))
    unique: dict = {}
    for each in found:
        key = os.path.normcase(os.path.abspath(each.path))
        unique.setdefault(key, each)
    return sorted(unique.values(), key=lambda each: os.path.normcase(str(each.path)))


# -- Outputs ---------------------------------------------------------------------------------------------------------
def _extension(fmt: str, palette_format: str) -> str:
    return "." + palette_format if fmt == "palette" else EXTENSIONS[fmt]


def _wanted(args, levels: list[str | None]) -> list[tuple[str, str, str | None]]:
    """The (format, variant, level) of each file an input gets."""
    wanted = []
    for level in levels:
        for fmt in args.format:
            for variant in (args.variant if fmt in VARIANT_FORMATS else ["page"]):
                wanted.append((fmt, variant, level))
    return wanted


def single_file(output: Path | None) -> bool:
    """Whether ``--output`` names a file rather than a folder: a file's extension, and no folder there."""
    if output is None or output.is_dir():
        return False
    return output.suffix.lower() in (".pdf", ".png", ".svg", PROJECT, *("." + f for f in PALETTE_FORMATS))


def plan(inputs: list[Input], args, levels: list[str | None]) -> None:
    """Name every input's outputs (``Input.outputs``). Raises ``UsageError`` for a file ``--output`` that isn't the
    run's one file; two inputs naming one file make the later one's an error."""
    wanted = _wanted(args, levels)
    good = [each for each in inputs if each.error is None]
    if single_file(args.output):
        if len(good) != 1 or len(wanted) != 1:
            raise UsageError(f"-o {args.output} is a file, but the run writes {len(good) * len(wanted)} files: give "
                             f"a folder")
        fmt, variant, level = wanted[0]
        if args.output.suffix.lower() != _extension(fmt, args.palette_format):
            raise UsageError(f"-o {args.output}: a {fmt} file ends in {_extension(fmt, args.palette_format)}")
        good[0].outputs.append(Output(args.output, fmt, variant, level))
        return
    several = len(levels) > 1
    taken: dict[str, Input] = {}
    for each in good:
        folder = each.path.parent
        if args.output is not None:
            folder = args.output
            if each.found_in is not None and args.recursive:
                folder = args.output / each.path.parent.relative_to(each.found_in)
        for fmt, variant, level in wanted:
            name = each.path.stem + (f"-{level}" if several else "") + ("" if variant == "page" else f"-{variant}")
            path = folder / (name + _extension(fmt, args.palette_format))
            key = os.path.normcase(os.path.abspath(path))
            if key in taken and taken[key] is not each:
                each.error = ("same-output", f"{path} is written for {taken[key].path} already: give the inputs "
                                             f"different names, or other folders")
                each.outputs.clear()
                break
            taken[key] = each
            each.outputs.append(Output(path, fmt, variant, level))


# -- Framing ---------------------------------------------------------------------------------------------------------
def framing_for(args, picture: api.Picture, kept: Framing | None) -> Framing:
    """The framing a picture is made with: a project's own (``kept``) unless a framing flag is given; else the
    camera's turn (unless ``--no-exif``), then the flags, as the Frame dialog applies them to what it shows."""
    flags = args.mirror or args.turn or args.straighten or args.crop
    if kept is not None and not flags:
        return kept
    start = IDENTITY if args.no_exif else picture.upright
    mirrored, turns = start.mirrored, start.quarter_turns
    if args.mirror:  # the picture as seen, flipped: the turns go the other way (``core.framing``'s order)
        mirrored, turns = not mirrored, (-turns) % 4
    turns = (turns + (args.turn or 0) // 90) % 4
    return Framing(size=picture.size, mirrored=mirrored, quarter_turns=turns, angle=float(args.straighten or 0.0),
                   crop=args.crop or (0.0, 0.0, 1.0, 1.0))


# -- Reporting -------------------------------------------------------------------------------------------------------
class Report:
    """What a run says: a line on stderr per file (unless quiet, or with ``--json`` but for errors), and with
    ``--json`` a JSON line on stdout; and the counts for the closing line and the exit code."""

    def __init__(self, args, inputs: int):
        self.args = args
        self.inputs = inputs
        self.counted = {"written": 0, "skipped": 0, "failed": 0, "planned": 0}
        self.counter = sys.stderr.isatty() and not args.quiet and inputs > 1

    def say(self, text: str, error: bool = False) -> None:
        quiet = self.args.quiet or (self.args.json and not self.args.verbose)
        if error or not quiet:
            print(text, file=sys.stderr, flush=True)

    def step(self, index: int, each: Input) -> None:
        if self.args.verbose or self.counter:
            self.say(f"[{index}/{self.inputs}] {each.path}")

    def record(self, status: str, each: Input, output: Output | None = None, page: api.Page | None = None,
               error: tuple[str, str] | None = None, outputs: list[Path] | None = None) -> None:
        self.counted[status] += 1
        shown = output.path if output is not None else each.path
        if status == "failed":
            self.say(f"{shown}: error: {error[1]}", error=True)
        elif status == "skipped":
            self.say(f"{shown}: skipped, it exists (--overwrite replaces it)")
        elif status == "planned":
            self.say(f"{shown}: would be written")
        else:
            self.say(f"{shown}: {_facts_line(page)}")
            for warning in _warnings(page, output, self.args):
                self.say(f"  warning: {warning.message}")
        if not self.args.json:
            return
        data = {
            "schema": JSON_SCHEMA, "status": status, "input": _absolute(each.path),
            "output": _absolute(output.path) if output is not None else None,
        }
        if output is not None:
            data.update({"format": output.format, "variant": output.variant, "level": output.level})
        if outputs is not None and len(outputs) > 1:
            data["outputs"] = [_absolute(p) for p in outputs]
        if page is not None:
            data.update({
                "preset": page.settings.preset, "paper": page.paper, "size_mm": list(page.size_mm),
                "regions": page.regions, "colors": page.colors,
                "difficulty": {"score": page.difficulty, "parts": list(page.hard_parts)}, "hours": list(page.hours),
                "warnings": [{"code": w.code, "message": w.message, "values": dict(w.values)}
                             for w in _warnings(page, output, self.args)],
            })
        data["error"] = None if error is None else {"code": error[0], "message": error[1]}
        _write_out(json.dumps(data, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self.inputs <= 1:
            return
        c = self.counted
        if self.args.dry_run:
            parts = [f"{c['planned']} files would be written"]
        else:
            parts = [f"{c['written']} files written"]
        parts += [f"{c[k]} {k}" for k in ("skipped", "failed") if c[k]]
        self.say(f"{self.inputs} inputs: {', '.join(parts)}")


def _absolute(path: Path) -> str:
    return Path(os.path.abspath(path)).as_posix()


def _facts_line(page: api.Page) -> str:
    hours = page_facts.hours_text(page.facts().hours)
    return (f"{page.paper}, {page.regions} regions, {page.colors} colors, difficulty {page.difficulty} of 10, "
            f"{hours}")


def _warnings(page: api.Page, output: Output, args):
    if page is None or output is None or output.format == "project":
        return ()
    if output.format == "png":
        dpi = args.dpi if args.pixels is None else dpi_for_pixels(page._page, args.pixels)
        return page.warnings("png", dpi)
    if output.format == "pdf":
        return page.warnings("pdf", tile=_tile(args))
    return page.warnings(output.format, palette_format=args.palette_format)


def _tile(args) -> str | bool | None:
    """The sheet ``--tile`` asks for, as ``api.save_pdf`` takes it."""
    return True if args.tile == "auto" else args.tile


# -- The run ---------------------------------------------------------------------------------------------------------
def _exists(output: Output, colors: int | None) -> bool:
    if output.format == "palette" and colors is not None:
        return any(p.exists() for p in swatches.palette_files(output.path, colors))
    return output.path.exists()


def _write(output: Output, picture: api.Picture, settings, page: api.Page, args) -> list[Path]:
    output.path.parent.mkdir(parents=True, exist_ok=True)
    if output.format == "pdf":
        return [api.save_pdf(page, output.path, variant=output.variant, tile=_tile(args), overlap_mm=args.overlap)]
    if output.format == "svg":
        return [api.save_svg(page, output.path, variant=output.variant)]
    if output.format == "png":
        return [api.save_png(page, output.path, dpi=args.dpi, pixels=args.pixels, variant=output.variant)]
    if output.format == "palette":
        return api.save_palette(page, output.path)
    return [api.save_project(picture, settings, output.path)]


def _open(each: Input):
    if each.path.suffix.lower() == PROJECT:
        picture, kept = api.open_project(each.path)
        return picture, kept
    return api.open_picture(each.path), None


def _level_settings(args, levels, base=None) -> dict:
    """Each level's settings over the run's base (``--settings``, the defaults), or over ``base`` (a project's own).
    Raises ``UsageError``."""
    return {level: layered(args, level, base) for level in levels}


def run(args) -> int:
    """Run ``convert`` with the parsed ``args`` (see ``cli.parser``); the exit code."""
    names = preset_names(args.preset)
    levels: list[str | None] = names or [None]
    if len(set(n.casefold() for n in names)) != len(names):
        raise UsageError(f"--preset {args.preset!r} names a preset twice")
    run_settings = _level_settings(args, levels)  # checked now: a wrong setting is found before any page
    inputs = find_inputs(args.inputs, args.recursive)
    named_levels = [_kept_name(level, run_settings[level]) for level in levels]
    plan(inputs, args, named_levels)
    by_name = dict(zip(named_levels, levels))
    report = Report(args, len(inputs))
    try:
        for index, each in enumerate(inputs, 1):
            report.step(index, each)
            _convert_one(each, args, levels, by_name, run_settings, report)
    except KeyboardInterrupt:
        report.say(f"stopped: {report.counted['written']} files written", error=True)
        return EXIT_INTERRUPTED
    report.close()
    return EXIT_FAILED if report.counted["failed"] else EXIT_OK


def _kept_name(level: str | None, settings) -> str | None:
    """The name a level's files carry: the preset as kept ("beginner" given, "Beginner" written), a user's own
    included; a preset made Custom by ``--set`` keeps its name."""
    if level is None:
        return None
    for preset in api.PRESETS:
        if preset.casefold() == level.strip().casefold():
            return preset
    return settings.preset if settings.preset.casefold() == level.strip().casefold() else level.strip()


def _convert_one(each: Input, args, levels, by_name, run_settings, report: Report) -> None:
    if each.error is not None:
        report.record("failed", each, error=each.error)
        return
    if args.dry_run:
        for output in each.outputs:
            if not args.overwrite and output.path.exists():
                report.record("skipped", each, output, error=("exists", "it exists (--overwrite replaces it)"))
            else:
                report.record("planned", each, output)
        return
    try:
        picture, kept = _open(each)
    except api.TessellatumError as error:
        report.record("failed", each, error=(error.code, str(error)))
        return
    settings_by_level = run_settings
    if kept is not None:  # a project: its own settings are the base, its strokes and edits kept
        try:
            settings_by_level = _level_settings(args, levels, base=kept)
        except UsageError as error:
            report.record("failed", each, error=("bad-settings", str(error)))
            return
    try:
        framing = framing_for(args, picture, kept.framing if kept is not None else None)
    except ValueError as error:
        report.record("failed", each, error=("bad-settings", str(error)))
        return
    for name, level in by_name.items():
        outputs = [o for o in each.outputs if o.level == name]
        settings = api.framed(settings_by_level[level], framing)
        todo = [o for o in outputs if args.overwrite or not _exists(o, None)]
        for output in outputs:
            if output not in todo:
                report.record("skipped", each, output, error=("exists", "it exists (--overwrite replaces it)"))
        if not todo:
            continue
        if args.verbose:
            report.say(f"  making the page{' at ' + name if name else ''}…")
        try:
            page = api.make_page(picture, settings)
        except api.TessellatumError as error:
            for output in todo:
                report.record("failed", each, output, error=(error.code, str(error)))
            continue
        except MemoryError:
            for output in todo:
                report.record("failed", each, output, error=("too-large", "there wasn't enough memory to make the "
                                                                          "page: try a smaller paper or an easier "
                                                                          "difficulty"))
            continue
        for output in todo:
            if output.format == "palette" and not args.overwrite and _exists(output, page.colors):
                report.record("skipped", each, output, error=("exists", "it exists (--overwrite replaces it)"))
                continue
            try:
                written = _write(output, picture, settings, page, args)
            except api.TessellatumError as error:
                report.record("failed", each, output, page=page, error=(error.code, str(error)))
            except OSError as error:
                report.record("failed", each, output, page=page,
                              error=("cannot-write", f"can't be written ({error.strerror or error})"))
            except Exception as error:  # noqa: BLE001 - a bug: said, and the run goes on
                detail = "".join(traceback.format_exception(error)) if args.verbose else ""
                report.record("failed", each, output, page=page, error=(
                    "internal", f"{type(error).__name__}: {error} (this is a bug: please report it){detail}"))
            else:
                report.record("written", each, output, page=page, outputs=written)
        del page
