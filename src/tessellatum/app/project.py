"""Project files: a document saved whole, to be opened again on any computer.

A project (``.tessellatum``) is a zip archive holding:

- ``manifest.json``: the format and its version, the app's version, the settings by their registry names (the
  registry's names are its stable IDs), the paints listed, the picture's framing, the export's options, and the
  picture's file name, size and SHA-256;
- the picture's original bytes, as they were read (``source`` plus its suffix), so the project carries the picture
  itself, wherever it came from;
- ``thumbnail.png``: the picture, small, for the lists of recent work.

Pages are not stored: they are made again from the picture and the settings when the project is opened. Making a
page is deterministic on a platform, so with the same version there the page is the one that was saved; on another
platform the numeric libraries can make it differ slightly (the wiki's Quality and performance page).

**Saving** is atomic: the project is written to a temporary file in the same folder, read back and checked, and only
then put in the place of the file, so the file saved before stays whole until the new one is complete, and a save that
fails leaves it as it was.

**Reading** never trusts the file: the archive is read in memory, never extracted; its members' names are checked
(a path out of the archive is refused) and their sizes bounded, read up to the bound whatever the archive claims; the
manifest is validated field by field; the picture is checked against its hash and its size before it is decoded. A
file that fails any check raises ``ProjectError`` with what is wrong, and nothing of it is used.

**Versions:** ``FORMAT_VERSION`` is this app's. A project of an older version is migrated as it is read
(``_MIGRATIONS``); one of a newer version is refused with a message saying a newer Tessellatum made it. Settings the
project lacks take their defaults; settings it names that this version doesn't know are ignored.

Qt-free.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from tessellatum import __version__
from tessellatum.app.errors import TessellatumError
from tessellatum.app.snapshot import (
    DPI,
    FORMATS,
    PIXELS,
    DocumentSettings,
    ExportOptions,
    choice_fields,
    default_values,
)
from tessellatum.core import settings, swatches, tiling
from tessellatum.core.painting import Version
from tessellatum.core.edits import COLORED
from tessellatum.core.edits import KINDS as EDIT_KINDS
from tessellatum.core.edits import RegionEdit
from tessellatum.core.framing import IDENTITY, MAX_ANGLE, Framing
from tessellatum.core.strokes import KINDS as STROKE_KINDS
from tessellatum.core.strokes import DEFAULT_STRENGTH, MAX_RADIUS, MAX_STRENGTH, DetailStroke

SUFFIX = ".tessellatum"
FORMAT = "tessellatum-project"
FORMAT_VERSION = 9
MANIFEST = "manifest.json"
THUMBNAIL = "thumbnail.png"
SOURCE_STEM = "source"
THUMBNAIL_EDGE = 256  # px, the thumbnail's long edge

# Bounds on what is read, in bytes (and pixels for the picture): a file past them is refused rather than read.
MAX_MANIFEST = 1024 ** 2
MAX_SOURCE = 512 * 1024 ** 2
MAX_THUMBNAIL = 4 * 1024 ** 2
MAX_MEMBERS = 16
MAX_PIXELS = 200_000_000
MAX_FILE = MAX_MANIFEST + MAX_SOURCE + MAX_THUMBNAIL + 1024 ** 2  # its members, and the archive's own records
IMAGE_FORMATS = {
    "PNG",
    "JPEG",
    "BMP",
    "WEBP",
    "TIFF",
    "GIF",
}  # what Open Image reads (``gui.file_controller.image_filter``)

# The text choices and the switches (on or off) a project keeps, by the document's fields: the registry's, so that a
# new one is kept with nothing listed here (the paints and colors, lists, are kept apart).
_CHOICES = choice_fields(settings.ENUM)
# The most detail strokes a project holds, and points in all of them: far more than a painter paints, and bounded, so
# a file can't ask for unbounded work.
MAX_STROKES = 10_000
MAX_STROKE_POINTS = 1_000_000
# The most region edits a project holds, and points in all of them, likewise.
MAX_EDITS = 10_000
MAX_EDIT_POINTS = 1_000_000
_SWITCHES = choice_fields(settings.BOOL)


class ProjectError(TessellatumError):
    """A project that can't be read (or written), with what is wrong in words."""

    code = "bad-project"


@dataclass(frozen=True)
class Project:
    """What a project holds: the settings, and the picture as its original bytes and decoded (BGR)."""

    settings: DocumentSettings
    source_bytes: bytes
    source_name: str
    image: np.ndarray
    app_version: str = __version__
    format_version: int = FORMAT_VERSION


# -- The picture ---------------------------------------------------------------------------------------------------------
def decode_image(data: bytes, what: str = "the picture in it") -> np.ndarray:
    """``data``, a picture file's bytes, as a BGR array, exactly as Open Image reads a file (``load_image_bgr``), after
    checking that it is a picture Open Image takes, no larger than ``MAX_PIXELS`` nor its file than ``MAX_SOURCE``.
    Open Image checks a picture with it too, so that whatever opens can be saved in a project and recovered. ``what``
    names the picture in the error."""
    from tessellatum.core import pipeline

    if len(data) > MAX_SOURCE:
        raise ProjectError(f"{what} is a file of {len(data) / 1024 ** 2:,.0f} MB, larger than Tessellatum opens")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            kind, (width, height) = probe.format, probe.size
    except Exception as exc:  # noqa: BLE001 - whatever Pillow raises for bytes it can't read
        raise ProjectError(f"{what} can't be read ({exc})") from exc
    if kind not in IMAGE_FORMATS:
        raise ProjectError(f"{what} is a {kind or 'file of an unknown kind'}, not a picture Open Image takes")
    if width * height > MAX_PIXELS:
        raise ProjectError(f"{what} is {width:,} × {height:,} px, larger than Tessellatum opens")
    try:
        return pipeline.load_image_bgr(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise ProjectError(f"{what} can't be read ({exc})") from exc


def thumbnail_png(image_bgr: np.ndarray, edge: int = THUMBNAIL_EDGE) -> bytes:
    """A small PNG of the picture, its long edge ``edge``."""
    rgb = Image.fromarray(np.ascontiguousarray(image_bgr[:, :, ::-1]))
    rgb.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    rgb.save(out, "PNG", optimize=True)
    return out.getvalue()


# -- The manifest --------------------------------------------------------------------------------------------------------
def settings_to_json(snapshot: DocumentSettings) -> dict:
    """``snapshot`` as the manifest keeps it: every setting by its registry name."""
    options = snapshot.export
    return {
        "choices": {name: getattr(snapshot, name) for name in _CHOICES},
        "switches": {name: getattr(snapshot, name) for name in _SWITCHES},
        "values": {s.name: snapshot.values[s.name] for s in settings.SETTINGS},
        "paints": [{"name": name, "rgb": list(rgb)} for name, rgb in snapshot.paints],
        **({"look_colors": [{"name": name, "rgb": list(rgb)} for name, rgb in snapshot.look_colors]}
           if snapshot.look_colors else {}),
        **({"always_use": [{"name": name, "rgb": list(rgb)} for name, rgb in snapshot.always_use]}
           if snapshot.always_use else {}),
        "strokes": [
            {"kind": s.kind, "radius": s.radius, "points": [list(point) for point in s.points], "regions": s.regions,
             "smoothing": s.smoothing}
            for s in snapshot.strokes
        ],
        "edits": [
            {"kind": e.kind, "points": [list(point) for point in e.points],
             **({"rgb": list(e.rgb)} if e.rgb is not None else {})}
            for e in snapshot.edits
        ],
        **({} if snapshot.framing.is_identity else {"framing": framing_to_json(snapshot.framing)}),
        "export": {
            "version": options.version.value, "format": options.format, "palette_format": options.palette_format,
            "unit": options.unit, "dpi": options.dpi, "pixels": options.pixels,
            **({} if options.tile is None else {"tile": options.tile}), "overlap_mm": options.overlap_mm,
        },
    }


def framing_to_json(framing: Framing) -> dict:
    """``framing`` as the manifest keeps it."""
    return {
        "size": list(framing.size) if framing.size is not None else None, "mirrored": framing.mirrored,
        "quarter_turns": framing.quarter_turns, "angle": framing.angle, "crop": list(framing.crop),
    }


def _framing_from_json(data) -> Framing:
    """The framing a manifest keeps (see ``framing_to_json``), checked; the identity if it keeps none."""
    if data is None:
        return IDENTITY
    _expect(isinstance(data, dict), "its framing isn't a framing")
    size, mirrored, turns = data.get("size"), data.get("mirrored", False), data.get("quarter_turns", 0)
    angle, crop = data.get("angle", 0.0), data.get("crop", [0.0, 0.0, 1.0, 1.0])
    _expect(size is None or (isinstance(size, list) and len(size) == 2
                             and all(type(v) is int and 0 < v <= 1_000_000 for v in size)), "its framing has no size")
    _expect(isinstance(mirrored, bool), "its framing is mirrored or not")
    _expect(type(turns) is int and 0 <= turns <= 3, "its framing's turns are 0 to 3 quarter turns")
    _expect(_number(angle) and abs(angle) <= MAX_ANGLE, "its framing's angle is too large")
    _expect(isinstance(crop, list) and len(crop) == 4 and all(_number(v) for v in crop), "its framing has no crop")
    try:
        return Framing(None if size is None else tuple(size), mirrored, turns, angle, tuple(crop))
    except ValueError as exc:
        raise ProjectError(f"its framing is wrong: {exc}") from exc


def _expect(condition: bool, what: str) -> None:
    if not condition:
        raise ProjectError(what)


def settings_from_json(data) -> DocumentSettings:
    """The settings a manifest keeps (see ``settings_to_json``), every one checked; a setting missing takes its
    default, one this version doesn't know is ignored."""
    _expect(isinstance(data, dict), "its settings aren't a table of settings")
    defaults = DocumentSettings()
    choices = data.get("choices", {})
    switches = data.get("switches", {})
    _expect(isinstance(choices, dict) and isinstance(switches, dict), "its settings aren't a table of settings")
    fields = {}
    for name in _CHOICES:
        value = choices.get(name, getattr(defaults, name))
        _expect(isinstance(value, str) and 0 < len(value) <= 200, f"its setting {name!r} isn't a name")
        fields[name] = value
    for name in _SWITCHES:
        value = switches.get(name, getattr(defaults, name))
        _expect(isinstance(value, bool), f"its setting {name!r} isn't on or off")
        fields[name] = value
    values = dict(default_values())
    kept = data.get("values", {})
    _expect(isinstance(kept, dict), "its settings' values aren't a table")
    known = {s.name: s for s in settings.SETTINGS}
    for name, value in kept.items():
        setting = known.get(name)
        if setting is None:
            continue  # a setting of a newer version: ignored
        _expect(isinstance(value, (int, float)) and not isinstance(value, bool), f"{setting.label} isn't a number")
        reason = setting.check(value)
        _expect(reason is None, f"{setting.label}: {reason}")
        values[name] = value  # JSON keeps a number exactly as it was written
    paints = data.get("paints", [])
    _expect(isinstance(paints, list) and len(paints) <= 1000, "its paints aren't a list")
    listed = []
    for paint in paints:
        _expect(isinstance(paint, dict), "a paint in it isn't a paint")
        name, rgb = paint.get("name"), paint.get("rgb")
        _expect(isinstance(name, str) and 0 < len(name) <= 200, "a paint in it has no name")
        _expect(isinstance(rgb, list) and len(rgb) == 3
                and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in rgb),
                f"the paint {name!r} has no color")
        listed.append((name, tuple(rgb)))
    look_colors = data.get("look_colors", [])
    _expect(isinstance(look_colors, list) and len(look_colors) <= 8, "its look's colors aren't a list")
    picked = []
    for paint in look_colors:
        _expect(isinstance(paint, dict), "a color of its look isn't a color")
        name, rgb = paint.get("name"), paint.get("rgb")
        _expect(isinstance(name, str) and len(name) <= 200, "a color of its look has no name")  # a picked one: ""
        _expect(isinstance(rgb, list) and len(rgb) == 3
                and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in rgb),
                f"the look's color {name!r} has no color")
        picked.append((name, tuple(rgb)))
    always_use = data.get("always_use", [])
    _expect(isinstance(always_use, list) and len(always_use) <= settings.ALWAYS_USE_MOST,
            "the colors it always uses aren't a list")
    always = []
    for paint in always_use:
        _expect(isinstance(paint, dict), "a color it always uses isn't a color")
        name, rgb = paint.get("name"), paint.get("rgb")
        _expect(isinstance(name, str) and len(name) <= 200, "a color it always uses has no name")  # a picked one: ""
        _expect(isinstance(rgb, list) and len(rgb) == 3
                and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in rgb),
                f"the color {name!r} it always uses has no color")
        always.append((name, tuple(rgb)))
    strokes = _strokes_from_json(data.get("strokes", []))
    edits = _edits_from_json(data.get("edits", []))
    framing = _framing_from_json(data.get("framing"))
    export = data.get("export", {})
    _expect(isinstance(export, dict), "its export options aren't a table")
    base = ExportOptions()
    try:
        version = Version(export.get("version", base.version.value))
    except ValueError:
        raise ProjectError("its export's version isn't one there is") from None
    fmt = export.get("format", base.format)
    palette_format = export.get("palette_format", base.palette_format)
    unit = export.get("unit", base.unit)
    dpi = export.get("dpi", base.dpi)
    pixels = export.get("pixels", base.pixels)
    tile = export.get("tile", base.tile)
    overlap_mm = export.get("overlap_mm", base.overlap_mm)
    _expect(fmt in FORMATS, "its export's format isn't one there is")
    _expect(palette_format in swatches.FORMATS, "its palette format isn't one there is")
    _expect(unit in (DPI, PIXELS), "its export's unit isn't one there is")
    _expect(isinstance(dpi, int) and not isinstance(dpi, bool) and 1 <= dpi <= 10_000, "its export's dpi is wrong")
    _expect(pixels is None or (isinstance(pixels, int) and not isinstance(pixels, bool) and 1 <= pixels <= 1_000_000),
            "its export's size is wrong")
    _expect(tile is None or tile in tiling.TILE_SHEETS, "its export's sheet to tile onto isn't one there is")
    _expect(isinstance(overlap_mm, (int, float)) and not isinstance(overlap_mm, bool)
            and tiling.MIN_OVERLAP_MM <= overlap_mm <= tiling.MAX_OVERLAP_MM, "its export's overlap is wrong")
    try:
        return DocumentSettings(
            **fields, values=values, paints=tuple(listed), look_colors=tuple(picked), always_use=tuple(always),
            strokes=strokes, edits=edits,
            framing=framing,
            export=ExportOptions(version, fmt, palette_format, unit, dpi, pixels, tile, float(overlap_mm)),
        )
    except ValueError as exc:
        raise ProjectError(f"its settings are wrong: {exc}") from exc


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _strokes_from_json(strokes) -> tuple:
    """The detail strokes a manifest keeps, every one checked and bounded (``MAX_STROKES``, ``MAX_STROKE_POINTS``)."""
    _expect(isinstance(strokes, list) and len(strokes) <= MAX_STROKES, "its detail strokes aren't a list")
    kept, points_in_all = [], 0
    for stroke in strokes:
        _expect(isinstance(stroke, dict), "a detail stroke in it isn't a stroke")
        kind, radius, points = stroke.get("kind"), stroke.get("radius"), stroke.get("points")
        _expect(kind in STROKE_KINDS, "a detail stroke in it is of no kind there is")
        _expect(_number(radius) and 0 < radius <= MAX_RADIUS, "a detail stroke in it has no brush size")
        _expect(isinstance(points, list) and 0 < len(points), "a detail stroke in it has no points")
        points_in_all += len(points)
        _expect(points_in_all <= MAX_STROKE_POINTS, "its detail strokes have too many points")
        _expect(all(isinstance(p, list) and len(p) == 2 and all(_number(v) and 0 <= v <= 1 for v in p) for p in points),
                "a detail stroke in it has a point off the picture")
        # Strokes kept before they had strengths (2.0.13 to 2.0.17, never released) move each a step.
        strengths = [stroke.get(name, DEFAULT_STRENGTH) for name in ("regions", "smoothing")]
        _expect(all(type(s) is int and 0 <= s <= MAX_STRENGTH for s in strengths),
                "a detail stroke in it has a strength there isn't")
        kept.append(DetailStroke(kind, radius, tuple((p[0], p[1]) for p in points), *strengths))
    return tuple(kept)


def _edits_from_json(edits) -> tuple:
    """The region edits a manifest keeps, every one checked and bounded (``MAX_EDITS``, ``MAX_EDIT_POINTS``)."""
    _expect(isinstance(edits, list) and len(edits) <= MAX_EDITS, "its region edits aren't a list")
    kept, points_in_all = [], 0
    for edit in edits:
        _expect(isinstance(edit, dict), "a region edit in it isn't an edit")
        kind, points, rgb = edit.get("kind"), edit.get("points"), edit.get("rgb")
        _expect(kind in EDIT_KINDS, "a region edit in it is of no kind there is")
        _expect(isinstance(points, list) and 0 < len(points), "a region edit in it has no points")
        points_in_all += len(points)
        _expect(points_in_all <= MAX_EDIT_POINTS, "its region edits have too many points")
        _expect(all(isinstance(p, list) and len(p) == 2 and all(_number(v) and 0 <= v <= 1 for v in p) for p in points),
                "a region edit in it has a point off the picture")
        if kind in COLORED:
            _expect(isinstance(rgb, list) and len(rgb) == 3
                    and all(type(c) is int and 0 <= c <= 255 for c in rgb), f"a {kind} in it has no color")
            rgb = tuple(rgb)
        try:
            kept.append(RegionEdit(kind, tuple((p[0], p[1]) for p in points), rgb))
        except ValueError as exc:
            raise ProjectError(f"a region edit in it is wrong: {exc}") from exc
    return tuple(kept)


def manifest(snapshot: DocumentSettings, source_name: str, source_bytes: bytes, image: np.ndarray) -> dict:
    height, width = image.shape[:2]
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "app_version": __version__,
        "settings": settings_to_json(snapshot),
        "source": {
            "name": source_name, "member": _source_member(source_name), "size": len(source_bytes),
            "sha256": hashlib.sha256(source_bytes).hexdigest(), "width": width, "height": height,
        },
        "thumbnail": THUMBNAIL,
    }


def _source_member(source_name: str) -> str:
    suffix = PurePosixPath(source_name.replace("\\", "/")).suffix.lower()
    if not (suffix[1:].isalnum() and len(suffix) <= 6):
        suffix = ""
    return SOURCE_STEM + suffix


def _from_1(data: dict) -> dict:
    """Version 1 (2.0.0 to 2.0.3) to 2 (2.0.4, the custom and canvas sheets): nothing to change, since a version 1
    project names one of the papers it had and has no custom size, which takes its default. Version 2 says that an
    older Tessellatum, which can't make a page on a sheet it doesn't know, refuses the project rather than fail."""
    return {**data, "format_version": 2}


def _from_2(data: dict) -> dict:
    """Version 2 (2.0.4 to 2.0.11) to 3 (2.0.12, the Background choice; from 2.0.13 the detail strokes too, with no
    release between): nothing to change, since a version 2 project has no background choice, which takes its default,
    As is, and no strokes. Version 3 says that an older Tessellatum, which would leave them out and make another page,
    refuses the project instead."""
    return {**data, "format_version": 3}


def _from_3(data: dict) -> dict:
    """Version 3 (2.0.12 to 2.0.21) to 4 (2.0.23, the region edits): nothing to change, since a version 3 project has
    no edits. Version 4 says that an older Tessellatum, which would leave them out and make another page, refuses the
    project instead."""
    return {**data, "format_version": 4}


def _from_4(data: dict) -> dict:
    """Version 4 (2.0.23 to 2.0.44) to 5 (2.0.45, the picture's framing): nothing to change, since a version 4 project
    has no framing, which takes the identity: its picture as stored, even if a camera's EXIF tag says to turn it, as
    its strokes and edits were painted on it so. Version 5 says that an older Tessellatum, which would leave the
    framing out and make another page, refuses the project instead."""
    return {**data, "format_version": 5}


def _from_5(data: dict) -> dict:
    """Version 5 (2.0.45 to 2.0.69) to 6 (2.0.70, the look): nothing to change, since a version 5 project has no look,
    which takes its default, Colors. Version 6 says that an older Tessellatum, which would leave the look out and make
    the page in colors, refuses the project instead."""
    return {**data, "format_version": 6}


def _from_6(data: dict) -> dict:
    """Version 6 (2.0.70 to 2.0.79) to 7 (2.0.80: a legend color changed or merged on every region that has it;
    2.0.81: colors always used): nothing to change, since a version 6 project has neither. Version 7 says that an
    older Tessellatum, which knows neither, refuses the project as a newer one's instead of making another page."""
    return {**data, "format_version": 7}


def _from_7(data: dict) -> dict:
    """Version 7 (2.0.80 to 2.0.106) to 8 (the Edges choice, with its Straightness): nothing to change, since a version
    7 project has no Edges, which takes its default, Smooth. Version 8 says that an older Tessellatum, which would
    leave Straight out and make the page with smooth edges, refuses the project instead."""
    return {**data, "format_version": 8}


def _from_8(data: dict) -> dict:
    """Version 8 (2.0.107 to 2.0.113) to 9 (the Make choice, with its glass settings): nothing to change, since a version
    8 project has no Make, which takes its default, Paint by numbers. Version 9 says that an older Tessellatum, which
    would leave Make out and make the page to paint by numbers, refuses the project instead."""
    return {**data, "format_version": 9}


# Each older format version's manifest, made the next version's: version to its step.
_MIGRATIONS: dict[int, object] = {
    1: _from_1, 2: _from_2, 3: _from_3, 4: _from_4, 5: _from_5, 6: _from_6, 7: _from_7, 8: _from_8,
}


def _migrate(data: dict) -> dict:
    version = data.get("format_version")
    _expect(isinstance(version, int) and not isinstance(version, bool) and version >= 1,
            "it has no format version")
    if version > FORMAT_VERSION:
        made = data.get("app_version")
        by = f" (Tessellatum {made})" if isinstance(made, str) and len(made) < 40 else ""
        raise ProjectError(f"it was saved by a newer Tessellatum{by}, in project format {version}; this version reads "
                           f"format {FORMAT_VERSION} and older. Update Tessellatum to open it.")
    while version < FORMAT_VERSION:
        data = _MIGRATIONS[version](data)
        version = data["format_version"]
    return data


# -- Writing ---------------------------------------------------------------------------------------------------------
def project_bytes(snapshot: DocumentSettings, source_name: str, source_bytes: bytes, image: np.ndarray) -> bytes:
    """The project file's bytes."""
    info = manifest(snapshot, source_name, source_bytes, image)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(MANIFEST, json.dumps(info, indent=2, ensure_ascii=False), zipfile.ZIP_DEFLATED)
        archive.writestr(info["source"]["member"], source_bytes, zipfile.ZIP_STORED)  # already compressed, mostly
        archive.writestr(THUMBNAIL, thumbnail_png(image), zipfile.ZIP_STORED)
    return out.getvalue()


def save_project(path: Path, snapshot: DocumentSettings, source_name: str, source_bytes: bytes,
                 image: np.ndarray) -> None:
    """Write the project to ``path`` atomically (see the module's docstring): a file there is replaced only once the
    new one is written and reads back whole. Raises ``OSError`` if it can't be written, ``ProjectError`` if what was
    written doesn't read back."""
    path = Path(path)
    data = project_bytes(snapshot, source_name, source_bytes, image)
    handle, temp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        read_project(Path(temp))  # whole, and as it was meant
        os.replace(temp, path)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


# -- Reading ---------------------------------------------------------------------------------------------------------
def _safe_name(name: str) -> bool:
    """Whether ``name`` stays inside the archive: relative, no parent steps, no drive, no backslashes."""
    if not name or name.startswith(("/", "\\")) or "\\" in name or ":" in name or "\x00" in name:
        return False
    return ".." not in PurePosixPath(name).parts


def _read_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int, what: str) -> bytes:
    if info.file_size > limit:
        raise ProjectError(f"its {what} is {info.file_size:,} bytes, more than a project holds ({limit:,})")
    try:
        with archive.open(info) as member:
            data = member.read(limit + 1)
    except (zipfile.BadZipFile, EOFError, OSError, RuntimeError, zlib.error) as exc:
        raise ProjectError(f"its {what} is damaged ({exc})") from exc
    if len(data) > limit:
        raise ProjectError(f"its {what} is larger than a project holds ({limit:,} bytes)")
    return data


def read_project(path: Path) -> Project:
    """The project at ``path``, checked whole (see the module's docstring); raises ``ProjectError`` saying what is
    wrong with it, or ``OSError`` if it can't be read at all."""
    path = Path(path)
    _expect(path.stat().st_size <= MAX_FILE, "it is larger than a project can be")  # before it is read into memory
    data = path.read_bytes()
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ProjectError("it isn't a Tessellatum project (not a zip archive, or a damaged one)") from exc
    with archive:
        members = archive.infolist()
        _expect(len(members) <= MAX_MEMBERS, "it holds more files than a project does")
        by_name = {}
        for info in members:
            _expect(_safe_name(info.filename), f"it holds a file named {info.filename!r}, outside the project")
            by_name[info.filename] = info
        _expect(MANIFEST in by_name, "it isn't a Tessellatum project (no manifest)")
        try:
            raw = _read_member(archive, by_name[MANIFEST], MAX_MANIFEST, "manifest")
            info = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProjectError(f"its manifest is damaged ({exc})") from exc
        except (zipfile.BadZipFile, EOFError, OSError, RuntimeError) as exc:
            raise ProjectError(f"it is damaged ({exc})") from exc
        _expect(isinstance(info, dict) and info.get("format") == FORMAT, "it isn't a Tessellatum project")
        info = _migrate(info)
        snapshot = settings_from_json(info.get("settings"))
        source = info.get("source")
        _expect(isinstance(source, dict), "it holds no picture")
        name, member, digest = source.get("name"), source.get("member"), source.get("sha256")
        _expect(isinstance(name, str) and 0 < len(name) <= 255, "its picture has no name")
        _expect(isinstance(member, str) and _safe_name(member) and member in by_name, "its picture is missing")
        _expect(isinstance(digest, str) and len(digest) == 64, "its picture has no checksum")
        try:
            source_bytes = _read_member(archive, by_name[member], MAX_SOURCE, "picture")
        except (zipfile.BadZipFile, EOFError, OSError, RuntimeError) as exc:
            raise ProjectError(f"its picture is damaged ({exc})") from exc
    _expect(hashlib.sha256(source_bytes).hexdigest() == digest, "its picture is damaged (it doesn't match its checksum)")
    image = decode_image(source_bytes)
    height, width = image.shape[:2]
    _expect(snapshot.framing.for_size((width, height)), "its framing was made for a picture of another size")
    return Project(snapshot, source_bytes, PurePosixPath(name.replace("\\", "/")).name or "picture", image,
                   app_version=str(info.get("app_version", "")), format_version=FORMAT_VERSION)


def read_thumbnail(path: Path) -> bytes | None:
    """The project's thumbnail (PNG bytes), or None if it has none or can't be read."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo(THUMBNAIL)
            return _read_member(archive, info, MAX_THUMBNAIL, "thumbnail")
    except (OSError, KeyError, zipfile.BadZipFile, ProjectError, EOFError, RuntimeError):
        return None
