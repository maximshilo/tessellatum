"""Tessellatum's Python API: paint-by-numbers pages of pictures, made and written as files without the window.

    from tessellatum import api

    picture = api.open_picture("cat.jpg")
    settings = api.settings("Beginner", paper="A3", num_colors=12)
    page = api.make_page(picture, api.framed(settings, picture.upright))
    api.save_pdf(page, "cat.pdf")
    print(page.regions, page.colors, page.difficulty, page.hours)

It makes the same pages and files as the app's Export (the window writes through the same code, ``app.exporting``),
and the command line (``tessellatum-cli``) is built on it. It never imports Qt, except to draw a PNG
(``save_png``), which needs PySide6's QtGui and QtPdf; a PDF, a palette and a project don't. A page that leaves its
background blank also imports QtCore, once, to find the app's data folder, where a model it needs is downloaded
(``download_models``).

**Provisional** through 2.x: what ``__all__`` lists is the API, documented here and on the wiki's Command-Line-and-API
page; a change to it is named under "API" in the changelog, and anything removed is deprecated (a
``DeprecationWarning``) for at least one minor release first. Everything else in the package is private.

One page at a time per process is the supported use. Calls from several threads work, as the app's own background
work does (the pipeline's stage cache is shared and locked), but gain nothing: a page already uses every core. A
``Page`` holds its arrays; drop it to free them.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from tessellatum import __version__
from tessellatum.app import exporting, snapshot
from tessellatum.app import project as projects
from tessellatum.app.errors import Cancelled, PictureError, SettingsError, TessellatumError, WriteError
from tessellatum.app.exporting import Warning as ExportWarning
from tessellatum.app.presets import PresetStore
from tessellatum.app.project import ProjectError
from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core import difficulty, export, models, page_facts, pipeline, print_size, swatches, tiling
from tessellatum.core import settings as registry
from tessellatum.core.framing import IDENTITY, Framing, exif_orientation, from_exif
from tessellatum.core.painting import Version
from tessellatum.core.render import TONE_FIELDS, TONES

__all__ = [
    "Cancelled", "ExportWarning", "Framing", "IDENTITY", "PAPERS", "PRESETS", "Page", "Picture", "PictureError",
    "ProjectError", "SettingInfo", "Settings", "SettingsError", "TessellatumError", "VARIANTS", "WriteError",
    "__version__", "download_models", "framed", "make_page", "open_picture", "open_project", "read_settings",
    "save_palette", "save_pdf",
    "save_png", "save_project", "save_svg", "setting_names", "settings", "settings_text",
]

Settings = DocumentSettings


def _models_folder() -> Path | None:
    from tessellatum.app.datadir import models_folder

    return models_folder()


# A model downloaded rather than shipped in the source is looked for in the app's data folder, as the app does: found
# only once one is needed (see ``core.models``).
models.set_user_folder_finder(_models_folder)
PRESETS: tuple[str, ...] = tuple(difficulty.PRESETS)  # the built-in difficulty presets, easiest first
PAPERS: tuple[str, ...] = tuple(print_size.PAPERS)  # the papers by name (and a custom size, see ``settings``)
VARIANTS = {
    "page": Version.PAGE, "completed": Version.COMPLETED, "tinted": Version.TINTED, "lines": Version.LINES,
    "values": Version.VALUES,
}
FORMATS = {"pdf": "PDF", "png": "PNG", "svg": "SVG", "palette": "Palette"}
SETTINGS_FORMAT = "tessellatum-settings"
SETTINGS_VERSION = 1
_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4}


# -- Pictures --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Picture:
    """A picture, as read: ``name`` (its file's), ``size`` (width, height) as stored, and ``upright``, the framing its
    camera's orientation tag asks for (``IDENTITY`` if none). Its pixels and file are kept, read-only, for the page."""

    path: Path | None
    name: str
    size: tuple[int, int]
    upright: Framing
    _image: object = field(repr=False, compare=False)
    _data: bytes = field(repr=False, compare=False)


def _picture(path: Path | None, name: str, image, data: bytes) -> Picture:
    image.flags.writeable = False
    height, width = image.shape[:2]
    upright = from_exif(exif_orientation(data), (width, height))
    return Picture(path, name, (width, height), upright, image, data)


def open_picture(path) -> Picture:
    """The picture at ``path``, read as the app's Open reads it (PNG, JPEG, BMP, WebP, TIFF, GIF; up to 200
    megapixels, in a file up to 512 MB). Raises ``PictureError``."""
    path = Path(path)
    try:
        if path.stat().st_size > projects.MAX_SOURCE:
            raise PictureError(f"{path.name} is larger than Tessellatum opens", "too-large")
        data = path.read_bytes()
    except FileNotFoundError:
        raise PictureError(f"{path} doesn't exist", "not-found") from None
    except OSError as exc:
        raise PictureError(f"{path.name} can't be read ({exc.strerror or exc})") from exc
    try:
        image = projects.decode_image(data, path.name)
    except ProjectError as exc:
        code = "too-large" if "larger than Tessellatum opens" in str(exc) else "unreadable"
        message = str(exc)
        if "cannot identify image file" in message:
            message = f"{path.name} isn't a picture Tessellatum opens, or it is damaged"
        raise PictureError(message, code) from None
    return _picture(path, path.name, image, data)


def open_project(path) -> tuple[Picture, Settings]:
    """The project at ``path``: its picture and its settings (framing, detail strokes and region edits included).
    Raises ``ProjectError``."""
    path = Path(path)
    try:
        kept = projects.read_project(path)
    except FileNotFoundError:
        raise ProjectError(f"{path} doesn't exist", "not-found") from None
    except OSError as exc:
        raise ProjectError(f"{path.name} can't be read ({exc.strerror or exc})") from exc
    picture = _picture(path, kept.source_name, kept.image, kept.source_bytes)
    return picture, kept.settings


# -- Settings --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SettingInfo:
    """A setting, as ``settings()`` takes it: by ``name`` (or one of its ``aliases``); a number from ``minimum`` to
    ``maximum`` in ``unit`` (``kind`` "number"), one of ``options`` ("choice"), or on or off ("switch").
    ``preset_owned``: the difficulty presets set it."""

    name: str
    label: str
    kind: str
    default: object
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None
    options: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    preset_owned: bool = False


# The document's field for each choice of the registry (``snapshot.CHOICE_FIELDS``, the other way round), but the
# paints: a list, set in a settings file.
_FIELDS = {entry: name for name, entry in snapshot.CHOICE_FIELDS.items() if entry != "paints"}


def setting_names() -> list[SettingInfo]:
    """Every setting ``settings()`` takes, numbers first, in the registry's order."""
    found = [
        SettingInfo(s.name, s.label, "number", s.default, s.unit, s.minimum, s.maximum, (), tuple(s.aliases),
                    s.preset_owned)
        for s in registry.SETTINGS
    ]
    for choice in registry.CHOICES:
        if choice.name not in _FIELDS:
            continue  # the paints: a list, set in a settings file
        kind = "switch" if choice.kind == registry.BOOL else "choice"
        found.append(SettingInfo(choice.name, choice.label, kind, choice.default, options=tuple(choice.options),
                                 aliases=(_FIELDS[choice.name],) if _FIELDS[choice.name] != choice.name else ()))
    return found


def _entry(name: str):
    """The registry's setting or choice ``name`` names: by its name, its field's, or an alias only it has."""
    key = name.strip().casefold().replace("-", "_")
    for s in registry.SETTINGS:
        if s.name == key:
            return s
    for choice in registry.CHOICES:
        if choice.name in _FIELDS and key in (choice.name, _FIELDS[choice.name]):
            return choice
    spoken = name.strip().casefold()
    matches = [e for e in (*registry.SETTINGS, *(c for c in registry.CHOICES if c.name in _FIELDS))
               if spoken in (a.casefold() for a in e.aliases)]
    if len(matches) == 1:
        return matches[0]
    if name.strip().casefold() == "paints":
        raise SettingsError("the paints are set in a settings file (tessellatum-cli settings writes one)")
    names = [s.name for s in registry.SETTINGS] + list(_FIELDS)
    if len(matches) > 1:
        raise SettingsError(f"{name!r} could be {', '.join(m.name for m in matches)}: say which")
    near = difflib.get_close_matches(key, names, n=3)
    hint = f" (did you mean {' or '.join(near)}?)" if near else ""
    raise SettingsError(f"there is no setting {name!r}{hint}")


def _preset(name: str, presets_file) -> tuple[str, dict[str, float] | None]:
    """The preset ``name`` names, as kept, and its values (None for Custom)."""
    key = name.strip().casefold()
    for preset in PRESETS:
        if preset.casefold() == key:
            return preset, registry.preset_values(preset)
    if key == registry.CUSTOM.casefold():
        return registry.CUSTOM, None
    store = PresetStore(Path(presets_file)) if presets_file is not None else None
    kept = store.find(name) if store is not None else None
    if kept is not None:
        return kept, store.values(kept)
    known = list(PRESETS) + (store.names() if store is not None else [])
    raise SettingsError(f"there is no preset {name!r}: {', '.join(known)}")


def _paper_named(name: str) -> tuple[str, tuple[float, float] | None]:
    """The paper ``name`` names, as kept, and for a custom size its (width, height) in mm: a paper's name, its case,
    spaces and an ``x`` for ``×`` forgiven ("40 x 50 cm canvas"), or a size, "210x297mm", "21x29.7cm", "8.5x11in"."""
    def plain(text):
        return re.sub(r"\s+", "", text.casefold().replace("×", "x"))

    for kept in print_size.PAPERS:
        if plain(kept) == plain(name):
            return kept, None
    size = re.fullmatch(r"(\d+(?:\.\d+)?)x(\d+(?:\.\d+)?)(mm|cm|in)", plain(name))
    if size is None:
        raise SettingsError(f"there is no paper {name!r}: {', '.join(PAPERS)}, or a size such as 210x297mm")
    scale = _MM[size.group(3)]
    width, height = sorted((float(size.group(1)) * scale, float(size.group(2)) * scale))
    for value, setting in ((width, "custom_width_mm"), (height, "custom_height_mm")):
        reason = next(s for s in registry.SETTINGS if s.name == setting).check(value)
        if reason is not None:
            raise SettingsError(f"paper {name!r}: {reason}")
    return print_size.CUSTOM, (width, height)


def _choice_value(choice, value):
    if choice.kind == registry.PAINTS:
        return _look_colors(choice, value)
    if choice.kind == registry.BOOL:
        if isinstance(value, bool):
            return value
        text = str(value).strip().casefold()
        if text in ("on", "yes", "true", "1"):
            return True
        if text in ("off", "no", "false", "0"):
            return False
        raise SettingsError(f"{choice.name} is on or off, not {value!r}")
    for option in choice.options:
        if option.casefold() == str(value).strip().casefold():
            return option
    raise SettingsError(f"{choice.name} is one of {', '.join(choice.options)}, not {value!r}")


def _look_colors(choice, value) -> tuple:
    """The look's colors ``value`` names: (name, RGB) pairs as they are; or text, colors parted by ";", each a paint
    of a sample kit by its name (its pigment code may be left out: "burnt sienna") or a hex code ("#8A4426"), a
    picked color with no name and so no recipes."""
    from tessellatum.core import paint_kits
    import re

    if isinstance(value, (tuple, list)) and all(isinstance(p, (tuple, list)) for p in value):
        colors = tuple((str(name), tuple(int(c) for c in rgb)) for name, rgb in value)
        reason = choice.check(colors)
        if reason is not None or not all(0 <= c <= 255 for _n, rgb in colors for c in rgb):
            raise SettingsError(f"{choice.name}: {reason or 'a color is out of 0-255'}")
        return colors
    tubes = {}
    for kit in paint_kits.KITS:
        for name, rgb in kit.paints:
            tubes.setdefault(name.casefold(), (name, rgb))
            tubes.setdefault(name.split(" (")[0].casefold(), (name, rgb))
    found = []
    for part in str(value).split(";"):
        text = part.strip()
        if not text:
            continue
        code = re.fullmatch(r"#?([0-9a-fA-F]{6})", text)
        rgb = None if code is None else tuple(int(code.group(1)[i:i + 2], 16) for i in (0, 2, 4))
        if rgb is not None:
            found.append(("", rgb))
        elif text.casefold() in tubes:
            found.append(tubes[text.casefold()])
        else:
            raise SettingsError(f"{choice.name}: {text!r} is neither a sample kit's paint nor a hex code (#8A4426)")
    return tuple(found)


def _number(setting, value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SettingsError(f"{setting.name} is a number, not {value!r}") from None
    if setting.whole:
        if number != int(number):
            raise SettingsError(f"{setting.name} is a whole number, not {value!r}")
        number = int(number)
    reason = setting.check(number)
    if reason is not None:
        raise SettingsError(f"{setting.name}: {reason}")
    return number


def settings(preset: str | None = None, *, base: Settings | None = None, paper: str | None = None,
             presets_file=None, **values) -> Settings:
    """Settings made as the app's panel makes them, each step over the last: ``base`` (or the app's defaults); the
    difficulty ``preset`` (built in, "Custom", or one of the user's own, from ``presets_file``), which sets the
    settings it owns; the ``paper``, by name (case, spaces and ``x`` for ``×`` forgiven) or a size ("210x297mm",
    "21x29.7cm", "8.5x11in"); then ``values``, each by its name or alias (``setting_names``):
    numbers in the setting's unit, choices by name, switches on or off. A value set for a setting the preset owns
    makes the difficulty Custom, keeping the preset's other values; a gray set by hand makes the tone Custom. Raises
    ``SettingsError`` naming what is wrong."""
    made = base if base is not None else DocumentSettings()
    if preset is not None:
        made = _with_preset(made, preset, presets_file)
    if paper is not None:
        made = _with_paper(made, paper)
    for name, value in values.items():
        entry = _entry(name)
        if isinstance(entry, registry.Choice):
            value = _choice_value(entry, value)
            if entry.name == "preset":
                made = _with_preset(made, value, presets_file)
            elif entry.name == "paper":
                made = _with_paper(made, value)
            elif entry.name == "tone":
                grays = TONES.get(value)
                made = made.replace(tone=value, values={**made.values, **dict(zip(TONE_FIELDS, grays))} if grays
                                    else made.values)
            else:
                made = made.replace(**{_FIELDS[entry.name]: value})
            continue
        number = _number(entry, value)
        made = made.with_values(**{entry.name: number})
        if entry.preset_owned and made.preset in PRESETS:
            if registry.preset_values(made.preset)[entry.name] != number:
                made = made.replace(preset=registry.CUSTOM)
        if entry.name in TONE_FIELDS and made.tone in TONES and dict(zip(TONE_FIELDS, TONES[made.tone]))[
                entry.name] != number:
            made = made.replace(tone=registry.CUSTOM_TONE)
    return made


def _with_preset(made: Settings, name: str, presets_file) -> Settings:
    kept, owned = _preset(name, presets_file)
    if owned is None:
        return made.replace(preset=kept)
    return made.replace(preset=kept, values={**made.values, **owned})


def _with_paper(made: Settings, name: str) -> Settings:
    kept, size = _paper_named(name)
    if size is None:
        return made.replace(paper=kept)
    return made.replace(paper=kept, values={**made.values, "custom_width_mm": size[0], "custom_height_mm": size[1]})


def framed(settings: Settings, framing: Framing) -> Settings:
    """``settings`` with the picture framed by ``framing`` (see ``core.framing``: mirrored, turned, straightened and
    cropped, in that order), such as a picture's ``upright``."""
    return settings.replace(framing=framing)


def _for_any_picture(settings: Settings) -> Settings:
    """``settings`` without what belongs to one picture: its framing, detail strokes and region edits."""
    return settings.replace(framing=IDENTITY, strokes=(), edits=())


def read_settings(path) -> Settings:
    """The settings in a settings file (``settings_text``) or a project at ``path``, without what belongs to one
    picture (its framing, detail strokes and region edits). Raises ``SettingsError``."""
    path = Path(path)
    if path.suffix.lower() == projects.SUFFIX:
        try:
            return _for_any_picture(projects.read_project(path).settings)
        except (ProjectError, OSError) as exc:
            raise SettingsError(f"{path.name}: {exc}") from None
    try:
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except FileNotFoundError:
        raise SettingsError(f"{path} doesn't exist") from None
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SettingsError(f"{path.name} isn't a settings file ({exc})") from None
    if isinstance(data, dict) and data.get("format") == SETTINGS_FORMAT:
        if not isinstance(data.get("format_version"), int) or data["format_version"] > SETTINGS_VERSION:
            raise SettingsError(f"{path.name} is a settings file of a newer version of Tessellatum")
        data = data.get("settings")
    try:
        return _for_any_picture(projects.settings_from_json(data))
    except ProjectError as exc:
        raise SettingsError(f"{path.name}: {str(exc).replace('its settings', 'the settings')}") from None


def settings_text(settings: Settings) -> str:
    """``settings`` as a settings file, which ``read_settings`` reads back: JSON, every setting by name."""
    kept = projects.settings_to_json(_for_any_picture(settings))
    for name in ("strokes", "edits"):
        kept.pop(name, None)
    document = {"format": SETTINGS_FORMAT, "format_version": SETTINGS_VERSION, "app_version": __version__,
                "settings": kept}
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


# -- Pages -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Page:
    """A page made of a picture: its ``regions`` and legend ``colors``; the ``paper`` it was made for and its printed
    ``size_mm``; its ``difficulty`` (1 to 10, as the Analysis page scores it) and ``hard_parts``, what makes it so; and
    ``hours``, the painting time, quick to slow, as the app shows it."""

    settings: Settings = field(repr=False)
    regions: int
    colors: int
    paper: str
    size_mm: tuple[float, float]
    difficulty: int
    hard_parts: tuple[str, ...]
    hours: tuple[int, int]
    _page: object = field(repr=False, compare=False)
    _facts: object = field(repr=False, compare=False)
    _kept: dict = field(default_factory=dict, repr=False, compare=False)

    def facts(self) -> page_facts.PageFacts:
        """The page's facts, as the Analysis page tells them: difficulty, painting time, paint."""
        return self._facts

    def glass(self):
        """A pattern of stained glass's facts (``core.glass.GlassFacts``: its pieces and glasses, the glass to buy with the
        waste allowance, the lead), as the Analysis page tells them; None for any other page."""
        if not exporting.is_glass(self._page):
            return None
        return exporting.glass_facts_of(self._page, self.settings.facts_settings())

    def yarn(self):
        """A page made for punch needle's yarn (``core.yarn.YarnFacts``: its loops, and the yarn in all and for each color, in
        meters), as the Analysis page tells it; None for any other page."""
        if not exporting.is_punch(self._page):
            return None
        return exporting.yarn_facts_of(self._page, self.settings.facts_settings())

    def image(self, variant: str = "page"):
        """The page drawn as a picture (a Pillow RGB image, the page's own pixels, without the legend): ``"page"``,
        ``"completed"`` (painted in), ``"tinted"``, ``"lines"`` (without its numbers) or ``"values"`` (painted in
        grays as light as its paints)."""
        return self._page.image(_version(variant))

    def warnings(self, format: str, dpi: float | None = None,  # noqa: A002 - the API's word
                 palette_format: str = "gpl", tile: str | bool | None = None) -> tuple[ExportWarning, ...]:
        """What writing the page as ``format`` ("pdf", "png", "svg", "palette") gets warned of (at ``dpi``, a PNG's; as
        ``palette_format``, a palette's; tiled onto ``tile``, a PDF's, as ``save_pdf`` takes it), as the Export dialog
        warns; first, on a page asked to leave its background blank but made as is, why (codes
        ``subject-model-missing``, ``no-subject``, ``subject-fills-frame``, ``line-art``)."""
        fmt = FORMATS.get(format)
        if fmt is None:
            raise SettingsError(f"there is no format {format!r}: {', '.join(FORMATS)}")
        sheet = _tile_sheet(self, tile)
        drawing = self._page.drawing
        tiled = None if sheet is None else (sheet, print_size.print_scale(drawing.size, drawing.style.paper_format).printed_size_mm)
        notice = self._page.notice
        told = () if notice is None else (ExportWarning(notice, pipeline.NOTICES[notice]),)
        return told + exporting.export_warnings(
            fmt, dpi, "." + palette_format.lstrip("."), self.colors, self.settings.values["min_label_pt"],
            self.settings.medium == difficulty.SCREEN_MEDIUM, tiled,
        )

    def sheets(self, tile: str | bool = True, overlap_mm: float = tiling.OVERLAP_MM) -> tuple[int, int]:
        """How many sheets of ``tile`` (as ``save_pdf`` takes it) the page is printed over, overlapping by
        ``overlap_mm``: (columns, rows)."""
        sheet = _tile_sheet(self, tile)
        _overlap(sheet, overlap_mm)
        grid = exporting.tile_grid(self._page, sheet, overlap_mm)
        return grid.columns, grid.rows

    def _recipes(self):
        """The legend's recipes, mixed once, if it prints them."""
        if "recipes" not in self._kept:
            paints = self.settings.recipe_paints()
            wanted = exporting.wants_recipes(self.settings.legend, paints)
            self._kept["recipes"] = (exporting.mix_recipes(self._page.palette_rgb, paints, self.settings.fewest_paints,
                                                           self.settings.recipe_kept()) if wanted else None)
        return self._kept["recipes"]

    def _legend_facts(self):
        return exporting.printed_facts(self._page, self.settings.facts_settings(), self.settings.medium)


def make_page(picture: Picture, settings: Settings, *, progress: Callable[[float], None] | None = None,
              cancel: Callable[[], bool] | None = None, preview: bool = False) -> Page:
    """The page of ``picture`` made with ``settings``, as the app's Export makes it: framed by ``settings.framing``,
    laid out at 300 dpi on its paper, as vectors. ``progress``, if given, is told the share done (0 to 1) as it goes;
    ``cancel``, if given, is asked between steps, and when it returns True ``Cancelled`` is raised. With ``preview``,
    it is made as the app's preview makes it instead: smaller and quicker, to look at; its facts are the same kind,
    and its files are drawn at its own size."""
    framing = settings.framing
    if not framing.for_size(picture.size):
        raise SettingsError(f"the framing was made for a picture of {framing.size[0]} × {framing.size[1]} px, not "
                            f"{picture.size[0]} × {picture.size[1]} px")
    image = picture._image if framing.is_identity else framing.apply(picture._image)
    style, params, handling = settings.page_style(), settings.difficulty_params(), settings.handling()
    long_edge = (pipeline.working_long_edge(image, params, handling, style.paper_format) if preview
                 else pipeline.export_long_edge(image, style.paper_format))
    try:
        made = pipeline.generate(
            image, params, long_edge,
            progress_callback=None if progress is None else (lambda percent: progress(percent / 100)),
            should_cancel=cancel, style=style, handling=handling, vector=not preview,
        )
    except pipeline.PipelineCancelled:
        raise Cancelled("stopped") from None
    facts = exporting.facts_of(made, settings.facts_settings(), settings.medium)
    found = facts.difficulty
    paper_name = settings.paper
    if paper_name == print_size.CUSTOM:
        paper_name = f"{settings.values['custom_width_mm']:g} × {settings.values['custom_height_mm']:g} mm"
    printed = print_size.print_scale(made.page.size, style.paper_format).printed_size_mm
    return Page(
        settings=settings, regions=int(made.num_regions), colors=len(made.palette_rgb), paper=paper_name,
        size_mm=(round(float(printed[0]), 1), round(float(printed[1]), 1)), difficulty=int(found.score),
        hard_parts=tuple(page_facts.driver_text(part, found) for part in found.drivers()),
        hours=tuple(int(h) for h in page_facts.shown_hours(facts.hours)), _page=made, _facts=facts,
    )


# -- Files -----------------------------------------------------------------------------------------------------------
def _version(variant: str) -> Version:
    try:
        return VARIANTS[variant]
    except KeyError:
        raise SettingsError(f"there is no variant {variant!r}: {', '.join(VARIANTS)}") from None


def _writing(path: Path, write):
    path = Path(path)
    try:
        return write(path)
    except TessellatumError:
        raise
    except ImportError as exc:
        raise WriteError(f"a PNG is drawn with PySide6 (QtGui and QtPdf), which can't be imported ({exc}); PDFs and "
                         f"palettes don't need it", "no-qt") from None
    except OSError as exc:
        raise WriteError(f"{path.name} can't be written ({exc.strerror or exc})") from exc


def save_pdf(page: Page, path, *, variant: str = "page", tile: str | bool | None = None,
             overlap_mm: float = tiling.OVERLAP_MM) -> Path:
    """``page`` as a PDF at ``path``: the ``variant`` ("page", "completed" painted in, "tinted" painting guide,
    "lines" without its numbers, "values" painted in grays) as vector art on its paper, then its legend. With ``tile`` ("A4", "Letter", "A3",
    "Tabloid", or True: Letter for a paper sized in inches, else A4), the page is printed over sheets of it that overlap
    by ``overlap_mm``, after a map of how they join, and the legend on that paper. Written whole or not at all. Raises
    ``WriteError``, or ``SettingsError`` for a sheet or an overlap there isn't."""
    version = _version(variant)
    sheet = _tile_sheet(page, tile)
    if sheet is not None:
        _overlap(sheet, overlap_mm)
    path = Path(path)
    _writing(path, lambda p: exporting.write_pdf(page._page, p, version, page._recipes(), page._legend_facts(),
                                                 tile=sheet, overlap_mm=overlap_mm))
    return path


def _tile_sheet(page: Page, tile: str | bool | None) -> str | None:
    """The name of the sheet ``tile`` asks ``page`` to be tiled onto, or None."""
    if tile is None or tile is False:
        return None
    if tile is True:
        return tiling.default_sheet(page._page.drawing.style.paper_format).name
    try:
        return tiling.tile_sheet(tile).name
    except ValueError as exc:
        raise SettingsError(str(exc)) from None


def _overlap(sheet: str, overlap_mm: float) -> None:
    if not tiling.MIN_OVERLAP_MM <= overlap_mm <= tiling.MAX_OVERLAP_MM:
        raise SettingsError(f"an overlap is {tiling.MIN_OVERLAP_MM:g} to {tiling.MAX_OVERLAP_MM:g} mm, not "
                            f"{overlap_mm:g}")


def save_svg(page: Page, path, *, variant: str = "page") -> Path:
    """``page`` as an SVG at ``path``: the ``variant`` as vector art at its printed size, its legend under it, and its
    regions as shapes, hidden, grouped by color (to color on a screen or to cut). Written whole or not at all. Raises
    ``WriteError``."""
    version = _version(variant)
    path = Path(path)
    _writing(path, lambda p: exporting.write_svg(page._page, p, version, page._recipes(), page._legend_facts()))
    return path


def save_png(page: Page, path, *, dpi: float = 600, pixels: int | None = None, variant: str = "page") -> Path:
    """``page`` as a PNG at ``path``, its legend under it: drawn at ``dpi`` on its paper, or ``pixels`` along its long
    edge if given. Written whole or not at all. Raises ``WriteError``, or ``SettingsError`` for a resolution past
    what a PNG takes."""
    version = _version(variant)
    made = page._page
    if pixels is not None:
        dpi = exporting.dpi_for_pixels(made, pixels)
    most = export.max_raster_dpi(made.drawing)
    if not 0 < dpi <= most:
        raise SettingsError(f"{dpi:.0f} dpi: a PNG of this page is drawn at most at {most:.0f} dpi", "bad-resolution")
    path = Path(path)
    _writing(path, lambda p: exporting.write_png(made, p, dpi, version, page._recipes(), page._legend_facts()))
    return path


def save_palette(page: Page, path) -> list[Path]:
    """``page``'s colors as a palette file at ``path``, its format by its suffix: ``.gpl`` (GIMP, Krita, Inkscape),
    ``.ase`` (Adobe), ``.swatches`` (Procreate: more than 30 colors are several files, each named for the colors it
    holds). Returns the files written. Raises ``WriteError``."""
    path = Path(path)
    if path.suffix.lower() not in swatches.FORMATS:
        raise SettingsError(f"{path.name}: a palette is .gpl, .ase or .swatches")
    return _writing(path, lambda p: exporting.write_palette(page._page, p))


def save_project(picture: Picture, settings: Settings, path) -> Path:
    """``picture`` and ``settings`` as a project at ``path``, to open in the app. Raises ``WriteError``."""
    path = Path(path)
    _writing(path, lambda p: projects.save_project(p, settings, picture.name, picture._data, picture._image))
    return path



# -- Models ----------------------------------------------------------------------------------------------------------
def download_models(progress: Callable[[str, int, int], None] | None = None,
                    cancel: Callable[[], bool] | None = None) -> list[Path]:
    """Download the models the app's own builds include but its source doesn't (``Background: Leave blank``'s), into
    the app's data folder, where the app and the API both find them: once, for a copy installed from the source. Each
    is checked against its published SHA-256. ``progress`` is told each model's key, the bytes fetched and its size;
    ``cancel``, polled as it downloads, stops it. Returns the files, those already here included. Raises
    ``WriteError`` (code ``download-failed``) if one can't be fetched or saved, ``Cancelled`` if stopped."""
    found = []
    for entry in models.manifest().values():
        here = models.locate(entry.key)
        if here is not None:
            found.append(here)
            continue
        told = None if progress is None else (lambda done, total, key=entry.key: progress(key, done, total))
        try:
            found.append(models.download(entry.key, told, cancel))
        except models.DownloadError as error:
            if error.reason == models.CANCELLED:
                raise Cancelled(error.message) from None
            raise WriteError(error.message, "download-failed") from None
    return found
