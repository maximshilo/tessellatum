"""A document's settings, as one immutable value: what the page is made with, and how it is exported.

The panel edits it, the document keeps it, and the pipeline's three settings objects (``DifficultyParams``,
``PageStyle``, ``Handling``) are worked out from it, so every view of the settings agrees. Qt-free.

``values`` holds every setting of ``core.settings`` by name, as the panel shows it: for a difficulty other than
Custom, its preset's values (which ``difficulty_params`` takes from the preset itself), and the tone's grays unless
the tone is Custom.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from tessellatum.core import difficulty, looks, settings, swatches, tiling
from tessellatum.core.legend import DEFAULT_LEGEND_DETAIL
from tessellatum.core.page_facts import FactsSettings
from tessellatum.core.painting import Version
from tessellatum.core.pipeline import AS_IS, PAINT, SMOOTH, Handling
from tessellatum.core.render import DEFAULT_TONE, TONE_FIELDS, TONES, PageStyle
from tessellatum.core.edits import RegionEdit
from tessellatum.core.framing import IDENTITY, Framing
from tessellatum.core.strokes import DetailStroke
from tessellatum.core.settings import (  # noqa: F401 - the registry's names for the choices' values, kept here too
    COLORS_FROM,
    CUSTOM,
    CUSTOM_TONE,
    DEFAULT_PAPER,
    MY_PAINTS,
    PICTURE_COLORS,
    SWITCHES,
)

PNG, PDF, SVG, PALETTE = "PNG", "PDF", "SVG", "Palette"
# The detail strokes, as ``changed_entries`` names them (no entry of the registry: they are painted, not set) and as
# the app says them.
STROKES, STROKES_LABEL = "strokes", "Detail strokes"
# The region edits, likewise (see ``core.edits``).
EDITS, EDITS_LABEL = "edits", "Region edits"
# The picture's framing, likewise (see ``core.framing``).
FRAMING, FRAMING_LABEL = "framing", "Framing"
FORMATS = (PNG, PDF, PALETTE)
DPI, PIXELS = "dpi", "px"
DEFAULT_DPI = 600


@dataclass(frozen=True)
class ExportOptions:
    """How the next export is saved."""

    version: Version = Version.PAGE
    format: str = PNG
    palette_format: str = next(iter(swatches.FORMATS))
    unit: str = DPI
    dpi: int = DEFAULT_DPI
    pixels: int | None = None  # None until first asked for in pixels
    tile: str | None = None  # a PDF printed over sheets of this (see ``tiling.TILE_SHEETS``), or on its own paper
    overlap_mm: float = tiling.OVERLAP_MM  # how much of the page neighboring sheets both print


def default_values(preset: str = difficulty.DEFAULT_PRESET, tone: str = DEFAULT_TONE) -> dict[str, float]:
    """Every setting's value as the panel starts: the preset's difficulty, the tone's grays, the rest their defaults."""
    values = {s.name: s.default for s in settings.SETTINGS}
    if preset != CUSTOM:
        params = difficulty.params_for_preset(preset)
        values.update({s.name: getattr(params, s.name) for s in settings.SETTINGS if s.owner == settings.DIFFICULTY})
    if tone in TONES:
        values.update(zip(TONE_FIELDS, TONES[tone]))
    return values


# Each choice's field here, and its entry in the registry: the one list of them kept by hand (the API's names and a
# project's choices and switches are read from it, see ``choice_fields``).
CHOICE_FIELDS = {
    "preset": "preset", "tone": "tone", "paper": "paper", "medium": "medium", "legend": "legend_detail",
    "colors_from": "colors_from", "paints": "paints", "mix": "mix_paints", "line_art": "line_art",
    "detail": "detail", "text": "text", "background": "background", "edges": "edges", "make": "make",
    "legend_facts": "legend_facts", "look": "look",
    "look_colors": "look_colors", "subject_in_color": "subject_in_color", "fewest_paints": "fewest_paints",
    "always_use": "always_use",
}
_FIELD_OF = {entry: name for name, entry in CHOICE_FIELDS.items()}


def choice_fields(kind: str) -> tuple[str, ...]:
    """The document's fields of the registry's choices of ``kind`` (``ENUM``, ``BOOL`` or ``PAINTS``), in its order:
    what a project keeps as its text choices, and as its switches."""
    return tuple(_FIELD_OF[choice.name] for choice in settings.CHOICES if choice.kind == kind)


@dataclass(frozen=True)
class DocumentSettings:
    preset: str = difficulty.DEFAULT_PRESET
    values: Mapping[str, float] = field(default_factory=lambda: MappingProxyType(default_values()))
    tone: str = DEFAULT_TONE
    paper: str = DEFAULT_PAPER
    medium: str = difficulty.DEFAULT_MEDIUM
    legend: str = DEFAULT_LEGEND_DETAIL
    legend_facts: bool = False  # the page facts printed on the legend
    fewest_paints: bool = False  # the legend's recipes mixed from as few of the paints as they need
    colors_from: str = PICTURE_COLORS
    paints: tuple = ()  # the paints listed, (name, (r, g, b)) each, kept whatever the colors come from
    # Colors the page always has with Colors from: The picture, (name, (r, g, b)) each, a picked color's name empty;
    # kept whatever the colors come from, as the paints are.
    always_use: tuple = ()
    mix: bool = False
    line_art: bool = True
    detail: bool = True
    text: bool = True
    background: str = AS_IS
    edges: str = SMOOTH  # how the regions' boundaries run: smooth, or straight sides (``core.straight``)
    make: str = PAINT  # what the page is made as: to paint by numbers, or pieces of glass (``core.glass``)
    look: str = looks.COLORS  # the colors the page is made in (``core.looks``)
    # The colors the look is made with, (name, (r, g, b)) each, a picked color's name empty: One paint's paint. Kept
    # whatever the look, as the paints are; a look takes as many as it needs, the rest from ``looks.anchors_for``.
    look_colors: tuple = ()
    subject_in_color: bool = False  # in a look, the subject kept in its own colors
    strokes: tuple = ()  # the painter's detail strokes (``core.strokes.DetailStroke``), in the order painted
    edits: tuple = ()  # the painter's region edits (``core.edits.RegionEdit``), in the order made
    # How the picture is framed before its page is made (``core.framing``). The strokes and edits stay in the
    # picture's own frame, as painted; ``handling`` gives the pipeline them in the framed picture's.
    framing: Framing = IDENTITY
    export: ExportOptions = ExportOptions()

    def __post_init__(self):
        if not isinstance(self.values, MappingProxyType):
            object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        missing = {s.name for s in settings.SETTINGS} - set(self.values)
        if missing:
            raise ValueError(f"no value for {', '.join(sorted(missing))}")
        for name, entry in CHOICE_FIELDS.items():
            if name == "preset" and isinstance(self.preset, str) and self.preset.strip():
                continue  # a built-in preset, Custom, or a preset of one's own (``app.presets``): any name
            reason = settings.choice(entry).check(getattr(self, name))
            if reason is not None:
                raise ValueError(f"{name}: {reason}")
        if not isinstance(self.strokes, tuple) or not all(isinstance(s, DetailStroke) for s in self.strokes):
            raise ValueError("strokes: not a tuple of detail strokes")
        if not isinstance(self.edits, tuple) or not all(isinstance(e, RegionEdit) for e in self.edits):
            raise ValueError("edits: not a tuple of region edits")
        if not isinstance(self.framing, Framing):
            raise ValueError("framing: not a framing")

    def chosen(self) -> dict:
        """The choices, by their registry names: what the registry's enablement reads (``disabled_reason``)."""
        return {entry: getattr(self, name) for name, entry in CHOICE_FIELDS.items()}

    def __eq__(self, other):
        if not isinstance(other, DocumentSettings):
            return NotImplemented
        return all(
            (dict(getattr(self, f.name)) == dict(getattr(other, f.name))) if f.name == "values"
            else getattr(self, f.name) == getattr(other, f.name)
            for f in dataclasses.fields(self)
        )

    def __hash__(self):
        return hash(tuple(sorted(self.values.items())) + tuple(
            getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "values"
        ))

    def replace(self, **changes) -> DocumentSettings:
        return dataclasses.replace(self, **changes)

    def with_values(self, **values: float) -> DocumentSettings:
        unknown = set(values) - set(self.values)
        if unknown:
            raise KeyError(f"no setting {', '.join(sorted(unknown))}")
        return dataclasses.replace(self, values={**self.values, **values})

    # -- What the pipeline is asked for ---------------------------------------
    def _owned(self, owner: str) -> dict[str, float]:
        return {s.name: self.values[s.name] for s in settings.SETTINGS if s.owner == owner}

    def difficulty_params(self) -> difficulty.DifficultyParams:
        if self.preset in difficulty.PRESETS:
            params = difficulty.params_for_preset(self.preset)
        else:  # Custom, or a preset of one's own (``app.presets``), whose values are the document's
            params = difficulty.custom_params(**self._owned(settings.DIFFICULTY))
        return difficulty.for_medium(params, self.medium)

    def page_style(self) -> PageStyle:
        return PageStyle(**self._owned(settings.STYLE), paper=self.paper, legend_detail=self.legend)

    def facts_settings(self) -> FactsSettings:
        """What the page facts' painting time and paint are worked out from: nothing about the page."""
        return FactsSettings(**self._owned(settings.FACTS), on_legend=self.legend_facts)

    def paints_used(self) -> tuple:
        """The paints the page takes its colors from: none unless Colors from is My paints, and none in a look,
        which makes the colors itself, unless it keeps the subject in color, whose colors they are then."""
        if self.colors_from != MY_PAINTS:
            return ()
        return self.paints if self.look == looks.COLORS or self.subject_in_color else ()

    def always_used(self) -> tuple:
        """The colors the page is held to (``always_use``): only with Colors from: The picture, in Colors."""
        return self.always_use if self.colors_from == PICTURE_COLORS and self.look == looks.COLORS else ()

    def look_anchors(self) -> tuple:
        """The colors the page's look is made with: as many as it takes (none in Colors and Grays)."""
        return looks.anchors_for(self.look, self.look_colors)

    def recipe_paints(self) -> tuple:
        """The paints the legend's recipes are mixed from, (name, RGB) each: in One paint, its paint, white and
        black (none for a picked color, which is no tube), and the paints a subject kept in color takes its colors
        from; in any other look, the paints listed."""
        if self.look == looks.ONE_PAINT:
            own = looks.recipe_paints(self.look, self.look_anchors())
            if not own:
                return ()
            names = {name for name, _rgb in own}
            return own + tuple(paint for paint in self.paints_used() if paint[0] not in names)
        return self.paints

    def recipe_kept(self) -> int:
        """How many of ``recipe_paints``, the first, Fewest paints always keeps: One paint's paint, white and black."""
        return len(looks.recipe_paints(self.look, self.look_anchors())) if self.look == looks.ONE_PAINT else 0

    def handling(self) -> Handling:
        paints = self.paints_used()
        switches = {name: getattr(self, name) for name in SWITCHES}
        return Handling(
            **switches, **self._owned(settings.HANDLING), background=self.background, edges=self.edges, make=self.make, look=self.look,
            look_colors=self.look_anchors(), subject_in_color=self.subject_in_color,
            strokes=self.framing.framed_strokes(self.strokes), edits=self.framing.framed_edits(self.edits),
            paints=paints, mix_paints=bool(paints) and self.mix, always_use=self.always_used(),
        )

    def changed_entries(self, made: DocumentSettings) -> tuple[str, ...]:
        """The registry's entries, by name, that differ from ``made`` (a page's) and change the page: not the
        legend's detail or facts nor the export's options, which an export applies without making the page again. Empty if the
        page made with ``made`` is the page these would make; otherwise never empty (``"settings"``, which the registry
        doesn't know, if the difference is in nothing named)."""
        if made.generation_key() == self.generation_key():
            return ()
        # Another difficulty is named as such, not as the settings it moved.
        preset = made.preset != self.preset
        names = ["preset"] if preset else []
        names += [
            s.name for s in settings.SETTINGS
            if made.values[s.name] != self.values[s.name] and not (preset and s.owner == settings.DIFFICULTY)
            and s.owner != settings.FACTS  # the page facts' assumptions change nothing about the page
        ]
        for name, entry in CHOICE_FIELDS.items():
            if entry not in ("legend_detail", "legend_facts", "fewest_paints", "preset") and getattr(made, name) != getattr(self, name):
                names.append(entry)
        if made.strokes != self.strokes:
            names.append(STROKES)
        if made.edits != self.edits:
            names.append(EDITS)
        if made.framing != self.framing:
            names.append(FRAMING)
        return tuple(names) or ("settings",)

    def changes_from(self, made: DocumentSettings) -> tuple[str, ...]:
        """The settings, by label, that differ from ``made`` (a page's) and change the page (see
        ``changed_entries``). Empty if the page made with ``made`` is the page these would make."""
        names = self.changed_entries(made)
        if names == ("settings",):
            return ("the settings",)
        own = {STROKES: STROKES_LABEL, EDITS: EDITS_LABEL, FRAMING: FRAMING_LABEL}
        return tuple(own[name] if name in own else settings.entry(name).label for name in names)

    def change_text(self, before: DocumentSettings) -> str:
        """What changed from ``before``, in a few words, as Edit > Undo names it: the one setting moved ("Brush
        width"), the difficulty or the tone picked ("Difficulty: Hard"), or how many settings changed."""
        values = [s.label for s in settings.SETTINGS if before.values[s.name] != self.values[s.name]]
        choices = [
            settings.choice(entry).label for name, entry in CHOICE_FIELDS.items()
            if entry not in ("preset", "tone") and getattr(before, name) != getattr(self, name)
        ]
        if len(values) == 1 and not choices:
            return values[0]
        if before.preset != self.preset and self.preset != CUSTOM:
            return f"Difficulty: {self.preset}"
        if before.tone != self.tone and self.tone != CUSTOM_TONE:
            return f"Tone: {self.tone}"
        names = values + choices + (["Export options"] if before.export != self.export else [])
        names += [STROKES_LABEL] if before.strokes != self.strokes else []
        names += [EDITS_LABEL] if before.edits != self.edits else []
        names += [FRAMING_LABEL] if before.framing != self.framing else []
        if len(names) == 1:
            return names[0]
        return f"{len(names)} settings" if names else "Settings"

    def generation_key(self) -> tuple:
        """What the page made with these settings depends on: equal keys make the same page. The legend's detail and
        the export options aren't in it, as changing them doesn't make the page again. The framing is, as it changes
        the picture the page is made of."""
        style = dataclasses.replace(self.page_style(), legend_detail=DEFAULT_LEGEND_DETAIL)
        return self.difficulty_params(), style, self.handling(), self.framing
