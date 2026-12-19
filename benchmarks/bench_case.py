"""Run one benchmark case in a fresh interpreter.

Spawned by ``bench.py run`` -- not meant to be invoked by hand. Imports
tessellatum from ``--src`` (so any version can be measured), times the
pipeline, scores its output with ``bench_metrics`` and writes ``case.json``
plus the rendered outputs into ``--out``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

# Stage functions the probe times, if the pipeline module exposes them
# (``generate`` looks them up as module globals, so wrapping works). For
# versions whose ``generate`` can't collect analysis, the probe also captures
# what scoring needs. Keep these names when restructuring the pipeline, or
# extend this list.
PROBED_STAGES = (
    "resize_to_long_edge",
    "detect_ink",
    "detect_faces",
    "detect_subject",
    "detect_text",
    "quantize",
    "build_regions",
    "smooth_regions",
    "extract_regions",
    "render_page",
    "render_legend",
)

# Benchmark-only presets on top of the app's own. "Max" is the most granular
# setting the Custom sliders allow -- the worst case for region handling. From
# 0.1.26 the version says which that is (``difficulty.finest_params``); before,
# its sliders stopped here.
EXTRA_PRESETS = {"Max": dict(num_colors=40, min_region_fraction=0.0002, blur_sigma=0.0)}

# Line-art fields, None unless the image's manifest entry has both flat and ink colors.
LINE_ART_KEYS = ("ink_line_precision", "ink_line_recall", "ink_line_f1", "tube_regions", "tube_ink_fraction")
# How closely the ink the page prints matches the artwork's: None unless the image is line art, as for LINE_ART_KEYS, and
# the version prints ink (from 0.1.28).
PRINTED_INK_KEYS = ("ink_print_precision", "ink_print_recall", "ink_print_f1")
# How closely the pipeline found the artwork's ink lines: None unless the image is line art, as for LINE_ART_KEYS, and
# the version finds ink lines (from 0.1.27). ``ink_reference_exact`` says whether the manifest's colors are the file's own.
FOUND_INK_KEYS = ("ink_found_precision", "ink_found_recall", "ink_found_f1", "ink_reference_exact")
# Face fields, None unless the image's manifest entry has faces.
FACE_KEYS = (
    "face_de00_mean",
    "face_ssim",
    "features_lost",
    "feature_edge_recall",
    "labels_on_features",
    "face_regions",
    "face_regions_per_dm2",
)
# Subject fields, None unless the image's manifest entry outlines its subject.
SUBJECT_KEYS = (
    "subject_density",
    "background_density",
    "subject_density_ratio",
    "subject_de00_mean",
    "subject_ssim",
    "subject_scielab_de00_mean",
)
# The faces the pipeline found: None for versions that don't look for faces (before 0.1.33), and the recall also
# unless the image's manifest entry has faces.
FOUND_FACE_KEYS = ("faces_found", "face_found_recall", "stray_faces")
# The subject the pipeline found, against the image's exact mask (``tests/sample_images/subjects/``, from 2.0.61): None
# without a mask, or for versions that don't report their subject.
FOUND_SUBJECT_KEYS = ("subject_found_iou", "subject_found_cutoff", "subject_found_islands", "subject_found_edge_f")
# The subject cut out for Leave blank (``subject.find_cutout``, BiRefNet-lite, from 2.0.62) against the same mask, at the
# page's size: None without a mask, for versions without it, or where its model isn't downloaded (``core.models``).
CUTOUT_KEYS = ("subject_cutout_iou", "subject_cutout_cutoff", "subject_cutout_islands", "subject_cutout_edge_f")
# The subject painted, scored on the image's exact mask (its sure pixels) rather than the manifest's outline, which takes
# in some background, and the faces scored only where they lie in that mask: what compares a page that leaves its
# background blank with one that doesn't (2.0.67). None without a mask; the faces' also without faces.
EXACT_SUBJECT_KEYS = ("subject_exact_de00_mean", "subject_exact_ssim", "face_subject_de00_mean", "face_subject_ssim")
# On a page asked to leave its background blank (``--background "Leave blank"``, 2.0.67): whether it did, why not (the
# notice's code), and whether that is what the image's manifest entry expects (``leave_blank``), 1 if not. None on
# other pages; the last also where the manifest expects nothing.
LEAVE_BLANK_KEYS = ("left_blank", "blank_notice", "leave_blank_miss")
# The lines of text the pipeline found: None for versions that don't look for text (before 0.1.40); the recall also unless
# the image's manifest entry has text, and the stray lines unless it has none.
FOUND_TEXT_KEYS = ("text_lines_found", "text_found_recall", "stray_text_lines")
# Text fields, None unless the image's manifest entry has text; the character error rates also without the OCR engine.
TEXT_KEYS = ("text_cer_source", "text_cer_page", "text_cer_painting", "labels_on_text")
# Enclosure fields, None for versions that report no line layer (before 0.1.10).
ENCLOSURE_KEYS = ("unenclosed_area_fraction", "unenclosed_areas", "split_regions")

# How render_page numbered regions in the versions before the analysis payload,
# for when their render module doesn't say (see ``page_data_from_probe``).
RENDER_DEFAULTS = {"MIN_LABEL_RADIUS_PX": 9.0, "MIN_FONT_SIZE": 10, "MAX_FONT_SIZE": 40, "FONT_SIZE_RADIUS_RATIO": 0.85}


class Probe:
    """Wraps the pipeline's stage functions to time them and keep their inputs/outputs."""

    def __init__(self, module) -> None:
        self.timings: dict[str, float] = {}
        self.captured: dict[str, tuple] = {}
        for name in PROBED_STAGES:
            fn = getattr(module, name, None)
            if callable(fn):
                setattr(module, name, self._wrap(name, fn))

    def reset(self) -> None:
        self.timings = {}
        self.captured = {}

    def _wrap(self, name, fn):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - start
            self.captured[name] = (args, kwargs, result)
            return result

        return wrapper


@dataclass
class PageData:
    """What scoring reads from a generated page, whichever way its pipeline version provides it."""

    source: str  # "analysis": generate's analysis payload; "probe": captured stage calls
    region_id_map: np.ndarray  # HxW region id per pixel
    region_color: np.ndarray  # color of each region id, as an index into palette_bgr
    palette_bgr: np.ndarray
    legend_bgr: np.ndarray  # the legend's colors, in legend order: the colors of the drawn regions
    min_region_area_px: int
    regions: list  # regions drawn on the page
    labeled_region_ids: set[int]  # regions that carry a number
    label_font_sizes_px: list[int]  # em size of every number on the page
    label_boxes: list[tuple[float, float, float, float]]  # every number's (x0, y0, x1, y1) text box on the page
    strokes: list[np.ndarray]  # every line drawn: (x, y) polylines, pixel centers at integers; a closed one returns to its start
    outlines: np.ndarray | None  # HxW: the line layer alone, 0 where there is a line; None before 0.1.10
    leaders: np.ndarray | None  # HxW: the ink of the numbers' leader lines, as outlines; None for versions that draw none
    leader_labels: int  # numbers written outside their region, with a leader pointing in
    # (region id, x, y) of every number: its box's middle, or for a number with a leader the point it points at; None
    # for versions whose numbers weren't read from their labels.
    label_points: list[tuple[int, float, float]] | None = None
    ink_lines: np.ndarray | None = None  # HxW bool: the ink lines the pipeline found; None before 0.1.27
    line_art: object | None = None  # the pipeline's ``ink.LineArt`` decision; None before 0.1.27
    # HxW bool: the ink the page prints; None before 0.1.28. In no region before 0.1.30; from then on, thin ink is in the
    # regions whose paint goes over it. From 0.1.35 also the thin dark marks printed in the faces found on a picture that
    # isn't line art, which lie in the regions around them. From 0.1.41 also the lettering in the lines of text found that
    # reads as ink, which lies in the regions around it.
    printed_ink: np.ndarray | None = None
    ink_gray: int = 0  # the gray the printed ink is in, 0 black to 255 white
    faces: list | None = None  # the faces the pipeline found in the picture (``faces.Face``); None before 0.1.33
    subject: np.ndarray | None = None  # HxW bool: the subject the pipeline found; None for versions that don't say
    # HxW bool: where a region may be half as large, each of its pixels counting twice towards min_region_area_px (the
    # faces found); None before 0.1.34, which held every region to min_region_area_px.
    detail: np.ndarray | None = None
    text: list | None = None  # the lines of text the pipeline found in the picture (``text.TextLine``); None before 0.1.40
    # HxW bool: inside the lines of text found, where the page prints their lettering as it looks; and HxW uint8 there, its
    # ink as ``outlines`` gives it, 0 solid in ``ink_gray``. None before 0.1.41, which printed no lettering.
    lettering_area: np.ndarray | None = None
    lettering: np.ndarray | None = None


def page_data_from_analysis(analysis) -> PageData:
    """Read the payload of ``generate(..., collect_analysis=True)``.

    Versions before 0.1.12 don't list the lines they draw; like the probe, their
    lines are rebuilt as the outlines of the drawn regions.
    """
    return PageData(
        source="analysis",
        region_id_map=analysis.region_id_map,
        region_color=analysis.region_color,
        palette_bgr=analysis.palette_bgr,
        legend_bgr=analysis.palette_bgr[: analysis.legend_size],
        min_region_area_px=analysis.min_region_area_px,
        regions=analysis.regions,
        labeled_region_ids={label.region_id for label in analysis.labels},
        label_font_sizes_px=[label.font_size for label in analysis.labels],
        label_boxes=[tuple(label.box) for label in analysis.labels],
        strokes=(
            analysis.strokes
            if hasattr(analysis, "strokes")
            else [outline_polyline(r.contour) for r in analysis.regions if len(r.contour)]
        ),
        outlines=analysis.outlines,
        leaders=getattr(analysis, "leaders", None),  # before 0.1.25 no number had a leader
        leader_labels=sum(getattr(label, "leader", None) is not None for label in analysis.labels),
        label_points=[label_point(label) for label in analysis.labels],
        ink_lines=getattr(analysis, "ink_lines", None),  # before 0.1.27 no version looked for ink lines
        line_art=getattr(analysis, "line_art", None),
        printed_ink=getattr(analysis, "printed_ink", None),  # before 0.1.28 no version printed ink
        ink_gray=int(getattr(analysis, "ink_gray", 0)),
        faces=getattr(analysis, "faces", None),  # before 0.1.33 no version looked for faces
        subject=getattr(analysis, "subject", None),
        detail=getattr(analysis, "detail", None),  # before 0.1.34 every region was held to one smallest size
        text=getattr(analysis, "text", None),  # before 0.1.40 no version looked for text
        lettering_area=getattr(analysis, "lettering_area", None),  # before 0.1.41 no version printed lettering
        lettering=getattr(analysis, "lettering", None),
    )


def label_point(label) -> tuple[int, float, float]:
    """(region id, x, y): where ``label`` numbers its region, its box's middle or the point its leader points at."""
    leader = getattr(label, "leader", None)
    if leader is not None:
        return label.region_id, float(leader[1][0]), float(leader[1][1])
    x0, y0, x1, y1 = label.box
    return label.region_id, (x0 + x1) / 2, (y0 + y1) / 2


def page_data_from_probe(captured: dict, size: tuple[int, int], render_module) -> PageData | None:
    """Rebuild page data from the stage calls of a version without the analysis payload.

    Relies on how those versions worked: ``generate`` passed the merge
    threshold to ``build_regions`` as its third argument, and ``render_page`` outlined every
    region it was given by drawing its contour as a polygon, and numbered
    exactly the regions with at least ``MIN_LABEL_RADIUS_PX`` of clearance, at
    a font size of that clearance times ``FONT_SIZE_RADIUS_RATIO``, clamped to
    ``MIN_FONT_SIZE``..``MAX_FONT_SIZE``, centered on the region's label point
    and kept on the page. The legend listed the drawn regions' colors, in
    quantizer order.
    """
    if not all(stage in captured for stage in ("quantize", "build_regions", "render_page")):
        return None
    w, h = size
    build_args, _build_kwargs, (region_id_map, region_color) = captured["build_regions"]
    regions = captured["render_page"][0][1]
    palette_bgr = captured["quantize"][2][1]

    def constant(name: str):
        return getattr(render_module, name, RENDER_DEFAULTS[name])

    labeled = [r for r in regions if r.interior_radius >= constant("MIN_LABEL_RADIUS_PX")]
    smallest, largest, ratio = constant("MIN_FONT_SIZE"), constant("MAX_FONT_SIZE"), constant("FONT_SIZE_RADIUS_RATIO")
    font_sizes = [int(max(smallest, min(largest, r.interior_radius * ratio))) for r in labeled]
    return PageData(
        source="probe",
        region_id_map=region_id_map,
        region_color=region_color,
        palette_bgr=palette_bgr,
        # Regions' own color_index is renumbered to legend order before rendering, so read their colors from the map's.
        legend_bgr=palette_bgr[sorted({int(region_color[r.region_id]) for r in regions})],
        min_region_area_px=int(build_args[2]),
        regions=regions,
        labeled_region_ids={r.region_id for r in labeled},
        label_font_sizes_px=font_sizes,
        # Regions' color_index is in legend order by the time render_page runs, so it gives each number's text.
        label_boxes=[
            label_box(str(r.color_index + 1), font_size, r.interior_point, (w, h)) for r, font_size in zip(labeled, font_sizes)
        ],
        strokes=[outline_polyline(r.contour) for r in regions if len(r.contour)],
        outlines=None,  # those versions report no layers; enclosure goes unscored for them
        leaders=None,
        leader_labels=0,  # those versions wrote every number inside its region
    )


def outline_polyline(contour) -> np.ndarray:
    """A region contour drawn as a polygon outline, as (x, y) points that return to the first one."""
    import numpy as np  # imported late in this module, after the measured version's package

    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    return np.vstack([points, points[:1]]) if len(points) >= 2 else points


def label_box(text: str, font_size: int, point, page_size: tuple[int, int]) -> tuple[float, float, float, float]:
    """The (x0, y0, x1, y1) box where ``render_page`` put a number.

    That is the number's text box in the default font, centered on ``point``
    and kept on the page.
    """
    from PIL import Image, ImageDraw, ImageFont  # imported late in this module, after the measured version's package

    left, top, right, bottom = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox(
        (0, 0), text, font=ImageFont.load_default(size=font_size)
    )
    tw, th = right - left, bottom - top
    x, y = point
    x0 = min(max(x - tw / 2, 0), page_size[0] - tw)
    y0 = min(max(y - th / 2, 0), page_size[1] - th)
    return (x0, y0, x0 + tw, y0 + th)


# A preset's page colored on a screen (from 1.0.16): "Medium-Screen" is Medium with no paper black and the color margin
# at most SCREEN_MARGIN_DE00, as the app's "Coloring on: Screen" asks; a version without a paper black gets the margin.
SCREEN_SUFFIX = "-Screen"  # not a slash: the preset is part of the case directory's name
SCREEN_MARGIN_DE00 = 2.5


# A preset's page made from a painter's own paints (from 1.0.19): "Medium-Paints24" is Medium with its colors chosen
# from a set of 24, ``synthetic_paints(24)``, as the app's "Colors from: My paints" does. From 1.0.21, "Medium-KitEarth"
# from the app's sample kit of that key (``paint_kits``), and either with "-Mix" after it with colors mixed from the
# paints too, as "Mix colors from my paints" does.
PAINTS_SUFFIX = re.compile(r"-(?:Paints(\d+)|Kit([A-Za-z]+))(-Mix)?$")


def synthetic_paints(count: int) -> tuple[tuple[str, tuple[int, int, int]], ...]:
    """A box of ``count`` paints spread over the sRGB gamut, as evenly as can be: from black, each next the color of a
    9-level sRGB grid farthest in CIELAB from every one taken (farthest-point sampling). Synthetic and the same every
    time, so a page made from it can be compared across versions."""
    import numpy as np

    from tessellatum.core.color import bgr_to_lab

    levels = np.linspace(0, 255, 9).round().astype(np.uint8)
    grid = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), -1).reshape(-1, 3)
    lab = bgr_to_lab(grid[:, ::-1])
    taken = [0]  # black
    nearest = ((lab - lab[0]) ** 2).sum(axis=1)
    while len(taken) < min(count, len(grid)):
        best = int(np.argmax(nearest))
        taken.append(best)
        nearest = np.minimum(nearest, ((lab - lab[best]) ** 2).sum(axis=1))
    return tuple((f"Paint {i + 1}", tuple(int(v) for v in grid[t])) for i, t in enumerate(taken))


def paints_of(preset: str) -> tuple[str, int | str | None, bool]:
    """The preset a name's page is made at; what paints it is made from: how many synthetic ones (an int), a sample
    kit's key (a str), or None for the picture's own colors; and whether colors are mixed from them too."""
    found = PAINTS_SUFFIX.search(preset)
    if found is None:
        return preset, None, False
    paints = int(found.group(1)) if found.group(1) is not None else found.group(2)
    return preset[: found.start()], paints, found.group(3) is not None


# How much a pixel outside the faces and subject counts toward its region's area, by the Background choice (2.0.12).
BACKGROUND_WEIGHTS = {"As is": 1, "Simpler": 0.5, "Simplest": 0.25, "Leave blank": 0.25}  # its sketch's, 2.0.63


def made_for_paper(preset: str) -> bool:
    """Whether a preset's page is meant to keep its colors apart as printed: not one colored on a screen, nor Max,
    which every version is compared at as it was."""
    return not preset.endswith(SCREEN_SUFFIX) and preset != "Max"


def preset_params(difficulty, name: str):
    """The difficulty parameters of preset ``name`` in the version whose ``difficulty`` module is given."""
    name, _paints, _mix = paints_of(name)
    if name.endswith(SCREEN_SUFFIX):
        params = preset_params(difficulty, name[: -len(SCREEN_SUFFIX)])
        screen = {}
        if hasattr(params, "palette_margin_de00"):  # from 0.1.49
            screen["palette_margin_de00"] = min(params.palette_margin_de00, SCREEN_MARGIN_DE00)
        if hasattr(params, "paper_black_lstar"):
            screen["paper_black_lstar"] = 0.0
        return dataclasses.replace(params, **screen)
    if name == "Max" and hasattr(difficulty, "finest_params"):
        return difficulty.finest_params()
    if name in EXTRA_PRESETS:
        return difficulty.DifficultyParams(**EXTRA_PRESETS[name])
    return difficulty.params_for_preset(name)


def asked_long_edge(asked: str, pipeline, image_bgr, params, paper=None) -> int:
    """The long edge a case asks the version measured for: a size in px, or for ``preview`` the size its app previews
    the page at -- from 0.1.56 its working size (``pipeline.working_long_edge``: where the level's brush is a few
    pixels across), before that 1100 px. ``pipeline`` is the version's ``tessellatum.core.pipeline``; ``paper``, if
    given, the sheet the page is made for (from 1.0.9). ``print`` is the size it lays the page out at to print, as the
    app exports it (``pipeline.export_long_edge``: 300 dpi on the paper from 1.0.10, at most the picture's own size
    before)."""
    if asked == "print":
        papers = () if paper is None else (paper,)
        return int(pipeline.export_long_edge(image_bgr, *papers))
    if asked != "preview":
        return int(asked)
    working_long_edge = getattr(pipeline, "working_long_edge", None)
    if working_long_edge is not None:
        if paper is not None:
            return int(working_long_edge(image_bgr, params, paper=paper))
        return int(working_long_edge(image_bgr, params))
    return int(getattr(pipeline, "PREVIEW_LONG_EDGE", 1100))


def page_limits(params, render_module) -> dict[str, float]:
    """What a page is held to: the brush, the smallest number and the colors' margin, as the version measured sets them.

    From 0.1.49 a page has its own: ``brush_mm`` and ``palette_margin_de00``
    are its difficulty's, ``label_floor_pt`` the default style's smallest
    number (the harness draws every page in that style). A version that
    doesn't set one is held to what every page had until then
    (``bench_metrics.PAINTABLE_WIDTH_MM``, ``LABEL_MIN_PT``,
    ``PALETTE_MIN_DE00``). ``render_module`` is the version's
    ``tessellatum.core.render``, or None.
    """
    import bench_metrics as bm  # imported late in this module, after the measured version's package

    style = getattr(render_module, "PageStyle", None)
    min_label_pt = getattr(style(), "min_label_pt", None) if style is not None else None
    return {
        "brush_mm": float(getattr(params, "min_width_mm", bm.PAINTABLE_WIDTH_MM)),
        "label_floor_pt": float(bm.LABEL_MIN_PT if min_label_pt is None else min_label_pt),
        "palette_margin_de00": float(getattr(params, "palette_margin_de00", bm.PALETTE_MIN_DE00)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--long-edge", required=True, help="a size in px, or 'preview' (see asked_long_edge)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--paper", default="A4", help="the sheet the page is made for and measured on (from 1.0.9)")
    parser.add_argument("--background", default="As is", help="the Background choice the page is made with (2.0.12)")
    parser.add_argument("--look", default="Colors", help="the Look the page is made in, and scored against (2.0.70)")
    parser.add_argument("--edges", default="Smooth", help="the Edges choice the page is made with (2.0.107)")
    parser.add_argument("--straightness", type=float, default=None, help="Edges: Straight's Straightness in mm")
    parser.add_argument("--make", default="Paint by numbers", help="the Make choice the page is made with (2.0.114)")
    parser.add_argument(
        "--stability",
        action="store_true",
        help="also make a page from each of the picture's small changes (bench_metrics.PERTURBATIONS) and score how "
        "much it differs from the page",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    src_dir = args.src.resolve()
    sys.path.insert(0, str(src_dir))

    start = time.perf_counter()
    import tessellatum
    from tessellatum.core import difficulty, pipeline

    import_s = time.perf_counter() - start

    if src_dir not in Path(tessellatum.__file__).resolve().parents:
        print("tessellatum was not imported from --src (is something shadowing it?)", file=sys.stderr)
        return 2

    import cv2
    import numpy as np
    from PIL import Image

    import bench_manifest
    import bench_metrics as bm

    if args.threads:
        cv2.setNumThreads(args.threads)

    params = preset_params(difficulty, args.preset)

    image_bgr = pipeline.load_image_bgr(args.image)
    long_edge = asked_long_edge(
        args.long_edge, pipeline, image_bgr, params, bm.print_size.PAPERS[args.paper] if args.paper != "A4" else None
    )
    image_info = bench_manifest.find_image(args.image)
    probe = Probe(pipeline)
    has_analysis = "collect_analysis" in inspect.signature(pipeline.generate).parameters
    has_vector = "vector" in inspect.signature(pipeline.generate).parameters
    page_options = {}
    if args.paper != "A4":
        from tessellatum.core.render import PageStyle

        if "paper" not in {field.name for field in dataclasses.fields(PageStyle)}:
            print(f"this version makes pages for A4 only, not {args.paper}", file=sys.stderr)
            return 2
        page_options["style"] = PageStyle(paper=args.paper)
    paper = bm.print_size.PAPERS[args.paper]
    _preset, paint_set, mix = paints_of(args.preset)
    if paint_set is not None:
        from tessellatum.core.pipeline import Handling

        fields = {field.name for field in dataclasses.fields(Handling)}
        if "paints" not in fields:
            print("this version makes pages from the picture's own colors only", file=sys.stderr)
            return 2
        if (mix and "mix_paints" not in fields) or (isinstance(paint_set, str) and "mix_paints" not in fields):
            print("this version has no sample kits nor mixed colors", file=sys.stderr)
            return 2
        if isinstance(paint_set, str):
            from tessellatum.core import paint_kits

            paints = paint_kits.kit(paint_set).paints
        else:
            paints = synthetic_paints(paint_set)
        page_options["handling"] = Handling(paints=paints, **({"mix_paints": True} if mix else {}))
    if args.background != "As is":
        from tessellatum.core.pipeline import Handling

        if "background" not in {field.name for field in dataclasses.fields(Handling)}:
            print("this version has no Background choice", file=sys.stderr)
            return 2
        page_options["handling"] = dataclasses.replace(
            page_options.get("handling", Handling()), background=args.background
        )
        use_models_folder()  # before the page is made, so its cut-out finds a downloaded model
    if args.look != "Colors":
        from tessellatum.core.pipeline import Handling

        if "look" not in {field.name for field in dataclasses.fields(Handling)}:
            print("this version has no Look", file=sys.stderr)
            return 2
        page_options["handling"] = dataclasses.replace(page_options.get("handling", Handling()), look=args.look)
    if args.edges != "Smooth":
        from tessellatum.core.pipeline import Handling

        if "edges" not in {field.name for field in dataclasses.fields(Handling)}:
            print("this version has no Edges", file=sys.stderr)
            return 2
        straight = {} if args.straightness is None else {"straightness_mm": args.straightness}
        page_options["handling"] = dataclasses.replace(
            page_options.get("handling", Handling()), edges=args.edges, **straight
        )

    if args.make != "Paint by numbers":
        from tessellatum.core.pipeline import Handling

        if "make" not in {field.name for field in dataclasses.fields(Handling)}:
            print("this version has no Make", file=sys.stderr)
            return 2
        page_options["handling"] = dataclasses.replace(page_options.get("handling", Handling()), make=args.make)

    def run_once(collect_analysis: bool = False, picture: np.ndarray | None = None, edge: int | None = None):
        """Make the page, of ``picture`` at ``edge`` px if given (a changed picture, for its stability)."""
        probe.reset()
        # A fresh copy per run, so a pipeline that caches work per image object
        # can't turn repeats into cache hits.
        fresh = (image_bgr if picture is None else picture).copy()
        options = {"collect_analysis": True, **page_options} if collect_analysis else dict(page_options)
        if has_vector and args.long_edge != "preview":
            options["vector"] = True  # an export is measured as its PDF lays it out (from 1.0.8)
        started = time.perf_counter()
        result = pipeline.generate(
            fresh,
            params,
            long_edge if edge is None else edge,
            progress_callback=lambda _pct: None,
            should_cancel=lambda: False,
            **options,
        )
        total = time.perf_counter() - started
        return result, {"total_s": total, "stages_s": dict(probe.timings)}

    warmup_runs = [run_once()[1] for _ in range(args.warmup)]
    runs = []
    page_hashes = set()
    for _ in range(max(1, args.repeats)):
        result, timing = run_once()
        runs.append(timing)
        page_hashes.add(hashlib.sha1(result.page.tobytes()).hexdigest())
    peak_rss_mb = _peak_rss_mb()  # before scoring, which allocates plenty of its own

    totals = [r["total_s"] for r in runs]
    stage_names = [name for name in PROBED_STAGES if all(name in r["stages_s"] for r in runs)]
    median_stages = {name: statistics.median(r["stages_s"][name] for r in runs) for name in stage_names}
    median_stages["other"] = statistics.median(
        r["total_s"] - sum(r["stages_s"].get(name, 0.0) for name in stage_names) for r in runs
    )

    reference = bm.reference_resize(image_bgr, long_edge)
    if args.look != "Colors":
        # The page is made of the picture in its look, and scored against that: in colors, a gray page is all error.
        from tessellatum.core import looks

        reference = looks.apply(args.look, reference)
    h, w = reference.shape[:2]
    if has_analysis:
        # The timed runs leave analysis off, as the app does; one more run collects it.
        result = run_once(collect_analysis=True)[0]
        page_hashes.add(hashlib.sha1(result.page.tobytes()).hexdigest())
        page_data = page_data_from_analysis(result.analysis)
    else:  # from the stage calls of the last measured run
        render_module = sys.modules.get("tessellatum.core.render")
        page_data = page_data_from_probe(probe.captured, (w, h), render_module)

    print_scale = bm.print_size.print_scale(result.page.size, paper)
    page_rgb = np.asarray(result.page.convert("RGB"))
    limits = page_limits(params, sys.modules.get("tessellatum.core.render"))
    quality: dict[str, float | int | None] = {
        "colors_used": int(result.num_colors_used),
        "regions": int(result.num_regions),
        "ink_fraction": bm.ink_fraction(page_rgb),
        **limits,
    }
    if getattr(result, "mixes", None):  # from 1.0.21: how many of the legend's colors are mixed from the paints
        quality["mixed_colors"] = sum(lines is not None for lines in result.mixes)

    args.out.mkdir(parents=True, exist_ok=True)
    result.page.save(args.out / "page.png")
    face_features = None
    found_faces = face_matches = None
    found_text = text_matches = None
    ocr = text_blocks = None

    if page_data is not None:
        painted = bm.paint(
            page_data.region_id_map,
            page_data.region_color,
            page_data.palette_bgr,
            page_data.printed_ink,
            page_data.ink_gray,
            page_data.lettering,
            page_data.lettering_area,
        )
        painting = bm.painting_at(painted, (w, h))
        quality.update(bm.fidelity(reference, painting))
        quality.update(bm.vivid_fidelity(reference, painting))
        # Weighed as the version's pipeline weighs a region (its faces' and subject's weight from 0.1.34, 2 until it was a
        # setting), and as the Background choice the page was made with.
        quality["undersized_regions"] = bm.count_undersized(
            page_data.region_id_map, page_data.min_region_area_px, page_data.detail,
            getattr(params, "detail_weight", 2), BACKGROUND_WEIGHTS[args.background],
        )
        # The share of the area to paint, the regions: what the page prints, line art's ink, carries no number, but its
        # thin parts lie in the regions whose paint goes over them (from 0.1.30).
        quality.update(
            bm.label_coverage(page_data.regions, page_data.labeled_region_ids, int((page_data.region_id_map >= 0).sum()))
        )
        quality.update(bm.unlabeled_regions(page_data.region_id_map, page_data.labeled_region_ids))
        brush_px = print_scale.mm_to_px(limits["brush_mm"])
        # What the brush can't reach, but for the corners' points it fills with its own (from 0.1.50).
        corners = bm.corner_tips(page_data.region_id_map, brush_px)
        slivers = bm.sliver_mask(page_data.region_id_map, brush_px) & ~corners
        quality["sliver_area_fraction"] = float(slivers.mean()) if slivers.size else 0.0
        quality["corner_tip_fraction"] = float(corners.mean()) if corners.size else 0.0
        # Pieces a glazier could not cut (from 2.0.114): a deep inside curve or a ring, by the default cutting rules, on any
        # page, so a page made as Stained glass is judged against the one that is not (a version without glass has none).
        try:
            from tessellatum.core import glass as glass_module
        except ImportError:
            glass_module = None
        if glass_module is not None:
            rules = glass_module.rules_for(
                400.0 * print_scale.px_per_mm**2, print_scale.px_per_mm, 0.5
            )
            pieces = int(len(np.unique(page_data.region_id_map[page_data.region_id_map >= 0])))
            failing = int(len(glass_module.failing_pieces(page_data.region_id_map, rules)))
            quality["uncuttable_pieces"] = failing
            quality["uncuttable_fraction"] = failing / pieces if pieces else 0.0
        quality.update(
            bm.band_regions(page_data.region_id_map, print_scale.mm_to_px(bm.BAND_WIDTH_BRUSHES * limits["brush_mm"]))
        )
        quality.update(label_scores(page_data, print_scale, limits["label_floor_pt"]))
        # How hard the page is to paint, as the app scores it (from 2.0.39; it only informs).
        quality.update(difficulty_scores(page_data, print_scale, quality["colors_used"]))
        quality.update(bm.compactness_stats(page_data.region_id_map))
        quality.update(bm.boundary_lines(page_data.region_id_map, page_data.strokes, printed=page_data.printed_ink))
        quality.update(
            bm.enclosure(page_data.region_id_map, page_data.outlines)
            if page_data.outlines is not None
            else dict.fromkeys(ENCLOSURE_KEYS)
        )
        quality["same_color_boundary_fraction"] = bm.same_color_boundary_share(
            page_data.region_id_map, page_data.region_color
        )
        quality["jaggedness"] = bm.jaggedness(
            page_data.strokes, page_data.region_id_map, print_scale.mm_to_px(bm.JAGGEDNESS_SMOOTHING_MM)
        )
        source = bm.fit_to(reference, page_data.region_id_map.shape[::-1])
        # Fidelity as the eye sees the page from SCIELAB_VIEWING_MM away (from 1.0.16; it only informs).
        seen_de = bm.scielab_map(source, painted, bm.px_per_degree(print_scale.px_per_mm))
        quality["scielab_de00_mean"] = float(seen_de.mean())
        edges = bm.source_edges(source, print_scale.mm_to_px(bm.EDGE_SMOOTHING_MM))
        quality.update(
            bm.edge_alignment(
                page_data.region_id_map, edges, print_scale.mm_to_px(bm.EDGE_TOLERANCE_MM), page_data.printed_ink
            )
        )
        quality.update(bm.palette_separation(page_data.legend_bgr, limits["palette_margin_de00"]))
        quality.update(
            # Judged on one paper for every version and setting, bench_metrics.PAPER_BLACK_LSTAR (from 1.0.16).
            bm.printed_separation(page_data.legend_bgr, limits["palette_margin_de00"])
        )
        quality["made_for_paper"] = made_for_paper(args.preset)
        # The printed target is held by the pairs the pipeline holds to it (from 2.0.10): line art keeps the artist's own
        # colors, and a photograph's faces and subject keep the screen's margin (palette-focus D-004).
        drawn_from_ink = page_data.line_art is not None and getattr(page_data.line_art, "is_line_art", False)
        if drawn_from_ink:
            quality.update({"printed_min_de00_held": None, "kept_pairs": None})
        else:
            kept = bm.kept_for_detail(
                page_data.region_id_map, page_data.region_color, page_data.detail, len(page_data.legend_bgr)
            )
            quality.update(bm.printed_held_min(page_data.legend_bgr, kept))
        # Line art is scored against the image's manifest entry: its flat colors, and its ink lines if it has ink colors.
        flat_colors, ink_colors = (
            np.array(getattr(image_info, name, ()), dtype=np.uint8).reshape(-1, 3)[:, ::-1]  # the manifest's are RGB
            for name in ("flat_colors", "ink_colors")
        )
        quality.update(
            bm.flat_color_match(
                flat_colors, page_data.legend_bgr, getattr(params, "num_colors", None), limits["palette_margin_de00"]
            )
        )
        # Whether those colors are the file's own: a scan's are cluster centers, some of them colors its fills hardly
        # hold, so its flat colors are reported but not held to their target (see bench_report).
        exact_colors = bool(getattr(image_info, "exact_colors", False))
        quality["flat_color_reference_exact"] = exact_colors if len(flat_colors) else None
        quality.update(dict.fromkeys(LINE_ART_KEYS + PRINTED_INK_KEYS))
        ink = None
        if len(flat_colors) and len(ink_colors):
            ink_width_px = print_scale.mm_to_px(bm.INK_MAX_WIDTH_MM)
            ink_tolerance_px = print_scale.mm_to_px(bm.INK_LINE_TOLERANCE_MM)
            ink_colored = bm.source_ink_colored(source, flat_colors, ink_colors)
            ink = ink_colored & bm.sliver_mask(ink_colored.astype(np.int32), ink_width_px)  # bm.source_ink
            quality.update(bm.ink_line_match(page_data.strokes, ink, ink_tolerance_px, page_data.printed_ink))
            quality.update(bm.tube_regions(page_data.region_id_map, ink, ink_width_px, page_data.printed_ink))
            if page_data.printed_ink is not None:
                quality.update(bm.printed_ink_match(page_data.printed_ink, ink, ink_tolerance_px, ink_colored))
        quality.update(found_ink_scores(page_data, ink, image_info, print_scale))
        # Faces are scored inside the manifest's face boxes, and on whether their features survive on the page.
        quality.update(dict.fromkeys(FACE_KEYS))
        annotations = image_info.scaled_to(source.shape[1::-1]) if image_info else None
        # Gradients, such as a sky, should break into broad bands a brush can paint: slivers inside the manifest's
        # gradient areas.
        gradients = annotations.areas_of("gradient") if annotations else ()
        quality.update(bm.gradient_slivers(slivers, [_xywh(area.box) for area in gradients]))
        # The picture's subject should get more of the page's detail than its background, and be painted closely.
        quality.update(dict.fromkeys(SUBJECT_KEYS))
        subjects = annotations.subjects if annotations else ()
        quality.update(found_subject_scores(page_data, args.image))
        quality.update(cutout_scores(pipeline, image_bgr, page_data.region_id_map.shape, args.image))
        if subjects:
            subject = bm.outline_pixels(page_data.region_id_map.shape, [s.outline for s in subjects])
            quality.update(bm.subject_detail(page_data.region_id_map, subject, print_scale.px_per_mm))
            quality.update(bm.subject_fidelity(source, painted, subject))
            quality["subject_scielab_de00_mean"] = float(seen_de[subject].mean()) if subject.any() else None
        faces = annotations.faces if annotations else ()
        quality.update(exact_subject_scores(source, painted, args.image, [_xywh(face.box) for face in faces]))
        quality.update(leave_blank_scores(result, args.background, image_info))
        if faces:
            quality.update(bm.face_fidelity(source, painted, [_xywh(face.box) for face in faces]))
            quality.update(
                bm.face_regions(page_data.region_id_map, [_xywh(face.box) for face in faces], print_scale.px_per_mm)
            )
            features = [feature for face in faces for feature in face.features]
            feature_boxes = [_xywh(feature.box) for feature in features]
            scores = bm.feature_survival(
                feature_boxes,
                page_data.region_id_map,
                {region.region_id for region in page_data.regions},
                page_data.strokes,
                edges,
                print_scale.mm_to_px(bm.EDGE_TOLERANCE_MM),
                printed=page_data.printed_ink,
            )
            quality.update(bm.lost_features(scores))
            quality["labels_on_features"] = bm.labels_on_boxes(page_data.label_boxes, feature_boxes) if features else None
            face_features = [{"part": feature.part, **score} for feature, score in zip(features, scores)]
        face_quality, found_faces, face_matches = found_face_scores(page_data, faces)
        quality.update(face_quality)
        quality["background_regions"] = background_region_count(page_data, faces)
        # Text is read by OCR inside the manifest's text boxes, on the source, the page and the painting.
        blocks = annotations.text if annotations else ()
        reader = bm.text_reader() if blocks else None
        ocr = reader.name if reader else None
        layers = {"source": source, "page": np.ascontiguousarray(page_rgb[:, :, ::-1]), "painting": painted}
        text_quality, text_blocks = text_scores(blocks, layers, page_data.label_boxes, reader)
        quality.update(text_quality)
        found_text_quality, found_text, text_matches = found_text_scores(page_data, blocks)
        quality.update(found_text_quality)
        Image.fromarray(np.ascontiguousarray(painted[:, :, ::-1])).save(args.out / "painted.png")
        np.savez_compressed(args.out / "regions.npz", region_id_map=page_data.region_id_map)

    stability = None
    if args.stability:
        if page_data is None or page_data.source != "analysis":
            print("this version's pages can't be read for their stability (no analysis)", file=sys.stderr)
            return 2
        stability = []
        asked_paper = bm.print_size.PAPERS[args.paper] if args.paper != "A4" else None
        for change in bm.PERTURBATIONS:  # untimed, one page each, made as the case's page is
            changed = bm.perturb(image_bgr, change)
            other = run_once(True, changed, asked_long_edge(args.long_edge, pipeline, changed, params, asked_paper))[0]
            other_data = page_data_from_analysis(other.analysis)
            stability.append(
                bm.stability_change(
                    page_data.region_id_map,
                    image_bgr.shape[:2],
                    int(result.num_regions),
                    page_data.legend_bgr,
                    other_data.region_id_map,
                    changed.shape[:2],
                    int(other.num_regions),
                    other_data.legend_bgr,
                    change,
                )
            )
        quality.update(bm.stability_scores(stability))

    case = {
        "case": args.out.name,
        "image": args.image.name,
        "preset": args.preset,
        "params": dataclasses.asdict(params),
        "long_edge": long_edge,
        # How it was asked for: a size, or "preview" (see asked_long_edge).
        "asked_long_edge": args.long_edge if args.long_edge in ("preview", "print") else int(args.long_edge),
        "status": "ok",
        "version": getattr(tessellatum, "__version__", "unknown"),
        "output_size": [result.page.width, result.page.height],
        "source_size": [int(image_bgr.shape[1]), int(image_bgr.shape[0])],
        "print": {
            "landscape": print_scale.landscape,
            "printed_size_mm": list(print_scale.printed_size_mm),
            "px_per_mm": print_scale.px_per_mm,
            "dpi": print_scale.dpi,
        },
        "import_s": import_s,
        "first_run_s": (warmup_runs or runs)[0]["total_s"],
        "median_total_s": statistics.median(totals),
        "min_total_s": min(totals),
        "median_stages_s": median_stages,
        "warmup_runs": warmup_runs,
        "runs": runs,
        "deterministic": len(page_hashes) == 1,
        "page_sha1": sorted(page_hashes)[0],
        "peak_rss_mb": peak_rss_mb,
        "scored_from": page_data.source if page_data else None,
        "quality": quality,
        # Whether the pipeline took the picture for line art, and the measures that decided it; None before 0.1.27.
        "line_art": dataclasses.asdict(page_data.line_art) if page_data and page_data.line_art is not None else None,
        "face_features": face_features,  # each annotated feature's part and feature_survival score
        "found_faces": found_faces,  # the faces the pipeline found, on the page: box, score, detector
        "face_matches": face_matches,  # each annotated face's kind and its best face found (found_faces_match)
        "ocr": ocr,  # the OCR engine and version that read the text, None without text or without the engine
        "text_blocks": text_blocks,  # each annotated text block's string, and what OCR read on each layer
        "found_text": found_text,  # the lines of text the pipeline found, on the page: box corners, score
        "text_matches": text_matches,  # each annotated text block's string and how much of its box is text found
        # With --stability, how the page of each small change to the picture differs from it (stability_change).
        "stability": stability,
    }
    (args.out / "case.json").write_text(json.dumps(case, indent=2), encoding="utf-8")
    return 0


def difficulty_scores(page_data: PageData, scale, colors: int) -> dict:
    """The page's difficulty as the app's page facts score it (``core/page_facts.py``): the score, 1 to 10, and the
    value it is rounded from, 0 to 1. ``scale`` is the page's ``print_size.PrintScale``."""
    import numpy as np

    import bench_metrics as bm  # imported late in this module, after the measured version's package

    ids = page_data.region_id_map
    areas = np.bincount(ids[ids >= 0].ravel()) / scale.px_per_mm**2
    found = bm.page_facts.difficulty(colors, areas, page_data.leader_labels)
    return {"difficulty_score": found.score, "difficulty_value": found.value}


def label_scores(page_data: PageData, scale, min_pt: float) -> dict:
    """The quality fields about the numbers: how large they print, what is drawn through them, and how many have a leader.

    ``scale`` is the page's ``print_size.PrintScale``, ``min_pt`` the smallest its numbers should print.
    """
    import bench_metrics as bm  # imported late in this module, after the measured version's package

    quality = bm.label_sizes(page_data.label_font_sizes_px, scale, min_pt)
    quality.update(bm.label_clearance(page_data.label_boxes, page_data.outlines, page_data.leaders))
    quality["leader_labels"] = page_data.leader_labels
    if page_data.outlines is not None and page_data.label_points is not None:
        # The regions pinched into sides that read as separate regions, and their sides with no number (from 1.0.6).
        quality.update(
            bm.unnumbered_sides(
                page_data.region_id_map, page_data.outlines, page_data.label_points,
                scale.mm_to_px(bm.SIDE_NECK_MM), page_data.min_region_area_px,
            )
        )
    return quality


def found_ink_scores(page_data: PageData, ink, image_info, scale) -> dict:
    """The quality fields about the ink lines the pipeline found, against the artwork's own.

    ``ink`` is ``bench_metrics.source_ink``'s mask where the image is line art
    (its manifest entry has flat and ink colors), else None; ``scale`` is the
    page's ``print_size.PrintScale``. ``ink_found_fraction`` is the share of
    the page found to be ink lines, and ``stray_ink_fraction`` the same share on
    a picture that isn't line art, where every pixel found is a mistake. On line
    art, ``ink_found_*`` are ``bench_metrics.found_ink_match``, and
    ``ink_reference_exact`` whether the manifest's colors are the file's own, so
    that ``source_ink`` finds every ink line (for scans they are cluster centers,
    and it misses much of the line work). Versions that don't look for ink lines
    get None throughout.
    """
    import bench_metrics as bm  # imported late in this module, after the measured version's package

    quality = {"ink_found_fraction": None, "stray_ink_fraction": None, **dict.fromkeys(FOUND_INK_KEYS)}
    found = page_data.ink_lines
    if found is None:
        return quality
    quality["ink_found_fraction"] = int(found.sum()) / found.size
    if ink is None:
        quality["stray_ink_fraction"] = quality["ink_found_fraction"]
        return quality
    quality.update(bm.found_ink_match(found, ink, scale.mm_to_px(bm.INK_LINE_TOLERANCE_MM)))
    quality["ink_reference_exact"] = bool(image_info.exact_colors)
    return quality


def subject_mask_path(image: Path) -> Path:
    """Where ``image``'s exact subject mask is kept, if it has one (see make_subject_masks.py)."""
    return image.parent / "subjects" / f"{image.stem}.png"


def found_subject_scores(page_data: PageData, image: Path) -> dict:
    """The subject the pipeline found against ``image``'s exact mask, scaled to the page (``bm.subject_mask_match``)."""
    import cv2

    import bench_metrics as bm  # imported late in this module, after the measured version's package

    path = subject_mask_path(image)
    if page_data.subject is None or not path.exists():
        return dict.fromkeys(FOUND_SUBJECT_KEYS)
    reference = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = page_data.subject.shape
    reference = cv2.resize(reference, (w, h), interpolation=cv2.INTER_NEAREST)
    return bm.subject_mask_match(page_data.subject, reference)


def exact_subject_scores(source, painted, image: Path, face_boxes) -> dict:
    """The painting against the source on ``image``'s exact subject mask, its sure pixels, and on the faces' boxes
    (``face_boxes``, at the page's size) within it (``EXACT_SUBJECT_KEYS``); None throughout without a mask."""
    import cv2

    import bench_metrics as bm  # imported late in this module, after the measured version's package

    scores = dict.fromkeys(EXACT_SUBJECT_KEYS)
    path = subject_mask_path(image)
    if not path.exists():
        return scores
    h, w = source.shape[:2]
    reference = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
    sure = reference == bm.MASK_SUBJECT
    subject = bm.subject_fidelity(source, painted, sure)
    scores["subject_exact_de00_mean"], scores["subject_exact_ssim"] = subject["subject_de00_mean"], subject["subject_ssim"]
    if face_boxes:
        faces = bm.face_fidelity(source, painted, face_boxes, within=sure)
        scores["face_subject_de00_mean"], scores["face_subject_ssim"] = faces["face_de00_mean"], faces["face_ssim"]
    return scores


def leave_blank_scores(result, background: str, image_info) -> dict:
    """``LEAVE_BLANK_KEYS`` for a page made with Background ``background`` (``result``, a ``GeneratedPage``), of the
    image ``image_info`` describes (None without a manifest entry)."""
    scores = dict.fromkeys(LEAVE_BLANK_KEYS)
    if background != "Leave blank":
        return scores
    model = getattr(result, "model", None)
    scores["left_blank"] = bool(getattr(model, "left_blank", False))
    scores["blank_notice"] = getattr(result, "notice", None)
    expected = getattr(image_info, "leave_blank", None)
    if expected is not None:
        scores["leave_blank_miss"] = int(scores["left_blank"] != expected)
    return scores


def use_models_folder() -> None:
    """Look for downloaded models in the app's models folder too, as the app and its command line do at start: a page
    made with ``pipeline.generate`` alone looks only in the resources until a folder is set. Nothing in a version
    without downloadable models."""
    try:
        from tessellatum.core import models
    except ImportError:
        return
    if models.user_folder() is None:
        from tessellatum.app.datadir import models_folder

        models.set_user_folder(models_folder())


def cutout_scores(pipeline, image_bgr, page_shape: tuple[int, int], image: Path) -> dict:
    """The subject cut out for Leave blank (``pipeline.detect_cutout``) against ``image``'s exact mask, on a page of
    ``page_shape`` (height, width), as ``found_subject_scores`` scores the subject found; None throughout without a
    mask, in a version without the cut-out, or where its model isn't here (looked for as the app does)."""
    import cv2
    import numpy as np

    import bench_metrics as bm  # imported late in this module, after the measured version's package

    none = dict.fromkeys(CUTOUT_KEYS)
    path = subject_mask_path(image)
    if not path.exists() or not hasattr(pipeline, "detect_cutout"):
        return none
    from tessellatum.core import subject

    use_models_folder()
    if not subject.cutout_available():
        return none
    h, w = page_shape
    found = pipeline.detect_cutout(image_bgr, np.empty((h, w, 3), dtype=np.uint8))
    reference = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_NEAREST)
    return {key.replace("found", "cutout"): value for key, value in bm.subject_mask_match(found, reference).items()}


def found_face_scores(page_data: PageData, faces) -> tuple[dict, list | None, list | None]:
    """The quality fields about the faces the pipeline found, the faces as ``case.json`` lists them, and their matches.

    ``faces`` are the manifest's faces at the page's size. ``faces_found``
    counts the faces found, ``stray_faces`` those on no annotated face, and
    ``face_found_recall`` is the share of annotated faces found, None without
    any (``bench_metrics.found_faces_match``); the matches give each annotated
    face's kind and best face found. Versions that don't look for faces get
    None throughout.
    """
    import bench_metrics as bm  # imported late in this module, after the measured version's package

    if page_data.faces is None:
        return dict.fromkeys(FOUND_FACE_KEYS), None, None
    found = [{"box": [float(v) for v in face.box], "score": face.score, "detector": face.detector} for face in page_data.faces]
    match = bm.found_faces_match([face["box"] for face in found], [_xywh(face.box) for face in faces])
    quality = {
        "faces_found": len(found),
        "face_found_recall": match["face_found_recall"],
        "stray_faces": match["stray_faces"],
    }
    matches = [{"kind": face.kind, **scores} for face, scores in zip(faces, match["matches"])] if faces else None
    return quality, found, matches


def found_text_scores(page_data: PageData, blocks) -> tuple[dict, list | None, list | None]:
    """The quality fields about the lines of text the pipeline found, the lines as ``case.json`` lists them, and the blocks.

    ``blocks`` are the manifest's text blocks at the page's size.
    ``text_lines_found`` counts the lines found; ``text_found_recall`` is the
    share of the blocks' pixels in text found, None without blocks, and
    ``stray_text_lines`` the lines found on a picture without blocks, None with
    them (``bench_metrics.found_text_match``). The blocks give each one's
    string and the share of its box in text found. Versions that don't look
    for text get None throughout.
    """
    import bench_metrics as bm  # imported late in this module, after the measured version's package

    if page_data.text is None:
        return dict.fromkeys(FOUND_TEXT_KEYS), None, None
    found = [{"quad": [[float(x), float(y)] for x, y in line.quad], "score": float(line.score)} for line in page_data.text]
    boxes = [_xywh(block.box) for block in blocks]
    match = bm.found_text_match([line["quad"] for line in found], boxes, page_data.region_id_map.shape)
    quality = {
        "text_lines_found": len(found),
        "text_found_recall": match["text_found_recall"],
        "stray_text_lines": match["stray_text_lines"],
    }
    matches = [{"string": block.string, "cover": cover} for block, cover in zip(blocks, match["covers"])] if blocks else None
    return quality, found, matches


def background_region_count(page_data: PageData, faces) -> int:
    """The regions away from every face: those with no pixel in a face box, annotated or found.

    ``faces`` are the manifest's faces at the page's size. The faces the
    pipeline found count too, because they are where it spends more detail,
    and a detector's box can reach past the annotated face.
    """
    import bench_metrics as bm  # imported late in this module, after the measured version's package

    boxes = [_xywh(face.box) for face in faces] + [tuple(face.box) for face in page_data.faces or ()]
    return bm.background_regions(page_data.region_id_map, boxes)


def text_scores(blocks, layers: dict, label_boxes, reader) -> tuple[dict, list | None]:
    """The text fields of a case's quality, and what OCR read in each block.

    ``blocks`` are the manifest's text blocks at output size, ``layers`` the
    images to read them on (named as the ``text_cer_`` fields), and ``reader``
    the OCR engine (``bench_metrics.text_reader``). Without blocks every field is
    None; without a reader only ``labels_on_text`` is scored, and no block's
    reading is returned.
    """
    import bench_metrics as bm  # imported late in this module, after the measured version's package

    quality = dict.fromkeys(TEXT_KEYS)
    if not blocks:
        return quality, None
    boxes = [_xywh(block.box) for block in blocks]
    quality["labels_on_text"] = bm.labels_on_boxes(label_boxes, boxes)
    if reader is None:
        return quality, None
    scores = bm.text_legibility(layers, [(box, block.string, block.rotation) for box, block in zip(boxes, blocks)], reader)
    quality.update({f"text_cer_{name}": cer for name, cer in scores["cer"].items()})
    return quality, scores["blocks"]


def _xywh(box) -> tuple[int, int, int, int]:
    """A manifest box as (x, y, width, height)."""
    return (box.x, box.y, box.w, box.h)


def _peak_rss_mb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return None
            return counters.PeakWorkingSetSize / 2**20

        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == "darwin" else peak / 1024
    except Exception:  # noqa: BLE001 - memory stats are nice-to-have
        return None


if __name__ == "__main__":
    sys.exit(main())
