"""The benchmark case runner scores the pipeline's analysis payload, or what its stage probe captures for older versions."""

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

import bench_case  # noqa: E402
import bench_metrics as bm  # noqa: E402
from tessellatum.core import difficulty, pipeline, render  # noqa: E402

from difficulty_levels import MIDDLE  # noqa: E402

SAMPLES = Path(__file__).resolve().parent / "sample_images"


def test_the_probe_times_the_vote_that_settles_a_picture_s_edges(sample_image_bgr, monkeypatch):
    for name in bench_case.PROBED_STAGES:
        monkeypatch.setattr(pipeline, name, getattr(pipeline, name))  # undoes the probe's wrapping afterwards
    probe = bench_case.Probe(pipeline)
    pipeline.clear_cache()
    pipeline.generate(sample_image_bgr, MIDDLE, long_edge=200)
    pipeline.clear_cache()
    assert {"build_regions", "smooth_regions", "extract_regions"} <= probe.timings.keys()


def test_probe_fallback_reads_the_same_page_data_as_the_analysis(speckled_image_bgr, monkeypatch):
    for name in bench_case.PROBED_STAGES:
        monkeypatch.setattr(pipeline, name, getattr(pipeline, name))  # undoes the probe's wrapping afterwards
    probe = bench_case.Probe(pipeline)
    params = difficulty.DifficultyParams(num_colors=3, min_region_area_mm2=480.0, blur_sigma=0.0)

    result = pipeline.generate(speckled_image_bgr, params, long_edge=80, collect_analysis=True)
    from_analysis = bench_case.page_data_from_analysis(result.analysis)
    from_probe = bench_case.page_data_from_probe(probe.captured, result.page.size, render)

    assert (from_analysis.source, from_probe.source) == ("analysis", "probe")
    # The analysis numbers colors legend first, the probe sees quantizer order; the painting is the same.
    assert not np.array_equal(from_analysis.region_color, from_probe.region_color)
    np.testing.assert_array_equal(from_analysis.region_id_map, from_probe.region_id_map)
    np.testing.assert_array_equal(
        bm.paint(from_analysis.region_id_map, from_analysis.region_color, from_analysis.palette_bgr),
        bm.paint(from_probe.region_id_map, from_probe.region_color, from_probe.palette_bgr),
    )
    assert from_analysis.min_region_area_px == from_probe.min_region_area_px
    # Where regions may be half as large: the faces found and the subject, here the subject alone (the speckles fill the
    # picture); versions without it held every region to one size.
    assert from_analysis.detail is result.analysis.detail
    assert result.analysis.faces == [] and np.array_equal(from_analysis.detail, result.analysis.subject)
    assert from_probe.detail is None
    assert [r.region_id for r in from_analysis.regions] == [r.region_id for r in from_probe.regions]
    # So are the numbers: the payload numbers every region, clear of the lines, while the rebuild numbers only the
    # regions those versions did, where they put them (see test_probe_fallback_rebuilds_font_sizes_without_the_render_module).
    assert from_analysis.labeled_region_ids == {r.region_id for r in from_analysis.regions}
    assert from_probe.labeled_region_ids <= from_analysis.labeled_region_ids
    assert (from_analysis.leaders.shape, from_probe.leaders) == (from_analysis.region_id_map.shape, None)
    # Lines are the exception: the payload reports one per boundary, while the
    # rebuild can only assume what the versions it is there for did, which is to
    # outline every region. The payload is what scoring uses when it has one.
    assert len(from_probe.strokes) == len(from_analysis.regions) < len(from_analysis.strokes)
    for rebuilt, region in zip(from_probe.strokes, from_probe.regions):
        np.testing.assert_array_equal(rebuilt[:-1], region.contour.reshape(-1, 2))
    # Both read the legend's colors in legend order, without the specks' color, which no drawn region has.
    np.testing.assert_array_equal(from_analysis.legend_bgr, from_probe.legend_bgr)
    assert len(from_probe.legend_bgr) == result.num_colors_used < len(from_probe.palette_bgr)
    assert [tuple(color) for color in from_probe.legend_bgr[:, ::-1].tolist()] == result.palette_rgb


def test_label_scores_read_the_leaders_ink_and_count_the_numbers_with_a_leader():
    lines = np.full((40, 60), 255, dtype=np.uint8)
    leaders = lines.copy()
    leaders[12:16, 15] = 100  # another number's leader, drawn through the first number
    labels = [
        SimpleNamespace(region_id=0, text="1", font_size=20, box=(10, 10, 20, 18), leader=None),
        SimpleNamespace(region_id=1, text="2", font_size=20, box=(30, 10, 40, 18), leader=((29.0, 14.0), (25.0, 14.0))),
    ]
    analysis = SimpleNamespace(
        region_id_map=np.zeros((40, 60), dtype=np.int32),
        region_color=np.zeros(2, dtype=np.int32),
        palette_bgr=np.zeros((2, 3), dtype=np.uint8),
        legend_size=2,
        min_region_area_px=4,
        regions=[],
        labels=labels,
        strokes=[],
        outlines=lines,
        leaders=leaders,
    )

    scores = bench_case.label_scores(
        bench_case.page_data_from_analysis(analysis), bm.print_size.print_scale((60, 40)), bm.LABEL_MIN_PT
    )

    assert (scores["labels_on_lines"], scores["overlapping_labels"], scores["leader_labels"]) == (1, 0, 1)


def test_a_page_is_held_to_its_own_brush_smallest_number_and_color_margin():
    realistic = bench_case.page_limits(difficulty.params_for_preset("Realistic"), render)
    assert realistic == {"brush_mm": 0.5, "label_floor_pt": 3.0, "palette_margin_de00": 4.0}
    assert bench_case.page_limits(difficulty.finest_params(), render) == {
        "brush_mm": 3.0, "label_floor_pt": 3.0, "palette_margin_de00": 10.0
    }
    # A version that sets none of them: what every page had until then.
    old = SimpleNamespace(num_colors=20, min_region_area_mm2=40.0, blur_sigma=2.5)
    assert bench_case.page_limits(old, None) == {"brush_mm": 3.0, "label_floor_pt": 6.0, "palette_margin_de00": 10.0}
    assert bench_case.page_limits(old, SimpleNamespace(PageStyle=lambda: SimpleNamespace(line_width_mm=0.3)))[
        "label_floor_pt"
    ] == 6.0


def test_background_regions_leave_out_the_regions_on_any_face_annotated_or_found():
    ids = np.repeat(np.arange(4, dtype=np.int32), 5)[None, :].repeat(10, axis=0)  # four regions, 5 columns each
    analysis = SimpleNamespace(
        region_id_map=ids,
        region_color=np.zeros(4, dtype=np.int32),
        palette_bgr=np.zeros((1, 3), dtype=np.uint8),
        legend_size=1,
        min_region_area_px=4,
        regions=[],
        labels=[],
        strokes=[],
        outlines=None,
        faces=[SimpleNamespace(box=(15.2, 1.0, 2.0, 2.0))],  # found on region 3
    )
    annotated = [SimpleNamespace(box=SimpleNamespace(x=6, y=0, w=2, h=3))]  # on region 1

    page_data = bench_case.page_data_from_analysis(analysis)

    assert bench_case.background_region_count(page_data, annotated) == 2
    assert bench_case.background_region_count(page_data, []) == 3
    page_data.faces = None  # a version that doesn't look for faces
    assert bench_case.background_region_count(page_data, annotated) == 3
    assert bench_case.background_region_count(page_data, []) == 4


def test_probe_fallback_rebuilds_font_sizes_without_the_render_module():
    dot = np.array([[[2, 3]]], dtype=np.int32)
    regions = [
        SimpleNamespace(region_id=i, interior_radius=radius, contour=dot, color_index=0, interior_point=point)
        for i, (radius, point) in enumerate([(5.0, (100, 100)), (9.0, (100, 100)), (30.0, (100, 100)), (60.0, (199, 199))])
    ]
    captured = {
        "quantize": ((), {}, (None, np.zeros((2, 3), dtype=np.uint8))),
        "build_regions": ((None, 2, 20_000), {}, (np.zeros((4, 4), dtype=np.int32), np.zeros(4, dtype=np.int32))),
        "render_page": (((4, 4), regions), {}, None),
    }

    page_data = bench_case.page_data_from_probe(captured, (200, 200), render_module=None)

    # The merge threshold is the one generate passed to build_regions.
    assert page_data.min_region_area_px == 20_000
    # Clearance of at least 9 px gets a number, at 0.85 x the clearance, between 10 and 40 px.
    assert page_data.labeled_region_ids == {1, 2, 3}
    assert page_data.label_font_sizes_px == [10, 25, 40]
    # Each number, "1", is centered on its label point, but kept on the page.
    small, medium, large = page_data.label_boxes
    assert [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in (small, medium)] == [(100, 100), (100, 100)]
    assert small[3] - small[1] < medium[3] - medium[1]
    assert large[2:] == (200, 200)


def _drawing(tmp_path: Path) -> Path:
    """Line art with a face and a text block in its manifest: a fill inside a black outline 2 px wide.

    The outline is narrower than the widest ink line at this size (5.3 px),
    and also narrower than the brush the region stage paints with (3.2 px),
    so the page prints no shape of its own for it. The eye is a black square
    wide enough to paint, which stays a region.
    """
    drawing = np.full((200, 200, 3), 255, dtype=np.uint8)
    drawing[40:160, 40:160] = 0
    drawing[42:158, 42:158] = (230, 150, 90)
    drawing[70:84, 70:84] = 0
    image = tmp_path / "drawing.png"
    Image.fromarray(drawing).save(image)
    manifest = {
        "size": [200, 200],
        "categories": ["cartoon", "face", "text"],
        "faces": [{"kind": "cartoon", "box": [30, 30, 140, 140], "features": [{"part": "eye", "box": [66, 66, 22, 22]}]}],
        "text": [{"box": [60, 90, 80, 20], "string": "INK"}],
        "flat_colors": ["#ffffff", "#e6965a"],
        "ink_colors": ["#000000"],
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": 1, "images": {"drawing.png": manifest}}), encoding="utf-8")
    return image


def _case_arguments(image: Path, out: Path, repeats: int) -> list[str]:
    return [
        "--src", str(REPO_ROOT / "src"),
        "--image", str(image),
        "--preset", "Hard",
        "--long-edge", "200",
        "--repeats", str(repeats),
        "--warmup", "0",
        "--out", str(out),
    ]  # fmt: skip


def test_case_runner_scores_the_current_pipeline_from_its_analysis(tmp_path):
    image = _drawing(tmp_path)
    out = tmp_path / "case"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "bench_case.py"), *_case_arguments(image, out, repeats=2)],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, proc.stderr
    case = json.loads((out / "case.json").read_text(encoding="utf-8"))
    assert case["scored_from"] == "analysis"
    assert len(case["runs"]) == 2  # the analysis run isn't timed...
    assert case["deterministic"]  # ...but its page must match the timed runs'
    assert {
        "de00_mean",
        "ssim",
        "undersized_regions",
        "labeled_area_fraction",
        "unlabeled_regions",
        "unlabeled_area_fraction",
        "sliver_area_fraction",
        "gradient_sliver_fraction",
        "gradient_sliver_fraction_max",
        "band_regions",
        "band_area_fraction",
        "small_label_fraction",
        "min_label_pt",
        "compactness_median",
        "compactness_p10",
        "lines_per_boundary",
        "doubled_boundary_fraction",
        "undrawn_boundary_fraction",
        "same_color_boundary_fraction",
        "jaggedness",
        "edge_precision",
        "edge_recall",
        "edge_f1",
        "palette_min_de00",
        "palette_close_pairs",
        "ink_line_precision",
        "ink_line_recall",
        "ink_line_f1",
        "tube_regions",
        "tube_ink_fraction",
        "ink_print_precision",
        "ink_print_recall",
        "ink_print_f1",
        "flat_color_de00_mean",
        "flat_color_de00_max",
        "flat_color_de00_best",
        "flat_color_reference_exact",
        "face_de00_mean",
        "face_ssim",
        "features_lost",
        "feature_edge_recall",
        "labels_on_features",
        "face_regions",
        "face_regions_per_dm2",
        "text_cer_source",
        "text_cer_page",
        "text_cer_painting",
        "labels_on_text",
        "labels_on_lines",
        "overlapping_labels",
        "leader_labels",
        "background_regions",
    } <= case["quality"].keys()
    # The settings the case ran with, under the version's own field names.
    assert case["params"] == dataclasses.asdict(difficulty.params_for_preset("Hard"))
    # Every region is numbered, clear of the lines and of the other numbers.
    assert case["quality"]["unlabeled_regions"] == case["quality"]["labels_on_lines"] == 0
    assert case["quality"]["overlapping_labels"] == 0
    # Scored against the drawing's manifest entry: the outline is ink, and the legend has the fill's color.
    assert case["quality"]["ink_line_f1"] is not None and case["quality"]["tube_ink_fraction"] is not None
    assert case["quality"]["flat_color_de00_mean"] < 1.0
    assert case["quality"]["flat_color_reference_exact"] is False  # the manifest doesn't say its colors are the file's own
    # The pipeline takes it for line art, and the ink lines it finds are exactly those of the manifest's colors: in black
    # on flat colors, the two find the same pixels. The manifest doesn't say its colors are the file's own.
    assert case["line_art"]["is_line_art"] and set(case["line_art"]) == {"is_line_art", "flatness", "deep_line_share"}
    assert case["quality"]["ink_found_precision"] == case["quality"]["ink_found_recall"] == 1.0
    assert case["quality"]["ink_found_fraction"] > 0 and case["quality"]["stray_ink_fraction"] is None
    assert case["quality"]["ink_reference_exact"] is False
    # And the page prints it: the outline is the page's line, printed as found, and no region to paint.
    assert case["quality"]["ink_print_precision"] == case["quality"]["ink_print_recall"] == 1.0
    assert case["quality"]["tube_regions"] == 0
    assert case["quality"]["ink_line_f1"] == 1.0  # the printed outline is a line down the outline's middle
    assert case["quality"]["labeled_area_fraction"] == 1.0  # of the area to paint, which the printed outline is not
    painted = np.asarray(Image.open(out / "painted.png").convert("RGB"))
    assert (painted[40:42, 40:160] == 0).all()  # the finished painting keeps the printed outline, black
    assert "detect_ink" in case["median_stages_s"]  # finding the ink is timed as a stage of its own
    # The "eye" is the black square, which fills enough of its box to count as still on the page.
    assert case["quality"]["face_de00_mean"] is not None and case["quality"]["labels_on_features"] is not None
    assert case["quality"]["features_lost"] == 0
    assert [feature["part"] for feature in case["face_features"]] == ["eye"]
    # The fill and the eye lie in the face's box, 140 px square; the paper round the drawing mostly doesn't.
    assert case["quality"]["face_regions"] == 2
    face_dm2 = 140 * 140 / case["print"]["px_per_mm"] ** 2 / 10_000
    assert case["quality"]["face_regions_per_dm2"] == pytest.approx(2 / face_dm2)
    # The pipeline looks for faces, and finds none in a square with an eye.
    assert case["quality"]["faces_found"] == 0 and case["found_faces"] == []
    assert case["quality"]["face_found_recall"] == 0.0 and case["quality"]["stray_faces"] == 0
    assert [(m["kind"], m["found"]) for m in case["face_matches"]] == [("cartoon", False)]
    # Every region reaches into the annotated face's box, the paper round the drawing too: none is background.
    assert case["quality"]["background_regions"] == 0
    # The text box holds no text; with the OCR package installed, it is read on the source, the page and the painting.
    assert isinstance(case["quality"]["labels_on_text"], int)
    if importlib.util.find_spec("rapidocr"):
        assert case["ocr"].startswith("rapidocr ")
        assert [(block["string"], sorted(block["read"])) for block in case["text_blocks"]] == [("INK", ["page", "painting", "source"])]
        assert case["quality"]["text_cer_source"] is not None
    # The pipeline looks for text, and finds none: none of the empty box is found, and with a box no line is stray.
    assert case["quality"]["text_lines_found"] == 0 and case["found_text"] == []
    assert case["quality"]["text_found_recall"] == 0.0 and case["quality"]["stray_text_lines"] is None
    assert case["text_matches"] == [{"string": "INK", "cover": 0.0}]
    assert (out / "painted.png").is_file() and (out / "regions.npz").is_file()
    # The drawing has no gradient areas, and no subject outlined.
    assert case["quality"]["gradient_sliver_fraction"] is None and case["quality"]["gradient_sliver_fraction_max"] is None
    assert all(case["quality"][key] is None for key in bench_case.SUBJECT_KEYS)


def _dusk(tmp_path: Path) -> Path:
    """640 x 480, not line art: a sky darkening downwards in mottled clumps, crossed by a green stripe 10 px wide.

    Its manifest has two gradient areas, overlapping in the top left corner,
    and a texture area apart from both.
    """
    h, w = 480, 640
    shade = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    sky = np.stack([200 - 160 * shade, 150 - 60 * shade, 90 + 140 * shade], axis=-1) * np.ones((1, w, 1), np.float32)
    clumps = cv2.GaussianBlur(np.random.default_rng(0).random((h, w)).astype(np.float32), (0, 0), 6)
    dusk = np.clip(sky + 900 * (clumps - clumps.mean())[..., None], 0, 255).astype(np.uint8)
    dusk[300:310, 40:600] = (60, 220, 60)
    image = tmp_path / "dusk.png"
    cv2.imwrite(str(image), dusk)
    manifest = {
        "size": [w, h],
        "categories": ["photo", "gradient", "texture"],
        "areas": [
            {"kind": "gradient", "box": [0, 0, 640, 160]},
            {"kind": "gradient", "box": [0, 0, 160, 480]},
            {"kind": "texture", "box": [320, 240, 320, 240]},
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": 1, "images": {"dusk.png": manifest}}), encoding="utf-8")
    return image


def test_case_runner_scores_the_slivers_in_the_gradient_areas_and_the_page_s_bands(tmp_path):
    out = tmp_path / "case"
    arguments = _case_arguments(_dusk(tmp_path), out, repeats=1)
    arguments[arguments.index("--preset") + 1], arguments[arguments.index("--long-edge") + 1] = "Max", "400"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "bench_case.py"), *arguments],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, proc.stderr
    quality = json.loads((out / "case.json").read_text(encoding="utf-8"))["quality"]
    ids = np.load(out / "regions.npz")["region_id_map"]
    assert ids.shape == (300, 400)  # the boxes scale by 5/8: rows 0-99, and columns 0-99
    scale = bm.print_size.print_scale((400, 300))
    brush = scale.mm_to_px(3.0)  # Max's brush
    corners = bm.corner_tips(ids, brush)
    slivers = bm.sliver_mask(ids, brush) & ~corners  # what a brush can't reach, but for the corners' points
    assert quality["sliver_area_fraction"] == pytest.approx(slivers.mean(), rel=1e-12)
    assert quality["corner_tip_fraction"] == pytest.approx(corners.mean(), rel=1e-12)
    gradient = np.zeros(ids.shape, dtype=bool)
    gradient[:100], gradient[:, :100] = True, True
    # Slivers in the gradient areas, their overlap counted once and the texture area not at all; and in the one most.
    assert quality["gradient_sliver_fraction"] == pytest.approx(slivers[gradient].mean(), rel=1e-12)
    assert quality["gradient_sliver_fraction"] > 0
    assert quality["gradient_sliver_fraction_max"] == pytest.approx(max(slivers[:100].mean(), slivers[:, :100].mean()))
    # The stripe is the page's one band: too narrow for a brush 6 mm wide, and running most of the way across.
    bands = bm.band_regions(ids, scale.mm_to_px(6.0))
    assert (quality["brush_mm"], quality["palette_margin_de00"], quality["label_floor_pt"]) == (3.0, 10.0, 3.0)
    assert quality["band_regions"] == bands["band_regions"] == 1
    assert quality["band_area_fraction"] == pytest.approx(bands["band_area_fraction"], rel=1e-12)
    assert np.unique(ids[189:193, 50:350]).size == 1  # the stripe (rows 187.5-193.75 once scaled) is one region



def _still_life(tmp_path: Path) -> tuple[Path, list[list[int]]]:
    """640 x 480, not line art: a mottled orange disk on a mottled gray ground, its manifest outlining it as a 16-gon.

    The outline lies just inside the disk, so the subject's density counts the regions along the disk's edge in part.
    """
    rng = np.random.default_rng(1)
    mottle = cv2.GaussianBlur(rng.random((480, 640)).astype(np.float32), (0, 0), 4)
    picture = np.clip(np.full((480, 640, 3), 120, np.float32) + 600 * (mottle - mottle.mean())[..., None], 0, 255)
    disk = np.zeros((480, 640), dtype=np.uint8)
    cv2.circle(disk, (320, 240), 150, 1, -1)
    orange = np.clip(np.array([40, 120, 230], np.float32) + 1500 * (mottle - mottle.mean())[..., None], 0, 255)
    picture[disk == 1] = orange[disk == 1]
    image = tmp_path / "still_life.png"
    cv2.imwrite(str(image), picture.astype(np.uint8))
    angles = np.arange(16) * 2 * np.pi / 16
    outline = [[int(round(320 + 140 * np.cos(a))), int(round(240 + 140 * np.sin(a)))] for a in angles]
    manifest = {"size": [640, 480], "categories": ["photo"], "subjects": [{"outline": outline}]}
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": 1, "images": {"still_life.png": manifest}}), encoding="utf-8")
    return image, outline


def test_case_runner_scores_the_subject_its_manifest_outlines(tmp_path):
    image, outline = _still_life(tmp_path)
    out = tmp_path / "case"
    arguments = _case_arguments(image, out, repeats=1)
    arguments[arguments.index("--preset") + 1], arguments[arguments.index("--long-edge") + 1] = "Max", "400"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "bench_case.py"), *arguments],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, proc.stderr
    quality = json.loads((out / "case.json").read_text(encoding="utf-8"))["quality"]
    ids = np.load(out / "regions.npz")["region_id_map"]
    assert ids.shape == (300, 400)  # the outline scales by 5/8
    subject = bm.outline_pixels(ids.shape, [[(x * 0.625, y * 0.625) for x, y in outline]])
    scale = bm.print_size.print_scale((400, 300))
    detail = bm.subject_detail(ids, subject, scale.px_per_mm)
    painted = np.asarray(Image.open(out / "painted.png").convert("RGB"))[:, :, ::-1]
    source = bm.reference_resize(cv2.imread(str(image)), 400)
    fidelity = bm.subject_fidelity(source, np.ascontiguousarray(painted), subject)
    seen = bm.scielab_map(source, np.ascontiguousarray(painted), bm.px_per_degree(scale.px_per_mm))
    fidelity["subject_scielab_de00_mean"] = float(seen[subject].mean())
    for key in bench_case.SUBJECT_KEYS:
        assert quality[key] == pytest.approx({**detail, **fidelity}[key], rel=1e-12), key
    assert quality["subject_density_ratio"] > 1  # the disk is busier than the ground, and it is the subject


def _hatched_drawing(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """600 x 400 line art (2.17 px/mm on paper): an orange square in a white band, a bold bar under it, and below that
    white paper hatched with black strokes 2 px (0.9 mm) wide, 1 px apart, over a white band the brush fits in."""
    drawing = np.full((400, 600, 3), 255, dtype=np.uint8)
    drawing[10:50, 20:100] = 0
    drawing[12:48, 22:98] = (230, 150, 90)
    drawing[58:66, :] = 0
    for x in range(0, 600, 3):
        drawing[66:388, x : x + 2] = 0
    image = tmp_path / "hatched.png"
    Image.fromarray(drawing).save(image)
    manifest = {"size": [600, 400], "categories": ["cartoon"], "flat_colors": ["#ffffff", "#e6965a"], "ink_colors": ["#000000"]}
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": 1, "images": {"hatched.png": manifest}}), encoding="utf-8")
    return image, drawing


def test_case_runner_reads_the_ink_a_region_s_paint_goes_over_as_printed(tmp_path):
    image, drawing = _hatched_drawing(tmp_path)
    out = tmp_path / "case"
    arguments = _case_arguments(image, out, repeats=1)
    arguments[arguments.index("--long-edge") + 1] = "600"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "bench_case.py"), *arguments], capture_output=True, text=True, timeout=300
    )

    assert proc.returncode == 0, proc.stderr
    case = json.loads((out / "case.json").read_text(encoding="utf-8"))
    assert case["line_art"]["is_line_art"]
    ids = np.load(out / "regions.npz")["region_id_map"]
    printed = np.asarray(Image.open(out / "page.png").convert("L")) == 0  # the ink prints black; lines and numbers gray
    assert (ids[printed] >= 0).mean() > 0.5  # most of the hatching lies in the region its paint goes over
    scale = bm.print_size.print_scale((600, 400))
    source = drawing[:, :, ::-1]
    edges = bm.source_edges(source, scale.mm_to_px(bm.EDGE_SMOOTHING_MM))
    tolerance = scale.mm_to_px(bm.EDGE_TOLERANCE_MM)
    as_printed = bm.edge_alignment(ids, edges, tolerance, printed)
    assert case["quality"]["edge_f1"] == pytest.approx(as_printed["edge_f1"])
    assert as_printed["edge_f1"] > bm.edge_alignment(ids, edges, tolerance)["edge_f1"] + 0.1
    flats = np.array([(255, 255, 255), (90, 150, 230)], dtype=np.uint8)
    ink = bm.source_ink(source, flats, np.array([(0, 0, 0)], dtype=np.uint8), scale.mm_to_px(bm.INK_MAX_WIDTH_MM))
    assert case["quality"]["tube_regions"] == 0  # the hatching is printed, not a shape to paint...
    assert bm.tube_regions(ids, ink, scale.mm_to_px(bm.INK_MAX_WIDTH_MM))["tube_regions"] >= 1  # ...read as paint, it is

def test_case_runner_reads_a_boundary_under_printed_ink_as_the_ink_s(tmp_path):
    drawing = np.full((400, 600, 3), 255, dtype=np.uint8)
    drawing[40:360, 40:300] = (230, 150, 90)  # orange on the left, white on the right ...
    for y in range(40, 360, 6):
        drawing[y : y + 2, 40:560] = 0  # ... hatched across the change of color: the two meet under every stroke
    image = tmp_path / "across.png"
    Image.fromarray(drawing).save(image)
    manifest = {"size": [600, 400], "categories": ["cartoon"], "flat_colors": ["#ffffff", "#e6965a"], "ink_colors": ["#000000"]}
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": 1, "images": {"across.png": manifest}}), encoding="utf-8")
    out = tmp_path / "case"
    arguments = _case_arguments(image, out, repeats=1)
    arguments[arguments.index("--long-edge") + 1] = "600"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "bench_case.py"), *arguments], capture_output=True, text=True, timeout=300
    )

    assert proc.returncode == 0, proc.stderr
    quality = json.loads((out / "case.json").read_text(encoding="utf-8"))["quality"]
    assert quality["undrawn_boundary_fraction"] == 0  # the boundary under a stroke is the ink's, not a line left out


# Runs bench_case.py as its own script would, with the OCR package made impossible to import.
WITHOUT_OCR = (
    "import runpy, sys; from pathlib import Path; script = sys.argv[1]; sys.argv = sys.argv[1:]; "
    "sys.path.insert(0, str(Path(script).parent)); sys.modules['rapidocr'] = None; runpy.run_path(script, run_name='__main__')"
)


def test_case_runner_scores_only_labels_on_text_without_the_ocr_engine(tmp_path):
    image = _drawing(tmp_path)
    out = tmp_path / "case"

    proc = subprocess.run(
        [sys.executable, "-c", WITHOUT_OCR, str(REPO_ROOT / "benchmarks" / "bench_case.py"), *_case_arguments(image, out, repeats=1)],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, proc.stderr
    case = json.loads((out / "case.json").read_text(encoding="utf-8"))
    assert case["ocr"] is None and case["text_blocks"] is None
    assert [case["quality"][f"text_cer_{layer}"] for layer in ("source", "page", "painting")] == [None, None, None]
    assert isinstance(case["quality"]["labels_on_text"], int)
    assert case["quality"]["face_de00_mean"] is not None  # everything else is still scored


def test_found_faces_are_scored_against_the_annotated_faces_and_as_stray_elsewhere():
    face = SimpleNamespace(kind="animal", box=SimpleNamespace(x=10, y=10, w=100, h=100))  # as the manifest gives it
    found = [
        SimpleNamespace(box=(5.0, 5.0, 110.0, 110.0), score=0.8, detector="yunet"),
        SimpleNamespace(box=(300.0, 10.0, 50.0, 50.0), score=6.0, detector="cascade"),
    ]
    quality, listed, matches = bench_case.found_face_scores(SimpleNamespace(faces=found), (face,))
    assert quality == {"faces_found": 2, "face_found_recall": 1.0, "stray_faces": 1}
    assert listed == [
        {"box": [5.0, 5.0, 110.0, 110.0], "score": 0.8, "detector": "yunet"},
        {"box": [300.0, 10.0, 50.0, 50.0], "score": 6.0, "detector": "cascade"},
    ]
    assert [(m["kind"], m["found_index"], m["found"]) for m in matches] == [("animal", 0, True)]
    # A picture without annotated faces: no recall, and every face found is stray.
    quality, _listed, matches = bench_case.found_face_scores(SimpleNamespace(faces=found), ())
    assert quality == {"faces_found": 2, "face_found_recall": None, "stray_faces": 2} and matches is None
    # A version that doesn't look for faces.
    assert bench_case.found_face_scores(SimpleNamespace(faces=None), (face,)) == (
        dict.fromkeys(bench_case.FOUND_FACE_KEYS),
        None,
        None,
    )


def test_text_scores_without_text_blocks_are_blank():
    quality, blocks = bench_case.text_scores((), {}, [(0, 0, 10, 10)], reader=None)

    assert quality == dict.fromkeys(bench_case.TEXT_KEYS) and blocks is None


def test_found_ink_is_scored_against_the_artworks_ink_on_line_art_and_as_stray_ink_elsewhere():
    found = np.zeros((20, 40), dtype=bool)
    found[5:8, 5:35] = True  # 90 of 800 px
    artwork = found.copy()
    artwork[15:18, 5:35] = True  # the artwork has a second line the pipeline missed
    scale = bm.print_size.print_scale((40, 20))

    def scores(ink_lines, ink, exact=False):
        page_data = SimpleNamespace(ink_lines=ink_lines)
        return bench_case.found_ink_scores(page_data, ink, SimpleNamespace(exact_colors=exact), scale)

    # Line art: matched against the artwork's own ink lines.
    assert scores(found, artwork, exact=True) == {
        "ink_found_fraction": 90 / 800,
        "stray_ink_fraction": None,
        "ink_found_precision": 1.0,
        "ink_found_recall": 0.5,
        "ink_found_f1": pytest.approx(2 / 3),
        "ink_reference_exact": True,
    }
    assert scores(found, artwork)["ink_reference_exact"] is False
    # Not line art: everything found is stray.
    assert scores(found, None) == {
        "ink_found_fraction": 90 / 800,
        "stray_ink_fraction": 90 / 800,
        **dict.fromkeys(bench_case.FOUND_INK_KEYS),
    }
    # A version that doesn't look for ink lines.
    assert scores(None, artwork) == {"ink_found_fraction": None, "stray_ink_fraction": None, **dict.fromkeys(bench_case.FOUND_INK_KEYS)}


def test_case_runner_paints_the_lettering_in_the_tone_the_page_prints_it(tmp_path):
    picture = np.tile(np.linspace(150, 235, 900).astype(np.uint8)[None, :, None], (600, 1, 3))
    for i, word in enumerate(("PAINT BY NUMBERS", "Hello world 2026", "quiet river")):
        cv2.putText(picture, word, (60, 140 + 150 * i), cv2.FONT_HERSHEY_DUPLEX, 1.4, (40, 30, 30), 3, cv2.LINE_AA)
    image = tmp_path / "lettering.png"
    Image.fromarray(picture[:, :, ::-1]).save(image)
    manifest = {"size": [900, 600], "categories": ["photo"]}
    (tmp_path / "manifest.json").write_text(json.dumps({"schema": 1, "images": {"lettering.png": manifest}}), encoding="utf-8")
    out = tmp_path / "case"
    arguments = _case_arguments(image, out, repeats=1)
    arguments[arguments.index("--long-edge") + 1] = "900"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "bench_case.py"), *arguments], capture_output=True, text=True, timeout=300
    )

    assert proc.returncode == 0, proc.stderr
    pipeline.clear_cache()
    analysis = pipeline.generate(picture, difficulty.params_for_preset("Hard"), 900, collect_analysis=True).analysis
    page_data = bench_case.page_data_from_analysis(analysis)
    assert page_data.lettering is analysis.lettering and page_data.lettering_area is analysis.lettering_area
    inside = analysis.printed_ink & analysis.lettering_area
    # Printed in a region, but lighter than solid ink: the lettering's own tone. (Printed ink in no region is solid.)
    partly = inside & (analysis.lettering > 0) & (analysis.region_id_map >= 0)
    assert inside.sum() > 1000 and partly.sum() > 100
    painted = np.asarray(Image.open(out / "painted.png").convert("RGB"))[:, :, ::-1]
    expected = bm.paint(
        page_data.region_id_map,
        page_data.region_color,
        page_data.palette_bgr,
        page_data.printed_ink,
        page_data.ink_gray,
        page_data.lettering,
        page_data.lettering_area,
    )
    np.testing.assert_array_equal(painted, expected)
    assert (painted[partly][:, 0] > analysis.ink_gray).all()


def test_a_preset_colored_on_a_screen_has_no_paper_black_and_a_margin_of_at_most_2_5():
    screen = bench_case.preset_params(difficulty, "Medium-Screen")
    assert (screen.paper_black_lstar, screen.palette_margin_de00) == (0.0, 2.5)
    assert screen == difficulty.for_medium(difficulty.params_for_preset("Medium"), "Screen")


def test_a_preset_name_says_the_paints_its_page_is_made_from_and_whether_it_mixes():
    assert bench_case.paints_of("Medium") == ("Medium", None, False)
    assert bench_case.paints_of("Medium-Paints24") == ("Medium", 24, False)
    assert bench_case.paints_of("Medium-Screen-Paints12-Mix") == ("Medium-Screen", 12, True)
    assert bench_case.paints_of("Hard-KitPrimaries") == ("Hard", "Primaries", False)
    assert bench_case.paints_of("Easy-KitEarth-Mix") == ("Easy", "Earth", True)


def test_difficulty_scores_are_the_app_s_page_facts():
    from tessellatum.core import page_facts

    ids = np.repeat(np.arange(100), 36).reshape(60, 60)
    page_data = SimpleNamespace(region_id_map=ids, leader_labels=30)
    scale = SimpleNamespace(px_per_mm=2.0)
    scores = bench_case.difficulty_scores(page_data, scale, 24)
    expected = page_facts.difficulty(24, np.full(100, 9.0), 30)
    assert scores == {"difficulty_score": expected.score, "difficulty_value": pytest.approx(expected.value)}


def test_the_subject_found_is_scored_against_the_images_mask_when_it_has_one(tmp_path):
    image = tmp_path / "picture.jpg"
    (tmp_path / "subjects").mkdir()
    mask = np.zeros((40, 60), np.uint8)
    mask[10:30, 20:40] = 255
    cv2.imwrite(str(tmp_path / "subjects" / "picture.png"), mask)
    # The page is twice the mask's size: the mask is scaled to it.
    found = np.zeros((80, 120), bool)
    found[20:60, 40:80] = True
    scores = bench_case.found_subject_scores(SimpleNamespace(subject=found), image)
    assert scores["subject_found_iou"] == 1.0 and scores["subject_found_cutoff"] == 0.0
    # No mask, or a version that doesn't report its subject: None.
    none = dict.fromkeys(bench_case.FOUND_SUBJECT_KEYS)
    assert bench_case.found_subject_scores(SimpleNamespace(subject=found), tmp_path / "other.jpg") == none
    assert bench_case.found_subject_scores(SimpleNamespace(subject=None), image) == none


@pytest.mark.parametrize("images", [SAMPLES, SAMPLES / "holdout"], ids=["tuned", "holdout"])
def test_every_image_with_a_subject_outline_has_an_exact_mask_of_its_size(images):
    manifest = json.loads((images / "manifest.json").read_text(encoding="utf-8"))["images"]
    outlined = [name for name, entry in manifest.items() if entry.get("subjects")]
    assert outlined
    for name in outlined:
        mask = cv2.imread(str(bench_case.subject_mask_path(images / name)), cv2.IMREAD_UNCHANGED)
        assert mask is not None and mask.ndim == 2, name
        assert mask.shape[::-1] == tuple(manifest[name]["size"]), name
        assert set(np.unique(mask)) <= {0, 128, 255} and (mask == 255).any(), name


@pytest.mark.parametrize("images", [SAMPLES, SAMPLES / "holdout"], ids=["tuned", "holdout"])
def test_every_image_with_an_exact_mask_should_leave_its_background_blank(images):
    manifest = json.loads((images / "manifest.json").read_text(encoding="utf-8"))["images"]
    for name, entry in manifest.items():
        if bench_case.subject_mask_path(images / name).exists():
            assert entry.get("leave_blank") is True, name
    if images == SAMPLES:
        assert any(entry.get("leave_blank") is False for entry in manifest.values())


def test_the_subject_is_scored_on_its_exact_mask_and_the_faces_within_it(tmp_path):
    image = tmp_path / "portrait.jpg"
    source = np.full((40, 60, 3), 120, dtype=np.uint8)
    painted = source.copy()
    painted[:, 30:] = 255  # the background, left as paper
    assert bench_case.exact_subject_scores(source, painted, image, [(5, 5, 30, 20)]) == dict.fromkeys(
        bench_case.EXACT_SUBJECT_KEYS
    )  # no mask
    (tmp_path / "subjects").mkdir()
    mask = np.zeros((80, 120), dtype=np.uint8)  # at the image's own size, twice the page's
    mask[:, :50] = bm.MASK_SUBJECT
    mask[:, 50:60] = bm.MASK_VOID
    cv2.imwrite(str(tmp_path / "subjects" / "portrait.png"), mask)

    scores = bench_case.exact_subject_scores(source, painted, image, [(5, 5, 30, 20)])
    assert scores["subject_exact_de00_mean"] == 0 and scores["face_subject_de00_mean"] == 0
    assert bench_case.exact_subject_scores(source, painted, image, [])["face_subject_de00_mean"] is None
    assert bm.face_fidelity(source, painted, [(5, 5, 30, 20)])["face_de00_mean"] > 0  # the box takes in paper


def test_leave_blank_s_use_is_checked_against_the_manifest_only_on_pages_asked_for_it():
    left = SimpleNamespace(model=SimpleNamespace(left_blank=True), notice=None)
    kept = SimpleNamespace(model=SimpleNamespace(left_blank=False), notice=pipeline.NO_SUBJECT)
    subject, none = SimpleNamespace(leave_blank=True), SimpleNamespace(leave_blank=False)
    assert bench_case.leave_blank_scores(left, "As is", subject) == dict.fromkeys(bench_case.LEAVE_BLANK_KEYS)
    assert bench_case.leave_blank_scores(left, "Leave blank", subject) == {
        "left_blank": True, "blank_notice": None, "leave_blank_miss": 0}
    assert bench_case.leave_blank_scores(kept, "Leave blank", subject)["leave_blank_miss"] == 1
    assert bench_case.leave_blank_scores(kept, "Leave blank", none) == {
        "left_blank": False, "blank_notice": pipeline.NO_SUBJECT, "leave_blank_miss": 0}
    assert bench_case.leave_blank_scores(left, "Leave blank", None)["leave_blank_miss"] is None


def test_the_cut_out_is_scored_only_with_a_mask_and_a_version_that_has_it(tmp_path):
    image = tmp_path / "lion.jpg"
    none = dict.fromkeys(bench_case.CUTOUT_KEYS)
    assert bench_case.cutout_scores(SimpleNamespace(), None, (40, 60), image) == none  # no mask
    (tmp_path / "subjects").mkdir()
    (tmp_path / "subjects" / "lion.png").write_bytes(b"")
    assert bench_case.cutout_scores(SimpleNamespace(), None, (40, 60), image) == none  # no cut-out in that version


def test_case_runner_scores_the_page_s_stability_over_the_picture_s_small_changes(tmp_path):
    image = _drawing(tmp_path)
    out = tmp_path / "case"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "bench_case.py"),
            *_case_arguments(image, out, repeats=1),
            "--stability",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, proc.stderr
    case = json.loads((out / "case.json").read_text(encoding="utf-8"))
    assert [change["change"] for change in case["stability"]] == [change.name for change in bm.PERTURBATIONS]
    assert len(case["runs"]) == 1  # the changed pictures' pages aren't timed
    quality = case["quality"]
    # A square in a frame: its lines stay where they were...
    assert quality["stability_boundary_f1"] > 0.9 and quality["stability_boundary_f1_min"] <= quality["stability_boundary_f1"]
    assert quality["stability_regions_change"] >= 0 and 0.0 <= quality["stability_colors_kept"] <= 1.0
    # ...and its flat colors made lighter or darker are the same regions in the same colors, made lighter or darker.
    lighter_or_darker = [change for change in case["stability"] if change["change"].startswith("L*")]
    assert len(lighter_or_darker) == 4
    assert all(change["regions_change"] == 0 and change["colors_kept"] == 1 for change in lighter_or_darker)
