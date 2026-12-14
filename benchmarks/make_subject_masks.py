#!/usr/bin/env python
"""Make the exact subject masks the benchmark scores a subject against, from two reference models and a check by eye.

  python benchmarks/make_subject_masks.py --isnet PATH --birefnet PATH            # every image with an outline
  python benchmarks/make_subject_masks.py --isnet PATH --birefnet PATH --sheets DIR lion palermo
  python benchmarks/make_subject_masks.py --isnet PATH --birefnet PATH --images tests/sample_images/holdout

A manifest subject outline is a loose polygon drawn by hand: it says *what* the subject is, not exactly where its
edge runs (it takes in the gap between an arm and a body). A mask says where, pixel by pixel:
1. Two subject models of different families, IS-Net general-use and BiRefNet-lite, each find the subject at
   1024 x 1024; their maps are scaled to the picture.
2. Inside the hand outline a pixel is **subject** where either map is at least 0.5: the outline already says it's
   the subject's side, and the two models miss different parts (IS-Net the girl's coat, BiRefNet-lite nothing there;
   the reverse elsewhere). In a band around it, 2% of the picture's diagonal wide, it is subject only where both
   maps agree (the outline is loose both ways). Further out it is background whatever the models say: the outline
   decides what the subject is (a car in front, another building).
3. ``subject_mask_corrections.json`` holds what checking every mask by eye against its picture found (``--sheets``,
   where the pixels only one model called subject are tinted cyan), per image: ``"one_model": "void"`` where those
   pixels are an edge no eye can place (dark hair on a dark ground, a mane on a pale one), and ``"polygons"`` set to
   subject, background or **void** (not scored, as in PASCAL VOC) where the models are wrong or the outline is
   ambiguous (a pole half inside it).
Written to ``subjects/<image stem>.png`` in the pictures' folder (``tests/sample_images``, or ``--images``): 8-bit
gray, 255 subject, 0 background, 128 void, the picture's size. Neither model ships with the app; they are fetched by hand (``MODELS`` below, SHA-256 checked).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import bench_manifest

BENCH_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BENCH_DIR.parent / "tests" / "sample_images"
CORRECTIONS = BENCH_DIR / "subject_mask_corrections.json"

SUBJECT, BACKGROUND, VOID = 255, 0, 128
INPUT = 1024
OUTLINE_MARGIN = 0.02  # of the picture's diagonal: how far past the hand outline a model's subject is believed

MODELS = {
    "isnet": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
        "sha256": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
        "license": "Apache-2.0 (xuebinqin/DIS); ONNX conversion MIT (rembg)",
    },
    "birefnet": {
        "url": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model_fp16.onnx",
        "sha256": "d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402",
        "license": "MIT (ZhengPeng7/BiRefNet)",
    },
}


def _session(kind: str, path: Path):
    import onnxruntime as ort

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != MODELS[kind]["sha256"]:
        sys.exit(f"{path}: SHA-256 {digest} is not the expected {kind} model ({MODELS[kind]['url']})")
    options = ort.SessionOptions()
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def subject_map(session, kind: str, image_bgr: np.ndarray) -> np.ndarray:
    """The model's subject probability (HxW float32 in [0, 1]) at the picture's size, each model as its card says."""
    rgb = cv2.cvtColor(cv2.resize(image_bgr, (INPUT, INPUT), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255
    if kind == "isnet":  # rembg's isnet-general-use: mean 0.5, std 1
        x = x - 0.5
    else:  # BiRefNet: ImageNet mean and std
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = x.transpose(2, 0, 1)[None]
    inp = session.get_inputs()[0]
    x = x.astype(np.float16 if "float16" in inp.type else np.float32)
    outputs = session.run(None, {inp.name: x})
    y = np.asarray(outputs[0 if kind == "isnet" else -1], np.float32)
    y = y.reshape(y.shape[-2:])
    if kind == "isnet":
        y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
    else:
        y = 1 / (1 + np.exp(-y))  # BiRefNet's last output is logits
    h, w = image_bgr.shape[:2]
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR)


def outline_regions(info: bench_manifest.ImageInfo, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The hand outlines' inside, and the band ``OUTLINE_MARGIN`` wide around it (HxW bool each)."""
    w, h = size
    filled = np.zeros((h, w), np.uint8)
    for subject in info.subjects:
        cv2.fillPoly(filled, [np.round(np.array(subject.outline, np.float64)).astype(np.int32)], 1)
    grow = max(1, round(OUTLINE_MARGIN * float(np.hypot(w, h))))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    inside = filled.astype(bool)
    return inside, cv2.dilate(filled, disk).astype(bool) & ~inside


def make_mask(maps: list[np.ndarray], inside: np.ndarray, band: np.ndarray,
              corrections: dict) -> tuple[np.ndarray, np.ndarray]:
    """The mask, and where it rests on one model alone (HxW bool: inside the outline, one map said subject)."""
    a, b = (m >= 0.5 for m in maps)
    mask = np.full(inside.shape, BACKGROUND, np.uint8)
    mask[inside & (a | b)] = SUBJECT
    mask[band & a & b] = SUBJECT
    one_model = inside & (a ^ b)
    value = {"subject": SUBJECT, "background": BACKGROUND, "void": VOID}
    mask[one_model] = value[corrections.get("one_model", "subject")]
    for c in corrections.get("polygons", []):  # in order: a later polygon wins
        poly = np.zeros(inside.shape, np.uint8)
        cv2.fillPoly(poly, [np.array(c["polygon"], np.int32)], 1)
        mask[poly.astype(bool)] = value[c["set"]]
    return mask, one_model & (mask == SUBJECT)


def sheet(image_bgr: np.ndarray, mask: np.ndarray, one_model: np.ndarray, info: bench_manifest.ImageInfo,
          long_edge: int = 1400) -> np.ndarray:
    """The picture with background dimmed, void in magenta, subject one model alone found in cyan and the hand
    outline in green, to check a mask by eye."""
    view = image_bgr.astype(np.float32)
    bg, void = mask == BACKGROUND, mask == VOID
    view[bg] = view[bg] * 0.3 + 255 * 0.7
    view[void] = view[void] * 0.4 + np.array([255, 0, 255], np.float32) * 0.6
    view[one_model] = view[one_model] * 0.6 + np.array([255, 255, 0], np.float32) * 0.4
    view = view.astype(np.uint8)
    for subject in info.subjects:
        pts = np.round(np.array(subject.outline, np.float64)).astype(np.int32)
        cv2.polylines(view, [pts], True, (0, 170, 0), max(1, image_bgr.shape[1] // 600))
    s = long_edge / max(view.shape[:2])
    return cv2.resize(view, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else view


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="only images whose file name contains one of these")
    parser.add_argument("--isnet", type=Path, required=True, help="isnet-general-use.onnx (see MODELS)")
    parser.add_argument("--birefnet", type=Path, required=True, help="BiRefNet-lite fp16 ONNX (see MODELS)")
    parser.add_argument("--sheets", type=Path, help="also write a checking picture per image into this directory")
    parser.add_argument(
        "--images",
        type=Path,
        default=IMAGES_DIR,
        help="the pictures' folder, with their manifest; the masks go in its subjects/ (default: the tuned images; "
        "tests/sample_images/holdout for the holdout)",
    )
    args = parser.parse_args(argv)

    manifest = bench_manifest.load_manifest(args.images / bench_manifest.MANIFEST_NAME)
    corrections = json.loads(CORRECTIONS.read_text(encoding="utf-8")) if CORRECTIONS.exists() else {}
    sessions = {"isnet": _session("isnet", args.isnet), "birefnet": _session("birefnet", args.birefnet)}
    masks_dir = args.images / "subjects"
    masks_dir.mkdir(exist_ok=True)
    if args.sheets:
        args.sheets.mkdir(parents=True, exist_ok=True)
    for name, info in sorted(manifest.items()):
        if not info.subjects or (args.names and not any(n in name for n in args.names)):
            continue
        image = cv2.imread(str(args.images / name), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        maps = [subject_map(sessions[k], k, image) for k in ("isnet", "birefnet")]
        mask, one_model = make_mask(maps, *outline_regions(info, (w, h)), corrections.get(name, {}))
        stem = Path(name).stem
        cv2.imwrite(str(masks_dir / f"{stem}.png"), mask, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        shares = {k: float((mask == v).mean()) for k, v in (("subject", SUBJECT), ("void", VOID))}
        print(f"{name}: subject {100 * shares['subject']:.1f}%, void {100 * shares['void']:.2f}%, "
              f"one model only {100 * float(one_model.mean()):.2f}%")
        if args.sheets:
            cv2.imwrite(str(args.sheets / f"{stem}.mask.png"), sheet(image, mask, one_model, info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
