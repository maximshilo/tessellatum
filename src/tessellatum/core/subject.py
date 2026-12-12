"""The subject: what a picture is of, for the stages that give it more detail.

A page should spend its detail where people look: on the subject -- a person,
an animal, a building -- rather than on the wall, the grass or the sky behind
it. This module finds the subject; the region stage lets a region inside it be
half as large, as inside a face (see ``regions.build_regions``).

It is found by **U²-Net-p**, a small salient object detection network
(4.6 MB) that OpenCV's own DNN module runs, shipped with the app and run
offline (``resources/MODELS.md`` has its source and license). The network
looks at the whole picture squeezed to ``INPUT_SIZE`` pixels square, the size
it was trained at, and says how likely each of its pixels is to be part of
the picture's salient object; the subject is where that is at least
``MIN_PROBABILITY``. A picture with no one thing to look at -- a crowded
street, a landscape -- has little or no subject.

The subject is found once per picture, on it at preview size, so a preview
and an export always agree.

A page that leaves its background blank needs more than where to spend detail:
the subject's exact edge, which U²-Net-p gets wrong on a building against the
sky, a dark coat on a dark ground or a lion's mane. That **cut-out** is found by
**BiRefNet-lite**, a dichotomous image segmentation network (Zheng et al.,
2024) made to separate a foreground from its background to the pixel, run by
ONNX Runtime at ``CUTOUT_INPUT`` pixels square (``find_cutout``). It is too
large for the repository (91 MB): the app's builds include it, and a copy run
from the source fetches it once (see ``models``); without it,
``cutout_available`` is False and nothing else needs it. Only Leave blank runs
it, so the other pages are as before, and ``release_cutout`` lets go of its
memory when nothing will.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from tessellatum.core import models, parallel
from tessellatum.core.faces import RESOURCES_DIR, _quiet_opencv

MODEL = "u2netp.onnx"

# The network sees the picture squeezed to this many pixels square, its shape not kept, as it was trained.
INPUT_SIZE = 320
# The subject is where the network gives a pixel at least this probability of being the salient object.
MIN_PROBABILITY = 0.5
# The picture, scaled to [0, 1] by its brightest value as U²-Net's own code does, is standardized by the ImageNet
# statistics the network was trained with (RGB).
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# The cut-out: BiRefNet-lite, by its key in ``resources/models.json``. It sees the picture squeezed to this many pixels
# square, as it was exported (see ``packaging/export_subject_model.py``), standardized by the ImageNet statistics as
# its own code does (RGB in [0, 1]); its last output is the map's logits.
CUTOUT_MODEL = "subject-cutout"
CUTOUT_INPUT = 768
# The first ONNX Runtime with a deformable convolution (``DeformConv``), which the cut-out has; it needs Python 3.11.
CUTOUT_RUNTIME = (1, 25)
# Whether the cut-out can run here (``cutout_state``): ready, its model not here (missing or damaged), or an ONNX
# Runtime too old to run it.
READY, MISSING, OLD_RUNTIME = "ready", "missing", "old runtime"

_lock = threading.Lock()
_net = None
_cutout_lock = threading.Lock()
_cutout = None


def find_subject(picture_bgr: np.ndarray) -> np.ndarray:
    """How likely each pixel of the network's view of ``picture_bgr`` is to be its subject.

    ``picture_bgr`` is an HxWx3 uint8 picture. Returns an
    ``INPUT_SIZE`` x ``INPUT_SIZE`` float32 map in [0, 1] over the whole
    picture, squeezed to a square as the network saw it; ``mask`` stretches it
    onto a page.
    """
    global _net
    picture = np.asarray(picture_bgr)
    if picture.dtype != np.uint8 or picture.ndim != 3 or picture.shape[2] != 3 or 0 in picture.shape[:2]:
        raise ValueError(f"expected an HxWx3 uint8 picture, got {picture.dtype} {picture.shape}")
    rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    brightest = small.max()
    if brightest > 0:
        small /= brightest
    blob = ((small - _MEAN) / _STD).transpose(2, 0, 1)[None].copy()
    with _lock:  # one network, which isn't safe to run from two threads at once
        if _net is None:
            model = np.frombuffer((RESOURCES_DIR / MODEL).read_bytes(), dtype=np.uint8)
            with _quiet_opencv():  # OpenCV 5 warns that its new DNN engine takes no target device
                _net = cv2.dnn.readNetFromONNX(model)
        _net.setInput(blob)
        probability = _net.forward()  # the first output: the network's fused map
    return np.clip(probability[0, 0], 0.0, 1.0).astype(np.float32)


def mask(probability: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The subject's pixels on a page of ``size`` (width, height), where ``probability`` is at least ``MIN_PROBABILITY``.

    ``probability`` is ``find_subject``'s map, which covers the whole
    picture, so it is stretched over the page, to the page's own shape.
    """
    probability = np.asarray(probability, dtype=np.float32)
    width, height = size
    if probability.ndim != 2 or 0 in probability.shape or width < 1 or height < 1:
        raise ValueError(f"expected a 2-D map and a page size, got {probability.shape} and {size}")
    return cv2.resize(probability, (int(width), int(height)), interpolation=cv2.INTER_LINEAR) >= MIN_PROBABILITY


def cutout_state() -> str:
    """Whether the cut-out can run here: ``READY``, ``MISSING`` (its model isn't in the app's resources or downloaded,
    or isn't the published file: see ``models``), or ``OLD_RUNTIME`` (ONNX Runtime older than ``CUTOUT_RUNTIME``)."""
    if runtime_version() < CUTOUT_RUNTIME:
        return OLD_RUNTIME
    return READY if models.available(CUTOUT_MODEL) else MISSING


def cutout_available() -> bool:
    """Whether the cut-out can run here (``cutout_state`` is ``READY``)."""
    return cutout_state() == READY


def runtime_version() -> tuple[int, ...]:
    """ONNX Runtime's version, as numbers: (1, 25, 0)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        text = version("onnxruntime")
    except PackageNotFoundError:
        return (0,)
    numbers = []
    for part in text.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        numbers.append(int(digits) if digits else 0)
    return tuple(numbers)


def find_cutout(picture_bgr: np.ndarray) -> np.ndarray:
    """How likely each pixel of BiRefNet-lite's view of ``picture_bgr`` is to be its subject, to the pixel.

    ``picture_bgr`` is an HxWx3 uint8 picture. Returns a ``CUTOUT_INPUT`` x ``CUTOUT_INPUT`` float32 map in [0, 1] over
    the whole picture, squeezed to a square as the network saw it, like ``find_subject``'s: ``mask`` stretches it onto a
    page. Raises ``models.ModelMissing`` if the model isn't here (see ``cutout_available``), or won't load: a file
    damaged after it was checked, or a runtime too old for it.
    """
    global _cutout
    picture = np.asarray(picture_bgr)
    if picture.dtype != np.uint8 or picture.ndim != 3 or picture.shape[2] != 3 or 0 in picture.shape[:2]:
        raise ValueError(f"expected an HxWx3 uint8 picture, got {picture.dtype} {picture.shape}")
    rgb = cv2.cvtColor(cv2.resize(picture, (CUTOUT_INPUT, CUTOUT_INPUT), interpolation=cv2.INTER_LINEAR),
                       cv2.COLOR_BGR2RGB)
    blob = ((rgb.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)[None].copy()
    with _cutout_lock:
        if _cutout is None:
            path = models.locate(CUTOUT_MODEL)
            if path is None:
                raise models.ModelMissing(CUTOUT_MODEL)
            import onnxruntime  # here, so that importing the pipeline doesn't pay for it

            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = parallel.worker_count()
            options.enable_cpu_mem_arena = False  # its memory goes back after each picture (see ``text``)
            options.log_severity_level = 3  # errors only
            try:
                _cutout = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            except Exception as error:  # ONNX Runtime's own errors (Fail, InvalidGraph, ...) share no base of theirs
                raise models.ModelMissing(CUTOUT_MODEL) from error
        session = _cutout
    logits = session.run(None, {session.get_inputs()[0].name: blob})[-1]
    logits = np.asarray(logits, dtype=np.float32).reshape(logits.shape[-2:])
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def subject_pixels(picture_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """The subject's pixels on ``picture_bgr`` (HxW bools), for Crop to subject, and whether the cut-out found them:
    the cut-out when it can run here (it keeps the whole subject in its box on every annotated benchmark picture),
    else the found subject (which cuts some: a close-up, a building)."""
    size = picture_bgr.shape[1::-1]
    if cutout_available():
        try:
            return mask(find_cutout(picture_bgr), size), True
        except models.ModelMissing:
            pass
    return mask(find_subject(picture_bgr), size), False


def release_cutout() -> None:
    """Let go of the cut-out model's session and the memory it holds, until ``find_cutout`` next needs it."""
    global _cutout
    with _cutout_lock:
        _cutout = None
