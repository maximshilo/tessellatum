"""Ink lines: the dark lines line art is drawn with.

A cartoon, a comic or a coloring-book page is flat fills with dark lines drawn
between them. Those lines are something to print, not something to paint, so
the page has to know where they are. This module finds them without being told
the artwork's colors, and decides whether a picture is line art at all.

A line is dark against what lies around it, and thin: a dark area that a disk
``MAX_LINE_WIDTH_MM`` wide fits into is a fill drawn in a dark color, not a
line. The paper around a pixel is the image's morphological closing by that
disk -- the dark parts too narrow for the disk are filled in with the lighter
colors beside them -- and a pixel is ink where it is darker than halfway from
that paper to black, the level an anti-aliased edge half covered by ink sits
at. A line running along a dark fill only has the fill for paper, so it is
held to the fill: black on dark navy still counts. Short breaks where a faint
or anti-aliased stretch of line falls under halfway are closed, up to
``GAP_MM``, but never across a gap the artist left white.

A photograph has thin dark shapes too -- a window in a sunlit wall, the night
between two lit signs -- and locally they look just like ink. What they lack
is line art's flat fills. So a picture is taken for line art when, away from
its lines, a handful of flat colors match it closely, and deep lines -- dark
against light, and long -- cover enough of it. Either alone is not enough: a
portrait's dark background is flat, a castle's windows are deep lines. A deep
line counts only as part of a stroke at least ``MIN_LINE_LENGTH_MM`` long, as
the outlines of a drawing are: the shade between a forest's needles or a
garden's leaves at dusk is dark against light too, but in specks, and on a
photograph whose shadows are large and flat it would pass for line art.
The decision is about the picture, not the page, so the pipeline makes it on
the picture at preview size, and a preview and an export always agree.

Sizes are on the printed page (see ``print_size``), so a line is judged by how
wide it prints, whatever the page's pixel count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from tessellatum.core.print_size import print_scale

# The widest a line can print. A dark area wider than this is a fill in a dark
# color. The benchmark harness finds the artwork's own ink lines the same way.
MAX_LINE_WIDTH_MM = 5.0
# How much darker than the paper around it, in CIE L*, a pixel must be to be
# ink at all, however dark the paper is.
MIN_LINE_DEPTH = 15.0
# Breaks in a line up to this long are closed where the break is at least
# GAP_MIN_DEPTH darker than the paper around it: a faint stretch of the line,
# not a gap the artist left.
GAP_MM = 0.5
GAP_MIN_DEPTH = 5.0

# How far the ink's anti-aliased edge reaches into the fills beside it: those pixels are a mix of the two, so the
# fills' colors are found without them (see ``quantize``).
HALO_MM = 0.25

# Ink thinner than this is painted over (see ``regions.paint_over_thin_ink``): a hatching stroke or a fold inside one
# fill wholly, a fine line between two fills as far as its middle, the way a page's own lines are shared by the two
# regions beside them on any other picture. Bolder ink -- an outline, a black shape -- is never painted.
THIN_INK_MM = 1.5

# Deciding whether a picture is line art. Its lines are deep where at least
# DEEP_LINE_DEPTH darker than the paper around them, as ink on a light fill
# is, and they count where they are part of a stroke of deep line -- the
# pixels joined to them, diagonals included -- at least MIN_LINE_LENGTH_MM long
# along its bounding box's longer side; line art has them over at least
# MIN_DEEP_LINE_SHARE of the picture. Its
# flatness is how far the pixels off the lines, after a blur of FLAT_BLUR_MM
# that evens out print texture, lie from the nearest of FLAT_COLORS colors
# k-means finds for them (the median, in CIE Lab units); line art is at most
# MAX_FLATNESS. Pixels within LINE_MARGIN_MM of a line are left out, which
# keeps the lines' anti-aliased edges out of the fills.
DEEP_LINE_DEPTH = 40.0
# 20 mm: line art keeps enough of its deep lines in longer strokes (the comics page, the nearest, still has 0.032 of
# the picture in them), a photograph has its in shorter specks (the dusk lantern, the nearest with flat fills, 0.0074; the
# forest valley 0; photo-misreads D-002).
MIN_LINE_LENGTH_MM = 20.0
MIN_DEEP_LINE_SHARE = 0.016
FLAT_BLUR_MM = 0.25
FLAT_COLORS = 16
MAX_FLATNESS = 3.4
LINE_MARGIN_MM = 0.5
# Flatness is measured on at most this many of the pixels off the lines, picked at random (with a fixed seed).
FLATNESS_SAMPLES = 20_000

# CIE L* runs 0-100; OpenCV's 8-bit Lab stores it as 0-255.
_L_UNITS_PER_LSTAR = 255 / 100
_WHITE = 255
_KMEANS_ITERATIONS = 20
_KMEANS_EPSILON = 0.5
# One k-means++ run leaves flatness varying with the seed by up to 0.5 on the photographs with deep lines (Oberhofen
# 4.31-4.80 over six seeds); the best of three holds them within 0.25 (Palermo 4.16-4.26), and keeps the postcard, the
# line art nearest the threshold, at 2.68-2.96.
_KMEANS_ATTEMPTS = 3


@dataclass(frozen=True)
class LineArt:
    """Whether a picture is line art, and the two measures that decide it."""

    is_line_art: bool
    flatness: float  # median CIE Lab distance off the lines to the nearest of FLAT_COLORS flat colors
    deep_line_share: float  # share of the picture in deep lines, in strokes at least MIN_LINE_LENGTH_MM long


def find_ink(
    image_bgr: np.ndarray, picture_bgr: np.ndarray | None = None, gap_mm: float = GAP_MM
) -> tuple[LineArt, np.ndarray]:
    """The ink lines of ``image_bgr``, if the picture is line art.

    ``picture_bgr`` is the picture the decision is made on, at preview size,
    so that every size of one picture gets the same answer; without it, the
    decision is made on ``image_bgr`` itself, which is then measured once for
    both. Returns the decision and an HxW bool mask of ``image_bgr``'s ink
    lines, gaps up to ``gap_mm`` closed (see ``ink_lines``), all False unless
    the picture is line art.
    """
    if picture_bgr is None or picture_bgr is image_bgr:
        measured = _Measured(image_bgr)
        decision = measured.line_art()
        if not decision.is_line_art:
            return decision, np.zeros(image_bgr.shape[:2], dtype=bool)
        return decision, measured.ink_lines(gap_mm)
    decision = line_art(picture_bgr)
    if not decision.is_line_art:
        return decision, np.zeros(image_bgr.shape[:2], dtype=bool)
    return decision, ink_lines(image_bgr, gap_mm)


def ink_lines(image_bgr: np.ndarray, gap_mm: float = GAP_MM) -> np.ndarray:
    """HxW bool: the pixels of ``image_bgr`` on dark lines at most ``MAX_LINE_WIDTH_MM`` wide on paper, gaps closed.

    A gap in a line up to ``gap_mm`` on paper is closed (see the module's
    docstring); 0 closes none. Finds lines whether or not the picture is line
    art; ``find_ink`` decides whether to use them.
    """
    return _Measured(image_bgr).ink_lines(gap_mm)


def line_art(image_bgr: np.ndarray) -> LineArt:
    """Whether ``image_bgr`` is line art: flat fills and deep lines (see the module's docstring)."""
    return _Measured(image_bgr).line_art()


def ink_gray(image_bgr: np.ndarray, ink: np.ndarray) -> int:
    """The tone the artwork's ink is printed in: the median gray of its ``ink`` pixels, 0 black to 255 white.

    One flat tone per picture, as dark as the artwork's own ink: black for
    digital line art, the dark gray of the printed ink for a scan. Black
    without any ink.
    """
    if not ink.any():
        return 0
    gray = cv2.cvtColor(np.ascontiguousarray(image_bgr, dtype=np.uint8), cv2.COLOR_BGR2GRAY)
    return int(np.median(gray[ink]))


def near(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """``mask`` and every pixel within ``radius_px`` of it: with ``HALO_MM`` on paper, the ink and its anti-aliased edge."""
    if radius_px <= 0:
        return mask.copy()
    return cv2.dilate(mask.view(np.uint8), _disk(radius_px)).view(bool)


class _Measured:
    """A picture's lightness and line depth on paper, measured once for both the decision and the mask."""

    def __init__(self, image_bgr: np.ndarray) -> None:
        self.image = image_bgr
        self.scale = print_scale((image_bgr.shape[1], image_bgr.shape[0]))
        self.lightness, self.depth = _lightness_and_depth(image_bgr, self.scale.mm_to_px(MAX_LINE_WIDTH_MM))
        self.ink = _ink(self.lightness, self.depth)

    def ink_lines(self, gap_mm: float = GAP_MM) -> np.ndarray:
        if gap_mm <= 0:
            return self.ink.copy()
        return self.ink | (_close_breaks(self.ink, self.scale.mm_to_px(gap_mm)) & (self.depth > GAP_MIN_DEPTH))

    def line_art(self) -> LineArt:
        ink, scale = self.ink, self.scale
        deep = _long_strokes(ink & (self.depth >= DEEP_LINE_DEPTH), scale.mm_to_px(MIN_LINE_LENGTH_MM))
        deep_line_share = float(np.count_nonzero(deep)) / ink.size
        near_lines = cv2.dilate(ink.view(np.uint8), _disk(max(1.0, scale.mm_to_px(LINE_MARGIN_MM)))).view(bool)
        flatness = _flatness(self.image, ~near_lines, scale.mm_to_px(FLAT_BLUR_MM))
        is_line_art = flatness <= MAX_FLATNESS and deep_line_share >= MIN_DEEP_LINE_SHARE
        return LineArt(is_line_art=is_line_art, flatness=flatness, deep_line_share=deep_line_share)


def _long_strokes(mask: np.ndarray, length_px: float) -> np.ndarray:
    """The pixels of ``mask`` in its 8-connected pieces whose bounding box is at least ``length_px`` along its longer side."""
    count, pieces, stats, _centroids = cv2.connectedComponentsWithStats(mask.view(np.uint8), connectivity=8)
    extent = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    long_enough = extent >= length_px
    long_enough[0] = False  # the background
    return long_enough[pieces]


def _lightness_and_depth(image_bgr: np.ndarray, max_width_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Each pixel's lightness and how much darker than the paper around it it is, both in CIE L* (HxW float32).

    The paper around a pixel is the lightness closed by a disk ``max_width_px``
    wide. Off the page counts as white paper, so a dark band along the page's
    edge is a line if it is thin enough.
    """
    lightness = cv2.cvtColor(np.ascontiguousarray(image_bgr, dtype=np.uint8), cv2.COLOR_BGR2Lab)[:, :, 0]
    disk = _disk(max_width_px / 2)
    pad = disk.shape[0] // 2 + 1
    padded = cv2.copyMakeBorder(lightness, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=_WHITE)
    paper = cv2.morphologyEx(padded, cv2.MORPH_CLOSE, disk)[pad:-pad, pad:-pad]
    to_lstar = np.float32(1 / _L_UNITS_PER_LSTAR)
    return lightness * to_lstar, (paper.astype(np.float32) - lightness) * to_lstar


def _ink(lightness: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Pixels darker than halfway from the paper around them to black, and at least MIN_LINE_DEPTH darker."""
    paper = lightness + depth
    return (depth > MIN_LINE_DEPTH) & (2 * lightness < paper)


def _flatness(image_bgr: np.ndarray, off_lines: np.ndarray, blur_px: float) -> float:
    """Median CIE Lab distance from the ``off_lines`` pixels, blurred, to the nearest of FLAT_COLORS k-means colors.

    Measured on FLATNESS_SAMPLES of those pixels at most, picked at random with
    a fixed seed. A regular grid of them would not do: it can fall in step with
    a hatching or a halftone screen and see only one of its colors.
    """
    where = np.flatnonzero(off_lines)
    if len(where) == 0:
        return 0.0
    if len(where) > FLATNESS_SAMPLES:
        where = np.random.default_rng(0).choice(where, FLATNESS_SAMPLES, replace=False)
    blurred = cv2.GaussianBlur(image_bgr, (0, 0), max(blur_px, 0.5))
    pixels = blurred.reshape(-1, 3)[where].reshape(-1, 1, 3)
    samples = cv2.cvtColor(pixels.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    colors = min(FLAT_COLORS, len(samples))
    cv2.setRNGSeed(0)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, _KMEANS_ITERATIONS, _KMEANS_EPSILON)
    _compactness, _labels, centers = cv2.kmeans(
        np.ascontiguousarray(samples), colors, None, criteria, _KMEANS_ATTEMPTS, cv2.KMEANS_PP_CENTERS
    )
    distance = np.sqrt(((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    return float(np.median(distance))


def _disk(radius: float) -> np.ndarray:
    """The pixels within ``radius`` of a center pixel, as a structuring element.

    The brush the benchmark harness measures widths with, so that a line
    ``MAX_LINE_WIDTH_MM`` wide is judged the same way here and there.
    """
    n = int(np.floor(radius))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    return ((x * x + y * y) <= radius * radius).astype(np.uint8)


def _close_breaks(mask: np.ndarray, gap_px: float) -> np.ndarray:
    """``mask`` with every break up to ``gap_px`` long filled, along rows, columns and both diagonals.

    A break is a run of pixels outside the mask with mask pixels at both ends
    of it, and its length is measured along the run: a run of n pixels along a
    diagonal is n * sqrt(2) long. Closing by a line segment of n + 1 pixels
    fills exactly the runs of up to n pixels along it. A break of one pixel is
    always closed, however small ``gap_px`` is. A disk would not do: one
    small enough to stop at ``gap_px`` fits through the break in a thin
    diagonal line beside it, where no pixel is in the mask.
    """
    straight = max(1, math.floor(gap_px)) + 1
    diagonal = max(1, math.floor(gap_px / math.sqrt(2))) + 1
    eye = np.eye(diagonal, dtype=np.uint8)
    segments = (np.ones((1, straight), np.uint8), np.ones((straight, 1), np.uint8), eye, np.ascontiguousarray(eye[:, ::-1]))
    # Off the page is outside the mask. OpenCV erodes as if it were inside, which would fill the page's corners.
    pad = straight
    source = cv2.copyMakeBorder(mask.view(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    closed = mask.copy()
    for segment in segments:
        # OpenCV's MORPH_CLOSE erodes by the kernel itself, not by its reflection, which is only a closing for a
        # kernel symmetric about its anchor; a segment of an even number of pixels has no such anchor.
        h, w = segment.shape
        dilated = cv2.dilate(source, segment, anchor=(0, 0))
        eroded = cv2.erode(dilated, np.ascontiguousarray(segment[::-1, ::-1]), anchor=(w - 1, h - 1))
        closed |= eroded[pad:-pad, pad:-pad].view(bool)
    return closed
