"""The page painted in: the versions of a page the app shows and exports besides the page itself.

A page is printed to be painted. Two more versions show it painted, drawn
from the same regions, palette and ink as the page:

- **Completed**: the finished painting. Every region is filled in its legend
  color, which covers the page's lines and numbers, since their grays are
  meant to vanish under the paint. What the page prints of the picture itself
  -- line art's ink, the marks in a face, the letters of a sign -- shows on
  top, and so does bare paper wherever the page has no region and no ink.
  It is the painting the benchmarks score (``benchmarks/QUALITY_BENCHMARKS.md``),
  but for the letters' own tones round their outline, laid over the paint
  rather than over white.
- **Tinted**: the page with its colors laid on faintly, as a wash
  ``TINT_OPACITY`` of the way from white to the paint, and the lines, numbers
  and ink showing through it as they would through a translucent paint: the
  page multiplied by the wash. A guide to paint from.
- **Values**: the completed painting in grays, each region in the gray as light as its paint (its CIE L*, see
  ``color.value_gray``): to check the painting's values, light against dark. Two paints of one lightness show as one
  gray, which is what the check is for.

And one more shows it bare:

- **Lines**: the page without its numbers and their leaders: its lines and what it prints of the picture itself.
  To trace onto a canvas, or to paint from the picture with the lines as a guide. On line art, the hatching a number
  cleared stays clear, as on the page.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum

import cv2
import numpy as np
from PIL import Image

from tessellatum.core.color import value_gray
from tessellatum.core.render import PAPER

# How far the tinted version's wash goes from white to the paint. A wash multiplies the page, which keeps the ratio of
# every gray on it to the paper round it, so the lines and numbers stand out from a wash as they do from paper, only
# darker; at this, black washes to a 60% gray, its numbers about as dark as the page's lines on paper, or a little
# darker.
TINT_OPACITY = 0.4
# The grout of a mosaic's completed version: the joints between its tiles, a light cement gray.
GROUT_GRAY = 172


class Version(Enum):
    """The versions of a page there are to look at and to export."""

    PAGE = "Page"
    COMPLETED = "Completed"
    TINTED = "Tinted"
    LINES = "Lines"  # after the first three, so they keep their places, as in shortcuts
    VALUES = "Values"  # last, after the lines, for the same reason

    @property
    def description(self) -> str:
        return _DESCRIPTIONS[self]


_DESCRIPTIONS = {
    Version.PAGE: "The coloring page as it prints: lines and numbers, ready to paint.",
    Version.COMPLETED: "The page painted in: every region in its legend color, the lines and numbers covered, "
    "the picture's printed ink on top.",
    Version.TINTED: "The page with its colors laid on faintly, the lines and numbers showing through: "
    "a guide to paint from.",
    Version.LINES: "The page's lines without its numbers: to trace onto a canvas, or to paint from the picture.",
    Version.VALUES: "The page painted in grays, each color as light as its paint: to check the painting's values, light "
    "against dark.",
}


@dataclass
class Painting:
    """What a page is painted with: which paint goes where, and the ink the paint leaves showing.

    ``region_color`` gives each region id of ``region_id_map`` (-1: in none, left bare) its paint, an index into
    ``palette_rgb``, whose first colors are the legend's, in legend order, so paint ``i`` is numbered ``i + 1``. A
    region too thin to have a number keeps its own color, which may lie past the legend's. ``ink`` is the ink the page
    prints of the picture itself, 0 bare paper to 255 solid in ``ink_gray`` (see ``render.RenderedPage.picture_ink``).
    """

    region_id_map: np.ndarray
    region_color: np.ndarray
    palette_rgb: list[tuple[int, int, int]]
    ink: np.ndarray
    ink_gray: int
    # A mosaic's joints: between two regions, ``grout_px`` wide, in ``GROUT_GRAY``; 0, none (every other page).
    grout_px: float = 0.0

    def paint(self) -> np.ndarray:
        """HxWx3 uint8: every region in its paint, white paper in none."""
        return self.fill(self.palette_rgb)

    def fill(self, colors) -> np.ndarray:
        """HxWx3 uint8: every region in its paint's entry of ``colors`` (one per paint, RGB), white paper in none."""
        lut = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)[np.asarray(self.region_color, dtype=np.int64)]
        lut = np.vstack([lut, np.full((1, 3), PAPER, dtype=np.uint8)])  # id -1, in no region, takes the last: paper
        return lut[self.region_id_map]


def tint_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """The wash the tinted version lays down for a paint of ``rgb``, on white paper."""
    return tuple(int(v) for v in np.rint(PAPER + TINT_OPACITY * (np.asarray(rgb, dtype=np.float64) - PAPER)))


def grout_mask(region_id_map: np.ndarray, width_px: float) -> np.ndarray:
    """HxW bool: the joints between regions of ``region_id_map``, ``width_px`` wide (at least a pixel): wherever two
    pixels side by side lie in different regions, neither of them in none."""
    ids = region_id_map
    joint = np.zeros(ids.shape, np.uint8)
    across = (ids[:, 1:] != ids[:, :-1]) & (ids[:, 1:] >= 0) & (ids[:, :-1] >= 0)
    down = (ids[1:, :] != ids[:-1, :]) & (ids[1:, :] >= 0) & (ids[:-1, :] >= 0)
    joint[:, 1:] |= across
    joint[1:, :] |= down
    side = max(1, int(round(width_px)))
    if side > 1:
        joint = cv2.dilate(joint, np.ones((side, side), np.uint8))
    return joint.astype(bool) & (ids >= 0)


def completed(painting: Painting) -> Image.Image:
    """The finished painting: every region in its paint, the picture's ink laid over it (see the module's docstring).
    A mosaic's tiles have grout between them."""
    painted = painting.paint()
    if painting.grout_px > 0:
        painted[grout_mask(painting.region_id_map, painting.grout_px)] = GROUT_GRAY
    inked = painting.ink > 0
    if inked.any():
        coverage = painting.ink[inked].astype(np.float64)[:, None] / PAPER
        under = painted[inked].astype(np.float64)
        painted[inked] = np.rint(under + (painting.ink_gray - under) * coverage).astype(np.uint8)
    return Image.fromarray(painted, "RGB")


def value_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """The gray the values version paints a paint of ``rgb`` in: as light as it (see ``color.value_gray``)."""
    gray = value_gray(rgb)
    return gray, gray, gray


def values(painting: Painting) -> Image.Image:
    """The finished painting in grays: ``completed`` with every paint in its ``value_rgb``."""
    return completed(replace(painting, palette_rgb=[value_rgb(rgb) for rgb in painting.palette_rgb]))


def tinted(page: Image.Image, painting: Painting) -> Image.Image:
    """``page`` under a wash of its paint: multiplied by each paint taken ``TINT_OPACITY`` of the way from white."""
    wash = painting.fill([tint_rgb(rgb) for rgb in painting.palette_rgb]).astype(np.uint16)
    # Rounded to the nearest level: a product of two levels over 255 never falls halfway between two.
    out = (np.asarray(page.convert("RGB"), dtype=np.uint16) * wash + PAPER // 2) // PAPER
    return Image.fromarray(out.astype(np.uint8), "RGB")


def render_version(
    version: Version, page: Image.Image, painting: Painting | None, lines: Image.Image | None = None
) -> Image.Image:
    """The image of ``version`` of a page: ``page`` itself, it painted with ``painting``, or its ``lines`` (the page
    without its numbers and leaders, see ``render.RenderedPage.lines``)."""
    if version is Version.PAGE:
        return page
    if version is Version.LINES:
        if lines is None:
            raise ValueError("the lines version needs the page drawn without its numbers")
        return lines.convert("RGB")
    if version not in (Version.COMPLETED, Version.TINTED, Version.VALUES):
        raise ValueError(f"no such version of the page: {version!r}")
    if painting is None:
        raise ValueError(f"the {version.value.lower()} version needs what the page is painted with")
    if version is Version.VALUES:
        return values(painting)
    return completed(painting) if version is Version.COMPLETED else tinted(page, painting)
