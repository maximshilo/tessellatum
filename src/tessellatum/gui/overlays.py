"""Images drawn over the page in the canvas: a mask highlighted (the color or the region picked, an edit's region),
the analysis's diagnostics, and the numbers' leader lines. Shared by the window and its controllers."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen

HIGHLIGHT_ALPHA = 90  # the highlight's tint over the regions of the color picked
ISOLATE_ALPHA = 190  # how far the other regions are dimmed toward white, with Isolate
REGION_ALPHA = 160  # the tint over the region picked, under its outline: darker than its color's other regions


def highlight_image(mask: np.ndarray, accent: tuple[int, int, int], isolate: bool, tint: int | None = None,
                    edge: int = 1) -> QImage:
    """An image over the page (ARGB, its size) that highlights the pixels of ``mask``: tinted in ``accent`` (at
    ``tint``'s alpha) and outlined in it ``edge`` pixels in, so the regions show on any page; with ``isolate``, every
    other pixel dimmed toward white."""
    return argb_image(highlight_pixels(mask, accent, isolate, tint, edge))


def argb_image(pixels: np.ndarray) -> QImage:
    """``pixels`` (HxW, Qt's ARGB32 each) as an image."""
    height, width = pixels.shape
    pixels = np.ascontiguousarray(pixels, dtype=np.uint32)
    return QImage(pixels.data, width, height, width * 4, QImage.Format_ARGB32).copy()


def highlight_pixels(mask: np.ndarray, accent: tuple[int, int, int], isolate: bool, tint: int | None = None,
                     edge: int = 1) -> np.ndarray:
    """``highlight_image``'s pixels (HxW, Qt's ARGB32 each; 0 where it is clear)."""
    height, width = mask.shape

    def argb(rgb, alpha) -> np.uint32:  # a pixel of Qt's ARGB32: a native 32-bit 0xAARRGGBB
        return np.uint32((alpha << 24) | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2])

    pixels = np.zeros((height, width), dtype=np.uint32)
    pixels[mask] = argb(accent, HIGHLIGHT_ALPHA if tint is None else tint)
    inner = mask.copy()
    for _ in range(edge):
        shrunk = inner.copy()
        shrunk[1:, :] &= inner[:-1, :]
        shrunk[:-1, :] &= inner[1:, :]
        shrunk[:, 1:] &= inner[:, :-1]
        shrunk[:, :-1] &= inner[:, 1:]
        shrunk[0, :] = shrunk[-1, :] = False
        shrunk[:, 0] = shrunk[:, -1] = False
        inner = shrunk
    pixels[mask & ~inner] = argb(accent, 255)
    if isolate:
        pixels[~mask] = argb((255, 255, 255), ISOLATE_ALPHA)
    return pixels


def diagnostic_image(mask: np.ndarray, color: str, alpha: int, outline: bool = False) -> QImage:
    """An overlay (ARGB, the mask's size) of ``mask`` in ``color`` (a hex) at ``alpha``; with ``outline``, edged in it
    too, so that small regions show at any zoom."""
    rgb = QColor(color)
    accent = (rgb.red(), rgb.green(), rgb.blue())
    if outline:
        return highlight_image(mask, accent, False, tint=alpha)
    pixels = np.zeros(mask.shape, dtype=np.uint32)
    pixels[mask] = np.uint32((alpha << 24) | (accent[0] << 16) | (accent[1] << 8) | accent[2])
    height, width = mask.shape
    return QImage(pixels.data, width, height, width * 4, QImage.Format_ARGB32).copy()


def leader_image(shape: tuple[int, int], leaders, color: str) -> QImage:
    """An overlay (the region map's size) that draws each number's leader line, and a box round its number."""
    height, width = shape
    image = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color), 2)
    painter.setPen(pen)
    for (start, end), box in leaders:
        painter.drawLine(QPointF(*start), QPointF(*end))
        x0, y0, x1, y1 = box
        painter.drawRect(QRectF(x0 - 1, y0 - 1, x1 - x0 + 2, y1 - y0 + 2))
    painter.end()
    return image
