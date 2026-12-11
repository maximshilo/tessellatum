"""A page's look: the picture's colors mapped before the page is made of them.

A look maps the picture once, after what is in it -- faces, subject, text, line art's ink -- has been found on the
original, and the page's colors, regions and edits are made of the mapped picture (see ``pipeline``). What is found is
the same whatever the look, so a look changes only the colors the page is made in.

- **Colors**: the picture as it is. The page is today's, pixel for pixel.
- **Grays**: each pixel the gray as light as it: the gray of its CIE L*, as ``color.value_gray`` gives a single color.
  A gray's L* is its luminance's, so the gray of a pixel's luminance (Y, the sRGB matrix's middle row) has its L*.

Qt-free.
"""

from __future__ import annotations

import numpy as np

COLORS, GRAYS = "Colors", "Grays"
LOOKS = (COLORS, GRAYS)

# sRGB levels to linear light, and the luminance's weights (sRGB, IEC 61966-2-1).
_LINEAR = np.where(
    (levels := np.arange(256) / 255) <= 0.04045, levels / 12.92, ((levels + 0.055) / 1.055) ** 2.4
).astype(np.float32)
_LUMINANCE_BGR = np.array([0.0722, 0.7152, 0.2126], dtype=np.float32)
# Linear light to sRGB levels, on a fine table: the luminance looked up at 1/65535 steps, then rounded to 8 bits.
_ENCODE_STEPS = 65535
_ENCODE = np.clip(
    np.rint(
        np.where(
            (y := np.arange(_ENCODE_STEPS + 1) / _ENCODE_STEPS) <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055
        ) * 255
    ), 0, 255,
).astype(np.uint8)


def check(look: str) -> None:
    """Raises ValueError if ``look`` is not one of ``LOOKS``."""
    if look not in LOOKS:
        raise ValueError(f"there is no look {look!r}: {', '.join(LOOKS)}")


def apply(look: str, image_bgr: np.ndarray) -> np.ndarray:
    """``image_bgr`` (HxWx3 uint8) in ``look``: itself for Colors, else a new array."""
    check(look)
    if look == COLORS:
        return image_bgr
    return grays(image_bgr)


def grays(image_bgr: np.ndarray) -> np.ndarray:
    """HxWx3 uint8: each pixel of ``image_bgr`` the gray as light as it (its CIE L*)."""
    luminance = _LINEAR[image_bgr] @ _LUMINANCE_BGR
    gray = _ENCODE[np.rint(np.clip(luminance, 0.0, 1.0) * _ENCODE_STEPS).astype(np.int32)]
    return np.repeat(gray[..., None], 3, axis=2)


def on_look(look: str, colors_bgr: np.ndarray) -> np.ndarray:
    """Nx3 uint8: each of ``colors_bgr`` (Nx3 uint8) put on ``look``: itself in Colors, else the look's color as light
    as it. The palette is chosen from the picture in its look, in Lab rounded to 8 bits, which leaves a gray a level or
    two of color; this takes it back onto the look."""
    check(look)
    if look == COLORS:
        return colors_bgr
    colors = np.asarray(colors_bgr, dtype=np.uint8).reshape(-1, 1, 3)
    return apply(look, colors).reshape(-1, 3)


def kept_apart(
    look: str, labels: np.ndarray, palette_bgr: np.ndarray, margin: float
) -> tuple[np.ndarray, np.ndarray]:
    """``labels`` and ``palette_bgr`` (``on_look``'s) with every two colors at least ``margin`` CIEDE2000 apart: put
    on the look, two colors chosen apart can come closer, and those are merged as ``quantize`` merges, the closest
    pair first, into the color their pixels average to, on the look. A label past the palette (line art's ink) keeps
    its place after it. The arrays given are left as they are."""
    from tessellatum.core.color import pairwise_de00

    palette = np.asarray(palette_bgr, dtype=np.uint8)
    if look == COLORS or len(palette) < 2:
        return labels, palette
    counts = np.bincount(labels[labels < len(palette)].ravel(), minlength=len(palette)).astype(np.float64)
    merged = False
    while len(palette) > 1:
        distance = pairwise_de00(palette)
        np.fill_diagonal(distance, np.inf)
        first, second = divmod(int(np.argmin(distance)), len(palette))
        if distance[first, second] >= margin:
            break
        keep, gone = min(first, second), max(first, second)
        total = counts[keep] + counts[gone]
        mean = (palette[keep] * counts[keep] + palette[gone] * counts[gone]) / max(total, 1.0)
        if not merged:
            labels, merged = labels.copy(), True
        palette = palette.copy()
        palette[keep] = on_look(look, np.rint(mean).astype(np.uint8)[None])[0]
        counts[keep] = total
        labels[labels == gone] = keep
        labels[labels > gone] -= 1
        palette, counts = np.delete(palette, gone, axis=0), np.delete(counts, gone)
    return labels, palette


def margin_de00(look: str, margin: float, look_margin: float) -> float:
    """The palette's margin on a page in ``look``: the color margin ``margin`` in Colors, the look's ``look_margin`` in
    any other. A look's colors step along a ramp, lightness alone for the grays, and close steps split a gradient or a
    texture into bands of small regions, so the levels keep them further apart than colors at the coarse ones
    (``difficulty.PRESETS``); on a screen too, whose 2.5 grew one-paint pages 32-54% in regions (feature-research
    R4b)."""
    return margin if look == COLORS else look_margin
