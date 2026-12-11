"""A page's look: the picture's colors mapped before the page is made of them.

A look maps the picture once, after what is in it -- faces, subject, text, line art's ink -- has been found on the
original, and the page's colors, regions and edits are made of the mapped picture (see ``pipeline``). What is found is
the same whatever the look, so a look changes only the colors the page is made in.

- **Colors**: the picture as it is. The page is today's, pixel for pixel.
- **Grays**: each pixel the gray as light as it: the gray of its CIE L*, as ``color.value_gray`` gives a single color.
  A gray's L* is its luminance's, so the gray of a pixel's luminance (Y, the sRGB matrix's middle row) has its L*.
- **One paint**: each pixel the color one paint mixes to, with white or black, as light as it: the paint's tints and
  shades by Kubelka-Munk theory (``mixing``), the paint's own the color of its own lightness. A ramp of mixes runs
  from the black to the white, so the picture's lightness, 0 to 100, is spread over the ramp's, the black's L* to the
  white's: the darkest pixel the black, the lightest the white, every step between kept in order.
- **Sepia**: a warm brown ramp, as an old photograph's print: near-black brown, sepia, a light tan, cream; the colors
  between the four are made in CIELAB, so each step is as even to the eye as the ramp allows.
- **Duotone**: two colors the painter picks, the shadows' and the lights', from a near-black of the first to a
  near-white of the second through both, as a two-ink print is.

A look other than Colors is a **ramp**: a run of colors from dark to light, one for each lightness, and a pixel takes
the ramp's color as light as it. Its colors (``anchors``) are what the painter picks: One paint's tube, Duotone's two
colors.

Qt-free.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

COLORS, GRAYS, ONE_PAINT, SEPIA, DUOTONE = "Colors", "Grays", "One paint", "Sepia", "Duotone"
LOOKS = (COLORS, GRAYS, ONE_PAINT, SEPIA, DUOTONE)
# How many of the painter's colors each look takes (its ``anchors``): One paint, the paint; Duotone, the shadows' color
# and the lights'.
ANCHORS = {COLORS: 0, GRAYS: 0, ONE_PAINT: 1, SEPIA: 0, DUOTONE: 2}
# The white and the black One paint's tube is mixed with (the sample kits', see ``paint_kits``), named as the legend's
# recipes call them.
WHITE = ("Titanium white (PW6)", (246, 246, 241))
BLACK = ("Mars black (PBk11)", (34, 32, 32))
# The paint One paint offers before one is picked: the kits' ultramarine, a classic one-tube study.
DEFAULT_PAINT = ("Ultramarine blue (PB29)", (36, 44, 150))
# Duotone's two colors before any are picked: a deep blue in the shadows, a warm ochre in the lights.
DEFAULT_DUOTONE = (("", (28, 52, 96)), ("", (232, 184, 96)))
# Sepia's colors, dark to light: a near-black brown, sepia, a light tan and cream.
SEPIA_COLORS = ((34, 24, 18), (112, 66, 20), (196, 152, 104), (246, 236, 214))
# The lightness Duotone's ramp starts at and ends at, past its two colors (CIE L*): a near-black and a near-white, so
# a page in two light or two dark colors still has its darks and its lights.
_DUOTONE_ENDS_LSTAR = (8.0, 97.0)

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
# A ramp's mixes per side (paint to black, paint to white), and the steps of L* a pixel is looked up at.
_RAMP_MIXES = 400
_LSTAR_STEPS = 4096


def check(look: str, anchors: tuple = ()) -> None:
    """Raises ValueError if ``look`` is not one of ``LOOKS``, or takes fewer colors than ``anchors`` ((name, RGB)
    each) gives; fewer are filled out with the defaults (``anchors_for``)."""
    if look not in LOOKS:
        raise ValueError(f"there is no look {look!r}: {', '.join(LOOKS)}")
    if len(anchors) > ANCHORS[look]:
        raise ValueError(f"{look} takes {ANCHORS[look]} colors, not {len(anchors)}")


def anchors_for(look: str, anchors: tuple = ()) -> tuple:
    """The colors ``look`` is made with: ``anchors``, cut or filled out with the defaults to as many as it takes."""
    wanted = ANCHORS[look] if look in ANCHORS else 0
    defaults = DEFAULT_DUOTONE if look == DUOTONE else (DEFAULT_PAINT,)
    return tuple(anchors[:wanted]) + defaults[len(anchors[:wanted]):wanted]


def apply(look: str, image_bgr: np.ndarray, anchors: tuple = ()) -> np.ndarray:
    """``image_bgr`` (HxWx3 uint8) in ``look``, made with ``anchors``: itself for Colors, else a new array."""
    check(look, anchors)
    anchors = anchors_for(look, anchors)
    if look == COLORS:
        return image_bgr
    if look == GRAYS:
        return grays(image_bgr)
    colors, lstar = _ramp(look, _key(anchors))
    low, high = float(lstar[0]), float(lstar[-1])
    picture = _lstar(_LINEAR[image_bgr] @ _LUMINANCE_BGR)
    return colors[_nearest(lstar, low + (high - low) * picture / 100.0)]


def grays(image_bgr: np.ndarray) -> np.ndarray:
    """HxWx3 uint8: each pixel of ``image_bgr`` the gray as light as it (its CIE L*)."""
    luminance = _LINEAR[image_bgr] @ _LUMINANCE_BGR
    gray = _ENCODE[np.rint(np.clip(luminance, 0.0, 1.0) * _ENCODE_STEPS).astype(np.int32)]
    return np.repeat(gray[..., None], 3, axis=2)


def ramp(look: str, anchors: tuple = ()) -> np.ndarray:
    """Nx3 uint8 BGR: ``look``'s colors from dark to light, each a step of lightness (the grays: all 256)."""
    check(look, anchors)
    anchors = anchors_for(look, anchors)
    if look == COLORS:
        raise ValueError("Colors has no ramp")
    if look == GRAYS:
        return np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    return _ramp(look, _key(anchors))[0]


def on_look(look: str, colors_bgr: np.ndarray, anchors: tuple = (), free: np.ndarray | None = None) -> np.ndarray:
    """Nx3 uint8: each of ``colors_bgr`` (Nx3 uint8) put on ``look``: itself in Colors, else the look's color as light
    as it. The palette is chosen from the picture in its look, in Lab rounded to 8 bits, which leaves a color a level
    or two off the look; this takes it back onto the look. With ``free`` (N bools), only the colors it marks: the
    others are a subject's kept in color."""
    check(look, anchors)
    anchors = anchors_for(look, anchors)
    if look == COLORS:
        return colors_bgr
    if free is not None:
        found = np.array(colors_bgr, dtype=np.uint8).reshape(-1, 3)
        if np.any(free):
            found[free] = on_look(look, found[free], anchors)
        return found
    colors = np.asarray(colors_bgr, dtype=np.uint8).reshape(-1, 1, 3)
    if look == GRAYS:
        return grays(colors).reshape(-1, 3)
    ramp_colors, lstar = _ramp(look, _key(anchors))
    return ramp_colors[_nearest(lstar, _lstar(_LINEAR[colors] @ _LUMINANCE_BGR))].reshape(-1, 3)


def kept_apart(
    look: str, labels: np.ndarray, palette_bgr: np.ndarray, margin: float, anchors: tuple = (),
    free: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``labels`` and ``palette_bgr`` (``on_look``'s) with every two colors at least ``margin`` CIEDE2000 apart: put
    on the look, two colors chosen apart can come closer, and those are merged as ``quantize`` merges, the closest
    pair first, into the color their pixels average to, on the look. A label past the palette (line art's ink) keeps
    its place after it. The arrays given are left as they are.

    With ``free`` (a bool per color), only the colors it marks are on the look; the others are a subject's, kept in
    color (Subject in color). Two of the subject's merge into their average, as ``quantize`` merges; a subject's color
    closer than ``margin`` to one on the look merges into that one, which stays on the look."""
    from tessellatum.core.color import pairwise_de00

    palette = np.asarray(palette_bgr, dtype=np.uint8)
    if look == COLORS or len(palette) < 2:
        return labels, palette
    free = np.ones(len(palette), dtype=bool) if free is None else np.array(free, dtype=bool)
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
        if free[keep] and free[gone]:
            palette[keep] = on_look(look, np.rint(mean).astype(np.uint8)[None], anchors)[0]
        elif free[keep] or free[gone]:  # the subject's color into the look's: it stays on the look
            palette[keep] = palette[keep] if free[keep] else palette[gone]
            free[keep] = True
        else:
            palette[keep] = np.rint(mean).astype(np.uint8)
        counts[keep] = total
        labels[labels == gone] = keep
        labels[labels > gone] -= 1
        palette, counts = np.delete(palette, gone, axis=0), np.delete(counts, gone)
        free = np.delete(free, gone)
    return labels, palette


def margin_de00(look: str, margin: float, look_margin: float) -> float:
    """The palette's margin on a page in ``look``: the color margin ``margin`` in Colors, the look's ``look_margin`` in
    any other. A look's colors step along a ramp, lightness alone for the grays, and close steps split a gradient or a
    texture into bands of small regions, so the levels keep them further apart than colors at the coarse ones
    (``difficulty.PRESETS``); on a screen too, whose 2.5 grew one-paint pages 32-54% in regions (feature-research
    R4b)."""
    return margin if look == COLORS else look_margin


def recipe_paints(look: str, anchors: tuple = ()) -> tuple:
    """The paints a page in ``look`` is mixed from, (name, RGB) each, for its legend's recipes: One paint's tube, the
    white and the black; none if the tube is a picked color (no name: no tube to mix from), or for any other look."""
    if look != ONE_PAINT or not anchors or not anchors[0][0]:
        return ()
    return (tuple(anchors[0]), WHITE, BLACK)


def _key(anchors: tuple) -> tuple:
    """``anchors``' colors, hashable: the ramp's cache key (a name changes no color)."""
    return tuple(tuple(int(v) for v in rgb) for _name, rgb in anchors)


@lru_cache(maxsize=32)
def _ramp(look: str, rgbs: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(colors, lstar): ``look``'s ramp for the anchor colors ``rgbs``, Nx3 uint8 BGR from dark to light, each color
    once, and each one's L*, rising."""
    from tessellatum.core import mixing

    if look == SEPIA:
        return _lab_ramp(np.array(SEPIA_COLORS, dtype=np.uint8))
    if look == DUOTONE:
        return _lab_ramp(np.array(rgbs, dtype=np.uint8), ends=_DUOTONE_ENDS_LSTAR)
    if look != ONE_PAINT:
        raise ValueError(f"{look} has no ramp")
    paint = np.array([rgbs[0], BLACK[1], WHITE[1]], dtype=np.uint8)
    curves = mixing.reflectance(paint)
    share = np.linspace(0.0, 1.0, _RAMP_MIXES + 1)
    # Black into the paint, then white: the paint's own color between them.
    shades = mixing.seen_rgb(mixing.mix(curves[[0, 1]], np.stack([1 - share, share], axis=1)))[::-1]
    tints = mixing.seen_rgb(mixing.mix(curves[[0, 2]], np.stack([1 - share, share], axis=1)))[1:]
    return _rising(np.concatenate([shades, tints]))


def _lab_ramp(colors_rgb: np.ndarray, ends: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A ramp through ``colors_rgb`` (Nx3 uint8 sRGB), taken dark to light, made in CIELAB between each two; with
    ``ends``, from the darkest color's hue at the first L* to the lightest's at the second, past them."""
    import cv2

    lab = cv2.cvtColor(colors_rgb.reshape(-1, 1, 3)[:, :, ::-1], cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float64)
    lab[:, 0] *= 100 / 255  # 8-bit Lab to L* 0-100
    lab[:, 1:] -= 128
    lab = lab[np.argsort(lab[:, 0], kind="stable")]
    if ends is not None:
        dark, light = lab[0].copy(), lab[-1].copy()
        # The near-black keeps a little of the shadows' color, the near-white a little of the lights'.
        dark[0], dark[1:] = min(ends[0], dark[0]), dark[1:] * 0.35
        light[0], light[1:] = max(ends[1], light[0]), light[1:] * 0.15
        lab = np.vstack([dark, lab, light])
    steps = []
    for start, stop in zip(lab[:-1], lab[1:]):
        count = max(2, int(np.ceil(np.linalg.norm(stop - start) * 4)))  # a step every quarter of a unit of Lab
        steps.append(start + (stop - start) * np.linspace(0, 1, count, endpoint=False)[:, None])
    steps.append(lab[-1:])
    found = np.vstack(steps)
    eight_bit = np.empty_like(found)
    eight_bit[:, 0] = found[:, 0] * 255 / 100
    eight_bit[:, 1:] = found[:, 1:] + 128
    bgr = cv2.cvtColor(np.clip(np.rint(eight_bit), 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_Lab2BGR)
    return _rising(bgr.reshape(-1, 3)[:, ::-1])


def _rising(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(colors, lstar): the ramp ``rgb`` (Nx3 uint8, dark to light) as BGR, each color once, kept where it is lighter
    than every color before it, and each one's L*."""
    bgr = np.ascontiguousarray(rgb[:, ::-1])
    lstar = _lstar(_LINEAR[bgr] @ _LUMINANCE_BGR)
    # Each step of lightness once, in order: a mix no lighter than the one before it adds nothing to a ramp by L*.
    keep = np.concatenate([[True], lstar[1:] > np.maximum.accumulate(lstar)[:-1]])
    bgr, lstar = bgr[keep], lstar[keep]
    _code, first = np.unique(bgr.astype(np.int64) @ np.array([65536, 256, 1]), return_index=True)
    order = np.sort(first)
    return bgr[order], lstar[order]


def _lstar(luminance: np.ndarray) -> np.ndarray:
    """CIE L* of relative luminance ``luminance`` (0-1)."""
    y = np.clip(np.asarray(luminance, dtype=np.float64), 0.0, 1.0)
    return np.where(y > 216 / 24389, 116 * np.cbrt(y) - 16, y * 24389 / 27)


def _nearest(lstar: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """The index into ``lstar`` (rising) of the value nearest each of ``wanted``."""
    right = np.clip(np.searchsorted(lstar, wanted), 1, len(lstar) - 1)
    left = right - 1
    return np.where(np.abs(wanted - lstar[left]) <= np.abs(lstar[right] - wanted), left, right)
