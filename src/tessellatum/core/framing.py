"""How a picture is framed before its page is made: mirrored, turned by quarter turns, straightened by a few degrees,
and cropped. The picture itself is never changed; the framing is a setting, and ``apply`` makes the framed picture the
page is made of.

The steps, in this order:

1. ``mirrored``: the picture flipped left to right.
2. ``quarter_turns``: turned clockwise that many quarter turns (0 to 3).
3. ``angle``: straightened, turned that many degrees counterclockwise (at most ``MAX_ANGLE`` either way), and cut to
   the largest rectangle of the turned picture's shape inside it, so that no corner of the page is blank.
4. ``crop``: the part kept, (left, top, right, bottom) as shares of the picture after the steps before, rounded to
   whole pixels.

Mirroring, quarter turns and the crop move pixels as they are: a picture framed by them is the same pixels as the
picture cut and turned in another app, and its page the same page. Only straightening resamples (Lanczos).

The painter's detail strokes and region edits stay in the picture's own frame, as painted (see ``strokes`` and
``edits``), whatever the framing; ``to_framed`` and ``to_picture`` carry points between the two frames, and
``framed_strokes`` and ``framed_edits`` give the pipeline the painter's work in the framed picture's. An edit with a
point outside the frame is left as it is there, off the picture, and not made (``edits.OUTSIDE_FRAME``); framed wider,
it is made again.

A framing other than the identity is made for a picture of one ``size`` (width, height): straightening and the crop's
rounding are worked out in its pixels. The identity is one value, ``IDENTITY``, whatever size it was made with.

Qt-free: NumPy, OpenCV and Pillow only.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tessellatum.core.edits import RegionEdit
from tessellatum.core.strokes import DetailStroke

MAX_ANGLE = 45.0  # degrees, either way: beyond it, a quarter turn the other way is nearer
FULL = (0.0, 0.0, 1.0, 1.0)  # a crop that keeps the whole picture
SUBJECT_ROOM = 0.05  # Crop to subject: the room left about the subject, a side, as a share of its width or height
LEAST_SUBJECT = 0.02  # a subject over less of the picture than this is none to crop to
SPECK = 0.001  # a patch of the subject's pixels under this share of the picture is a speck, left out of its box

# The EXIF Orientation tag's values (TIFF 6.0, tag 274): how the stored pixels are to be turned to be seen upright, as
# (mirrored, clockwise quarter turns) in this module's order of steps.
_EXIF = {
    1: (False, 0), 2: (True, 0), 3: (False, 2), 4: (True, 2),
    5: (True, 3), 6: (False, 1), 7: (True, 1), 8: (False, 3),
}
_EXIF_ORIENTATION = 0x0112


@dataclass(frozen=True)
class Framing:
    """A picture's framing (see the module): ``size``, the (width, height) of the picture it frames (None only for
    the identity), ``mirrored``, ``quarter_turns`` clockwise, ``angle`` in degrees counterclockwise, and ``crop``.

    Raises ValueError for a framing that can't be: turns other than 0 to 3, an angle beyond ``MAX_ANGLE``, a crop
    outside the picture or empty, or no size for a framing that changes anything.
    """

    size: tuple[int, int] | None = None
    mirrored: bool = False
    quarter_turns: int = 0
    angle: float = 0.0
    crop: tuple[float, float, float, float] = FULL

    def __post_init__(self):
        if not isinstance(self.mirrored, bool):
            raise ValueError("a framing is mirrored or not")
        if isinstance(self.quarter_turns, bool) or not isinstance(self.quarter_turns, int) \
                or not 0 <= self.quarter_turns <= 3:
            raise ValueError("a framing turns the picture 0 to 3 quarter turns")
        if isinstance(self.angle, bool) or not isinstance(self.angle, (int, float)) or not math.isfinite(self.angle) \
                or abs(self.angle) > MAX_ANGLE:
            raise ValueError(f"a framing straightens the picture at most {MAX_ANGLE:g} degrees either way")
        object.__setattr__(self, "angle", float(self.angle))
        crop = tuple(float(v) for v in self.crop)
        if len(crop) != 4 or not all(math.isfinite(v) for v in crop):
            raise ValueError("a crop is four shares of the picture: left, top, right, bottom")
        left, top, right, bottom = crop
        if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
            raise ValueError("a crop lies on the picture, its left before its right and its top above its bottom")
        object.__setattr__(self, "crop", crop)
        if self.size is not None:
            size = tuple(self.size)
            if len(size) != 2 or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size):
                raise ValueError("a framing's picture size is its width and height in pixels")
            object.__setattr__(self, "size", size)
            if self.is_identity:
                object.__setattr__(self, "size", None)  # the identity frames any picture: one value, ``IDENTITY``
        elif not self.is_identity:
            raise ValueError("a framing that changes the picture is made for a picture of a size")

    @property
    def is_identity(self) -> bool:
        """Whether it frames the picture as it is."""
        return not self.mirrored and self.quarter_turns == 0 and self.angle == 0.0 and self.crop == FULL

    def for_size(self, size: tuple[int, int]) -> bool:
        """Whether it can frame a picture of ``size`` (width, height): the identity frames any."""
        return self.is_identity or self.size == tuple(size)

    # -- Sizes ----------------------------------------------------------------------------------------------------
    def turned_size(self) -> tuple[int, int]:
        """The picture's (width, height) after its quarter turns."""
        w, h = self._picture_size()
        return (h, w) if self.quarter_turns % 2 else (w, h)

    def straightened_size(self) -> tuple[int, int]:
        """The (width, height) of the largest rectangle of the turned picture's shape inside it straightened."""
        w, h = self.turned_size()
        if self.angle == 0.0:
            return w, h
        a = math.radians(abs(self.angle))
        c, s = math.cos(a), math.sin(a)
        # A rectangle k*w by k*h about the middle fits in the w by h one turned by the angle while its corners do:
        # in the turned one's frame, they lie (k/2)(w c + h s) and (k/2)(w s + h c) from the middle.
        k = min(w / (w * c + h * s), h / (w * s + h * c))
        return max(1, math.floor(w * k + 1e-9)), max(1, math.floor(h * k + 1e-9))

    def crop_box(self) -> tuple[int, int, int, int]:
        """The crop in the straightened picture's pixels: (left, top, right, bottom), at least a pixel each way."""
        w, h = self.straightened_size()
        left, top, right, bottom = self.crop
        x0, x1 = min(w - 1, round(left * w)), round(right * w)
        y0, y1 = min(h - 1, round(top * h)), round(bottom * h)
        return x0, y0, max(x0 + 1, min(w, x1)), max(y0 + 1, min(h, y1))

    def framed_size(self) -> tuple[int, int]:
        """The framed picture's (width, height)."""
        x0, y0, x1, y1 = self.crop_box()
        return x1 - x0, y1 - y0

    def _picture_size(self) -> tuple[int, int]:
        if self.size is None:
            raise ValueError("the identity framing has no size of its own: it frames any picture as it is")
        return self.size

    # -- The picture ----------------------------------------------------------------------------------------------
    def apply(self, image: np.ndarray) -> np.ndarray:
        """``image`` (HxW or HxWxC) framed: ``image`` itself for the identity, otherwise a new array. Raises ValueError
        for a picture of another size than the framing's."""
        if self.is_identity:
            return image
        h, w = image.shape[:2]
        if (w, h) != self.size:
            raise ValueError(f"a framing made for a {self.size[0]} x {self.size[1]} picture, not a {w} x {h} one")
        framed = image[:, ::-1] if self.mirrored else image
        if self.quarter_turns:
            framed = np.rot90(framed, -self.quarter_turns)  # np.rot90 turns counterclockwise
        if self.angle != 0.0:
            framed = cv2.warpAffine(
                np.ascontiguousarray(framed), self._straighten_matrix(), self.straightened_size(),
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE,
            )
        x0, y0, x1, y1 = self.crop_box()
        return np.ascontiguousarray(framed[y0:y1, x0:x1])

    def _straighten_matrix(self) -> np.ndarray:
        """The affine map from the turned picture's pixels to the straightened one's, pixel middles at whole numbers
        (as OpenCV takes it): ``_straighten`` on pixel middles."""
        w, h = self.turned_size()
        wo, ho = self.straightened_size()
        c, s = self._cos_sin()
        return np.array([
            [c, s, c * (0.5 - w / 2) + s * (0.5 - h / 2) + wo / 2 - 0.5],
            [-s, c, -s * (0.5 - w / 2) + c * (0.5 - h / 2) + ho / 2 - 0.5],
        ], dtype=np.float64)

    def _cos_sin(self) -> tuple[float, float]:
        a = math.radians(self.angle)
        return math.cos(a), math.sin(a)

    # -- Points ---------------------------------------------------------------------------------------------------
    def to_framed(self, points) -> np.ndarray:
        """``points`` (Nx2, (x, y) as shares of the picture's width and height) as shares of the framed picture's:
        outside 0 to 1 where they fall outside the frame."""
        p = np.array(points, dtype=np.float64).reshape(-1, 2)
        if self.is_identity:
            return p
        w, h = self._picture_size()
        x, y = p[:, 0] * w, p[:, 1] * h
        if self.mirrored:
            x = w - x
        for _ in range(self.quarter_turns):
            x, y, w, h = h - y, x, h, w  # a clockwise quarter turn: the top left corner goes to the top right
        if self.angle != 0.0:
            c, s = self._cos_sin()
            wo, ho = self.straightened_size()
            dx, dy = x - w / 2, y - h / 2
            x, y = c * dx + s * dy + wo / 2, -s * dx + c * dy + ho / 2
        x0, y0, x1, y1 = self.crop_box()
        return np.stack([(x - x0) / (x1 - x0), (y - y0) / (y1 - y0)], axis=1)

    def to_picture(self, points) -> np.ndarray:
        """``points`` (Nx2, shares of the framed picture) as shares of the picture's own width and height: the
        inverse of ``to_framed``."""
        p = np.array(points, dtype=np.float64).reshape(-1, 2)
        if self.is_identity:
            return p
        x0, y0, x1, y1 = self.crop_box()
        x, y = x0 + p[:, 0] * (x1 - x0), y0 + p[:, 1] * (y1 - y0)
        w, h = self.turned_size()
        if self.angle != 0.0:
            c, s = self._cos_sin()
            wo, ho = self.straightened_size()
            dx, dy = x - wo / 2, y - ho / 2
            x, y = c * dx - s * dy + w / 2, s * dx + c * dy + h / 2
        for _ in range(self.quarter_turns):
            x, y, w, h = y, w - x, h, w  # a counterclockwise quarter turn undoes a clockwise one
        if self.mirrored:
            x = w - x
        return np.stack([x / w, y / h], axis=1)

    def kept_on_picture(self, points) -> tuple[tuple[float, float], ...]:
        """``points``, painted on the framed picture (shares of it), as shares of the picture, where the painter's
        strokes and edits are kept: on it, a point on the frame's edge exactly on the picture's."""
        if self.is_identity:
            return _tuples(points)
        return _tuples(np.clip(self.to_picture(points), 0.0, 1.0))

    def scale(self) -> float:
        """How many times longer the framed picture's long edge is than the picture's, as a share: a stroke's radius,
        a share of the long edge, is this many times smaller in the frame."""
        if self.is_identity:
            return 1.0
        return max(self.framed_size()) / max(self._picture_size())

    # -- The painter's work, in the frame ------------------------------------------------------------------------
    def framed_strokes(self, strokes: tuple[DetailStroke, ...]) -> tuple[DetailStroke, ...]:
        """``strokes`` in the framed picture's frame, for the pipeline; the ones that cover none of it left out. Their
        points may lie off the framed picture, where they were painted outside the frame."""
        if self.is_identity or not strokes:
            return strokes
        scale = self.scale()
        kept = []
        for stroke in strokes:
            points = self.to_framed(stroke.points)
            radius = stroke.radius / scale
            reach = radius * max(self.framed_size()) / min(self.framed_size())  # the radius as a share of the short edge
            if (points.max(axis=0) < -reach).any() or (points.min(axis=0) > 1 + reach).any():
                continue
            kept.append(_unchecked(
                DetailStroke, kind=stroke.kind, radius=float(radius), points=_tuples(points), regions=stroke.regions,
                smoothing=stroke.smoothing,
            ))
        return tuple(kept)

    def framed_edits(self, edits: tuple[RegionEdit, ...]) -> tuple[RegionEdit, ...]:
        """``edits`` in the framed picture's frame, for the pipeline, every one: one with a point off the framed
        picture keeps it there, and isn't made (see ``edits.OUTSIDE_FRAME``)."""
        if self.is_identity or not edits:
            return edits
        return tuple(
            _unchecked(RegionEdit, kind=edit.kind, points=_tuples(self.to_framed(edit.points)), rgb=edit.rgb)
            for edit in edits
        )


IDENTITY = Framing()


def _tuples(points: np.ndarray) -> tuple[tuple[float, float], ...]:
    return tuple((float(x), float(y)) for x, y in points)


def _unchecked(cls, **fields):
    """A frozen ``cls`` (``DetailStroke`` or ``RegionEdit``) with ``fields`` as they are, without its checks: they
    hold the painter's work to the picture, and a framed copy may lie partly off the framed one. Only the pipeline
    gets these; what a document or a project keeps is always checked."""
    item = object.__new__(cls)
    for name, value in fields.items():
        object.__setattr__(item, name, value)
    return item


# -- EXIF ----------------------------------------------------------------------------------------------------------
def exif_orientation(source: Path | bytes) -> int:
    """The EXIF Orientation tag of a picture file (its path, or its bytes): 1 to 8, 1 if it has none or another
    value."""
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source) as image:
            value = image.getexif().get(_EXIF_ORIENTATION, 1)
    except Exception:  # noqa: BLE001 - a file whose tags can't be read is taken as it is stored
        return 1
    return value if value in _EXIF else 1


def from_exif(orientation: int, size: tuple[int, int]) -> Framing:
    """The framing that shows a picture of ``size`` (width, height), stored with the EXIF ``orientation`` (1 to 8), the
    way its camera held it; the identity for 1 or a value there isn't."""
    mirrored, turns = _EXIF.get(orientation, (False, 0))
    if not mirrored and not turns:
        return IDENTITY
    return Framing(size=tuple(int(v) for v in size), mirrored=mirrored, quarter_turns=turns)


# -- Crop to subject -----------------------------------------------------------------------------------------------
def subject_crop(
    mask: np.ndarray, aspect: float | None = None, room: float = SUBJECT_ROOM, least: float = LEAST_SUBJECT,
) -> tuple[float, float, float, float] | None:
    """A crop about the subject: ``mask`` is its pixels on the picture as framed before the crop (turned, mirrored,
    straightened). Its box, specks left out, with ``room`` of its width and height more on each side, on the picture;
    with ``aspect`` (width over height, in pixels), grown on its shorter side about its middle to that shape, as far as
    the picture allows. None if the subject is under ``least`` of the picture: no subject stands out to crop to."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or 0 in mask.shape:
        raise ValueError(f"expected a 2-D mask, got {mask.shape}")
    h, w = mask.shape
    if mask.mean() < least:
        return None
    count, _labels, stats, _centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    kept = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= SPECK * w * h]
    if not kept:
        return None
    x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in kept)
    y0 = min(stats[i, cv2.CC_STAT_TOP] for i in kept)
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in kept)
    y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in kept)
    pad_x, pad_y = room * (x1 - x0), room * (y1 - y0)
    left, top = max(0.0, x0 - pad_x), max(0.0, y0 - pad_y)
    right, bottom = min(float(w), x1 + pad_x), min(float(h), y1 + pad_y)
    if aspect is not None:
        width, height = right - left, bottom - top
        if width / height < aspect:
            width = height * aspect
        else:
            height = width / aspect
        fit = min(1.0, w / width, h / height)  # never larger than the picture
        width, height = width * fit, height * fit
        cx = min(max((left + right) / 2, width / 2), w - width / 2)
        cy = min(max((top + bottom) / 2, height / 2), h - height / 2)
        left, right, top, bottom = cx - width / 2, cx + width / 2, cy - height / 2, cy + height / 2
    return (max(0.0, left / w), max(0.0, top / h), min(1.0, right / w), min(1.0, bottom / h))
