"""The picture's framing (``core.framing``): mirroring, quarter turns and crops move pixels exactly, so a framed picture
is the picture cut and turned in another app; straightening leaves no blank corner; points go between the picture's
frame and the framed one and back; the painter's strokes and edits follow the picture, and an edit the frame leaves
out is kept and not made; the EXIF orientation tag gives the framing a camera asks for."""

import io
import math

import numpy as np
import pytest
from PIL import Image, ImageOps

from tessellatum.core import edits as region_edits
from tessellatum.core.edits import MERGE, OUTSIDE_FRAME, RECOLOR, SPLIT, RegionEdit, apply_edits
from tessellatum.core.framing import (
    FULL,
    IDENTITY,
    MAX_ANGLE,
    Framing,
    exif_orientation,
    from_exif,
    subject_crop,
)
from tessellatum.core.strokes import MORE, DetailStroke

W, H = 64, 40  # a picture wider than tall, so that a turn shows


def _picture(w=W, h=H) -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _framings():
    yield Framing(size=(W, H), mirrored=True)
    for turns in (1, 2, 3):
        yield Framing(size=(W, H), quarter_turns=turns)
        yield Framing(size=(W, H), mirrored=True, quarter_turns=turns, crop=(0.1, 0.2, 0.7, 0.9))
    yield Framing(size=(W, H), crop=(0.25, 0.0, 1.0, 0.5))
    for angle in (0.7, -12.0, MAX_ANGLE):
        yield Framing(size=(W, H), angle=angle)
        yield Framing(size=(W, H), mirrored=True, quarter_turns=3, angle=-angle, crop=(0.05, 0.1, 0.8, 0.95))


def test_the_identity_frames_any_picture_as_it_is():
    image = _picture()
    assert IDENTITY.is_identity and IDENTITY.apply(image) is image
    assert IDENTITY.for_size((5, 7)) and IDENTITY.scale() == 1.0
    points = np.array([[0.2, 0.3], [1.0, 0.0]])
    assert np.array_equal(IDENTITY.to_framed(points), points) and np.array_equal(IDENTITY.to_picture(points), points)
    strokes = (DetailStroke(MORE, 0.1, ((0.5, 0.5),)),)
    assert IDENTITY.framed_strokes(strokes) is strokes


def test_the_painters_work_is_kept_on_the_picture_where_it_was_painted_and_never_off_it():
    # A point painted on the framed picture, kept on the picture as plain floats: on the identity as it is; through a
    # framing, where to_picture puts it; a point on the frame's edge, a hair off by rounding, exactly on the picture.
    assert IDENTITY.kept_on_picture(np.array([[0.2, 0.3]])) == ((0.2, 0.3),)
    framing = Framing(size=(W, H), mirrored=True, quarter_turns=1, angle=7.0, crop=(0.1, 0.2, 0.7, 0.9))
    points = [(0.25, 0.5), (0.0, 0.0), (1.0, 1.0)]
    kept = framing.kept_on_picture(points)
    assert all(type(v) is float and 0.0 <= v <= 1.0 for point in kept for v in point)
    assert np.allclose(kept[0], framing.to_picture(points)[0])
    assert np.allclose(np.clip(framing.to_picture(points), 0.0, 1.0), kept)


def test_mirroring_turning_and_cropping_move_the_pixels_as_they_are():
    image = _picture()
    assert np.array_equal(Framing(size=(W, H), mirrored=True).apply(image), image[:, ::-1])
    for turns in (1, 2, 3):
        framed = Framing(size=(W, H), quarter_turns=turns).apply(image)
        assert np.array_equal(framed, np.rot90(image, -turns))
    # A crop is the pixels cut out, rounded to whole ones: the picture cut in another app.
    framed = Framing(size=(W, H), crop=(0.25, 0.0, 1.0, 0.5)).apply(image)
    assert np.array_equal(framed, image[0:20, 16:64]) and framed.flags.c_contiguous


def test_each_exif_orientation_shows_the_picture_as_pillow_turns_it_upright():
    image = _picture()
    for orientation in range(1, 9):
        stored = Image.fromarray(image)
        exif = stored.getexif()
        exif[0x0112] = orientation
        data = io.BytesIO()
        stored.save(data, "JPEG", exif=exif, quality=100)
        assert exif_orientation(data.getvalue()) == orientation
        upright = np.asarray(ImageOps.exif_transpose(Image.fromarray(image).copy() if orientation == 1 else
                                                     _tagged(image, orientation)))
        assert np.array_equal(from_exif(orientation, (W, H)).apply(image), upright), orientation
    assert from_exif(1, (W, H)) is IDENTITY and from_exif(9, (W, H)) is IDENTITY
    assert exif_orientation(b"not a picture") == 1


def _tagged(image: np.ndarray, orientation: int) -> Image.Image:
    tagged = Image.fromarray(image)
    tagged.getexif()[0x0112] = orientation
    return tagged


def test_straightening_leaves_no_blank_corner_and_keeps_the_picture_s_shape():
    for angle in (1.0, -7.5, 30.0, MAX_ANGLE):
        framing = Framing(size=(W, H), angle=angle)
        w, h = framing.straightened_size()
        assert w <= W and h <= H and abs(w / h - W / H) < 0.1
        # Every corner of the straightened picture comes from inside the picture.
        corners = framing.to_picture([[0, 0], [1, 0], [0, 1], [1, 1]])
        assert (corners >= -1e-9).all() and (corners <= 1 + 1e-9).all()
    # Uniform pictures stay uniform: no blank corner comes in.
    flat = np.full((H, W, 3), 120, np.uint8)
    assert (Framing(size=(W, H), angle=20.0).apply(flat) == 120).all()


@pytest.mark.parametrize("framing", list(_framings()))
def test_points_go_to_the_frame_and_back(framing):
    rng = np.random.default_rng(1)
    points = rng.random((50, 2))
    there = framing.to_framed(points)
    assert np.allclose(framing.to_picture(there), points, atol=1e-12)


@pytest.mark.parametrize("framing", [f for f in _framings() if f.angle == 0.0])
def test_a_point_is_where_its_pixel_went(framing):
    image = np.zeros((H, W), np.int32)
    image.flat[:] = np.arange(W * H)
    framed = framing.apply(image)
    fh, fw = framed.shape
    for y in range(0, fh, 3):
        for x in range(0, fw, 5):
            u, v = framing.to_picture([[(x + 0.5) / fw, (y + 0.5) / fh]])[0]
            assert framed[y, x] == image[int(v * H), int(u * W)]


def test_a_straightened_point_is_near_where_its_pixel_went():
    image = np.zeros((H * 4, W * 4), np.uint8)
    image[60:64, 100:104] = 255  # a dot
    framing = Framing(size=(W * 4, H * 4), angle=10.0)
    framed = framing.apply(image)
    ys, xs = np.nonzero(framed > 128)
    fh, fw = framed.shape
    x, y = framing.to_framed([[102 / (W * 4), 62 / (H * 4)]])[0]
    assert abs(xs.mean() + 0.5 - x * fw) < 1.0 and abs(ys.mean() + 0.5 - y * fh) < 1.0


def test_a_framing_that_can_t_be_is_refused():
    for kwargs in (
        {"size": (W, H), "quarter_turns": 4},
        {"size": (W, H), "quarter_turns": True},
        {"size": (W, H), "angle": MAX_ANGLE + 1},
        {"size": (W, H), "angle": float("nan")},
        {"size": (W, H), "crop": (0.5, 0.0, 0.5, 1.0)},
        {"size": (W, H), "crop": (0.0, 0.0, 1.1, 1.0)},
        {"size": (W, 0), "mirrored": True},
        {"mirrored": True},  # no size
        {"size": (W, H), "mirrored": 1},
    ):
        with pytest.raises(ValueError):
            Framing(**kwargs)
    with pytest.raises(ValueError):
        Framing(size=(W, H), mirrored=True).apply(_picture(W + 1, H))
    assert Framing(size=(W, H), crop=FULL) == Framing(size=(W, H))  # the identity, made for a size
    # A crop too thin for a pixel keeps one.
    assert Framing(size=(W, H), crop=(0.5, 0.5, 0.501, 0.501)).framed_size() == (1, 1)


def test_strokes_follow_the_picture_and_those_the_frame_leaves_out_are_dropped():
    framing = Framing(size=(W, H), quarter_turns=1, crop=(0.0, 0.0, 1.0, 0.5))  # the top half of the turned picture
    inside = DetailStroke(MORE, 0.05, ((0.1, 0.5), (0.3, 0.5)))  # the left of the picture: the top once turned
    outside = DetailStroke(MORE, 0.05, ((0.9, 0.5),))
    (framed,) = framing.framed_strokes((inside, outside))
    assert np.allclose(framed.points, framing.to_framed(inside.points))
    assert framed.radius == pytest.approx(inside.radius * W / max(framing.framed_size()))
    assert (framed.kind, framed.regions, framed.smoothing) == (inside.kind, inside.regions, inside.smoothing)


def test_an_edit_the_frame_leaves_out_is_kept_and_not_made():
    framing = Framing(size=(W, H), crop=(0.0, 0.0, 0.5, 1.0))  # the left half
    ids = np.zeros((H, W // 2), np.int32)
    ids[:, 16:] = 1
    edits = (
        RegionEdit(MERGE, ((0.1, 0.5), (0.4, 0.5))),  # both in the left half
        RegionEdit(RECOLOR, ((0.8, 0.5),), (1, 2, 3)),  # in the right half
        RegionEdit(SPLIT, ((0.2, 0.1), (0.7, 0.9))),  # crosses the frame's edge
    )
    framed = framing.framed_edits(edits)
    assert len(framed) == 3 and framed[1].points[0][0] > 1
    done = apply_edits(framed, ids, np.array([0, 1]), np.array([[0, 0, 0], [255, 255, 255]], np.uint8))
    assert done.outcomes[0].applied
    assert [o.reason for o in done.outcomes[1:]] == [OUTSIDE_FRAME, OUTSIDE_FRAME]
    assert done.footprints[1:] == (None, None)
    # Framed wider, it's made again: the painter's edit itself never changed.
    assert edits[1].points == ((0.8, 0.5),)


def test_an_edit_on_the_frame_s_edge_is_on_the_picture():
    framing = Framing(size=(W, H), mirrored=True, angle=5.0, crop=(0.1, 0.1, 0.9, 0.9))
    edge = framing.to_picture([[0.0, 0.5], [1.0, 1.0]])
    (edit,) = framing.framed_edits((RegionEdit(MERGE, tuple(map(tuple, edge))),))
    ids = np.zeros(framing.framed_size()[::-1], np.int32)
    done = apply_edits((edit,), ids, np.array([0]), np.zeros((1, 3), np.uint8))
    assert done.outcomes[0].reason == region_edits.SAME_REGION


def test_scale_is_the_framed_long_edge_over_the_picture_s():
    framing = Framing(size=(W, H), crop=(0.0, 0.0, 0.5, 0.5))
    assert framing.scale() == pytest.approx(32 / 64)
    turned = Framing(size=(W, H), quarter_turns=1)
    assert turned.framed_size() == (H, W) and turned.scale() == 1.0
    assert math.isclose(Framing(size=(W, H), angle=30.0).scale(), Framing(size=(W, H), angle=30.0).straightened_size()[0] / W)


# -- Crop to subject -------------------------------------------------------------------------------------------------
def _subject_mask(box, size=(400, 300)):
    mask = np.zeros((size[1], size[0]), bool)
    x0, y0, x1, y1 = box
    mask[y0:y1, x0:x1] = True
    return mask


def test_the_crop_to_subject_is_its_box_with_room_about_it():
    crop = subject_crop(_subject_mask((100, 60, 300, 180)))  # 200 x 120: 10 x 6 more a side
    assert crop == pytest.approx((90 / 400, 54 / 300, 310 / 400, 186 / 300))


def test_the_crop_to_subject_stays_on_the_picture_and_leaves_specks_out():
    mask = _subject_mask((0, 100, 200, 300))
    mask[5, 390] = True  # a speck far off: not the subject
    assert subject_crop(mask) == pytest.approx((0.0, 90 / 300, 210 / 400, 1.0))


def test_the_crop_to_subject_takes_the_crop_s_shape_by_growing():
    crop = subject_crop(_subject_mask((150, 50, 250, 250)), aspect=4 / 3)  # 100 x 200 + room: 110 x 220
    left, top, right, bottom = crop
    assert (right - left) * 400 / ((bottom - top) * 300) == pytest.approx(4 / 3)
    assert left <= 145 / 400 and right >= 255 / 400 and top <= 40 / 300 and bottom >= 260 / 300  # all kept
    # Too large for the picture that way round: as large as fits, about the subject's middle.
    left, top, right, bottom = subject_crop(_subject_mask((10, 10, 390, 290)), aspect=3.0)
    assert (left, right) == pytest.approx((0.0, 1.0)) and (right - left) * 400 / ((bottom - top) * 300) == pytest.approx(3)


def test_no_crop_to_subject_without_one():
    assert subject_crop(np.zeros((300, 400), bool)) is None
    assert subject_crop(_subject_mask((0, 0, 20, 20))) is None  # 400 px of 120,000: under 2%
