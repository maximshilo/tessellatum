import cv2
import numpy as np
import pytest

from tessellatum.core.color import MIN_PALETTE_DE00, bgr_to_lab, ciede2000, pairwise_de00
from tessellatum.core import quantize as quantize_module
from tessellatum.core.quantize import (
    _lab_centers_to_bgr,
    _merge_close_colors,
    _nearest_color,
    _sparse_bilateral,
    _toward_faces,
    bilateral_filter,
    quantize,
)

# Two colors a painter cannot tell apart (2.1 ΔE00) and two that stand well clear of them and of each other.
NEAR_BLUE, NEARER_BLUE, GREEN, CYAN = (60, 80, 120), (66, 86, 126), (30, 180, 30), (200, 200, 30)


@pytest.fixture
def two_near_colors_bgr() -> np.ndarray:
    """Four flat blocks, two of which are almost the same color and cover nine tenths and one tenth of their half."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:50, :90] = NEAR_BLUE
    image[:50, 90:] = NEARER_BLUE
    image[50:, :50] = GREEN
    image[50:, 50:] = CYAN
    return image


def test_quantize_keeps_every_cluster_whose_colors_stand_apart(sample_image_bgr):
    labels, palette = quantize(sample_image_bgr, num_colors=4, blur_sigma=5.0)

    assert labels.shape == sample_image_bgr.shape[:2]
    assert palette.shape == (4, 3)  # the fixture's four blocks are nowhere near each other
    assert set(np.unique(labels)).issubset(set(range(4)))


def test_quantize_merges_colors_closer_than_the_margin(two_near_colors_bgr):
    labels, palette = quantize(two_near_colors_bgr, num_colors=4, blur_sigma=0.0)

    assert len(palette) == 3  # the two blues became one
    assert pairwise_de00(palette).min() >= MIN_PALETTE_DE00
    assert set(np.unique(labels)) == set(range(3))
    # Both blue areas are painted in one color, the one their pixels average to -- which is
    # nine tenths of the way to the bigger one, not the midpoint between the two.
    assert labels[10, 10] == labels[10, 95]
    merged = palette[labels[10, 10]].astype(float)
    by_area = 0.9 * np.array(NEAR_BLUE) + 0.1 * np.array(NEARER_BLUE)
    midpoint = np.mean([NEAR_BLUE, NEARER_BLUE], axis=0)
    assert np.abs(merged - by_area).max() < np.abs(merged - midpoint).max()
    assert merged.tolist() == pytest.approx(by_area.tolist(), abs=1.5)


def test_quantize_without_a_margin_keeps_k_means_colors_as_they_are(two_near_colors_bgr):
    labels, palette = quantize(two_near_colors_bgr, num_colors=4, blur_sigma=0.0, min_de00=0.0)

    assert len(palette) == 4
    assert pairwise_de00(palette).min() < MIN_PALETTE_DE00
    assert set(np.unique(labels)) == set(range(4))


def test_quantize_labels_stay_inside_the_palette_it_returns(two_near_colors_bgr):
    labels, palette = quantize(two_near_colors_bgr, num_colors=12, blur_sigma=0.0)

    assert labels.min() >= 0
    assert labels.max() < len(palette)
    assert len(palette) <= 12


def test_merge_close_colors_joins_the_closest_pair_and_stops_at_the_margin():
    centers = cv2.cvtColor(
        np.array([NEAR_BLUE, NEARER_BLUE, GREEN, CYAN], dtype=np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB
    ).reshape(-1, 3).astype(np.float64)
    weights = np.array([300, 100, 50, 50])

    merged, group, _ = _merge_close_colors(centers, weights, MIN_PALETTE_DE00)

    assert group.tolist() == [0, 0, 2, 3]  # the two blues share a slot; which of them keeps it does not matter
    assert merged[0] == pytest.approx((centers[0] * 300 + centers[1] * 100) / 400)
    assert (merged[2:] == centers[2:]).all()  # colors that stand apart are left alone


def test_merge_close_colors_leaves_a_separated_palette_untouched():
    centers = cv2.cvtColor(
        np.array([NEAR_BLUE, GREEN, CYAN], dtype=np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB
    ).reshape(-1, 3).astype(np.float64)

    merged, group, _ = _merge_close_colors(centers, np.array([10, 10, 10]), MIN_PALETTE_DE00)

    assert group.tolist() == [0, 1, 2]
    assert (merged == centers).all()


def test_lab_centers_outside_the_8_bit_range_are_clipped_rather_than_wrapped():
    # k-means returns the mean of its cluster, and its float accumulation can land
    # just past 255: 255.34 on the reaper at Hard. Casting that to uint8 without
    # clipping first turns a value over 256 into black.
    inside, over = np.array([[255.0, 128.0, 128.0]]), np.array([[256.4, 128.0, 128.0]])

    assert _lab_centers_to_bgr(over).tolist() == _lab_centers_to_bgr(inside).tolist()
    assert _lab_centers_to_bgr(np.array([[-0.4, 128.0, 128.0]])).tolist() == _lab_centers_to_bgr(
        np.array([[0.0, 128.0, 128.0]])
    ).tolist()


def test_merge_close_colors_can_collapse_a_whole_run_of_near_colors():
    ramp = np.linspace(100, 118, 10)  # ten grays a couple of ΔE00 apart
    centers = np.stack([ramp, np.full(10, 128.0), np.full(10, 128.0)], axis=1)

    merged, group, _ = _merge_close_colors(centers, np.ones(10), MIN_PALETTE_DE00)

    kept = np.unique(group)
    assert len(kept) < 10
    assert pairwise_de00(_lab_centers_to_bgr(merged[kept])).min() >= MIN_PALETTE_DE00


def test_quantize_palette_sorted_by_lightness(sample_image_bgr):
    _, palette = quantize(sample_image_bgr, num_colors=4, blur_sigma=5.0)

    palette_lab = cv2.cvtColor(palette.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    lightness = list(palette_lab[:, 0])
    assert lightness == sorted(lightness)


def test_quantize_handles_no_smoothing(sample_image_bgr):
    labels, palette = quantize(sample_image_bgr, num_colors=3, blur_sigma=0.0)

    assert labels.dtype == np.int32
    assert palette.shape == (3, 3)


def test_sparse_bilateral_sampling_every_pixel_matches_opencv(sample_image_bgr):
    expected = cv2.bilateralFilter(sample_image_bgr, 0, 40.0, 20.0)

    actual = _sparse_bilateral(sample_image_bgr, 40.0, 20.0, spacing=1)

    diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    assert diff.max() <= 1  # float rounding only
    assert diff.mean() < 0.05


def test_bilateral_filter_stays_close_to_exact_filter(sample_image_bgr):
    # Easy-preset strength, where the sparse lattice is at its coarsest.
    expected = cv2.bilateralFilter(sample_image_bgr, 0, 72.0, 36.0)

    actual = bilateral_filter(sample_image_bgr, sigma_color=72.0, sigma_space=36.0)

    assert actual.shape == expected.shape and actual.dtype == np.uint8
    assert np.abs(actual.astype(np.int16) - expected.astype(np.int16)).mean() < 1.0


def _two_fills_and_a_line() -> tuple[np.ndarray, np.ndarray]:
    """Two flat fills either side of a black line 4 px wide, whose edges are anti-aliased: a column half ink either side."""
    green, blue = np.array((60, 160, 60)), np.array((200, 120, 40))
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    image[:, :47] = green
    image[:, 53:] = blue
    image[:, 47] = green // 2  # half ink, half fill
    image[:, 52] = blue // 2
    line = np.zeros((40, 100), dtype=bool)
    line[:, 48:52] = True
    return image, line


def test_the_ink_takes_no_color_and_its_edge_takes_the_color_of_the_fill_it_edges():
    image, line = _two_fills_and_a_line()

    labels, palette = quantize(image, 6, 0.0, ink=line, halo_px=1.0)

    assert (labels[line] == len(palette)).all() and (labels[~line] < len(palette)).all()
    # The fills' colors (to the rounding of 8-bit Lab), and nothing in between: the half-ink columns were never fitted.
    fills = np.array([(60, 160, 60), (200, 120, 40)])
    assert len(palette) == 2
    assert all(np.abs(fills - color).max(axis=1).min() <= 3 for color in palette.astype(int))
    left = labels[:, 0][0]
    right = labels[:, -1][0]
    assert left != right
    assert (labels[:, 47] == left).all() and (labels[:, 52] == right).all()
    # Given no ink, k-means spends colors on the line and its edges.
    _labels, all_colors = quantize(image, 6, 0.0)
    assert len(all_colors) > 2


def test_without_ink_the_colors_are_found_as_before(sample_image_bgr):
    plain = quantize(sample_image_bgr, 5, 1.0)
    no_ink = quantize(sample_image_bgr, 5, 1.0, ink=np.zeros(sample_image_bgr.shape[:2], dtype=bool), halo_px=2.0)

    assert (plain[0] == no_ink[0]).all() and (plain[1] == no_ink[1]).all()


def _nearest_fill(color, fills) -> tuple[int, ...]:
    """Which of ``fills`` a palette color is, to the rounding of 8-bit Lab (at most 3 per channel)."""
    difference = np.abs(np.asarray(fills, dtype=int) - np.asarray(color, dtype=int)).max(axis=1)
    assert difference.min() <= 3, f"{color} is none of the artwork's colors"
    return tuple(int(v) for v in np.asarray(fills)[int(difference.argmin())])


def _three_fills_and_ink(second: tuple[int, int, int] = (200, 120, 40)) -> tuple[np.ndarray, np.ndarray]:
    """Three flat fills separated by black lines 4 px wide, every edge anti-aliased half way."""
    image = np.zeros((60, 150, 3), dtype=np.uint8)
    fills = [(60, 160, 60), second, (240, 240, 240)]
    for index, fill in enumerate(fills):
        image[:, index * 50 : (index + 1) * 50] = fill
    line = np.zeros((60, 150), dtype=bool)
    for cut in (50, 100):
        line[:, cut - 2 : cut + 2] = True
        image[:, cut - 3] = np.array(fills[cut // 50 - 1]) // 2  # half ink, half the fill on its left
        image[:, cut + 2] = np.array(fills[cut // 50]) // 2
    return image, line


def test_line_art_takes_the_fills_own_colors_and_none_of_the_blends_between_them():
    image, line = _three_fills_and_ink()

    labels, palette = quantize(image, 12, 0.0, ink=line, halo_px=1.0)

    # Every fill is on the legend as the artwork painted it, and nothing else is: no mean of two fills, no
    # half-ink edge. K-means, which minimizes distance rather than picking the colors out, spends colors on those.
    assert len(palette) == 3
    fills = [(60, 160, 60), (200, 120, 40), (240, 240, 240)]
    assert sorted(_nearest_fill(color, fills) for color in palette) == sorted(fills)
    assert (labels[line] == len(palette)).all() and (labels[~line] < len(palette)).all()
    assert labels[30, 10] != labels[30, 60] != labels[30, 120]


def test_line_art_colors_do_not_depend_on_a_seed():
    image, line = _three_fills_and_ink()

    first = quantize(image, 12, 0.0, seed=0, ink=line, halo_px=1.0)
    again = quantize(image, 12, 0.0, seed=17, ink=line, halo_px=1.0)

    assert (first[0] == again[0]).all() and (first[1] == again[1]).all()


def test_line_art_keeps_the_margin_by_leaving_a_color_out_rather_than_by_mixing_two():
    # The second fill is a shade of the third, 5.8 ΔE00 from it: they cannot both be on the legend.
    image, line = _three_fills_and_ink(second=(228, 228, 228))
    assert pairwise_de00(np.array([(228, 228, 228), (240, 240, 240)], dtype=np.uint8)).min() < MIN_PALETTE_DE00

    _labels, palette = quantize(image, 12, 0.0, ink=line, halo_px=1.0)

    assert len(palette) == 2
    assert pairwise_de00(palette).min() >= MIN_PALETTE_DE00
    # The color kept is one of the two, not the gray between them, and it is the one the fills hold more of:
    # both cover 50 columns, but the lighter one keeps the column its neighbor's anti-aliased edge takes away.
    fills = [(60, 160, 60), (228, 228, 228), (240, 240, 240)]
    assert {_nearest_fill(color, fills) for color in palette} == {(60, 160, 60), (240, 240, 240)}


def test_line_art_colors_at_the_ends_of_the_scale_stay_apart():
    # Black and white sit in opposite corners of the histogram. A neighborhood that wrapped round would make
    # them one color, and the black would be gone from the legend.
    image, line = _three_fills_and_ink(second=(0, 0, 0))
    image[:, 100:] = 255

    _labels, palette = quantize(image, 12, 0.0, ink=line, halo_px=1.0)

    fills = [(0, 0, 0), (60, 160, 60), (255, 255, 255)]
    assert sorted(_nearest_fill(color, fills) for color in palette) == fills


def test_line_art_palette_is_at_most_the_colors_asked_for_and_sorted_by_lightness():
    image, line = _three_fills_and_ink()

    for num_colors in (1, 2, 3, 12):
        _labels, palette = quantize(image, num_colors, 0.0, ink=line, halo_px=1.0)
        assert len(palette) == min(num_colors, 3)
        lightness = list(cv2.cvtColor(palette.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)[:, 0])
        assert lightness == sorted(lightness)


def test_flat_color_palette_without_a_margin_keeps_colors_the_picture_puts_close_together():
    image, line = _three_fills_and_ink(second=(228, 228, 228))

    _labels, palette = quantize(image, 12, 0.0, min_de00=0.0, ink=line, halo_px=1.0)

    assert len(palette) == 3
    assert pairwise_de00(palette).min() < MIN_PALETTE_DE00


def test_line_art_paints_a_color_left_off_the_legend_in_the_one_nearest_it_to_the_eye():
    # A dark gray patch in a near-black fill, beside a brown one. The gray is 6.9 ΔE00 from the black and 15.4 from
    # the brown, so it cannot be on the legend beside the black, and it should be painted black. In OpenCV's 8-bit
    # Lab, which stretches lightness 2.55 times, the brown is the nearer (21.4 against 28.0).
    black, gray, brown = (23, 23, 23), (45, 45, 45), (26, 44, 72)
    image, line = _three_fills_and_ink(second=brown)
    image[:, :47] = black
    image[:, 5:20] = gray
    assert pairwise_de00(np.array([black, gray], dtype=np.uint8)).min() < MIN_PALETTE_DE00

    labels, palette = quantize(image, 12, 0.0, ink=line, halo_px=1.0)

    fills = [black, gray, brown, (240, 240, 240)]
    assert {_nearest_fill(color, fills) for color in palette} == {black, brown, (240, 240, 240)}
    assert (labels[:, 5:20] == labels[30, 30]).all()
    assert _nearest_fill(palette[labels[30, 10]], fills) == black


def test_nearest_color_measures_in_l_star_a_star_b_star_a_block_at_a_time(monkeypatch):
    rng = np.random.default_rng(3)
    samples = rng.integers(0, 256, (1000, 3)).astype(np.float32)
    centers = rng.integers(0, 256, (7, 3)).astype(np.float64)
    monkeypatch.setattr(quantize_module, "_NEAREST_BLOCK", 64)  # 16 blocks, the last one short

    nearest = _nearest_color(samples, centers)

    scale = np.array([100 / 255, 1.0, 1.0])  # 8-bit L back to L*
    distance = (((samples[:, None, :] - centers[None, :, :]) * scale) ** 2).sum(axis=2)
    assert nearest.dtype == np.int32
    assert (nearest == distance.argmin(axis=1)).all()
    # Measured in 8-bit Lab itself, a good share of these would go elsewhere.
    assert (nearest != ((samples[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)).mean() > 0.1


# Three near-blacks a screen shows 5.5 ΔE00 apart and paper with a black of L* 25 at 2.6 and 3.7 (see color.printed_de00),
# above a colorful band with room for more colors. Asked for 12 colors, k-means gives each near-black its own from every
# one of 30 random starts tried (asked for 8, from 25: its start differs from one platform to another).
NEAR_BLACKS = (8, 30, 48)


def _dark_picture() -> np.ndarray:
    image = np.zeros((120, 180, 3), dtype=np.uint8)
    for index, gray in enumerate(NEAR_BLACKS):
        image[:90, index * 60 : (index + 1) * 60] = gray
    hue = np.linspace(0, 170, 180).astype(np.uint8)
    band = np.stack([np.broadcast_to(hue, (30, 180)), np.full((30, 180), 200, np.uint8), np.full((30, 180), 220, np.uint8)], -1)
    image[90:] = cv2.cvtColor(band, cv2.COLOR_HSV2BGR)
    return image


def _darks(palette: np.ndarray) -> int:
    from tessellatum.core.color import bgr_to_lab

    return int((bgr_to_lab(palette)[:, 0] < 25).sum())


def test_near_blacks_paper_shows_alike_merge_and_the_colors_freed_go_to_the_rest_of_the_picture():
    image = _dark_picture()
    _, on_screen = quantize(image, num_colors=12, blur_sigma=0.0, min_de00=4.0)
    labels, on_paper = quantize(image, num_colors=12, blur_sigma=0.0, min_de00=4.0, paper_black_lstar=25.0)

    assert _darks(on_screen) == 3
    assert _darks(on_paper) < 3
    assert len(on_paper) == len(on_screen)  # refilled: the colors freed are asked for again, never more
    assert labels.max() == len(on_paper) - 1


def test_the_faces_and_the_subject_keep_their_near_blacks():
    image = _dark_picture()
    keep = np.zeros(image.shape[:2], dtype=bool)
    keep[:90] = True  # the near-blacks are the subject
    _, kept = quantize(image, num_colors=12, blur_sigma=0.0, min_de00=4.0, paper_black_lstar=25.0, keep=keep)
    assert _darks(kept) == 3


SKIN = (120, 150, 210)  # BGR: a warm skin tone, far from every color of the picture around it


def _small_face_picture() -> tuple[np.ndarray, np.ndarray]:
    """A ramp of greens over a ramp of grays, which k-means splits into all the colors it is given, and a face of skin
    a quarter of a percent of the picture; and the face's mask."""
    image = np.zeros((400, 400, 3), np.uint8)
    ramp = np.linspace(0, 1, 400)[:, None]
    image[:200] = (np.array([60, 140, 40]) * (1 - ramp) + np.array([110, 200, 90]) * ramp).astype(np.uint8)
    image[200:] = (np.array([90, 90, 90]) * (1 - ramp) + np.array([200, 200, 200]) * ramp).astype(np.uint8)
    face = np.zeros((400, 400), dtype=bool)
    face[100:120, 300:320] = True
    image[face] = SKIN
    return image, face


def _off_skin(palette: np.ndarray, color_index: int) -> float:
    return float(ciede2000(bgr_to_lab(np.array([[SKIN]], np.uint8)), bgr_to_lab(palette[color_index][None, None]))[0, 0])


def test_a_small_face_gets_a_color_of_its_own():
    # The 1909 lock keeper's face, 0.7% of the picture, was painted in the greens and grays of the lock around it.
    image, face = _small_face_picture()

    labels, without = quantize(image, num_colors=6, blur_sigma=0.0)
    assert _off_skin(without, labels[110, 310]) > 15

    labels, palette = quantize(image, num_colors=6, blur_sigma=0.0, faces=face)
    assert _off_skin(palette, labels[110, 310]) < 1
    assert labels.shape == face.shape and labels.max() == len(palette) - 1  # labels for the picture's pixels only


def test_a_face_of_one_color_s_share_or_more_leaves_the_page_as_it_is(sample_image_bgr):
    face = np.zeros(sample_image_bgr.shape[:2], dtype=bool)
    face[: face.shape[0] // 2, : face.shape[1] // 2] = True  # a quarter of the picture, over a sixth

    plain = quantize(sample_image_bgr, num_colors=6, blur_sigma=2.0)
    with_face = quantize(sample_image_bgr, num_colors=6, blur_sigma=2.0, faces=face)

    assert np.array_equal(plain[0], with_face[0]) and np.array_equal(plain[1], with_face[1])


@pytest.mark.parametrize("face_pixels", [1, 7, 30])
def test_the_faces_count_as_one_color_s_average_share_of_the_samples(face_pixels):
    assert quantize_module.FACE_COLORS == 1
    samples = np.arange(300, dtype=np.float32).reshape(100, 3)
    faces = np.zeros(100, dtype=bool)
    faces[np.arange(face_pixels) * 3] = True
    kept = np.zeros(100, dtype=bool)
    kept[:50] = True

    weighed, weighed_kept = _toward_faces(samples, kept, faces, num_colors=5)

    in_faces = np.isin(weighed[:, 0], samples[faces, 0])
    if face_pixels >= 20:  # a fifth of the picture already
        assert weighed is samples and weighed_kept is kept
    else:
        assert in_faces.sum() / len(weighed) == pytest.approx(1 / 5, abs=1 / len(weighed))
        assert np.array_equal(weighed[:100], samples) and np.array_equal(weighed_kept[:100], kept)
        assert np.array_equal(weighed_kept[100:], np.isin(weighed[100:, 0], samples[kept, 0]))
        # The repeats are spread over the faces' pixels: none is repeated more than once more than another.
        repeats = np.unique(weighed[100:, 0], return_counts=True)[1]
        assert len(repeats) == min(face_pixels, len(weighed) - 100) and repeats.max() - repeats.min() <= 1


def test_without_faces_or_with_one_color_the_samples_are_left_as_they_are():
    samples = np.zeros((10, 3), dtype=np.float32)
    faces = np.zeros(10, dtype=bool)
    assert _toward_faces(samples, None, None, 4)[0] is samples
    assert _toward_faces(samples, None, faces, 4)[0] is samples
    faces[0] = True
    assert _toward_faces(samples, None, faces, 1)[0] is samples


def test_a_picture_without_darks_paper_can_t_show_is_the_same_page_whatever_the_paper_s_black(sample_image_bgr):
    on_screen = quantize(sample_image_bgr, num_colors=6, blur_sigma=2.0, min_de00=4.0)
    on_paper = quantize(sample_image_bgr, num_colors=6, blur_sigma=2.0, min_de00=4.0, paper_black_lstar=25.0)
    assert np.array_equal(on_screen[0], on_paper[0]) and np.array_equal(on_screen[1], on_paper[1])


def test_a_refill_never_gives_more_colors_than_the_screen_s_margin_keeps():
    rng = np.random.default_rng(3)
    image = (rng.random((80, 80, 3)) * 60).astype(np.uint8)  # all dark noise: every color near black
    for black in (0.0, 25.0, 40.0):
        _, palette = quantize(image, num_colors=12, blur_sigma=0.0, min_de00=4.0, paper_black_lstar=black)
        if black == 0.0:
            on_screen = len(palette)
        assert len(palette) <= on_screen
        assert pairwise_de00(palette).min() >= 4.0


def test_colors_fit_on_every_few_pixels_each_have_pixels_of_their_own():
    # Three flat colors asked for more: fit on every 4th pixel, k-means puts several centers on one color, and every
    # pixel then takes the first of them, leaving the others nearest to no pixel at all, not colors of the picture.
    samples = np.repeat(np.array([[40, 128, 128], [120, 150, 110], [200, 120, 140]], dtype=np.float32), 4000, axis=0)
    labels, centers, _group, _on_screen = quantize_module._fit_colors(samples, 8, 0, 0.0, 0.0, None, stride=4)
    assert (np.bincount(labels, minlength=len(centers)) > 0).all()
