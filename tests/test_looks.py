"""The page's look (looks T1): the picture's colors mapped after what is in it is found, before its colors and regions
are made of it. Colors is the page as it was; Grays makes it in the grays of its colors' lightness."""

from pathlib import Path

import numpy as np
import pytest

from tessellatum import api
from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core import difficulty, looks, pipeline, settings
from tessellatum.core.color import bgr_to_lab, pairwise_de00, value_gray
from tessellatum.core.pipeline import Handling

SAMPLES = Path(__file__).resolve().parent / "sample_images"
FACE = SAMPLES / "l-photo-portrait-nicole-mann.jpg"
LINE_ART = SAMPLES / "m-cartoon-bold-lines-girl.png"


def _gray(rgb_or_array) -> bool:
    colors = np.asarray(rgb_or_array).reshape(-1, 3)
    return bool((colors.max(axis=1) == colors.min(axis=1)).all())


def test_grays_maps_each_pixel_to_the_gray_as_light_as_it():
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    mapped = looks.grays(pixels)
    assert mapped.shape == pixels.shape and mapped.dtype == np.uint8 and _gray(mapped)
    expected = np.array([[value_gray(tuple(int(v) for v in p[::-1])) for p in row] for row in pixels])
    assert np.abs(mapped[..., 0].astype(int) - expected).max() <= 1  # the same gray, to the rounding of the last level
    lightness = bgr_to_lab(pixels)[..., 0], bgr_to_lab(mapped)[..., 0]
    assert np.abs(lightness[0] - lightness[1]).max() < 0.5
    assert looks.apply(looks.COLORS, pixels) is pixels  # Colors is the picture itself
    with pytest.raises(ValueError, match="no look"):
        looks.apply("Sepia tone", pixels)


def test_a_look_keeps_its_own_margin_by_level():
    assert looks.margin_de00(looks.COLORS, 2.5, 6.0) == 2.5
    assert looks.margin_de00(looks.GRAYS, 2.5, 6.0) == 6.0
    margins = [difficulty.params_for_preset(name).look_margin_de00 for name in difficulty.PRESETS]
    assert margins == [6.0, 5.5, 5.0, 4.5, 4.0]  # Beginner to Realistic: fewer, clearer values on the coarse pages
    assert all(params.palette_margin_de00 == 4.0 for params in difficulty.PRESETS.values())  # colors as they were


@pytest.mark.parametrize("path", [FACE, LINE_ART], ids=["photo", "line art"])
def test_every_painted_color_of_a_grays_page_is_a_gray_at_every_size(path):
    picture = api.open_picture(path)
    for preview in (True, False):
        page = api.make_page(picture, api.settings("Medium", look="Grays"), preview=preview)
        assert _gray(page._page.palette_rgb)
        assert _gray(np.asarray(page.image("completed")))  # the paint, the printed ink and the letters
        assert _gray(np.asarray(page.image("tinted")))


def test_what_is_in_the_picture_is_found_on_it_as_it_is():
    image = pipeline.load_image_bgr(FACE)
    params = difficulty.params_for_preset("Medium")
    found = {}
    for look in looks.LOOKS:
        pipeline.clear_cache()
        found[look] = pipeline.generate(image, params, pipeline.PREVIEW_LONG_EDGE, collect_analysis=True,
                                        handling=Handling(look=look)).analysis
    colors, grays = found[looks.COLORS], found[looks.GRAYS]
    assert colors.faces and grays.faces == colors.faces
    assert np.array_equal(grays.subject, colors.subject) and np.array_equal(grays.detail, colors.detail)
    assert grays.text == colors.text


def test_colors_grays_colors_gives_back_the_same_page():
    picture = api.open_picture(FACE)
    first = api.make_page(picture, api.settings("Medium"), preview=True)
    grays = api.make_page(picture, api.settings("Medium", look="Grays"), preview=True)
    again = api.make_page(picture, api.settings("Medium"), preview=True)
    for variant in ("page", "completed"):
        assert np.array_equal(np.asarray(first.image(variant)), np.asarray(again.image(variant)))
        assert not np.array_equal(np.asarray(first.image(variant)), np.asarray(grays.image(variant)))
    assert first._page.palette_rgb == again._page.palette_rgb


def test_on_a_screen_a_look_keeps_its_grays_its_margin_apart():
    picture = api.open_picture(FACE)
    page = api.make_page(picture, api.settings("Medium", medium="Screen", look="Grays"), preview=True)
    colors = np.asarray(page._page.palette_rgb[: page._page.model.legend_size], dtype=np.uint8)[:, ::-1]
    distances = pairwise_de00(colors)
    assert distances[~np.eye(len(colors), dtype=bool)].min() >= 5.0 - 0.05  # Medium's, not the screen's 2.5
    assert page._page.model.params.palette_margin_de00 == 5.0


def test_a_look_makes_its_own_colors_so_colors_from_and_mixing_stand_aside():
    paints = (("Ultramarine", (30, 50, 160)), ("Titanium white", (250, 250, 245)))
    mine = DocumentSettings(colors_from=settings.MY_PAINTS, paints=paints, mix=True)
    assert mine.handling().paints == paints and mine.handling().mix_paints
    in_grays = mine.replace(look=looks.GRAYS)
    assert in_grays.handling().paints == () and not in_grays.handling().mix_paints
    assert in_grays.handling().look == looks.GRAYS and in_grays.paints == paints  # kept for the next page in colors
    chosen = in_grays.chosen()
    for name in ("colors_from", "mix_paints"):
        assert settings.choice(name).disabled_reason(chosen) == settings.IN_A_LOOK
    assert settings.choice("colors_from").disabled_reason(mine.chosen()) is None
    assert settings.entry("mix_gain_de00").disabled_reason(chosen) == settings.IN_A_LOOK


def test_the_look_is_a_setting_by_name():
    assert api.settings(look="Grays").handling().look == looks.GRAYS
    assert DocumentSettings().look == looks.COLORS and Handling().look == looks.COLORS
    with pytest.raises(api.SettingsError):
        api.settings(look="Sepia tone")
