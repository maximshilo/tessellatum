"""The page's look (looks T1): the picture's colors mapped after what is in it is found, before its colors and regions
are made of it. Colors is the page as it was; Grays makes it in the grays of its colors' lightness."""

from pathlib import Path

import numpy as np
import pytest

from tessellatum import api
from tessellatum.app.snapshot import DocumentSettings
from tessellatum.core import difficulty, looks, pipeline, settings, subject
from tessellatum.core.color import bgr_to_lab, ciede2000, pairwise_de00, value_gray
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
        assert settings.choice(name).disabled_reason(chosen) == settings.IN_A_LOOK_PAINTS
    assert settings.choice("colors_from").disabled_reason(mine.chosen()) is None
    assert settings.entry("mix_gain_de00").disabled_reason(chosen) == settings.IN_A_LOOK_PAINTS
    # A subject kept in color takes its colors from the paints, mixed as asked, and its recipes from them too.
    splash = in_grays.replace(subject_in_color=True)
    assert splash.handling().paints == paints and splash.handling().mix_paints
    for name in ("colors_from", "mix_paints"):
        assert settings.choice(name).disabled_reason(splash.chosen()) is None
    assert settings.entry("mix_gain_de00").disabled_reason(splash.chosen()) is None
    one_paint = splash.replace(look=looks.ONE_PAINT)
    assert [name for name, _rgb in one_paint.recipe_paints()] == [
        name for name, _rgb in looks.recipe_paints(looks.ONE_PAINT, one_paint.look_anchors())] + ["Ultramarine", "Titanium white"]


def test_the_look_is_a_setting_by_name():
    assert api.settings(look="Grays").handling().look == looks.GRAYS
    assert DocumentSettings().look == looks.COLORS and Handling().look == looks.COLORS
    with pytest.raises(api.SettingsError):
        api.settings(look="Sepia tone")


# -- One paint (looks T2) ------------------------------------------------------------------------------------------------
SIENNA = ("Burnt sienna (PBr7)", (138, 68, 38))


def _on_ramp(colors_rgb, anchors) -> bool:
    ramp = {tuple(int(v) for v in c[::-1]) for c in looks.ramp(looks.ONE_PAINT, anchors)}
    return all(tuple(int(v) for v in c) in ramp for c in np.asarray(colors_rgb).reshape(-1, 3))


def test_one_paint_s_ramp_runs_from_its_black_through_the_paint_to_its_white():
    ramp = looks.ramp(looks.ONE_PAINT, (SIENNA,))
    lightness = bgr_to_lab(ramp.reshape(-1, 1, 3))[:, 0, 0]
    assert np.all(np.diff(lightness) > 0)  # each step lighter than the last
    assert tuple(ramp[0][::-1]) == looks.BLACK[1] and tuple(ramp[-1][::-1]) == looks.WHITE[1]
    assert SIENNA[1] in {tuple(int(v) for v in c[::-1]) for c in ramp}
    # A picture's darkest and lightest pixels take the black and the white, its middle the paint's own tints.
    picture = np.array([[[0, 0, 0], [128, 128, 128], [255, 255, 255]]], dtype=np.uint8)
    mapped = looks.apply(looks.ONE_PAINT, picture, (SIENNA,))
    assert tuple(mapped[0, 0][::-1]) == looks.BLACK[1] and tuple(mapped[0, 2][::-1]) == looks.WHITE[1]
    assert looks.apply(looks.ONE_PAINT, picture)[0, 1].tolist() != mapped[0, 1].tolist()  # the default is another paint


@pytest.mark.parametrize("path", [FACE, LINE_ART], ids=["photo", "line art"])
def test_every_painted_color_of_a_one_paint_page_is_on_its_ramp_at_every_size(path):
    picture = api.open_picture(path)
    for preview in (True, False):
        page = api.make_page(picture, api.settings("Medium", look="One paint", look_colors="burnt sienna"),
                             preview=preview)
        legend = page._page.palette_rgb[: page._page.model.legend_size]
        assert _on_ramp(legend, (SIENNA,))


def test_every_one_paint_color_mixes_from_its_paint_white_and_black():
    from tessellatum.core import mixing

    picture = api.open_picture(FACE)
    for paint in (SIENNA, looks.DEFAULT_PAINT, ("Lemon yellow", (250, 232, 40))):
        made = api.settings("Medium", look="One paint").replace(look_colors=(paint,))
        page = api.make_page(picture, made, preview=True)
        paints = made.recipe_paints()
        assert [name for name, _rgb in paints] == [paint[0], looks.WHITE[0], looks.BLACK[0]]
        found = mixing.recipes(page._page.palette_rgb[: page._page.model.legend_size], [rgb for _n, rgb in paints])
        assert all(recipe.mixable for recipe in found)  # measured 0.6-1.2 ΔE00 on average
        assert np.mean([recipe.de00 for recipe in found]) < 1.5


def test_a_picked_color_is_no_tube_so_its_page_has_no_recipes():
    picked = api.settings("Medium", look="One paint", look_colors="#0A785A", legend_detail="Name and recipe")
    assert picked.look_colors == (("", (10, 120, 90)),) and picked.recipe_paints() == ()
    page = api.make_page(api.open_picture(FACE), picked, preview=True)
    assert page._recipes() is None
    listed = picked.replace(look=looks.COLORS, paints=(SIENNA,))
    assert listed.recipe_paints() == (SIENNA,)  # in colors, the paints listed, as before


def test_the_look_s_paint_is_named_by_a_kit_tube_or_a_hex_code():
    assert api.settings(look_colors="Burnt Sienna").look_colors == (SIENNA,)
    assert api.settings(look_colors="burnt sienna (pbr7)").look_colors == (SIENNA,)
    assert api.settings(look_colors="8a4426").look_colors == (("", (138, 68, 38)),)
    with pytest.raises(api.SettingsError, match="neither"):
        api.settings(look_colors="a nice blue")
    assert DocumentSettings(look=looks.ONE_PAINT).look_anchors() == (looks.DEFAULT_PAINT,)
    assert DocumentSettings(look=looks.GRAYS, look_colors=(SIENNA,)).look_anchors() == ()


def test_a_project_keeps_the_look_s_paint(tmp_path):
    from tessellatum.app import project as projects

    for colors in ((SIENNA,), (("", (10, 120, 90)),), ()):
        made = DocumentSettings(look=looks.ONE_PAINT, look_colors=colors)
        data = projects.settings_to_json(made)
        assert projects.settings_from_json(data).look_colors == colors



# -- Sepia and Duotone (looks T3) ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("look, anchors", [
    (looks.SEPIA, ()), (looks.DUOTONE, ()), (looks.DUOTONE, (("", (90, 20, 60)), ("", (250, 220, 160)))),
], ids=["sepia", "duotone", "duotone picked"])
def test_a_ramp_look_s_page_is_on_its_ramp_from_dark_to_light(look, anchors):
    ramp = looks.ramp(look, anchors)
    lightness = bgr_to_lab(ramp.reshape(-1, 1, 3))[:, 0, 0]
    assert np.all(np.diff(lightness) > 0) and lightness[0] < 15 and lightness[-1] > 90  # the whole range of values
    on_ramp = {tuple(int(v) for v in c[::-1]) for c in ramp}
    made = api.settings("Medium", look=look).replace(look_colors=anchors)
    for preview in (True, False):
        page = api.make_page(api.open_picture(FACE), made, preview=preview)
        assert all(tuple(c) in on_ramp for c in page._page.palette_rgb[: page._page.model.legend_size])
    assert made.recipe_paints() == ()  # no tubes: no recipes


def test_sepia_is_warm_and_duotone_runs_from_its_shadows_color_to_its_lights():
    sepia = bgr_to_lab(looks.ramp(looks.SEPIA).reshape(-1, 1, 3))[:, 0]
    middle = sepia[len(sepia) // 4: 3 * len(sepia) // 4]
    assert np.all(middle[:, 2] > 5)  # yellow-brown: b* above neutral
    shadows, lights = ("", (90, 20, 60)), ("", (250, 220, 160))
    ramp = looks.ramp(looks.DUOTONE, (shadows, lights))[:, ::-1].astype(int)
    for color in (shadows[1], lights[1]):  # passed through, to the rounding of 8-bit Lab
        assert np.abs(ramp - np.array(color)).max(axis=1).min() <= 3
    assert DocumentSettings(look=looks.DUOTONE).look_anchors() == looks.DEFAULT_DUOTONE
    assert DocumentSettings(look=looks.DUOTONE, look_colors=(SIENNA,)).look_anchors() == (SIENNA,
                                                                                           looks.DEFAULT_DUOTONE[1])


# -- Subject in color (looks T5) -----------------------------------------------------------------------------------------
def _painted(page):
    """The page's painted colors at each pixel (BGR) and where it is painted, from its model."""
    model = page._page.model
    ids = model.region_id_map
    colors = np.asarray(model.palette_bgr)[np.asarray(model.region_color)]
    out = np.zeros(ids.shape + (3,), np.uint8)
    out[ids >= 0] = colors[ids[ids >= 0]]
    return out, ids >= 0


def _cut_out(path, shape):
    import cv2

    image = pipeline.load_image_bgr(path)
    found = pipeline.detect_cutout(image, pipeline.resize_to_long_edge(image, max(shape)))
    return cv2.resize(found.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST)


@pytest.mark.skipif(subject.cutout_state() != subject.READY, reason="needs the subject model")
def test_an_eraser_stroke_over_a_keep_stroke_makes_the_page_as_a_fresh_start_would():
    # The subject kept in color is cut by the Keep, Blank and eraser strokes together: the look's blend was once kept
    # under the Keep and Blank strokes alone, so an eraser stroke over a Keep stroke drew the page from the blend before.
    from dataclasses import replace

    from tessellatum.core import strokes as brush

    image = pipeline.load_image_bgr(SAMPLES / "l-photo-cats-face.jpg")
    params = difficulty.params_for_preset("Medium")
    keep = brush.DetailStroke(brush.KEEP, 0.15, ((0.1, 0.1), (0.25, 0.2)))
    erase = brush.DetailStroke(brush.ERASE, 0.2, ((0.15, 0.15),))
    kept = Handling(look=looks.GRAYS, subject_in_color=True, strokes=(keep,))
    erased = replace(kept, strokes=(keep, erase))
    pipeline.clear_cache()
    before = pipeline.generate(image, params, 600, handling=kept)
    warm = pipeline.generate(image, params, 600, handling=erased)
    pipeline.clear_cache()
    fresh = pipeline.generate(image, params, 600, handling=erased)
    assert before.palette_rgb != fresh.palette_rgb  # the eraser changes the page
    assert warm.palette_rgb == fresh.palette_rgb and np.array_equal(np.asarray(warm.page), np.asarray(fresh.page))


@pytest.mark.skipif(subject.cutout_state() != subject.READY, reason="needs the subject model")
@pytest.mark.parametrize("look", [looks.GRAYS, looks.SEPIA])
def test_a_subject_in_color_keeps_its_colors_and_its_background_takes_the_look(look):
    import cv2

    picture = api.open_picture(FACE)
    colors = api.make_page(picture, api.settings("Medium"), preview=True)
    page = api.make_page(picture, api.settings("Medium", look=look, subject_in_color=True), preview=True)
    in_look = api.make_page(picture, api.settings("Medium", look=look), preview=True)
    assert page._page.model.in_color and page._page.notice is None
    shown, painted = _painted(page)
    before, painted_before = _painted(colors)
    looked, painted_looked = _painted(in_look)
    cut = _cut_out(FACE, shown.shape[:2])
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    outside = ~cv2.dilate(cut, ring).astype(bool) & painted
    inside = cv2.erode(cut, ring).astype(bool) & painted & painted_before & painted_looked
    ramp = looks.ramp(look).astype(np.int64) @ np.array([65536, 256, 1])
    assert np.isin(shown[outside].astype(np.int64) @ np.array([65536, 256, 1]), ramp).mean() > 0.99
    def distance(made):  # the median ΔE00 inside the subject from the color page
        return np.median(ciede2000(bgr_to_lab(before[inside].reshape(-1, 1, 3)).reshape(-1, 3),
                                   bgr_to_lab(made[inside].reshape(-1, 1, 3)).reshape(-1, 3)))

    # Measured 2.6 here, against 11 (Grays) and 18 (Sepia) for the subject in the look; the colors found differ by
    # platform (4.5 on macOS), so the subject is held to much nearer the color page than the look's own page is.
    assert distance(shown) < min(6.0, distance(looked) / 2)
    assert page.regions <= colors.regions * 1.1  # no band of slivers along the subject's edge (measured -16% to +4%)


def test_without_its_cut_out_a_subject_in_color_is_in_the_look_throughout_and_says_why(monkeypatch):
    monkeypatch.setattr(subject, "cutout_state", lambda: subject.MISSING)
    pipeline.clear_cache()
    page = api.make_page(api.open_picture(FACE), api.settings("Medium", look="Grays", subject_in_color=True),
                         preview=True)
    assert page._page.notice == pipeline.IN_COLOR + pipeline.MODEL_MISSING
    assert "whole page is in the look" in pipeline.NOTICES[page._page.notice]
    assert not page._page.model.in_color and _gray(page._page.palette_rgb)
    line_art = api.make_page(api.open_picture(LINE_ART),
                             api.settings("Medium", look="Grays", subject_in_color=True), preview=True)
    assert line_art._page.notice == pipeline.IN_COLOR + pipeline.LINE_ART and _gray(line_art._page.palette_rgb)


def test_subject_in_color_is_a_switch_of_a_look():
    assert settings.choice("subject_in_color").disabled_reason({"look": looks.COLORS}) is not None
    assert settings.choice("subject_in_color").disabled_reason({"look": looks.GRAYS}) is None
    made = api.settings(look="Sepia", subject_in_color="on")
    assert made.subject_in_color and made.handling().subject_in_color
    from tessellatum.app import project as projects

    assert projects.settings_from_json(projects.settings_to_json(made)).subject_in_color


@pytest.mark.skipif(subject.cutout_state() != subject.READY, reason="needs the subject model")
@pytest.mark.parametrize("mix", [False, True])
def test_a_subject_in_color_takes_its_colors_from_my_paints_and_the_background_keeps_the_look_s_steps(mix):
    from tessellatum.core import paint_kits

    kit = paint_kits.kit("Acrylics").paints
    picture = api.open_picture(FACE)
    made = api.settings("Medium", look="Grays", subject_in_color=True, colors_from="My paints",
                        mix_paints=mix).replace(paints=kit)
    page = api.make_page(picture, made, preview=True)
    model = page._page.model
    assert model.in_color and page._page.notice is None
    legend = [tuple(rgb) for rgb in model.palette_rgb[: model.legend_size]]
    mixes = list(model.mixes[: model.legend_size]) if model.mixes else [None] * len(legend)
    grays = [rgb for rgb in legend if len(set(rgb)) == 1]
    kept = [(rgb, lines) for rgb, lines in zip(legend, mixes) if len(set(rgb)) > 1]
    paints = {tuple(rgb) for _name, rgb in kit}
    assert kept and all(rgb in paints or lines for rgb, lines in kept)  # the subject: paints, or mixes of them
    assert any(lines for _rgb, lines in kept) == mix
    # The background in the look's steps as chosen without the paints, not the few grays nearest them.
    plain = api.make_page(picture, api.settings("Medium", look="Grays", subject_in_color=True), preview=True)
    plain_grays = [rgb for rgb in plain._page.palette_rgb[: plain._page.model.legend_size] if len(set(rgb)) == 1]
    assert len(grays) >= len(plain_grays) - 1
