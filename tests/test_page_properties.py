"""The page's own rules, checked as properties on generated pictures (shapes, gradients, noise, text, line art, and
all of them at once; sizes and aspect ratios), at every preset.

Hypothesis picks the pictures, derandomized: every run tries the same ones, so the suite stays deterministic and a
failure is the same failure on every machine. A failure is a bug in the page, never a reason to loosen the rule.
"""

from __future__ import annotations

import cv2
import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tessellatum.core import pipeline
from tessellatum.core.color import bgr_to_lab, ciede2000
from tessellatum.core.difficulty import PRESETS, params_for_preset
from tessellatum.core.measures import widest_brushes_px
from tessellatum.core.print_size import A4, print_scale

# The preview's size: where the faces, the subject, the text and line art are found, and the brush is several pixels.
LONG_EDGE = pipeline.PREVIEW_LONG_EDGE
KINDS = ("shapes", "gradient", "noise", "text", "line art", "mixed")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# Pictures with neither text nor ink: nothing on them asks the page to keep a region narrower than the brush.
PLAIN_KINDS = ("shapes", "gradient", "noise")
# Of such a page, the most that may lie in regions narrower than the brush: generated pages so far keep at most
# 0.05 %, from the odd region the merging leaves between two others.
NARROW_SHARE_MAX = 0.005

RULES = settings(derandomize=True, deadline=None, database=None, suppress_health_check=[HealthCheck.too_slow])


def picture(seed: int, kind: str) -> np.ndarray:
    """A picture of ``kind`` drawn from ``seed``: 120-400 px a side, any aspect ratio."""
    rng = np.random.default_rng(seed)
    w, h = int(rng.integers(120, 400)), int(rng.integers(120, 400))
    img = np.full((h, w, 3), rng.integers(0, 256, 3), np.uint8)
    if kind in ("gradient", "mixed"):
        gx = np.linspace(0, 1, w)[None, :, None]
        gy = np.linspace(0, 1, h)[:, None, None]
        a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
        img = (a * (1 - gx * gy) + b * gx * gy).astype(np.uint8) * np.ones((h, 1, 1), np.uint8)
    if kind in ("shapes", "mixed", "line art"):
        if kind == "line art":
            img[:] = 255
        for _ in range(int(rng.integers(3, 25))):
            color = (0, 0, 0) if kind == "line art" else tuple(int(v) for v in rng.integers(0, 256, 3))
            fill = 2 if kind == "line art" else -1
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            r = int(rng.integers(3, max(4, min(w, h) // 3)))
            if rng.random() < 0.5:
                cv2.circle(img, (x, y), r, color, fill)
            else:
                cv2.rectangle(img, (x, y), (x + r, y + int(rng.integers(3, r + 4))), color, fill)
    if kind in ("noise", "mixed"):
        noise = rng.normal(0, rng.uniform(5, 40), img.shape)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if kind in ("text", "mixed"):
        for _ in range(int(rng.integers(1, 4))):
            word = "".join(rng.choice(list(LETTERS), 5))
            origin = (int(rng.integers(0, w // 2)), int(rng.integers(20, h)))
            cv2.putText(img, word, origin, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.5, 2.0)),
                        tuple(int(v) for v in rng.integers(0, 256, 3)), int(rng.integers(1, 4)))
    return img


seeds = st.integers(0, 2**32 - 1)
presets = st.sampled_from(sorted(PRESETS))  # the named ones; Custom is any of them changed


def _page(seed: int, kind: str, preset: str):
    params = params_for_preset(preset)
    return params, pipeline.generate(picture(seed, kind), params, LONG_EDGE).model


@settings(RULES, max_examples=24)
@given(seed=seeds, kind=st.sampled_from(KINDS), preset=presets)
def test_the_pages_rules_hold(seed, kind, preset):
    params, page = _page(seed, kind, preset)
    ids = np.asarray(page.region_id_map)
    color = np.asarray(page.region_color)
    present = np.unique(ids[ids >= 0])

    # Two regions that touch are two colors: else they'd be one region.
    for a, b in ((ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :])):
        touching = (a != b) & (a >= 0) & (b >= 0)
        assert not (color[a[touching]] == color[b[touching]]).any(), "two touching regions share a color"

    # Every region has its number, on it or on a leader.
    numbered = {label.region_id for label in page.labels}
    assert set(present.tolist()) <= numbered, "a region has no number"

    # A region is one piece.
    for region in present:
        pieces, _ = cv2.connectedComponents((ids == region).astype(np.uint8), connectivity=8)
        assert pieces - 1 == 1, f"region {region} is in {pieces - 1} pieces"

    # The legend's colors are told apart: every two at least the palette's margin.
    used = np.unique(color[present])
    lab = bgr_to_lab(np.array([page.palette_rgb[i][::-1] for i in used], np.uint8).reshape(1, -1, 3))[0]
    for i in range(len(used)):
        for j in range(i + 1, len(used)):
            apart = float(ciede2000(lab[i:i + 1].astype(np.float64), lab[j:j + 1].astype(np.float64))[0])
            assert apart >= params.palette_margin_de00 - 1e-6, f"legend colors {apart:.2f} apart"


@settings(RULES, max_examples=12)
@given(seed=seeds, kind=st.sampled_from(PLAIN_KINDS), preset=presets)
def test_the_brush_reaches_into_every_region(seed, kind, preset):
    params, page = _page(seed, kind, preset)
    ids = np.asarray(page.region_id_map)
    brush_px = params.min_width_mm * print_scale(ids.shape[::-1], A4).px_per_mm
    present = np.unique(ids[ids >= 0])
    narrow = present[widest_brushes_px(ids)[present] < brush_px]
    share = np.isin(ids, narrow).mean()
    assert share <= NARROW_SHARE_MAX, f"{100 * share:.2f} % of the page is narrower than the brush"


@settings(RULES, max_examples=6)
@given(seed=seeds, kind=st.sampled_from(KINDS), preset=presets)
def test_the_same_picture_makes_the_same_page(seed, kind, preset):
    params = params_for_preset(preset)
    img = picture(seed, kind)
    first = pipeline.generate(img, params, LONG_EDGE)
    pipeline.clear_cache()  # made afresh, not from the stage cache
    second = pipeline.generate(img.copy(), params, LONG_EDGE)
    assert first.page.tobytes() == second.page.tobytes()
    assert first.legend.tobytes() == second.legend.tobytes()
