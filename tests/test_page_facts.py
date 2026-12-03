"""The page facts: the difficulty score (``core/page_facts.py``)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tessellatum.core import page_facts
from tessellatum.core.page_facts import COLORS, LEADERS, REGION_SIZE, difficulty, page_difficulty


def _areas(count: int, mm2: float) -> np.ndarray:
    return np.full(count, mm2)


def test_the_score_runs_from_lowest_to_highest():
    assert difficulty(4, _areas(50, 500.0), 0).score == page_facts.SCORE_LOWEST
    assert difficulty(64, _areas(5000, 1.0), 5000).score == page_facts.SCORE_HIGHEST


def test_more_colors_smaller_regions_and_more_leaders_each_score_higher():
    base = difficulty(20, _areas(400, 20.0), 80)
    assert difficulty(30, _areas(400, 20.0), 80).value > base.value
    assert difficulty(20, _areas(400, 8.0), 80).value > base.value
    assert difficulty(20, _areas(400, 20.0), 200).value > base.value


def test_the_median_region_counts_not_the_largest():
    small = np.concatenate([_areas(300, 5.0), _areas(10, 5000.0)])
    assert difficulty(24, small, 0).median_mm2 == pytest.approx(5.0)


def test_parts_hold_within_their_anchors():
    found = difficulty(200, _areas(10, 0.01), 10)
    assert all(0.0 <= value <= 1.0 for value in found.parts.values())
    assert found.parts == {COLORS: 1.0, REGION_SIZE: 1.0, LEADERS: 1.0}


def test_an_empty_page_scores_lowest_and_names_nothing_but_colors():
    found = difficulty(0, np.zeros(0), 0)
    assert found.score == page_facts.SCORE_LOWEST
    assert found.drivers() == []


def test_drivers_are_the_weightiest_parts_first():
    found = difficulty(16, _areas(400, 3.0), 300)
    assert found.drivers() == [REGION_SIZE, LEADERS]
    assert found.drivers(most=1) == [REGION_SIZE]


def test_a_larger_print_of_the_same_page_is_easier():
    """The same regions printed larger are larger on paper: the score is measured on paper."""
    ids = np.repeat(np.arange(400), 25).reshape(100, 100)
    small = page_difficulty(ids, [], 24, px_per_mm=2.0)
    large = page_difficulty(ids, [], 24, px_per_mm=1.0)
    assert large.median_mm2 == pytest.approx(4 * small.median_mm2)
    assert large.value < small.value


def test_page_difficulty_counts_leaders_and_ignores_unpainted_pixels():
    ids = np.full((10, 10), -1)
    ids[:5] = 0
    ids[5:] = 1
    labels = [SimpleNamespace(leader=((0, 0), (1, 1))), SimpleNamespace(leader=None)]
    found = page_difficulty(ids, labels, 2, px_per_mm=1.0)
    assert found.leader_share == pytest.approx(0.5)
    assert found.median_mm2 == pytest.approx(50.0)


def test_texts_name_the_score_and_its_drivers():
    found = difficulty(32, _areas(400, 4.0), 200)
    text = page_facts.difficulty_text(found)
    assert text.startswith(f"{found.score} of 10: ")
    assert "small regions (half under 4 mm²)" in text
    assert page_facts.driver_text(COLORS, found) == "32 colors"
    assert page_facts.driver_text(LEADERS, found) == "numbers beside their regions (50%)"


def test_texts_go_through_the_translation():
    found = difficulty(32, _areas(400, 4.0), 200)
    asked = []
    page_facts.difficulty_text(found, tr=lambda text: asked.append(text) or text)
    assert {"{score} of {most}", "{score}: {drivers}", "small regions (half under {area:.0f} mm²)"} <= set(asked)


def test_the_module_needs_numpy_only():
    """The benchmark loads it by its path, without the package."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(page_facts.__file__).read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert imported <= {"__future__", "math", "collections", "dataclasses", "numpy"}


# -- Painting time and paint -------------------------------------------------------------------------------------------
from tessellatum.core.page_facts import (  # noqa: E402
    FactsSettings, paint_ml, painting_hours, paints_ml, recipe_parts, shown_hours, shown_ml,
)


def test_time_grows_with_regions_and_area():
    facts = FactsSettings(region_seconds_low=30, region_seconds_high=60, fill_minutes_dm2=1)
    low, high = painting_hours(1000, 100_000.0, facts)  # 10 dm²: 10 minutes of fill
    assert (low, high) == (pytest.approx((30_000 + 600) / 3600), pytest.approx((60_000 + 600) / 3600))
    assert painting_hours(2000, 100_000.0, facts)[0] > low
    assert painting_hours(1000, 200_000.0, facts)[1] > high


def test_the_time_range_is_quick_to_slow_whichever_way_it_is_set():
    assert painting_hours(100, 0.0, FactsSettings(region_seconds_low=60, region_seconds_high=30)) == (
        pytest.approx(100 * 30 / 3600), pytest.approx(100 * 60 / 3600))


def test_paint_scales_with_area_and_coats_and_falls_with_coverage():
    facts = FactsSettings(coverage_cm2_ml=100, coats=2, spare_pct=0)
    assert paint_ml(10_000.0, facts) == pytest.approx(2.0)  # 100 cm², two coats, 100 cm² a ml
    assert paint_ml(20_000.0, facts) == pytest.approx(4.0)
    assert paint_ml(10_000.0, FactsSettings(coverage_cm2_ml=100, coats=3, spare_pct=0)) == pytest.approx(3.0)
    assert paint_ml(10_000.0, FactsSettings(coverage_cm2_ml=200, coats=2, spare_pct=0)) == pytest.approx(1.0)
    assert paint_ml(10_000.0, FactsSettings(coverage_cm2_ml=100, coats=2, spare_pct=25)) == pytest.approx(2.5)


def test_recipe_lines_give_their_parts():
    assert recipe_parts(["3 Titanium white", "1 Ivory black", "closest mix, 9 dE00 off"]) == [
        (3, "Titanium white"), (1, "Ivory black")]
    assert recipe_parts(None) == []


def test_a_recipe_s_parts_split_its_color_exactly():
    names = ["Titanium white", "Ivory black", "Mix"]
    mixes = [None, None, ["3 Titanium white", "1 Ivory black"]]
    paints = dict(paints_ml([1.0, 2.0, 8.0], names, mixes))
    assert paints == {"Titanium white": pytest.approx(7.0), "Ivory black": pytest.approx(4.0)}
    assert sum(paints.values()) == pytest.approx(11.0)


def test_a_paint_only_mixed_in_is_listed_after_the_legend_s():
    paints = paints_ml([1.0, 4.0], ["Red", "Pink"], [None, ["1 Red", "1 Titanium white"]])
    assert [name for name, _ml in paints] == ["Red", "Titanium white"]


def test_no_mixed_colors_lists_no_paints():
    assert paints_ml([1.0, 2.0], ["A", "B"], [None, None]) == []
    assert paints_ml([1.0, 2.0], ["A", "B"], None) == []


def test_page_facts_reads_the_page():
    ids = np.zeros((100, 200), dtype=np.int32)
    ids[:, 100:] = 1
    ids[:10, :10] = -1
    facts = page_facts.page_facts(ids, np.array([0, 1]), [], 2, px_per_mm=1.0,
                                  facts=FactsSettings(coverage_cm2_ml=100, coats=1, spare_pct=0, fill_minutes_dm2=0))
    assert facts.color_ml == (pytest.approx(0.99), pytest.approx(1.0))  # 9,900 and 10,000 mm²
    assert facts.total_ml == pytest.approx(1.99)
    assert facts.hours == (pytest.approx(2 * page_facts.REGION_SECONDS[0] / 3600),
                           pytest.approx(2 * page_facts.REGION_SECONDS[1] / 3600))
    assert facts.paints == ()


def test_shown_hours_round_outwards():
    assert shown_hours((0.2, 0.8)) == (0, 1)
    assert shown_hours((1.4, 2.2)) == (1, 3)
    assert shown_hours((3.0, 3.0)) == (3, 4)
    assert shown_hours((18.2, 36.4)) == (15, 40)
    assert page_facts.hours_text((0.2, 0.8)) == "under an hour"
    assert page_facts.hours_text((18.2, 36.4)) == "about 15–40 hours"


def test_shown_ml_rounds_up():
    assert shown_ml(0.1) == 0.5
    assert shown_ml(2.01) == 2.5
    assert shown_ml(2.5) == 2.5
    assert shown_ml(12.2) == 13
    assert shown_ml(101) == 105
    assert page_facts.ml_text(2.01) == "about 2.5 ml"
    assert page_facts.ml_text(12.2) == "about 13 ml"
