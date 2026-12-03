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
