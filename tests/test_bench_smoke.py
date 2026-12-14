"""The benchmark's smoke test: committed numbers, checked within each metric's tolerance; two runs' pages compared."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import bench_report  # noqa: E402
import smoke  # noqa: E402

CASE_ID = "lion__Medium__preview"


def _case(**quality) -> dict:
    return {
        "case": CASE_ID,
        "image": "lion.jpg",
        "preset": "Medium",
        "long_edge": 1100,
        "status": "ok",
        "version": "9.9.9",
        "output_size": [1100, 800],
        "source_size": [2048, 1490],
        "page_sha1": "a" * 40,
        "quality": {"de00_mean": 4.0, "ssim": 0.8, "unlabeled_regions": 0, "regions": 500, "ink_fraction": 0.1, **quality},
    }


def _write_set(path: Path, cases: list[dict], background: str = "As is") -> Path:
    path.mkdir(parents=True)
    payload = {"schema": 1, "label": path.name, "settings": {"background": background}, "cases": cases}
    (path / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_only_metrics_with_a_tolerance_are_recorded():
    numbers = smoke.judged(_case(de00_mean=4.123456789))
    assert numbers == {"de00_mean": 4.12346, "ssim": 0.8, "unlabeled_regions": 0}  # not regions nor ink: they inform


def test_a_metric_misses_by_more_than_three_times_its_noise():
    de00 = bench_report.METRICS_BY_KEY["de00_mean"]
    ssim = bench_report.METRICS_BY_KEY["ssim"]
    # ΔE00 mean is judged as a share of its value; SSIM by itself.
    assert smoke.tolerance(de00, 4.0, "preview") == pytest.approx(3 * de00.sigma * 4.0)
    assert smoke.tolerance(ssim, 0.8, "preview") == pytest.approx(3 * ssim.sigma)

    expected = {f"As is / {CASE_ID}": {"de00_mean": 4.0, "ssim": 0.8, "unlabeled_regions": 0}}
    within = {f"As is / {CASE_ID}": _case(de00_mean=4.0 * (1 + 2.9 * de00.sigma))}
    assert smoke.misses(expected, within) == []
    off = {f"As is / {CASE_ID}": _case(de00_mean=4.0 * (1 + 3.1 * de00.sigma), ssim=0.8 - 3.1 * ssim.sigma)}
    lines = smoke.misses(expected, off)
    assert len(lines) == 2 and "de00_mean" in lines[0] and "ssim" in lines[1]


def test_a_case_not_made_or_without_a_number_misses():
    expected = {f"As is / {CASE_ID}": {"de00_mean": 4.0, "face_found_recall": 1.0}}
    assert smoke.misses(expected, {}) == [f"As is / {CASE_ID}: not run"]
    failed = {f"As is / {CASE_ID}": {"status": "error", "error": "Traceback: boom"}}
    assert "boom" in smoke.misses(expected, failed)[0]
    assert smoke.misses(expected, {f"As is / {CASE_ID}": _case()}) == [
        f"As is / {CASE_ID}: face_found_recall has no value (expected 1.0)"
    ]


def test_two_runs_made_the_same_pages_only_if_every_page_s_hash_is_the_same():
    first = {f"As is / {CASE_ID}": _case()}
    assert smoke.different_pages(first, copy.deepcopy(first)) == []
    other = copy.deepcopy(first)
    other[f"As is / {CASE_ID}"]["page_sha1"] = "b" * 40
    assert "the pages differ" in smoke.different_pages(first, other)[0]
    assert "one run only" in smoke.different_pages(first, {})[0]


def test_record_then_check_passes_and_a_changed_page_fails(tmp_path, capsys):
    as_is = _write_set(tmp_path / "as-is", [_case()])
    blank = _write_set(tmp_path / "blank", [_case(de00_mean=30.0)], background="Leave blank")
    expected = tmp_path / "smoke.json"

    assert smoke.main(["record", str(as_is), str(blank), "--to", str(expected)]) == 0
    recorded = json.loads(expected.read_text(encoding="utf-8"))
    assert set(recorded["cases"]) == {f"As is / {CASE_ID}", f"Leave blank / {CASE_ID}"}
    assert recorded["recorded_at"] == "9.9.9"

    original = smoke.EXPECTED
    smoke.EXPECTED = expected
    try:
        assert smoke.main(["check", str(as_is), str(blank)]) == 0
        broken = _write_set(tmp_path / "broken", [_case(unlabeled_regions=500)])
        assert smoke.main(["check", str(broken), str(blank)]) == 1
        assert "unlabeled_regions 500" in capsys.readouterr().err
        assert smoke.main(["same", str(as_is), str(as_is)]) == 0
        assert smoke.main(["same", str(as_is), str(blank)]) == 1
    finally:
        smoke.EXPECTED = original


def test_the_committed_numbers_are_judged_metrics_of_cases_the_workflow_makes():
    expected = json.loads(smoke.EXPECTED.read_text(encoding="utf-8"))["cases"]
    workflow = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "benchmark.yml").read_text(encoding="utf-8")
    for key, numbers in expected.items():
        background, case_id = key.split(" / ")
        assert background in ("As is", "Leave blank")
        assert case_id.split("__")[0] in workflow  # its image is one the workflow runs
        assert numbers and all(bench_report.METRICS_BY_KEY[k].sigma is not None for k in numbers)
