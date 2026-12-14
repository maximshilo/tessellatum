"""The benchmark's smoke test (CI's ``benchmark`` workflow): a few pages checked against committed numbers.

    smoke.py check SET [SET ...]   every judged quality metric of each set's cases within its tolerance of
                                   smoke.json's number; exits 1, listing the misses, if any is not
    smoke.py same SET OTHER        the two sets made the same page in every case (page SHA-1); exits 1 if not
    smoke.py record SET [SET ...]  write the sets' numbers into smoke.json (or --to a file), for a change meant to
                                   alter the pages

A set is a result set's label under ``benchmarks/results`` (or its directory). A metric's tolerance is the verdict's:
``bench_report.STANDARD_ERRORS`` times its measured noise at the case's size (``Metric.sigma_at``), a share of the
number for a relative metric. Metrics that only inform, and timings, aren't checked. A case is keyed by the
Background its set was made with and its case id, so one image can be checked As is and with Leave blank.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bench_report

BENCH_DIR = Path(__file__).resolve().parent
EXPECTED = BENCH_DIR / "smoke.json"
RESULTS_DIR = BENCH_DIR / "results"


def _set_path(name: str) -> Path:
    path = Path(name)
    return path if (path / "results.json").is_file() else RESULTS_DIR / name


def _cases(names: list[str]) -> dict[str, dict]:
    """Every case of the named result sets, by ``"<Background> / <case id>"``."""
    cases = {}
    for name in names:
        result_set = bench_report.ResultSet(_set_path(name))
        background = result_set.data.get("settings", {}).get("background") or "As is"
        for case_id, case in result_set.cases.items():
            cases[f"{background} / {case_id}"] = case
    return cases


def judged(case: dict) -> dict[str, float]:
    """The case's numbers for every metric with a tolerance, to 6 significant digits (far finer than any tolerance)."""
    quality = case.get("quality") or {}
    return {
        metric.key: float(f"{quality[metric.key]:.6g}") if isinstance(quality[metric.key], float) else quality[metric.key]
        for metric in bench_report.METRICS
        if metric.sigma is not None and quality.get(metric.key) is not None
    }


def tolerance(metric: bench_report.Metric, expected: float, size: str) -> float:
    sigma = metric.sigma_at(size) or 0.0
    return bench_report.STANDARD_ERRORS * sigma * (abs(expected) if metric.relative else 1.0)


def misses(expected: dict[str, dict], cases: dict[str, dict]) -> list[str]:
    """What fails the check, one line each: a case missing or not made, or a metric off by more than its tolerance."""
    lines = []
    for key, numbers in expected.items():
        case = cases.get(key)
        if case is None:
            lines.append(f"{key}: not run")
            continue
        if case.get("status") != "ok":
            lines.append(f"{key}: {case.get('status')}: {case.get('error', '')[-300:]}")
            continue
        size = bench_report._sigma_size(case)
        got = case["quality"]
        for metric in bench_report.METRICS:
            if metric.key not in numbers:
                continue
            want = numbers[metric.key]
            have = got.get(metric.key)
            if have is None:
                lines.append(f"{key}: {metric.key} has no value (expected {want})")
                continue
            allowed = tolerance(metric, want, size)
            if abs(have - want) > allowed + 1e-12:
                lines.append(f"{key}: {metric.key} {have:.6g}, expected {want:.6g} ± {allowed:.3g}")
    return lines


def different_pages(cases: dict[str, dict], others: dict[str, dict]) -> list[str]:
    """The cases whose pages differ between two runs, or that only one of them made."""
    lines = []
    for key in sorted(set(cases) | set(others)):
        first, second = cases.get(key), others.get(key)
        if first is None or second is None:
            lines.append(f"{key}: made by one run only")
        elif first.get("status") != "ok" or second.get("status") != "ok":
            lines.append(f"{key}: {first.get('status')} / {second.get('status')}")
        elif first["page_sha1"] != second["page_sha1"]:
            lines.append(
                f"{key}: the pages differ ({first['page_sha1'][:10]} at {first['version']} vs "
                f"{second['page_sha1'][:10]} at {second['version']})"
            )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="check result sets against smoke.json")
    check.add_argument("sets", nargs="+")
    same = commands.add_parser("same", help="check two result sets made the same pages")
    same.add_argument("sets", nargs=2)
    record = commands.add_parser("record", help="write result sets' numbers into smoke.json")
    record.add_argument("sets", nargs="+")
    record.add_argument("--to", type=Path, default=EXPECTED, help="the file to write (default: smoke.json)")
    args = parser.parse_args(argv)

    if args.command == "record":
        cases = _cases(args.sets)
        broken = [key for key, case in cases.items() if case.get("status") != "ok"]
        if broken:
            print("Not recorded: cases not made: " + ", ".join(broken), file=sys.stderr)
            return 1
        versions = sorted({case["version"] for case in cases.values()})
        payload = {
            "schema": 1,
            "recorded_at": ", ".join(versions),
            "cases": {key: judged(case) for key, case in cases.items()},
        }
        args.to.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Recorded {len(cases)} case(s) into {args.to}.")
        return 0

    if args.command == "same":
        lines = different_pages(_cases([args.sets[0]]), _cases([args.sets[1]]))
        what = f"{args.sets[0]} and {args.sets[1]}"
        if lines:
            print(f"The pages of {what} differ:\n  " + "\n  ".join(lines), file=sys.stderr)
            return 1
        print(f"{what} made the same pages.")
        return 0

    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))["cases"]
    lines = misses(expected, _cases(args.sets))
    if lines:
        print(
            f"{len(lines)} miss(es) against {EXPECTED.name}. If the pages are meant to change, record the new numbers "
            "(benchmarks/README.md, Smoke test):\n  " + "\n  ".join(lines),
            file=sys.stderr,
        )
        return 1
    print(f"{sum(len(numbers) for numbers in expected.values())} numbers of {len(expected)} case(s) within tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
