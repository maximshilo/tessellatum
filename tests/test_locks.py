"""The release builds' lock files (``packaging/locks/``) and the script that makes and checks them
(``packaging/locks.py``)."""

from __future__ import annotations

import importlib.util
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("locks", ROOT / "packaging" / "locks.py")
locks = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("locks", locks)
_spec.loader.exec_module(locks)

LOCK = """# A header line.
numpy==2.3.1
opencv_python==4.12.0.88  # a comment
Pillow==11.3.0

PySide6==6.9.1
"""


def test_a_lock_file_s_pins_are_keyed_by_the_name_pip_compares():
    pinned = locks.pins(LOCK)
    assert pinned["opencv-python"] == ("opencv_python", "4.12.0.88")
    assert pinned["pillow"] == ("Pillow", "11.3.0")
    assert set(pinned) == {"numpy", "opencv-python", "pillow", "pyside6"}


def test_the_installed_packages_match_their_lock_file():
    freeze = "numpy==2.3.1\nopencv-python==4.12.0.88\npillow==11.3.0\npyside6==6.9.1\n"
    assert locks.problems(LOCK, freeze) == []


def test_a_package_the_lock_file_does_not_pin_another_version_or_a_missing_one_is_a_problem():
    freeze = "numpy==2.3.2\nopencv-python==4.12.0.88\npillow==11.3.0\nextra-thing==1.0\n"
    found = locks.problems(LOCK, freeze)
    assert "numpy 2.3.2 is installed but the lock file pins 2.3.1" in found
    assert "extra-thing 1.0 is installed but the lock file doesn't pin it" in found
    assert "PySide6 6.9.1 is pinned but not installed" in found
    assert len(found) == 3


def test_a_package_installed_from_a_path_is_a_problem():
    freeze = "numpy==2.3.1\nopencv-python==4.12.0.88\npillow==11.3.0\npyside6==6.9.1\nthing @ file:///tmp/thing\n"
    assert locks.problems(LOCK, freeze) == ["thing @ file:///tmp/thing: installed without a version"]


def test_writing_a_lock_file_for_an_unknown_platform_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        locks.write("amiga-68k", tmp_path / "x.txt")


@pytest.mark.parametrize("platform", sorted(locks.PLATFORMS))
def test_each_release_platform_has_a_lock_file_pinning_what_its_build_installs(platform):
    text = locks.lock_path(platform).read_text(encoding="utf-8")
    name = locks.PLATFORMS[platform]
    assert text.startswith(f"# Every package a {name} release build installs ({platform}, Python 3.12), pinned.")
    pinned = locks.pins(text)
    assert all(re.fullmatch(r"[0-9][0-9A-Za-z.+!-]*", version) for _, version in pinned.values())
    assert locks.unpinned(text) == []
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    needed = [re.match(r"[A-Za-z0-9_.-]+", requirement).group(0) for requirement in project["dependencies"]]
    for dependency in needed + ["pyinstaller"]:
        assert locks.normalized(dependency) in pinned, f"{platform}'s lock file doesn't pin {dependency}"
    assert locks.normalized(project["name"]) not in pinned  # the app itself is installed from the checkout


@pytest.mark.parametrize(
    "workflow, platform", [("release.yml", "${{ matrix.platform }}"), ("release-macos.yml", "macos-arm64")]
)
def test_the_release_builds_install_and_check_their_lock_file(workflow, platform):
    text = (ROOT / ".github" / "workflows" / workflow).read_text(encoding="utf-8")
    lock = f"packaging/locks/{platform}-requirements.txt"
    assert f'-c "{lock}"' in text or f"-c {lock}" in text
    assert "packaging/locks.py check" in text
