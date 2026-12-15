"""The release notes the release workflow publishes (``packaging/release_notes.py``)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("release_notes", ROOT / "packaging" / "release_notes.py")
release_notes = importlib.util.module_from_spec(_spec)
sys.modules["release_notes"] = release_notes
_spec.loader.exec_module(release_notes)

CHANGELOG = """# Changelog

## [1.2.0] - 2026-02-01

### Added

- A new setting, described over
  two lines.

## [1.1.1] - 2026-01-15

### Fixed

- A fix.

## [1.1.0] - 2026-01-01

- The last release.

[1.1.0]: https://example.invalid/v1.1.0
"""


def test_the_notes_of_one_version_are_its_section_unwrapped_then_the_downloads():
    text = release_notes.notes("1.2.0", CHANGELOG)
    assert text.startswith("### Added\n\n- A new setting, described over two lines.\n")
    assert "A fix" not in text
    for name in ("windows-x64.zip", "linux-x64.tar.gz"):
        assert f"`Tessellatum-1.2.0-{name}`" in text
    assert "macos-arm64" not in text  # the release workflow builds no macOS app
    assert "packaging/build_macos.sh" in text


def test_the_notes_since_the_last_release_hold_every_version_after_it_newest_first():
    text = release_notes.notes("1.2.0", CHANGELOG, since="1.1.0")
    assert text.index("## 1.2.0 (2026-02-01)") < text.index("## 1.1.1 (2026-01-15)")
    assert "A fix." in text and "The last release" not in text and "example.invalid" not in text


def test_the_notes_since_the_version_before_are_its_section_alone():
    assert release_notes.notes("1.2.0", CHANGELOG, since="1.1.1") == release_notes.notes("1.2.0", CHANGELOG)


def test_a_version_missing_from_the_changelog_has_no_notes():
    with pytest.raises(SystemExit):
        release_notes.notes("1.3.0", CHANGELOG)


def test_the_changelog_has_notes_for_this_version_and_every_one_since_1_0_0():
    from tessellatum import __version__

    text = release_notes.notes(__version__, (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), since="1.0.0")
    major, minor, patch = (int(part) for part in __version__.split("."))
    if (major, minor) == (1, 0):  # every patch release since 1.0.0 has its section, none lost (as 1.0.7's once was)
        assert [f"## 1.0.{p} (" in text for p in range(1, patch + 1)] == [True] * patch


def test_a_release_s_notes_say_how_to_open_its_macos_build_once_it_is_attached(tmp_path):
    text = release_notes.notes("1.2.0", CHANGELOG)
    assert release_notes.NO_MACOS in text

    added = release_notes.with_macos(text, "1.2.0")
    assert release_notes.NO_MACOS not in added
    assert "`Tessellatum-1.2.0-macos-arm64.zip`" in added and "Open Anyway" in added
    assert added.replace(release_notes.macos_download("1.2.0"), release_notes.NO_MACOS) == text
    assert release_notes.with_macos(added, "1.2.0") == added  # run again: unchanged
    with pytest.raises(SystemExit, match="no macOS line"):
        release_notes.with_macos("Notes without a downloads list.", "1.2.0")

    notes = tmp_path / "notes.md"
    notes.write_text(text, encoding="utf-8")
    script = ROOT / "packaging" / "release_notes.py"
    import subprocess

    subprocess.run([sys.executable, str(script), "--with-macos", "1.2.0", str(notes)], check=True)
    assert notes.read_text(encoding="utf-8") == added


OLD_LOCK = "# A header.\nnumpy==2.3.1\nonnxruntime==1.25.0\nfoo==1.0\n"
NEW_LOCK = "# A header.\nnumpy==2.3.2\nonnxruntime==1.25.0\nbar==0.5\n"


def test_the_notes_list_the_pinned_packages_that_changed_since_the_last_release():
    old = {"windows-x64": OLD_LOCK, "linux-x64": OLD_LOCK, "macos-arm64": OLD_LOCK}
    new = {"windows-x64": NEW_LOCK, "linux-x64": NEW_LOCK, "macos-arm64": OLD_LOCK.replace("2.3.1", "2.3.2")}
    assert release_notes.dependency_changes(old, new, "1.1.1").split("\n") == [
        "## Dependencies",
        "",
        "The pinned packages that changed since 1.1.1:",
        "",
        "- bar 0.5 (added; Windows, Linux)",
        "- foo 1.0 (removed; Windows, Linux)",
        "- numpy 2.3.1 → 2.3.2",
    ]


def test_the_notes_have_no_dependencies_section_when_no_pin_changed():
    locked = {"windows-x64": OLD_LOCK, "linux-x64": OLD_LOCK}
    assert release_notes.dependency_changes(locked, dict(locked), "1.1.1") == ""


def test_the_first_release_with_lock_files_says_its_builds_are_pinned():
    section = release_notes.dependency_changes({"windows-x64": None}, {"windows-x64": NEW_LOCK}, "1.1.1")
    assert section.startswith("## Dependencies\n\nRelease builds now install exact versions")


def test_the_dependencies_section_comes_before_the_downloads():
    text = release_notes.notes("1.2.0", CHANGELOG, "1.1.1", "## Dependencies\n\n- numpy 2.3.1 → 2.3.2")
    assert text.index("- A new setting") < text.index("## Dependencies") < text.index("## Download")


def test_the_lock_files_at_a_commit_that_has_none_are_missing():
    assert set(release_notes.lock_files("no-such-ref-anywhere").values()) == {None}
