"""The PyInstaller spec (packaging/tessellatum.spec), run with stand-ins for PyInstaller's build steps, so what it asks
for is checked on every platform without building."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

SPEC = Path(__file__).parents[1] / "packaging" / "tessellatum.spec"


class _Step:
    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs


def run_spec(platform: str, monkeypatch) -> dict:
    """The spec's names after it runs as on ``platform``, its build steps recorded rather than made."""
    monkeypatch.setattr(sys, "platform", platform)
    names = {
        "SPECPATH": str(SPEC.parent),
        "Analysis": lambda *a, **k: SimpleNamespace(pure=[], zipped_data=[], scripts=[], binaries=[], zipfiles=[],
                                                    datas=[]),
        "PYZ": _Step, "EXE": _Step, "COLLECT": _Step, "BUNDLE": _Step,
    }
    exec(compile(SPEC.read_text(encoding="utf-8"), str(SPEC), "exec"), names)
    return names


def info_plist(names: dict) -> dict:
    """The macOS bundle's Info.plist keys as PyInstaller writes them: the bundle runs the first executable it
    collects and takes the console setting of the last, a console app being marked background-only; the spec's own
    keys go over those."""
    executables = [arg for arg in names["app"].args[0].args if isinstance(arg, _Step) and "console" in arg.kwargs]
    plist = {"CFBundleExecutable": executables[0].kwargs["name"]}
    if executables[-1].kwargs["console"]:
        plist["LSBackgroundOnly"] = True
    else:
        plist["NSHighResolutionCapable"] = True
    plist.update(names["app"].kwargs.get("info_plist") or {})
    return plist


def test_the_build_has_the_window_and_the_command_line(monkeypatch):
    names = run_spec("win32", monkeypatch)
    executables = {arg.kwargs["name"]: arg.kwargs["console"] for arg in names["coll"].args if isinstance(arg, _Step)}
    assert executables == {"Tessellatum": False, "tessellatum-cli": True}
    assert "app" not in names  # the bundle is macOS's alone


def test_the_macos_app_has_its_menu_bar_and_dock_icon(monkeypatch):
    plist = info_plist(run_spec("darwin", monkeypatch))
    assert plist["CFBundleExecutable"] == "Tessellatum"
    assert plist.get("LSBackgroundOnly", False) is False  # a background-only app has no menu bar nor Dock icon
    assert plist["NSHighResolutionCapable"] is True
