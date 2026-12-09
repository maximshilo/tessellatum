"""The command line (``tessellatum.cli``, ``tessellatum-cli``): the program and its dispatch from ``tessellatum``, the
``settings`` command, its exit codes and messages; the help, kept as written (an interface change is a deliberate
diff)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tessellatum import __version__, api, cli
from tessellatum.core import settings as registry

HELP_DIR = Path(__file__).parent / "cli_help"
HELPS = {"program": ["--help"], "convert": ["convert", "--help"], "settings": ["settings", "--help"],
         "models": ["models", "--help"]}


def _run(capsysbinary, *argv) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsysbinary.readouterr()
    return code, out.decode("utf-8"), err.decode("utf-8")


# -- The program -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("argv, command", [
    (["settings"], True), (["convert", "x.jpg"], True), (["--help"], True), (["-h"], True), (["--version"], True),
    ([], False), (["--self-test", "x"], False), (["picture.jpg"], False), (["--help", "settings"], True),
])
def test_the_commands_are_told_from_the_window_s_arguments(argv, command):
    assert cli.is_command(argv) is command


def test_the_version_and_a_usage_error(capsysbinary):
    code, out, _ = _run(capsysbinary, "--version")
    assert code == cli.EXIT_OK and out.strip() == f"tessellatum-cli {__version__}"
    code, out, err = _run(capsysbinary, "settings", "--bogus")
    assert code == cli.EXIT_USAGE and out == "" and "unrecognized arguments: --bogus" in err
    code, _, err = _run(capsysbinary)
    assert code == cli.EXIT_USAGE and "COMMAND" in err


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="argparse's help layout differs between versions; CI runs "
                                                            "3.12")
@pytest.mark.parametrize("name", sorted(HELPS))
def test_the_help_is_as_written(capsysbinary, name):
    code, out, _ = _run(capsysbinary, *HELPS[name])
    assert code == cli.EXIT_OK
    kept = (HELP_DIR / f"{name}.txt").read_text(encoding="utf-8")
    assert out.replace("\r\n", "\n") == kept, (
        f"the help of {name} changed: if meant, write it to tests/cli_help/{name}.txt (an interface change)")


# -- settings --------------------------------------------------------------------------------------------------------
def test_settings_prints_a_settings_file_that_reads_back(capsysbinary, tmp_path):
    code, out, err = _run(capsysbinary, "settings", "-p", "beginner", "--paper", "A3", "--set", "line_art=off",
                          "--set", "num_colors=9")
    assert code == cli.EXIT_OK and err == ""
    path = tmp_path / "mine.json"
    path.write_text(out, encoding="utf-8")
    made = api.read_settings(path)
    assert made == api.settings("Beginner", paper="A3", line_art="off", num_colors=9)
    assert made.preset == registry.CUSTOM  # 9 colors is not Beginner's
    # Passed back, and layered over.
    code, out, _ = _run(capsysbinary, "settings", "-s", str(path), "--set", "legend_detail=name")
    again = json.loads(out)["settings"]
    assert code == 0 and again["choices"]["legend"] == "Name" and again["values"]["num_colors"] == 9


@pytest.mark.parametrize("argv, words", [
    (["--set", "num_colours=4"], "did you mean num_colors"),
    (["--set", "num_colors"], "give NAME=VALUE"),
    (["--set", "num_colors=4", "--set", "num_colors=5"], "--set twice"),
    (["-p", "Beginner,Hard"], "one preset"),
    (["-p", "Beginner,"], "a name between each comma"),
    (["--paper", "B7"], "there is no paper"),
    (["--json"], "--json goes with --list"),
])
def test_settings_refuses_what_is_wrong(capsysbinary, argv, words):
    code, out, err = _run(capsysbinary, "settings", *argv)
    assert code == cli.EXIT_USAGE and out == "" and words in err


def test_a_settings_file_that_is_wrong_is_a_usage_error(capsysbinary, tmp_path):
    (tmp_path / "bad.json").write_text('{"values": {"num_colors": 500}}', encoding="utf-8")
    code, _, err = _run(capsysbinary, "settings", "-s", str(tmp_path / "bad.json"))
    assert code == cli.EXIT_USAGE and "Colors" in err
    code, _, err = _run(capsysbinary, "settings", "-s", str(tmp_path / "none.json"))
    assert code == cli.EXIT_USAGE and "doesn't exist" in err


def test_a_user_preset_is_found_in_the_app_s_folder(capsysbinary, tmp_path, monkeypatch):
    from tessellatum.app.presets import PresetStore

    PresetStore(tmp_path / "presets.json").save("Fine fur", {**registry.preset_values("Hard"), "num_colors": 21})
    monkeypatch.setattr(cli, "presets_file", lambda: tmp_path / "presets.json")
    code, out, _ = _run(capsysbinary, "settings", "-p", "fine fur")
    assert code == 0 and json.loads(out)["settings"]["choices"]["preset"] == "Fine fur"
    code, out, _ = _run(capsysbinary, "settings", "--list")
    assert code == 0 and "your own: Fine fur" in out.splitlines()[0]


def test_the_presets_folder_is_found_without_changing_the_process_s_names():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication

    before = QCoreApplication.applicationName(), QCoreApplication.organizationName()
    path = cli.presets_file()
    assert path is None or path.name == "presets.json"
    assert (QCoreApplication.applicationName(), QCoreApplication.organizationName()) == before


def test_the_listing_names_every_setting(capsysbinary):
    code, out, _ = _run(capsysbinary, "settings", "--list")
    assert code == 0
    for setting in registry.SETTINGS:
        assert f"  {setting.name} " in out
    assert "legend_detail" in out and "Number only | Name" in out and "line_art" in out
    code, out, _ = _run(capsysbinary, "settings", "--list", "--json")
    listed = json.loads(out)
    assert listed["presets"] == list(api.PRESETS) and "A4" in listed["papers"]
    by_name = {entry["name"]: entry for entry in listed["settings"]}
    assert by_name["num_colors"]["preset_owned"] is True and by_name["paper"]["kind"] == "choice"


# -- From another process ----------------------------------------------------------------------------------------------
def _process(*argv, env=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *argv], capture_output=True, timeout=600,
                          env={**os.environ, **(env or {})})


def test_help_and_version_load_neither_the_pipeline_nor_qt():
    done = _process("-c", (
        "import sys; from tessellatum import cli; code = cli.main(['--help']); cli.main(['--version']); "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'numba', 'PySide6', 'cv2', 'numpy'}), "
        "file=sys.stderr); sys.exit(code)"))
    assert done.returncode == 0, done.stderr
    assert done.stderr.decode().strip().splitlines()[-1] == "[]"


def test_tessellatum_runs_a_command_without_a_window():
    done = _process("-c", (
        "import sys; sys.argv = ['tessellatum', 'settings', '--set', 'num_colors=12']; from tessellatum import main; "
        "main.main()"), env={"QT_QPA_PLATFORM": "minimal"})
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.decode("utf-8"))["settings"]["values"]["num_colors"] == 12
    done = _process("-m", "tessellatum.main", "settings", "--set", "nope=1")
    assert done.returncode == cli.EXIT_USAGE and b"there is no setting 'nope'" in done.stderr


def test_a_standalone_build_s_cli_executable_is_always_the_command_line(monkeypatch, tmp_path):
    from tessellatum import main

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "tessellatum-cli.exe"))
    monkeypatch.setattr(sys, "argv", ["tessellatum-cli"])
    monkeypatch.setattr(main, "_window", lambda: pytest.fail("the window opened"))
    with pytest.raises(SystemExit) as done:
        main.main()
    assert done.value.code == cli.EXIT_USAGE  # no command given: the usage, not the window
    assert main.is_cli_build()
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Tessellatum.exe"))
    assert not main.is_cli_build()


# -- models ----------------------------------------------------------------------------------------------------------
def test_models_lists_each_model_and_downloads_those_not_here(capsysbinary, monkeypatch, tmp_path):
    from tessellatum.core import models

    monkeypatch.setattr(models, "locate", lambda key: None)
    code, out, _ = _run(capsysbinary, "models")
    assert code == cli.EXIT_OK and "subject-cutout" in out and "not here: tessellatum-cli models download" in out
    asked = []

    def download(key, progress=None, should_cancel=None, folder=None):
        asked.append((key, folder))
        progress(50, 100)
        progress(100, 100)
        return tmp_path / "m.onnx"

    monkeypatch.setattr(models, "download", download)
    code, _, err = _run(capsysbinary, "models", "download", "--to", str(tmp_path))
    assert code == cli.EXIT_OK and asked == [("subject-cutout", tmp_path)]
    assert "50% of" in err and "downloaded to" in err

    def failing(key, progress=None, should_cancel=None, folder=None):
        raise models.DownloadError(models.OFFLINE, "The model couldn't be reached: check the connection (no).")

    monkeypatch.setattr(models, "download", failing)
    code, _, err = _run(capsysbinary, "models", "download", "-q")
    assert code == cli.EXIT_FAILED and "check the connection" in err
