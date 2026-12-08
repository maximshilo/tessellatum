"""``tessellatum-cli convert``: inputs found (files, folders, patterns, projects), outputs named and written whole,
levels at once, the framing, settings layered, reports on stderr and as JSON Lines, and the exit codes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tessellatum import api, cli
from tessellatum.core import pipeline
from tessellatum.core.edits import RECOLOR, RegionEdit
from tessellatum.core.framing import Framing

W, H = 360, 240


def _blocks(size=(W, H)) -> np.ndarray:
    colors = [(230, 60, 50), (40, 90, 200), (250, 220, 60), (30, 160, 70), (240, 240, 240), (90, 40, 120)]
    picture = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for index, color in enumerate(colors):
        x, y = (index % 3) * size[0] // 3, (index // 3) * size[1] // 2
        picture[y: y + size[1] // 2, x: x + size[0] // 3] = color
    return picture


def _picture(path: Path, size=(W, H), exif_turn: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(_blocks(size))
    if exif_turn is None:
        image.save(path)
    else:
        exif = image.getexif()
        exif[0x0112] = exif_turn
        image.save(path, exif=exif)
    return path


@pytest.fixture(autouse=True)
def _fresh_cache():
    yield
    pipeline.clear_cache()


def _convert(capsysbinary, *argv) -> tuple[int, list[dict], str]:
    code = cli.main(["convert", *map(str, argv)])
    out, err = capsysbinary.readouterr()
    lines = out.decode("utf-8").splitlines()
    return code, [json.loads(line) for line in lines if line.startswith("{")], err.decode("utf-8")


# -- Writing -----------------------------------------------------------------------------------------------------------
def test_a_picture_becomes_a_pdf_beside_it(capsysbinary, tmp_path):
    picture = _picture(tmp_path / "cat.png")
    code, _, err = _convert(capsysbinary, picture)
    assert code == cli.EXIT_OK
    assert (tmp_path / "cat.pdf").read_bytes().startswith(b"%PDF")
    assert err.startswith(f"{tmp_path / 'cat.pdf'}: A4, ") and "colors, difficulty " in err
    # The same file the API writes.
    page = api.make_page(api.open_picture(picture), api.settings())
    assert api.save_pdf(page, tmp_path / "api.pdf").read_bytes() == (tmp_path / "cat.pdf").read_bytes()


def test_a_folder_with_a_bad_file_writes_the_rest_and_exits_1(capsysbinary, tmp_path):
    _picture(tmp_path / "in" / "a.png")
    _picture(tmp_path / "in" / "b.jpg")
    (tmp_path / "in" / "broken.png").write_bytes(b"not a picture")
    (tmp_path / "in" / "notes.txt").write_text("not taken")
    _picture(tmp_path / "in" / "deeper" / "c.png")
    code, records, err = _convert(capsysbinary, tmp_path / "in", "-o", tmp_path / "out", "--json", "-f", "pdf,palette")
    assert code == cli.EXIT_FAILED
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["a.gpl", "a.pdf", "b.gpl", "b.pdf"]
    statuses = [(Path(r["input"]).name, r["status"], r["error"] and r["error"]["code"]) for r in records]
    assert statuses == [("a.png", "written", None)] * 2 + [("b.jpg", "written", None)] * 2 + [
        ("broken.png", "failed", "unreadable")]
    assert "broken.png" in err and "isn't a picture" in err and "written" not in err  # --json: errors alone
    first = records[0]
    assert first["schema"] == 1 and first["format"] == "pdf" and first["variant"] == "page" and first["level"] is None
    assert first["paper"] == "A4" and first["regions"] > 0 and first["colors"] > 0
    assert 1 <= first["difficulty"]["score"] <= 10 and len(first["hours"]) == 2 and first["warnings"] == []
    assert first["output"] == Path(os.path.abspath(tmp_path / "out" / "a.pdf")).as_posix()
    # Recursive: the subfolder repeated under the output folder.
    code, _, _ = _convert(capsysbinary, tmp_path / "in", "-o", tmp_path / "out", "-r", "-q")
    assert (tmp_path / "out" / "deeper" / "c.pdf").exists()


def test_tile_prints_a_pdf_over_sheets_as_the_api_does(capsysbinary, tmp_path):
    picture = _picture(tmp_path / "cat.png")
    code, records, _ = _convert(capsysbinary, picture, "--paper", "A2", "--tile", "letter", "--overlap", "15", "--json")
    assert code == cli.EXIT_OK and records[0]["format"] == "pdf"
    page = api.make_page(api.open_picture(picture), api.settings(paper="A2"))
    expected = api.save_pdf(page, tmp_path / "api.pdf", tile="Letter", overlap_mm=15).read_bytes()
    assert (tmp_path / "cat.pdf").read_bytes() == expected
    code, _, _ = _convert(capsysbinary, picture, "--paper", "A2", "--overwrite", "--tile")  # alone: A4, for A2
    assert code == cli.EXIT_OK
    assert (tmp_path / "cat.pdf").read_bytes() == api.save_pdf(page, tmp_path / "a4.pdf", tile="A4").read_bytes()
    code, _, err = _convert(capsysbinary, picture, "--overlap", "80")
    assert code == cli.EXIT_USAGE and "0 to 50 mm" in err


def test_levels_variants_and_formats_name_their_files(capsysbinary, tmp_path):
    picture = _picture(tmp_path / "cat.png")
    code, records, _ = _convert(capsysbinary, picture, "-p", "beginner,Easy", "-f", "pdf,png,project",
                                "--variant", "page,tinted", "--pixels", "600", "--json")
    assert code == cli.EXIT_OK
    names = sorted(p.name for p in tmp_path.iterdir() if p.name != "cat.png")
    assert names == ["cat-Beginner-tinted.pdf", "cat-Beginner-tinted.png", "cat-Beginner.pdf", "cat-Beginner.png",
                     "cat-Beginner.tessellatum", "cat-Easy-tinted.pdf", "cat-Easy-tinted.png", "cat-Easy.pdf",
                     "cat-Easy.png", "cat-Easy.tessellatum"]
    assert {r["level"] for r in records} == {"Beginner", "Easy"}
    assert max(Image.open(tmp_path / "cat-Easy.png").size) >= 600
    code, _, _ = _convert(capsysbinary, picture, "--variant", "lines")
    assert code == cli.EXIT_OK and (tmp_path / "cat-lines.pdf").read_bytes().startswith(b"%PDF")
    code, _, _ = _convert(capsysbinary, picture, "-f", "svg", "--variant", "lines")
    assert code == cli.EXIT_OK and (tmp_path / "cat-lines.svg").read_bytes().startswith(b"<?xml")
    # The project opens with the level's settings.
    _, settings = api.open_project(tmp_path / "cat-Beginner.tessellatum")
    assert settings.preset == "Beginner"


def test_files_that_exist_are_skipped_unless_overwritten(capsysbinary, tmp_path):
    picture = _picture(tmp_path / "cat.png")
    (tmp_path / "cat.pdf").write_bytes(b"mine")
    code, records, _ = _convert(capsysbinary, picture, "-f", "pdf,palette", "--json")
    assert code == cli.EXIT_OK and (tmp_path / "cat.pdf").read_bytes() == b"mine"
    assert [(r["format"], r["status"]) for r in records] == [("pdf", "skipped"), ("palette", "written")]
    assert records[0]["error"]["code"] == "exists"
    code, records, _ = _convert(capsysbinary, picture, "-f", "pdf,palette", "--json")
    assert [r["status"] for r in records] == ["skipped", "skipped"]  # made again: nothing to do
    code, records, _ = _convert(capsysbinary, picture, "--overwrite", "--json")
    assert records[0]["status"] == "written" and (tmp_path / "cat.pdf").read_bytes().startswith(b"%PDF")


def test_a_dry_run_names_what_it_would_write(capsysbinary, tmp_path):
    _picture(tmp_path / "a.png")
    _picture(tmp_path / "b.png")
    code, records, err = _convert(capsysbinary, tmp_path / "*.png", "-n", "-p", "all", "--json", "-v")
    assert code == 0 and [r["status"] for r in records] == ["planned"] * 10
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "b.png"]
    assert "10 files would be written" in err


def test_patterns_are_expanded_and_one_matching_nothing_is_said(capsysbinary, tmp_path):
    _picture(tmp_path / "a.png")
    code, records, err = _convert(capsysbinary, tmp_path / "a.*", tmp_path / "z*.jpg", tmp_path / "gone.png", "-n",
                                  "--json")
    assert code == cli.EXIT_FAILED
    assert [(Path(r["input"]).name, r["status"]) for r in records] == [
        ("a.png", "planned"), ("gone.png", "failed"), ("z*.jpg", "failed")]
    assert "no picture or project matches it" in err and "gone.png doesn't exist" in err


def test_two_inputs_writing_one_file_are_refused(capsysbinary, tmp_path):
    _picture(tmp_path / "x" / "cat.png")
    _picture(tmp_path / "y" / "cat.jpg")
    code, records, _ = _convert(capsysbinary, tmp_path / "x" / "cat.png", tmp_path / "y" / "cat.jpg", "-o",
                                tmp_path / "out", "-n", "--json")
    assert code == cli.EXIT_FAILED
    assert [r["status"] for r in records] == ["planned", "failed"] and records[1]["error"]["code"] == "same-output"


def test_an_output_file_is_for_one_file_only(capsysbinary, tmp_path):
    picture = _picture(tmp_path / "cat.png")
    code, _, _ = _convert(capsysbinary, picture, "-o", tmp_path / "page.pdf", "-q")
    assert code == 0 and (tmp_path / "page.pdf").exists()
    code, _, err = _convert(capsysbinary, picture, "-o", tmp_path / "page.pdf", "-p", "Easy,Hard")
    assert code == cli.EXIT_USAGE and "is a file, but the run writes 2 files" in err
    code, _, err = _convert(capsysbinary, picture, "-o", tmp_path / "page.png")
    assert code == cli.EXIT_USAGE and "a pdf file ends in .pdf" in err


@pytest.mark.parametrize("argv, words", [
    (["--set", "num_colours=3"], "did you mean num_colors"),
    (["-p", "Expert"], "there is no preset"),
    (["-p", "Easy,easy"], "names a preset twice"),
    (["-f", "pdf,tiff"], "give one or more of pdf, png, svg, palette, project"),
    (["--crop", "0.5,0,0.4,1"], "left before right"),
    (["--straighten", "60"], "from -45 to 45"),
    (["--turn", "45"], "invalid choice"),
    (["--dpi", "300", "--pixels", "900"], "not allowed with argument"),
    (["-q", "-v"], "not allowed with argument"),
])
def test_a_wrong_command_line_is_found_before_any_page(capsysbinary, tmp_path, argv, words):
    picture = _picture(tmp_path / "cat.png")
    code, records, err = _convert(capsysbinary, picture, *argv)
    assert code == cli.EXIT_USAGE and records == [] and words in err
    assert [p.name for p in tmp_path.iterdir()] == ["cat.png"]


# -- Framing and projects ----------------------------------------------------------------------------------------------
def test_a_phone_photo_is_made_upright_unless_told_not_to(capsysbinary, tmp_path):
    picture = _picture(tmp_path / "phone.jpg", exif_turn=6)
    _, records, _ = _convert(capsysbinary, picture, "--json", "-n")
    _, (upright,), _ = _convert(capsysbinary, picture, "--json", "-o", tmp_path / "upright.pdf")
    _, (stored,), _ = _convert(capsysbinary, picture, "--json", "--no-exif", "-o", tmp_path / "stored.pdf")
    assert upright["size_mm"][0] < upright["size_mm"][1]  # taller than wide, as the camera held it
    assert stored["size_mm"][0] > stored["size_mm"][1]


def test_the_framing_flags_frame_as_the_dialog_does(tmp_path):
    from argparse import Namespace

    from tessellatum import convert

    picture = api.open_picture(_picture(tmp_path / "phone.jpg", exif_turn=6))
    flags = dict(mirror=False, turn=None, straighten=None, crop=None, no_exif=False)
    assert convert.framing_for(Namespace(**flags), picture, None) == picture.upright
    framing = convert.framing_for(Namespace(**{**flags, "mirror": True, "turn": 90, "straighten": -2.5,
                                               "crop": (0.1, 0.0, 0.9, 1.0)}), picture, None)
    # The upright picture, flipped as seen, then a quarter turn more, as the Frame dialog's Mirror and Turn Right.
    assert framing == Framing(size=(W, H), mirrored=True, quarter_turns=(-1 + 1) % 4, angle=-2.5,
                              crop=(0.1, 0.0, 0.9, 1.0))
    kept = Framing(size=(W, H), crop=(0.2, 0.2, 0.8, 0.8))
    assert convert.framing_for(Namespace(**flags), picture, kept) == kept


def test_a_project_brings_its_settings_framing_and_edits(capsysbinary, tmp_path):
    picture = api.open_picture(_picture(tmp_path / "cat.png"))
    framing = Framing(size=(W, H), crop=(0.0, 0.0, 0.5, 1.0))
    edits = (RegionEdit(RECOLOR, ((0.1, 0.2),), (5, 5, 5)),)
    kept = api.settings("Easy", paper="A3").replace(framing=framing, edits=edits)
    project = api.save_project(picture, kept, tmp_path / "work.tessellatum")
    code, (record,), _ = _convert(capsysbinary, project, "--json", "-o", tmp_path / "out.pdf", "--set", "line_art=off")
    assert code == 0 and record["paper"] == "A3" and record["preset"] == "Easy"
    expected = api.make_page(picture, kept.replace(line_art=False))
    assert api.save_pdf(expected, tmp_path / "expected.pdf").read_bytes() == (tmp_path / "out.pdf").read_bytes()
    # A framing flag replaces the project's framing; its edits stay.
    code, (record,), _ = _convert(capsysbinary, project, "--json", "-o", tmp_path / "turned.pdf", "--turn", "90")
    assert record["size_mm"][0] < record["size_mm"][1]


# -- Failures, stops and other processes -------------------------------------------------------------------------------
def test_a_bug_while_writing_is_reported_and_the_run_goes_on(capsysbinary, tmp_path, monkeypatch):
    _picture(tmp_path / "a.png")
    _picture(tmp_path / "b.png")
    real = api.save_pdf
    monkeypatch.setattr(api, "save_pdf", lambda page, path, **kw: (_ for _ in ()).throw(RuntimeError("boom"))
                        if Path(path).stem == "a" else real(page, path, **kw))
    code, records, err = _convert(capsysbinary, tmp_path, "--json")
    assert code == cli.EXIT_FAILED
    assert [(r["status"], r["error"] and r["error"]["code"]) for r in records] == [("failed", "internal"),
                                                                                   ("written", None)]
    assert "please report it" in err


def test_ctrl_c_stops_with_130_and_leaves_no_half_file(capsysbinary, tmp_path, monkeypatch):
    _picture(tmp_path / "a.png")
    _picture(tmp_path / "b.png")
    real = api.make_page
    made = []

    def make(picture, settings, **kw):
        if made:
            raise KeyboardInterrupt
        made.append(picture)
        return real(picture, settings, **kw)

    monkeypatch.setattr(api, "make_page", make)
    code, _, err = _convert(capsysbinary, tmp_path)
    assert code == cli.EXIT_INTERRUPTED and "stopped: 1 files written" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.pdf", "a.png", "b.png"]


def test_a_pipe_gets_utf8_json_and_the_exit_code(tmp_path):
    folder = tmp_path / "pictures"
    _picture(folder / "ギャラリー café.png")
    done = subprocess.run(
        [sys.executable, "-m", "tessellatum.cli", "convert", str(folder), "--json", "-f", "palette"],
        capture_output=True, timeout=600, env={**os.environ, "PYTHONIOENCODING": ""},
    )
    assert done.returncode == 0, done.stderr
    (record,) = [json.loads(line) for line in done.stdout.decode("utf-8").splitlines()]
    assert record["output"].endswith("ギャラリー café.gpl") and record["status"] == "written"
    done = subprocess.run([sys.executable, "-m", "tessellatum.cli", "convert", str(tmp_path / "none.png")],
                          capture_output=True, timeout=600)
    assert done.returncode == cli.EXIT_FAILED
    done = subprocess.run([sys.executable, "-m", "tessellatum.cli", "convert"], capture_output=True, timeout=600)
    assert done.returncode == cli.EXIT_USAGE


def test_a_user_preset_names_its_files_as_kept(capsysbinary, tmp_path, monkeypatch):
    from tessellatum.app.presets import PresetStore
    from tessellatum.core import settings as registry

    PresetStore(tmp_path / "presets.json").save("Fine Fur", {**registry.preset_values("Hard"), "num_colors": 21})
    monkeypatch.setattr(cli, "presets_file", lambda: tmp_path / "presets.json")
    picture = _picture(tmp_path / "cat.png")
    code, records, _ = _convert(capsysbinary, picture, "-p", "fine fur,easy", "-n", "--json")
    assert code == 0 and [Path(r["output"]).name for r in records] == ["cat-Fine Fur.pdf", "cat-Easy.pdf"]
