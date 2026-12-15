"""The Python API (``tessellatum.api``): pictures and projects opened, settings made as the panel makes them, pages made
as the Export makes them, and the files written equal to the window's; Qt-free but for a PNG."""

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tessellatum import api
from tessellatum.app import exporting
from tessellatum.app import project as projects
from tessellatum.core import difficulty, pipeline
from tessellatum.core import settings as registry
from tessellatum.core.edits import RECOLOR, RegionEdit
from tessellatum.core.framing import Framing
from tessellatum.core.painting import Version
from tessellatum.core.render import TONE_FIELDS, TONES
from tessellatum.core.strokes import MORE, DetailStroke

import pdf_reading

try:  # the window's test needs a QApplication, made before any test can make a bare QGuiApplication (a PNG does)
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
except ImportError:
    _app = None

W, H = 360, 240
PAINTS = (("Ultramarine", (40, 40, 200)), ("Cadmium red", (200, 40, 40)), ("Lemon", (230, 210, 60)),
          ("Titanium white", (255, 255, 255)), ("Ivory black", (20, 20, 22)))


def _blocks(size=(W, H)) -> np.ndarray:
    """Six flat blocks of color, two rows of three (RGB)."""
    colors = [(230, 60, 50), (40, 90, 200), (250, 220, 60), (30, 160, 70), (240, 240, 240), (90, 40, 120)]
    picture = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for index, color in enumerate(colors):
        x, y = (index % 3) * size[0] // 3, (index // 3) * size[1] // 2
        picture[y: y + size[1] // 2, x: x + size[0] // 3] = color
    return picture


@pytest.fixture
def picture_path(tmp_path):
    path = tmp_path / "blocks.png"
    Image.fromarray(_blocks()).save(path)
    return path


@pytest.fixture(autouse=True)
def _fresh_cache():
    yield
    pipeline.clear_cache()


# -- Pictures and projects ---------------------------------------------------------------------------------------------
def test_a_picture_opens_as_the_app_opens_it(picture_path):
    picture = api.open_picture(picture_path)
    assert picture.name == "blocks.png" and picture.size == (W, H) and picture.upright == api.IDENTITY
    assert np.array_equal(picture._image, projects.decode_image(picture_path.read_bytes()))
    assert not picture._image.flags.writeable


def test_a_phone_photo_knows_its_camera_s_turn(tmp_path):
    stored = Image.fromarray(_blocks())
    exif = stored.getexif()
    exif[0x0112] = 6
    stored.save(tmp_path / "phone.jpg", exif=exif)
    picture = api.open_picture(tmp_path / "phone.jpg")
    assert picture.upright.quarter_turns == 1 and picture.upright.size == (W, H)


@pytest.mark.parametrize("name, content, code", [
    ("missing.png", None, "not-found"),
    ("notes.png", b"not a picture", "unreadable"),
])
def test_a_picture_that_can_t_be_opened_says_why(tmp_path, name, content, code):
    path = tmp_path / name
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(api.PictureError) as raised:
        api.open_picture(path)
    assert raised.value.code == code and isinstance(raised.value, api.TessellatumError)


def test_a_project_brings_its_picture_and_settings(tmp_path, picture_path):
    picture = api.open_picture(picture_path)
    kept = api.settings("Easy").replace(
        framing=Framing(size=(W, H), crop=(0.1, 0.1, 0.9, 0.9)),
        strokes=(DetailStroke(MORE, 0.05, ((0.5, 0.5),)),),
        edits=(RegionEdit(RECOLOR, ((0.2, 0.2),), (10, 10, 10)),),
    )
    path = api.save_project(picture, kept, tmp_path / "work.tessellatum")
    opened, settings = api.open_project(path)
    assert settings == kept and opened.name == "blocks.png" and opened.size == (W, H)
    with pytest.raises(api.ProjectError) as raised:
        api.open_project(tmp_path / "nothing.tessellatum")
    assert raised.value.code == "not-found"


# -- Settings ----------------------------------------------------------------------------------------------------------
def test_settings_are_layered_as_the_panel_layers_them():
    made = api.settings("Beginner", paper="a3", legend_detail="name", line_art="off", tone="dark")
    assert made.preset == "Beginner" and made.paper == "A3" and made.legend == "Name" and made.line_art is False
    assert made.difficulty_params() == difficulty.for_medium(difficulty.params_for_preset("Beginner"), made.medium)
    assert made.tone == "Dark" and [made.values[f] for f in TONE_FIELDS] == list(TONES["Dark"])
    # A setting the preset owns, moved: Custom, the preset's other values kept; put back to the preset's: the preset.
    owned = registry.preset_values("Beginner")
    custom = api.settings("Beginner", num_colors=owned["num_colors"] + 3)
    assert custom.preset == registry.CUSTOM
    assert {k: custom.values[k] for k in owned if k != "num_colors"} == {k: v for k, v in owned.items() if k != "num_colors"}
    assert api.settings("Beginner", num_colors=owned["num_colors"]).preset == "Beginner"
    # A gray set by hand: a custom tone.
    assert api.settings(line_gray=33).tone == registry.CUSTOM_TONE
    # Over a base: what isn't set stays.
    base = api.settings("Hard", paper="Letter")
    assert api.settings(base=base, background="simpler").paper == "Letter"
    assert api.settings("medium", base=base).preset == "Medium"


@pytest.mark.parametrize("name, kept, size", [
    ("40 x 50 cm canvas", "40 × 50 cm canvas", None),
    ("TABLOID", "Tabloid", None),
    ("297x210mm", "Custom", (210.0, 297.0)),
    ("21x29.7cm", "Custom", (210.0, 297.0)),
    ("8.5x11in", "Custom", (215.9, 279.4)),
])
def test_a_paper_is_named_forgivingly_or_given_as_a_size(name, kept, size):
    made = api.settings(paper=name)
    assert made.paper == kept
    if size is not None:
        assert (made.values["custom_width_mm"], made.values["custom_height_mm"]) == pytest.approx(size)


@pytest.mark.parametrize("call, words", [
    (lambda: api.settings(num_colours=5), "did you mean num_colors"),
    (lambda: api.settings(num_colors=1), "num_colors"),
    (lambda: api.settings(num_colors=5.5), "whole number"),
    (lambda: api.settings(legend_detail="everything"), "is one of"),
    (lambda: api.settings(line_art="maybe"), "on or off"),
    (lambda: api.settings("Expert"), "there is no preset 'Expert'"),
    (lambda: api.settings(paper="B5"), "there is no paper"),
    (lambda: api.settings(paper="5x5mm"), "paper '5x5mm'"),
    (lambda: api.settings(paints="x"), "settings file"),
])
def test_wrong_settings_say_what_is_wrong(call, words):
    with pytest.raises(api.SettingsError) as raised:
        call()
    assert words in str(raised.value) and raised.value.code == "bad-settings"


def test_a_user_preset_is_found_by_name(tmp_path):
    from tessellatum.app.presets import PresetStore

    store = PresetStore(tmp_path / "presets.json")
    values = {**registry.preset_values("Hard"), "num_colors": 21}
    store.save("Fine fur", values)
    made = api.settings("fine FUR", presets_file=tmp_path / "presets.json")
    assert made.preset == "Fine fur" and made.values["num_colors"] == 21
    assert made.difficulty_params().num_colors == 21
    with pytest.raises(api.SettingsError, match="Fine fur"):
        api.settings("Coarse", presets_file=tmp_path / "presets.json")


def test_a_settings_file_round_trips_without_what_belongs_to_a_picture(tmp_path, picture_path):
    made = api.settings("Hard", paper="A2", legend_facts="on").replace(
        paints=PAINTS, framing=Framing(size=(W, H), quarter_turns=1),
        edits=(RegionEdit(RECOLOR, ((0.2, 0.2),), (10, 10, 10)),))
    path = tmp_path / "settings.json"
    path.write_text(api.settings_text(made), encoding="utf-8")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "tessellatum-settings" and "edits" not in data["settings"]
    assert "framing" not in data["settings"]
    back = api.read_settings(path)
    assert back == made.replace(framing=api.IDENTITY, edits=())
    # A project's settings, likewise.
    project = api.save_project(api.open_picture(picture_path), made, tmp_path / "w.tessellatum")
    assert api.read_settings(project) == back
    # A file that isn't one.
    path.write_text("{", encoding="utf-8")
    with pytest.raises(api.SettingsError, match="isn't a settings file"):
        api.read_settings(path)
    path.write_text(json.dumps({"format": "tessellatum-settings", "format_version": 99, "settings": {}}), "utf-8")
    with pytest.raises(api.SettingsError, match="newer version"):
        api.read_settings(path)


def test_every_setting_is_listed():
    names = {info.name: info for info in api.setting_names()}
    assert {s.name for s in registry.SETTINGS} <= set(names)
    assert names["num_colors"].kind == "number" and names["num_colors"].preset_owned
    assert names["paper"].kind == "choice" and "A4" in names["paper"].options
    assert names["legend_detail"].aliases == ("legend",) and names["line_art"].kind == "switch"


# -- Pages and files ---------------------------------------------------------------------------------------------------
def test_a_page_is_the_pipeline_s_at_the_export_size(picture_path):
    # The benchmark calls the pipeline (Q4 a): the API's page is that page.
    picture = api.open_picture(picture_path)
    settings = api.settings("Beginner")
    page = api.make_page(picture, settings)
    image = picture._image
    made = pipeline.generate(
        image, settings.difficulty_params(), pipeline.export_long_edge(image, settings.page_style().paper_format),
        style=settings.page_style(), handling=settings.handling(), vector=True,
    )
    assert np.array_equal(page._page.model.region_id_map, made.model.region_id_map)
    assert page._page.palette_rgb == made.palette_rgb
    assert page.regions == made.num_regions and page.colors == len(made.palette_rgb)
    assert 1 <= page.difficulty <= 10 and page.hours[0] < page.hours[1] and page.paper == "A4"


def test_a_preview_is_the_window_s_and_draws_its_variants(picture_path):
    # The gallery script makes its pages so (docs/make_assets.py): as the window's preview, at the working size.
    picture = api.open_picture(picture_path)
    settings = api.settings("Beginner")
    page = api.make_page(picture, settings, preview=True)
    image, style = picture._image, settings.page_style()
    made = pipeline.generate(
        image, settings.difficulty_params(),
        pipeline.working_long_edge(image, settings.difficulty_params(), settings.handling(), style.paper_format),
        style=style, handling=settings.handling(),
    )
    assert np.array_equal(page._page.model.region_id_map, made.model.region_id_map)
    drawn = page.image()
    assert drawn.size == made.page.size and drawn.mode == "RGB"
    assert np.array_equal(np.asarray(page.image("completed")), np.asarray(made.image(Version.COMPLETED)))
    assert np.array_equal(np.asarray(page.image("lines")), np.asarray(made.image(Version.LINES)))
    with pytest.raises(api.SettingsError, match="no variant"):
        page.image("sketch")


def test_a_page_is_framed_and_tells_its_progress(picture_path):
    picture = api.open_picture(picture_path)
    shares = []
    framing = Framing(size=(W, H), quarter_turns=1, crop=(0.0, 0.0, 1.0, 0.5))
    page = api.make_page(picture, api.framed(api.settings("Beginner"), framing), progress=shares.append)
    width, height = page.size_mm
    assert width > height  # the turned picture's top half
    assert shares and shares == sorted(shares) and shares[-1] == pytest.approx(1.0)
    with pytest.raises(api.SettingsError, match="framing was made for"):
        api.make_page(picture, api.framed(api.settings(), Framing(size=(10, 10), mirrored=True)))
    with pytest.raises(api.Cancelled):
        api.make_page(picture, api.settings("Hard"), cancel=lambda: True)


def test_files_are_written_whole_and_warned_of(tmp_path, picture_path):
    page = api.make_page(api.open_picture(picture_path), api.settings("Beginner"))
    pdf = api.save_pdf(page, tmp_path / "page.pdf", variant="tinted")
    assert pdf.read_bytes().startswith(b"%PDF")
    drawing = api.save_svg(page, tmp_path / "page.svg", variant="lines")
    assert drawing.read_bytes().startswith(b"<?xml") and b'id="regions"' in drawing.read_bytes()
    drawing.unlink()
    assert [p.name for p in api.save_palette(page, tmp_path / "page.ase")] == ["page.ase"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blocks.png", "page.ase", "page.pdf"]  # no temp left
    assert page.warnings("png", 100)[0].code == exporting.LOW
    assert page.warnings("pdf") == ()
    with pytest.raises(api.SettingsError, match="variant"):
        api.save_pdf(page, tmp_path / "x.pdf", variant="sketch")
    with pytest.raises(api.SettingsError) as raised:
        api.save_png(page, tmp_path / "x.png", dpi=100_000)
    assert raised.value.code == "bad-resolution" and not (tmp_path / "x.png").exists()
    with pytest.raises(api.WriteError) as raised:
        api.save_pdf(page, tmp_path / "no folder" / "x.pdf")
    assert raised.value.code == "cannot-write"


def test_a_pdf_is_tiled_over_sheets_of_a4_letter_a3_or_tabloid(tmp_path, picture_path):
    picture = api.open_picture(picture_path)
    page = api.make_page(picture, api.settings(paper="A2"), preview=True)
    pdf = api.save_pdf(page, tmp_path / "tiled.pdf", tile=True)  # A2 is sized in mm: A4
    columns, rows = page.sheets()
    assert columns * rows > 1 and page.sheets("A4") == (columns, rows)
    assert len(pdf_reading.sheets(pdf.read_bytes())) >= 1 + columns * rows + 1  # the map, the sheets, the legend
    assert api.save_pdf(page, tmp_path / "a4.pdf", tile="A4").read_bytes() == pdf.read_bytes()
    letter = api.make_page(picture, api.settings(paper="Letter"), preview=True)
    assert [w.code for w in letter.warnings("pdf", tile=True)] == ["one-sheet"]  # Letter on Letter: one sheet
    assert letter.warnings("pdf") == letter.warnings("pdf", tile=None) and "one-sheet" not in [
        w.code for w in letter.warnings("pdf")]
    with pytest.raises(api.SettingsError, match="no sheet 'B5'"):
        api.save_pdf(page, tmp_path / "x.pdf", tile="B5")
    with pytest.raises(api.SettingsError, match="overlap"):
        api.save_pdf(page, tmp_path / "x.pdf", tile="A4", overlap_mm=60)
    assert not (tmp_path / "x.pdf").exists()


def test_a_failed_write_leaves_no_file(tmp_path, picture_path, monkeypatch):
    page = api.make_page(api.open_picture(picture_path), api.settings("Beginner"))

    def half(drawing, palette, path, *args, **kwargs):
        Path(path).write_bytes(b"%PDF half")
        raise OSError("disk full")

    monkeypatch.setattr(exporting.export, "save_pdf", half)
    with pytest.raises(api.WriteError, match="disk full"):
        api.save_pdf(page, tmp_path / "page.pdf")
    assert [p.name for p in tmp_path.iterdir()] == ["blocks.png"]


# -- The same files as the window's Export -----------------------------------------------------------------------------
def test_the_api_writes_what_the_window_exports(tmp_path, picture_path, monkeypatch):
    if _app is None:
        pytest.skip("no PySide6")
    from tessellatum.gui import main_window

    app = _app
    asked = {}

    class FileDialog:
        @staticmethod
        def getSaveFileName(parent, caption, name, file_filter):
            return asked["path"], ""

    monkeypatch.setattr(main_window, "QFileDialog", FileDialog)
    monkeypatch.setattr(main_window, "_warm_up_pipeline", lambda: None)
    window = main_window.MainWindow()
    try:
        def settle():
            deadline = time.monotonic() + 300
            while True:
                app.processEvents()
                if window.jobs.is_idle():
                    app.processEvents()
                    if window.jobs.is_idle():
                        return
                assert time.monotonic() < deadline
                time.sleep(0.005)

        window.files.open_path(picture_path)
        controls = window.controls
        controls.preset_combo.setCurrentText("Beginner")
        controls.set_paints(PAINTS)
        controls.legend_combo.setCurrentText("Name and recipe")
        window.pages.generate_preview()
        settle()
        window.set_framing(Framing(size=(W, H), mirrored=True, crop=(0.05, 0.0, 0.95, 1.0)))
        settle()
        controls.set_export_dpi(150)
        exports = {}
        for radio, name in ((controls.pdf_radio, "window.pdf"), (controls.png_radio, "window.png"),
                            (controls.palette_radio, "window.gpl")):
            if name.endswith(".gpl"):
                controls.palette_combo.setCurrentIndex(controls.palette_combo.findData(".gpl"))
            radio.setChecked(True)
            asked["path"] = str(tmp_path / name)
            window.exporter.export_page()
            settle()
            exports[name] = (tmp_path / name).read_bytes()
        # Tiled: the page over sheets of A3, overlapping by 12 mm.
        controls.pdf_radio.setChecked(True)
        controls.tile_combo.setCurrentIndex(controls.tile_combo.findData("A3"))
        controls.overlap_spin.setValue(12)
        asked["path"] = str(tmp_path / "window-tiled.pdf")
        window.exporter.export_page()
        settle()
        exports["window-tiled.pdf"] = (tmp_path / "window-tiled.pdf").read_bytes()
        settings = controls.snapshot()
    finally:
        window._ask_unsaved = lambda _name: main_window.DISCARD_CHANGES  # the framing set here: not kept
        window.close()
        window.deleteLater()
        app.processEvents()

    page = api.make_page(api.open_picture(picture_path), settings)
    assert api.save_pdf(page, tmp_path / "api.pdf").read_bytes() == exports["window.pdf"]
    tiled = api.save_pdf(page, tmp_path / "api-tiled.pdf", tile="a3", overlap_mm=12)
    assert tiled.read_bytes() == exports["window-tiled.pdf"]
    assert api.save_png(page, tmp_path / "api.png", dpi=150).read_bytes() == exports["window.png"]
    # A palette's title is its file's name: the same name, in another folder.
    (tmp_path / "api").mkdir()
    (written,) = api.save_palette(page, tmp_path / "api" / "window.gpl")
    assert written.read_bytes() == exports["window.gpl"]


# -- Without Qt --------------------------------------------------------------------------------------------------------
def _run(script: str, tmp_path: Path, env=None) -> subprocess.CompletedProcess:
    path = tmp_path / "script.py"
    path.write_text(textwrap.dedent(script), encoding="utf-8")
    environment = {**os.environ, **(env or {})}
    environment = {k: v for k, v in environment.items() if v is not None}
    return subprocess.run([sys.executable, str(path), str(tmp_path)], capture_output=True, text=True, timeout=600,
                          env=environment)


def test_the_api_needs_no_qt_but_for_a_png(tmp_path, picture_path):
    done = _run("""
        import sys
        sys.modules["PySide6"] = None  # not importable
        from pathlib import Path
        from tessellatum import api
        folder = Path(sys.argv[1])
        page = api.make_page(api.open_picture(folder / "blocks.png"), api.settings("Beginner"))
        api.save_pdf(page, folder / "page.pdf")
        api.save_palette(page, folder / "page.gpl")
        try:
            api.save_png(page, folder / "page.png", dpi=100)
        except api.WriteError as error:
            print(error.code)
        print(sorted(n for n, m in sys.modules.items() if n.startswith("PySide6") and m is not None))
    """, tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:2] == ["no-qt", "[]"]
    assert (tmp_path / "page.pdf").exists() and (tmp_path / "page.gpl").exists()
    assert not (tmp_path / "page.png").exists()


def test_a_png_drawn_off_screen_is_the_one_drawn_on_the_screen(tmp_path, picture_path):
    native = {"win32": "windows", "darwin": "cocoa"}.get(sys.platform)
    if native is None and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        pytest.skip("no display to draw on")
    script = """
        import sys
        from pathlib import Path
        from PySide6.QtGui import QGuiApplication
        from tessellatum import api
        folder = Path(sys.argv[1])
        app = QGuiApplication([])
        print(app.platformName())
        page = api.make_page(api.open_picture(folder / "blocks.png"), api.settings("Beginner"))
        api.save_png(page, folder / (app.platformName() + ".png"), dpi=200)
    """
    shown = _run(script, tmp_path, {"QT_QPA_PLATFORM": native})
    hidden = _run(script, tmp_path, {"QT_QPA_PLATFORM": "offscreen"})
    assert shown.returncode == 0 and hidden.returncode == 0, shown.stderr + hidden.stderr
    platform = shown.stdout.split()[0]
    assert platform != "offscreen" and hidden.stdout.split()[0] == "offscreen"
    assert (tmp_path / f"{platform}.png").read_bytes() == (tmp_path / "offscreen.png").read_bytes()


def test_download_models_fetches_what_isn_t_here_and_says_why_it_can_t(monkeypatch, tmp_path):
    from tessellatum.core import models

    here = tmp_path / "here.onnx"
    monkeypatch.setattr(models, "locate", lambda key: here)
    assert api.download_models() == [here]
    monkeypatch.setattr(models, "locate", lambda key: None)
    told = []

    def download(key, progress=None, should_cancel=None):
        progress(10, 10)
        return tmp_path / f"{key}.onnx"

    monkeypatch.setattr(models, "download", download)
    assert api.download_models(lambda key, done, total: told.append((key, done, total))) == [
        tmp_path / "subject-cutout.onnx"]
    assert told == [("subject-cutout", 10, 10)]

    def failing(key, progress=None, should_cancel=None):
        raise models.DownloadError(models.DISK, "The model couldn't be saved (No space left): is the disk full?")

    monkeypatch.setattr(models, "download", failing)
    with pytest.raises(api.WriteError) as caught:
        api.download_models()
    assert caught.value.code == "download-failed" and "disk full" in str(caught.value)
