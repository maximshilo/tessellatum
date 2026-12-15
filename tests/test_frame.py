"""Frame Picture in the window: the dialog's crop, turns, mirror and straightening; the page made of the picture framed;
a phone photo turned as its camera held it; the region tools and the detail brush keeping the painter's work on the
picture whatever the framing; undo and projects."""

import io
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QToolButton  # noqa: E402

from tessellatum.app import project as projects  # noqa: E402
from tessellatum.core import framing as framings  # noqa: E402
from tessellatum.core import pipeline  # noqa: E402
from tessellatum.core.edits import MERGE, OUTSIDE_FRAME, RECOLOR, RegionEdit, anchor  # noqa: E402
from tessellatum.core.framing import IDENTITY, Framing  # noqa: E402
from tessellatum.core.strokes import MORE  # noqa: E402
from tessellatum.gui import frame_dialog, main_window  # noqa: E402
from tessellatum.gui.frame_dialog import FREE, ORIGINAL, PAPER, FrameDialog, level_angle  # noqa: E402
from tessellatum.gui.main_window import MainWindow  # noqa: E402
from tessellatum.gui.region_edits import reason_text  # noqa: E402

_app = QApplication.instance() or QApplication([])

COLORS = [(230, 60, 50), (40, 90, 200), (250, 220, 60), (30, 160, 70), (240, 240, 240), (90, 40, 120)]
W, H = 180, 120


def _blocks(size=(W, H)) -> np.ndarray:
    """Six flat blocks of color, two rows of three (RGB)."""
    picture = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    for index, color in enumerate(COLORS):
        x, y = (index % 3) * size[0] // 3, (index // 3) * size[1] // 2
        picture[y: y + size[1] // 2, x: x + size[0] // 3] = color
    return picture


def _settle(window):
    deadline = time.monotonic() + 120
    _app.processEvents()
    while not window.jobs.is_idle():
        _app.processEvents()
        assert time.monotonic() < deadline
        time.sleep(0.003)
    _app.processEvents()


@pytest.fixture
def window(monkeypatch, tmp_path):
    monkeypatch.setattr(main_window, "_warm_up_pipeline", lambda: None)
    window = MainWindow()
    window.resize(1400, 860)
    window.show()
    _app.processEvents()
    path = tmp_path / "blocks.png"
    Image.fromarray(_blocks()).save(path)
    window.files.open_path(path)
    window.pages.generate_preview()
    _settle(window)
    yield window
    window.close()
    window.deleteLater()
    _app.processEvents()
    pipeline.clear_cache()


# -- The dialog ------------------------------------------------------------------------------------------------------
@pytest.fixture
def dialog():
    image = np.ascontiguousarray(_blocks()[:, :, ::-1])
    dialog = FrameDialog(image, IDENTITY, IDENTITY, (190.0, 277.0))
    dialog.resize(800, 600)
    dialog.show()
    _app.processEvents()
    yield dialog
    dialog.close()
    dialog.deleteLater()


def test_the_dialog_starts_from_the_framing_and_gives_it_back(dialog):
    assert dialog.framing() == IDENTITY
    start = Framing(size=(W, H), mirrored=True, quarter_turns=3, angle=4.5, crop=(0.1, 0.2, 0.8, 0.9))
    again = FrameDialog(np.zeros((H, W, 3), np.uint8), start)
    assert again.framing() == start
    assert again.angle_spin.value() == 4.5 and again.angle_slider.value() == 45
    again.deleteLater()


def test_turning_takes_the_crop_with_the_picture(dialog):
    dialog.canvas.set_crop((0.0, 0.0, 0.5, 0.5))  # the top left quarter
    dialog.turn_right_button.click()
    framing = dialog.framing()
    assert framing.quarter_turns == 1 and framing.framed_size() == (H // 2, W // 2)
    assert dialog.canvas.crop() == pytest.approx((0.5, 0.0, 1.0, 0.5))  # turned clockwise: the top right
    # The same part of the picture: its top left quarter, turned.
    assert np.array_equal(framing.apply(_blocks()), np.rot90(_blocks()[: H // 2, : W // 2], -1))
    dialog.turn_left_button.click()
    assert dialog.framing() == Framing(size=(W, H), crop=(0.0, 0.0, 0.5, 0.5))


def test_mirroring_flips_what_is_seen_and_keeps_the_crop_on_it(dialog):
    dialog.turn_right_button.click()
    dialog.set_angle(3.0)
    dialog.canvas.set_crop((0.0, 0.0, 0.5, 1.0))
    dialog.mirror_button.click()
    framing = dialog.framing()
    assert framing.mirrored and framing.quarter_turns == 3 and framing.angle == -3.0
    assert framing.crop == pytest.approx((0.5, 0.0, 1.0, 1.0))  # the crop flipped with it
    # The picture seen flipped: the same pixels, mirrored (whole, as the crop's halves round to whole pixels apart).
    seen = Framing(size=(W, H), quarter_turns=1, angle=3.0).apply(_blocks())
    flipped = Framing(size=(W, H), mirrored=True, quarter_turns=3, angle=-3.0).apply(_blocks())
    assert flipped.shape == seen.shape
    assert np.abs(flipped[:, ::-1].astype(int) - seen.astype(int)).mean() < 2


def test_the_crop_s_shape_can_be_kept(dialog):
    def shape():
        left, top, right, bottom = dialog.framing().crop
        return (right - left) * W / ((bottom - top) * H)

    dialog.canvas.set_crop((0.1, 0.1, 0.9, 0.3))
    dialog.shape_combo.setCurrentIndex(dialog.shape_combo.findData(PAPER))
    assert shape() == pytest.approx(277 / 190)  # the paper turned the way the crop is
    dialog.shape_combo.setCurrentIndex(dialog.shape_combo.findData(ORIGINAL))
    assert shape() == pytest.approx(W / H)
    dialog.shape_combo.setCurrentIndex(dialog.shape_combo.findData(FREE))
    dialog.canvas.set_crop((0.1, 0.1, 0.9, 0.3))
    assert dialog.framing().crop == pytest.approx((0.1, 0.1, 0.9, 0.3))


def test_the_crop_is_dragged_and_moved_with_the_keys(dialog):
    canvas = dialog.canvas
    rect = canvas._crop_rect()
    QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, rect.topLeft().toPoint() + QPointF(1, 1).toPoint())
    QTest.mouseMove(canvas, rect.center().toPoint())
    QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, rect.center().toPoint())
    left, top, right, bottom = canvas.crop()
    assert 0.4 < left < 0.6 and 0.4 < top < 0.6 and right == 1.0 and bottom == 1.0
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_Left)
    assert canvas.crop()[0] == pytest.approx(left - frame_dialog.KEY_STEP)
    QTest.keyClick(canvas, Qt.Key_Up, Qt.ShiftModifier)  # Shift: the bottom edge
    assert canvas.crop()[3] == pytest.approx(1.0 - frame_dialog.KEY_STEP)
    # Never off the picture, never smaller than the least crop.
    canvas.set_crop((0.0, 0.0, 1.0, 1.0))
    QTest.keyClick(canvas, Qt.Key_Left)
    assert canvas.crop()[0] == 0.0


def test_a_level_line_straightens_the_picture():
    assert level_angle(QPointF(0, 0), QPointF(100, 10), 0.0) == pytest.approx(5.71, abs=0.01)  # falls right: turn ccw
    assert level_angle(QPointF(0, 0), QPointF(100, -10), 2.0) == pytest.approx(2.0 - 5.71, abs=0.01)
    assert level_angle(QPointF(0, 0), QPointF(8, 100), 0.0) == pytest.approx(-4.57, abs=0.01)  # nearly upright
    assert level_angle(QPointF(100, 10), QPointF(0, 0), 0.0) == pytest.approx(5.71, abs=0.01)  # drawn either way
    assert level_angle(QPointF(0, 0), QPointF(1, 1), 0.0) is None
    assert level_angle(QPointF(0, 0), QPointF(100, 90), 40.0) == frame_dialog.MAX_ANGLE


def test_reset_goes_back_to_the_picture_as_its_camera_held_it():
    upright = framings.from_exif(6, (W, H))
    dialog = FrameDialog(np.zeros((H, W, 3), np.uint8), Framing(size=(W, H), angle=10.0, crop=(0.2, 0.2, 0.5, 0.5)),
                         upright)
    dialog.reset_button.click()
    assert dialog.framing() == upright
    dialog.deleteLater()


# -- The window ------------------------------------------------------------------------------------------------------
def test_framing_makes_the_page_of_the_picture_framed_and_undo_takes_it_back(window):
    before = window.current_page.page.size
    window.set_framing(Framing(size=(W, H), quarter_turns=1, crop=(0.0, 0.0, 1.0, 0.5)))
    _settle(window)
    page = window.current_page
    assert page.page.size[0] > page.page.size[1] * 1.2  # the turned picture's top half: wider than tall
    assert window.controls.picture_label.text().endswith(f"{H:,} × {W // 2:,} px")
    assert window.controls.snapshot().framing.quarter_turns == 1
    window.undo()
    _settle(window)
    assert window.controls.framing() == IDENTITY
    assert window.controls.picture_label.text().endswith(f"{W:,} × {H:,} px")
    window.pages.generate_preview()
    _settle(window)
    assert window.current_page.page.size == before


def test_frame_picture_is_a_command_and_a_button(window, monkeypatch):
    shown = []

    def exec_(dialog):
        shown.append(dialog)
        dialog.turn_right_button.click()
        return QDialog.Accepted

    monkeypatch.setattr(FrameDialog, "exec", exec_)
    assert window.commands["frame_picture"].isEnabled() and window.controls.frame_button.isEnabled()
    window.controls.frame_button.click()
    assert shown and window.controls.framing().quarter_turns == 1
    monkeypatch.setattr(FrameDialog, "exec", lambda dialog: QDialog.Rejected)
    window.commands["frame_picture"].trigger()
    assert window.controls.framing().quarter_turns == 1  # cancelled: nothing changed


def test_the_tools_bar_holds_frame_the_brush_and_the_regions(window, monkeypatch):
    bar = window.tools_bar
    buttons = [window.frame_tool_button, window.brush_button, window.regions_button]
    assert [bar.widgetForAction(action) for action in bar.actions()] == buttons
    assert not set(window.canvas_bar.findChildren(QToolButton)) & set(buttons)  # the views' bar keeps the views
    assert [button.text() for button in buttons] == ["Frame", "Brush", "Regions"]
    assert all(not button.icon().isNull() for button in buttons)
    assert window.frame_tool_button.accessibleName() == "Frame Picture"
    # Frame is the command: enabled as it is, and opening its dialog.
    assert window.frame_tool_button.defaultAction() is window.commands["frame_picture"]
    monkeypatch.setattr(FrameDialog, "exec", lambda dialog: dialog.turn_right_button.click() or QDialog.Accepted)
    window.frame_tool_button.click()
    assert window.controls.framing().quarter_turns == 1
    _settle(window)
    window.regions_button.click()
    assert window.regions_button.isChecked() and window.regions_island.isVisible()
    window.regions_button.click()
    assert not window.regions_island.isVisible()
    # Kept in focus mode, with the page; gone with it, as the zoom is.
    window.commands["focus_mode"].trigger()
    assert bar.isVisible()
    window.commands["focus_mode"].trigger()
    window.files.close_document()
    _settle(window)
    assert bar.isHidden() and window.canvas_footer.isHidden()


def test_a_phone_photo_opens_turned_as_its_camera_held_it(window, tmp_path):
    stored = Image.fromarray(_blocks())
    exif = stored.getexif()
    exif[0x0112] = 6  # stored sideways: to be turned a quarter turn clockwise
    path = tmp_path / "phone.jpg"
    stored.save(path, "JPEG", exif=exif, quality=95)
    window.files.open_path(path)
    _settle(window)
    assert window.controls.framing() == framings.from_exif(6, (W, H))
    assert window.current_image_bgr.shape[:2] == (W, H)  # upright: taller than wide
    assert window.controls.picture_label.text().endswith(f"{H:,} × {W:,} px")
    # A picture without the tag opens as it is, the last one's framing gone with it.
    window.files.open_path(_png(tmp_path / "plain.png"))
    _settle(window)
    assert window.controls.framing() == IDENTITY


def _png(path):
    Image.fromarray(_blocks()).save(path)
    return path


def test_the_region_tools_keep_edits_on_the_picture_whatever_the_framing(window):
    window.set_framing(Framing(size=(W, H), quarter_turns=2))  # upside down
    _settle(window)
    # The first block, red, is at the bottom right once turned: recolor it there.
    region = window.edits.region_at_point((0.9, 0.9))
    window.select_region(region)
    window.edits.recolor_region((10, 10, 10))
    _settle(window)
    (edit,) = window.controls.edits()
    x, y = edit.points[0]
    assert x < 1 / 3 and y < 0.5  # kept on the picture: the top left block
    assert window.current_page.model.edit_outcomes[0].applied
    # Cropped to the right half of the picture as it is turned (the picture's left half): the edit stays made.
    window.set_framing(Framing(size=(W, H), quarter_turns=2, crop=(0.5, 0.0, 1.0, 1.0)))
    _settle(window)
    assert window.current_page.model.edit_outcomes[0].applied
    # Cropped to the other half: kept, not made, and said why.
    window.set_framing(Framing(size=(W, H), quarter_turns=2, crop=(0.0, 0.0, 0.5, 1.0)))
    _settle(window)
    assert window.current_page.model.edit_outcomes[0].reason == OUTSIDE_FRAME
    assert window.controls.edits() == (edit,)
    (row,) = window.edits.edit_rows()
    assert row.applied is False and row.reason == OUTSIDE_FRAME
    assert "frame" in reason_text(OUTSIDE_FRAME)


def test_the_detail_brush_paints_on_the_picture_whatever_the_framing(window):
    window.set_framing(Framing(size=(W, H), mirrored=True, crop=(0.5, 0.0, 1.0, 1.0)))
    _settle(window)
    window.brushes.stroke_painted(MORE, 0.1, [(0.25, 0.5)])
    (stroke,) = window.controls.strokes()
    assert stroke.points[0] == pytest.approx((0.375, 0.5))  # the crop's left quarter, unmirrored
    assert stroke.radius == pytest.approx(0.1 * H / W)  # the frame's long edge is the picture's height
    # On the page, where it was painted.
    (on_page,) = window.edits.page_strokes()
    assert on_page.points[0] == pytest.approx((0.25, 0.5), abs=1e-9)


def test_a_project_keeps_the_framing(window, tmp_path):
    framing = Framing(size=(W, H), angle=-6.0, crop=(0.1, 0.1, 0.9, 0.8))
    window.set_framing(framing)
    _settle(window)
    path = tmp_path / "framed.tessellatum"
    assert window.files._write_project(path)
    assert projects.read_project(path).settings.framing == framing


# -- Crop to subject -------------------------------------------------------------------------------------------------
def test_crop_to_subject_crops_about_the_subject_as_framed(dialog, monkeypatch):
    seen = []

    def found(picture):  # the subject: the picture's right third, as it is seen
        seen.append(picture.shape[:2])
        mask = np.zeros(picture.shape[:2], bool)
        mask[:, picture.shape[1] * 2 // 3:] = True
        return mask, True

    monkeypatch.setattr(frame_dialog.subject, "subject_pixels", found)
    assert dialog.subject_button.text().replace("&", "") == "Crop to Subject"
    dialog.subject_button.click()
    left, top, right, bottom = dialog.framing().crop
    assert (top, right, bottom) == pytest.approx((0.0, 1.0, 1.0)) and 0.6 < left < 2 / 3
    dialog.subject_button.click()  # the same framing: found once
    assert len(seen) == 1
    dialog.turn_right_button.click()  # turned: found again, on the picture as it is seen now
    dialog.subject_button.click()
    assert len(seen) == 2 and seen[1] == (W, H)
    assert dialog.framing().crop[0] > 0.6


def test_crop_to_subject_keeps_the_crop_s_shape(dialog, monkeypatch):
    def found(picture):
        mask = np.zeros(picture.shape[:2], bool)
        mask[30:90, 80:100] = True  # tall and narrow
        return mask, True

    monkeypatch.setattr(frame_dialog.subject, "subject_pixels", found)
    dialog.shape_combo.setCurrentIndex(dialog.shape_combo.findData(ORIGINAL))
    dialog.subject_button.click()
    left, top, right, bottom = dialog.framing().crop
    assert (right - left) * W / ((bottom - top) * H) == pytest.approx(W / H)
    assert left * W <= 79 and right * W >= 101 and top * H <= 27 and bottom * H >= 93  # the subject and its room kept


def test_crop_to_subject_says_so_when_none_stands_out(dialog, monkeypatch):
    monkeypatch.setattr(frame_dialog.subject, "subject_pixels",
                        lambda picture: (np.zeros(picture.shape[:2], bool), False))
    dialog.canvas.set_crop((0.1, 0.1, 0.5, 0.5))
    assert not dialog.crop_to_subject()
    assert dialog.framing().crop == pytest.approx((0.1, 0.1, 0.5, 0.5))
    assert dialog.subject_note.isVisibleTo(dialog) and "No subject" in dialog.subject_note.text()
    dialog.canvas.set_crop((0.2, 0.1, 0.5, 0.5))  # the painter moves on: the note goes
    assert not dialog.subject_note.isVisibleTo(dialog)


def test_crop_to_subject_s_tip_names_the_cut_out_where_it_isn_t_here(monkeypatch):
    monkeypatch.setattr(frame_dialog.subject, "cutout_available", lambda: False)
    assert "cut-out model" in FrameDialog._subject_tip()
    monkeypatch.setattr(frame_dialog.subject, "cutout_available", lambda: True)
    assert "cut-out" not in FrameDialog._subject_tip()
