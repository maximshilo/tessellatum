"""The Frame Picture dialog: the picture cropped, turned, mirrored and straightened before its page is made (see
``core.framing``).

The whole picture is shown as it is framed so far: turned, mirrored and straightened, with the crop drawn over it,
the rest dimmed, a thirds grid inside. The crop's corners and edges are dragged to size it, its inside to move it; the
arrow keys move it a step (with Shift, they move its right and bottom edges). Its shape is free, the picture's own, or
the paper's, either way round. The straightening is set on its slider, or by drawing a line along something that
should be level (or upright) with Draw Level Line. Turning and mirroring take the crop with them, so it stays on the
same part of the picture. Crop to Subject sets the crop about the picture's subject (``framing.subject_crop``), for the
painter to adjust. Reset goes back to the picture as its camera held it.

The dialog works on a small copy of the picture; the framing it gives is made for the picture's own size, and its
crop, a share of the picture, is the same on both.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from tessellatum.core import subject
from tessellatum.core.framing import FULL, IDENTITY, MAX_ANGLE, Framing, subject_crop
from tessellatum.gui import accessibility, theme
from tessellatum.gui.i18n import translate
from tessellatum.gui.theme import icons
from tessellatum.gui.theme.tokens import COLORS, LIGHT

PREVIEW_EDGE = 1200  # px, the long edge of the copy the dialog shows
MIN_CROP = 0.02  # the crop's least width and height, as shares of the picture
KEY_STEP = 0.01  # how far an arrow key moves the crop, as a share of the picture (ten times with Ctrl)
HANDLE_PX = 6  # half a handle's side, on screen
GRAB_PX = 10  # how near a corner or an edge a press grabs it, on screen
ANGLE_STEPS = 10  # the slider's steps per degree

FREE, ORIGINAL, PAPER = "free", "original", "paper"


def _crop_turned(crop, clockwise: bool):
    """``crop`` (left, top, right, bottom shares) on the picture turned a quarter turn."""
    left, top, right, bottom = crop
    if clockwise:
        return 1 - bottom, left, 1 - top, right
    return top, 1 - right, bottom, 1 - left


def _crop_mirrored(crop):
    left, top, right, bottom = crop
    return 1 - right, top, 1 - left, bottom


def level_angle(start: QPointF, end: QPointF, current: float) -> float | None:
    """The straightening that makes the line from ``start`` to ``end`` (on the picture as straightened by
    ``current`` degrees) level, or upright if it is nearer upright; None for a line too short to tell."""
    dx, dy = end.x() - start.x(), end.y() - start.y()
    if math.hypot(dx, dy) < 4:
        return None
    slope = math.degrees(math.atan2(dy, dx))  # the y axis points down: a line falling to the right is positive
    while slope > 90:
        slope -= 180
    while slope <= -90:
        slope += 180
    if slope > 45:
        slope -= 90  # nearer upright: made upright
    elif slope < -45:
        slope += 90
    # A line falling to the right is level once the picture turns counterclockwise by its slope.
    return max(-MAX_ANGLE, min(MAX_ANGLE, current + slope))


class FrameCanvas(QWidget):
    """The picture as framed so far, the crop over it: dragged, or moved with the arrow keys."""

    crop_changed = Signal(object)  # (left, top, right, bottom), shares of the picture shown
    line_drawn = Signal(object, object)  # with Draw Level Line on: the line's ends, in the picture's pixels

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._image = QImage()
        self._crop = FULL
        self._aspect: float | None = None  # the crop's width over its height, in the picture's pixels; None: free
        self._drag: tuple | None = None  # (what is dragged, where the press was, the crop then)
        self._line_tool = False
        self._line: tuple[QPointF, QPointF] | None = None

    # -- What it shows ---------------------------------------------------------------------------------------------
    def set_image(self, image: QImage) -> None:
        self._image = image
        self.update()

    def image_size(self) -> tuple[int, int]:
        return self._image.width(), self._image.height()

    def crop(self) -> tuple[float, float, float, float]:
        return self._crop

    def set_crop(self, crop) -> None:
        crop = tuple(float(v) for v in crop)
        if crop != self._crop:
            self._crop = crop
            self.update()
            self.crop_changed.emit(crop)

    def set_aspect(self, aspect: float | None) -> None:
        """Keep the crop's shape at ``aspect`` (its width over its height, in pixels), or free; the crop is made
        that shape about its middle, as large as fits."""
        self._aspect = aspect
        if aspect is not None:
            self.set_crop(self._shaped(self._crop))

    def set_line_tool(self, on: bool) -> None:
        self._line_tool = on
        self._line = None
        self.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        self.update()

    def line_tool(self) -> bool:
        return self._line_tool

    def sizeHint(self) -> QSize:
        return QSize(720, 520)

    # -- Geometry ---------------------------------------------------------------------------------------------------
    def _picture_rect(self) -> QRectF:
        """Where the picture is drawn: as large as fits, in the middle."""
        w, h = self.image_size()
        if w <= 0 or h <= 0:
            return QRectF()
        margin = HANDLE_PX + 4
        box_w, box_h = max(1, self.width() - 2 * margin), max(1, self.height() - 2 * margin)
        scale = min(box_w / w, box_h / h)
        dw, dh = w * scale, h * scale
        return QRectF((self.width() - dw) / 2, (self.height() - dh) / 2, dw, dh)

    def _crop_rect(self) -> QRectF:
        r = self._picture_rect()
        left, top, right, bottom = self._crop
        return QRectF(r.left() + left * r.width(), r.top() + top * r.height(),
                      (right - left) * r.width(), (bottom - top) * r.height())

    def _share(self, point: QPointF) -> tuple[float, float]:
        r = self._picture_rect()
        return ((point.x() - r.left()) / max(r.width(), 1e-9), (point.y() - r.top()) / max(r.height(), 1e-9))

    def _pixel(self, point: QPointF) -> QPointF:
        x, y = self._share(point)
        w, h = self.image_size()
        return QPointF(x * w, y * h)

    def _grabbed(self, point: QPointF) -> str:
        """What a press at ``point`` grabs: a corner ("lt", "rb", ...), an edge ("l", "t", "r", "b"), the inside
        ("move") or nothing ("")."""
        rect = self._crop_rect()
        near_l, near_r = abs(point.x() - rect.left()) <= GRAB_PX, abs(point.x() - rect.right()) <= GRAB_PX
        near_t, near_b = abs(point.y() - rect.top()) <= GRAB_PX, abs(point.y() - rect.bottom()) <= GRAB_PX
        within_x = rect.left() - GRAB_PX <= point.x() <= rect.right() + GRAB_PX
        within_y = rect.top() - GRAB_PX <= point.y() <= rect.bottom() + GRAB_PX
        horizontal = "l" if near_l else "r" if near_r else ""
        vertical = "t" if near_t else "b" if near_b else ""
        if horizontal and vertical:
            return horizontal + vertical
        if horizontal and within_y:
            return horizontal
        if vertical and within_x:
            return vertical
        return "move" if rect.contains(point) else ""

    # -- The crop's rules -------------------------------------------------------------------------------------------
    def _shaped(self, crop, keep: str = "") -> tuple:
        """``crop`` made the shape asked for, if any, about its middle and as large as fits on the picture; ``keep``,
        "w" or "h", is the side a drag set, which the other follows (else the shorter of the two gives way)."""
        left, top, right, bottom = crop
        left, right = sorted((left, right))
        top, bottom = sorted((top, bottom))
        if self._aspect is not None:
            w, h = self.image_size()
            width, height = (right - left) * w, (bottom - top) * h
            if keep == "w" or (not keep and width / max(height, 1e-9) < self._aspect):
                height = width / self._aspect
            else:
                width = height * self._aspect
            cx, cy = (left + right) / 2, (top + bottom) / 2
            share_w, share_h = width / w, height / h
            fit = min(1.0, 1.0 / max(share_w, 1e-9), 1.0 / max(share_h, 1e-9))  # never larger than the picture
            share_w, share_h = share_w * fit, share_h * fit
            cx = min(max(cx, share_w / 2), 1 - share_w / 2)
            cy = min(max(cy, share_h / 2), 1 - share_h / 2)
            left, right, top, bottom = cx - share_w / 2, cx + share_w / 2, cy - share_h / 2, cy + share_h / 2
        left, top = max(0.0, left), max(0.0, top)
        right, bottom = min(1.0, max(right, left + MIN_CROP)), min(1.0, max(bottom, top + MIN_CROP))
        left, top = min(left, right - MIN_CROP), min(top, bottom - MIN_CROP)
        return left, top, right, bottom

    def _dragged(self, grabbed: str, start, now, crop) -> tuple:
        dx, dy = now[0] - start[0], now[1] - start[1]
        left, top, right, bottom = crop
        if grabbed == "move":
            width, height = right - left, bottom - top
            left = min(max(0.0, left + dx), 1.0 - width)
            top = min(max(0.0, top + dy), 1.0 - height)
            return left, top, left + width, top + height
        if "l" in grabbed:
            left = min(max(0.0, left + dx), right - MIN_CROP)
        if "r" in grabbed:
            right = max(min(1.0, right + dx), left + MIN_CROP)
        if "t" in grabbed:
            top = min(max(0.0, top + dy), bottom - MIN_CROP)
        if "b" in grabbed:
            bottom = max(min(1.0, bottom + dy), top + MIN_CROP)
        if self._aspect is None:
            return left, top, right, bottom
        # Shaped from the corner or edge across from the one dragged, which stays where it was.
        ax = crop[2] if "l" in grabbed else crop[0]
        ay = crop[3] if "t" in grabbed else crop[1]
        keep = "w" if grabbed in ("l", "r") else "h" if grabbed in ("t", "b") else ""
        shaped = self._shaped((left, top, right, bottom), keep)
        width, height = shaped[2] - shaped[0], shaped[3] - shaped[1]
        new_left = ax - width if "l" in grabbed else ax
        new_top = ay - height if "t" in grabbed else ay
        if grabbed in ("t", "b"):
            new_left = (crop[0] + crop[2]) / 2 - width / 2
        if grabbed in ("l", "r"):
            new_top = (crop[1] + crop[3]) / 2 - height / 2
        new_left = min(max(0.0, new_left), 1.0 - width)
        new_top = min(max(0.0, new_top), 1.0 - height)
        return new_left, new_top, new_left + width, new_top + height

    # -- Painting ---------------------------------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.Antialiasing)
        picture = self._picture_rect()
        if self._image.isNull() or picture.isEmpty():
            return
        painter.drawImage(picture, self._image)
        crop = self._crop_rect()
        outside = QPainterPath()
        outside.addRect(picture)
        inside = QPainterPath()
        inside.addRect(crop)
        painter.fillPath(outside.subtracted(inside), QColor(0, 0, 0, 140))
        thin = QPen(QColor(255, 255, 255, 150), 1)
        painter.setPen(thin)
        for i in (1, 2):
            x = crop.left() + crop.width() * i / 3
            y = crop.top() + crop.height() * i / 3
            painter.drawLine(QPointF(x, crop.top()), QPointF(x, crop.bottom()))
            painter.drawLine(QPointF(crop.left(), y), QPointF(crop.right(), y))
        for color, width in ((QColor(0, 0, 0, 160), 3), (QColor(255, 255, 255), 1.5)):
            painter.setPen(QPen(color, width))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(crop)
        painter.setPen(QPen(QColor(0, 0, 0, 160), 1))
        painter.setBrush(QColor(255, 255, 255))
        for x in (crop.left(), crop.center().x(), crop.right()):
            for y in (crop.top(), crop.center().y(), crop.bottom()):
                if x == crop.center().x() and y == crop.center().y():
                    continue
                painter.drawRect(QRectF(x - HANDLE_PX, y - HANDLE_PX, 2 * HANDLE_PX, 2 * HANDLE_PX))
        if self._line is not None:
            for color, width in ((QColor(0, 0, 0, 180), 4), (self.palette().highlight().color(), 2)):
                painter.setPen(QPen(color, width))
                painter.drawLine(*self._line)
        if self.hasFocus():
            painter.setPen(QPen(self.palette().highlight().color(), 2, Qt.DotLine))
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(QRectF(self.rect()).adjusted(1, 1, -1, -1))

    # -- Mouse and keys ---------------------------------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        point = event.position()
        if self._line_tool:
            self._line = (point, point)
            self.update()
            return
        grabbed = self._grabbed(point)
        if grabbed:
            self._drag = (grabbed, self._share(point), self._crop)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        point = event.position()
        if self._line_tool:
            if self._line is not None:
                self._line = (self._line[0], point)
                self.update()
            return
        if self._drag is None:
            self.setCursor(_CURSORS.get(self._grabbed(point), Qt.ArrowCursor))
            return
        grabbed, start, crop = self._drag
        self.set_crop(self._dragged(grabbed, start, self._share(point), crop))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._line_tool and self._line is not None:
            start, end = self._line
            self._line = None
            self.update()
            self.line_drawn.emit(self._pixel(start), self._pixel(end))
            return
        self._drag = None

    def keyPressEvent(self, event: QKeyEvent) -> None:
        steps = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}
        if event.key() not in steps:
            return super().keyPressEvent(event)
        sx, sy = steps[event.key()]
        step = KEY_STEP * (10 if event.modifiers() & Qt.ControlModifier else 1)
        grabbed = "rb" if event.modifiers() & Qt.ShiftModifier else "move"
        self.set_crop(self._dragged(grabbed, (0.0, 0.0), (sx * step, sy * step), self._crop))


_CURSORS = {
    "move": Qt.SizeAllCursor, "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor, "t": Qt.SizeVerCursor,
    "b": Qt.SizeVerCursor, "lt": Qt.SizeFDiagCursor, "rb": Qt.SizeFDiagCursor, "rt": Qt.SizeBDiagCursor,
    "lb": Qt.SizeBDiagCursor,
}


class FrameDialog(QDialog):
    """Frame Picture: ``image`` (BGR, the picture as read), framed by ``framing`` to start with; ``upright`` is the
    framing Reset goes back to (its camera's turn, or none); ``paper_mm`` the paper's printable (width, height) in
    portrait, for The paper's shape. ``framing()`` gives what the painter chose."""

    def __init__(self, image: np.ndarray, framing: Framing, upright: Framing = IDENTITY,
                 paper_mm: tuple[float, float] = (190.0, 277.0), parent=None):
        super().__init__(parent)
        self.setWindowTitle(translate("frame_dialog", "Frame Picture"))
        height, width = image.shape[:2]
        self._size = (width, height)
        scale = min(1.0, PREVIEW_EDGE / max(width, height))
        small = image if scale == 1.0 else cv2.resize(
            image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        self._small = np.ascontiguousarray(small)
        self._upright = upright
        self._paper_mm = paper_mm
        self._mirrored, self._turns, self._angle = framing.mirrored, framing.quarter_turns, framing.angle

        self.canvas = FrameCanvas()
        self.canvas.setAccessibleName(translate("frame_dialog", "Picture and crop"))
        self.canvas.setAccessibleDescription(translate(
            "frame_dialog", "Drag the crop's corners or edges to size it, or its inside to move it; the arrow keys "
                            "move it, and with Shift move its right and bottom edges"))
        manager = theme.current()
        colors = manager.colors() if manager is not None else COLORS[LIGHT]
        self.turn_left_button = QPushButton(icons.icon("rotate_left", colors), translate("frame_dialog", "Turn &Left"))
        self.turn_right_button = QPushButton(icons.icon("rotate_right", colors),
                                             translate("frame_dialog", "Turn &Right"))
        self.mirror_button = QPushButton(icons.icon("mirror", colors), translate("frame_dialog", "&Mirror"))
        self.turn_left_button.setToolTip(translate("frame_dialog", "Turn the picture a quarter turn counterclockwise"))
        self.turn_right_button.setToolTip(translate("frame_dialog", "Turn the picture a quarter turn clockwise"))
        self.mirror_button.setToolTip(translate("frame_dialog", "Flip the picture left to right"))
        self.shape_combo = QComboBox()
        for key, text in ((FREE, translate("frame_dialog", "Free")),
                          (ORIGINAL, translate("frame_dialog", "The picture's own")),
                          (PAPER, translate("frame_dialog", "The paper's"))):
            self.shape_combo.addItem(text, key)
        self.shape_combo.setToolTip(translate("frame_dialog", "The crop's shape: any, the picture's own, or the "
                                                              "paper's, so the page fills the sheet"))
        self.angle_slider = QSlider(Qt.Horizontal)
        self.angle_slider.setRange(-round(MAX_ANGLE * ANGLE_STEPS), round(MAX_ANGLE * ANGLE_STEPS))
        self.angle_slider.setAccessibleName(translate("frame_dialog", "Straighten"))
        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(-MAX_ANGLE, MAX_ANGLE)
        self.angle_spin.setDecimals(1)
        self.angle_spin.setSingleStep(0.1)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setAccessibleName(translate("frame_dialog", "Straighten, in degrees"))
        self.angle_spin.setToolTip(translate("frame_dialog", "Turn the picture a few degrees, counterclockwise for "
                                                             "more: its corners are cut so none is left blank"))
        self.angle_slider.setToolTip(self.angle_spin.toolTip())
        self.level_button = QPushButton(translate("frame_dialog", "&Draw Level Line"))
        self.level_button.setCheckable(True)
        self.level_button.setToolTip(translate("frame_dialog", "Draw a line along something that should be level, "
                                                               "or upright, and the picture is straightened to it"))
        self.subject_button = QPushButton(translate("frame_dialog", "Crop to &Subject"))
        self.subject_button.setToolTip(self._subject_tip())
        self.reset_button = QPushButton(translate("frame_dialog", "Rese&t"))
        self.reset_button.setToolTip(translate("frame_dialog", "The whole picture, as its camera held it"))
        self.size_label = QLabel()
        self.size_label.setProperty("role", "secondary")
        self.subject_note = QLabel()  # why Crop to Subject left the crop as it was
        self.subject_note.setProperty("role", "secondary")
        self.subject_note.setWordWrap(True)
        self.subject_note.hide()
        self._subjects: dict[tuple, np.ndarray] = {}  # the subject's pixels on the picture as framed, by its framing

        self._lay_out()
        self._connect()

        self._show_picture()
        self.canvas.set_crop(framing.crop)
        self._show_angle()
        self._show_size()
        accessibility.name_parts(self)
        self.canvas.setFocus()

    def _lay_out(self) -> None:
        """The canvas over the turns, the crop's shape, Straighten and the size."""
        turns = QHBoxLayout()
        for button in (self.turn_left_button, self.turn_right_button, self.mirror_button, self.subject_button):
            turns.addWidget(button)
        turns.addStretch(1)
        turns.addWidget(self.reset_button)
        angle = QHBoxLayout()
        angle.addWidget(self.angle_slider, 1)
        angle.addWidget(self.angle_spin)
        angle.addWidget(self.level_button)
        form = QFormLayout()
        form.addRow(translate("frame_dialog", "Crop shape:"), self.shape_combo)
        form.addRow(translate("frame_dialog", "Straighten:"), angle)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(turns)
        layout.addLayout(form)
        layout.addWidget(self.size_label)
        layout.addWidget(self.subject_note)
        layout.addWidget(self.buttons)

    def _connect(self) -> None:
        """Each control's signal to what it changes."""
        self.turn_left_button.clicked.connect(lambda: self.turn(clockwise=False))
        self.turn_right_button.clicked.connect(lambda: self.turn(clockwise=True))
        self.mirror_button.clicked.connect(self.mirror)
        self.subject_button.clicked.connect(self.crop_to_subject)
        self.reset_button.clicked.connect(self.reset)
        self.shape_combo.currentIndexChanged.connect(lambda _i: self._apply_shape())
        self.angle_slider.valueChanged.connect(lambda v: self.set_angle(v / ANGLE_STEPS))
        self.angle_spin.valueChanged.connect(self.set_angle)
        self.level_button.toggled.connect(self.canvas.set_line_tool)
        self.canvas.line_drawn.connect(self._level_to)
        self.canvas.crop_changed.connect(lambda _crop: self._show_size())
        self.canvas.crop_changed.connect(lambda _crop: self.subject_note.hide())
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

    # -- Choices ----------------------------------------------------------------------------------------------------
    def turn(self, clockwise: bool) -> None:
        """A quarter turn, the crop on the same part of the picture."""
        self._turns = (self._turns + (1 if clockwise else 3)) % 4
        crop = _crop_turned(self.canvas.crop(), clockwise)
        self._show_picture()
        self.canvas.set_crop(crop)
        self._apply_shape()

    def mirror(self) -> None:
        """Flipped left to right, as seen now: the turns and the straightening go the other way, as they must for the
        picture to look flipped (see ``core.framing``'s order of steps), the crop with it."""
        self._mirrored = not self._mirrored
        self._turns = (-self._turns) % 4
        self._angle = -self._angle
        crop = _crop_mirrored(self.canvas.crop())
        self._show_picture()
        self._show_angle()
        self.canvas.set_crop(crop)

    def set_angle(self, degrees: float) -> None:
        degrees = max(-MAX_ANGLE, min(MAX_ANGLE, round(float(degrees), 1)))
        if degrees == self._angle:
            return
        self._angle = degrees
        self._show_angle()
        self._show_picture()
        self._apply_shape()
        self._show_size()

    def crop_to_subject(self) -> bool:
        """The crop about the picture's subject as framed now, with a little room, in the crop's shape if it has one;
        the painter adjusts it after. False, the crop left as it was and a note saying why, if no subject stands out."""
        key = (self._mirrored, self._turns, self._angle)
        if key not in self._subjects:
            h, w = self._small.shape[:2]
            shown = Framing(size=(w, h), mirrored=self._mirrored, quarter_turns=self._turns, angle=self._angle)
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._subjects[key] = subject.subject_pixels(np.ascontiguousarray(shown.apply(self._small)))[0]
            finally:
                QApplication.restoreOverrideCursor()
        found = self._subjects[key]
        crop = subject_crop(found, self._subject_aspect(found))
        if crop is None:
            self.subject_note.setText(translate("frame_dialog", "No subject stands out in this picture to crop to."))
            self.subject_note.show()
            return False
        self.canvas.set_crop(crop)
        self.subject_note.hide()
        return True

    def _subject_aspect(self, found: np.ndarray) -> float | None:
        """The crop's shape for Crop to Subject: none if it's free; the picture's own; or the paper's, turned the way
        the subject's box is."""
        key = self.shape_combo.currentData()
        h, w = found.shape
        if key == ORIGINAL:
            return w / h
        if key == PAPER:
            ys, xs = np.nonzero(found)
            short, long = sorted(self._paper_mm)
            wide = len(xs) and (xs.max() - xs.min()) >= (ys.max() - ys.min())
            return long / short if wide else short / long
        return None

    @staticmethod
    def _subject_tip() -> str:
        tip = translate("frame_dialog", "Crop to the picture's subject, with a little room about it, then adjust the "
                                        "crop as you like")
        if not subject.cutout_available():
            tip += " " + translate("frame_dialog", "(The subject cut-out model, which Background: Leave blank "
                                                    "downloads, finds the whole subject more often.)")
        return tip

    def reset(self) -> None:
        """The whole picture, as its camera held it."""
        self._mirrored, self._turns, self._angle = self._upright.mirrored, self._upright.quarter_turns, 0.0
        self.shape_combo.setCurrentIndex(0)
        self._show_picture()
        self._show_angle()
        self.canvas.set_crop(FULL)
        self._show_size()

    def _level_to(self, start: QPointF, end: QPointF) -> None:
        self.level_button.setChecked(False)
        angle = level_angle(start, end, self._angle)
        if angle is not None:
            self.set_angle(angle)

    def _apply_shape(self) -> None:
        key = self.shape_combo.currentData()
        w, h = self.canvas.image_size()
        if key == ORIGINAL and h:
            self.canvas.set_aspect(w / h)
        elif key == PAPER:
            short, long = sorted(self._paper_mm)
            left, top, right, bottom = self.canvas.crop()
            wide = (right - left) * w >= (bottom - top) * h  # the paper turned the way the crop is
            self.canvas.set_aspect(long / short if wide else short / long)
        else:
            self.canvas.set_aspect(None)
        self._show_size()

    # -- Shown ------------------------------------------------------------------------------------------------------
    def _show_picture(self) -> None:
        h, w = self._small.shape[:2]
        shown = Framing(size=(w, h), mirrored=self._mirrored, quarter_turns=self._turns, angle=self._angle)
        rgb = np.ascontiguousarray(shown.apply(self._small)[:, :, ::-1])
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
        self.canvas.set_image(image)

    def _show_angle(self) -> None:
        for widget, value in ((self.angle_slider, round(self._angle * ANGLE_STEPS)), (self.angle_spin, self._angle)):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

    def _show_size(self) -> None:
        w, h = self.framing().framed_size() if not self.framing().is_identity else self._size
        self.size_label.setText(translate("frame_dialog", "The page is made of {w} × {h} pixels of the picture.")
                                .format(w=w, h=h))

    # -- The result -------------------------------------------------------------------------------------------------
    def framing(self) -> Framing:
        """The framing chosen, made for the picture's own size."""
        return Framing(size=self._size, mirrored=self._mirrored, quarter_turns=self._turns, angle=self._angle,
                       crop=self.canvas.crop())
