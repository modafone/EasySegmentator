"""2D view: image, mask overlay and interactive point / bounding box prompts."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .export import overlay_rgba
from .imaging import BoxPrompt, ImageItem, PointPrompt, color_for
from .ops import MIN_BOX, box_numbers

MODE_AUTO, MODE_POINT, MODE_BOX, MODE_TEXT = "auto", "point", "box", "text"
HIT_TOLERANCE = 7.0  # [view pixel] distance within which an edge / corner / point is grabbed
POINT_RADIUS = 6.0


def _to_pixmap(array: np.ndarray, fmt: QtGui.QImage.Format) -> QtGui.QPixmap:
    array = np.ascontiguousarray(array)
    h, w, c = array.shape
    image = QtGui.QImage(array.data, w, h, c * w, fmt)
    return QtGui.QPixmap.fromImage(image.copy())  # copy: the numpy buffer may go away


class Canvas(QtWidgets.QGraphicsView):
    promptsChanged = QtCore.Signal()
    hovered = QtCore.Signal(object)  # (x, y) image pixel or None
    navigate = QtCore.Signal(int)  # -1 = previous image, +1 = next image (Ctrl + wheel)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self._image_item = self._scene.addPixmap(QtGui.QPixmap())
        self._overlay_item = self._scene.addPixmap(QtGui.QPixmap())
        self._overlay_item.setZValue(1)
        self.setBackgroundBrush(QtGui.QColor(32, 32, 32))
        self.setTransformationAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.item: ImageItem | None = None
        self.mode = MODE_BOX
        self.selected_box = -1
        self.current_object = 1
        self.overlay_alpha = 0.45
        self.show_masks = True
        self._drag: dict | None = None
        self._pan: QtCore.QPoint | None = None
        self._auto_fit = True

    # ------------------------------------------------------------------ content
    def set_item(self, item: ImageItem | None) -> None:
        """Show ``item``. Zoom / pan are kept when the new image has the same size (e.g. next slice)."""
        old = self.item
        self.item = item
        self.selected_box = -1
        self._drag = None
        self.refresh_image()
        self.refresh_overlay()
        if item is None:
            self._scene.setSceneRect(QtCore.QRectF())
            return
        self._scene.setSceneRect(0, 0, item.width, item.height)
        if old is None or (old.width, old.height) != (item.width, item.height):
            self.fit()
        self._update_cursor(None)

    def refresh_image(self) -> None:
        if self.item is None:
            self._image_item.setPixmap(QtGui.QPixmap())
        else:
            self._image_item.setPixmap(_to_pixmap(self.item.display_rgb(), QtGui.QImage.Format.Format_RGB888))

    def refresh_overlay(self) -> None:
        if self.item is None or not self.item.masks or not self.show_masks:
            self._overlay_item.setPixmap(QtGui.QPixmap())
        else:
            rgba = overlay_rgba(self.item, self.overlay_alpha)
            self._overlay_item.setPixmap(_to_pixmap(rgba, QtGui.QImage.Format.Format_RGBA8888))
        self.viewport().update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._drag = None
        if mode != MODE_BOX:
            self.selected_box = -1
        self._update_cursor(None)
        self.viewport().update()

    def fit(self) -> None:
        self._auto_fit = True
        if self.item is not None:
            self.resetTransform()
            self.fitInView(QtCore.QRectF(0, 0, self.item.width, self.item.height), Qt.AspectRatioMode.KeepAspectRatio)
            self._update_smoothing()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit()

    def _scale(self) -> float:
        return max(self.transform().m11(), 1e-9)

    def _update_smoothing(self) -> None:
        # nearest neighbour when magnified (exact pixels), smooth when the image is shrunk
        self.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, self._scale() < 1.0)

    # ------------------------------------------------------------- prompt edits
    def delete_selected_box(self) -> bool:
        if self.item is None or not (0 <= self.selected_box < len(self.item.boxes)):
            return False
        del self.item.boxes[self.selected_box]
        self.selected_box = -1
        self._changed()
        return True

    def _changed(self) -> None:
        self.viewport().update()
        self.promptsChanged.emit()

    def prompts_replaced(self) -> None:
        """The prompts of the displayed image were replaced from outside (e.g. by the 3D segmentation)."""
        self._drag = None  # a running drag refers to a box that may be gone
        self.selected_box = -1
        self.viewport().update()

    def _clamp(self, pos: QtCore.QPointF) -> tuple[float, float]:
        return (min(max(pos.x(), 0.0), float(self.item.width)), min(max(pos.y(), 0.0), float(self.item.height)))

    def _inside(self, pos: QtCore.QPointF) -> bool:
        return self.item is not None and 0 <= pos.x() < self.item.width and 0 <= pos.y() < self.item.height

    # ----------------------------------------------------------------- hit test
    def hit_box_handle(self, pos: QtCore.QPointF):
        """``(box index, 'l' | 'r' | None, 't' | 'b' | None)`` of the edge / corner at ``pos``, else None."""
        if self.item is None:
            return None
        tol = HIT_TOLERANCE / self._scale()
        order = list(range(len(self.item.boxes) - 1, -1, -1))
        if self.selected_box in order:  # the selected box has priority where boxes overlap
            order.remove(self.selected_box)
            order.insert(0, self.selected_box)
        x, y = pos.x(), pos.y()
        for i in order:
            x1, y1, x2, y2 = self.item.boxes[i].as_xyxy()
            if not (x1 - tol <= x <= x2 + tol and y1 - tol <= y <= y2 + tol):
                continue
            dl, dr, dt, db = abs(x - x1), abs(x - x2), abs(y - y1), abs(y - y2)
            hx = ("l" if dl <= dr else "r") if min(dl, dr) <= tol else None
            hy = ("t" if dt <= db else "b") if min(dt, db) <= tol else None
            if hx or hy:
                return i, hx, hy
        return None

    def box_at(self, pos: QtCore.QPointF) -> int:
        """Index of the smallest box containing ``pos`` (-1 if none)."""
        best, best_area = -1, None
        if self.item is not None:
            for i, box in enumerate(self.item.boxes):
                x1, y1, x2, y2 = box.as_xyxy()
                if x1 <= pos.x() <= x2 and y1 <= pos.y() <= y2:
                    area = (x2 - x1) * (y2 - y1)
                    if best_area is None or area <= best_area:
                        best, best_area = i, area
        return best

    def _point_at(self, pos: QtCore.QPointF) -> int:
        tol = (POINT_RADIUS + 3) / self._scale()
        for i in range(len(self.item.points) - 1, -1, -1):
            p = self.item.points[i]
            if abs(p.x - pos.x()) <= tol and abs(p.y - pos.y()) <= tol:
                return i
        return -1

    def _update_cursor(self, pos: QtCore.QPointF | None, shift: bool = False) -> None:
        shape = Qt.CursorShape.ArrowCursor
        if self.item is not None and self.mode == MODE_POINT:
            shape = Qt.CursorShape.CrossCursor
        elif self.item is not None and self.mode == MODE_BOX:
            shape = Qt.CursorShape.CrossCursor
            hit = self.hit_box_handle(pos) if pos is not None else None
            if hit is not None:
                _, hx, hy = hit
                if hx and hy:
                    same = (hx == "l") == (hy == "t")
                    shape = Qt.CursorShape.SizeFDiagCursor if same else Qt.CursorShape.SizeBDiagCursor
                else:
                    shape = Qt.CursorShape.SizeHorCursor if hx else Qt.CursorShape.SizeVerCursor
            elif shift and pos is not None and self.box_at(pos) >= 0:
                shape = Qt.CursorShape.SizeAllCursor
        elif self.item is not None:
            shape = Qt.CursorShape.OpenHandCursor
        self.viewport().setCursor(shape)

    # -------------------------------------------------------------------- mouse
    def mousePressEvent(self, event: QtGui.QMouseEvent):
        if self.item is None:
            return
        self.setFocus()
        pos = self.mapToScene(event.position().toPoint())
        button, mods = event.button(), event.modifiers()
        pan_with_left = self.mode in (MODE_AUTO, MODE_TEXT)
        if button == Qt.MouseButton.MiddleButton or (button == Qt.MouseButton.LeftButton and pan_with_left):
            self._pan = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self.mode == MODE_POINT:
            self._press_point(pos, button, mods)
        elif self.mode == MODE_BOX:
            self._press_box(pos, button, mods)

    def _press_point(self, pos, button, mods) -> None:
        if button == Qt.MouseButton.LeftButton and mods & Qt.KeyboardModifier.ControlModifier:
            i = self._point_at(pos)
            if i >= 0:
                del self.item.points[i]
                self._changed()
            return
        if button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) and self._inside(pos):
            positive = button == Qt.MouseButton.LeftButton
            self.item.points.append(PointPrompt(pos.x(), pos.y(), positive, self.current_object))
            self._changed()

    def _press_box(self, pos, button, mods) -> None:
        if button == Qt.MouseButton.RightButton:  # delete the box under the cursor
            hit = self.hit_box_handle(pos)
            i = hit[0] if hit is not None else self.box_at(pos)
            if i >= 0:
                del self.item.boxes[i]
                self.selected_box = -1
                self._changed()
            return
        if button != Qt.MouseButton.LeftButton:
            return
        hit = self.hit_box_handle(pos)
        if hit is not None:  # drag an edge or a corner of an existing box
            i, hx, hy = hit
            self.selected_box = i
            self._drag = {"kind": "resize", "index": i, "hx": hx, "hy": hy, "orig": self.item.boxes[i].copy()}
        elif mods & Qt.KeyboardModifier.ShiftModifier and self.box_at(pos) >= 0:  # move the whole box
            i = self.box_at(pos)
            self.selected_box = i
            self._drag = {"kind": "move", "index": i, "start": (pos.x(), pos.y()), "orig": self.item.boxes[i].copy()}
        else:  # draw a new box
            x, y = self._clamp(pos)
            self._drag = {"kind": "new", "box": BoxPrompt(x, y, x, y), "click": pos}
        self.viewport().update()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent):
        if self.item is None:
            return
        view_pos = event.position().toPoint()
        pos = self.mapToScene(view_pos)
        if self._pan is not None:
            delta = view_pos - self._pan
            self._pan = view_pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return
        drag = self._drag
        if drag is not None:
            x, y = self._clamp(pos)
            if drag["kind"] == "new":
                drag["box"].x2, drag["box"].y2 = x, y
            elif drag["kind"] == "resize":
                box = self.item.boxes[drag["index"]]
                if drag["hx"] == "l":
                    box.x1 = x
                elif drag["hx"] == "r":
                    box.x2 = x
                if drag["hy"] == "t":
                    box.y1 = y
                elif drag["hy"] == "b":
                    box.y2 = y
            else:  # move, keeping the size and staying inside the image
                o = drag["orig"]
                dx = min(max(pos.x() - drag["start"][0], -o.x1), self.item.width - o.x2)
                dy = min(max(pos.y() - drag["start"][1], -o.y1), self.item.height - o.y2)
                box = self.item.boxes[drag["index"]]
                box.x1, box.y1, box.x2, box.y2 = o.x1 + dx, o.y1 + dy, o.x2 + dx, o.y2 + dy
            self.viewport().update()
        else:
            self._update_cursor(pos, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        self.hovered.emit((int(pos.x()), int(pos.y())) if self._inside(pos) else None)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent):
        if self.item is None:
            return
        pos = self.mapToScene(event.position().toPoint())
        if self._pan is not None:
            self._pan = None
            self._update_cursor(pos)
            return
        drag, self._drag = self._drag, None
        if drag is None or event.button() != Qt.MouseButton.LeftButton:
            return
        if drag["kind"] == "new":
            box = drag["box"].normalized()
            if box.width >= MIN_BOX and box.height >= MIN_BOX:
                self.item.boxes.append(box)
                self.selected_box = len(self.item.boxes) - 1
                self._changed()
            else:  # a click without dragging selects the box under the cursor
                self.selected_box = self.box_at(drag["click"])
        else:
            box = self.item.boxes[drag["index"]]
            n = box.normalized()
            if n.width < MIN_BOX or n.height < MIN_BOX:
                n = drag["orig"]  # the box was collapsed: undo the edit
            box.x1, box.y1, box.x2, box.y2 = n.x1, n.y1, n.x2, n.y2
            if n != drag["orig"]:
                self._changed()
        self._update_cursor(pos)
        self.viewport().update()

    def leaveEvent(self, event):
        self.hovered.emit(None)
        super().leaveEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent):
        delta = event.angleDelta().y()
        if delta == 0 or self.item is None:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.navigate.emit(-1 if delta > 0 else 1)
            return
        factor = 1.25 ** (delta / 120.0)
        new_scale = self._scale() * factor
        if 0.02 <= new_scale <= 100.0:
            self._auto_fit = False
            self.scale(factor, factor)
            self._update_smoothing()

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        key = event.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.mode == MODE_BOX and self.delete_selected_box():
            return
        if key == Qt.Key.Key_Escape:
            drag, self._drag = self._drag, None
            if drag is not None and drag["kind"] != "new":
                o, box = drag["orig"], self.item.boxes[drag["index"]]
                box.x1, box.y1, box.x2, box.y2 = o.x1, o.y1, o.x2, o.y2
            self.viewport().update()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------ drawing
    def drawForeground(self, painter: QtGui.QPainter, rect):
        if self.item is None:
            return
        to_view = self.viewportTransform()
        painter.save()
        painter.resetTransform()  # draw prompts in view pixels: constant line width / handle size
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        boxes = list(enumerate(self.item.boxes)) if self.mode == MODE_BOX else []
        if self._drag is not None and self._drag["kind"] == "new":
            boxes.append((len(self.item.boxes), self._drag["box"]))
        numbers = box_numbers([box for _, box in boxes])  # object numbers: tag and colour of the boxes
        for i, box in boxes:
            x1, y1, x2, y2 = box.as_xyxy()
            r = QtCore.QRectF(to_view.map(QtCore.QPointF(x1, y1)), to_view.map(QtCore.QPointF(x2, y2)))
            color = QtGui.QColor(*color_for(numbers[i] - 1))
            selected = i == self.selected_box
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 160), 4.0 if selected else 3.0))
            painter.drawRect(r)
            pen = QtGui.QPen(color, 2.0 if selected else 1.5)
            if i >= len(self.item.boxes):
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRect(r)
            if selected:  # handles on the corners and on the middle of every edge
                painter.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0), 1.0))
                painter.setBrush(QtGui.QColor(255, 255, 255))
                cx, cy = r.center().x(), r.center().y()
                for hx in (r.left(), cx, r.right()):
                    for hy in (r.top(), cy, r.bottom()):
                        if (hx, hy) != (cx, cy):
                            painter.drawRect(QtCore.QRectF(hx - 3.5, hy - 3.5, 7.0, 7.0))
            self._draw_tag(painter, r.left(), r.top() - 3.0, str(numbers[i]), color)
        for p in self.item.points if self.mode == MODE_POINT else []:
            c = to_view.map(QtCore.QPointF(p.x, p.y))
            fill = QtGui.QColor(40, 200, 80) if p.positive else QtGui.QColor(230, 50, 50)
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.5))
            painter.setBrush(fill)
            painter.drawEllipse(c, POINT_RADIUS, POINT_RADIUS)
            painter.drawLine(QtCore.QPointF(c.x() - 3, c.y()), QtCore.QPointF(c.x() + 3, c.y()))
            if p.positive:
                painter.drawLine(QtCore.QPointF(c.x(), c.y() - 3), QtCore.QPointF(c.x(), c.y() + 3))
            self._draw_tag(painter, c.x() + POINT_RADIUS + 2, c.y() - 2, str(p.obj), QtGui.QColor(*color_for(p.obj - 1)))
        painter.restore()

    @staticmethod
    def _draw_tag(painter: QtGui.QPainter, x: float, baseline: float, text: str, color: QtGui.QColor) -> None:
        metrics = painter.fontMetrics()
        w, h = metrics.horizontalAdvance(text) + 6, metrics.height()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawRect(QtCore.QRectF(x, baseline - h, w, h))
        dark = (color.red() * 299 + color.green() * 587 + color.blue() * 114) / 1000 < 140
        painter.setPen(QtGui.QColor(255, 255, 255) if dark else QtGui.QColor(0, 0, 0))
        painter.drawText(QtCore.QPointF(x + 3, baseline - metrics.descent()), text)
