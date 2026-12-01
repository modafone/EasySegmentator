"""Main window behaviour, driven through real widgets / mouse events (offscreen Qt)."""
import os

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from easysegmentator.app import MainWindow
from easysegmentator.canvas import MODE_AUTO, MODE_BOX, MODE_POINT, MODE_TEXT
from easysegmentator.export import SaveOptions
from easysegmentator.imaging import BoxPrompt, MaskResult
from easysegmentator.view3d import NO_STACK_TEXT


class FakeEngine:
    """Deterministic stand-in for SAM3: a box prompt gives the filled box."""

    model_id, tracker, concept = "fake", None, None

    def __init__(self):
        self.inputs = []

    def ensure_tracker(self, status=None):
        pass

    ensure_concept = ensure_tracker

    def device_label(self):
        return "CPU"

    def unload(self):
        pass

    @staticmethod
    def _rect(shape, x1, y1, x2, y2, source):
        m = np.zeros(shape[:2], bool)
        m[int(round(y1)):int(round(y2)), int(round(x1)):int(round(x2))] = True
        return MaskResult.from_full(m, 0.9, source)

    def segment_boxes(self, rgb, boxes, cache_key=None):
        self.inputs.append((rgb.copy(), cache_key))
        return [self._rect(rgb.shape, *b.as_xyxy(), "box") for b in boxes]

    def segment_points(self, rgb, points, cache_key=None):
        out = [None] * max(p.obj for p in points)
        for p in points:
            if p.positive:
                out[p.obj - 1] = self._rect(rgb.shape, p.x - 5, p.y - 5, p.x + 5, p.y + 5, "point")
        return out

    def segment_auto(self, rgb, params=None):
        return [self._rect(rgb.shape, 0, 0, 20, 20, "auto"), self._rect(rgb.shape, 30, 30, 40, 40, "auto")]

    def segment_text(self, rgb, text, threshold=0.5, cache_key=None):
        return [self._rect(rgb.shape, 10, 10, 30, 30, f"text: {text}")]


@pytest.fixture
def dialogs(monkeypatch):
    """Message boxes would block the tests: record them instead."""
    shown = []

    def fake(kind, result):
        def show(parent, title, text="", *a, **k):
            shown.append((kind, title, text))
            return result
        return staticmethod(show)

    box = QtWidgets.QMessageBox
    monkeypatch.setattr(box, "information", fake("information", box.StandardButton.Ok))
    monkeypatch.setattr(box, "warning", fake("warning", box.StandardButton.Ok))
    monkeypatch.setattr(box, "critical", fake("critical", box.StandardButton.Ok))
    monkeypatch.setattr(box, "question", fake("question", box.StandardButton.Yes))
    return shown


@pytest.fixture
def win(qapp, dialogs, ct_series):
    w = MainWindow(engine=FakeEngine())
    w.settings = QtCore.QSettings(str(ct_series / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    w.resize(1400, 900)
    w.show()
    qapp.processEvents()
    assert w.open_paths([str(ct_series)]) == 6
    qapp.processEvents()
    yield w
    w.close()


def mouse(canvas, kind, x, y, button=Qt.MouseButton.LeftButton, mods=Qt.KeyboardModifier.NoModifier):
    """Send a mouse event at image position (x, y)."""
    pos = QtCore.QPointF(canvas.mapFromScene(QtCore.QPointF(x, y)))
    etype = {"press": QtCore.QEvent.Type.MouseButtonPress, "move": QtCore.QEvent.Type.MouseMove,
             "release": QtCore.QEvent.Type.MouseButtonRelease}[kind]
    held = Qt.MouseButton.NoButton if kind == "release" else button
    event = QtGui.QMouseEvent(etype, pos, QtCore.QPointF(canvas.viewport().mapToGlobal(pos.toPoint())),
                              Qt.MouseButton.NoButton if kind == "move" else button, held, mods)
    QtWidgets.QApplication.sendEvent(canvas.viewport(), event)


def drag(canvas, start, end, **kw):
    mouse(canvas, "press", *start, **kw)
    mouse(canvas, "move", (start[0] + end[0]) / 2, (start[1] + end[1]) / 2, **kw)
    mouse(canvas, "move", *end, **kw)
    mouse(canvas, "release", *end, **kw)


def wait_idle(w, timeout=60.0):
    timer = QtCore.QElapsedTimer()
    timer.start()
    while w.busy and timer.elapsed() < timeout * 1000:
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
    assert not w.busy, "segmentation did not finish"
    QtWidgets.QApplication.processEvents()


def xyxy(item):
    return [b.as_xyxy() for b in item.boxes]


TOL = dict(abs=0.5)  # mouse positions are rounded to view pixels (the image is magnified several times)


# ------------------------------------------------------------------ bounding boxes
def test_draw_box_and_move_each_edge(win):
    c, item = win.canvas, win.current
    assert win.mode == MODE_BOX
    drag(c, (20, 20), (60, 50))
    assert len(item.boxes) == 1 and xyxy(item)[0] == pytest.approx([20, 20, 60, 50], **TOL)

    drag(c, (60, 35), (80, 35))  # right edge
    assert xyxy(item)[0] == pytest.approx([20, 20, 80, 50], **TOL)
    drag(c, (20, 35), (10, 40))  # left edge: only x1 changes, the vertical mouse movement is ignored
    assert xyxy(item)[0] == pytest.approx([10, 20, 80, 50], **TOL)
    drag(c, (40, 20), (40, 5))  # top edge
    assert xyxy(item)[0] == pytest.approx([10, 5, 80, 50], **TOL)
    drag(c, (40, 50), (40, 70))  # bottom edge
    assert xyxy(item)[0] == pytest.approx([10, 5, 80, 70], **TOL)
    drag(c, (80, 70), (100, 90))  # bottom right corner: two edges at once
    assert xyxy(item)[0] == pytest.approx([10, 5, 100, 90], **TOL)
    assert len(item.boxes) == 1  # editing never created a second box


def test_edge_dragged_across_opposite_edge_and_outside_image(win):
    c, item = win.canvas, win.current
    item.boxes = [BoxPrompt(40, 30, 80, 60)]
    drag(c, (40, 45), (100, 45))  # left edge dragged past the right edge: the box flips, stays valid
    assert xyxy(item)[0] == pytest.approx([80, 30, 100, 60], **TOL)
    drag(c, (100, 45), (400, 45))  # far outside the image: clamped to the image border
    assert xyxy(item)[0] == pytest.approx([80, 30, 128, 60], **TOL)
    before = xyxy(item)[0]
    drag(c, (80, 45), (128, 45))  # collapsing the box to zero width is undone
    assert xyxy(item)[0] == before


def test_move_select_and_delete_box(win):
    c, item = win.canvas, win.current
    item.boxes = [BoxPrompt(10, 10, 40, 40), BoxPrompt(60, 50, 100, 80)]
    drag(c, (80, 65), (70, 55), mods=Qt.KeyboardModifier.ShiftModifier)  # Shift + drag moves the whole box
    assert xyxy(item)[1] == pytest.approx([50, 40, 90, 70], **TOL)
    drag(c, (25, 25), (25, 25))  # click selects
    assert c.selected_box == 0
    win.btn_delete_box.click()
    assert xyxy(item) == [pytest.approx([50, 40, 90, 70], **TOL)]
    mouse(c, "press", 70, 55, button=Qt.MouseButton.RightButton)  # right click deletes
    assert item.boxes == []


def test_boxes_survive_previous_and_next_image(win):
    c = win.canvas
    drag(c, (20, 20), (60, 50))
    drag(c, (70, 60), (110, 90))
    first = win.current
    saved = xyxy(first)
    win.btn_next.click()
    assert win.index == 1 and win.current.boxes == []  # boxes belong to the image they were drawn on
    drag(c, (5, 5), (30, 30))
    second = xyxy(win.current)
    win.btn_next.click()
    win.btn_prev.click()
    assert win.index == 1 and xyxy(win.current) == second
    win.btn_prev.click()
    assert win.index == 0 and win.current is first and xyxy(first) == saved
    assert not win.btn_prev.isEnabled() and win.btn_next.isEnabled()


def test_copy_boxes_from_previous_and_next_image(win):
    c = win.canvas
    drag(c, (20, 20), (60, 50))
    drag(c, (70, 60), (110, 90))
    src = win.current
    assert not win.btn_copy_prev.isEnabled()  # the first image has no previous image
    win.btn_next.click()
    win.btn_copy_prev.click()
    assert xyxy(win.current) == xyxy(src) and win.current.boxes[0] is not src.boxes[0]
    drag(c, (60, 35), (90, 35))  # edit the copy: the source keeps its position
    assert xyxy(win.current)[0] == pytest.approx([20, 20, 90, 50], **TOL)
    assert xyxy(src)[0] == pytest.approx([20, 20, 60, 50], **TOL)

    edited = xyxy(win.current)
    win.set_index(0)
    src.boxes.clear()
    win.btn_copy_next.click()  # copy back from the next image
    assert xyxy(src) == edited

    win.set_index(5)
    assert not win.btn_copy_next.isEnabled()
    win.btn_copy_prev.click()  # image 4 has no boxes: nothing happens
    assert win.current.boxes == []


def test_copy_into_image_that_already_has_boxes(win):
    win.items[0].boxes = [BoxPrompt(1, 1, 20, 20)]
    win.items[1].boxes = [BoxPrompt(50, 50, 70, 70)]
    win.set_index(1)
    assert win.copy_boxes_from(-1, replace=False) == 1
    assert xyxy(win.current) == [[50, 50, 70, 70], [1, 1, 20, 20]]
    assert win.copy_boxes_from(-1, replace=True) == 1
    assert xyxy(win.current) == [[1, 1, 20, 20]]


# ------------------------------------------------------------------- segmentation
def test_box_segmentation_on_all_images_and_3d(win):
    win.items[0].boxes = [BoxPrompt(20, 20, 60, 50)]
    for i in (1, 2, 3):
        win.set_index(i)
        win.btn_copy_prev.click()
    win.btn_run_all.click()
    wait_idle(win)
    assert [len(it.masks) for it in win.items] == [1, 1, 1, 1, 0, 0]  # only images with a box are processed
    assert win.items[2].masks[0].bbox == (20, 20, 60, 50) and win.items[2].masks[0].label == 1
    assert win.list.item(2).text().endswith("[1]")
    assert win.results.count() == 1
    win._rebuild_3d()
    assert win.view3d.mesh_count == 1


def test_point_auto_and_text_modes(win, dialogs):
    c, item = win.canvas, win.current
    win.mode_buttons[MODE_POINT].click()
    assert win.mode == MODE_POINT
    mouse(c, "press", 30, 30)
    mouse(c, "press", 50, 30, button=Qt.MouseButton.RightButton)
    win.spin_object.setValue(2)
    mouse(c, "press", 90, 60)
    assert [(round(p.x), round(p.y), p.positive, p.obj) for p in item.points] == [
        (30, 30, True, 1), (50, 30, False, 1), (90, 60, True, 2)]
    win.btn_run.click()
    wait_idle(win)
    assert [m.label for m in item.masks] == [1, 2]

    win.mode_buttons[MODE_AUTO].click()
    win.chk_append.setChecked(True)
    win.btn_run.click()
    wait_idle(win)
    assert [m.label for m in item.masks] == [1, 2, 3, 4]  # appended, numbered after the existing objects

    win.chk_append.setChecked(False)
    win.mode_buttons[MODE_TEXT].click()
    win.btn_run.click()  # no text entered
    assert dialogs[-1][1] == "Text" and not win.busy
    win.edit_text.setText("liver")
    win.btn_run.click()
    wait_idle(win)
    assert [m.source for m in item.masks] == ["text: liver"]


def test_run_without_prompt_explains(win, dialogs):
    win.btn_run.click()
    assert dialogs[-1][1] == "Bounding box" and not win.busy


# ------------------------------------------------------------------------ window
def test_window_width_and_level_change_display_and_model_input(win):
    item = win.current
    assert win.grp_window.isEnabled() and (win.sl_wl.value(), win.sl_ww.value()) == (40.0, 400.0)
    before = item.display_rgb().copy()
    win.sl_ww.spin.setValue(1500)
    win.sl_wl.spin.setValue(-600)
    assert (item.window_center, item.window_width) == (-600.0, 1500.0)
    assert all((it.window_center, it.window_width) == (-600.0, 1500.0) for it in win.items)  # whole series
    assert not np.array_equal(before, item.display_rgb())
    shown = win.canvas._image_item.pixmap().toImage().pixelColor(0, 0).red()
    assert shown == item.display_rgb()[0, 0, 0] > 0

    item.boxes = [BoxPrompt(20, 20, 60, 50)]
    win.btn_run.click()
    wait_idle(win)
    rgb, key = win.engine.inputs[-1]
    assert np.array_equal(rgb, item.display_rgb()) and key == (item.uid, -600.0, 1500.0)

    win.chk_window_series.setChecked(False)
    win.sl_ww.slider.setValue(win.sl_ww.slider.value() - 100)
    assert item.window_width < 1500 and win.items[1].window_width == 1500.0


def test_window_controls_disabled_for_colour_images(win, tmp_path):
    Image.fromarray(np.full((50, 70, 3), 90, np.uint8)).save(tmp_path / "photo.png")
    assert win.open_paths([str(tmp_path / "photo.png")]) == 1
    assert win.current.name == "photo.png" and not win.grp_window.isEnabled()
    # the photo has another size than the CT slices: nothing to stack it with
    assert win.view3d.mesh_count == 0 and win.view3d.info.text() == NO_STACK_TEXT
    win.set_index(0)
    assert win.grp_window.isEnabled()


# -------------------------------------------------------------------------- save
def test_save_masks_to_local_folder(win, tmp_path):
    for it in win.items[:2]:
        it.boxes = [BoxPrompt(20, 20, 60, 50), BoxPrompt(70, 60, 110, 90)]
    win.btn_run_all.click()
    wait_idle(win)
    out = tmp_path / "saved"
    written = win.save_masks(str(out), SaveOptions(binary=True, label=True, per_object=True, overlay=True), confirm=False)
    assert sorted(os.listdir(out)) == sorted(os.path.basename(p) for p in written)
    # the list is in slice order (not file name order): the first two slices are f.dcm and b.dcm
    assert [it.name for it in win.items[:2]] == ["f.dcm", "b.dcm"]
    assert sorted(os.listdir(out)) == [
        "b_label.png", "b_mask.png", "b_obj001.png", "b_obj002.png", "b_overlay.png",
        "f_label.png", "f_mask.png", "f_obj001.png", "f_obj002.png", "f_overlay.png"]
    label = np.asarray(Image.open(out / "f_label.png"))
    assert label.shape == (96, 128) and label[30, 30] == 1 and label[70, 80] == 2 and label[0, 0] == 0
    assert (label == 1).sum() == 40 * 30 and (label == 2).sum() == 40 * 30
    mask = np.asarray(Image.open(out / "f_mask.png"))
    assert np.array_equal(mask == 255, label > 0)


def test_real_transformers_models_through_the_gui(win, tiny_engine, dialogs):
    """Same GUI path with the real SAM3 classes (tiny random weights): must run without an error."""
    win.engine = tiny_engine
    win.current.boxes = [BoxPrompt(20, 20, 60, 50), BoxPrompt(70, 60, 110, 90)]
    for mode, prepare in ((MODE_BOX, None), (MODE_AUTO, None), (MODE_TEXT, lambda: win.edit_text.setText("cat"))):
        win.mode_buttons[mode].click()
        if prepare:
            prepare()
        win.btn_run.click()
        wait_idle(win)
    assert not [d for d in dialogs if d[0] == "critical"]
    assert all(m.shape == (96, 128) for m in win.current.masks)


# ------------------------------------------------- NIfTI and stacking of any images
@pytest.fixture
def empty_win(qapp, dialogs, tmp_path):
    w = MainWindow(engine=FakeEngine())
    w.settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    w.resize(1400, 900)
    w.show()
    qapp.processEvents()
    yield w
    w.close()


def test_nifti_volume_in_the_gui(empty_win, tmp_path):
    import nibabel as nib

    win = empty_win
    data = np.full((64, 48, 5), -1000, np.int16)
    data[20:40, 10:30, :] = 60
    img = nib.Nifti1Image(data, np.diag([0.5, 0.5, 3.0, 1.0]))
    img.header.set_xyzt_units("mm")
    nib.save(img, str(tmp_path / "ct.nii.gz"))

    assert win.open_paths([str(tmp_path / "ct.nii.gz")]) == 5
    assert win.list.count() == 5 and win.current.name == "ct.nii.gz [slice 000]"
    assert (win.current.width, win.current.height) == (64, 48)
    assert win.grp_window.isEnabled() and win.cmb_preset.isEnabled() and not win.spin_gap.isEnabled()
    win._on_preset(4)  # lung preset: applied to every slice of the volume
    assert all((it.window_center, it.window_width) == (-600.0, 1500.0) for it in win.items)

    win.current.boxes = [BoxPrompt(10, 8, 40, 30)]
    for i in (1, 2):
        win.btn_next.click()
        win.btn_copy_prev.click()
    win.btn_run_all.click()
    wait_idle(win)
    assert [len(it.masks) for it in win.items] == [1, 1, 1, 0, 0]
    win._rebuild_3d()
    assert win.view3d.mesh_count == 1
    assert "Masks on 3 of 5 images" in win.view3d.info.text() and "3.00 mm" in win.view3d.info.text()
    assert win.view3d._size == pytest.approx((64 * 0.5, 48 * 0.5, 5 * 3.0))

    written = win.save_masks(str(tmp_path / "out"), SaveOptions(binary=True, label=False), confirm=False)
    assert sorted(os.path.basename(p) for p in written) == [
        "ct_slice_000_mask.png", "ct_slice_001_mask.png", "ct_slice_002_mask.png"]
    assert np.asarray(Image.open(written[0])).shape == (48, 64)


def test_masks_of_ordinary_images_are_stacked_in_3d(empty_win, tmp_path):
    win = empty_win
    folder = tmp_path / "photos"
    folder.mkdir()
    for n in range(4):
        Image.fromarray(np.full((60, 80, 3), 50 * n, np.uint8)).save(folder / f"img{n}.png")
    Image.fromarray(np.zeros((100, 120, 3), np.uint8)).save(folder / "big.png")  # another size
    assert win.open_paths([str(folder)]) == 5
    assert win.current.name == "big.png" and win.view3d.info.text() == NO_STACK_TEXT  # nothing of its size
    assert not win.spin_gap.isEnabled() and not win.grp_window.isEnabled()

    win.set_index(1)
    assert win.current.name == "img0.png" and win.spin_gap.isEnabled()
    assert "Masks on 0 of 4 images" in win.view3d.info.text()
    for it in win.items[1:4]:
        it.boxes = [BoxPrompt(10, 10, 50, 40)]
    win.btn_run_all.click()
    wait_idle(win)
    assert [len(it.masks) for it in win.items] == [0, 1, 1, 1, 0]
    win._rebuild_3d()
    assert win.view3d.mesh_count == 1  # the three masks form one object
    assert "Masks on 3 of 4 images" in win.view3d.info.text() and "1.00 px" in win.view3d.info.text()
    assert win.view3d._size == pytest.approx((80, 60, 4))

    win.spin_gap.setValue(10)  # distance between the images
    win._rebuild_3d()
    assert "10.00 px" in win.view3d.info.text() and win.view3d._size == pytest.approx((80, 60, 40))

    win.set_index(0)  # the image of another size is not part of that stack
    assert win.view3d.mesh_count == 0 and win.view3d.info.text() == NO_STACK_TEXT
    win.set_index(2)
    assert win.view3d.mesh_count == 1
