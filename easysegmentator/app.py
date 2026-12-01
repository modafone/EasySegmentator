"""Main window of EasySegmentator."""
from __future__ import annotations

import os
import sys
import traceback

try:  # precaution: load torch's native libraries before Qt's, DLL load order has caused import errors on Windows
    import torch  # noqa: F401
except ImportError:  # reported when a segmentation is started
    pass

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import APP_NAME, __version__
from .canvas import MODE_AUTO, MODE_BOX, MODE_POINT, MODE_TEXT, Canvas
from .engine import DEFAULT_MODEL_ID, AutoParams, ModelLoadError, Sam3Engine
from .export import SaveOptions, planned_files, save_items
from .imaging import (
    COLOR_EXTS, DICOM_EXTS, NIFTI_EXTS, BoxPrompt, ImageItem, PointPrompt, assign_unique_names, color_for, expand_paths, file_ext,
    load_paths, sort_items,
)
from .ops import apply_object_masks, apply_results, box_numbers, copy_boxes, series_of, stack_of
from .propagate import PropagationParams, propagate_boxes
from .view3d import View3D
from .volume import has_physical_spacing

FILE_FILTER = (
    "Images / DICOM / NIfTI (" + " ".join(f"*{e}" for e in sorted(COLOR_EXTS | DICOM_EXTS | NIFTI_EXTS))
    + ");;All files (*)"
)
CT_PRESETS = [("Brain", 40, 80), ("Mediastinum", 40, 400), ("Abdomen", 50, 350), ("Lung", -600, 1500), ("Bone", 400, 1800)]  # WL, WW
MODE_LABELS = {MODE_AUTO: "Automatic", MODE_POINT: "Point", MODE_BOX: "Bounding box", MODE_TEXT: "Text"}
HELP_TEXT = """<b>Switching images</b><br>
Previous Image / Next Image buttons, PageUp / PageDown, Ctrl + wheel, or click the list on the left<br><br>
<b>2D view</b><br>
Wheel: zoom / Middle button drag: pan (in Automatic and Text mode, left drag pans as well)<br><br>
<b>Bounding box mode</b><br>
Drag: draw a new box<br>
Drag an edge or a corner of a box: move that edge / corner<br>
Shift + drag inside a box: move the whole box<br>
Click: select a box / Right click or Delete: delete a box<br>
Boxes are kept per image; they are not lost when you switch images.<br>
"Copy from previous image" / "Copy from next image" copy the boxes of the neighbouring image to the current image.<br><br>
<b>3D segmentation (Bounding box mode)</b><br>
Draw the boxes on one image and press "Run 3D segmentation". The image is segmented; the box around each mask,
enlarged by the margin, becomes the box of the neighbouring image, which is segmented in turn, and so on.
Small separate regions are deleted from every mask first ("Remove regions <=", 0 switches this off).
An object ends where its mask has no more pixels than the given area (that last mask is not kept).<br>
The masks and boxes of the images the run goes through are replaced. With "Add to existing results" the other
objects are kept and newly drawn boxes get new object numbers.<br><br>
<b>Point mode</b><br>
Left click: include (+) / Right click: exclude (-) / Ctrl + click: delete a point<br>
The points with the same object number give one mask.<br><br>
<b>Text mode</b><br>
Enter a short English noun phrase (e.g. liver, red car) and run: every matching object is extracted.<br><br>
<b>Display window (DICOM / NIfTI)</b><br>
Window Width (WW) and Window Level (WL) can be changed. SAM3 receives the image as it is displayed.<br><br>
<b>3D view</b><br>
The masks of the loaded images are stacked in list order. For a DICOM series / NIfTI volume its slices are stacked;
otherwise the images of the same size as the current image are stacked (distance: "3D: image spacing").<br>
Left drag: rotate / Wheel: zoom / Middle button drag: pan"""


RUN_3D_COLOR = "#c2410c"  # "Run 3D segmentation" button: orange; white text on it has a contrast ratio of 5.2 : 1
RUN_3D_STYLE = f"""
QPushButton {{ background-color: {RUN_3D_COLOR}; color: white; border: 1px solid #8f2f08; border-radius: 4px; padding: 4px 12px; }}
QPushButton:hover {{ background-color: #d5490f; }}
QPushButton:pressed {{ background-color: #8f2f08; }}
QPushButton:focus {{ border: 2px solid #5d1a08; }}
QPushButton:disabled {{ background-color: #c8c8c8; color: #7d7d7d; border: 1px solid #b0b0b0; }}
"""


class Worker(QtCore.QThread):
    """Runs ``fn(worker)`` in a background thread."""

    progress = QtCore.Signal(str)
    itemDone = QtCore.Signal(object, object)  # ImageItem, list[MaskResult | None]
    sliceDone = QtCore.Signal(object, object, object)  # 3D segmentation: ImageItem, {object: mask}, {object: box} | None
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self.cancelled = False

    def run(self):
        try:
            result = self._fn(self)
        except ModelLoadError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            if "out of memory" in text.lower():
                text = "Out of memory. Close other applications, or reduce the grid points of the Automatic mode.\n\n" + text
            self.failed.emit(text + "\n\n" + traceback.format_exc(limit=8))
        else:
            self.done.emit(result)


class FloatSlider(QtWidgets.QWidget):
    """Slider + spin box for a float value."""

    valueChanged = QtCore.Signal(float)
    STEPS = 1000

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lo, self._hi = 0.0, 1.0
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self.STEPS)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setKeyboardTracking(False)
        self.spin.setMinimumWidth(92)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _position(self, value: float) -> int:
        pos = (value - self._lo) / (self._hi - self._lo) * self.STEPS
        return int(round(min(max(pos, 0), self.STEPS)))

    def set_range(self, lo: float, hi: float, decimals: int) -> None:
        self._lo, self._hi = float(lo), float(max(hi, lo + 10.0**-decimals))
        with QtCore.QSignalBlocker(self.spin):
            self.spin.setDecimals(decimals)
            self.spin.setSingleStep(10.0**-decimals)
            self.spin.setRange(self._lo, self._hi)

    def set_value(self, value: float) -> None:
        with QtCore.QSignalBlocker(self.spin), QtCore.QSignalBlocker(self.slider):
            self.spin.setValue(value)
            self.slider.setValue(self._position(value))

    def value(self) -> float:
        return self.spin.value()

    def _from_slider(self, pos: int) -> None:
        with QtCore.QSignalBlocker(self.spin):
            self.spin.setValue(self._lo + (self._hi - self._lo) * pos / self.STEPS)
        self.valueChanged.emit(self.spin.value())

    def _from_spin(self, value: float) -> None:
        with QtCore.QSignalBlocker(self.slider):
            self.slider.setValue(self._position(value))
        self.valueChanged.emit(value)


class SaveDialog(QtWidgets.QDialog):
    def __init__(self, parent, out_dir: str, current_has_masks: bool):
        super().__init__(parent)
        self.setWindowTitle("Save mask images")
        self.setMinimumWidth(560)
        form = QtWidgets.QVBoxLayout(self)

        row = QtWidgets.QHBoxLayout()
        self.edit_dir = QtWidgets.QLineEdit(out_dir)
        browse = QtWidgets.QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(QtWidgets.QLabel("Output folder:"))
        row.addWidget(self.edit_dir, 1)
        row.addWidget(browse)
        form.addLayout(row)

        target = QtWidgets.QGroupBox("Images")
        tl = QtWidgets.QVBoxLayout(target)
        self.rad_all = QtWidgets.QRadioButton("All images that have masks")
        self.rad_current = QtWidgets.QRadioButton("Current image only")
        self.rad_current.setEnabled(current_has_masks)
        self.rad_all.setChecked(True)
        tl.addWidget(self.rad_all)
        tl.addWidget(self.rad_current)
        form.addWidget(target)

        kinds = QtWidgets.QGroupBox("Files to save (PNG)")
        kl = QtWidgets.QVBoxLayout(kinds)
        self.chk_binary = QtWidgets.QCheckBox("Binary mask:  <image name>_mask.png  (all objects: 255, background: 0)")
        self.chk_label = QtWidgets.QCheckBox("Label image:  <image name>_label.png  (pixel value = object number, background: 0)")
        self.chk_object = QtWidgets.QCheckBox("Mask per object:  <image name>_objNNN.png  (one file per object)")
        self.chk_overlay = QtWidgets.QCheckBox("Overlay:  <image name>_overlay.png  (masks drawn on the displayed image)")
        self.chk_binary.setChecked(True)
        self.chk_label.setChecked(True)
        for chk in (self.chk_binary, self.chk_label, self.chk_object, self.chk_overlay):
            kl.addWidget(chk)
        form.addWidget(kinds)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addWidget(buttons)

    def _browse(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", self.edit_dir.text())
        if path:
            self.edit_dir.setText(path)

    def values(self) -> tuple[str, SaveOptions, bool]:
        options = SaveOptions(
            binary=self.chk_binary.isChecked(), label=self.chk_label.isChecked(),
            per_object=self.chk_object.isChecked(), overlay=self.chk_overlay.isChecked(),
        )
        return self.edit_dir.text().strip(), options, self.rad_current.isChecked()


class PageStack(QtWidgets.QWidget):
    """Shows one of several pages and is as tall as that page.

    QStackedWidget always asks for the height of its tallest page, which leaves a gap under the short ones.
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._pages: list[QtWidgets.QWidget] = []
        self._index = -1
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)

    def addWidget(self, page: QtWidgets.QWidget) -> int:
        self._pages.append(page)
        self._layout.addWidget(page)
        page.setVisible(False)  # hidden pages take no room in the layout
        if self._index < 0:
            self.setCurrentIndex(0)
        return len(self._pages) - 1

    def count(self) -> int:
        return len(self._pages)

    def currentIndex(self) -> int:
        return self._index

    def currentWidget(self) -> QtWidgets.QWidget | None:
        return self._pages[self._index] if self._index >= 0 else None

    def widget(self, index: int) -> QtWidgets.QWidget | None:
        return self._pages[index] if 0 <= index < len(self._pages) else None

    def setCurrentIndex(self, index: int) -> None:
        if not 0 <= index < len(self._pages):
            return
        self._index = index
        for i, page in enumerate(self._pages):
            page.setVisible(i == index)
        self.updateGeometry()

    def _widest(self, size: QtCore.QSize, minimum: bool) -> QtCore.QSize:
        # width of the widest page, so that the panel does not change width with the mode
        widths = [(page.minimumSizeHint() if minimum else page.sizeHint()).width() for page in self._pages]
        return QtCore.QSize(max([size.width(), *widths]), size.height())

    def sizeHint(self) -> QtCore.QSize:
        return self._widest(super().sizeHint(), False)

    def minimumSizeHint(self) -> QtCore.QSize:
        return self._widest(super().minimumSizeHint(), True)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, engine: Sam3Engine | None = None):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings(APP_NAME, APP_NAME)
        self.engine = engine or Sam3Engine(str(self.settings.value("model_id", DEFAULT_MODEL_ID)))
        self.items: list[ImageItem] = []
        self.index = -1
        self.worker: Worker | None = None
        self._series: list[ImageItem] = []  # slices sharing the display window (DICOM series / NIfTI volume)
        self._stack: list[ImageItem] = []  # images stacked in the 3D view
        self._labels3d: set[int] = set()  # object numbers of the running 3D segmentation
        self._timer3d = QtCore.QTimer(self)
        self._timer3d.setSingleShot(True)
        self._timer3d.setInterval(400)
        self._timer3d.timeout.connect(self._rebuild_3d)
        self._build_ui()
        self._build_menu()
        self._set_mode(MODE_BOX)
        self._show_current()

    # ----------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        # left: image list and navigation
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        row = QtWidgets.QHBoxLayout()
        self.btn_open = QtWidgets.QPushButton("Open images...")
        self.btn_open_dir = QtWidgets.QPushButton("Open folder...")
        self.btn_open.clicked.connect(self.open_files_dialog)
        self.btn_open_dir.clicked.connect(self.open_folder_dialog)
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_open_dir)
        ll.addLayout(row)
        self.list = QtWidgets.QListWidget()
        self.list.currentRowChanged.connect(self._on_row_changed)
        ll.addWidget(self.list, 1)
        self.lbl_pos = QtWidgets.QLabel("")
        self.lbl_pos.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ll.addWidget(self.lbl_pos)
        row = QtWidgets.QHBoxLayout()
        self.btn_prev = QtWidgets.QPushButton("◀ Previous Image")
        self.btn_next = QtWidgets.QPushButton("Next Image ▶")
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        self.btn_next.clicked.connect(lambda: self.step(1))
        row.addWidget(self.btn_prev)
        row.addWidget(self.btn_next)
        ll.addLayout(row)

        # centre: 2D and 3D views
        self.canvas = Canvas()
        self.canvas.promptsChanged.connect(self._on_prompts_changed)
        self.canvas.hovered.connect(self._on_hover)
        self.canvas.navigate.connect(self.step)
        self.view3d = View3D()
        box2d = self._titled("2D view (segmentation)", self.canvas)
        box3d = self._titled("3D view (stacked masks of the images)", self.view3d)
        self.views = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.views.addWidget(box2d)
        self.views.addWidget(box3d)
        self.views.setStretchFactor(0, 3)
        self.views.setStretchFactor(1, 2)

        # right: controls
        self.panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(self.panel)
        pl.addWidget(self._build_segmentation_group())
        pl.addWidget(self._build_window_group())
        pl.addWidget(self._build_display_group())
        pl.addWidget(self._build_result_group(), 1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.panel)
        self.btn_save = QtWidgets.QPushButton("Save mask images...")
        self.btn_save.setMinimumHeight(34)
        self.btn_save.clicked.connect(self.save_dialog)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 4, 4)
        rl.addWidget(scroll, 1)
        rl.addWidget(self.btn_save)  # outside the scroll area: always visible
        right.setMinimumWidth(max(380, self.panel.minimumSizeHint().width() + 30))  # + scroll bar / margins

        main = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(self.views)
        main.addWidget(right)
        main.setStretchFactor(0, 0)
        main.setStretchFactor(1, 1)
        main.setStretchFactor(2, 0)
        main.setSizes([240, 860, 400])
        self.setCentralWidget(main)

        self.lbl_pixel = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_pixel)
        for key, delta in ((Qt.Key.Key_PageUp, -1), (Qt.Key.Key_PageDown, 1)):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=lambda d=delta: self.step(d))

    @staticmethod
    def _titled(title: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        label = QtWidgets.QLabel(title)
        label.setStyleSheet("font-weight: bold; padding: 2px;")
        layout.addWidget(label)
        layout.addWidget(widget, 1)
        return box

    @staticmethod
    def _hint(text: str) -> QtWidgets.QLabel:
        label = QtWidgets.QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("color: gray;")
        return label

    def _build_segmentation_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("Segmentation (SAM3)")
        gl = QtWidgets.QVBoxLayout(group)
        row = QtWidgets.QHBoxLayout()
        self.mode_buttons: dict[str, QtWidgets.QRadioButton] = {}
        for mode in (MODE_AUTO, MODE_POINT, MODE_BOX, MODE_TEXT):
            button = QtWidgets.QRadioButton(MODE_LABELS[mode])
            button.toggled.connect(lambda on, m=mode: on and self._set_mode(m))
            self.mode_buttons[mode] = button
            row.addWidget(button)
        gl.addLayout(row)
        self.stack = PageStack()
        gl.addWidget(self.stack)

        # automatic
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        self.spin_grid = QtWidgets.QSpinBox()
        self.spin_grid.setRange(4, 64)
        self.spin_grid.setValue(32)
        self.spin_iou = QtWidgets.QDoubleSpinBox()
        self.spin_stab = QtWidgets.QDoubleSpinBox()
        for spin, value in ((self.spin_iou, 0.88), (self.spin_stab, 0.95)):
            spin.setRange(0.0, 1.0)
            spin.setSingleStep(0.01)
            spin.setValue(value)
        form.addRow("Grid points per side:", self.spin_grid)
        form.addRow("Predicted IoU threshold:", self.spin_iou)
        form.addRow("Stability score threshold:", self.spin_stab)
        form.addRow(self._hint("Places a regular grid of points over the whole image and extracts every object found."))
        self.stack.addWidget(page)

        # point
        page = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        self.spin_object = QtWidgets.QSpinBox()
        self.spin_object.setRange(1, 999)
        self.spin_object.valueChanged.connect(lambda v: setattr(self.canvas, "current_object", v))
        btn_new_object = QtWidgets.QPushButton("Next object")
        btn_new_object.clicked.connect(self._next_object)
        row.addWidget(QtWidgets.QLabel("Object number:"))
        row.addWidget(self.spin_object)
        row.addWidget(btn_new_object)
        vl.addLayout(row)
        btn_clear_points = QtWidgets.QPushButton("Clear all points")
        btn_clear_points.clicked.connect(self._clear_points)
        vl.addWidget(btn_clear_points)
        vl.addWidget(self._hint("Left click: include (+)  /  Right click: exclude (-)  /  Ctrl + click: delete a point"))
        self.stack.addWidget(page)

        # bounding box
        page = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        self.btn_copy_prev = QtWidgets.QPushButton("Copy from previous image")
        self.btn_copy_next = QtWidgets.QPushButton("Copy from next image")
        self.btn_copy_prev.setToolTip("Copy the bounding boxes of the previous image to the image currently displayed")
        self.btn_copy_next.setToolTip("Copy the bounding boxes of the next image to the image currently displayed")
        self.btn_copy_prev.clicked.connect(lambda: self.copy_boxes_from(-1))
        self.btn_copy_next.clicked.connect(lambda: self.copy_boxes_from(1))
        row.addWidget(self.btn_copy_prev)
        row.addWidget(self.btn_copy_next)
        vl.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.btn_delete_box = QtWidgets.QPushButton("Delete selected box")
        self.btn_delete_box.clicked.connect(self.canvas.delete_selected_box)
        btn_clear_boxes = QtWidgets.QPushButton("Clear all boxes")
        btn_clear_boxes.clicked.connect(self._clear_boxes)
        row.addWidget(self.btn_delete_box)
        row.addWidget(btn_clear_boxes)
        vl.addLayout(row)
        self.lbl_boxes = QtWidgets.QLabel("")
        vl.addWidget(self.lbl_boxes)
        vl.addWidget(self._hint("Drag: draw  /  Drag an edge or corner: adjust  /  Shift + drag: move  /  Right click: delete"))
        group3d = QtWidgets.QGroupBox("3D segmentation")
        form = QtWidgets.QFormLayout(group3d)
        self.spin_margin = QtWidgets.QSpinBox()
        defaults = PropagationParams()
        self.spin_margin.setRange(0, 500)
        self.spin_margin.setValue(round(defaults.margin))
        self.spin_margin.setSuffix(" px")
        self.spin_margin.setToolTip("Added on every side of the box around a mask before it is used on the neighbouring image")
        self.spin_min_area = QtWidgets.QSpinBox()
        self.spin_min_area.setRange(0, 100_000_000)
        self.spin_min_area.setValue(defaults.min_area)
        self.spin_min_area.setSuffix(" px")
        self.spin_min_area.setToolTip(
            "An object ends at the image where its mask has this many pixels or fewer (that mask is not kept).\n"
            "The pixels are counted after the small regions have been removed."
        )
        self.spin_remove = QtWidgets.QSpinBox()
        self.spin_remove.setRange(0, 100_000_000)
        self.spin_remove.setValue(defaults.remove_area)
        self.spin_remove.setSuffix(" px")
        self.spin_remove.setToolTip(
            "On every image, separate regions of a mask with this many pixels or fewer are deleted (0: nothing is deleted).\n"
            "Pixels that touch at an edge or a corner belong to the same region."
        )
        self.cmb_direction = QtWidgets.QComboBox()
        for label, value in (("Both directions", "both"), ("Next images only", "forward"), ("Previous images only", "backward")):
            self.cmb_direction.addItem(label, value)
        self.btn_run_3d = QtWidgets.QPushButton("Run 3D segmentation")
        self.btn_run_3d.clicked.connect(self.run_3d_segmentation)
        # the main action of this box: larger than the other buttons and in a colour of its own
        self.btn_run_3d.setMinimumHeight(round(self.btn_run_3d.sizeHint().height() * 1.5))
        font = self.btn_run_3d.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.1)
        self.btn_run_3d.setFont(font)
        self.btn_run_3d.setStyleSheet(RUN_3D_STYLE)
        form.addRow("Box margin:", self.spin_margin)
        form.addRow("Remove regions <=", self.spin_remove)
        form.addRow("Stop at mask area <=", self.spin_min_area)
        form.addRow("Direction:", self.cmb_direction)
        form.addRow(self.btn_run_3d)
        form.addRow(self._hint(
            "Segments this image with its boxes, then follows each object through the neighbouring images: "
            "the box around the mask plus the margin is the box of the next image. "
            "Small separate regions are removed from every mask."
        ))
        vl.addWidget(group3d)
        self.stack.addWidget(page)

        # text
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        self.edit_text = QtWidgets.QLineEdit()
        self.edit_text.setPlaceholderText("e.g. liver, kidney, red car")
        self.edit_text.returnPressed.connect(lambda: self.run_segmentation(False))
        self.spin_text_thr = QtWidgets.QDoubleSpinBox()
        self.spin_text_thr.setRange(0.0, 1.0)
        self.spin_text_thr.setSingleStep(0.05)
        self.spin_text_thr.setValue(0.5)
        form.addRow("Text:", self.edit_text)
        form.addRow("Detection threshold:", self.spin_text_thr)
        form.addRow(self._hint("Enter a short English noun phrase. Every matching object is extracted."))
        self.stack.addWidget(page)

        self.chk_append = QtWidgets.QCheckBox("Add to existing results (off: replace)")
        gl.addWidget(self.chk_append)
        row = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("Run (current image)")
        self.btn_run_all = QtWidgets.QPushButton("Run (all images)")
        self.btn_run.setShortcut(QtGui.QKeySequence("F5"))
        self.btn_run.clicked.connect(lambda: self.run_segmentation(False))
        self.btn_run_all.clicked.connect(lambda: self.run_segmentation(True))
        row.addWidget(self.btn_run)
        row.addWidget(self.btn_run_all)
        gl.addLayout(row)
        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_cancel.setVisible(False)
        gl.addWidget(self.btn_cancel)
        return group

    def _build_window_group(self) -> QtWidgets.QGroupBox:
        self.grp_window = QtWidgets.QGroupBox("Display window")
        form = QtWidgets.QFormLayout(self.grp_window)
        self.sl_ww = FloatSlider()
        self.sl_wl = FloatSlider()
        self.sl_ww.valueChanged.connect(self._on_window_edited)
        self.sl_wl.valueChanged.connect(self._on_window_edited)
        form.addRow("Window Width (WW):", self.sl_ww)
        form.addRow("Window Level (WL):", self.sl_wl)
        row = QtWidgets.QHBoxLayout()
        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.addItem("CT presets...")
        for name, level, width in CT_PRESETS:
            self.cmb_preset.addItem(f"{name} (WW {width} / WL {level})", (level, width))
        self.cmb_preset.activated.connect(self._on_preset)
        btn_reset = QtWidgets.QPushButton("Reset")
        btn_reset.clicked.connect(self._reset_window)
        row.addWidget(self.cmb_preset, 1)
        row.addWidget(btn_reset)
        form.addRow(row)
        self.chk_window_series = QtWidgets.QCheckBox("Apply to all slices of the series / volume")
        self.chk_window_series.setChecked(True)
        form.addRow(self.chk_window_series)
        return self.grp_window

    def _build_display_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("Mask display")
        form = QtWidgets.QFormLayout(group)
        self.chk_masks = QtWidgets.QCheckBox("Show masks in 2D")
        self.chk_masks.setChecked(True)
        self.chk_masks.toggled.connect(self._on_display_changed)
        self.sl_alpha = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.sl_alpha.setRange(5, 100)
        self.sl_alpha.setValue(45)
        self.sl_alpha.valueChanged.connect(self._on_display_changed)
        form.addRow(self.chk_masks)
        form.addRow("Opacity:", self.sl_alpha)
        self.chk_merge3d = QtWidgets.QCheckBox("3D: show all objects as one")
        self.chk_merge3d.toggled.connect(self._rebuild_3d)
        btn_camera = QtWidgets.QPushButton("Reset 3D view")
        btn_camera.clicked.connect(self.view3d.reset_camera)
        self.spin_gap = QtWidgets.QDoubleSpinBox()
        self.spin_gap.setRange(0.1, 1000.0)
        self.spin_gap.setDecimals(1)
        self.spin_gap.setValue(1.0)
        self.spin_gap.setSuffix(" px")
        self.spin_gap.setKeyboardTracking(False)
        self.spin_gap.setEnabled(False)
        self.spin_gap.setToolTip(
            "Distance between neighbouring images when stacking images that carry no pixel size (PNG, JPEG, ...).\n"
            "DICOM series and NIfTI volumes use the spacing recorded in the files."
        )
        self.spin_gap.valueChanged.connect(lambda _value: self._timer3d.start())
        form.addRow(self.chk_merge3d)
        form.addRow("3D: image spacing:", self.spin_gap)
        form.addRow(btn_camera)
        return group

    def _build_result_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("Results (current image)")
        vl = QtWidgets.QVBoxLayout(group)
        self.results = QtWidgets.QListWidget()
        self.results.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.results.setMinimumHeight(110)
        vl.addWidget(self.results, 1)
        row = QtWidgets.QHBoxLayout()
        btn_del = QtWidgets.QPushButton("Delete selected")
        btn_clear = QtWidgets.QPushButton("Clear this image")
        btn_clear_all = QtWidgets.QPushButton("Clear all images")
        btn_del.clicked.connect(self._delete_selected_results)
        btn_clear.clicked.connect(lambda: self._clear_results(False))
        btn_clear_all.clicked.connect(lambda: self._clear_results(True))
        for button in (btn_del, btn_clear, btn_clear_all):
            row.addWidget(button)
        vl.addLayout(row)
        return group

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("&File")
        menu.addAction("Open images...", QtGui.QKeySequence("Ctrl+O"), self.open_files_dialog)
        menu.addAction("Open folder...", QtGui.QKeySequence("Ctrl+Shift+O"), self.open_folder_dialog)
        menu.addAction("Save mask images...", QtGui.QKeySequence("Ctrl+S"), self.save_dialog)
        menu.addSeparator()
        menu.addAction("Close all images", self.close_all)
        menu.addAction("Exit", self.close)
        menu = self.menuBar().addMenu("&Model")
        menu.addAction("Set Hugging Face token...", self._set_token)
        menu.addAction("Set model location...", self._set_model_id)
        menu.addAction("Model information", self._model_info)
        menu = self.menuBar().addMenu("&Help")
        menu.addAction("How to use", lambda: QtWidgets.QMessageBox.information(self, "How to use", HELP_TEXT))
        menu.addAction(
            "About",
            lambda: QtWidgets.QMessageBox.about(self, APP_NAME, f"{APP_NAME} {__version__}\nInteractive segmentation with SAM3 (facebook/sam3)"),
        )

    # ------------------------------------------------------------------ helpers
    @property
    def current(self) -> ImageItem | None:
        return self.items[self.index] if 0 <= self.index < len(self.items) else None

    @property
    def busy(self) -> bool:
        return self.worker is not None

    def _status(self, text: str, timeout: int = 6000) -> None:
        self.statusBar().showMessage(text, timeout)

    @staticmethod
    def _list_text(item: ImageItem) -> str:
        return f"{item.name}  [{len(item.masks)}]" if item.masks else item.name

    def _refresh_list_entry(self, item: ImageItem) -> None:
        for row, it in enumerate(self.items):
            if it is item:
                self.list.item(row).setText(self._list_text(item))
                return

    def _rebuild_list(self) -> None:
        with QtCore.QSignalBlocker(self.list):
            self.list.clear()
            self.list.addItems([self._list_text(it) for it in self.items])
            self.list.setCurrentRow(self.index)

    # --------------------------------------------------------------- navigation
    def set_index(self, index: int) -> None:
        if not self.items:
            self.index = -1
        else:
            self.index = min(max(index, 0), len(self.items) - 1)
        with QtCore.QSignalBlocker(self.list):
            self.list.setCurrentRow(self.index)
        self._show_current()

    def step(self, delta: int) -> None:
        """Previous / next image. Prompts and results belong to each image, so they are kept."""
        if self.items:
            self.set_index(self.index + delta)

    def _on_row_changed(self, row: int) -> None:
        if row >= 0 and row != self.index:
            self.set_index(row)

    def _show_current(self) -> None:
        item = self.current
        self.canvas.set_item(item)
        self.lbl_pos.setText(f"{self.index + 1} / {len(self.items)}" if item else "No images")
        self._sync_window_controls()
        self._refresh_results()
        self._update_buttons()
        self._series = series_of(self.items, item)
        stack = stack_of(self.items, item)
        if [s.uid for s in stack] != [s.uid for s in self._stack]:
            self._stack = stack
            self.spin_gap.setEnabled(len(stack) >= 2 and not has_physical_spacing(stack))
            self._rebuild_3d()
        else:
            self.view3d.set_current(self._stack, item)

    def _update_buttons(self) -> None:
        item, n = self.current, len(self.items)
        idle = not self.busy
        self.btn_prev.setEnabled(item is not None and self.index > 0)
        self.btn_next.setEnabled(item is not None and self.index < n - 1)
        self.btn_copy_prev.setEnabled(idle and item is not None and self.index > 0)
        self.btn_copy_next.setEnabled(idle and item is not None and self.index < n - 1)
        self.btn_delete_box.setEnabled(item is not None)
        self.btn_run.setEnabled(idle and item is not None)
        self.btn_run_all.setEnabled(idle and n > 0)
        self.btn_run_3d.setEnabled(idle and item is not None)
        self.btn_save.setEnabled(idle and any(it.masks for it in self.items))
        self.lbl_boxes.setText(f"Boxes on this image: {len(item.boxes)}" if item else "")

    # -------------------------------------------------------------------- modes
    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        with QtCore.QSignalBlocker(self.mode_buttons[mode]):
            self.mode_buttons[mode].setChecked(True)
        self.stack.setCurrentIndex([MODE_AUTO, MODE_POINT, MODE_BOX, MODE_TEXT].index(mode))
        self.canvas.set_mode(mode)

    def _on_prompts_changed(self) -> None:
        self._update_buttons()

    def _next_object(self) -> None:
        item = self.current
        used = max((p.obj for p in item.points), default=0) if item else 0
        self.spin_object.setValue(used + 1)

    def _clear_points(self) -> None:
        if self.current is not None:
            self.current.points.clear()
            self.spin_object.setValue(1)
            self.canvas.viewport().update()

    def _clear_boxes(self) -> None:
        if self.current is not None:
            self.current.boxes.clear()
            self.canvas.selected_box = -1
            self.canvas.viewport().update()
            self._update_buttons()

    def copy_boxes_from(self, offset: int, replace: bool | None = None) -> int:
        """Copy the box prompts of the previous (-1) / next (+1) image to the current image."""
        dst = self.current
        j = self.index + offset
        if dst is None or not (0 <= j < len(self.items)):
            return 0
        src = self.items[j]
        which = "previous image" if offset < 0 else "next image"
        if not src.boxes:
            self._status(f"The {which} ({src.name}) has no bounding boxes")
            return 0
        if replace is None:
            replace = True
            if dst.boxes:
                box = QtWidgets.QMessageBox(self)
                box.setWindowTitle("Copy bounding boxes")
                box.setText(f"The current image already has {len(dst.boxes)} box(es).\nHow should the {len(src.boxes)} box(es) of the {which} be copied?")
                b_replace = box.addButton("Replace", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
                b_add = box.addButton("Add", QtWidgets.QMessageBox.ButtonRole.ActionRole)
                box.addButton("Cancel", QtWidgets.QMessageBox.ButtonRole.RejectRole)
                box.exec()
                if box.clickedButton() not in (b_replace, b_add):
                    return 0
                replace = box.clickedButton() is b_replace
        if self.mode != MODE_BOX:
            self._set_mode(MODE_BOX)
        n = copy_boxes(src, dst, replace)
        self.canvas.selected_box = -1
        self.canvas.viewport().update()
        self._update_buttons()
        if n < len(src.boxes):
            self._status(f"Copied {n} of {len(src.boxes)} box(es) from the {which} (boxes outside this image were skipped)")
        else:
            self._status(f"Copied {n} box(es) from the {which} ({src.name})")
        return n

    # ------------------------------------------------------------------- window
    def _sync_window_controls(self) -> None:
        item = self.current
        enabled = item is not None and item.has_window
        self.grp_window.setEnabled(enabled)
        # CT presets: DICOM CT, and NIfTI (which does not record the modality)
        self.cmb_preset.setEnabled(enabled and (item.unit == "HU" or file_ext(item.path) in NIFTI_EXTS))
        if not enabled:
            return
        vmin, vmax = item.value_range
        span = max(vmax - vmin, 1e-6)
        decimals = 0 if (item.data.dtype.kind in "iu" or span > 100) else 3
        # the width may usefully exceed the value range of this image (e.g. a lung window on a slice without bone)
        self.sl_ww.set_range(10.0**-decimals, max(2 * span, item.default_window[1], item.window_width), decimals)
        self.sl_wl.set_range(min(vmin, item.window_center), max(vmax, item.window_center), decimals)
        self.sl_ww.set_value(item.window_width)
        self.sl_wl.set_value(item.window_center)

    def _apply_window(self, center: float, width: float) -> None:
        item = self.current
        if item is None or not item.has_window:
            return
        targets = self._series if (self.chk_window_series.isChecked() and self._series) else [item]
        for it in targets:
            it.window_center, it.window_width = float(center), float(max(width, 1e-6))
        self.canvas.refresh_image()

    def _on_window_edited(self, _value: float) -> None:
        self._apply_window(self.sl_wl.value(), self.sl_ww.value())

    def _on_preset(self, row: int) -> None:
        data = self.cmb_preset.itemData(row)
        self.cmb_preset.setCurrentIndex(0)
        if data:
            self._apply_window(*data)
            self._sync_window_controls()

    def _reset_window(self) -> None:
        item = self.current
        if item is None or not item.has_window:
            return
        targets = self._series if (self.chk_window_series.isChecked() and self._series) else [item]
        for it in targets:
            it.window_center, it.window_width = it.default_window
        self.canvas.refresh_image()
        self._sync_window_controls()

    def _on_display_changed(self, *_args) -> None:
        self.canvas.show_masks = self.chk_masks.isChecked()
        self.canvas.overlay_alpha = self.sl_alpha.value() / 100.0
        self.canvas.refresh_overlay()

    def _on_hover(self, pos) -> None:
        item = self.current
        if pos is None or item is None:
            self.lbl_pixel.setText("")
            return
        x, y = pos
        value = item.data[y, x]
        if item.kind == "color":
            text = f"RGB ({int(value[0])}, {int(value[1])}, {int(value[2])})"
        else:
            text = f"{float(value):g} {item.unit}".strip()
        self.lbl_pixel.setText(f"x={x}  y={y}  {text}")

    # ------------------------------------------------------------------ results
    def _refresh_results(self) -> None:
        self.results.clear()
        item = self.current
        if item is None:
            return
        for m in item.masks:
            score = f"  score {m.score:.2f}" if m.score is not None else ""
            entry = QtWidgets.QListWidgetItem(f"#{m.label}  {m.source}{score}  {m.area} px")
            pix = QtGui.QPixmap(14, 14)
            pix.fill(QtGui.QColor(*color_for(m.label - 1)))
            entry.setIcon(QtGui.QIcon(pix))
            self.results.addItem(entry)

    def _masks_changed(self, items: list[ImageItem]) -> None:
        for it in items:
            self._refresh_list_entry(it)
        if any(it is self.current for it in items):
            self.canvas.refresh_overlay()
            self._refresh_results()
        if any(any(it is s for s in self._stack) for it in items):
            self._timer3d.start()
        self._update_buttons()

    def _delete_selected_results(self) -> None:
        item = self.current
        rows = sorted({i.row() for i in self.results.selectedIndexes()}, reverse=True)
        if item is None or not rows:
            return
        for row in rows:
            del item.masks[row]
        self._masks_changed([item])

    def _clear_results(self, everything: bool) -> None:
        targets = [it for it in (self.items if everything else [self.current]) if it is not None and it.masks]
        if not targets:
            return
        if everything:
            answer = QtWidgets.QMessageBox.question(
                self, "Clear results", f"Clear the segmentation results of {len(targets)} image(s)?"
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        for it in targets:
            it.masks = []
        self._masks_changed(targets)

    def _rebuild_3d(self, *_args) -> None:
        self._timer3d.stop()
        self.view3d.set_stack(
            self._stack, self.current, merge=self.chk_merge3d.isChecked(), image_gap=self.spin_gap.value()
        )

    # ------------------------------------------------------------- segmentation
    def run_segmentation(self, all_images: bool) -> None:
        if self.busy or self.current is None:
            return
        mode = self.mode
        targets = list(self.items) if all_images else [self.current]
        text = self.edit_text.text().strip()
        if mode == MODE_BOX:
            targets = [t for t in targets if t.boxes]
            if not targets:
                QtWidgets.QMessageBox.information(self, "Bounding box", "No bounding box has been drawn. Drag on the image to draw one.")
                return
        elif mode == MODE_POINT:
            targets = [t for t in targets if t.points]
            if not targets:
                QtWidgets.QMessageBox.information(self, "Point", "No points have been placed. Click on the image to place one.")
                return
        elif mode == MODE_TEXT and not text:
            QtWidgets.QMessageBox.information(self, "Text", "Enter a text prompt (a short English noun phrase).")
            return
        if all_images and mode in (MODE_BOX, MODE_POINT) and len(targets) < len(self.items):
            self._status(f"Processing the {len(targets)} of {len(self.items)} images that have prompts")

        # snapshot everything the worker needs: the user may keep editing while it runs
        jobs = [
            (it, it.window_center, it.window_width, [b.copy() for b in it.boxes],
             [PointPrompt(p.x, p.y, p.positive, p.obj) for p in it.points])
            for it in targets
        ]
        params = AutoParams(self.spin_grid.value(), self.spin_iou.value(), self.spin_stab.value())
        threshold = self.spin_text_thr.value()
        engine = self.engine
        append = self.chk_append.isChecked()

        def task(worker: Worker):
            if mode == MODE_TEXT:
                engine.ensure_concept(worker.progress.emit)
            else:
                engine.ensure_tracker(worker.progress.emit)
            done = 0
            for k, (item, center, width, boxes, points) in enumerate(jobs):
                if worker.cancelled:
                    break
                worker.progress.emit(f"Segmenting ({MODE_LABELS[mode]})... {k + 1} / {len(jobs)}: {item.name}")
                rgb = item.display_rgb(center, width)
                key = (item.uid, center, width) if item.has_window else (item.uid,)
                if mode == MODE_AUTO:
                    results = engine.segment_auto(rgb, params)
                elif mode == MODE_POINT:
                    results = engine.segment_points(rgb, points, cache_key=key)
                elif mode == MODE_BOX:
                    results = engine.segment_boxes(rgb, boxes, cache_key=key)
                    if not append:  # the object number of a mask is the number of its box
                        numbers = box_numbers(boxes)
                        by_number = [None] * max(numbers)
                        for number, result in zip(numbers, results):
                            by_number[number - 1] = result
                        results = by_number
                else:
                    results = engine.segment_text(rgb, text, threshold, cache_key=key)
                worker.itemDone.emit(item, results)
                done += 1
            return done, len(jobs), worker.cancelled

        self._start_worker(task, self._on_run_done, append)

    def _start_worker(self, task, on_done, append: bool) -> None:
        self._found = 0
        self._append = append
        self.worker = Worker(task, self)
        self.worker.progress.connect(lambda s: self.statusBar().showMessage(s))
        self.worker.itemDone.connect(self._on_item_done)
        self.worker.sliceDone.connect(self._on_slice_done)
        self.worker.done.connect(on_done)
        self.worker.failed.connect(self._on_run_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self._set_busy(True)
        self.worker.start()

    # ---------------------------------------------------------- 3D segmentation
    def run_3d_segmentation(self) -> None:
        """Segment the current image with its boxes and follow the objects through the neighbouring images."""
        item = self.current
        if self.busy or item is None:
            return
        if not item.boxes:
            QtWidgets.QMessageBox.information(self, "3D segmentation", "No bounding box has been drawn. Drag on the image to draw one.")
            return
        stack = stack_of(self.items, item)
        if len(stack) < 2:
            QtWidgets.QMessageBox.information(
                self, "3D segmentation",
                "3D segmentation needs two or more images of the same size (e.g. a DICOM series or a NIfTI volume).",
            )
            return
        append = self.chk_append.isChecked()
        # object numbers: boxes that carry a number keep it (the object is redone); with "add", boxes
        # drawn by hand get numbers that no mask of the stack uses yet
        reserved = {m.label for it in stack for m in it.masks} if append else ()
        numbers = box_numbers(item.boxes, reserved)
        for box, number in zip(item.boxes, numbers):
            box.obj = number
        self.canvas.viewport().update()
        prompts = {number: box.copy() for number, box in zip(numbers, item.boxes)}
        params = PropagationParams(
            margin=float(self.spin_margin.value()), min_area=self.spin_min_area.value(),
            remove_area=self.spin_remove.value(), direction=self.cmb_direction.currentData(),
        )
        windows = {it.uid: (it.window_center, it.window_width) for it in stack}  # snapshot: the user may keep editing
        start = next(i for i, it in enumerate(stack) if it is item)
        engine = self.engine

        def task(worker: Worker):
            engine.ensure_tracker(worker.progress.emit)
            count = 0

            def segment(it: ImageItem, boxes):
                nonlocal count
                count += 1
                worker.progress.emit(f"3D segmentation... image {count}: {it.name}")
                center, width = windows[it.uid]
                key = (it.uid, center, width) if it.has_window else (it.uid,)
                return engine.segment_boxes(it.display_rgb(center, width), boxes, cache_key=key)

            return propagate_boxes(
                stack, start, prompts, segment, params, on_slice=worker.sliceDone.emit, cancelled=lambda: worker.cancelled
            )

        self._labels3d = set(numbers)
        self._start_worker(task, self._on_3d_done, append)

    def _on_slice_done(self, item: ImageItem, masks, boxes) -> None:
        """One image of a 3D segmentation is finished: store its masks and the boxes that were used."""
        if not any(item is it for it in self.items):  # the image was closed meanwhile
            return
        labels = self._labels3d
        self._found += apply_object_masks(item, masks, labels, keep_others=self._append)
        if boxes is not None:  # not the start image, whose boxes are the user's
            kept = []
            if self._append:  # keep the boxes of the other objects, with their numbers
                for box, number in zip(item.boxes, box_numbers(item.boxes)):
                    if number not in labels:
                        box.obj = number
                        kept.append(box)
            item.boxes = kept + [BoxPrompt(b.x1, b.y1, b.x2, b.y2, obj=label) for label, b in sorted(boxes.items())]
            if item is self.current:
                self.canvas.prompts_replaced()
        self._masks_changed([item])

    def _on_3d_done(self, result) -> None:
        head = "cancelled" if result.cancelled else "done"
        objects = ", ".join(f"#{label}: {len(indices)} image(s)" for label, indices in result.extent.items())
        self._status(
            f"3D segmentation {head}: {result.processed} image(s) segmented; masks kept for {objects}; "
            f"{result.removed} small region(s) removed ({self.engine.device_label()})", 20000,
        )
        if not result.cancelled and not any(result.extent.values()):
            QtWidgets.QMessageBox.information(
                self, "3D segmentation",
                "No mask larger than the stop area was found on this image. Adjust the box, "
                "or lower the stop area or the size of the regions to remove.",
            )

    def _set_busy(self, busy: bool) -> None:
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(busy)
        self._update_buttons()

    def _cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancelled = True
            self.btn_cancel.setEnabled(False)
            self.statusBar().showMessage("Cancelling... (stops after the image being processed)")

    def _on_item_done(self, item: ImageItem, results) -> None:
        if not any(item is it for it in self.items):  # the image was closed meanwhile
            return
        self._found += apply_results(item, results, append=self._append)
        self._masks_changed([item])

    def _on_run_done(self, result) -> None:
        done, total, cancelled = result
        head = "Cancelled" if cancelled else "Done"
        self._status(f"{head}: {done} / {total} image(s) processed, {self._found} mask(s) found ({self.engine.device_label()})", 15000)
        if not cancelled and self._found == 0:
            QtWidgets.QMessageBox.information(self, "Segmentation", "No masks were found. Try other prompts or thresholds.")

    def _on_run_failed(self, message: str) -> None:
        self.statusBar().showMessage("Segmentation failed", 10000)
        QtWidgets.QMessageBox.critical(self, "Segmentation failed", message)

    def _on_worker_finished(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self._set_busy(False)

    # ---------------------------------------------------------------- open/save
    def open_files_dialog(self) -> None:
        start = str(self.settings.value("last_dir", ""))
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Open images (multiple files can be selected)", start, FILE_FILTER)
        if paths:
            self.settings.setValue("last_dir", os.path.dirname(paths[0]))
            self.open_paths(paths)

    def open_folder_dialog(self) -> None:
        start = str(self.settings.value("last_dir", ""))
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Open folder (DICOM series, image sequence, ...)", start)
        if path:
            self.settings.setValue("last_dir", path)
            self.open_paths([path])

    def open_paths(self, paths) -> int:
        """Add image / DICOM files (or folders) to the list. Returns the number of images added."""
        loaded = {os.path.normcase(os.path.abspath(it.path)) for it in self.items}
        files = [p for p in expand_paths(paths) if os.path.normcase(p) not in loaded]
        if not files:
            self._status("No new images to load")
            return 0
        dialog = QtWidgets.QProgressDialog("Loading images...", "Cancel", 0, len(files), self)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(500)

        def progress(done: int, total: int):
            dialog.setValue(done)
            QtWidgets.QApplication.processEvents()
            return not dialog.wasCanceled()

        new_items, errors = load_paths(files, progress)
        dialog.setValue(len(files))
        if new_items:
            first = new_items[0]
            self.items = sort_items(self.items + new_items)
            assign_unique_names(self.items)
            self.index = next(i for i, it in enumerate(self.items) if it is first)  # show the first new image
            self._rebuild_list()
            self._show_current()
        if errors:
            lines = [f"{os.path.basename(p)}: {msg}" for p, msg in errors[:10]]
            more = f"\n... and {len(errors) - 10} more" if len(errors) > 10 else ""
            QtWidgets.QMessageBox.warning(
                self, "Files that could not be loaded",
                f"{len(errors)} file(s) could not be loaded.\n\n" + "\n".join(lines) + more,
            )
        self._status(f"Loaded {len(new_items)} image(s)" + (f" ({len(errors)} failed)" if errors else ""))
        return len(new_items)

    def close_all(self) -> None:
        if self.busy:
            return
        if any(it.masks for it in self.items):
            answer = QtWidgets.QMessageBox.question(self, "Close all images", "Segmentation results that have not been saved will be lost. Close all images?")
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.items = []
        self.index = -1
        self._rebuild_list()
        self._show_current()

    def save_dialog(self) -> None:
        if self.busy:
            return
        if not any(it.masks for it in self.items):
            QtWidgets.QMessageBox.information(self, "Save", "There are no segmentation results to save.")
            return
        current = self.current
        default_dir = str(self.settings.value("out_dir", "")) or os.path.join(os.path.dirname(self.items[0].path), "masks")
        dialog = SaveDialog(self, default_dir, bool(current and current.masks))
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        out_dir, options, only_current = dialog.values()
        if not out_dir:
            QtWidgets.QMessageBox.warning(self, "Save", "Specify the output folder.")
            return
        if not (options.binary or options.label or options.per_object or options.overlay):
            QtWidgets.QMessageBox.warning(self, "Save", "Select at least one kind of file to save.")
            return
        self.save_masks(out_dir, options, [current] if only_current else None)

    def save_masks(self, out_dir: str, options: SaveOptions, only: list[ImageItem] | None = None, confirm: bool = True) -> list[str]:
        """Write mask images into ``out_dir`` (asks before overwriting existing files)."""
        plan = planned_files(self.items, options, only)
        existing = [name for _, _, name, _ in plan if os.path.exists(os.path.join(out_dir, name))]
        if existing and confirm:
            answer = QtWidgets.QMessageBox.question(
                self, "Confirm overwrite",
                f"{len(existing)} file(s) with the same name already exist in the output folder (e.g. {existing[0]}).\nOverwrite them?",
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return []
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            written, skipped = save_items(self.items, out_dir, options, only=only)
        except OSError as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, "Saving failed", f"{out_dir}\n\n{type(exc).__name__}: {exc}")
            return []
        QtWidgets.QApplication.restoreOverrideCursor()
        self.settings.setValue("out_dir", out_dir)
        note = f" ({skipped} image(s) without masks were skipped)" if skipped else ""
        self._status(f"Saved {len(written)} file(s) to {out_dir}{note}", 15000)
        if confirm:
            QtWidgets.QMessageBox.information(self, "Saved", f"Saved {len(written)} file(s).{note}\n\n{out_dir}")
        return written

    # -------------------------------------------------------------------- model
    def _set_token(self) -> None:
        token, ok = QtWidgets.QInputDialog.getText(
            self, "Hugging Face token",
            "Enter an access token (Read) of an account that has been granted access to facebook/sam3.\n"
            "The token is saved in the Hugging Face settings folder of this PC.",
            QtWidgets.QLineEdit.EchoMode.Password,
        )
        if not ok or not token.strip():
            return
        try:
            from huggingface_hub import login

            login(token=token.strip())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "The token could not be saved", f"{type(exc).__name__}: {exc}")
            return
        self._status("Hugging Face token saved")

    def _set_model_id(self) -> None:
        if self.busy:
            return
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Model location",
            "Enter a Hugging Face model ID, or the folder of a downloaded model.",
            text=self.engine.model_id,
        )
        text = text.strip()
        if ok and text and text != self.engine.model_id:
            self.engine.unload()
            self.engine.model_id = text
            self.settings.setValue("model_id", text)
            self._status(f"Model changed to {text} (it is loaded when the next segmentation is run)")

    def _model_info(self) -> None:
        loaded = [n for n, m in (("point / box / automatic", self.engine.tracker), ("text", self.engine.concept)) if m is not None]
        QtWidgets.QMessageBox.information(
            self, "Model information",
            f"Model: {self.engine.model_id}\nDevice: {self.engine.device_label()}\n"
            f"Loaded: {', '.join(loaded) if loaded else 'none (loaded when the first segmentation is run)'}",
        )

    # ------------------------------------------------------------------- events
    def dragEnterEvent(self, event: QtGui.QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.open_paths(paths)

    def closeEvent(self, event: QtGui.QCloseEvent):
        if self.worker is not None:
            self.worker.cancelled = True
            self.statusBar().showMessage("Waiting for the running segmentation to finish...")
            self.worker.wait()
        super().closeEvent(event)


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    QtCore.QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    window.show()
    paths = [a for a in argv[1:] if os.path.exists(a)]
    if paths:
        window.open_paths(paths)
    return app.exec()
