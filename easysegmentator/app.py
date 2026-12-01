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
    COLOR_EXTS, DICOM_EXTS, NIFTI_EXTS, ImageItem, PointPrompt, assign_unique_names, color_for, expand_paths, file_ext,
    load_paths, sort_items,
)
from .ops import apply_results, copy_boxes, series_of, stack_of
from .view3d import View3D
from .volume import has_physical_spacing

FILE_FILTER = (
    "画像 / DICOM / NIfTI (" + " ".join(f"*{e}" for e in sorted(COLOR_EXTS | DICOM_EXTS | NIFTI_EXTS))
    + ");;すべてのファイル (*)"
)
CT_PRESETS = [("脳", 40, 80), ("縦隔", 40, 400), ("腹部", 50, 350), ("肺", -600, 1500), ("骨", 400, 1800)]  # WL, WW
MODE_LABELS = {MODE_AUTO: "全自動", MODE_POINT: "Point", MODE_BOX: "Bounding box", MODE_TEXT: "Text"}
HELP_TEXT = """<b>画像の切り替え</b><br>
Previous Image / Next Image ボタン、PageUp / PageDown、Ctrl + ホイール、または左の一覧をクリック<br><br>
<b>2D 表示</b><br>
ホイール: 拡大・縮小 ／ 中ボタンドラッグ: 移動（全自動・Text モードでは左ドラッグでも移動）<br><br>
<b>Bounding box モード</b><br>
ドラッグ: 新しい box を入力<br>
box の辺・角をドラッグ: その辺・角の位置を変更<br>
Shift + box 内をドラッグ: box 全体を移動<br>
クリック: box を選択 ／ 右クリック・Delete: box を削除<br>
box は画像ごとに保持され、画像を切り替えても消えません。<br>
「前の画像からコピー」「次の画像からコピー」で隣の画像の box を現在の画像にコピーできます。<br><br>
<b>Point モード</b><br>
左クリック: 対象（＋） ／ 右クリック: 対象外（−） ／ Ctrl + クリック: 点を削除<br>
同じオブジェクト番号の点が 1 つのマスクになります。<br><br>
<b>Text モード</b><br>
英語の短い名詞句（例: liver, red car）を入力して実行すると、一致するすべての物体を抽出します。<br><br>
<b>表示条件（DICOM / NIfTI など）</b><br>
Window Width (WW) / Window Level (WL) を変更できます。SAM3 には表示中の濃淡に変換した画像が入力されます。<br><br>
<b>3D 表示</b><br>
読み込んだ画像のマスクを一覧の順に積み上げて表示します。DICOM シリーズ・NIfTI ボリュームはそのスライスを、
それ以外は表示中の画像と同じ大きさの画像を積み上げます（間隔は「3D: 画像の間隔」で指定）。<br>
左ドラッグ: 回転 ／ ホイール: 拡大・縮小 ／ 中ボタンドラッグ: 移動"""


class Worker(QtCore.QThread):
    """Runs ``fn(worker)`` in a background thread."""

    progress = QtCore.Signal(str)
    itemDone = QtCore.Signal(object, object)  # ImageItem, list[MaskResult | None]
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
                text = "メモリが不足しました。他のアプリケーションを終了するか、全自動モードの点数を減らしてください。\n\n" + text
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
        self.setWindowTitle("マスク画像を保存")
        self.setMinimumWidth(560)
        form = QtWidgets.QVBoxLayout(self)

        row = QtWidgets.QHBoxLayout()
        self.edit_dir = QtWidgets.QLineEdit(out_dir)
        browse = QtWidgets.QPushButton("参照…")
        browse.clicked.connect(self._browse)
        row.addWidget(QtWidgets.QLabel("保存先フォルダ:"))
        row.addWidget(self.edit_dir, 1)
        row.addWidget(browse)
        form.addLayout(row)

        target = QtWidgets.QGroupBox("対象")
        tl = QtWidgets.QVBoxLayout(target)
        self.rad_all = QtWidgets.QRadioButton("マスクのあるすべての画像")
        self.rad_current = QtWidgets.QRadioButton("現在表示中の画像のみ")
        self.rad_current.setEnabled(current_has_masks)
        self.rad_all.setChecked(True)
        tl.addWidget(self.rad_all)
        tl.addWidget(self.rad_current)
        form.addWidget(target)

        kinds = QtWidgets.QGroupBox("保存する画像（PNG）")
        kl = QtWidgets.QVBoxLayout(kinds)
        self.chk_binary = QtWidgets.QCheckBox("2値マスク  <画像名>_mask.png（全オブジェクト: 255 / 背景: 0）")
        self.chk_label = QtWidgets.QCheckBox("ラベル画像  <画像名>_label.png（画素値 = オブジェクト番号 / 背景: 0）")
        self.chk_object = QtWidgets.QCheckBox("オブジェクト別マスク  <画像名>_objNNN.png（オブジェクトごとに 1 枚）")
        self.chk_overlay = QtWidgets.QCheckBox("重ね合わせ画像  <画像名>_overlay.png（表示中の画像にマスクを着色）")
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
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "保存先フォルダ", self.edit_dir.text())
        if path:
            self.edit_dir.setText(path)

    def values(self) -> tuple[str, SaveOptions, bool]:
        options = SaveOptions(
            binary=self.chk_binary.isChecked(), label=self.chk_label.isChecked(),
            per_object=self.chk_object.isChecked(), overlay=self.chk_overlay.isChecked(),
        )
        return self.edit_dir.text().strip(), options, self.rad_current.isChecked()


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
        self.btn_open = QtWidgets.QPushButton("画像を開く…")
        self.btn_open_dir = QtWidgets.QPushButton("フォルダを開く…")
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
        box2d = self._titled("2D 表示（セグメンテーション操作）", self.canvas)
        box3d = self._titled("3D 表示（各画像のマスクを積み上げ）", self.view3d)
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
        self.btn_save = QtWidgets.QPushButton("マスク画像を保存…")
        self.btn_save.setMinimumHeight(34)
        self.btn_save.clicked.connect(self.save_dialog)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 4, 4)
        rl.addWidget(scroll, 1)
        rl.addWidget(self.btn_save)  # outside the scroll area: always visible
        right.setMinimumWidth(380)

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
        group = QtWidgets.QGroupBox("セグメンテーション（SAM3）")
        gl = QtWidgets.QVBoxLayout(group)
        row = QtWidgets.QHBoxLayout()
        self.mode_buttons: dict[str, QtWidgets.QRadioButton] = {}
        for mode in (MODE_AUTO, MODE_POINT, MODE_BOX, MODE_TEXT):
            button = QtWidgets.QRadioButton(MODE_LABELS[mode])
            button.toggled.connect(lambda on, m=mode: on and self._set_mode(m))
            self.mode_buttons[mode] = button
            row.addWidget(button)
        gl.addLayout(row)
        self.stack = QtWidgets.QStackedWidget()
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
        form.addRow("格子点数（1 辺）:", self.spin_grid)
        form.addRow("IoU 予測しきい値:", self.spin_iou)
        form.addRow("安定度しきい値:", self.spin_stab)
        form.addRow(self._hint("画像全体に格子状の点を置き、見つかった物体をすべて抽出します。"))
        self.stack.addWidget(page)

        # point
        page = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        self.spin_object = QtWidgets.QSpinBox()
        self.spin_object.setRange(1, 999)
        self.spin_object.valueChanged.connect(lambda v: setattr(self.canvas, "current_object", v))
        btn_new_object = QtWidgets.QPushButton("次のオブジェクト")
        btn_new_object.clicked.connect(self._next_object)
        row.addWidget(QtWidgets.QLabel("オブジェクト番号:"))
        row.addWidget(self.spin_object)
        row.addWidget(btn_new_object)
        vl.addLayout(row)
        btn_clear_points = QtWidgets.QPushButton("点をすべて消去")
        btn_clear_points.clicked.connect(self._clear_points)
        vl.addWidget(btn_clear_points)
        vl.addWidget(self._hint("左クリック: 対象（＋） ／ 右クリック: 対象外（−） ／ Ctrl + クリック: 点を削除"))
        self.stack.addWidget(page)

        # bounding box
        page = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(page)
        row = QtWidgets.QHBoxLayout()
        self.btn_copy_prev = QtWidgets.QPushButton("前の画像からコピー")
        self.btn_copy_next = QtWidgets.QPushButton("次の画像からコピー")
        self.btn_copy_prev.setToolTip("前の画像に入力済みの bounding box を、現在表示中の画像にコピーします")
        self.btn_copy_next.setToolTip("次の画像に入力済みの bounding box を、現在表示中の画像にコピーします")
        self.btn_copy_prev.clicked.connect(lambda: self.copy_boxes_from(-1))
        self.btn_copy_next.clicked.connect(lambda: self.copy_boxes_from(1))
        row.addWidget(self.btn_copy_prev)
        row.addWidget(self.btn_copy_next)
        vl.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.btn_delete_box = QtWidgets.QPushButton("選択中の box を削除")
        self.btn_delete_box.clicked.connect(self.canvas.delete_selected_box)
        btn_clear_boxes = QtWidgets.QPushButton("box をすべて消去")
        btn_clear_boxes.clicked.connect(self._clear_boxes)
        row.addWidget(self.btn_delete_box)
        row.addWidget(btn_clear_boxes)
        vl.addLayout(row)
        self.lbl_boxes = QtWidgets.QLabel("")
        vl.addWidget(self.lbl_boxes)
        vl.addWidget(self._hint("ドラッグ: 入力 ／ 辺・角をドラッグ: 位置を変更 ／ Shift + ドラッグ: 移動 ／ 右クリック: 削除"))
        self.stack.addWidget(page)

        # text
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)
        self.edit_text = QtWidgets.QLineEdit()
        self.edit_text.setPlaceholderText("例: liver, kidney, red car")
        self.edit_text.returnPressed.connect(lambda: self.run_segmentation(False))
        self.spin_text_thr = QtWidgets.QDoubleSpinBox()
        self.spin_text_thr.setRange(0.0, 1.0)
        self.spin_text_thr.setSingleStep(0.05)
        self.spin_text_thr.setValue(0.5)
        form.addRow("テキスト:", self.edit_text)
        form.addRow("検出しきい値:", self.spin_text_thr)
        form.addRow(self._hint("英語の短い名詞句で指定します。一致する物体をすべて抽出します。"))
        self.stack.addWidget(page)

        self.chk_append = QtWidgets.QCheckBox("既存の結果に追加する（オフ: 置き換え）")
        gl.addWidget(self.chk_append)
        row = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("実行（現在の画像）")
        self.btn_run_all = QtWidgets.QPushButton("実行（すべての画像）")
        self.btn_run.setShortcut(QtGui.QKeySequence("F5"))
        self.btn_run.clicked.connect(lambda: self.run_segmentation(False))
        self.btn_run_all.clicked.connect(lambda: self.run_segmentation(True))
        row.addWidget(self.btn_run)
        row.addWidget(self.btn_run_all)
        gl.addLayout(row)
        self.btn_cancel = QtWidgets.QPushButton("中止")
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_cancel.setVisible(False)
        gl.addWidget(self.btn_cancel)
        return group

    def _build_window_group(self) -> QtWidgets.QGroupBox:
        self.grp_window = QtWidgets.QGroupBox("表示条件（Window）")
        form = QtWidgets.QFormLayout(self.grp_window)
        self.sl_ww = FloatSlider()
        self.sl_wl = FloatSlider()
        self.sl_ww.valueChanged.connect(self._on_window_edited)
        self.sl_wl.valueChanged.connect(self._on_window_edited)
        form.addRow("Window Width (WW):", self.sl_ww)
        form.addRow("Window Level (WL):", self.sl_wl)
        row = QtWidgets.QHBoxLayout()
        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.addItem("CT プリセット…")
        for name, level, width in CT_PRESETS:
            self.cmb_preset.addItem(f"{name} (WW {width} / WL {level})", (level, width))
        self.cmb_preset.activated.connect(self._on_preset)
        btn_reset = QtWidgets.QPushButton("初期値に戻す")
        btn_reset.clicked.connect(self._reset_window)
        row.addWidget(self.cmb_preset, 1)
        row.addWidget(btn_reset)
        form.addRow(row)
        self.chk_window_series = QtWidgets.QCheckBox("同じシリーズ / ボリュームの全スライスに適用")
        self.chk_window_series.setChecked(True)
        form.addRow(self.chk_window_series)
        return self.grp_window

    def _build_display_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("マスク表示")
        form = QtWidgets.QFormLayout(group)
        self.chk_masks = QtWidgets.QCheckBox("2D にマスクを表示")
        self.chk_masks.setChecked(True)
        self.chk_masks.toggled.connect(self._on_display_changed)
        self.sl_alpha = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.sl_alpha.setRange(5, 100)
        self.sl_alpha.setValue(45)
        self.sl_alpha.valueChanged.connect(self._on_display_changed)
        form.addRow(self.chk_masks)
        form.addRow("不透明度:", self.sl_alpha)
        self.chk_merge3d = QtWidgets.QCheckBox("3D: 全オブジェクトを 1 つにまとめて表示")
        self.chk_merge3d.toggled.connect(self._rebuild_3d)
        btn_camera = QtWidgets.QPushButton("3D 視点をリセット")
        btn_camera.clicked.connect(self.view3d.reset_camera)
        self.spin_gap = QtWidgets.QDoubleSpinBox()
        self.spin_gap.setRange(0.1, 1000.0)
        self.spin_gap.setDecimals(1)
        self.spin_gap.setValue(1.0)
        self.spin_gap.setSuffix(" 画素")
        self.spin_gap.setKeyboardTracking(False)
        self.spin_gap.setEnabled(False)
        self.spin_gap.setToolTip(
            "画素の大きさの情報を持たない画像（PNG / JPEG など）を積み上げるときの、隣り合う画像の間隔です。\n"
            "DICOM シリーズと NIfTI ではファイルに記録された間隔を使います。"
        )
        self.spin_gap.valueChanged.connect(lambda _value: self._timer3d.start())
        form.addRow(self.chk_merge3d)
        form.addRow("3D: 画像の間隔:", self.spin_gap)
        form.addRow(btn_camera)
        return group

    def _build_result_group(self) -> QtWidgets.QGroupBox:
        group = QtWidgets.QGroupBox("結果（現在の画像）")
        vl = QtWidgets.QVBoxLayout(group)
        self.results = QtWidgets.QListWidget()
        self.results.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.results.setMinimumHeight(110)
        vl.addWidget(self.results, 1)
        row = QtWidgets.QHBoxLayout()
        btn_del = QtWidgets.QPushButton("選択を削除")
        btn_clear = QtWidgets.QPushButton("この画像を消去")
        btn_clear_all = QtWidgets.QPushButton("全画像を消去")
        btn_del.clicked.connect(self._delete_selected_results)
        btn_clear.clicked.connect(lambda: self._clear_results(False))
        btn_clear_all.clicked.connect(lambda: self._clear_results(True))
        for button in (btn_del, btn_clear, btn_clear_all):
            row.addWidget(button)
        vl.addLayout(row)
        return group

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("ファイル(&F)")
        menu.addAction("画像を開く…", QtGui.QKeySequence("Ctrl+O"), self.open_files_dialog)
        menu.addAction("フォルダを開く…", QtGui.QKeySequence("Ctrl+Shift+O"), self.open_folder_dialog)
        menu.addAction("マスク画像を保存…", QtGui.QKeySequence("Ctrl+S"), self.save_dialog)
        menu.addSeparator()
        menu.addAction("すべての画像を閉じる", self.close_all)
        menu.addAction("終了", self.close)
        menu = self.menuBar().addMenu("モデル(&M)")
        menu.addAction("Hugging Face トークンを設定…", self._set_token)
        menu.addAction("モデルの場所を指定…", self._set_model_id)
        menu.addAction("モデル情報", self._model_info)
        menu = self.menuBar().addMenu("ヘルプ(&H)")
        menu.addAction("操作方法", lambda: QtWidgets.QMessageBox.information(self, "操作方法", HELP_TEXT))
        menu.addAction(
            "バージョン情報",
            lambda: QtWidgets.QMessageBox.about(self, APP_NAME, f"{APP_NAME} {__version__}\nSAM3 (facebook/sam3) による対話的セグメンテーション"),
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
        self.lbl_pos.setText(f"{self.index + 1} / {len(self.items)}" if item else "画像がありません")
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
        self.btn_save.setEnabled(idle and any(it.masks for it in self.items))
        self.lbl_boxes.setText(f"この画像の box: {len(item.boxes)} 個" if item else "")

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
        which = "前の画像" if offset < 0 else "次の画像"
        if not src.boxes:
            self._status(f"{which}（{src.name}）には bounding box がありません")
            return 0
        if replace is None:
            replace = True
            if dst.boxes:
                box = QtWidgets.QMessageBox(self)
                box.setWindowTitle("bounding box のコピー")
                box.setText(f"現在の画像には既に {len(dst.boxes)} 個の box があります。\n{which}の box {len(src.boxes)} 個をどのようにコピーしますか？")
                b_replace = box.addButton("置き換える", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
                b_add = box.addButton("追加する", QtWidgets.QMessageBox.ButtonRole.ActionRole)
                box.addButton("キャンセル", QtWidgets.QMessageBox.ButtonRole.RejectRole)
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
            self._status(f"{which}から {n} / {len(src.boxes)} 個の box をコピーしました（画像の外にある box は除外）")
        else:
            self._status(f"{which}（{src.name}）から {n} 個の box をコピーしました")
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
                self, "結果の消去", f"{len(targets)} 枚の画像のセグメンテーション結果をすべて消去しますか？"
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
                QtWidgets.QMessageBox.information(self, "Bounding box", "bounding box が入力されていません。画像上をドラッグして入力してください。")
                return
        elif mode == MODE_POINT:
            targets = [t for t in targets if t.points]
            if not targets:
                QtWidgets.QMessageBox.information(self, "Point", "点が入力されていません。画像上をクリックして入力してください。")
                return
        elif mode == MODE_TEXT and not text:
            QtWidgets.QMessageBox.information(self, "Text", "テキストを入力してください（英語の短い名詞句）。")
            return
        if all_images and mode in (MODE_BOX, MODE_POINT) and len(targets) < len(self.items):
            self._status(f"プロンプトのある {len(targets)} / {len(self.items)} 枚を処理します")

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
                worker.progress.emit(f"セグメンテーション中（{MODE_LABELS[mode]}）… {k + 1} / {len(jobs)}: {item.name}")
                rgb = item.display_rgb(center, width)
                key = (item.uid, center, width) if item.has_window else (item.uid,)
                if mode == MODE_AUTO:
                    results = engine.segment_auto(rgb, params)
                elif mode == MODE_POINT:
                    results = engine.segment_points(rgb, points, cache_key=key)
                elif mode == MODE_BOX:
                    results = engine.segment_boxes(rgb, boxes, cache_key=key)
                else:
                    results = engine.segment_text(rgb, text, threshold, cache_key=key)
                worker.itemDone.emit(item, results)
                done += 1
            return done, len(jobs), worker.cancelled

        self._found = 0
        self._append = append
        self.worker = Worker(task, self)
        self.worker.progress.connect(lambda s: self.statusBar().showMessage(s))
        self.worker.itemDone.connect(self._on_item_done)
        self.worker.done.connect(self._on_run_done)
        self.worker.failed.connect(self._on_run_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self._set_busy(True)
        self.worker.start()

    def _set_busy(self, busy: bool) -> None:
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(busy)
        self._update_buttons()

    def _cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancelled = True
            self.btn_cancel.setEnabled(False)
            self.statusBar().showMessage("中止しています…（処理中の画像が終わると停止します）")

    def _on_item_done(self, item: ImageItem, results) -> None:
        if not any(item is it for it in self.items):  # the image was closed meanwhile
            return
        self._found += apply_results(item, results, append=self._append)
        self._masks_changed([item])

    def _on_run_done(self, result) -> None:
        done, total, cancelled = result
        head = "中止しました" if cancelled else "完了"
        self._status(f"{head}: {done} / {total} 枚を処理、{self._found} 個のマスクを取得（{self.engine.device_label()}）", 15000)
        if not cancelled and self._found == 0:
            QtWidgets.QMessageBox.information(self, "セグメンテーション", "マスクは得られませんでした。プロンプトやしきい値を変更してお試しください。")

    def _on_run_failed(self, message: str) -> None:
        self.statusBar().showMessage("セグメンテーションに失敗しました", 10000)
        QtWidgets.QMessageBox.critical(self, "セグメンテーションに失敗しました", message)

    def _on_worker_finished(self) -> None:
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self._set_busy(False)

    # ---------------------------------------------------------------- open/save
    def open_files_dialog(self) -> None:
        start = str(self.settings.value("last_dir", ""))
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "画像を開く（複数選択可）", start, FILE_FILTER)
        if paths:
            self.settings.setValue("last_dir", os.path.dirname(paths[0]))
            self.open_paths(paths)

    def open_folder_dialog(self) -> None:
        start = str(self.settings.value("last_dir", ""))
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "フォルダを開く（DICOM シリーズ、連番画像など）", start)
        if path:
            self.settings.setValue("last_dir", path)
            self.open_paths([path])

    def open_paths(self, paths) -> int:
        """Add image / DICOM files (or folders) to the list. Returns the number of images added."""
        loaded = {os.path.normcase(os.path.abspath(it.path)) for it in self.items}
        files = [p for p in expand_paths(paths) if os.path.normcase(p) not in loaded]
        if not files:
            self._status("新しく読み込む画像はありません")
            return 0
        dialog = QtWidgets.QProgressDialog("画像を読み込み中…", "中止", 0, len(files), self)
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
            more = f"\n… ほか {len(errors) - 10} 件" if len(errors) > 10 else ""
            QtWidgets.QMessageBox.warning(
                self, "読み込めなかったファイル",
                f"{len(errors)} 個のファイルを読み込めませんでした。\n\n" + "\n".join(lines) + more,
            )
        self._status(f"{len(new_items)} 枚の画像を読み込みました" + (f"（失敗 {len(errors)} 件）" if errors else ""))
        return len(new_items)

    def close_all(self) -> None:
        if self.busy:
            return
        if any(it.masks for it in self.items):
            answer = QtWidgets.QMessageBox.question(self, "すべての画像を閉じる", "保存していないセグメンテーション結果は失われます。閉じますか？")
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
            QtWidgets.QMessageBox.information(self, "保存", "保存するセグメンテーション結果がありません。")
            return
        current = self.current
        default_dir = str(self.settings.value("out_dir", "")) or os.path.join(os.path.dirname(self.items[0].path), "masks")
        dialog = SaveDialog(self, default_dir, bool(current and current.masks))
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        out_dir, options, only_current = dialog.values()
        if not out_dir:
            QtWidgets.QMessageBox.warning(self, "保存", "保存先フォルダを指定してください。")
            return
        if not (options.binary or options.label or options.per_object or options.overlay):
            QtWidgets.QMessageBox.warning(self, "保存", "保存する画像の種類を 1 つ以上選択してください。")
            return
        self.save_masks(out_dir, options, [current] if only_current else None)

    def save_masks(self, out_dir: str, options: SaveOptions, only: list[ImageItem] | None = None, confirm: bool = True) -> list[str]:
        """Write mask images into ``out_dir`` (asks before overwriting existing files)."""
        plan = planned_files(self.items, options, only)
        existing = [name for _, _, name, _ in plan if os.path.exists(os.path.join(out_dir, name))]
        if existing and confirm:
            answer = QtWidgets.QMessageBox.question(
                self, "上書きの確認",
                f"保存先に同じ名前のファイルが {len(existing)} 個あります（例: {existing[0]}）。\n上書きしますか？",
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return []
        QtWidgets.QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            written, skipped = save_items(self.items, out_dir, options, only=only)
        except OSError as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, "保存に失敗しました", f"{out_dir}\n\n{type(exc).__name__}: {exc}")
            return []
        QtWidgets.QApplication.restoreOverrideCursor()
        self.settings.setValue("out_dir", out_dir)
        note = f"（マスクのない {skipped} 枚は対象外）" if skipped else ""
        self._status(f"{len(written)} 個のファイルを保存しました: {out_dir} {note}", 15000)
        if confirm:
            QtWidgets.QMessageBox.information(self, "保存しました", f"{len(written)} 個のファイルを保存しました。{note}\n\n{out_dir}")
        return written

    # -------------------------------------------------------------------- model
    def _set_token(self) -> None:
        token, ok = QtWidgets.QInputDialog.getText(
            self, "Hugging Face トークン",
            "facebook/sam3 の利用が承認されたアカウントのアクセストークン（Read）を入力してください。\n"
            "トークンはこの PC の Hugging Face 設定フォルダに保存されます。",
            QtWidgets.QLineEdit.EchoMode.Password,
        )
        if not ok or not token.strip():
            return
        try:
            from huggingface_hub import login

            login(token=token.strip())
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "トークンの設定に失敗しました", f"{type(exc).__name__}: {exc}")
            return
        self._status("Hugging Face トークンを保存しました")

    def _set_model_id(self) -> None:
        if self.busy:
            return
        text, ok = QtWidgets.QInputDialog.getText(
            self, "モデルの場所",
            "Hugging Face のモデル ID、またはダウンロード済みモデルのフォルダを指定してください。",
            text=self.engine.model_id,
        )
        text = text.strip()
        if ok and text and text != self.engine.model_id:
            self.engine.unload()
            self.engine.model_id = text
            self.settings.setValue("model_id", text)
            self._status(f"モデルを変更しました: {text}（次回の実行時に読み込みます）")

    def _model_info(self) -> None:
        loaded = [n for n, m in (("point / box / 全自動用", self.engine.tracker), ("text 用", self.engine.concept)) if m is not None]
        QtWidgets.QMessageBox.information(
            self, "モデル情報",
            f"モデル: {self.engine.model_id}\n計算デバイス: {self.engine.device_label()}\n"
            f"読み込み済み: {'、'.join(loaded) if loaded else 'なし（初回の実行時に読み込みます）'}",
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
            self.statusBar().showMessage("処理の終了を待っています…")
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
