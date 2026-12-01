import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest


def write_ct_slice(path, pixels, z, series_uid, instance, spacing=(0.5, 0.5), intercept=-1024, window=(40, 400)):
    """Write a minimal CT slice (stored value = HU - intercept)."""
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.StudyInstanceUID = "1.2.3"
    ds.SeriesInstanceUID = series_uid
    ds.InstanceNumber = instance
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelSpacing = [spacing[0], spacing[1]]
    ds.ImagePositionPatient = [0.0, 0.0, float(z)]
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.SliceThickness = 2.5
    ds.RescaleSlope, ds.RescaleIntercept = 1, intercept
    ds.WindowCenter, ds.WindowWidth = window
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


@pytest.fixture
def ct_series(tmp_path):
    """6 CT slices, 2.5 mm apart, with a bright ball. File names are NOT in slice order."""
    folder = tmp_path / "ct"
    folder.mkdir()
    yy, xx = np.mgrid[0:96, 0:128]
    names = ["f.dcm", "b.dcm", "e.dcm", "a.dcm", "d.dcm", "c.dcm"]
    for k, name in enumerate(names):
        r2 = 30.0**2 - ((k - 2.5) * 10.0) ** 2
        hu = np.full((96, 128), -1000, dtype=np.int32)
        hu[(xx - 64) ** 2 + (yy - 48) ** 2 < r2] = 60 + k  # slice k is identifiable by its value
        write_ct_slice(folder / name, hu + 1024, z=k * 2.5, series_uid="1.2.3.4", instance=k + 1)
    return folder


@pytest.fixture(scope="session")
def qapp():
    from PySide6 import QtCore, QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        # same as app.main(): pyqtgraph caches compiled shaders per process, so every 3D view must share them
        QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        app = QtWidgets.QApplication([])
    return app


@pytest.fixture(scope="session")
def tiny_engine():
    """Sam3Engine with tiny randomly initialised SAM3 models: exercises the real transformers API offline."""
    import torch
    from transformers import (
        CLIPTokenizer, Sam3Config, Sam3ImageProcessor, Sam3Model, Sam3Processor, Sam3TrackerConfig,
        Sam3TrackerModel, Sam3TrackerProcessor,
    )

    from easysegmentator.engine import Sam3Engine

    torch.manual_seed(0)
    size, patch, hidden = 56, 14, 32
    vit = dict(model_type="sam3_vit_model", hidden_size=hidden, intermediate_size=64, num_hidden_layers=2,
               num_attention_heads=2, image_size=size, patch_size=patch, window_size=2, global_attn_indexes=[1],
               pretrain_image_size=28)
    vision = dict(backbone_config=vit, fpn_hidden_size=hidden, backbone_feature_sizes=[[16, 16], [8, 8], [4, 4]])
    image_processor = Sam3ImageProcessor(size={"height": size, "width": size})

    engine = Sam3Engine(model_id="tiny-random", device="cpu")
    engine.tracker = Sam3TrackerModel(Sam3TrackerConfig(
        vision_config=dict(model_type="sam3_vision_model", **vision),
        prompt_encoder_config=dict(hidden_size=hidden, image_size=size, patch_size=patch),
        mask_decoder_config=dict(hidden_size=hidden, mlp_dim=64, num_hidden_layers=1, num_attention_heads=2,
                                 iou_head_hidden_dim=hidden),
    )).eval()
    engine.tracker_processor = Sam3TrackerProcessor(image_processor=image_processor)

    engine.concept = Sam3Model(Sam3Config(
        vision_config=vision,
        text_config=dict(model_type="clip_text_model", vocab_size=64, hidden_size=hidden, intermediate_size=64,
                         projection_dim=16, num_hidden_layers=1, num_attention_heads=2,
                         max_position_embeddings=32, hidden_act="gelu"),
        geometry_encoder_config=dict(hidden_size=hidden, num_layers=1, num_attention_heads=2, intermediate_size=64),
        detr_encoder_config=dict(hidden_size=hidden, num_layers=1, num_attention_heads=2, intermediate_size=64),
        detr_decoder_config=dict(hidden_size=hidden, num_layers=1, num_queries=5, num_attention_heads=2,
                                 intermediate_size=64),
        mask_decoder_config=dict(hidden_size=hidden, num_attention_heads=2),
    )).eval()
    vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "c": 2, "a": 3, "t</w>": 4, "ca": 5, "cat</w>": 6}
    tokenizer = CLIPTokenizer(vocab=vocab, merges=[("c", "a"), ("ca", "t</w>")])
    engine.concept_processor = Sam3Processor(image_processor=image_processor, tokenizer=tokenizer)
    return engine


@pytest.fixture
def dialogs(monkeypatch):
    """Message boxes would block the tests: record them instead."""
    from PySide6 import QtWidgets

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


def dispose(window) -> None:
    """Close a window and delete it.

    A window that is only closed keeps its OpenGL widget alive (about 45 MB each with a real
    OpenGL context), which adds up over the GUI tests.
    """
    from PySide6 import QtCore, QtWidgets

    window.close()
    window.deleteLater()
    app = QtWidgets.QApplication.instance()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    app.processEvents()


def wait_idle(window, timeout=60.0):
    """Process events until the running segmentation of ``window`` has finished."""
    from PySide6 import QtCore, QtWidgets

    timer = QtCore.QElapsedTimer()
    timer.start()
    while window.busy and timer.elapsed() < timeout * 1000:
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 20)
    assert not window.busy, "segmentation did not finish"
    QtWidgets.QApplication.processEvents()
