"""Loading, windowing, box copy, export and 3D reconstruction (no GUI, no model)."""
import numpy as np
import pytest
from PIL import Image

from easysegmentator import export, imaging, ops, volume
from easysegmentator.imaging import BoxPrompt, ImageItem, MaskResult


def color_item(w=120, h=90, name="img.png"):
    return ImageItem(path=f"/x/{name}", name=name, data=np.zeros((h, w, 3), np.uint8))


def rect_mask(shape, x0, y0, x1, y1):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


# ---------------------------------------------------------------------------- loading
def test_load_color_images(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(tmp_path / "a.png")
    Image.fromarray(rgb).save(tmp_path / "b.bmp")
    rgba = np.dstack([rgb, np.full((40, 60), 255, np.uint8)])
    Image.fromarray(rgba).save(tmp_path / "c.png")
    Image.fromarray(rgb[:, :, 0]).save(tmp_path / "gray.png")
    items, errors = imaging.load_paths([str(tmp_path)])
    assert not errors and [i.name for i in items] == ["a.png", "b.bmp", "c.png", "gray.png"]
    for it in items[:3]:
        assert it.kind == "color" and it.data.shape == (40, 60, 3) and np.array_equal(it.data, rgb)
        assert not it.has_window
    assert items[3].data.shape == (40, 60, 3) and np.array_equal(items[3].data[:, :, 1], rgb[:, :, 0])


def test_unreadable_file_is_reported_not_fatal(tmp_path):
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / "ok.png")
    (tmp_path / "broken.png").write_bytes(b"not an image")
    items, errors = imaging.load_paths([str(tmp_path / "broken.png"), str(tmp_path / "ok.png")])
    assert [i.name for i in items] == ["ok.png"] and len(errors) == 1 and "broken.png" in errors[0][0]


def test_dicom_series_is_sorted_by_position_and_rescaled(ct_series):
    items, errors = imaging.load_paths([str(ct_series)])
    assert not errors and len(items) == 6
    # file names were shuffled; slice k carries the value 60 + k
    assert [int(it.data.max()) for it in items] == [60, 61, 62, 63, 64, 65]
    assert [it.geometry.position for it in items] == [0.0, 2.5, 5.0, 7.5, 10.0, 12.5]
    it = items[0]
    assert it.kind == "scalar" and it.is_dicom and it.unit == "HU" and it.has_window
    assert int(it.data.min()) == -1000  # RescaleIntercept applied
    assert (it.window_center, it.window_width) == (40.0, 400.0)
    assert it.geometry.pixel_spacing == (0.5, 0.5)
    assert len({it.series_key for it in items}) == 1


def test_dicom_without_extension_is_detected(ct_series, tmp_path):
    src = ct_series / "a.dcm"
    dst = tmp_path / "IM0001"
    dst.write_bytes(src.read_bytes())
    items, errors = imaging.load_paths([str(dst)])
    assert not errors and len(items) == 1 and items[0].is_dicom


def test_bundled_real_dicom_files():
    from pydicom.data import get_testdata_file

    ct = imaging.load_dicom(get_testdata_file("CT_small.dcm"))[0]
    assert ct.unit == "HU" and ct.data.shape == (128, 128) and ct.value_range == (-896.0, 1167.0)
    j2k = imaging.load_dicom(get_testdata_file("JPEG2000.dcm"))[0]  # compressed transfer syntax
    assert j2k.data.shape == (1024, 256)
    rle = imaging.load_dicom(get_testdata_file("MR_small_RLE.dcm"))[0]
    raw = imaging.load_dicom(get_testdata_file("MR_small.dcm"))[0]
    assert np.array_equal(rle.data, raw.data)


# -------------------------------------------------------------------------- windowing
def test_window_mapping():
    data = np.array([[-1000, -160, 40, 240, 3000]], dtype=np.int16)
    out = imaging.apply_window(data, center=40, width=400)
    assert out.tolist() == [[0, 0, 127, 255, 255]]
    assert imaging.apply_window(data, 40, 400, invert=True).tolist() == [[255, 255, 128, 0, 0]]
    narrow = imaging.apply_window(data, center=40, width=80)
    assert narrow[0, 1] == 0 and narrow[0, 3] == 255


def test_display_rgb_follows_window(ct_series):
    it = imaging.load_paths([str(ct_series)])[0][2]
    soft = it.display_rgb()
    assert soft.shape == (96, 128, 3) and soft.dtype == np.uint8
    it.window_center, it.window_width = -600, 1500
    lung = it.display_rgb()
    assert not np.array_equal(soft, lung)
    assert soft[0, 0, 0] == 0 and lung[0, 0, 0] > 0  # air (-1000 HU) is visible in the lung window only


# --------------------------------------------------------------------------- box copy
def test_copy_boxes_is_independent_and_clamped():
    src, dst = color_item(120, 90), color_item(100, 50)
    src.boxes = [BoxPrompt(10, 10, 40, 40), BoxPrompt(80, 30, 119, 89), BoxPrompt(105, 60, 118, 88)]
    assert ops.copy_boxes(src, dst) == 2  # the third box lies outside the smaller image
    assert [b.as_xyxy() for b in dst.boxes] == [[10, 10, 40, 40], [80, 30, 100, 50]]
    dst.boxes[0].x1 = 0  # editing the copy must not change the source
    assert src.boxes[0].x1 == 10 and len(src.boxes) == 3


def test_copy_boxes_replace_and_append():
    src, dst = color_item(), color_item()
    src.boxes = [BoxPrompt(1, 2, 30, 40)]
    dst.boxes = [BoxPrompt(50, 50, 70, 70)]
    ops.copy_boxes(src, dst, replace=False)
    assert [b.as_xyxy() for b in dst.boxes] == [[50, 50, 70, 70], [1, 2, 30, 40]]
    ops.copy_boxes(src, dst, replace=True)
    assert [b.as_xyxy() for b in dst.boxes] == [[1, 2, 30, 40]]


# ----------------------------------------------------------------------------- export
def test_apply_results_numbers_objects_by_prompt_index():
    it = color_item()
    a = MaskResult.from_full(rect_mask((90, 120), 0, 0, 10, 10))
    c = MaskResult.from_full(rect_mask((90, 120), 50, 50, 60, 60))
    assert ops.apply_results(it, [a, None, c]) == 2
    assert [m.label for m in it.masks] == [1, 3]  # box 2 gave no mask: box 3 keeps number 3
    d = MaskResult.from_full(rect_mask((90, 120), 70, 0, 80, 10))
    ops.apply_results(it, [d], append=True)
    assert [m.label for m in it.masks] == [1, 3, 4]
    ops.apply_results(it, [d])
    assert [m.label for m in it.masks] == [1]


def test_mask_roundtrip_and_empty():
    full = rect_mask((90, 120), 5, 7, 30, 20)
    m = MaskResult.from_full(full, 0.9, "box")
    assert m.bbox == (5, 7, 30, 20) and m.area == 25 * 13 and np.array_equal(m.full(), full)
    assert MaskResult.from_full(np.zeros((4, 4), bool)) is None


def test_saved_files_match_masks(tmp_path):
    it = color_item(120, 90, "scan01.dcm [frame 2]")
    it.data[:] = 100
    empty = color_item(120, 90, "nothing.png")
    ops.apply_results(it, [MaskResult.from_full(rect_mask((90, 120), 10, 10, 50, 40)),
                           MaskResult.from_full(rect_mask((90, 120), 40, 30, 80, 70))])
    opts = export.SaveOptions(binary=True, label=True, per_object=True, overlay=True)
    written, skipped = export.save_items([it, empty], str(tmp_path / "out"), opts)
    names = sorted(p.rsplit("/", 1)[1] for p in written)
    assert names == ["scan01_frame_2_label.png", "scan01_frame_2_mask.png", "scan01_frame_2_obj001.png",
                     "scan01_frame_2_obj002.png", "scan01_frame_2_overlay.png"]
    assert skipped == 1

    def read(n):
        return np.asarray(Image.open(tmp_path / "out" / n))

    label = read("scan01_frame_2_label.png")
    assert label.dtype == np.uint8 and label.shape == (90, 120) and set(np.unique(label)) == {0, 1, 2}
    assert label[20, 20] == 1 and label[60, 60] == 2 and label[35, 45] == 2  # overlap: later object wins
    binary = read("scan01_frame_2_mask.png")
    assert set(np.unique(binary)) == {0, 255} and np.array_equal(binary > 0, label > 0)
    assert np.array_equal(read("scan01_frame_2_obj001.png") > 0, rect_mask((90, 120), 10, 10, 50, 40))
    overlay = read("scan01_frame_2_overlay.png")
    assert overlay.shape == (90, 120, 3) and tuple(overlay[0, 0]) == (100, 100, 100)
    assert tuple(overlay[20, 20]) != (100, 100, 100)


def test_save_only_current_keeps_file_names(tmp_path):
    a, b = color_item(name="a.png"), color_item(name="a.jpg")  # same stem
    for it in (a, b):
        ops.apply_results(it, [MaskResult.from_full(rect_mask((90, 120), 1, 1, 9, 9))])
    written, _ = export.save_items([a, b], str(tmp_path), export.SaveOptions(binary=True, label=False), only=[b])
    assert [p.rsplit("/", 1)[1] for p in written] == ["a_2_mask.png"]


def test_label_image_switches_to_16bit_for_many_objects(tmp_path):
    it = color_item(400, 4, "many.png")
    masks = [MaskResult.from_full(rect_mask((4, 400), i, 0, i + 1, 4)) for i in range(300)]
    ops.apply_results(it, masks)
    export.save_items([it], str(tmp_path), export.SaveOptions(binary=False, label=True))
    label = np.asarray(Image.open(tmp_path / "many_label.png"))
    assert label.max() == 300 and label[0, 299] == 300 and label[0, 0] == 1


# --------------------------------------------------------------------------------- 3D
def test_volume_stacks_slices_with_physical_spacing(ct_series):
    series = imaging.load_paths([str(ct_series)])[0]
    for it in series[1:5]:  # slices 1..4 get a 40 x 20 pixel object
        ops.apply_results(it, [MaskResult.from_full(rect_mask((96, 128), 20, 30, 60, 50))])
    vol, spacing = volume.build_label_volume(series)
    assert vol.shape == (6, 96, 128) and spacing == (2.5, 0.5, 0.5)
    assert vol[0].sum() == 0 and vol[5].sum() == 0 and (vol[1:5] == 1).sum() == 4 * 40 * 20
    meshes = volume.build_meshes(vol, spacing)
    assert len(meshes) == 1 and meshes[0].label == 1
    lo, hi = meshes[0].vertices.min(0), meshes[0].vertices.max(0)
    # x: columns 20..59 at 0.5 mm, y: rows 30..49 at 0.5 mm, z: slices 1..4 at 2.5 mm (surface at half a voxel)
    assert lo == pytest.approx([9.75, 14.75, 1.25], abs=1e-3) and hi == pytest.approx([29.75, 24.75, 11.25], abs=1e-3)
    assert meshes[0].normals.shape == meshes[0].vertices.shape and meshes[0].faces.max() < len(meshes[0].vertices)


def test_mesh_normals_point_outwards(ct_series):
    series = imaging.load_paths([str(ct_series)])[0]
    for it in series:
        ops.apply_results(it, [MaskResult.from_full(rect_mask((96, 128), 40, 30, 90, 70))])
    mesh = volume.build_meshes(*volume.build_label_volume(series))[0]
    v, f = mesh.vertices, mesh.faces
    face_normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    outward = v[f].mean(1) - v.mean(0)
    assert (np.einsum("ij,ij->i", face_normals, outward) > 0).mean() > 0.99  # winding survived the axis swap
    assert (np.einsum("ij,ij->i", mesh.normals, v - v.mean(0)) > 0).mean() > 0.9


def test_series_of_and_non_series():
    a, b = color_item(name="a.png"), color_item(name="b.png")
    assert ops.series_of([a, b], a) == [] and ops.series_of([a, b], None) == []


def _secondary_capture(path):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = SecondaryCaptureImageStorage, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.PixelRepresentation = "OT", "5.5." + path.stem.encode().hex(), 0
    return ds


def test_multiframe_and_colour_dicom(tmp_path):
    frames = np.arange(3 * 8 * 10, dtype=np.uint16).reshape(3, 8, 10) * 10
    ds = _secondary_capture(tmp_path / "multi.dcm")
    ds.NumberOfFrames, ds.Rows, ds.Columns, ds.SamplesPerPixel = 3, 8, 10, 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
    ds.PixelData = frames.tobytes()
    ds.save_as(str(tmp_path / "multi.dcm"), enforce_file_format=True)

    rgb = np.random.default_rng(3).integers(0, 255, (6, 7, 3), dtype=np.uint8)
    ds = _secondary_capture(tmp_path / "rgb.dcm")
    ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PlanarConfiguration = 6, 7, 3, 0
    ds.PhotometricInterpretation = "RGB"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 8, 8, 7
    ds.PixelData = rgb.tobytes()
    ds.save_as(str(tmp_path / "rgb.dcm"), enforce_file_format=True)

    items, errors = imaging.load_paths([str(tmp_path / "multi.dcm"), str(tmp_path / "rgb.dcm")])
    assert not errors
    assert [it.name for it in items] == ["multi.dcm [frame 1]", "multi.dcm [frame 2]", "multi.dcm [frame 3]", "rgb.dcm"]
    for k in range(3):  # one image per frame, in frame order, forming one stack for the 3D view
        assert items[k].kind == "scalar" and np.array_equal(items[k].data, frames[k])
    assert len(ops.series_of(items, items[0])) == 3
    shown = items[0].display_rgb()  # MONOCHROME1: large values are displayed dark
    assert items[0].invert and shown[0, 0, 0] > shown[-1, -1, 0]
    colour = items[3]
    assert colour.kind == "color" and colour.is_dicom and np.array_equal(colour.data, rgb)
    assert not colour.has_window and colour.series_key is None
