"""NIfTI loading and stacking of arbitrary images in the 3D view (no model)."""
import os

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

from easysegmentator import export, imaging, ops, volume
from easysegmentator.imaging import ImageItem, MaskResult

SHAPE = (12, 10, 8)  # stored (i, j, k) of the reference volume: i -> right, j -> anterior, k -> superior
ZOOMS = (0.8, 0.9, 2.5)
MARK = (10, 8, 6)  # a voxel near the patient's right / anterior / superior corner


def reference_volume():
    data = np.arange(np.prod(SHAPE), dtype=np.int16).reshape(SHAPE) % 500
    data[MARK] = 3000
    return nib.Nifti1Image(data, np.diag(ZOOMS + (1.0,)))


def reoriented(img, codes):
    """The same anatomy stored with other axis directions / order, e.g. ("L", "P", "S")."""
    target = nib.orientations.axcodes2ornt(codes)
    return img.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(img.affine), target))


def save(img, path):
    nib.save(img, str(path))
    return str(path)


def mark_of(items):
    """(slice number, row, column) of the landmark."""
    (n,) = [k for k, it in enumerate(items) if it.data.max() == 3000]
    row, col = np.argwhere(items[n].data == 3000)[0]
    return n, int(row), int(col)


def rect(shape, x0, y0, x1, y1):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return MaskResult.from_full(m)


# ---------------------------------------------------------------------------- loading
@pytest.mark.parametrize("name", ["vol.nii", "vol.nii.gz", "VOL.NII.GZ"])
def test_nifti_is_split_into_slices(tmp_path, name):
    items, errors = imaging.load_paths([save(reference_volume(), tmp_path / name)])
    assert not errors and len(items) == 8
    assert [it.name for it in items[:2]] == [f"{name} [slice 000]", f"{name} [slice 001]"]
    it = items[0]
    assert it.kind == "scalar" and it.has_window and not it.is_dicom
    assert it.data.dtype == np.int16 and it.data.shape == (10, 12)  # rows = j, columns = i
    assert it.geometry.pixel_spacing == pytest.approx((0.9, 0.8)) and it.geometry.spacing_between == pytest.approx(2.5)
    assert [s.geometry.position for s in items] == pytest.approx([k * 2.5 for k in range(8)])
    assert len({s.series_key for s in items}) == 1 and ops.series_of(items, items[3]) == items
    # the slices of one volume share the window and the value range (no flicker when paging)
    assert len({s.default_window for s in items}) == 1 and {s.value_range for s in items} == {(0.0, 3000.0)}


def test_axial_slices_are_shown_in_radiological_convention(tmp_path):
    items = imaging.load_nifti(save(reference_volume(), tmp_path / "ras.nii.gz"))
    # slices run inferior -> superior; anterior is on top; the patient's right is on the left of the screen
    assert mark_of(items) == (MARK[2], SHAPE[1] - 1 - MARK[1], SHAPE[0] - 1 - MARK[0]) == (6, 1, 1)


@pytest.mark.parametrize("codes", [("L", "P", "S"), ("L", "A", "S"), ("R", "P", "I"), ("L", "P", "I")])
def test_display_does_not_depend_on_storage_orientation(tmp_path, codes):
    ref = imaging.load_nifti(save(reference_volume(), tmp_path / "ras.nii"))
    other = imaging.load_nifti(save(reoriented(reference_volume(), codes), tmp_path / "other.nii"))
    assert len(other) == len(ref)
    for a, b in zip(ref, other):
        assert np.array_equal(a.data, b.data)
        assert a.geometry.pixel_spacing == pytest.approx(b.geometry.pixel_spacing)
    # the name states the index along the third axis as stored in the file
    stored = [int(it.name.split("slice ")[1][:3]) for it in other]
    assert stored == (list(range(8)) if codes[2] == "S" else list(range(7, -1, -1)))


def test_coronal_and_sagittal_volumes(tmp_path):
    coronal = imaging.load_nifti(save(reoriented(reference_volume(), ("R", "S", "A")), tmp_path / "cor.nii"))
    # slices anterior -> posterior, superior on top, right on the left of the screen
    assert len(coronal) == 10 and coronal[0].data.shape == (8, 12)
    assert mark_of(coronal) == (SHAPE[1] - 1 - MARK[1], SHAPE[2] - 1 - MARK[2], SHAPE[0] - 1 - MARK[0]) == (1, 1, 1)
    assert coronal[0].geometry.pixel_spacing == pytest.approx((2.5, 0.8))
    assert coronal[0].geometry.spacing_between == pytest.approx(0.9)
    assert coronal[1].name == "cor.nii [slice 008]"

    sagittal = imaging.load_nifti(save(reoriented(reference_volume(), ("A", "S", "R")), tmp_path / "sag.nii"))
    # slices left -> right, superior on top, anterior on the left of the screen
    assert len(sagittal) == 12 and sagittal[0].data.shape == (8, 10)
    assert mark_of(sagittal) == (MARK[0], SHAPE[2] - 1 - MARK[2], SHAPE[1] - 1 - MARK[1]) == (10, 1, 1)
    assert sagittal[0].geometry.pixel_spacing == pytest.approx((2.5, 0.9))
    assert sagittal[0].geometry.spacing_between == pytest.approx(0.8)


def test_scaling_and_window_from_header(tmp_path):
    stored = np.zeros((6, 5, 4), np.uint16)
    stored[1, 1, 1], stored[2, 2, 2] = 24, 4024
    img = nib.Nifti1Image(stored, np.eye(4))
    img.header.set_slope_inter(1, -1024)  # CT stored as unsigned values
    img.header["cal_min"], img.header["cal_max"] = -160, 240
    items = imaging.load_nifti(save(img, tmp_path / "ct.nii.gz"))
    assert items[0].data.dtype == np.int16 and items[0].value_range == (-1024.0, 3000.0)
    assert sorted(set(np.concatenate([it.data.ravel() for it in items]).tolist())) == [-1024, -1000, 3000]
    assert items[0].default_window == (40.0, 400.0)  # centre / width of cal_min .. cal_max

    real = np.linspace(0.0, 1.0, 6 * 5 * 4, dtype=np.float32).reshape(6, 5, 4)
    real[1, 1, 1] = np.nan  # not the smallest / largest value: the value range must ignore it
    img = nib.Nifti1Image(real, np.eye(4))
    img.header.set_slope_inter(2.0, 1.0)
    items = imaging.load_nifti(save(img, tmp_path / "float.nii"))
    assert items[0].data.dtype == np.float32 and items[0].value_range == pytest.approx((1.0, 3.0))
    assert all(np.isfinite(it.data).all() for it in items)
    assert items[0].display_rgb().dtype == np.uint8


def test_2d_4d_and_rgb_nifti(tmp_path):
    flat = imaging.load_nifti(save(nib.Nifti1Image(np.arange(63, dtype=np.int16).reshape(7, 9), np.eye(4)), tmp_path / "flat.nii"))
    assert [it.name for it in flat] == ["flat.nii"] and flat[0].data.shape == (9, 7)

    data = np.arange(4 * 5 * 3 * 2, dtype=np.int16).reshape(4, 5, 3, 2)
    series = imaging.load_nifti(save(nib.Nifti1Image(data, np.eye(4)), tmp_path / "time.nii.gz"))
    assert len(series) == 6 and series[0].name == "time.nii.gz [vol 0 slice 000]" and series[5].name == "time.nii.gz [vol 1 slice 002]"
    assert np.array_equal(series[4].data, data[::-1, ::-1, 1, 1].T)
    assert len({it.series_key for it in series}) == 2  # each volume is its own stack
    assert [len(ops.stack_of(series, series[0])), len(ops.stack_of(series, series[5]))] == [3, 3]

    rgb = np.zeros((4, 5, 2), dtype=[("R", "u1"), ("G", "u1"), ("B", "u1")])
    rgb["R"][3, 4, 1], rgb["G"][3, 4, 1], rgb["B"][3, 4, 1] = 200, 100, 50
    colour = imaging.load_nifti(save(nib.Nifti1Image(rgb, np.eye(4)), tmp_path / "rgb.nii"))
    assert len(colour) == 2 and colour[1].kind == "color" and colour[1].data.shape == (5, 4, 3)
    assert colour[1].data[0, 0].tolist() == [200, 100, 50] and not colour[1].has_window
    assert ops.stack_of(colour, colour[0]) == colour


def test_nifti_in_folders_and_broken_files(tmp_path):
    save(reference_volume(), tmp_path / "b.nii.gz")
    save(reference_volume(), tmp_path / "a.nii")
    (tmp_path / "broken.nii.gz").write_bytes(b"this is not gzip data")
    (tmp_path / "notes.txt").write_text("ignored")
    assert [os.path.basename(p) for p in imaging.expand_paths([str(tmp_path)])] == ["a.nii", "b.nii.gz", "broken.nii.gz"]
    items, errors = imaging.load_paths([str(tmp_path)])
    assert len(items) == 16 and [os.path.basename(p) for p, _ in errors] == ["broken.nii.gz"]
    assert items[0].name == "a.nii [slice 000]" and items[8].name == "b.nii.gz [slice 000]"


def test_mask_file_names_for_nifti_slices(tmp_path):
    items = imaging.load_nifti(save(reference_volume(), tmp_path / "liver.nii.gz"))
    ops.apply_results(items[3], [rect((10, 12), 2, 2, 6, 6)])
    written, skipped = export.save_items(items, str(tmp_path / "out"), export.SaveOptions(binary=True, label=False))
    assert [os.path.basename(p) for p in written] == ["liver_slice_003_mask.png"] and skipped == 7
    assert np.asarray(Image.open(written[0])).shape == (10, 12)


# ------------------------------------------------------------------- stacking in 3D
def photo(name, w=40, h=30):
    return ImageItem(path=f"/p/{name}", name=name, data=np.zeros((h, w, 3), np.uint8))


def test_nifti_stack_uses_the_voxel_size_of_the_file(tmp_path):
    items = imaging.load_nifti(save(reference_volume(), tmp_path / "v.nii"))
    assert volume.has_physical_spacing(items)
    for it in items[2:6]:
        ops.apply_results(it, [rect((10, 12), 2, 3, 8, 7)])  # 6 x 4 pixels on 4 slices
    vol, spacing = volume.build_label_volume(ops.stack_of(items, items[0]))
    assert vol.shape == (8, 10, 12) and spacing == pytest.approx((2.5, 0.9, 0.8))
    assert volume.stack_spacing(items)[1] == ""  # this file does not state its unit
    (mesh,) = volume.build_meshes(vol, spacing)
    size = mesh.vertices.max(0) - mesh.vertices.min(0)
    assert size == pytest.approx([6 * 0.8, 4 * 0.9, 4 * 2.5], abs=1e-3)


def test_ordinary_images_of_one_size_are_stacked_in_list_order():
    a, b, c, other = photo("a.png"), photo("b.png"), photo("c.png"), photo("wide.png", w=80)
    items = [a, other, b, c]
    assert ops.stack_of(items, b) == [a, b, c] and ops.stack_of(items, other) == [other]
    assert ops.stack_of(items, None) == [] and not volume.has_physical_spacing([a, b, c])
    for it in (a, b, c):
        ops.apply_results(it, [rect((30, 40), 5, 5, 25, 15)])  # 20 x 10 pixels
    vol, spacing = volume.build_label_volume([a, b, c])
    assert vol.shape == (3, 30, 40) and spacing == (1.0, 1.0, 1.0) and volume.stack_spacing([a, b, c])[1] == "px"
    (mesh,) = volume.build_meshes(vol, spacing)
    assert mesh.vertices.max(0) - mesh.vertices.min(0) == pytest.approx([20, 10, 3], abs=1e-3)
    vol, spacing = volume.build_label_volume([a, b, c], image_gap=5.0)  # user defined distance between images
    (mesh,) = volume.build_meshes(vol, spacing)
    assert mesh.vertices.max(0) - mesh.vertices.min(0) == pytest.approx([20, 10, 15], abs=1e-3)


def test_series_and_loose_images_are_not_mixed(ct_series, tmp_path):
    series = imaging.load_paths([str(ct_series)])[0]  # 6 slices, 96 x 128
    same_size = [photo("p1.png", w=128, h=96), photo("p2.png", w=128, h=96)]
    single = imaging.load_nifti(save(nib.Nifti1Image(np.zeros((128, 96), np.int16), np.eye(4)), tmp_path / "one.nii"))
    items = series + same_size + single
    assert ops.stack_of(items, series[2]) == series  # a series is stacked on its own, with its spacing
    # images that are not part of a multi-slice series are stacked together (same size), in pixels
    assert ops.stack_of(items, same_size[0]) == same_size + single
    assert ops.stack_of(items, single[0]) == same_size + single
    assert not volume.has_physical_spacing(same_size + single)
