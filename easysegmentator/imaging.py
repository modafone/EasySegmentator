"""Data model (images, prompts, masks) and image / DICOM loading."""
from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

COLOR_EXTS = {".png", ".jpg", ".jpeg", ".jpe", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
DICOM_EXTS = {".dcm", ".dicom", ".dic", ".ima"}
NIFTI_EXTS = {".nii", ".nii.gz"}
_uid_counter = itertools.count(1)
_SKIP_NAMES = {"dicomdir", "thumbs.db", "desktop.ini", ".ds_store"}

PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
    (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128),
]


def file_ext(path: str) -> str:
    """Lower-case extension, treating ".nii.gz" as one extension."""
    lower = os.path.basename(path).lower()
    return ".nii.gz" if lower.endswith(".nii.gz") else os.path.splitext(lower)[1]


def color_for(index: int) -> tuple[int, int, int]:
    """Display colour of the ``index``-th object (shared by 2D, 3D and export)."""
    return PALETTE[index % len(PALETTE)]


# --------------------------------------------------------------------------- prompts
@dataclass
class PointPrompt:
    x: float
    y: float
    positive: bool = True
    obj: int = 1  # object number the point belongs to (all points of one object give one mask)


@dataclass
class BoxPrompt:
    """Bounding box prompt in image pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float
    obj: int = 0  # object number (0 = not assigned: numbered automatically, see ops.box_numbers)

    def normalized(self) -> "BoxPrompt":
        return BoxPrompt(
            min(self.x1, self.x2), min(self.y1, self.y2), max(self.x1, self.x2), max(self.y1, self.y2), self.obj
        )

    def clamped(self, width: float, height: float) -> "BoxPrompt":
        b = self.normalized()
        return BoxPrompt(
            min(max(b.x1, 0.0), width), min(max(b.y1, 0.0), height),
            min(max(b.x2, 0.0), width), min(max(b.y2, 0.0), height), b.obj,
        )

    def as_xyxy(self) -> list[float]:
        b = self.normalized()
        return [float(b.x1), float(b.y1), float(b.x2), float(b.y2)]

    def copy(self) -> "BoxPrompt":
        return BoxPrompt(self.x1, self.y1, self.x2, self.y2, self.obj)

    @property
    def width(self) -> float:
        return abs(self.x2 - self.x1)

    @property
    def height(self) -> float:
        return abs(self.y2 - self.y1)


# ----------------------------------------------------------------------------- masks
@dataclass(eq=False)
class MaskResult:
    """One segmented object. Stored cropped to its bounding box to save memory."""

    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (x1 / y1 exclusive)
    crop: np.ndarray  # bool, (y1 - y0, x1 - x0)
    shape: tuple[int, int]  # full image (height, width)
    score: float | None = None
    source: str = ""
    label: int = 0  # object id inside the image: decides the colour and the value in exported label images

    @classmethod
    def from_full(
        cls, mask: np.ndarray, score: float | None = None, source: str = "", label: int = 0
    ) -> "MaskResult | None":
        mask = np.asarray(mask).astype(bool)
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2D, got shape {mask.shape}")
        rows = np.flatnonzero(mask.any(axis=1))
        if rows.size == 0:
            return None
        cols = np.flatnonzero(mask.any(axis=0))
        y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        return cls((x0, y0, x1, y1), mask[y0:y1, x0:x1].copy(), (int(mask.shape[0]), int(mask.shape[1])), score, source, label)

    def full(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=bool)
        x0, y0, x1, y1 = self.bbox
        out[y0:y1, x0:x1] = self.crop
        return out

    @property
    def area(self) -> int:
        return int(self.crop.sum())


# ---------------------------------------------------------------------------- images
@dataclass
class Geometry:
    series_uid: str = ""
    pixel_spacing: tuple[float, float] = (1.0, 1.0)  # (row spacing = dy, column spacing = dx) [mm]
    position: float | None = None  # slice position along the slice normal [mm]
    slice_thickness: float | None = None
    spacing_between: float | None = None
    instance_number: int | None = None
    frame_index: int = 0
    unit: str = "mm"  # unit of the spacings ("" = not stated in the file)


@dataclass(eq=False)
class ImageItem:
    path: str
    name: str
    data: np.ndarray  # kind == "color": uint8 (H, W, 3) / kind == "scalar": int16, uint16 or float32 (H, W)
    kind: str = "color"
    is_dicom: bool = False
    invert: bool = False  # MONOCHROME1
    window_center: float = 127.5
    window_width: float = 255.0
    default_window: tuple[float, float] = (127.5, 255.0)
    value_range: tuple[float, float] = (0.0, 255.0)
    unit: str = ""
    geometry: Geometry | None = None
    points: list[PointPrompt] = field(default_factory=list)
    boxes: list[BoxPrompt] = field(default_factory=list)
    masks: list[MaskResult] = field(default_factory=list)
    uid: int = field(default_factory=lambda: next(_uid_counter))

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def has_window(self) -> bool:
        return self.kind == "scalar"

    @property
    def series_key(self):
        """Key shared by the slices of one DICOM series / NIfTI volume (None for ordinary images)."""
        if self.geometry is None:
            return None
        return (self.geometry.series_uid or os.path.dirname(self.path), self.height, self.width)

    def display_rgb(self, center: float | None = None, width: float | None = None) -> np.ndarray:
        """uint8 RGB image as displayed (and as given to SAM3)."""
        if self.kind == "color":
            return self.data
        c = self.window_center if center is None else center
        w = self.window_width if width is None else width
        gray = apply_window(self.data, c, w, self.invert)
        return np.repeat(gray[:, :, None], 3, axis=2)


def apply_window(data: np.ndarray, center: float, width: float, invert: bool = False) -> np.ndarray:
    """Map scalar data to uint8 with a window centre (level) / window width."""
    width = max(float(width), 1e-6)
    lo = float(center) - width / 2.0
    out = (data.astype(np.float32) - lo) * (255.0 / width)
    np.clip(out, 0.0, 255.0, out=out)
    out = out.astype(np.uint8)
    return 255 - out if invert else out


def auto_window(data: np.ndarray) -> tuple[float, float]:
    finite = data[np.isfinite(data)] if data.dtype.kind == "f" else data
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(finite, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        hi = lo + 1.0
    return float((lo + hi) / 2.0), float(hi - lo)


def _scalar_item(path: str, name: str, data: np.ndarray, **kw) -> ImageItem:
    data = np.ascontiguousarray(data)
    if data.dtype not in (np.int16, np.uint16, np.float32):
        data = data.astype(np.float32)
    window = kw.pop("window", None)
    value_range = kw.pop("value_range", None)
    if window is None or not window[1] or window[1] <= 0:
        window = auto_window(data)
    if value_range is not None:
        vmin, vmax = float(value_range[0]), float(value_range[1])
    else:
        vmin, vmax = (float(data.min()), float(data.max())) if data.size else (0.0, 1.0)
    return ImageItem(
        path=path, name=name, data=data, kind="scalar", window_center=float(window[0]), window_width=float(window[1]),
        default_window=(float(window[0]), float(window[1])), value_range=(vmin, vmax), **kw,
    )


def _rescale(frame: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Stored values -> real values (e.g. HU). Integer data stays exact and compact (int16 / uint16) where it fits."""
    slope, intercept = float(slope), float(intercept)
    if frame.dtype.kind in "iu" and slope.is_integer() and intercept.is_integer():
        if slope == 1.0 and intercept == 0.0 and frame.dtype.itemsize <= 2:
            return frame.astype(np.uint16 if (frame.dtype.kind == "u" and frame.dtype.itemsize == 2) else np.int16)
        data = frame.astype(np.int64) * int(slope) + int(intercept)
        if data.size and data.min() >= -32768 and data.max() <= 32767:
            return data.astype(np.int16)
        return data.astype(np.float32)
    return frame.astype(np.float32) * np.float32(slope) + np.float32(intercept)


def load_color(path: str) -> ImageItem:
    """Load an ordinary image file (first frame of multi-frame files)."""
    with Image.open(path) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im)
        name = os.path.basename(path)
        if im.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
            return _scalar_item(path, name, np.asarray(im))
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            im = Image.alpha_composite(background, rgba)
        rgb = np.ascontiguousarray(np.asarray(im.convert("RGB")), dtype=np.uint8)
    return ImageItem(path=path, name=name, data=rgb, kind="color")


# ----------------------------------------------------------------------------- DICOM
def is_dicom_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(132)
    except OSError:
        return False
    return len(head) >= 132 and head[128:132] == b"DICM"


def _first_float(value, default=None):
    if value is None:
        return default
    try:
        if not isinstance(value, (str, bytes)) and hasattr(value, "__len__"):
            if len(value) == 0:
                return default
            value = value[0]
        return float(value)
    except (TypeError, ValueError):
        return default


def _functional_group(ds, frame: int, sequence: str, attr: str):
    """Look up ``attr`` in the per-frame / shared functional groups of an enhanced DICOM."""
    candidates = []
    per_frame = getattr(ds, "PerFrameFunctionalGroupsSequence", None)
    if per_frame is not None and frame < len(per_frame):
        candidates.append(per_frame[frame])
    shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
    if shared is not None and len(shared) > 0:
        candidates.append(shared[0])
    for group in candidates:
        seq = getattr(group, sequence, None)
        if seq is not None and len(seq) > 0:
            value = getattr(seq[0], attr, None)
            if value is not None:
                return value
    return None


def _tag(ds, frame: int, attr: str, sequence: str | None = None):
    value = getattr(ds, attr, None)
    if value is None and sequence:
        value = _functional_group(ds, frame, sequence, attr)
    return value


def load_dicom(path: str) -> list[ImageItem]:
    """Load a DICOM file. Multi-frame files give one item per frame."""
    import pydicom
    from pydicom.errors import InvalidDicomError
    from pydicom.uid import ImplicitVRLittleEndian

    try:
        ds = pydicom.dcmread(path)
    except InvalidDicomError:
        ds = pydicom.dcmread(path, force=True)
        if "TransferSyntaxUID" not in ds.file_meta:
            ds.file_meta.TransferSyntaxUID = ImplicitVRLittleEndian
    if "PixelData" not in ds:
        raise ValueError("The file contains no pixel data")

    arr = ds.pixel_array
    samples = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    base = os.path.basename(path)
    if samples == 1:
        frames = arr[None] if arr.ndim == 2 else arr
    else:
        frames = arr[None] if arr.ndim == 3 else arr
    multi = frames.shape[0] > 1
    modality = str(getattr(ds, "Modality", ""))
    series_uid = str(getattr(ds, "SeriesInstanceUID", "") or "")
    items: list[ImageItem] = []

    for i in range(frames.shape[0]):
        frame = frames[i]
        name = f"{base} [frame {i + 1}]" if multi else base
        if samples != 1:  # colour DICOM (pydicom converts YBR to RGB when decoding)
            rgb = frame
            if rgb.dtype != np.uint8:
                bits = int(getattr(ds, "BitsStored", 16) or 16)
                rgb = np.clip(rgb.astype(np.float32) * (255.0 / max(2**bits - 1, 1)), 0, 255).astype(np.uint8)
            items.append(ImageItem(path=path, name=name, data=np.ascontiguousarray(rgb[..., :3]), kind="color", is_dicom=True))
            continue

        slope = _first_float(_tag(ds, i, "RescaleSlope", "PixelValueTransformationSequence"), 1.0)
        intercept = _first_float(_tag(ds, i, "RescaleIntercept", "PixelValueTransformationSequence"), 0.0)
        data = _rescale(frame, slope, intercept)

        center = _first_float(_tag(ds, i, "WindowCenter", "FrameVOILUTSequence"))
        width = _first_float(_tag(ds, i, "WindowWidth", "FrameVOILUTSequence"))
        window = (center, width) if center is not None and width is not None and width > 0 else None

        spacing = _tag(ds, i, "PixelSpacing", "PixelMeasuresSequence") or getattr(ds, "ImagerPixelSpacing", None)
        try:
            pixel_spacing = (float(spacing[0]), float(spacing[1])) if spacing is not None else (1.0, 1.0)
        except (TypeError, ValueError, IndexError):
            pixel_spacing = (1.0, 1.0)
        if pixel_spacing[0] <= 0 or pixel_spacing[1] <= 0:
            pixel_spacing = (1.0, 1.0)

        orientation = _tag(ds, i, "ImageOrientationPatient", "PlaneOrientationSequence")
        origin = _tag(ds, i, "ImagePositionPatient", "PlanePositionSequence")
        position = None
        try:
            if origin is not None and orientation is not None and len(orientation) == 6:
                o = np.asarray([float(v) for v in orientation])
                position = float(np.dot(np.asarray([float(v) for v in origin]), np.cross(o[:3], o[3:])))
            elif origin is not None:
                position = float(origin[2])
            elif getattr(ds, "SliceLocation", None) is not None:
                position = float(ds.SliceLocation)
        except (TypeError, ValueError, IndexError):
            position = None

        instance = getattr(ds, "InstanceNumber", None)
        geometry = Geometry(
            series_uid=series_uid,
            pixel_spacing=pixel_spacing,
            position=position,
            slice_thickness=_first_float(_tag(ds, i, "SliceThickness", "PixelMeasuresSequence")),
            spacing_between=_first_float(_tag(ds, i, "SpacingBetweenSlices", "PixelMeasuresSequence")),
            instance_number=int(instance) if instance is not None and str(instance).strip() != "" else None,
            frame_index=i,
        )
        items.append(
            _scalar_item(
                path, name, data, window=window, is_dicom=True, invert=(photometric == "MONOCHROME1"),
                unit="HU" if modality == "CT" else "", geometry=geometry,
            )
        )
    return items


# ----------------------------------------------------------------------------- NIfTI
def _nifti_layout(affine):
    """How display slices are cut from a stored NIfTI volume.

    Slices are cut along the third stored axis and shown in radiological convention, like
    DICOM viewers: axial = patient right on screen left / anterior on top, coronal = right on
    screen left / superior on top, sagittal = anterior on screen left / superior on top.
    Slices are ordered inferior -> superior, anterior -> posterior or left -> right, which
    keeps the 3D view unmirrored.

    Returns ``(h, v, flip_h, flip_v, reverse)``: stored axis ``h`` runs along the image columns
    and ``v`` along the rows; ``flip_*`` reverse that axis; ``reverse`` reverses the slice order.
    """
    import nibabel as nib

    ornt = None
    if affine is not None:
        try:
            ornt = np.asarray(nib.orientations.io_orientation(affine), dtype=float)
        except Exception:
            ornt = None
    if ornt is None or ornt.shape != (3, 2) or np.isnan(ornt).any() or sorted(ornt[:, 0]) != [0, 1, 2]:
        ornt = np.array([[0, 1], [1, 1], [2, 1]], dtype=float)  # unusable affine: assume RAS+
    world = [int(v) for v in ornt[:, 0]]  # 0 = left-right, 1 = posterior-anterior, 2 = inferior-superior
    sign = [int(v) for v in ornt[:, 1]]  # +1: the stored index grows towards right / anterior / superior
    h = 0 if world[0] < world[1] else 1
    v = 1 - h
    # columns and rows both run towards the *decreasing* world coordinate (left, posterior, inferior)
    wanted = -1 if world[2] == 1 else 1
    return h, v, sign[h] > 0, sign[v] > 0, sign[2] != wanted


def _nifti_spacing(img, affine) -> tuple[float, float, float]:
    """Voxel size along the three stored axes."""
    import nibabel as nib

    sizes = [float("nan")] * 3
    if affine is not None:
        try:
            sizes = [float(s) for s in nib.affines.voxel_sizes(affine)[:3]]
        except Exception:
            pass
    try:
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
    except Exception:
        zooms = []
    out = []
    for axis in range(3):
        size = sizes[axis]
        if not np.isfinite(size) or size <= 0:
            size = zooms[axis] if axis < len(zooms) else 1.0
        out.append(size if np.isfinite(size) and size > 0 else 1.0)
    return out[0], out[1], out[2]


def load_nifti(path: str) -> list[ImageItem]:
    """Load a NIfTI file (.nii / .nii.gz): one image per slice (per volume and slice for 4D files)."""
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError("nibabel is required to read NIfTI files (run setup.bat again)") from exc

    try:
        img = nib.load(path, mmap=False)
    except TypeError:
        img = nib.load(path)
    proxy = img.dataobj
    if hasattr(proxy, "get_unscaled"):
        raw, slope, inter = np.asanyarray(proxy.get_unscaled()), proxy.slope, proxy.inter
    else:
        raw, slope, inter = np.asanyarray(proxy), 1.0, 0.0
    slope = float(slope) if slope is not None and np.isfinite(slope) and slope != 0 else 1.0
    inter = float(inter) if inter is not None and np.isfinite(inter) else 0.0

    if raw.ndim > 3:  # drop singleton dimensions after the third (e.g. x, y, z, 1, n)
        raw = raw.reshape(raw.shape[:3] + tuple(n for n in raw.shape[3:] if n != 1))
    if raw.ndim < 2 or raw.ndim > 4:
        raise ValueError(f"{raw.ndim}-dimensional NIfTI files are not supported (2 to 4 dimensions only)")
    if raw.ndim == 2:
        raw = raw[:, :, None]
    volumes = [raw] if raw.ndim == 3 else [raw[..., t] for t in range(raw.shape[3])]
    if raw.size == 0:
        raise ValueError("The pixel data is empty")

    affine = getattr(img, "affine", None)
    h, v, flip_h, flip_v, reverse = _nifti_layout(affine)
    sizes = _nifti_spacing(img, affine)
    try:
        unit = {"mm": "mm", "meter": "m", "micron": "µm"}.get(img.header.get_xyzt_units()[0], "")
    except Exception:
        unit = ""
    window = None
    try:
        cal_min, cal_max = float(img.header["cal_min"]), float(img.header["cal_max"])
        if np.isfinite(cal_min) and np.isfinite(cal_max) and cal_max > cal_min:
            window = ((cal_min + cal_max) / 2.0, cal_max - cal_min)
    except Exception:
        pass

    base = os.path.basename(path)
    n_slices = raw.shape[2]
    digits = max(3, len(str(n_slices - 1)))
    is_rgb = raw.dtype.names is not None
    items: list[ImageItem] = []
    for t, vol in enumerate(volumes):
        volume_window, value_range = window, None
        if not is_rgb:
            if vol.dtype.kind == "f" and not np.isfinite(vol).all():  # NaN / inf would break the display mapping
                finite = vol[np.isfinite(vol)]
                lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 0.0)
                vol = np.nan_to_num(vol, nan=lo, posinf=hi, neginf=lo)
            lo, hi = float(vol.min()) * slope + inter, float(vol.max()) * slope + inter
            value_range = (min(lo, hi), max(lo, hi))
            if volume_window is None:  # one window for the whole volume, from a sub-sample
                step = max(1, int(round((vol.size / 2e6) ** (1.0 / 3.0))))
                volume_window = auto_window(_rescale(vol[::step, ::step, ::step], slope, inter))
        view = vol
        if flip_h:
            view = np.flip(view, axis=h)
        if flip_v:
            view = np.flip(view, axis=v)
        if reverse:
            view = np.flip(view, axis=2)
        stack = np.transpose(view, (2, v, h))  # (slice, row, column)
        for n in range(n_slices):
            stored = n_slices - 1 - n if reverse else n  # index along the third axis of the file (0-based)
            tags = []
            if len(volumes) > 1:
                tags.append(f"vol {t:0{max(1, len(str(len(volumes) - 1)))}d}")
            if n_slices > 1:
                tags.append(f"slice {stored:0{digits}d}")
            name = f"{base} [{' '.join(tags)}]" if tags else base
            geometry = Geometry(
                series_uid=f"nifti:{os.path.abspath(path)}:{t}", pixel_spacing=(sizes[v], sizes[h]),
                position=n * sizes[2], spacing_between=sizes[2], frame_index=n, unit=unit,
            )
            if is_rgb:
                rgb = np.stack([stack[n][c] for c in raw.dtype.names[:3]], axis=-1)
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                items.append(ImageItem(path=path, name=name, data=np.ascontiguousarray(rgb), kind="color", geometry=geometry))
            else:
                items.append(
                    _scalar_item(
                        path, name, _rescale(stack[n], slope, inter), window=volume_window, value_range=value_range,
                        geometry=geometry,
                    )
                )
    return items


# --------------------------------------------------------------------------- loading
def natural_key(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def load_file(path: str) -> list[ImageItem]:
    ext = file_ext(path)
    if ext in NIFTI_EXTS:
        return load_nifti(path)
    if ext in DICOM_EXTS or is_dicom_file(path):
        return load_dicom(path)
    if ext in COLOR_EXTS:
        return [load_color(path)]
    try:
        return [load_color(path)]
    except Exception:  # not an image PIL knows: last chance is a DICOM file without preamble
        return load_dicom(path)


def expand_paths(paths) -> list[str]:
    """Expand folders (recursively) into the image / DICOM files they contain."""
    out: list[str] = []
    for p in paths:
        p = os.path.abspath(str(p))
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs.sort(key=natural_key)
                for fn in sorted(files, key=natural_key):
                    full = os.path.join(root, fn)
                    ext = file_ext(fn)
                    if fn.lower() in _SKIP_NAMES:
                        continue
                    if ext in COLOR_EXTS or ext in DICOM_EXTS or ext in NIFTI_EXTS or is_dicom_file(full):
                        out.append(full)
        elif os.path.isfile(p):
            out.append(p)
    seen: set[str] = set()
    unique = []
    for p in out:
        key = os.path.normcase(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def load_paths(paths, progress=None) -> tuple[list[ImageItem], list[tuple[str, str]]]:
    """Load files / folders. ``progress(done, total)`` may return False to cancel."""
    files = expand_paths(paths)
    items: list[ImageItem] = []
    errors: list[tuple[str, str]] = []
    for n, path in enumerate(files):
        if progress is not None and progress(n, len(files)) is False:
            break
        try:
            items.extend(load_file(path))
        except Exception as exc:  # report and keep loading the rest
            errors.append((path, f"{type(exc).__name__}: {exc}"))
    return sort_items(items), errors


def sort_items(items: list[ImageItem]) -> list[ImageItem]:
    """Keep the given order, but put the slices of each DICOM series together in slice order."""
    groups: dict = {}
    for item in items:
        key = item.series_key
        groups.setdefault(("series", key) if key is not None else ("single", id(item)), []).append(item)

    def slice_key(item: ImageItem):
        g = item.geometry
        return (
            g.position if g.position is not None else 0.0,
            g.instance_number if g.instance_number is not None else 0,
            g.frame_index,
            natural_key(item.name),
        )

    out: list[ImageItem] = []
    for key, members in groups.items():
        if key[0] == "series" and len(members) > 1:
            if not all(m.geometry.position is not None for m in members):
                for m in members:  # positions are only comparable when every slice has one
                    m.geometry.position = None
            members = sorted(members, key=slice_key)
        out.extend(members)
    return out


def assign_unique_names(items: list[ImageItem]) -> None:
    """Make display names unique (they are also used as export file stems)."""
    used: set[str] = set()
    for item in items:
        base = item.name
        name, n = base, 1
        while name.lower() in used:
            n += 1
            name = f"{base} ({n})"
        used.add(name.lower())
        item.name = name
