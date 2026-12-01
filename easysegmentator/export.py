"""Rendering of masks (label image / overlay) and saving them as image files."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .imaging import COLOR_EXTS, DICOM_EXTS, NIFTI_EXTS, ImageItem, color_for

_EXT_RE = re.compile(
    r"\.(?:"
    + "|".join(re.escape(e[1:]) for e in sorted(COLOR_EXTS | DICOM_EXTS | NIFTI_EXTS, key=len, reverse=True))
    + r")(?=$| \[| \()",
    re.IGNORECASE,
)


@dataclass
class SaveOptions:
    binary: bool = True  # <name>_mask.png   : all objects, 0 / 255
    label: bool = True  # <name>_label.png  : pixel value = object number (0 = background)
    per_object: bool = False  # <name>_objNNN.png : one 0 / 255 image per object
    overlay: bool = False  # <name>_overlay.png: masks drawn on the displayed image
    include_empty: bool = False  # also write (empty) files for images without masks
    alpha: float = 0.45


def label_image(item: ImageItem) -> np.ndarray:
    """uint16 (H, W): 0 = background, otherwise the object number. Later objects win where masks overlap."""
    out = np.zeros((item.height, item.width), dtype=np.uint16)
    for m in item.masks:
        x0, y0, x1, y1 = m.bbox
        out[y0:y1, x0:x1][m.crop] = m.label
    return out


def _outline(crop: np.ndarray) -> np.ndarray:
    p = np.pad(crop, 1)
    interior = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return crop & ~interior


def overlay_rgba(item: ImageItem, alpha: float = 0.45, outline: bool = True) -> np.ndarray:
    """uint8 (H, W, 4) image of the masks (transparent background)."""
    out = np.zeros((item.height, item.width, 4), dtype=np.uint8)
    a = int(round(255 * min(max(alpha, 0.0), 1.0)))
    edge_alpha = min(255, a + 110)
    for m in item.masks:
        x0, y0, x1, y1 = m.bbox
        view = out[y0:y1, x0:x1]
        view[m.crop] = (*color_for(m.label - 1), a)
        if outline:
            view[_outline(m.crop)] = (*color_for(m.label - 1), edge_alpha)
    return out


def overlay_rgb(item: ImageItem, alpha: float = 0.45) -> np.ndarray:
    """uint8 (H, W, 3): the displayed image with the masks blended in."""
    base = item.display_rgb().astype(np.float32)
    rgba = overlay_rgba(item, alpha)
    w = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(base * (1.0 - w) + rgba[:, :, :3].astype(np.float32) * w + 0.5, 0, 255).astype(np.uint8)


def safe_stem(name: str) -> str:
    """File name stem for an image name ("ct001.dcm [frame 2]" -> "ct001_frame_2", "a.nii.gz" -> "a")."""
    stem = _EXT_RE.sub("", name)
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem)
    stem = re.sub(r"[\[\]()]", "", stem).strip(" .")
    stem = re.sub(r"\s+", "_", stem)
    return stem or "image"


def unique_stems(items: list[ImageItem]) -> list[str]:
    used: set[str] = set()
    out = []
    for item in items:
        base = safe_stem(item.name)
        stem, n = base, 1
        while stem.lower() in used:
            n += 1
            stem = f"{base}_{n}"
        used.add(stem.lower())
        out.append(stem)
    return out


def planned_files(items: list[ImageItem], options: SaveOptions | None = None, only: list[ImageItem] | None = None):
    """``(item, kind, file name, mask)`` for every file ``save_items`` would write.

    File names are derived from all ``items`` (so they do not depend on what is saved);
    ``only`` restricts the output to some of them.
    """
    opts = options or SaveOptions()
    plan = []
    for item, stem in zip(items, unique_stems(items)):
        if only is not None and not any(item is o for o in only):
            continue
        if not item.masks and not opts.include_empty:
            continue
        if opts.binary:
            plan.append((item, "binary", f"{stem}_mask.png", None))
        if opts.label:
            plan.append((item, "label", f"{stem}_label.png", None))
        if opts.per_object:
            plan.extend((item, "object", f"{stem}_obj{m.label:03d}.png", m) for m in item.masks)
        if opts.overlay:
            plan.append((item, "overlay", f"{stem}_overlay.png", None))
    return plan


def save_items(
    items: list[ImageItem], out_dir: str, options: SaveOptions | None = None, progress=None,
    only: list[ImageItem] | None = None,
):
    """Write the mask images of ``items`` (or of ``only``, a subset of them) into ``out_dir``.

    Returns ``(written file paths, number of images skipped because they have no mask)``.
    """
    opts = options or SaveOptions()
    os.makedirs(out_dir, exist_ok=True)
    plan = planned_files(items, opts, only)
    wide = any(m.label > 255 for item in items for m in item.masks)  # one bit depth for the whole batch
    written: list[str] = []
    for n, (item, kind, name, mask) in enumerate(plan):
        if progress is not None and progress(n, len(plan)) is False:
            break
        if kind == "binary":
            array = np.where(label_image(item) > 0, 255, 0).astype(np.uint8)
        elif kind == "label":
            labels = label_image(item)
            array = labels if wide else labels.astype(np.uint8)
        elif kind == "object":
            array = np.where(mask.full(), 255, 0).astype(np.uint8)
        else:
            array = overlay_rgb(item, opts.alpha)
        path = os.path.join(out_dir, name)
        Image.fromarray(array).save(path, format="PNG")
        written.append(path)
    targets = items if only is None else only
    skipped = 0 if opts.include_empty else sum(1 for item in targets if not item.masks)
    return written, skipped
