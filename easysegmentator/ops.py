"""GUI independent operations: storing results, copying box prompts, finding series."""
from __future__ import annotations

from .imaging import ImageItem, MaskResult

MIN_BOX = 2.0  # smallest usable box edge length [pixel]


def apply_results(item: ImageItem, results: list[MaskResult | None], append: bool = False) -> int:
    """Store segmentation results in ``item`` and number the objects.

    ``results`` may contain ``None`` (prompt without mask) so that the object number of a
    box prompt stays ``box index + 1``; this keeps colours consistent between slices.
    """
    base = max((m.label for m in item.masks), default=0) if append else 0
    new: list[MaskResult] = []
    for i, result in enumerate(results):
        if result is None:
            continue
        result.label = base + i + 1
        new.append(result)
    item.masks = (item.masks + new) if append else new
    return len(new)


def copy_boxes(src: ImageItem, dst: ImageItem, replace: bool = True) -> int:
    """Copy the box prompts of ``src`` to ``dst`` (clamped to the size of ``dst``)."""
    copied = []
    for box in src.boxes:
        c = box.clamped(dst.width, dst.height)
        if c.width >= MIN_BOX and c.height >= MIN_BOX:
            copied.append(c)
    if copied:  # nothing copyable (e.g. much smaller image): leave the boxes of ``dst`` untouched
        dst.boxes = copied if replace else dst.boxes + copied
    return len(copied)


def series_of(items: list[ImageItem], item: ImageItem | None) -> list[ImageItem]:
    """Slices of the DICOM series ``item`` belongs to, in list (= slice) order."""
    if item is None or item.series_key is None:
        return []
    key = item.series_key
    return [it for it in items if it.series_key == key]
