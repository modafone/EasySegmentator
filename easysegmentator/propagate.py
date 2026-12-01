"""3D segmentation: propagate bounding box prompts through a stack of images.

One image is segmented with the boxes drawn by the user. The bounding box of every mask,
enlarged by a margin, becomes the box prompt of the neighbouring image; that image is
segmented, and so on. An object ends where its mask has no more than ``min_area`` pixels
(that mask is not kept), or at the end of the stack.

Small connected regions are deleted from every mask before it is used: SAM3 sometimes
adds a few stray pixels, and a stray region would enlarge the box of the next image and
so pull in more of them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imaging import BoxPrompt, ImageItem, MaskResult
from .ops import MIN_BOX

DIRECTIONS = ("both", "forward", "backward")


@dataclass
class PropagationParams:
    margin: float = 5.0  # [pixel] added on every side of the bounding box of a mask
    min_area: int = 50  # [pixel] an object ends where its mask has this many pixels or fewer
    remove_area: int = 20  # [pixel] connected regions of a mask with this many pixels or fewer are deleted (0: off)
    direction: str = "both"  # "both" | "forward" (next images) | "backward" (previous images)


@dataclass
class PropagationResult:
    extent: dict[int, list[int]]  # object number -> indices (in the stack) of the images with a mask of it
    processed: int  # number of images that were segmented
    cancelled: bool
    removed: int = 0  # number of small regions that were deleted from the masks


def remove_small_regions(mask: MaskResult, max_area: int) -> tuple[MaskResult | None, int]:
    """Delete the connected regions of ``mask`` that have ``max_area`` pixels or fewer.

    Pixels that touch at an edge or at a corner belong to the same region (8-connectivity).
    Returns the cleaned mask (None if nothing is left) and the number of regions deleted.
    """
    if max_area <= 0:
        return mask, 0
    from scipy import ndimage

    regions, count = ndimage.label(mask.crop, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(regions.ravel(), minlength=count + 1)
    small = sizes <= max_area
    small[0] = False  # background
    deleted = int(small.sum())
    if deleted == 0:
        return mask, 0
    if deleted == count:
        return None, deleted
    crop = mask.crop & ~small[regions]
    rows, cols = np.flatnonzero(crop.any(axis=1)), np.flatnonzero(crop.any(axis=0))
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    x0, y0 = mask.bbox[0], mask.bbox[1]
    cleaned = MaskResult((x0 + c0, y0 + r0, x0 + c1, y0 + r1), crop[r0:r1, c0:c1].copy(), mask.shape,
                         mask.score, mask.source, mask.label)
    return cleaned, deleted


def box_around(mask: MaskResult, margin: float) -> BoxPrompt:
    """Bounding box of ``mask`` plus ``margin`` pixels on every side, clamped to the image."""
    x0, y0, x1, y1 = mask.bbox  # x1 / y1 are exclusive: the box encloses the pixels completely
    height, width = mask.shape
    pad_x = max(0.0, (MIN_BOX - (x1 - x0)) / 2.0 - margin)  # never smaller than a usable box
    pad_y = max(0.0, (MIN_BOX - (y1 - y0)) / 2.0 - margin)
    box = BoxPrompt(x0 - margin - pad_x, y0 - margin - pad_y, x1 + margin + pad_x, y1 + margin + pad_y)
    return box.clamped(width, height)


def propagate_boxes(stack: list[ImageItem], start: int, prompts: dict[int, BoxPrompt], segment,
                    params: PropagationParams, on_slice=None, cancelled=None) -> PropagationResult:
    """Segment ``stack[start]`` with ``prompts`` and follow every object through the stack.

    ``prompts`` maps object numbers to the boxes on the start image.
    ``segment(item, boxes)`` returns one ``MaskResult`` (or None) per box. Small regions are
    deleted from every mask first (``params.remove_area``); the stop area and the box of the
    next image refer to the mask that is left.
    ``on_slice(item, masks, boxes)`` is called for the start image and then for every image in
    the chosen direction(s), also behind the place where the objects ended (with empty
    dictionaries), so that results of an earlier run can be replaced. ``masks`` maps object
    numbers to the masks that are kept and ``boxes`` to the box prompts that produced them
    (None on the start image: its boxes are the user's). If the start image gives no mask at
    all, the other images are not touched. ``cancelled()`` is polled before every image.
    """
    if params.direction not in DIRECTIONS:
        raise ValueError(f"unknown direction {params.direction!r}")
    cancelled = cancelled or (lambda: False)
    extent: dict[int, list[int]] = {label: [] for label in sorted(prompts)}
    processed = 0
    removed = 0

    def finish(was_cancelled: bool) -> PropagationResult:
        return PropagationResult({k: sorted(v) for k, v in extent.items()}, processed, was_cancelled, removed)

    def run(index: int, boxes: dict[int, BoxPrompt]) -> dict[int, MaskResult]:
        nonlocal processed, removed
        labels = sorted(boxes)
        results = segment(stack[index], [boxes[k] for k in labels])
        processed += 1
        kept: dict[int, MaskResult] = {}
        for label, result in zip(labels, results):
            if result is None:
                continue
            result, deleted = remove_small_regions(result, params.remove_area)
            removed += deleted
            if result is not None and result.area > params.min_area:
                kept[label] = result
                extent[label].append(index)
        return kept

    if not prompts:
        return finish(False)
    if cancelled():
        return finish(True)
    item = stack[start]
    first = run(start, {k: b.clamped(item.width, item.height) for k, b in prompts.items()})
    if on_slice is not None:
        on_slice(item, first, None)
    if not first:  # nothing to follow (bad box?): leave the results of the other images alone
        return finish(False)

    steps = {"both": (1, -1), "forward": (1,), "backward": (-1,)}[params.direction]
    for step in steps:
        boxes = {k: box_around(m, params.margin) for k, m in first.items()}
        index = start + step
        while 0 <= index < len(stack):
            if cancelled():
                return finish(True)
            masks: dict[int, MaskResult] = run(index, boxes) if boxes else {}
            if on_slice is not None:
                on_slice(stack[index], masks, {k: boxes[k] for k in masks})
            boxes = {k: box_around(m, params.margin) for k, m in masks.items()}
            index += step
    return finish(False)
