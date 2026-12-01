"""3D segmentation: propagate bounding box prompts through a stack of images.

One image is segmented with the boxes drawn by the user. The bounding box of every mask,
enlarged by a margin, becomes the box prompt of the neighbouring image; that image is
segmented, and so on. An object ends where its mask has no more than ``min_area`` pixels
(that mask is not kept), or at the end of the stack.
"""
from __future__ import annotations

from dataclasses import dataclass

from .imaging import BoxPrompt, ImageItem, MaskResult
from .ops import MIN_BOX

DIRECTIONS = ("both", "forward", "backward")


@dataclass
class PropagationParams:
    margin: float = 5.0  # [pixel] added on every side of the bounding box of a mask
    min_area: int = 50  # [pixel] an object ends where its mask has this many pixels or fewer
    direction: str = "both"  # "both" | "forward" (next images) | "backward" (previous images)


@dataclass
class PropagationResult:
    extent: dict[int, list[int]]  # object number -> indices (in the stack) of the images with a mask of it
    processed: int  # number of images that were segmented
    cancelled: bool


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
    ``segment(item, boxes)`` returns one ``MaskResult`` (or None) per box.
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

    def finish(was_cancelled: bool) -> PropagationResult:
        return PropagationResult({k: sorted(v) for k, v in extent.items()}, processed, was_cancelled)

    def run(index: int, boxes: dict[int, BoxPrompt]) -> dict[int, MaskResult]:
        nonlocal processed
        labels = sorted(boxes)
        results = segment(stack[index], [boxes[k] for k in labels])
        processed += 1
        kept = {k: r for k, r in zip(labels, results) if r is not None and r.area > params.min_area}
        for label in kept:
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
