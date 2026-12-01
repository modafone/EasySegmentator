"""SAM3 inference (Hugging Face ``transformers`` implementation of facebook/sam3).

* point / box prompts and automatic mask generation use ``Sam3TrackerModel``
  (promptable visual segmentation: one object per prompt),
* text prompts use ``Sam3Model`` (promptable concept segmentation: every matching object).

Both are loaded lazily from the same checkpoint the first time they are needed.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .imaging import BoxPrompt, MaskResult, PointPrompt

DEFAULT_MODEL_ID = "facebook/sam3"


class ModelLoadError(RuntimeError):
    """The SAM3 model could not be loaded (message is meant to be shown to the user)."""


@dataclass
class AutoParams:
    points_per_side: int = 32
    pred_iou_thresh: float = 0.88
    stability_score_thresh: float = 0.95
    points_per_batch: int = 64


def _explain_load_error(model_id: str, exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if "gated" in low or "401" in low or "403" in low or "restricted" in low:
        return (
            f"The model '{model_id}' could not be downloaded (access denied).\n\n"
            "facebook/sam3 is a gated model: access has to be requested first.\n"
            "1. Request access at https://huggingface.co/facebook/sam3 and wait for the approval\n"
            "2. Create an access token (Read) at https://huggingface.co/settings/tokens\n"
            "3. Register the token with the menu Model > Set Hugging Face token...\n\n"
            f"Details: {text}"
        )
    if "connection" in low or "offline" in low or "timed out" in low or "resolve" in low:
        return f"The model '{model_id}' could not be fetched. Check the network connection.\n\nDetails: {text}"
    return f"The model '{model_id}' could not be loaded.\n\nDetails: {text}"


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


class Sam3Engine:
    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str | None = None, cache_size: int = 2):
        self.model_id = model_id
        self.requested_device = device
        self.tracker = None
        self.tracker_processor = None
        self.concept = None
        self.concept_processor = None
        self._pipeline = None
        self._cache_size = cache_size
        self._cache: OrderedDict = OrderedDict()

    # ------------------------------------------------------------------ loading
    @property
    def device(self):
        import torch

        if self.requested_device:
            return torch.device(self.requested_device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def device_label(self) -> str:
        import torch

        dev = self.device
        if dev.type == "cuda":
            return f"GPU ({torch.cuda.get_device_name(dev)})"
        return "CPU"

    def _from_pretrained(self, model_cls, processor_cls):
        try:
            model = model_cls.from_pretrained(self.model_id)
            processor = processor_cls.from_pretrained(self.model_id)
        except Exception as exc:
            raise ModelLoadError(_explain_load_error(self.model_id, exc)) from exc
        return model.to(self.device).eval(), processor

    def ensure_tracker(self, status=None):
        if self.tracker is None:
            if status:
                status("Loading the SAM3 model (point / box / automatic)... The first run downloads it, which takes a while")
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor

            self.tracker, self.tracker_processor = self._from_pretrained(Sam3TrackerModel, Sam3TrackerProcessor)
        return self.tracker, self.tracker_processor

    def ensure_concept(self, status=None):
        if self.concept is None:
            if status:
                status("Loading the SAM3 model (text)... The first run downloads it, which takes a while")
            from transformers import Sam3Model, Sam3Processor

            self.concept, self.concept_processor = self._from_pretrained(Sam3Model, Sam3Processor)
        return self.concept, self.concept_processor

    def unload(self):
        self.tracker = self.tracker_processor = self.concept = self.concept_processor = self._pipeline = None
        self._cache.clear()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ---------------------------------------------------------------- embedding
    def _cached(self, kind: str, cache_key, compute):
        """Image embeddings are the expensive part; keep the most recent ones."""
        if cache_key is None:
            return compute()
        key = (kind, cache_key)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        value = compute()
        self._cache[key] = value
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return value

    def _tracker_embedding(self, rgb: np.ndarray, cache_key):
        import torch

        model, processor = self.ensure_tracker()

        def compute():
            enc = processor(images=rgb, return_tensors="pt")
            with torch.no_grad():
                emb = model.get_image_embeddings(enc["pixel_values"].to(model.device, model.dtype))
            return emb, enc["original_sizes"]

        return self._cached("tracker", cache_key, compute)

    # ------------------------------------------------------------- segmentation
    def segment_points(self, rgb: np.ndarray, points: list[PointPrompt], cache_key=None) -> list[MaskResult | None]:
        """One mask per object number (positive points = include, negative points = exclude).

        The returned list is indexed by ``object number - 1`` (None = no points / empty mask).
        """
        import torch

        if not points:
            return []
        model, processor = self.ensure_tracker()
        emb, original_sizes = self._tracker_embedding(rgb, cache_key)
        results: list[MaskResult | None] = [None] * max(p.obj for p in points)
        for obj in sorted({p.obj for p in points}):
            group = [p for p in points if p.obj == obj]
            inputs = processor(
                input_points=[[[[float(p.x), float(p.y)] for p in group]]],
                input_labels=[[[1 if p.positive else 0 for p in group]]],
                original_sizes=original_sizes,
                return_tensors="pt",
            )
            with torch.no_grad():
                out = model(
                    image_embeddings=emb,
                    input_points=inputs["input_points"].to(model.device, model.dtype),
                    input_labels=inputs["input_labels"].to(model.device),
                    multimask_output=len(group) == 1,  # one click is ambiguous: take the best of 3 candidates
                )
            masks = processor.post_process_masks(out.pred_masks.float().cpu(), original_sizes)[0]  # (1, n, H, W)
            scores = out.iou_scores.float().cpu()[0, 0]
            best = int(torch.argmax(scores))
            results[obj - 1] = MaskResult.from_full(masks[0, best].numpy(), float(scores[best]), "point")
        return results

    def segment_boxes(self, rgb: np.ndarray, boxes: list[BoxPrompt], cache_key=None) -> list[MaskResult | None]:
        """One object per box. The returned list is aligned with ``boxes`` (None = empty mask)."""
        import torch

        if not boxes:
            return []
        model, processor = self.ensure_tracker()
        emb, original_sizes = self._tracker_embedding(rgb, cache_key)
        inputs = processor(input_boxes=[[b.as_xyxy() for b in boxes]], original_sizes=original_sizes, return_tensors="pt")
        with torch.no_grad():
            out = model(
                image_embeddings=emb,
                input_boxes=inputs["input_boxes"].to(model.device, model.dtype),
                multimask_output=False,
            )
        masks = processor.post_process_masks(out.pred_masks.float().cpu(), original_sizes)[0]  # (n_boxes, 1, H, W)
        scores = out.iou_scores.float().cpu()[0]
        return [MaskResult.from_full(masks[i, 0].numpy(), float(scores[i, 0]), "box") for i in range(len(boxes))]

    def segment_auto(self, rgb: np.ndarray, params: AutoParams | None = None) -> list[MaskResult]:
        """Automatic mask generation: prompt the model with a regular grid of points."""
        from PIL import Image

        params = params or AutoParams()
        model, processor = self.ensure_tracker()
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "mask-generation", model=model, image_processor=processor.image_processor, device=model.device
            )
        out = self._pipeline(
            Image.fromarray(rgb),
            points_per_batch=params.points_per_batch,
            points_per_crop=params.points_per_side,
            pred_iou_thresh=params.pred_iou_thresh,
            stability_score_thresh=params.stability_score_thresh,
        )
        scores = [float(s) for s in _to_numpy(out["scores"]).reshape(-1)]
        results = [MaskResult.from_full(_to_numpy(m), s, "auto") for m, s in zip(out["masks"], scores)]
        results = [r for r in results if r is not None]
        results.sort(key=lambda r: r.area, reverse=True)  # large first, so small objects stay visible on top
        return results

    def segment_text(self, rgb: np.ndarray, text: str, threshold: float = 0.5, cache_key=None) -> list[MaskResult]:
        """Every object matching the (English, short noun phrase) text prompt."""
        import torch

        text = text.strip()
        if not text:
            return []
        model, processor = self.ensure_concept()

        def compute():
            enc = processor(images=rgb, return_tensors="pt")
            with torch.no_grad():
                embeds = model.get_vision_features(pixel_values=enc["pixel_values"].to(model.device, model.dtype))
            return embeds, enc["original_sizes"]

        vision_embeds, original_sizes = self._cached("concept", cache_key, compute)
        text_inputs = processor(text=text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(vision_embeds=vision_embeds, **text_inputs)
        res = processor.post_process_instance_segmentation(
            outputs, threshold=threshold, mask_threshold=0.5, target_sizes=original_sizes.tolist()
        )[0]
        scores = res["scores"].float().cpu().numpy()
        masks = res["masks"].cpu().numpy().astype(bool)
        order = np.argsort(-scores)
        results = [MaskResult.from_full(masks[i], float(scores[i]), f"text: {text}") for i in order]
        return [r for r in results if r is not None]
