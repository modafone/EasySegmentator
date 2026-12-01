"""SAM3 wiring, exercised with tiny randomly initialised models (real transformers classes, no download).

These tests check shapes, prompt handling and bookkeeping. They say nothing about segmentation
quality: that needs the real facebook/sam3 weights.
"""
import numpy as np
import pytest

from easysegmentator.engine import AutoParams, ModelLoadError, Sam3Engine, _explain_load_error
from easysegmentator.imaging import BoxPrompt, PointPrompt


@pytest.fixture
def rgb():
    return np.random.default_rng(1).integers(0, 255, (90, 120, 3), dtype=np.uint8)


def test_boxes_give_one_result_per_box(tiny_engine, rgb):
    boxes = [BoxPrompt(10, 10, 50, 60), BoxPrompt(100, 80, 20, 30), BoxPrompt(0, 0, 120, 90)]
    results = tiny_engine.segment_boxes(rgb, boxes)
    assert len(results) == 3
    for r in results:
        assert r is None or (r.shape == (90, 120) and r.source == "box" and r.full().shape == (90, 120))


def test_points_are_grouped_by_object(tiny_engine, rgb):
    points = [PointPrompt(30, 40, True, 1), PointPrompt(60, 50, False, 1), PointPrompt(100, 20, True, 3)]
    results = tiny_engine.segment_points(rgb, points)
    assert len(results) == 3 and results[1] is None  # object 2 has no points
    assert tiny_engine.segment_points(rgb, []) == []


def test_automatic_mode_returns_full_size_masks(tiny_engine, rgb):
    results = tiny_engine.segment_auto(rgb, AutoParams(points_per_side=6, pred_iou_thresh=0.0, stability_score_thresh=0.0))
    assert all(r.shape == (90, 120) and r.source == "auto" for r in results)
    areas = [r.area for r in results]
    assert areas == sorted(areas, reverse=True)


def test_text_prompt(tiny_engine, rgb):
    results = tiny_engine.segment_text(rgb, "cat", threshold=0.0)
    assert all(r.shape == (90, 120) and r.source == "text: cat" for r in results)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)
    assert tiny_engine.segment_text(rgb, "   ") == []
    assert tiny_engine.segment_text(rgb, "cat", threshold=1.0) == []


def test_embedding_cache_is_keyed_and_bounded(tiny_engine, rgb):
    tiny_engine._cache.clear()
    box = [BoxPrompt(10, 10, 50, 60)]
    first = tiny_engine.segment_boxes(rgb, box, cache_key=("a", 40.0, 400.0))
    again = tiny_engine.segment_boxes(rgb, box, cache_key=("a", 40.0, 400.0))
    assert len(tiny_engine._cache) == 1
    assert (first[0] is None) == (again[0] is None)
    if first[0] is not None:
        assert np.array_equal(first[0].full(), again[0].full())
    # a different window is a different input image: it must not reuse the embedding
    tiny_engine.segment_boxes(255 - rgb, box, cache_key=("a", -600.0, 1500.0))
    assert len(tiny_engine._cache) == 2
    tiny_engine.segment_boxes(rgb, box, cache_key=("b",))
    assert len(tiny_engine._cache) == 2  # bounded


def test_load_failure_is_explained():
    gated = OSError("You are trying to access a gated repo. 401 Client Error. Access to model facebook/sam3 is restricted.")
    assert "Request access" in _explain_load_error("facebook/sam3", gated)
    assert "network connection" in _explain_load_error("facebook/sam3", OSError("Connection error"))
    with pytest.raises(ModelLoadError):
        Sam3Engine(model_id="/nonexistent/model/folder", device="cpu").ensure_tracker()
