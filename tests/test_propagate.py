"""3D segmentation: box prompts propagated through a stack of images.

SAM3 is replaced by a segmenter that returns the bright pixels inside each box, so that the
expected result is known exactly. These tests check the propagation, not SAM3.
"""
import numpy as np
import pytest
from PySide6 import QtCore

from conftest import wait_idle, write_ct_slice
from easysegmentator.app import MainWindow
from easysegmentator.imaging import BoxPrompt, ImageItem, MaskResult
from easysegmentator.ops import apply_object_masks, box_numbers
from easysegmentator.propagate import PropagationParams, box_around, propagate_boxes

H, W, N = 60, 80, 12
RADIUS = [0, 0, 3, 6, 9, 10, 9, 6, 3, 0, 0, 0]  # object 1: a disc that moves 2 px per image and ends on both sides
YY, XX = np.mgrid[0:H, 0:W]


def truth(k: int) -> dict:
    """Ground truth masks of image ``k``: {"A": disc, "B": box on every image, "C": box on images 4..6}."""
    out = {"B": (XX >= 55) & (XX < 65) & (YY >= 40) & (YY < 48)}
    if RADIUS[k]:
        out["A"] = (XX - (20 + 2 * k)) ** 2 + (YY - 30) ** 2 <= RADIUS[k] ** 2
    if 4 <= k <= 6:
        out["C"] = (XX >= 5) & (XX < 15) & (YY >= 48) & (YY < 56)
    return out


AREA_R3 = int(truth(2)["A"].sum())  # 29 pixels
AREA_R6 = int(truth(3)["A"].sum())  # 113 pixels


def bright_inside(image: np.ndarray, boxes) -> list:
    """Stand-in for SAM3: the bright pixels inside each box."""
    out = []
    for box in boxes:
        x1, y1, x2, y2 = box.as_xyxy()
        mask = np.zeros(image.shape[:2], bool)
        ys, xs = slice(int(np.floor(y1)), int(np.ceil(y2))), slice(int(np.floor(x1)), int(np.ceil(x2)))
        mask[ys, xs] = image[ys, xs] > 100
        out.append(MaskResult.from_full(mask, 0.9, "box"))
    return out


def make_stack() -> list[ImageItem]:
    stack = []
    for k in range(N):
        gray = np.zeros((H, W), np.uint8)
        for mask in truth(k).values():
            gray[mask] = 200
        stack.append(ImageItem(path=f"/p/{k:02d}.png", name=f"{k:02d}.png", data=np.repeat(gray[:, :, None], 3, 2)))
    return stack


def user_box(k: int, name: str) -> BoxPrompt:
    return box_around(MaskResult.from_full(truth(k)[name]), 2)


def run(stack, start, prompts, **params):
    """Run the propagation; returns (result, {image index: {object: mask}}, {image index: {object: box} | None})."""
    masks, boxes = {}, {}

    def on_slice(item, slice_masks, slice_boxes):
        k = stack.index(item)
        assert k not in masks, "an image was reported twice"
        masks[k], boxes[k] = slice_masks, slice_boxes

    result = propagate_boxes(stack, start, prompts, lambda item, b: bright_inside(item.data[:, :, 0], b),
                             PropagationParams(**params), on_slice=on_slice)
    return result, masks, boxes


# ----------------------------------------------------------------------------- logic
def test_box_around_adds_margin_and_stays_inside_the_image():
    mask = MaskResult.from_full(truth(5)["A"])  # disc: x 20..40, y 20..40 (inclusive)
    assert box_around(mask, 0).as_xyxy() == [20, 20, 41, 41]  # encloses the pixels completely
    assert box_around(mask, 5).as_xyxy() == [15, 15, 46, 46]
    assert box_around(mask, 500).as_xyxy() == [0, 0, W, H]
    corner = np.zeros((H, W), bool)
    corner[0, 0] = True
    assert box_around(MaskResult.from_full(corner), 3).as_xyxy() == [0, 0, 4, 4]
    assert box_around(MaskResult.from_full(corner), 0).as_xyxy() == [0, 0, 1.5, 1.5]  # still a usable box


def test_object_is_followed_in_both_directions_until_it_gets_small():
    stack = make_stack()
    result, masks, boxes = run(stack, 5, {1: user_box(5, "A")}, margin=6, min_area=AREA_R3)
    # the disc has AREA_R3 pixels on images 2 and 8: "area <= stop area" ends the object there
    assert result.extent == {1: [3, 4, 5, 6, 7]} and not result.cancelled
    assert result.processed == 7  # images 2..8 were segmented; the rest was not
    for k in range(N):
        assert sorted(masks[k]) == ([1] if 3 <= k <= 7 else [])  # every image is reported, also the empty ones
    for k in range(3, 8):
        assert np.array_equal(masks[k][1].full(), truth(k)["A"])
    # the box of an image is the box around the mask of its neighbour, plus the margin
    assert boxes[5] is None  # start image: the user's boxes
    assert boxes[6][1].as_xyxy() == box_around(masks[5][1], 6).as_xyxy() == [14, 14, 47, 47]
    assert boxes[7][1].as_xyxy() == box_around(masks[6][1], 6).as_xyxy()
    assert boxes[4][1].as_xyxy() == box_around(masks[5][1], 6).as_xyxy()
    assert boxes[3][1].as_xyxy() == box_around(masks[4][1], 6).as_xyxy()
    assert boxes[8] == {} and boxes[0] == {}


def test_stop_area_is_respected():
    stack = make_stack()
    assert run(stack, 5, {1: user_box(5, "A")}, margin=6, min_area=AREA_R3 - 1)[0].extent == {1: [2, 3, 4, 5, 6, 7, 8]}
    assert run(stack, 5, {1: user_box(5, "A")}, margin=6, min_area=AREA_R6)[0].extent == {1: [4, 5, 6]}
    assert run(stack, 5, {1: user_box(5, "A")}, margin=6, min_area=0)[0].extent == {1: [2, 3, 4, 5, 6, 7, 8]}


def test_margin_lets_the_box_follow_a_moving_growing_object():
    stack = make_stack()
    start = {1: user_box(3, "A")}  # from image 3 the disc moves and grows
    _, tight, _ = run(stack, 3, start, margin=0, min_area=AREA_R3, direction="forward")
    _, loose, _ = run(stack, 3, start, margin=6, min_area=AREA_R3, direction="forward")
    assert not np.array_equal(tight[4][1].full(), truth(4)["A"])  # without margin the box cuts the object
    assert tight[4][1].area < truth(4)["A"].sum()
    for k in range(3, 8):
        assert np.array_equal(loose[k][1].full(), truth(k)["A"])


def test_direction():
    stack = make_stack()
    result, masks, _ = run(stack, 5, {1: user_box(5, "A")}, margin=6, min_area=AREA_R3, direction="forward")
    assert result.extent == {1: [5, 6, 7]} and sorted(masks) == [5, 6, 7, 8, 9, 10, 11]  # earlier images untouched
    result, masks, _ = run(stack, 5, {1: user_box(5, "A")}, margin=6, min_area=AREA_R3, direction="backward")
    assert result.extent == {1: [3, 4, 5]} and sorted(masks) == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        run(stack, 5, {1: user_box(5, "A")}, direction="sideways")


def test_objects_end_independently_and_keep_their_numbers():
    stack = make_stack()
    prompts = {1: user_box(5, "A"), 2: user_box(5, "B"), 7: user_box(5, "C")}
    result, masks, boxes = run(stack, 5, prompts, margin=6, min_area=AREA_R3)
    assert result.extent == {1: [3, 4, 5, 6, 7], 2: list(range(N)), 7: [4, 5, 6]}  # B reaches both ends of the stack
    assert result.processed == N
    assert sorted(masks[4]) == [1, 2, 7] and sorted(masks[3]) == [1, 2] and sorted(masks[0]) == [2]
    assert np.array_equal(masks[0][2].full(), truth(0)["B"]) and np.array_equal(masks[6][7].full(), truth(6)["C"])
    assert sorted(boxes[3]) == [1, 2] and sorted(boxes[11]) == [2]


def test_start_image_without_mask_leaves_the_other_images_alone():
    stack = make_stack()
    result, masks, _ = run(stack, 0, {1: BoxPrompt(10, 10, 30, 30)}, margin=6, min_area=AREA_R3)  # empty region
    assert result.extent == {1: []} and result.processed == 1 and masks == {0: {}}
    result, masks, _ = run(stack, 5, {1: user_box(5, "A")}, margin=6, min_area=10_000)  # everything is "too small"
    assert result.extent == {1: []} and masks == {5: {}}
    assert propagate_boxes(stack, 5, {}, None, PropagationParams()).processed == 0


def test_cancel_stops_before_the_next_image():
    stack = make_stack()
    seen = []

    def segment(item, boxes):
        seen.append(stack.index(item))
        return bright_inside(item.data[:, :, 0], boxes)

    result = propagate_boxes(stack, 5, {1: user_box(5, "A")}, segment, PropagationParams(margin=6, min_area=AREA_R3),
                             cancelled=lambda: len(seen) >= 2)
    assert result.cancelled and seen == [5, 6] and result.extent == {1: [5, 6]}


def test_box_numbers_and_object_masks():
    boxes = [BoxPrompt(0, 0, 5, 5), BoxPrompt(0, 0, 5, 5, obj=4), BoxPrompt(0, 0, 5, 5), BoxPrompt(0, 0, 5, 5, obj=4)]
    assert box_numbers(boxes) == [1, 4, 2, 3]  # hand drawn boxes: smallest free numbers; a duplicate is renumbered
    assert box_numbers(boxes, reserved={1, 2, 3}) == [5, 4, 6, 7]
    assert box_numbers([BoxPrompt(0, 0, 5, 5)] * 3) == [1, 2, 3] and box_numbers([]) == []
    assert BoxPrompt(9, 9, 1, 1, obj=3).normalized().obj == 3 and BoxPrompt(1, 1, 9, 9, obj=3).clamped(5, 5).obj == 3

    item = make_stack()[5]
    old = {k: MaskResult.from_full(truth(5)[n]) for k, n in ((1, "A"), (2, "B"), (3, "C"))}
    apply_object_masks(item, old, set())
    new = MaskResult.from_full(truth(5)["B"])
    assert apply_object_masks(item, {2: new}, {1, 2}, keep_others=True) == 1
    assert [m.label for m in item.masks] == [2, 3] and item.masks[0] is new  # 1 ended here, 3 is another object
    apply_object_masks(item, {}, {2})
    assert item.masks == []


# ------------------------------------------------------------------------------- GUI
class BrightEngine:
    """Stand-in for Sam3Engine with the segmenter above."""

    model_id, tracker, concept = "fake", None, None

    def ensure_tracker(self, status=None):
        pass

    def device_label(self):
        return "CPU"

    def segment_boxes(self, rgb, boxes, cache_key=None):
        return bright_inside(rgb[:, :, 0], boxes)


@pytest.fixture
def win(qapp, dialogs, tmp_path):
    folder = tmp_path / "ct"
    folder.mkdir()
    for k in range(N):  # a CT series: soft tissue (60 HU) objects in air
        hu = np.full((H, W), -1000, np.int32)
        for mask in truth(k).values():
            hu[mask] = 60
        write_ct_slice(folder / f"IM{k:03d}.dcm", hu + 1024, z=k * 2.0, series_uid="7.7", instance=k + 1)
    w = MainWindow(engine=BrightEngine())
    w.settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    w.resize(1400, 900)
    w.show()
    assert w.open_paths([str(folder)]) == N
    w.spin_margin.setValue(6)
    w.spin_min_area.setValue(AREA_R3)
    qapp.processEvents()
    yield w
    w.close()


def labels(win):
    return [[m.label for m in it.masks] for it in win.items]


def run_3d(win, index, boxes):
    win.set_index(index)
    win.current.boxes = boxes
    win.btn_run_3d.click()
    wait_idle(win)


def test_3d_segmentation_from_one_image(win):
    run_3d(win, 5, [user_box(5, "A"), user_box(5, "B")])
    assert labels(win) == [[2], [2], [2], [1, 2], [1, 2], [1, 2], [1, 2], [1, 2], [2], [2], [2], [2]]
    for k in range(N):
        for mask in win.items[k].masks:
            assert np.array_equal(mask.full(), truth(k)["A" if mask.label == 1 else "B"])
    # boxes: the start image keeps the user's boxes; the other images show the boxes that were used
    assert [b.as_xyxy() for b in win.items[5].boxes] == [user_box(5, "A").as_xyxy(), user_box(5, "B").as_xyxy()]
    assert [b.obj for b in win.items[5].boxes] == [1, 2]
    used = win.items[6].boxes
    assert [b.obj for b in used] == [1, 2]
    assert used[0].as_xyxy() == box_around(win.items[5].masks[0], 6).as_xyxy() == [14, 14, 47, 47]
    assert [b.obj for b in win.items[8].boxes] == [2] and [b.obj for b in win.items[0].boxes] == [2]
    assert win.list.item(4).text().endswith("[2]") and win.list.item(0).text().endswith("[1]")
    message = win.statusBar().currentMessage()
    assert "12 image(s) segmented" in message and "#1: 5 image(s)" in message and "#2: 12 image(s)" in message
    win._rebuild_3d()
    assert win.view3d.mesh_count == 2 and "Masks on 12 of 12 images" in win.view3d.info.text()


def test_rerun_replaces_the_previous_result(win):
    run_3d(win, 5, [user_box(5, "A"), user_box(5, "B")])
    win.spin_min_area.setValue(AREA_R6)  # ends object 1 earlier; object 2 (80 px) is now below the stop area
    run_3d(win, 5, win.items[5].boxes)
    assert labels(win) == [[], [], [], [], [1], [1], [1], [], [], [], [], []]  # no stale masks are left
    assert [[b.obj for b in it.boxes] for it in win.items[3:8]] == [[], [1], [1, 2], [1], []]

    win.spin_min_area.setValue(AREA_R3)
    win.cmb_direction.setCurrentIndex(win.cmb_direction.findData("forward"))
    run_3d(win, 5, win.items[5].boxes)  # next images only: the previous images keep what they had
    assert labels(win) == [[], [], [], [], [1], [1, 2], [1, 2], [1, 2], [2], [2], [2], [2]]


def test_add_keeps_the_other_objects(win):
    run_3d(win, 5, [user_box(5, "A"), user_box(5, "B")])
    win.chk_append.setChecked(True)
    run_3d(win, 5, [user_box(5, "C")])  # a new box, drawn by hand: gets a number that is not in use
    assert win.items[5].boxes[0].obj == 3
    assert labels(win) == [[2], [2], [2], [1, 2], [1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2], [2], [2], [2], [2]]
    assert np.array_equal(win.items[4].masks[2].full(), truth(4)["C"])
    assert [b.obj for b in win.items[4].boxes] == [1, 2, 3] and [b.obj for b in win.items[3].boxes] == [1, 2]


def test_ordinary_run_uses_the_numbers_of_the_boxes(win):
    run_3d(win, 5, [user_box(5, "A"), user_box(5, "B")])
    win.set_index(7)
    del win.current.boxes[0]  # only the box of object 2 is left
    win.btn_run.click()
    wait_idle(win)
    assert [m.label for m in win.current.masks] == [2]  # still object 2 (same colour in 2D and 3D)
    assert labels(win)[6] == [1, 2]


def test_3d_segmentation_needs_boxes_and_a_stack(win, dialogs, tmp_path):
    from PIL import Image

    win.set_index(5)
    win.btn_run_3d.click()
    assert dialogs[-1][1] == "3D segmentation" and "No bounding box" in dialogs[-1][2] and not win.busy
    run_3d(win, 0, [BoxPrompt(10, 10, 30, 30)])  # nothing bright inside this box
    assert "No mask larger than the stop area" in dialogs[-1][2] and labels(win) == [[]] * N

    Image.fromarray(np.full((33, 44, 3), 200, np.uint8)).save(tmp_path / "single.png")
    win.open_paths([str(tmp_path / "single.png")])
    win.current.boxes = [BoxPrompt(5, 5, 30, 30)]
    win.btn_run_3d.click()
    assert "two or more images" in dialogs[-1][2] and not win.busy and win.current.masks == []


def test_3d_segmentation_with_real_transformers_models(win, tiny_engine, dialogs):
    """The same GUI path with the real SAM3 classes (tiny random weights): must run without an error."""
    win.engine = tiny_engine
    win.spin_min_area.setValue(0)
    run_3d(win, 5, [user_box(5, "A"), user_box(5, "B")])
    assert not [d for d in dialogs if d[0] == "critical"]
    assert all(m.shape == (H, W) and m.label in (1, 2) for it in win.items for m in it.masks)
