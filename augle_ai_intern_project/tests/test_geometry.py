"""Geometry correctness tests for the OpenCV pipeline and COCO validator."""
import copy
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coco_utils import validate_coco  # noqa: E402
from dataset import (AugmentConfig, build_affine, denormalize_image,  # noqa: E402
                     encode_targets, letterbox_matrix, normalize_image,
                     random_affine_matrix, rasterize_polygons,
                     transform_annotations, transform_points, warp_image)

SIZE = 256


def _area(box):
    return (box[0, 2] - box[0, 0]) * (box[0, 3] - box[0, 1])


def test_letterbox_maps_corners_and_centres_image():
    m = letterbox_matrix(width=512, height=256, size=SIZE)
    pts = transform_points(np.array([[0, 0], [512, 256]], float), m)
    assert np.allclose(pts, [[0, 64], [256, 192]])


def test_axis_aligned_box_through_letterbox():
    m = letterbox_matrix(400, 200, SIZE)
    boxes, keep, _ = transform_annotations(
        np.array([[40, 20, 100, 60]], float), [[]], m, SIZE)
    s = SIZE / 400
    expected = np.array([40 * s, 20 * s + 64, 140 * s, 80 * s + 64])
    assert keep.all() and np.allclose(boxes[0], expected)


def test_rotation_by_90_degrees_swaps_width_and_height():
    m = build_affine(SIZE, 90, 1.0, (0, 0), False)
    boxes, keep, _ = transform_annotations(
        np.array([[100, 120, 40, 20]], float), [[]], m, SIZE)
    w, h = boxes[0, 2] - boxes[0, 0], boxes[0, 3] - boxes[0, 1]
    assert keep.all() and np.isclose(w, 20) and np.isclose(h, 40)


def test_horizontal_flip_mirrors_box():
    m = build_affine(SIZE, 0, 1.0, (0, 0), True)
    boxes, _, _ = transform_annotations(
        np.array([[10, 30, 50, 20]], float), [[]], m, SIZE)
    assert np.allclose(boxes[0], [SIZE - 60, 30, SIZE - 10, 50])


def test_boxes_leaving_the_frame_are_dropped_and_clipped():
    m = build_affine(SIZE, 0, 1.0, (230, 0), False)  # shift right by 230
    boxes, keep, _ = transform_annotations(
        np.array([[10, 10, 20, 20], [100, 10, 40, 40]], float), [[], []], m,
        SIZE, min_visibility=0.3)
    # box 0 -> x in [240, 260]: 80 % visible, clipped; box 1 fully outside
    assert keep.tolist() == [True, False]
    assert boxes[0, 2] == SIZE and np.isclose(boxes[0, 0], 240)


def test_image_and_box_stay_aligned_after_scaling():
    """A white rectangle's warped extent must match its transformed box."""
    img = np.zeros((200, 200, 3), np.uint8)
    img[60:100, 40:120] = 255  # continuous box x=40..120, y=60..100
    m = letterbox_matrix(200, 200, SIZE)
    warped = warp_image(img, m, SIZE, border_value=(0, 0, 0))
    box, _, _ = transform_annotations(np.array([[40, 60, 80, 40]], float),
                                      [[]], m, SIZE)
    ys, xs = np.nonzero(warped[..., 0] > 127)
    measured = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    assert np.abs(measured - box[0]).max() <= 1.0


@pytest.mark.parametrize("seed", range(5))
def test_polygon_masks_match_warped_masks(seed):
    rng = np.random.default_rng(seed)
    poly = [[60, 50, 160, 70, 140, 150, 70, 130]]
    height, width = 200, 220
    base = rasterize_polygons(poly, height, width)
    m = random_affine_matrix(SIZE, rng, AugmentConfig()) @ letterbox_matrix(
        width, height, SIZE)
    warped = warp_image(base, m, SIZE, cv2.INTER_NEAREST, 0)
    _, _, new_polys = transform_annotations(
        np.array([[60, 50, 100, 100]], float), [poly], m, SIZE,
        min_visibility=0.0, min_side=0.0)
    direct = rasterize_polygons(new_polys[0], SIZE, SIZE)
    inter = np.logical_and(warped > 0, direct > 0).sum()
    union = np.logical_or(warped > 0, direct > 0).sum()
    assert inter / union > 0.93


def test_polygon_box_is_tighter_than_corner_box_under_rotation():
    m = build_affine(SIZE, 30, 1.0, (0, 0), False)
    tri = [[100, 100, 160, 100, 100, 160]]  # right triangle
    with_poly, _, _ = transform_annotations(
        np.array([[100, 100, 60, 60]], float), [tri], m, SIZE)
    corners, _, _ = transform_annotations(
        np.array([[100, 100, 60, 60]], float), [[]], m, SIZE)
    assert _area(with_poly) < _area(corners)


def test_normalisation_round_trip():
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), np.uint8)
    back = denormalize_image(normalize_image(img))
    assert np.abs(back.astype(int) - img.astype(int)).max() <= 1


def test_encode_targets_peak_is_one_at_centre_cell():
    out = encode_targets(np.array([[64, 64, 96, 96]], np.float32),
                         np.array([1]), 3, SIZE, 4, 8)
    cy = cx = 20  # centre (80, 80) / 4
    assert out["heatmap"][1, cy, cx] == 1.0
    assert out["heatmap"][0].max() == 0.0
    assert out["ind"][0] == cy * 64 + cx and out["reg_mask"].sum() == 1


def _tiny_coco():
    return {"images": [{"id": 1, "file_name": "a.jpg", "width": 100,
                        "height": 80}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                             "bbox": [10, 10, 20, 20], "area": 400,
                             "iscrowd": 0, "segmentation": []}],
            "categories": [{"id": 1, "name": "x"}]}


def test_validator_accepts_good_and_rejects_bad_files():
    good = _tiny_coco()
    assert validate_coco(good) == []
    bad = copy.deepcopy(good)
    bad["annotations"][0]["bbox"] = [90, 10, 30, 20]  # exceeds width
    bad["annotations"].append(dict(bad["annotations"][0], category_id=9))
    errors = validate_coco(bad)
    assert any("out of image bounds" in e for e in errors)
    assert any("unknown category" in e for e in errors)
    assert any("duplicate annotation id" in e for e in errors)
