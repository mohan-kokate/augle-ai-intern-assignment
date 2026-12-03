#!/usr/bin/env python3
"""Custom COCO dataset with a geometry-consistent OpenCV pipeline.

Design rule: every geometric operation (letterbox resize + random affine) is
represented by ONE 3x3 matrix in *continuous* image coordinates, where a pixel
covers [i, i+1).  The same matrix is then applied to

  * the image            (cv2.warpAffine, one interpolation only),
  * the bounding boxes   (corner / polygon transform + clip + visibility test),
  * the polygon masks    (point transform, optional rasterisation).

OpenCV samples at pixel *centres* (pixel i sits at coordinate i), so the matrix
is conjugated by a half-pixel shift before it is handed to ``warpAffine``.
That removes the systematic 0.5 px box/image misalignment that is easy to miss.

Run ``python dataset.py --help`` to dump augmentation previews.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from coco_utils import assert_valid_coco

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # RGB
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = (114, 114, 114)


# --------------------------------------------------------------------------
# 3x3 matrix helpers
# --------------------------------------------------------------------------
def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def letterbox_matrix(width: int, height: int, size: int) -> np.ndarray:
    """Aspect-preserving resize into a ``size`` x ``size`` canvas, centred."""
    scale = size / max(width, height)
    tx = (size - width * scale) / 2.0
    ty = (size - height * scale) / 2.0
    return np.array([[scale, 0, tx], [0, scale, ty], [0, 0, 1]],
                    dtype=np.float64)


def build_affine(size: int, angle_deg: float, scale: float,
                 translate: Tuple[float, float], flip: bool) -> np.ndarray:
    """Rotation + isotropic scale + optional h-flip about the canvas centre,
    followed by a translation (all in canvas pixels)."""
    centre = size / 2.0
    theta = math.radians(angle_deg)
    cos, sin = scale * math.cos(theta), scale * math.sin(theta)
    rot = np.array([[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]],
                   dtype=np.float64)
    flip_m = np.diag([-1.0 if flip else 1.0, 1.0, 1.0])
    return (translation(centre + translate[0], centre + translate[1])
            @ rot @ flip_m @ translation(-centre, -centre))


@dataclass
class AugmentConfig:
    """Hyper-parameters of the training-time augmentation."""
    max_rotation: float = 20.0
    scale_range: Tuple[float, float] = (0.7, 1.3)
    max_translate: float = 0.12  # fraction of canvas size
    flip_prob: float = 0.5
    hsv_gains: Tuple[float, float, float] = (0.015, 0.5, 0.35)
    min_visibility: float = 0.30  # keep boxes with >= 30 % area in frame
    min_box_side: float = 2.0  # px, on the network canvas


def random_affine_matrix(size: int, rng: np.random.Generator,
                         cfg: AugmentConfig) -> np.ndarray:
    angle = rng.uniform(-cfg.max_rotation, cfg.max_rotation)
    scale = rng.uniform(*cfg.scale_range)
    shift = rng.uniform(-cfg.max_translate, cfg.max_translate, 2) * size
    flip = bool(rng.random() < cfg.flip_prob)
    return build_affine(size, angle, scale, (shift[0], shift[1]), flip)


def to_opencv_matrix(matrix: np.ndarray) -> np.ndarray:
    """Convert a continuous-coordinate matrix to OpenCV's pixel-centre one."""
    return translation(-0.5, -0.5) @ matrix @ translation(0.5, 0.5)


# --------------------------------------------------------------------------
# Image operations
# --------------------------------------------------------------------------
def warp_image(image: np.ndarray, matrix: np.ndarray, size: int,
               interpolation: int = cv2.INTER_LINEAR,
               border_value=PAD_VALUE) -> np.ndarray:
    """Apply ``matrix`` (continuous coords) to an image in a single warp."""
    cv_matrix = to_opencv_matrix(matrix)[:2]
    # INTER_AREA is not supported by warpAffine; when shrinking a lot, a
    # light pre-blur avoids aliasing without a second resampling pass.
    scale = math.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    if scale < 0.5 and interpolation == cv2.INTER_LINEAR:
        sigma = 0.5 / scale
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
    return cv2.warpAffine(image, cv_matrix, (size, size), flags=interpolation,
                          borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border_value)


def photometric_jitter(image_bgr: np.ndarray, rng: np.random.Generator,
                       gains: Sequence[float]) -> np.ndarray:
    """Hue shift + saturation / value gain through lookup tables."""
    g = rng.uniform(-1, 1, 3) * np.asarray(gains)
    x = np.arange(256, dtype=np.float32)
    lut_h = ((x + g[0] * 180) % 180).astype(np.uint8)
    lut_s = np.clip(x * (1 + g[1]), 0, 255).astype(np.uint8)
    lut_v = np.clip(x * (1 + g[2]), 0, 255).astype(np.uint8)
    h, s, v = cv2.split(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV))
    hsv = cv2.merge((cv2.LUT(h, lut_h), cv2.LUT(s, lut_s), cv2.LUT(v, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def normalize_image(image_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> RGB float32 3xHxW, ImageNet-normalised."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def denormalize_image(chw: np.ndarray) -> np.ndarray:
    """Inverse of :func:`normalize_image`; returns BGR uint8 HxWx3."""
    rgb = chw.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------
# Box / polygon / mask operations
# --------------------------------------------------------------------------
def transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply an affine matrix to an (N, 2) array of points."""
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def polygons_to_points(polygons: Sequence[Sequence[float]]) -> np.ndarray:
    return np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1, 2)
                           for p in polygons])


def transform_annotations(boxes_xywh: np.ndarray,
                          polygons: Sequence[Optional[list]],
                          matrix: np.ndarray, size: int,
                          min_visibility: float = 0.3,
                          min_side: float = 2.0
                          ) -> Tuple[np.ndarray, np.ndarray, List[list]]:
    """Transform boxes (and polygons) with ``matrix`` onto a size x size canvas.

    The new box is the tight axis-aligned box around the transformed polygon
    when a mask exists (tighter under rotation) and around the four
    transformed corners otherwise.  Boxes are clipped to the canvas; those
    with too little visible area or too small a side are dropped.

    Returns ``(boxes_xyxy [K,4], keep_mask [N], polygons [N])`` where
    ``boxes_xyxy`` only holds the K kept boxes and the polygon list is
    transformed (unclipped) for all N annotations.
    """
    n = len(boxes_xywh)
    new_polys: List[list] = []
    out_boxes = np.zeros((n, 4), dtype=np.float64)
    keep = np.zeros(n, dtype=bool)
    for i in range(n):
        x, y, w, h = boxes_xywh[i]
        polys = polygons[i] if polygons is not None else None
        if polys:
            pts = transform_points(polygons_to_points(polys), matrix)
            new_polys.append([transform_points(
                np.asarray(p, dtype=np.float64).reshape(-1, 2),
                matrix).flatten().tolist() for p in polys])
        else:
            corners = np.array([[x, y], [x + w, y], [x + w, y + h],
                                [x, y + h]], dtype=np.float64)
            pts = transform_points(corners, matrix)
            new_polys.append([])
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        full_area = max((x1 - x0) * (y1 - y0), 1e-9)
        cx0, cy0 = np.clip(x0, 0, size), np.clip(y0, 0, size)
        cx1, cy1 = np.clip(x1, 0, size), np.clip(y1, 0, size)
        visible = max(cx1 - cx0, 0) * max(cy1 - cy0, 0) / full_area
        out_boxes[i] = (cx0, cy0, cx1, cy1)
        keep[i] = (visible >= min_visibility and cx1 - cx0 >= min_side
                   and cy1 - cy0 >= min_side)
    return out_boxes[keep], keep, new_polys


def rasterize_polygons(polygons: Sequence[Sequence[float]], height: int,
                       width: int) -> np.ndarray:
    """Binary uint8 mask for one annotation's polygon list (sub-pixel exact)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    shift = 4
    for poly in polygons:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2) - 0.5
        pts = np.round(pts * (1 << shift)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8, shift=shift)
    return mask


# --------------------------------------------------------------------------
# Target encoding (CenterNet-style, stride-s output grid)
# --------------------------------------------------------------------------
def encode_targets(boxes_xyxy: np.ndarray, labels: np.ndarray,
                   num_classes: int, size: int, stride: int,
                   max_objects: int) -> Dict[str, np.ndarray]:
    """Build the dense heat-map and sparse regression targets.

    ``heatmap``  [C, S, S]  1.0 at each object centre cell, elliptical
                            Gaussian falloff (sigma = box side / 6).
    ``ind``      [K]        flattened centre-cell index.
    ``reg_mask`` [K]        1 for real objects, 0 for padding.
    ``boxes``    [K, 4]     xyxy in network-canvas pixels.
    ``labels``   [K]        class index (padding = -1).
    """
    out = size // stride
    heat = np.zeros((num_classes, out, out), dtype=np.float32)
    ind = np.zeros(max_objects, dtype=np.int64)
    mask = np.zeros(max_objects, dtype=np.float32)
    boxes = np.zeros((max_objects, 4), dtype=np.float32)
    padded_labels = np.full(max_objects, -1, dtype=np.int64)
    ys, xs = np.mgrid[0:out, 0:out].astype(np.float32)
    for k in range(min(len(boxes_xyxy), max_objects)):
        x0, y0, x1, y1 = boxes_xyxy[k] / stride
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        ix = int(np.clip(math.floor(cx), 0, out - 1))
        iy = int(np.clip(math.floor(cy), 0, out - 1))
        sx = max((x1 - x0) / 6.0, 0.5)
        sy = max((y1 - y0) / 6.0, 0.5)
        gauss = np.exp(-(((xs - ix) ** 2) / (2 * sx ** 2)
                         + ((ys - iy) ** 2) / (2 * sy ** 2)))
        cls = int(labels[k])
        heat[cls] = np.maximum(heat[cls], gauss)
        ind[k], mask[k] = iy * out + ix, 1.0
        boxes[k], padded_labels[k] = boxes_xyxy[k], cls
    return {"heatmap": heat, "ind": ind, "reg_mask": mask, "boxes": boxes,
            "labels": padded_labels}


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class CocoDetectionDataset(Dataset):
    """COCO-JSON detection dataset written from scratch (no pycocotools).

    Args:
        ann_file:   COCO annotation file.
        image_root: directory containing ``file_name`` entries.
        img_size:   square network input size (multiple of ``stride``).
        train:      enable random affine + photometric augmentation.
        stride:     output stride of the network (heat-map resolution).
        repeat:     virtual dataset repetition per epoch; each repeat gets
                    different augmentation, which helps tiny datasets.
        seed:       base seed; sample randomness is a pure function of
                    ``(seed, epoch, index)`` so runs are reproducible for any
                    number of DataLoader workers.
    """

    def __init__(self, ann_file: str | Path, image_root: str | Path,
                 img_size: int = 256, train: bool = False, stride: int = 4,
                 max_objects: int = 64, repeat: int = 1, seed: int = 0,
                 aug: Optional[AugmentConfig] = None,
                 include_masks: bool = False, validate: bool = True):
        if img_size % stride:
            raise ValueError("img_size must be divisible by stride")
        with open(ann_file, "r", encoding="utf-8") as handle:
            coco = json.load(handle)
        if validate:
            assert_valid_coco(coco, image_root, str(ann_file))
        self.image_root = Path(image_root)
        self.img_size, self.train, self.stride = img_size, train, stride
        self.max_objects, self.repeat, self.seed = max_objects, repeat, seed
        self.aug = aug or AugmentConfig()
        self.include_masks = include_masks
        self.epoch = 0

        cats = sorted(coco["categories"], key=lambda c: c["id"])
        self.class_names = [c["name"] for c in cats]
        self.cat_to_idx = {c["id"]: i for i, c in enumerate(cats)}
        self.samples = self._parse(coco)

    def _parse(self, coco: dict) -> List[dict]:
        per_image: Dict[int, List[dict]] = {}
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0) or ann["bbox"][2] <= 0 \
                    or ann["bbox"][3] <= 0:
                continue
            per_image.setdefault(ann["image_id"], []).append(ann)
        samples = []
        for img in sorted(coco["images"], key=lambda im: im["id"]):
            anns = per_image.get(img["id"], [])
            samples.append({
                "image_id": img["id"], "file_name": img["file_name"],
                "width": img["width"], "height": img["height"],
                "boxes": np.array([a["bbox"] for a in anns],
                                  dtype=np.float64).reshape(-1, 4),
                "labels": np.array([self.cat_to_idx[a["category_id"]]
                                    for a in anns], dtype=np.int64),
                "polygons": [a.get("segmentation") or [] for a in anns]})
        return samples

    def set_epoch(self, epoch: int) -> None:
        """Vary augmentation across epochs (call before iterating)."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.samples) * self.repeat

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index % len(self.samples)]
        image = cv2.imread(str(self.image_root / sample["file_name"]),
                           cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(sample["file_name"])
        if image.shape[:2] != (sample["height"], sample["width"]):
            raise ValueError(f"{sample['file_name']}: decoded size "
                             f"{image.shape[1]}x{image.shape[0]} differs "
                             f"from COCO {sample['width']}x{sample['height']}")
        rng = np.random.default_rng([self.seed, self.epoch, index])

        matrix = letterbox_matrix(sample["width"], sample["height"],
                                  self.img_size)
        if self.train:
            matrix = random_affine_matrix(self.img_size, rng,
                                          self.aug) @ matrix
        warped = warp_image(image, matrix, self.img_size)
        if self.train:
            warped = photometric_jitter(warped, rng, self.aug.hsv_gains)

        boxes, keep, polys = transform_annotations(
            sample["boxes"], sample["polygons"], matrix, self.img_size,
            self.aug.min_visibility if self.train else 0.05,
            self.aug.min_box_side)
        labels = sample["labels"][keep]
        item = {
            "image": torch.from_numpy(normalize_image(warped)),
            "image_id": torch.tensor(sample["image_id"], dtype=torch.long)}
        for key, value in encode_targets(
                boxes, labels, len(self.class_names), self.img_size,
                self.stride, self.max_objects).items():
            item[key] = torch.from_numpy(value)
        if self.include_masks:
            semantic = np.zeros((self.img_size,) * 2, dtype=np.uint8)
            kept_polys = [p for p, k in zip(polys, keep) if k]
            for poly, label in zip(kept_polys, labels):
                if poly:
                    m = rasterize_polygons(poly, self.img_size, self.img_size)
                    semantic[m > 0] = label + 1
            item["semantic_mask"] = torch.from_numpy(semantic)
        return item


def build_dataloader(dataset: Dataset, batch_size: int, shuffle: bool,
                     num_workers: int = 0, seed: int = 0) -> DataLoader:
    """DataLoader with a seeded shuffle order (reproducible across runs)."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=shuffle,
                      generator=generator, pin_memory=torch.cuda.is_available())


# --------------------------------------------------------------------------
# Visualisation helpers
# --------------------------------------------------------------------------
def draw_boxes(image_bgr: np.ndarray, boxes_xyxy: np.ndarray,
               labels: Sequence[int], names: Sequence[str],
               scores: Optional[Sequence[float]] = None,
               color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw labelled boxes on a copy of the image."""
    canvas = image_bgr.copy()
    for k, box in enumerate(boxes_xyxy):
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 1)
        text = names[int(labels[k])]
        if scores is not None:
            text += f" {scores[k]:.2f}"
        cv2.putText(canvas, text, (x0, max(y0 - 2, 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)
    return canvas


def sample_to_image(item: Dict[str, torch.Tensor], names: Sequence[str]
                    ) -> np.ndarray:
    """De-normalise a dataset item and overlay its ground-truth boxes."""
    n = int(item["reg_mask"].sum().item())
    image = denormalize_image(item["image"].numpy())
    return draw_boxes(image, item["boxes"][:n].numpy(),
                      item["labels"][:n].numpy(), names)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a contact sheet of augmented training samples.")
    parser.add_argument("--ann", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", default="augmentation_preview.jpg")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    ds = CocoDetectionDataset(args.ann, args.images, args.size, train=True)
    tiles = [sample_to_image(ds[i % len(ds)], ds.class_names)
             for i in range(args.count)]
    cols = 4
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)
            if len(tiles[r:r + cols]) == cols]
    cv2.imwrite(args.out, np.vstack(rows))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
