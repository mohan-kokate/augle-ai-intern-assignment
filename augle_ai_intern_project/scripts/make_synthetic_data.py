#!/usr/bin/env python3
"""Generate a tiny synthetic COCO detection set for smoke tests / demos.

Coloured rectangles (with polygon masks) on a noisy background.  Optionally
injects the kinds of defects the Phase-3 auditor should catch (tiny boxes,
class imbalance, duplicates).  This is NOT the assignment dataset; it only
lets the whole pipeline be exercised in seconds without scraping.

    python scripts/make_synthetic_data.py --out data_synth --images 40
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coco_utils import assert_valid_coco, save_coco  # noqa: E402

CLASSES = ["chip", "capacitor", "connector"]
COLORS = [(40, 40, 200), (40, 200, 40), (200, 80, 40)]


def make_dataset(out: Path, n_images: int, seed: int, defects: bool) -> dict:
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    images, annotations, ann_id = [], [], 1
    weights = np.array([0.7, 0.25, 0.05]) if defects else np.ones(3) / 3
    for image_id in range(1, n_images + 1):
        width, height = int(rng.integers(480, 800)), int(rng.integers(360, 600))
        canvas = rng.integers(60, 110, (height, width, 3), dtype=np.uint8)
        name = f"img_{image_id:04d}.jpg"
        for _ in range(int(rng.integers(2, 7))):
            cls = int(rng.choice(3, p=weights))
            bw, bh = int(rng.integers(30, 120)), int(rng.integers(30, 120))
            if defects and rng.random() < 0.06:
                bw, bh = int(rng.integers(3, 6)), int(rng.integers(3, 6))
            x = int(rng.integers(0, width - bw))
            y = int(rng.integers(0, height - bh))
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), COLORS[cls], -1)
            annotations.append({
                "id": ann_id, "image_id": image_id, "category_id": cls + 1,
                "bbox": [float(x), float(y), float(bw), float(bh)],
                "area": float(bw * bh), "iscrowd": 0,
                "segmentation": [[x, y, x + bw, y, x + bw, y + bh, x, y + bh]]})
            ann_id += 1
        cv2.imwrite(str(out / "images" / name), canvas)
        images.append({"id": image_id, "file_name": name, "width": width,
                       "height": height})
    if defects and annotations:  # exact duplicate of the first box
        annotations.append(dict(annotations[0], id=ann_id))
    coco = {"info": {"description": "synthetic smoke-test data"},
            "licenses": [], "images": images, "annotations": annotations,
            "categories": [{"id": i + 1, "name": n} for i, n in
                           enumerate(CLASSES)]}
    assert_valid_coco(coco, out / "images")
    save_coco(coco, out / "annotations" / "annotations.json")
    return coco


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data_synth"))
    parser.add_argument("--images", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-defects", action="store_true")
    args = parser.parse_args()
    coco = make_dataset(args.out, args.images, args.seed, not args.no_defects)
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} "
          f"annotations -> {args.out}")


if __name__ == "__main__":
    main()
