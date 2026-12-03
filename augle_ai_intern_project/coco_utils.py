"""COCO helpers shared by every stage of the pipeline.

Contains a dependency-free schema validator (no pycocotools needed), simple
I/O helpers and a few small geometry utilities.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

REQUIRED_TOP_LEVEL = ("images", "annotations", "categories")
REQUIRED_IMAGE_KEYS = ("id", "file_name", "width", "height")
REQUIRED_ANN_KEYS = ("id", "image_id", "category_id", "bbox", "area", "iscrowd")
REQUIRED_CAT_KEYS = ("id", "name")


def load_coco(path: str | Path) -> Dict[str, Any]:
    """Load a COCO JSON file from disk."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_coco(data: Dict[str, Any], path: str | Path) -> None:
    """Write a COCO dict to disk (creating parent directories)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def validate_coco(data: Any, image_root: Optional[str | Path] = None,
                  bbox_tolerance: float = 1.0) -> List[str]:
    """Return a list of schema violations (empty list == valid).

    Checks required keys, id uniqueness, referential integrity
    (annotation -> image / category), bbox sanity and bounds, polygon format
    and, optionally, that every image file exists under ``image_root``.
    """
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["top level must be a JSON object"]
    for key in REQUIRED_TOP_LEVEL:
        if key not in data or not isinstance(data[key], list):
            errors.append(f"missing or non-list top-level key '{key}'")
    if errors:
        return errors

    image_sizes: Dict[int, tuple] = {}
    for i, img in enumerate(data["images"]):
        missing = [k for k in REQUIRED_IMAGE_KEYS if k not in img]
        if missing:
            errors.append(f"images[{i}] missing keys {missing}")
            continue
        if img["id"] in image_sizes:
            errors.append(f"duplicate image id {img['id']}")
        if not (isinstance(img["width"], int) and img["width"] > 0
                and isinstance(img["height"], int) and img["height"] > 0):
            errors.append(f"image {img['id']} has invalid width/height")
            continue
        image_sizes[img["id"]] = (img["width"], img["height"])
        if image_root is not None and not (
                Path(image_root) / img["file_name"]).is_file():
            errors.append(f"image file not found: {img['file_name']}")

    category_ids = set()
    for i, cat in enumerate(data["categories"]):
        missing = [k for k in REQUIRED_CAT_KEYS if k not in cat]
        if missing:
            errors.append(f"categories[{i}] missing keys {missing}")
            continue
        if cat["id"] in category_ids:
            errors.append(f"duplicate category id {cat['id']}")
        category_ids.add(cat["id"])
    if not category_ids:
        errors.append("no categories defined")

    seen_ann_ids = set()
    for i, ann in enumerate(data["annotations"]):
        missing = [k for k in REQUIRED_ANN_KEYS if k not in ann]
        if missing:
            errors.append(f"annotations[{i}] missing keys {missing}")
            continue
        aid = ann["id"]
        if aid in seen_ann_ids:
            errors.append(f"duplicate annotation id {aid}")
        seen_ann_ids.add(aid)
        if ann["image_id"] not in image_sizes:
            errors.append(f"annotation {aid} references unknown image "
                          f"{ann['image_id']}")
            continue
        if ann["category_id"] not in category_ids:
            errors.append(f"annotation {aid} references unknown category "
                          f"{ann['category_id']}")
        if ann["iscrowd"] not in (0, 1):
            errors.append(f"annotation {aid} iscrowd must be 0 or 1")
        errors.extend(_validate_bbox(ann, image_sizes[ann["image_id"]],
                                     bbox_tolerance))
        if not _is_number(ann["area"]) or ann["area"] < 0:
            errors.append(f"annotation {aid} has invalid area")
        errors.extend(_validate_segmentation(ann))
    return errors


def _validate_bbox(ann: Dict[str, Any], size: tuple, tol: float) -> List[str]:
    aid, bbox = ann["id"], ann["bbox"]
    if not (isinstance(bbox, list) and len(bbox) == 4
            and all(_is_number(v) for v in bbox)):
        return [f"annotation {aid} bbox must be 4 finite numbers [x,y,w,h]"]
    x, y, w, h = bbox
    errs = []
    if w <= 0 or h <= 0:
        errs.append(f"annotation {aid} has non-positive bbox size")
    width, height = size
    if x < -tol or y < -tol or x + w > width + tol or y + h > height + tol:
        errs.append(f"annotation {aid} bbox out of image bounds")
    return errs


def _validate_segmentation(ann: Dict[str, Any]) -> List[str]:
    seg = ann.get("segmentation")
    if seg is None or ann["iscrowd"] == 1:
        return []
    if not isinstance(seg, list):
        return [f"annotation {ann['id']} polygon segmentation must be a list"]
    for poly in seg:
        if not (isinstance(poly, list) and len(poly) >= 6
                and len(poly) % 2 == 0 and all(_is_number(v) for v in poly)):
            return [f"annotation {ann['id']} has a malformed polygon"]
    return []


def assert_valid_coco(data: Any, image_root: Optional[str | Path] = None,
                      name: str = "dataset") -> None:
    """Raise ``ValueError`` listing the first violations, if any."""
    errors = validate_coco(data, image_root)
    if errors:
        shown = "\n  - ".join(errors[:20])
        more = f"\n  ... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"{name} failed COCO validation:\n  - {shown}{more}")


def group_annotations_by_image(data: Dict[str, Any]) -> Dict[int, List[dict]]:
    """Map image id -> list of its annotations."""
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        grouped[ann["image_id"]].append(ann)
    return grouped


def category_names(data: Dict[str, Any]) -> Dict[int, str]:
    """Map category id -> name."""
    return {c["id"]: c["name"] for c in data["categories"]}
