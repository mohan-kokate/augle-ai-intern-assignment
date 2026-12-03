# Data Auditor demo run

## RAG only: Give me an overview of the dataset: how many images, annotations and classes does it have?
*backend: offline-planner*

**Retrieved chunks:** `dataset_overview` (0.11), `dataset_health_summary` (0.10), `images_1_8` (0.09), `images_17_24` (0.09)


**Answer:** From the retrieved context: Dataset overview: 40 images, 136 annotations, 3 classes (chip, capacitor, connector). Class counts: {"chip": 94, "capacitor": 34, "connector": 8}. Annotations per image: mean 3.40, min 2, max 6, images with no annotation: 0. Box area as fraction of image: median 0.0141, min 0.000027, max 0.0503.  (Grounded in [dataset_overview], [dataset_health_summary], [images_1_8].)

## Tool call #1: Are there suspiciously small bounding boxes? Flag anything under 0.1% of the image area.
*backend: offline-planner*

**Retrieved chunks:** `dataset_health_summary` (0.21), `images_9_16` (0.10), `images_25_32` (0.09), `images_1_8` (0.09)

**Tool call:** `find_small_boxes({"max_area_ratio": 0.001})`
```json
{"criteria": {"area_ratio_below": 0.001, "or_min_side_px_below": 8.0, "category": "all"}, "annotations_checked": 136, "num_flagged": 10, "flagged_percent": 7.35, "flagged_by_class": {"chip": 6, "capacitor": 4}, "smallest_examples": [{"ann_id": 61, "file": "img_0019.jpg", "category": "chip", "bbox_xywh": [390.0, 416.0, 3.0, 3.0], "area_px": 9.0, "area_ratio": 4.1e-05}, {"ann_id": 79, "file": "img_0024.jpg", "category": "chip", "bbox_xywh": [49.0, 39.0, 3.0, 3.0], "area_px": 9.0, "area_ratio": 2.7e-05}, {"ann_id": 51, "file": "img_0017.jpg", "category": "capacitor", "bbox_xywh": [387.0, 77.0, 4.0, 3.0], "area_px": 12.0, "area_ratio": 3.2e-05}, {"ann_id": 56, "file": "img_0018.jpg", "category": "chip", "bbox_xywh": [89.0, 287.0, 3.0, 5.0], "area_px": 15.0, "area_ratio": 5.3e-05}, {"ann_id": 57, "file": "img_0018.jpg", "category": "capacitor", "bbox_xywh": [112.0, 239.0, 3.0, 5.0], "area_px": 15.0, "area_ratio": 5.3e-05}, "... 5 more"]}
```

**Answer:** 10 of 136 boxes (7.35%) are suspiciously small under {"area_ratio_below": 0.001, "or_min_side_px_below": 8.0, "category": "all"}. By class: {"chip": 6, "capacitor": 4}. Smallest: ann 61 in img_0019.jpg (chip, 9.0 px^2). (Grounded in [dataset_health_summary], [images_9_16], [images_25_32].)

## Tool call #2: Is the dataset class-imbalanced, and which classes are under-represented?
*backend: offline-planner*

**Retrieved chunks:** `dataset_health_summary` (0.12), `images_17_24` (0.08), `class_chip` (0.08), `class_capacitor` (0.07)

**Tool call:** `analyze_class_balance({})`
```json
{"counts": {"chip": 94, "capacitor": 34, "connector": 8}, "share_percent": {"chip": 69.12, "capacitor": 25.0, "connector": 5.88}, "imbalance_ratio_max_over_min": 11.75, "normalized_entropy_1_is_uniform": 0.7, "under_represented_classes": ["connector"], "empty_classes": [], "verdict": "severe"}
```

**Answer:** Class counts {"chip": 94, "capacitor": 34, "connector": 8}; imbalance ratio 11.75:1, normalized entropy 0.7, verdict 'severe'. Under-represented: ['connector']. (Grounded in [dataset_health_summary], [images_17_24], [class_chip].)

## Tool call #3: Check annotation quality: duplicates, extreme aspect ratios and out-of-bounds boxes.
*backend: offline-planner*

**Retrieved chunks:** `dataset_health_summary` (0.09), `images_9_16` (0.09), `images_17_24` (0.08), `images_25_32` (0.07)

**Tool call:** `check_annotation_quality({})`
```json
{"annotations_checked": 136, "out_of_bounds_ids": [], "extreme_aspect_ratio_ids": [], "extreme_aspect_threshold": 8.0, "duplicate_pairs": [[1, 136]], "duplicate_iou_threshold": 0.9, "num_issues": 1, "images_without_annotations": [], "num_images_without_annotations": 0}
```

**Answer:** 1 annotation issues: 0 out-of-bounds, 0 extreme aspect (>8.0), 1 duplicate pairs (IoU>=0.9); 0 images lack annotations. (Grounded in [dataset_health_summary], [images_9_16], [images_17_24].)

## RAG + tool: Did training overfit? When did validation loss bottom out?
*backend: offline-planner*

**Retrieved chunks:** `training_summary` (0.14), `training_epochs_6_10` (0.12), `class_chip` (0.08), `training_epochs_11_12` (0.07)

**Tool call:** `get_training_summary({})`
```json
{"epochs_logged": 12, "best_val_loss": 0.95, "best_val_loss_epoch": 7, "final_train_loss": 0.04, "final_val_loss": 1.35, "generalization_gap_final": 1.31, "val_loss_rising_last_epochs": true, "best_val_map50": 0.6, "best_val_map50_epoch": 12, "overfitting_hint": true}
```

**Answer:** Best val loss 0.95 at epoch 7; final train/val 0.04/1.35 (gap 1.31); best mAP50 0.6 (epoch 12); overfitting hint: True. (Grounded in [training_summary], [training_epochs_6_10], [class_chip].)
