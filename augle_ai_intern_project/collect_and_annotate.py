#!/usr/bin/env python3
"""Phase 1: automated collection and zero-shot annotation.

Stages (run individually or together):

  scrape    Playwright drives Chromium through Wikimedia Commons search
            results, opens each file page, downloads the original image and
            keeps only high-resolution, de-duplicated images.
  annotate  Grounding DINO (open-vocabulary detector) proposes boxes from text
            prompts, optionally SAM refines each box into a segmentation mask.
            Results are written as strict COCO JSON, validated, and split
            into train / val files.
  all       scrape followed by annotate.

Target domain: printed circuit boards (classes: chip, capacitor, connector).

Example:
    python collect_and_annotate.py all --data-dir data --target 160
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote_plus, urljoin

import cv2
import numpy as np

from coco_utils import assert_valid_coco, save_coco

LOGGER = logging.getLogger("collect_and_annotate")

COMMONS = "https://commons.wikimedia.org"
USER_AGENT = ("AugleInternAssignment/1.0 (educational dataset curation; "
              "set-your-contact-email@example.com)")
DEFAULT_QUERIES = [
    "printed circuit board",
    "PCB electronic components",
    "motherboard",
    "circuit board close-up",
    "electronic circuit board capacitors",
    "SMD components board",
]
# COCO category name -> natural-language prompt given to Grounding DINO.
DEFAULT_CLASSES = {
    "chip": "integrated circuit chip",
    "capacitor": "capacitor",
    "connector": "electrical connector",
}
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


# --------------------------------------------------------------------------
# Image utilities
# --------------------------------------------------------------------------
def dhash(image_bgr: np.ndarray, size: int = 8) -> int:
    """64-bit difference hash used to drop near-duplicate images."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    """Hamming distance between two integers."""
    return bin(a ^ b).count("1")


def limit_max_side(image: np.ndarray, max_side: int) -> np.ndarray:
    """Down-scale (never up-scale) so that the longest side <= max_side."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (round(width * scale), round(height * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------
# Stage 1: Playwright scraping
# --------------------------------------------------------------------------
def search_url(query: str, offset: int, page_size: int = 50) -> str:
    """Wikimedia Commons file-namespace search URL."""
    return (f"{COMMONS}/w/index.php?search={quote_plus(query)}"
            f"&title=Special%3ASearch&profile=advanced&fulltext=1&ns6=1"
            f"&limit={page_size}&offset={offset}")


def collect_file_pages(page, url: str) -> List[str]:
    """Open a search-results page and return links to File: pages."""
    page.goto(url, wait_until="domcontentloaded", timeout=45_000)
    hrefs = page.locator(
        "li.mw-search-result .mw-search-result-heading a, "
        "ul.mw-search-results li a[href*='/wiki/File:']"
    ).evaluate_all("els => els.map(e => e.href)")
    links, seen = [], set()
    for href in hrefs:
        lower = href.lower().split("?")[0]
        if "/wiki/file:" in lower and lower.endswith(ALLOWED_EXTENSIONS):
            if href not in seen:
                seen.add(href)
                links.append(href)
    return links


def read_file_page(page, file_page_url: str) -> Optional[Dict[str, str]]:
    """Open a File: page and extract the original-image URL and license."""
    page.goto(file_page_url, wait_until="domcontentloaded", timeout=45_000)
    anchor = page.locator(".fullMedia a.internal, .fullImageLink a").first
    if anchor.count() == 0:
        return None
    href = anchor.get_attribute("href")
    if not href:
        return None
    license_text = "see source page"
    license_loc = page.locator(".licensetpl_short").first
    if license_loc.count() > 0:
        license_text = license_loc.inner_text().strip() or license_text
    return {"image_url": urljoin(file_page_url, href),
            "license": license_text, "source_page": file_page_url}


def download_bytes(context, url: str, referer: str, retries: int = 2
                   ) -> Optional[bytes]:
    """Download through Playwright's request context, backing off on 429."""
    for attempt in range(retries + 1):
        response = context.request.get(
            url, headers={"Referer": referer}, timeout=90_000)
        if response.ok:
            return response.body()
        if response.status == 429 and attempt < retries:
            time.sleep(10 * (attempt + 1))
            continue
        LOGGER.warning("download failed (%s): %s", response.status, url)
        return None
    return None


def scrape_images(queries: Sequence[str], out_dir: Path, target: int,
                  min_side: int, max_side: int, delay: float,
                  max_pages: int, headless: bool) -> List[dict]:
    """Scrape >= ``target`` unique high-resolution images with Playwright."""
    from playwright.sync_api import sync_playwright

    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "sources.json"
    records: List[dict] = []
    if meta_path.exists():  # resume support
        records = json.loads(meta_path.read_text(encoding="utf-8"))
    sha_seen = {r["sha1"] for r in records}
    hash_seen = [int(r["dhash"]) for r in records]
    pages_seen = {r["source_page"] for r in records}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(user_agent=USER_AGENT,
                                      viewport={"width": 1366, "height": 900})
        page = context.new_page()
        try:
            for query in queries:
                for page_idx in range(max_pages):
                    if len(records) >= target:
                        break
                    links = collect_file_pages(
                        page, search_url(query, page_idx * 50))
                    LOGGER.info("query=%r page=%d -> %d candidates",
                                query, page_idx, len(links))
                    if not links:
                        break
                    for link in links:
                        if len(records) >= target:
                            break
                        if link in pages_seen:
                            continue
                        pages_seen.add(link)
                        record = _fetch_one(
                            page, context, link, image_dir, min_side,
                            max_side, sha_seen, hash_seen, len(records))
                        if record:
                            record["query"] = query
                            records.append(record)
                            meta_path.write_text(
                                json.dumps(records, indent=2), encoding="utf-8")
                            LOGGER.info("saved %s (%d/%d)", record["file_name"],
                                        len(records), target)
                        time.sleep(delay)
        finally:
            browser.close()
    LOGGER.info("scraping finished with %d images", len(records))
    return records


def _fetch_one(page, context, link: str, image_dir: Path, min_side: int,
               max_side: int, sha_seen: set, hash_seen: List[int],
               index: int) -> Optional[dict]:
    """Fetch, validate and store a single image; None if it is rejected."""
    try:
        info = read_file_page(page, link)
        if info is None:
            return None
        body = download_bytes(context, info["image_url"], link)
        if body is None:
            return None
    except Exception as exc:  # network / timeout; keep crawling
        LOGGER.warning("skipping %s (%s)", link, exc)
        return None

    sha1 = hashlib.sha1(body).hexdigest()
    if sha1 in sha_seen:
        return None
    image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    if min(image.shape[:2]) < min_side:
        return None
    perceptual = dhash(image)
    if any(hamming(perceptual, other) <= 4 for other in hash_seen):
        return None

    image = limit_max_side(image, max_side)
    file_name = f"img_{index:04d}.jpg"
    cv2.imwrite(str(image_dir / file_name), image,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    sha_seen.add(sha1)
    hash_seen.append(perceptual)
    return {"file_name": file_name, "width": int(image.shape[1]),
            "height": int(image.shape[0]), "sha1": sha1,
            "dhash": str(perceptual), **info}


# --------------------------------------------------------------------------
# Stage 2: zero-shot annotation (Grounding DINO + optional SAM)
# --------------------------------------------------------------------------
def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float
             ) -> List[int]:
    """Plain NumPy non-maximum suppression; returns kept indices."""
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        x0 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y0 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x1 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y1 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (
            boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def mask_to_polygons(mask: np.ndarray, epsilon_ratio: float = 0.002,
                     min_area: float = 4.0) -> List[List[float]]:
    """Convert a binary mask into COCO polygon lists (flattened x,y)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        eps = epsilon_ratio * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            polygons.append(approx.astype(float).round(2).flatten().tolist())
    return polygons


class GroundingDinoLabeler:
    """Open-vocabulary box proposals from text prompts."""

    def __init__(self, model_id: str, device: str, box_threshold: float,
                 text_threshold: float):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection,
                                  AutoProcessor)
        self.torch = torch
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id).to(device).eval()

    def detect(self, image_rgb: np.ndarray, prompt: str
               ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (boxes_xyxy [N,4] in pixels, scores [N]) for one prompt."""
        from PIL import Image
        pil = Image.fromarray(image_rgb)
        text = prompt.lower().strip().rstrip(".") + "."
        inputs = self.processor(images=pil, text=text, return_tensors="pt")
        inputs = inputs.to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[pil.size[::-1]])[0]
        boxes = result["boxes"].detach().cpu().numpy().astype(np.float64)
        scores = result["scores"].detach().cpu().numpy().astype(np.float64)
        return boxes.reshape(-1, 4), scores


class SamSegmenter:
    """Box-prompted Segment Anything producing one mask per box."""

    def __init__(self, model_id: str, device: str):
        import torch
        from transformers import SamModel, SamProcessor
        self.torch = torch
        self.device = device
        self.processor = SamProcessor.from_pretrained(model_id)
        self.model = SamModel.from_pretrained(model_id).to(device).eval()

    def segment(self, image_rgb: np.ndarray, boxes_xyxy: np.ndarray
                ) -> np.ndarray:
        """Return boolean masks of shape [N, H, W]."""
        from PIL import Image
        pil = Image.fromarray(image_rgb)
        inputs = self.processor(pil, input_boxes=[boxes_xyxy.tolist()],
                                return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs, multimask_output=False)
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu())[0]
        return masks[:, 0].numpy().astype(bool)


def filter_detections(boxes: np.ndarray, scores: np.ndarray, width: int,
                      height: int, nms_iou: float, min_side: float,
                      max_image_fraction: float) -> List[int]:
    """Clip, drop degenerate / image-sized boxes, then run NMS."""
    if len(boxes) == 0:
        return []
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    valid = ((bw >= min_side) & (bh >= min_side)
             & (bw * bh <= max_image_fraction * width * height))
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return []
    kept = nms_xyxy(boxes[idx], scores[idx], nms_iou)
    return [int(idx[k]) for k in kept]


def build_coco(records: List[dict], detections: Dict[str, List[dict]],
               class_names: Sequence[str]) -> dict:
    """Assemble a strict COCO dict (category ids are 1-based)."""
    cat_ids = {name: i + 1 for i, name in enumerate(class_names)}
    images, annotations = [], []
    ann_id = 1
    for image_id, rec in enumerate(records, start=1):
        images.append({"id": image_id, "file_name": rec["file_name"],
                       "width": rec["width"], "height": rec["height"],
                       "license": 0, "source_page": rec.get("source_page", "")})
        for det in detections.get(rec["file_name"], []):
            x0, y0, x1, y1 = det["box"]
            bw, bh = x1 - x0, y1 - y0
            annotations.append({
                "id": ann_id, "image_id": image_id,
                "category_id": cat_ids[det["class"]],
                "bbox": [round(x0, 2), round(y0, 2), round(bw, 2),
                         round(bh, 2)],
                "area": round(det.get("mask_area", bw * bh), 2),
                "iscrowd": 0,
                "segmentation": det.get("polygons", []),
                "score": round(det["score"], 4)})
            ann_id += 1
    return {
        "info": {"description": "PCB components auto-labeled with Grounding "
                                "DINO (+SAM)", "version": "1.0",
                 "date_created": time.strftime("%Y-%m-%d")},
        "licenses": [{"id": 0, "name": "per-image, see source_page"}],
        "images": images, "annotations": annotations,
        "categories": [{"id": i, "name": n, "supercategory": "component"}
                       for n, i in cat_ids.items()]}


def split_coco(coco: dict, val_fraction: float, seed: int
               ) -> Tuple[dict, dict]:
    """Image-level, seeded train/val split (annotation ids are preserved)."""
    image_ids = [img["id"] for img in coco["images"]]
    rng = random.Random(seed)
    rng.shuffle(image_ids)
    n_val = max(1, round(len(image_ids) * val_fraction))
    val_ids = set(image_ids[:n_val])

    def subset(keep_val: bool) -> dict:
        ids = {i for i in image_ids if (i in val_ids) == keep_val}
        return {**{k: v for k, v in coco.items()
                   if k not in ("images", "annotations")},
                "images": [im for im in coco["images"] if im["id"] in ids],
                "annotations": [a for a in coco["annotations"]
                                if a["image_id"] in ids]}
    return subset(False), subset(True)


def annotate_images(records: List[dict], image_dir: Path, classes: Dict[str, str],
                    args: argparse.Namespace) -> Dict[str, List[dict]]:
    """Run the foundation models over every image."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    LOGGER.info("annotating on %s with %s%s", device, args.dino_model,
                f" + {args.sam_model}" if args.use_sam else "")
    dino = GroundingDinoLabeler(args.dino_model, device, args.box_threshold,
                                args.text_threshold)
    sam = SamSegmenter(args.sam_model, device) if args.use_sam else None

    detections: Dict[str, List[dict]] = {}
    for n, rec in enumerate(records, start=1):
        bgr = cv2.imread(str(image_dir / rec["file_name"]))
        if bgr is None:
            LOGGER.warning("unreadable image %s", rec["file_name"])
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        found: List[dict] = []
        for name, prompt in classes.items():  # one pass per class: no
            boxes, scores = dino.detect(rgb, prompt)  # label ambiguity
            keep = filter_detections(boxes, scores, width, height,
                                     args.nms_iou, args.min_box_side,
                                     args.max_box_fraction)
            if not keep:
                continue
            boxes, scores = boxes[keep], scores[keep]
            masks = sam.segment(rgb, boxes) if sam is not None else None
            for k in range(len(boxes)):
                det = {"class": name, "box": boxes[k].tolist(),
                       "score": float(scores[k])}
                if masks is not None:
                    polys = mask_to_polygons(masks[k])
                    if polys:
                        det["polygons"] = polys
                        det["mask_area"] = float(masks[k].sum())
                found.append(det)
        detections[rec["file_name"]] = found
        LOGGER.info("[%d/%d] %s -> %d objects", n, len(records),
                    rec["file_name"], len(found))
    return detections


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_classes(items: Optional[Sequence[str]]) -> Dict[str, str]:
    """Parse ``name:prompt`` pairs; fall back to the PCB defaults."""
    if not items:
        return dict(DEFAULT_CLASSES)
    classes = {}
    for item in items:
        name, _, prompt = item.partition(":")
        classes[name.strip()] = (prompt or name).strip()
    return classes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("stage", choices=["scrape", "annotate", "all"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    scrape = parser.add_argument_group("scraping")
    scrape.add_argument("--target", type=int, default=160,
                        help="images to collect (assignment needs >= 150)")
    scrape.add_argument("--queries", nargs="+", default=DEFAULT_QUERIES)
    scrape.add_argument("--min-side", type=int, default=800,
                        help="reject images whose short side is smaller")
    scrape.add_argument("--max-side", type=int, default=1600)
    scrape.add_argument("--max-pages", type=int, default=6)
    scrape.add_argument("--delay", type=float, default=1.0)
    scrape.add_argument("--headed", action="store_true",
                        help="show the browser window")
    label = parser.add_argument_group("annotation")
    label.add_argument("--classes", nargs="+", metavar="NAME:PROMPT",
                       help="e.g. chip:'integrated circuit chip' capacitor")
    label.add_argument("--dino-model", default="IDEA-Research/grounding-dino-tiny")
    label.add_argument("--sam-model", default="facebook/sam-vit-base")
    label.add_argument("--use-sam", action="store_true",
                       help="also generate segmentation masks with SAM")
    label.add_argument("--box-threshold", type=float, default=0.30)
    label.add_argument("--text-threshold", type=float, default=0.25)
    label.add_argument("--nms-iou", type=float, default=0.5)
    label.add_argument("--min-box-side", type=float, default=6.0)
    label.add_argument("--max-box-fraction", type=float, default=0.8)
    label.add_argument("--val-fraction", type=float, default=0.15)
    label.add_argument("--limit", type=int, default=0,
                       help="annotate only the first N images (debug)")
    return parser


def run_annotation(args: argparse.Namespace) -> None:
    meta_path = args.data_dir / "sources.json"
    if not meta_path.exists():
        sys.exit(f"{meta_path} not found; run the scrape stage first")
    records = json.loads(meta_path.read_text(encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]
    classes = parse_classes(args.classes)
    detections = annotate_images(records, args.data_dir / "images", classes,
                                 args)
    coco = build_coco(records, detections, list(classes))
    image_dir = args.data_dir / "images"

    ann_dir = args.data_dir / "annotations"
    assert_valid_coco(coco, image_dir, "annotations.json")
    train, val = split_coco(coco, args.val_fraction, args.seed)
    for name, part in (("annotations", coco), ("train", train), ("val", val)):
        assert_valid_coco(part, image_dir, name)
        save_coco(part, ann_dir / f"{name}.json")
    LOGGER.info("COCO schema validation PASSED: %d images, %d annotations "
                "(train %d / val %d images)", len(coco["images"]),
                len(coco["annotations"]), len(train["images"]),
                len(val["images"]))


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    random.seed(args.seed)
    if args.stage in ("scrape", "all"):
        records = scrape_images(args.queries, args.data_dir, args.target,
                                args.min_side, args.max_side, args.delay,
                                args.max_pages, headless=not args.headed)
        if len(records) < 150:
            LOGGER.warning("only %d images collected (< 150 required); "
                           "rerun with more --queries / --max-pages",
                           len(records))
    if args.stage in ("annotate", "all"):
        run_annotation(args)


if __name__ == "__main__":
    main()
