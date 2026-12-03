#!/usr/bin/env python3
"""Phase 3: agentic RAG data auditor for the COCO dataset and training log.

Pipeline
  1. Ingest   : COCO JSON + training ``metrics.jsonl`` -> semantic text chunks
                (dataset overview, per-class stats, per-image groups, epochs).
  2. Embed    : sentence-transformers (all-MiniLM-L6-v2) or, offline, a
                deterministic hashing TF-IDF embedder; stored in a NumPy
                cosine-similarity vector store that can be saved / loaded.
  3. Retrieve : the user question pulls the top-k chunks, which are injected
                into the prompt as grounded context with chunk ids.
  4. Act      : the LLM may call custom Python tools that compute exact
                statistics straight from the JSON (areas, class balance,
                annotation quality, training summary).  Tool results go back
                to the model until it produces a final, cited answer.

Backends: ``anthropic`` (ANTHROPIC_API_KEY), ``openai`` (OPENAI_API_KEY, works
with any OpenAI-compatible server through OPENAI_BASE_URL) and ``offline`` - a
keyword planner that exercises the identical tool-calling loop with no network.
The offline planner is a test fixture, not a language model.

Examples:
    python llm_auditor.py --coco data/annotations/annotations.json \
        --metrics runs/<run>/metrics.jsonl --demo
    python llm_auditor.py --coco ... --query "Are there tiny boxes?"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from coco_utils import category_names, load_coco


# --------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------
def load_metrics(path: Optional[str | Path]) -> List[dict]:
    """Read a ``metrics.jsonl`` training log (one JSON object per epoch)."""
    if not path or not Path(path).exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def annotation_rows(coco: dict) -> List[dict]:
    """Flatten annotations into rows with derived geometry features."""
    images = {im["id"]: im for im in coco["images"]}
    names = category_names(coco)
    rows = []
    for ann in coco["annotations"]:
        img = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        image_area = img["width"] * img["height"]
        rows.append({
            "ann_id": ann["id"], "image_id": ann["image_id"],
            "file_name": img["file_name"], "category": names[ann["category_id"]],
            "bbox": [x, y, w, h], "area_px": w * h,
            "area_ratio": (w * h) / image_area,
            "aspect": max(w / h, h / w) if min(w, h) > 0 else math.inf,
            "img_w": img["width"], "img_h": img["height"]})
    return rows


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    kind: str
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


def build_chunks(coco: dict, metrics: Sequence[dict],
                 images_per_chunk: int = 8, epochs_per_chunk: int = 5
                 ) -> List[Chunk]:
    """Turn the COCO file and training log into retrievable text chunks."""
    rows = annotation_rows(coco)
    names = [c["name"] for c in coco["categories"]]
    by_image: Dict[int, List[dict]] = {}
    for row in rows:
        by_image.setdefault(row["image_id"], []).append(row)
    chunks: List[Chunk] = []

    counts = {n: sum(r["category"] == n for r in rows) for n in names}
    per_image = [len(by_image.get(im["id"], [])) for im in coco["images"]]
    ratios = np.array([r["area_ratio"] for r in rows]) if rows else np.zeros(1)
    chunks.append(Chunk(
        "dataset_overview", "overview",
        f"Dataset overview: {len(coco['images'])} images, {len(rows)} "
        f"annotations, {len(names)} classes ({', '.join(names)}). Class "
        f"counts: {json.dumps(counts)}. Annotations per image: mean "
        f"{np.mean(per_image):.2f}, min {min(per_image)}, max {max(per_image)}"
        f", images with no annotation: {sum(c == 0 for c in per_image)}. "
        f"Box area as fraction of image: median {np.median(ratios):.4f}, "
        f"min {ratios.min():.6f}, max {ratios.max():.4f}."))

    shares = {n: c / max(len(rows), 1) for n, c in counts.items()}
    nonzero = [c for c in counts.values() if c > 0]
    small = sum(r["area_ratio"] < 0.001 for r in rows)
    chunks.append(Chunk(
        "dataset_health_summary", "health",
        "Statistical health summary of the annotations. Class balance and "
        f"imbalance: shares {json.dumps({n: round(v, 3) for n, v in shares.items()})}"
        f", imbalance ratio max/min "
        f"{max(nonzero) / min(nonzero) if nonzero else float('inf'):.1f}:1. "
        f"Small and tiny suspicious boxes: {small} of {len(rows)} boxes cover "
        "under 0.1% of their image area. Box quality indicators: widest "
        f"aspect ratio {max((r['aspect'] for r in rows), default=0):.1f}, "
        f"{sum(c == 0 for c in per_image)} images without annotations."))

    for name in names:
        sel = [r for r in rows if r["category"] == name]
        if not sel:
            chunks.append(Chunk(f"class_{name}", "class",
                                f"Class '{name}' has 0 annotations."))
            continue
        areas = np.array([r["area_px"] for r in sel])
        rat = np.array([r["area_ratio"] for r in sel])
        chunks.append(Chunk(
            f"class_{name}", "class",
            f"Class '{name}': {len(sel)} boxes "
            f"({100 * len(sel) / len(rows):.1f}% of all annotations), present "
            f"in {len({r['image_id'] for r in sel})} images. Box area in "
            f"pixels: mean {areas.mean():.0f}, median {np.median(areas):.0f}, "
            f"min {areas.min():.0f}, max {areas.max():.0f}. Area ratio to "
            f"image: median {np.median(rat):.4f}, smallest {rat.min():.6f}."))

    images = sorted(coco["images"], key=lambda im: im["id"])
    for start in range(0, len(images), images_per_chunk):
        group = images[start:start + images_per_chunk]
        lines = []
        for im in group:
            anns = by_image.get(im["id"], [])
            cls = {}
            for a in anns:
                cls[a["category"]] = cls.get(a["category"], 0) + 1
            smallest = min((a["area_ratio"] for a in anns), default=None)
            lines.append(
                f"image_id={im['id']} file={im['file_name']} "
                f"size={im['width']}x{im['height']} annotations={len(anns)} "
                f"classes={json.dumps(cls)} smallest_area_ratio="
                f"{'n/a' if smallest is None else f'{smallest:.6f}'}")
        chunks.append(Chunk(
            f"images_{group[0]['id']}_{group[-1]['id']}", "images",
            "Per-image annotation summary:\n" + "\n".join(lines)))

    if metrics:
        for start in range(0, len(metrics), epochs_per_chunk):
            group = metrics[start:start + epochs_per_chunk]
            lines = [
                f"epoch {m['epoch']}: train_loss={m['train_loss']:.4f} "
                f"val_loss={m['val_loss']:.4f} val_map50="
                f"{m.get('val_map50', float('nan')):.3f} lr={m['lr']:.2e}"
                for m in group]
            chunks.append(Chunk(
                f"training_epochs_{group[0]['epoch']}_{group[-1]['epoch']}",
                "training", "Training log:\n" + "\n".join(lines)))
        best = min(metrics, key=lambda m: m["val_loss"])
        last = metrics[-1]
        chunks.append(Chunk(
            "training_summary", "training",
            f"Training summary: {len(metrics)} epochs logged. Best "
            f"validation loss {best['val_loss']:.4f} at epoch {best['epoch']}."
            f" Final epoch {last['epoch']}: train_loss "
            f"{last['train_loss']:.4f}, val_loss {last['val_loss']:.4f}, "
            f"val_map50 {last.get('val_map50', float('nan')):.3f}."))
    return chunks


# --------------------------------------------------------------------------
# Embeddings + vector store
# --------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-z0-9_]+")


class HashingEmbedder:
    """Deterministic hashed uni+bi-gram TF-IDF embedder (no downloads).

    CRC32 (not Python's salted ``hash``) keeps runs reproducible.
    """

    name = "hashing-tfidf"

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)

    def _features(self, text: str) -> Dict[int, float]:
        tokens = TOKEN_RE.findall(text.lower())
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        counts: Dict[int, float] = {}
        for gram in grams:
            idx = zlib.crc32(gram.encode()) % self.dim
            counts[idx] = counts.get(idx, 0.0) + 1.0
        return counts

    def fit(self, texts: Sequence[str]) -> "HashingEmbedder":
        df = np.zeros(self.dim, dtype=np.float32)
        for text in texts:
            for idx in self._features(text):
                df[idx] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)).astype(np.float32) + 1
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for idx, value in self._features(text).items():
                out[row, idx] = 1.0 + math.log(value)  # sub-linear tf
        out *= self.idf
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    """Dense semantic embeddings (downloads the model on first use)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: Sequence[str]) -> "SentenceTransformerEmbedder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)


def make_embedder(kind: str):
    """``auto`` prefers sentence-transformers and falls back to hashing."""
    if kind in ("st", "auto"):
        try:
            return SentenceTransformerEmbedder()
        except Exception as exc:  # missing package or no network
            if kind == "st":
                raise
            print(f"[embedder] sentence-transformers unavailable ({exc!r}); "
                  "using hashing embedder", file=sys.stderr)
    return HashingEmbedder()


class VectorStore:
    """Minimal cosine-similarity store with save / load."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: List[Chunk] = []
        self.matrix = np.zeros((0, 1), dtype=np.float32)

    def build(self, chunks: Sequence[Chunk]) -> "VectorStore":
        self.chunks = list(chunks)
        texts = [c.text for c in self.chunks]
        self.embedder.fit(texts)
        self.matrix = self.embedder.encode(texts)
        return self

    def search(self, query: str, k: int = 4) -> List[Tuple[Chunk, float]]:
        scores = self.matrix @ self.embedder.encode([query])[0]
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.matrix)
        (directory / "chunks.json").write_text(json.dumps(
            [c.__dict__ for c in self.chunks], indent=1), encoding="utf-8")


# --------------------------------------------------------------------------
# Tools (exact computation over the JSON)
# --------------------------------------------------------------------------
def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class AuditTools:
    """Custom Python tools the LLM can call; each returns a JSON-able dict."""

    def __init__(self, coco: dict, metrics: Sequence[dict]):
        self.coco, self.metrics = coco, list(metrics)
        self.rows = annotation_rows(coco)
        self.category_list = [c["name"] for c in coco["categories"]]

    # ---- tool implementations -------------------------------------------
    def box_area_stats(self, category: Optional[str] = None) -> dict:
        rows = self._select(category)
        if not rows:
            return {"error": f"no annotations for category {category!r}"}
        px = np.array([r["area_px"] for r in rows])
        ratio = np.array([r["area_ratio"] for r in rows])
        pct = lambda a, q: _round(np.percentile(a, q))  # noqa: E731
        return {"category": category or "all", "count": len(rows),
                "area_px": {"min": _round(px.min()), "p5": pct(px, 5),
                            "median": pct(px, 50), "mean": _round(px.mean()),
                            "p95": pct(px, 95), "max": _round(px.max()),
                            "std": _round(px.std())},
                "area_ratio": {"min": _round(ratio.min(), 6),
                               "median": _round(np.median(ratio), 6),
                               "max": _round(ratio.max(), 6)}}

    def find_small_boxes(self, max_area_ratio: float = 0.001,
                         min_side_px: float = 8.0,
                         category: Optional[str] = None, limit: int = 10
                         ) -> dict:
        rows = self._select(category)
        flagged = [r for r in rows if r["area_ratio"] < max_area_ratio
                   or min(r["bbox"][2], r["bbox"][3]) < min_side_px]
        flagged.sort(key=lambda r: r["area_px"])
        by_class: Dict[str, int] = {}
        for r in flagged:
            by_class[r["category"]] = by_class.get(r["category"], 0) + 1
        return {"criteria": {"area_ratio_below": max_area_ratio,
                             "or_min_side_px_below": min_side_px,
                             "category": category or "all"},
                "annotations_checked": len(rows),
                "num_flagged": len(flagged),
                "flagged_percent": _round(100 * len(flagged) / max(len(rows), 1), 2),
                "flagged_by_class": by_class,
                "smallest_examples": [
                    {"ann_id": r["ann_id"], "file": r["file_name"],
                     "category": r["category"],
                     "bbox_xywh": [_round(v, 1) for v in r["bbox"]],
                     "area_px": _round(r["area_px"], 1),
                     "area_ratio": _round(r["area_ratio"], 6)}
                    for r in flagged[:limit]]}

    def class_balance(self) -> dict:
        counts = {n: sum(r["category"] == n for r in self.rows)
                  for n in self.category_list}
        total = sum(counts.values())
        shares = {n: c / total for n, c in counts.items()} if total else {}
        nonzero = [c for c in counts.values() if c > 0]
        ratio = (max(nonzero) / min(nonzero)) if nonzero else math.inf
        k = len(counts)
        entropy = -sum(s * math.log(s) for s in shares.values() if s > 0)
        norm_entropy = entropy / math.log(k) if k > 1 else 1.0
        under = [n for n, s in shares.items() if s < 0.5 / k]
        verdict = ("severe" if ratio >= 5 or 0 in counts.values()
                   else "moderate" if ratio >= 2 else "balanced")
        return {"counts": counts,
                "share_percent": {n: _round(100 * s, 2)
                                  for n, s in shares.items()},
                "imbalance_ratio_max_over_min": _round(ratio, 2),
                "normalized_entropy_1_is_uniform": _round(norm_entropy, 3),
                "under_represented_classes": under,
                "empty_classes": [n for n, c in counts.items() if c == 0],
                "verdict": verdict}

    def check_annotation_quality(self, max_aspect: float = 8.0,
                                 duplicate_iou: float = 0.9) -> dict:
        images = {im["id"]: im for im in self.coco["images"]}
        out_of_bounds, extreme, duplicates = [], [], []
        by_img: Dict[int, List[dict]] = {}
        for r in self.rows:
            by_img.setdefault(r["image_id"], []).append(r)
            x, y, w, h = r["bbox"]
            if x < -1 or y < -1 or x + w > r["img_w"] + 1 \
                    or y + h > r["img_h"] + 1:
                out_of_bounds.append(r["ann_id"])
            if r["aspect"] > max_aspect:
                extreme.append(r["ann_id"])
        for rows in by_img.values():
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    if rows[i]["category"] == rows[j]["category"] and _iou(
                            rows[i]["bbox"], rows[j]["bbox"]) >= duplicate_iou:
                        duplicates.append([rows[i]["ann_id"],
                                           rows[j]["ann_id"]])
        empty = [im["file_name"] for im in images.values()
                 if im["id"] not in by_img]
        return {"annotations_checked": len(self.rows),
                "out_of_bounds_ids": out_of_bounds[:20],
                "extreme_aspect_ratio_ids": extreme[:20],
                "extreme_aspect_threshold": max_aspect,
                "duplicate_pairs": duplicates[:20],
                "duplicate_iou_threshold": duplicate_iou,
                "num_issues": len(out_of_bounds) + len(extreme)
                + len(duplicates),
                "images_without_annotations": empty[:20],
                "num_images_without_annotations": len(empty)}

    def training_summary(self) -> dict:
        if not self.metrics:
            return {"error": "no training metrics were ingested"}
        m = self.metrics
        best = min(m, key=lambda r: r["val_loss"])
        last = m[-1]
        tail = [r["val_loss"] for r in m[-5:]]
        rising = len(tail) >= 3 and all(b >= a for a, b in
                                        zip(tail, tail[1:]))
        gap = last["val_loss"] - last["train_loss"]
        best_map = max(m, key=lambda r: r.get("val_map50", 0.0))
        return {"epochs_logged": len(m), "best_val_loss": _round(best["val_loss"]),
                "best_val_loss_epoch": best["epoch"],
                "final_train_loss": _round(last["train_loss"]),
                "final_val_loss": _round(last["val_loss"]),
                "generalization_gap_final": _round(gap),
                "val_loss_rising_last_epochs": rising,
                "best_val_map50": _round(best_map.get("val_map50", 0.0), 3),
                "best_val_map50_epoch": best_map["epoch"],
                "overfitting_hint": bool(
                    rising or (last["val_loss"] > 1.3 * best["val_loss"]))}

    # ---- plumbing ---------------------------------------------------------
    def _select(self, category: Optional[str]) -> List[dict]:
        if category:
            return [r for r in self.rows if r["category"] == category]
        return self.rows

    def registry(self) -> Dict[str, Callable[..., dict]]:
        return {"compute_box_area_stats": self.box_area_stats,
                "find_small_boxes": self.find_small_boxes,
                "analyze_class_balance": self.class_balance,
                "check_annotation_quality": self.check_annotation_quality,
                "get_training_summary": self.training_summary}

    def call(self, name: str, arguments: Dict[str, Any]) -> dict:
        func = self.registry().get(name)
        if func is None:
            return {"error": f"unknown tool {name!r}"}
        try:
            return func(**arguments)
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}


def tool_schemas(categories: Sequence[str]) -> List[dict]:
    """Provider-neutral JSON-schema tool specs."""
    cat = {"type": "string", "description": "Optional class filter.",
           "enum": list(categories)}
    return [
        {"name": "compute_box_area_stats",
         "description": "Exact bounding-box area statistics (pixels and "
                        "fraction of image) overall or for one class.",
         "parameters": {"type": "object", "properties": {"category": cat}}},
        {"name": "find_small_boxes",
         "description": "List suspiciously small boxes: area below a "
                        "fraction of the image area, or shorter side below "
                        "a pixel threshold. Use for label-noise checks.",
         "parameters": {"type": "object", "properties": {
             "max_area_ratio": {"type": "number",
                                "description": "e.g. 0.001 = 0.1% of image"},
             "min_side_px": {"type": "number"}, "category": cat,
             "limit": {"type": "integer"}}}},
        {"name": "analyze_class_balance",
         "description": "Per-class counts, shares, imbalance ratio, entropy "
                        "and which classes are under-represented.",
         "parameters": {"type": "object", "properties": {}}},
        {"name": "check_annotation_quality",
         "description": "Find out-of-bounds boxes, extreme aspect ratios, "
                        "duplicate boxes and images without annotations.",
         "parameters": {"type": "object", "properties": {
             "max_aspect": {"type": "number"},
             "duplicate_iou": {"type": "number"}}}},
        {"name": "get_training_summary",
         "description": "Summarise the training log: best epoch, final "
                        "losses, generalisation gap, overfitting signals.",
         "parameters": {"type": "object", "properties": {}}}]


# --------------------------------------------------------------------------
# LLM backends (neutral message format -> provider format)
# --------------------------------------------------------------------------
@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: List[ToolCall]


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, model: Optional[str] = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("ANTHROPIC_MODEL",
                                             "claude-sonnet-5-5")

    @staticmethod
    def _convert(messages: Sequence[dict]) -> List[dict]:
        out: List[dict] = []
        for msg in messages:
            if msg["role"] == "user":
                out.append({"role": "user", "content": msg["content"]})
            elif msg["role"] == "assistant":
                blocks: List[dict] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                blocks += [{"type": "tool_use", "id": c["id"],
                            "name": c["name"], "input": c["arguments"]}
                           for c in msg.get("tool_calls", [])]
                out.append({"role": "assistant", "content": blocks})
            else:  # tool result: merge consecutive results into one message
                block = {"type": "tool_result", "tool_use_id":
                         msg["tool_call_id"], "content": msg["content"]}
                if out and out[-1]["role"] == "user" and isinstance(
                        out[-1]["content"], list):
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out

    def chat(self, system: str, messages: Sequence[dict],
             tools: Sequence[dict]) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model, max_tokens=1500, system=system,
            tools=[{"name": t["name"], "description": t["description"],
                    "input_schema": t["parameters"]} for t in tools],
            messages=self._convert(messages))
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input))
                 for b in resp.content if b.type == "tool_use"]
        return LLMResponse(text, calls)


class OpenAIBackend:
    name = "openai"

    def __init__(self, model: Optional[str] = None):
        from openai import OpenAI
        self.client = OpenAI()  # honours OPENAI_API_KEY / OPENAI_BASE_URL
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    @staticmethod
    def _convert(system: str, messages: Sequence[dict]) -> List[dict]:
        out: List[dict] = [{"role": "system", "content": system}]
        for msg in messages:
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                out.append({"role": "assistant",
                            "content": msg.get("content") or None,
                            "tool_calls": [
                                {"id": c["id"], "type": "function",
                                 "function": {"name": c["name"],
                                              "arguments": json.dumps(
                                                  c["arguments"])}}
                                for c in msg["tool_calls"]]})
            elif msg["role"] == "tool":
                out.append({"role": "tool", "tool_call_id":
                            msg["tool_call_id"], "content": msg["content"]})
            else:
                out.append({"role": msg["role"], "content": msg["content"]})
        return out

    def chat(self, system: str, messages: Sequence[dict],
             tools: Sequence[dict]) -> LLMResponse:
        resp = self.client.chat.completions.create(
            model=self.model, messages=self._convert(system, messages),
            tools=[{"type": "function", "function": t} for t in tools])
        msg = resp.choices[0].message
        calls = [ToolCall(c.id, c.function.name,
                          json.loads(c.function.arguments or "{}"))
                 for c in (msg.tool_calls or [])]
        return LLMResponse(msg.content or "", calls)


def summarize_tool_result(name: str, result: dict) -> str:
    """Human-readable one-paragraph rendering of a tool result."""
    if "error" in result:
        return f"{name} failed: {result['error']}"
    if name == "find_small_boxes":
        text = (f"{result['num_flagged']} of {result['annotations_checked']} "
                f"boxes ({result['flagged_percent']}%) are suspiciously small "
                f"under {json.dumps(result['criteria'])}. By class: "
                f"{json.dumps(result['flagged_by_class'])}.")
        if result["smallest_examples"]:
            ex = result["smallest_examples"][0]
            text += (f" Smallest: ann {ex['ann_id']} in {ex['file']} "
                     f"({ex['category']}, {ex['area_px']} px^2).")
        return text
    if name == "analyze_class_balance":
        return (f"Class counts {json.dumps(result['counts'])}; imbalance "
                f"ratio {result['imbalance_ratio_max_over_min']}:1, "
                f"normalized entropy "
                f"{result['normalized_entropy_1_is_uniform']}, verdict "
                f"'{result['verdict']}'. Under-represented: "
                f"{result['under_represented_classes'] or 'none'}.")
    if name == "compute_box_area_stats":
        a = result["area_px"]
        return (f"Box area ({result['category']}, n={result['count']}): "
                f"median {a['median']} px^2, mean {a['mean']}, "
                f"p5 {a['p5']}, p95 {a['p95']}, min {a['min']}, max {a['max']}.")
    if name == "check_annotation_quality":
        return (f"{result['num_issues']} annotation issues: "
                f"{len(result['out_of_bounds_ids'])} out-of-bounds, "
                f"{len(result['extreme_aspect_ratio_ids'])} extreme aspect "
                f"(>{result['extreme_aspect_threshold']}), "
                f"{len(result['duplicate_pairs'])} duplicate pairs "
                f"(IoU>={result['duplicate_iou_threshold']}); "
                f"{result['num_images_without_annotations']} images lack "
                f"annotations.")
    if name == "get_training_summary":
        return (f"Best val loss {result['best_val_loss']} at epoch "
                f"{result['best_val_loss_epoch']}; final train/val "
                f"{result['final_train_loss']}/{result['final_val_loss']} "
                f"(gap {result['generalization_gap_final']}); best mAP50 "
                f"{result['best_val_map50']} (epoch "
                f"{result['best_val_map50_epoch']}); overfitting hint: "
                f"{result['overfitting_hint']}.")
    return json.dumps(result)[:500]


class OfflineBackend:
    """Keyword planner that drives the same tool loop without a network.

    It is deliberately transparent and deterministic: it maps phrases in the
    question to tool calls, parses simple thresholds such as "0.5%", and then
    writes the answer from the tool outputs.  Use a real LLM backend for
    open-ended questions.
    """

    name = "offline-planner"

    def __init__(self, categories: Sequence[str] = ()):
        self.categories = list(categories)

    def chat(self, system: str, messages: Sequence[dict],
             tools: Sequence[dict]) -> LLMResponse:
        question = next(m["content"] for m in reversed(messages)
                        if m["role"] == "user").split("\n\nRetrieved")[0]
        results = [m for m in messages if m["role"] == "tool"]
        if results:
            return LLMResponse(self._compose(messages, results), [])
        calls = self._plan(question.lower())
        if not calls:
            return LLMResponse(self._compose(messages, []), [])
        return LLMResponse("", calls)

    def _plan(self, q: str) -> List[ToolCall]:
        calls: List[Tuple[str, dict]] = []
        category = next((c for c in self.categories if c.lower() in q), None)
        if re.search(r"small|tiny|suspicious|outlier|too little", q):
            args: Dict[str, Any] = {}
            pct = re.search(r"(\d+(?:\.\d+)?)\s*%", q)
            if pct:
                args["max_area_ratio"] = float(pct.group(1)) / 100
            if category:
                args["category"] = category
            calls.append(("find_small_boxes", args))
        if re.search(r"imbalanc|balance|distribution|under-?represent|"
                     r"skew|rare|minority", q):
            calls.append(("analyze_class_balance", {}))
        if re.search(r"area|box size|how big|statistic", q) and not any(
                n == "find_small_boxes" for n, _ in calls):
            calls.append(("compute_box_area_stats",
                          {"category": category} if category else {}))
        if re.search(r"quality|duplicate|aspect|out.of.bounds|bounds|clean|"
                     r"label noise|error", q):
            calls.append(("check_annotation_quality", {}))
        if re.search(r"train|loss|epoch|overfit|converge|map|metric", q):
            calls.append(("get_training_summary", {}))
        return [ToolCall(f"offline_{i}", n, a)
                for i, (n, a) in enumerate(calls)]

    def _compose(self, messages: Sequence[dict], results: List[dict]) -> str:
        first_user = next(m["content"] for m in messages
                          if m["role"] == "user")
        chunk_ids = re.findall(r"### \[(.+?)\]", first_user)
        lines = [summarize_tool_result(r["name"], json.loads(r["content"]))
                 for r in results]
        if not lines:
            context = first_user.split("Retrieved context:")[-1].strip()
            lines = ["From the retrieved context: "
                     + " ".join(context.split("\n")[1:3])[:600]]
        cites = ", ".join(f"[{c}]" for c in chunk_ids[:3])
        return " ".join(lines) + (f" (Grounded in {cites}.)" if cites else "")


def make_backend(kind: str, categories: Sequence[str]):
    if kind == "auto":
        kind = ("anthropic" if os.environ.get("ANTHROPIC_API_KEY")
                else "openai" if os.environ.get("OPENAI_API_KEY")
                else "offline")
    if kind == "anthropic":
        return AnthropicBackend()
    if kind == "openai":
        return OpenAIBackend()
    return OfflineBackend(categories)


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a meticulous computer-vision dataset auditor. You receive "
    "retrieved context chunks (from a COCO annotation file and a training "
    "log), each labelled with an id like [dataset_overview]. Ground every "
    "claim in those chunks and cite their ids in square brackets. For any "
    "exact number about box areas, class balance, annotation errors or "
    "training behaviour, CALL THE TOOLS instead of estimating from the "
    "chunks. Never invent numbers. Finish with a short verdict and, when "
    "problems exist, one concrete fix.")


@dataclass
class AuditResult:
    question: str
    answer: str
    retrieved: List[Tuple[str, float]]
    tool_trace: List[dict]
    backend: str


class AuditorAgent:
    """Retrieval-augmented tool-calling loop."""

    def __init__(self, store: VectorStore, tools: AuditTools, backend,
                 top_k: int = 4, max_steps: int = 5):
        self.store, self.tools, self.backend = store, tools, backend
        self.top_k, self.max_steps = top_k, max_steps
        self.schemas = tool_schemas(tools.category_list)

    def ask(self, question: str) -> AuditResult:
        hits = self.store.search(question, self.top_k)
        context = "\n\n".join(
            f"### [{c.chunk_id}] (similarity {s:.2f})\n{c.text}"
            for c, s in hits)
        messages: List[dict] = [{
            "role": "user",
            "content": f"{question}\n\nRetrieved context:\n{context}"}]
        trace: List[dict] = []
        answer = ""
        for _ in range(self.max_steps):
            response = self.backend.chat(SYSTEM_PROMPT, messages, self.schemas)
            if not response.tool_calls:
                answer = response.text
                break
            messages.append({
                "role": "assistant", "content": response.text,
                "tool_calls": [{"id": c.call_id, "name": c.name,
                                "arguments": c.arguments}
                               for c in response.tool_calls]})
            for call in response.tool_calls:
                result = self.tools.call(call.name, call.arguments)
                trace.append({"tool": call.name, "arguments": call.arguments,
                              "result": result})
                messages.append({"role": "tool", "tool_call_id": call.call_id,
                                 "name": call.name,
                                 "content": json.dumps(result)[:6000]})
        else:
            answer = "(stopped: maximum tool-calling steps reached)"
        return AuditResult(question, answer,
                           [(c.chunk_id, s) for c, s in hits], trace,
                           getattr(self.backend, "name", "unknown"))


# --------------------------------------------------------------------------
# Demo / CLI
# --------------------------------------------------------------------------
DEMO_QUERIES = [
    ("RAG only", "Give me an overview of the dataset: how many images, "
                 "annotations and classes does it have?"),
    ("Tool call #1", "Are there suspiciously small bounding boxes? Flag "
                     "anything under 0.1% of the image area."),
    ("Tool call #2", "Is the dataset class-imbalanced, and which classes "
                     "are under-represented?"),
    ("Tool call #3", "Check annotation quality: duplicates, extreme aspect "
                     "ratios and out-of-bounds boxes."),
    ("RAG + tool", "Did training overfit? When did validation loss bottom "
                   "out?"),
]


def _shorten(obj: Any, max_items: int = 5) -> Any:
    """Trim long lists for display only (the LLM still sees everything)."""
    if isinstance(obj, list):
        trimmed = [_shorten(v, max_items) for v in obj[:max_items]]
        if len(obj) > max_items:
            trimmed.append(f"... {len(obj) - max_items} more")
        return trimmed
    if isinstance(obj, dict):
        return {k: _shorten(v, max_items) for k, v in obj.items()}
    return obj


def format_result(result: AuditResult, label: str = "") -> str:
    lines = [f"## {label}: {result.question}" if label
             else f"## {result.question}",
             f"*backend: {result.backend}*", "",
             "**Retrieved chunks:** " + ", ".join(
                 f"`{cid}` ({score:.2f})" for cid, score in result.retrieved),
             ""]
    for step in result.tool_trace:
        args = json.dumps(step["arguments"])
        lines.append(f"**Tool call:** `{step['tool']}({args})`")
        lines.append("```json\n" + json.dumps(_shorten(step["result"]))
                     + "\n```")
    lines += ["", f"**Answer:** {result.answer}", ""]
    return "\n".join(lines)


def build_agent(coco_path: str, metrics_path: Optional[str], backend: str,
                embedder: str, index_dir: Optional[str]) -> AuditorAgent:
    coco = load_coco(coco_path)
    metrics = load_metrics(metrics_path)
    store = VectorStore(make_embedder(embedder)).build(
        build_chunks(coco, metrics))
    if index_dir:
        store.save(index_dir)
    tools = AuditTools(coco, metrics)
    return AuditorAgent(store, tools,
                        make_backend(backend, tools.category_list))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--coco", required=True)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--backend", default="auto",
                        choices=["auto", "anthropic", "openai", "offline"])
    parser.add_argument("--embedder", default="auto",
                        choices=["auto", "st", "hash"])
    parser.add_argument("--index-dir", default=None,
                        help="persist chunks + embeddings here")
    parser.add_argument("--query", default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--log", default="audit_demo_log.md")
    args = parser.parse_args(argv)

    agent = build_agent(args.coco, args.metrics, args.backend, args.embedder,
                        args.index_dir)
    print(f"[auditor] {len(agent.store.chunks)} chunks | embedder="
          f"{agent.store.embedder.name} | backend="
          f"{getattr(agent.backend, 'name', '?')}")
    if args.demo:
        report = ["# Data Auditor demo run\n"]
        for label, question in DEMO_QUERIES:
            text = format_result(agent.ask(question), label)
            print(text)
            report.append(text)
        Path(args.log).write_text("\n".join(report), encoding="utf-8")
        print(f"[auditor] demo transcript saved to {args.log}")
    if args.query:
        print(format_result(agent.ask(args.query)))
    if args.interactive:
        while True:
            try:
                question = input("\nauditor> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question in ("", "exit", "quit"):
                break
            print(format_result(agent.ask(question)))


if __name__ == "__main__":
    main()
