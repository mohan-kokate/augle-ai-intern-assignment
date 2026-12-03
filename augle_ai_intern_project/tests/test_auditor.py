"""Tests for the RAG data auditor (no network, no torch required)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from llm_auditor import (AuditTools, AuditorAgent, HashingEmbedder,  # noqa: E402
                         OfflineBackend, VectorStore, build_chunks,
                         load_metrics)
from make_synthetic_data import make_dataset  # noqa: E402


def _fake_metrics(n=12):
    """Synthetic training log that starts overfitting after epoch 7."""
    rows = []
    for e in range(1, n + 1):
        val = 2.0 - 0.15 * e if e <= 7 else 0.95 + 0.08 * (e - 7)
        rows.append({"epoch": e, "train_loss": 2.2 - 0.18 * e,
                     "val_loss": val, "val_map50": min(0.6, 0.05 * e),
                     "lr": 1e-3})
    return rows


def _setup(tmp_path):
    coco = make_dataset(tmp_path / "d", 30, seed=1, defects=True)
    metrics = _fake_metrics()
    store = VectorStore(HashingEmbedder()).build(build_chunks(coco, metrics))
    tools = AuditTools(coco, metrics)
    agent = AuditorAgent(store, tools, OfflineBackend(tools.category_list))
    return coco, metrics, store, tools, agent


def test_small_box_tool_matches_manual_computation(tmp_path):
    coco, _, _, tools, _ = _setup(tmp_path)
    img = {i["id"]: i for i in coco["images"]}
    manual = sum(
        (a["bbox"][2] * a["bbox"][3])
        / (img[a["image_id"]]["width"] * img[a["image_id"]]["height"]) < 0.001
        or min(a["bbox"][2:]) < 8 for a in coco["annotations"])
    result = tools.find_small_boxes(max_area_ratio=0.001, min_side_px=8)
    assert result["num_flagged"] == manual > 0
    areas = [e["area_px"] for e in result["smallest_examples"]]
    assert areas == sorted(areas)


def test_class_balance_detects_injected_imbalance(tmp_path):
    _, _, _, tools, _ = _setup(tmp_path)
    result = tools.class_balance()
    assert result["verdict"] in ("moderate", "severe")
    assert "connector" in result["under_represented_classes"]
    assert sum(result["counts"].values()) == len(tools.rows)


def test_quality_tool_finds_injected_duplicate(tmp_path):
    _, _, _, tools, _ = _setup(tmp_path)
    assert len(tools.check_annotation_quality()["duplicate_pairs"]) >= 1


def test_training_summary_flags_overfitting(tmp_path):
    _, _, _, tools, _ = _setup(tmp_path)
    summary = tools.training_summary()
    assert summary["best_val_loss_epoch"] == 7
    assert summary["overfitting_hint"] is True


def test_retrieval_returns_relevant_chunk(tmp_path):
    _, _, store, _, _ = _setup(tmp_path)
    top = store.search("how did the validation loss change per epoch", 3)
    assert any(c.kind == "training" for c, _ in top)
    top = store.search("statistics for class capacitor", 3)
    assert top[0][0].chunk_id == "class_capacitor"


def test_agent_runs_tool_loop_and_cites_chunks(tmp_path):
    *_, agent = _setup(tmp_path)
    result = agent.ask("Are there tiny boxes under 0.2% of the image?")
    assert [t["tool"] for t in result.tool_trace] == ["find_small_boxes"]
    assert result.tool_trace[0]["arguments"]["max_area_ratio"] == 0.002
    assert "Grounded in" in result.answer
    result = agent.ask("Is the dataset class imbalanced?")
    assert result.tool_trace[0]["tool"] == "analyze_class_balance"


def test_vector_store_save_roundtrip(tmp_path):
    _, _, store, _, _ = _setup(tmp_path)
    store.save(tmp_path / "idx")
    emb = np.load(tmp_path / "idx" / "embeddings.npy")
    chunks = json.loads((tmp_path / "idx" / "chunks.json").read_text())
    assert emb.shape[0] == len(chunks) == len(store.chunks)


def test_load_metrics_skips_blank_lines(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text('{"epoch": 1}\n\n{"epoch": 2}\n')
    assert [r["epoch"] for r in load_metrics(path)] == [1, 2]
