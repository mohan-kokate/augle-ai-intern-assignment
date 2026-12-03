# PCB Component Detection: Automated Curation, Vision Training & LLM Data Auditing

End-to-end pipeline for the Augle AI *AI Intern Assignment*:

1. **Collect & auto-label**: Playwright scrapes high-resolution printed-circuit-board images; Grounding DINO (+ optional SAM) labels them zero-shot; output is validated, strict COCO JSON.
2. **Train**: a custom residual CNN detector, written from scratch, with a hand-written training loop, custom loss, LR scheduler, early stopping and TensorBoard / W&B tracking.
3. **Audit**: an agentic RAG assistant that ingests the COCO file and the training log, answers questions about dataset health with retrieved evidence, and calls Python tools for exact statistics.

**Domain:** PCBs, with classes `chip`, `capacitor`, `connector` (any other domain works through `--classes name:prompt`).

---

## Repository layout

| File | Purpose |
|---|---|
| `collect_and_annotate.py` | Playwright scraper, Grounding DINO / SAM annotator, COCO writer + validator + train/val split |
| `dataset.py` | `CocoDetectionDataset` and the OpenCV geometry pipeline (letterbox, affine, boxes, polygons, masks, target encoding) |
| `train.py` | Custom CNN (`TinyCenterNet`), loss, LR scheduler, early stopping, training loop, mAP, TensorBoard/W&B |
| `llm_auditor.py` | Chunking, embeddings, vector store, tool functions, tool-calling agent, demo queries |
| `coco_utils.py` | Dependency-free COCO schema validator and helpers |
| `tests/` | 26 test functions (30 cases): geometry, COCO validation, model/loss/scheduler, auditor tools and retrieval |
| `scripts/` | `run_pipeline.sh` (full run with logs), `smoke_test.sh` (seconds, synthetic data), `make_synthetic_data.py` |
| `requirements.txt` | Exact pins for every dependency |

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium          # browser binary for the scraper
```

Optional environment variables for the auditor's LLM (otherwise the offline planner is used):

```bash
export ANTHROPIC_API_KEY=...         # Claude backend (ANTHROPIC_MODEL overrides the model)
export OPENAI_API_KEY=...            # OpenAI or any compatible server (OPENAI_BASE_URL, OPENAI_MODEL)
```

A GPU is recommended for the annotation stage (Grounding DINO + SAM); training the ~3M-parameter model works on CPU or GPU.

## Run it

```bash
# Phase 1: scrape >=150 images, auto-label, validate, split
python collect_and_annotate.py all --data-dir data --target 160 --use-sam
#   -> data/images/, data/sources.json (URL + license per image)
#   -> data/annotations/{annotations,train,val}.json

# Preview what the augmentation does to boxes and masks
python dataset.py --ann data/annotations/train.json --images data/images --out preview.jpg

# Phase 2: train (TensorBoard by default; --logger wandb for W&B)
python train.py --train-ann data/annotations/train.json \
    --val-ann data/annotations/val.json --images data/images --run-name demo
tensorboard --logdir runs

# Phase 3: audit
python llm_auditor.py --coco data/annotations/annotations.json \
    --metrics runs/demo/metrics.jsonl --demo
python llm_auditor.py --coco ... --metrics ... --interactive

# Everything above, with logs in logs/
bash scripts/run_pipeline.sh
```

No data and a few seconds to spare? `bash scripts/smoke_test.sh` runs Phases 2 and 3 on synthetic rectangles. Run the tests with `pytest -q`.

---

## Phase 1: data engineering

**Scraping.** Playwright (Chromium) walks Wikimedia Commons file-search result pages for several PCB queries, opens each `File:` page, extracts the original-image URL and license, and downloads through the browser's request context. Wikimedia Commons was chosen because it allows polite automated access (descriptive User-Agent, modest request rate; set your contact e-mail in `USER_AGENT`) and every image carries a license; `data/sources.json` keeps the page URL and license of each image. Images are kept only if the short side is at least 800 px, then de-duplicated by SHA-1 and a 64-bit difference hash (Hamming distance <= 4), and capped at 1600 px on the long side. The crawl resumes from `sources.json`, backs off on HTTP 429 and sleeps between requests.

**Zero-shot labeling.** Grounding DINO is prompted once per class (`"capacitor."`, ...) so labels are never ambiguous. Detections are clipped, small slivers (< 6 px) and near-whole-image boxes are dropped, and per-class NMS removes duplicates. With `--use-sam`, each surviving box prompts SAM; the mask becomes COCO polygons via `cv2.findContours` + `approxPolyDP`, and `area` is the mask area. Without SAM, `segmentation` is empty and only boxes are used.

**COCO and validation.** `coco_utils.validate_coco` checks required keys, unique ids, annotation -> image/category integrity, finite positive bboxes inside image bounds, `iscrowd`, polygon structure and that every image file exists. The annotate stage raises (so nothing proceeds to Phase 2) if `annotations.json`, `train.json` or `val.json` fail. `CocoDetectionDataset` validates again on load. Splits are by image with a fixed seed.

**Preprocessing geometry** (`dataset.py`). All geometry is one 3x3 matrix per sample (letterbox x random affine), applied once to everything:

- *Image*: a single `cv2.warpAffine`, i.e. one interpolation only. Heavy down-scaling gets a matching Gaussian pre-blur to avoid aliasing.
- *Half-pixel correctness*: COCO boxes live in continuous coordinates (pixel *i* covers [i, i+1)); OpenCV samples at pixel centres. The matrix is conjugated by a 0.5 px shift before warping, which removes a systematic misalignment between image and boxes (verified by `test_image_and_box_stay_aligned_after_scaling`).
- *Boxes*: the new box is the tight axis-aligned box around the transformed **polygon** when a mask exists (tighter under rotation than the transformed corners), otherwise around the four transformed corners. Boxes are clipped and dropped if less than 30 % remains visible or a side is < 2 px.
- *Masks*: polygons are transformed point-wise and rasterised with sub-pixel `fillPoly`. A test checks that this agrees (IoU > 0.93) with warping the rasterised mask directly.
- *Photometric*: hue / saturation / value jitter by lookup tables (no effect on geometry). Normalisation uses ImageNet mean / std on RGB.
- *Reproducibility*: sample randomness is `default_rng([seed, epoch, index])`, so results are identical regardless of the number of DataLoader workers.

Augmentation is composed in **one** warp, so there is no quality loss from resizing and rotating in separate passes.

## Phase 2: model and training

### Architecture

```
input 3x256x256
 stem  5x5 s2 -> 3x3                      24 ch   /2
 stage1  ResBlock x1 (s2)                 32 ch   /4  ----------\
 stage2  ResBlock x2 (first s2)           64 ch   /8  --------\  |   lateral 1x1 -> 64 ch
 stage3  ResBlock x2 (first s2)          128 ch   /16 ------\  | |   top-down: upsample + add
 stage4  ResBlock x2 (first s2)          256 ch   /32 -> P5  v  v v   -> 3x3 smooth
                                                              P4 -> P3 -> P2 (/4, 64 ch)
 heads on P2:  heat-map [C,64,64]  +  regression [4,64,64] (off_x, off_y, log w, log h)
```

~3.0 M parameters, 16 backbone conv layers, no pretrained weights and no off-the-shelf backbone.

| Decision | Reason |
|---|---|
| **Depth: 16 backbone convs, widths 32-256** | ResNet-18-class depth, narrower. About 130 training images is a small-data regime; a wider or deeper net overfits. Four stages give strides 4-32, enough to cover tiny SMD parts and large connectors. |
| **Kernel sizes: 5x5 stem, 3x3 body, 1x1 for projections / laterals / heads** | A 5x5 stride-2 stem gets a large receptive field cheaply at full resolution, where PCB texture is fine-grained. Elsewhere stacked 3x3 convs match bigger kernels with fewer parameters and more non-linearity. 1x1 convs change channel counts without spatial cost. |
| **Residual skips in every block** | Identity paths keep gradients healthy when training from scratch, and let the net start near identity. Projection shortcuts (1x1, strided) are used only where shape changes. |
| **FPN-style lateral skips** | Components are tiny: stride-4 detail is needed for localisation while stride-32 context (what kind of board region is this?) is needed for classification. The top-down path fuses both. |
| **Receptive field** | The stride-32 stage has a theoretical receptive field of 413 px, larger than the 256 px input, so every cell sees the whole board. |
| **BatchNorm + SiLU, Kaiming init** | Stable from-scratch optimisation at batch size 16. Heat-map bias starts at -2.19 (p ~ 0.1) so the sea of negative cells doesn't swamp early training; regression bias starts at box size ~4.5 cells. |
| **Anchor-free CenterNet-style head** | No anchor tuning for wildly different component sizes, and decoding is a 3x3 max-pool peak pick. |

### Loss, loop and schedule

- **Loss** (`DetectionLoss`): penalty-reduced focal loss on the Gaussian heat-map (CornerNet/CenterNet) + 2 x GIoU loss on boxes decoded at ground-truth centre cells + L1 on the sub-cell centre offset. GIoU optimises the quantity that is evaluated (overlap) and still gives gradient for non-overlapping boxes.
- **Loop** (`train_one_epoch`, `evaluate`): plain PyTorch, no trainer wrappers. `zero_grad(set_to_none=True)` -> forward (optional CUDA autocast) -> loss in fp32 -> `GradScaler` backward -> unscale -> `clip_grad_norm_` -> step -> scheduler step. Non-finite losses are skipped. Every batch tensor is moved to the model's device in one place (`to_device`); evaluation runs under `model.eval()` and `no_grad`.
- **LR schedule**: AdamW with per-iteration linear warm-up then cosine decay to 1 % of the peak (`build_scheduler`).
- **Early stopping** (`EarlyStopping`): monitors `val_loss` (min) or `val_map50` (max) with patience and `min_delta`; `best.pt` is written on every improvement, `last.pt` every epoch.
- **Metric**: mAP@0.5 (VOC all-point interpolation, implemented in `average_precision`), reported on the validation split every epoch.
- **Reproducibility**: seeds for `random` / NumPy / torch / CUDA, `cudnn.deterministic`, `use_deterministic_algorithms(warn_only=True)`, seeded shuffle generator, deterministic per-sample augmentation, `config.json` saved with every run.
- **Small-data trick**: `--repeat 4` revisits the training set four times per epoch, each time with different augmentation.

### Tracking

`--logger tensorboard|wandb|none`. Logged each epoch: all loss components, val loss, mAP@0.5, learning rate, plus two images: `samples/augmented_train` (what the network actually saw this epoch, with transformed ground-truth boxes) and `samples/val_predictions` (ground truth in green, predictions in red). The same numbers are written to `runs/<name>/metrics.jsonl`, which Phase 3 ingests.

## Phase 3: agentic RAG auditor

```
coco.json + metrics.jsonl --chunk--> overview | health summary | per-class | per-image groups | epoch groups
                                         |  embed (MiniLM, or hashing TF-IDF offline)
                                         v
question --retrieve top-k--> prompt = question + cited context chunks --> LLM
                                                                          |  tool_use?
            AuditTools (exact maths on the JSON) <------ call ------------+
                  +------ result ------> LLM --> final answer citing [chunk_ids]
```

- **Chunking.** Structured JSON is turned into short, self-describing text: one dataset-overview chunk, one statistical-health chunk, one chunk per class (counts, area percentiles), per-image groups of 8, and epoch groups of 5 plus a training summary. Each has a stable id used in citations.
- **Vector store.** `VectorStore` is a small cosine-similarity index over normalised embeddings with `save()` (`embeddings.npy` + `chunks.json`). `--embedder auto` prefers `sentence-transformers/all-MiniLM-L6-v2` and falls back to a deterministic hashed uni+bigram TF-IDF embedder (CRC32, so it is reproducible) when offline.
- **Tools** (`AuditTools`, each returns JSON): `find_small_boxes` (area ratio / side thresholds, optionally per class), `analyze_class_balance` (counts, imbalance ratio, normalised entropy, verdict), `compute_box_area_stats`, `check_annotation_quality` (out-of-bounds, extreme aspect ratio, duplicate boxes by IoU, empty images), `get_training_summary` (best epoch, generalisation gap, overfitting hint). Tool schemas are provider-neutral and converted for each backend.
- **Agent loop.** Retrieval, then up to 5 LLM / tool rounds; the system prompt requires citations and forbids estimating numbers that a tool can compute. The result object keeps retrieved chunks, every tool call with arguments and the output, so the trace is auditable.
- **Backends.** `anthropic` (Messages API tool use), `openai` (chat-completions function calling, any compatible server) and `offline`, a transparent keyword planner that drives the *same* loop with no network so tests and demos are reproducible. It is a test fixture, not a language model; use a real backend for open-ended questions. `--backend auto` picks by available API key.

## Sample output: auditor demo

Produced by `python llm_auditor.py --demo --backend offline` on the **synthetic** smoke-test data (`scripts/make_synthetic_data.py`, with injected tiny boxes, a duplicate and class imbalance) and a **synthetic** training log used only as a test fixture. These are not results from the real PCB dataset or a trained model.

```
[auditor] 14 chunks | embedder=hashing-tfidf | backend=offline-planner

## Tool call #1: Are there suspiciously small bounding boxes? Flag anything under 0.1% of the image area.
Retrieved chunks: dataset_health_summary (0.21), images_9_16, images_25_32
Tool call: find_small_boxes({"max_area_ratio": 0.001})
Answer: 10 of 136 boxes (7.35%) are suspiciously small ... By class: {"chip": 6, "capacitor": 4}.
        Smallest: ann 61 in img_0019.jpg (chip, 9.0 px^2). (Grounded in [dataset_health_summary], ...)

## Tool call #2: Is the dataset class-imbalanced, and which classes are under-represented?
Tool call: analyze_class_balance({})
Answer: Class counts {"chip": 94, "capacitor": 34, "connector": 8}; imbalance ratio 11.75:1,
        normalized entropy 0.7, verdict 'severe'. Under-represented: ['connector'].

## Tool call #3: Check annotation quality: duplicates, extreme aspect ratios and out-of-bounds boxes.
Tool call: check_annotation_quality({})
Answer: 1 annotation issues: 0 out-of-bounds, 0 extreme aspect (>8.0), 1 duplicate pairs (IoU>=0.9) ...

## RAG + tool: Did training overfit? When did validation loss bottom out?
Retrieved chunks: training_summary (0.14), training_epochs_6_10, ...
Tool call: get_training_summary({})
Answer: Best val loss 0.95 at epoch 7; final train/val 0.04/1.35 (gap 1.31); overfitting hint: True.
```

The demo covers three distinct tool-call scenarios plus a RAG-only question and a combined RAG + tool question; the full transcript is written to `audit_demo_log.md`.

## Your end-to-end demo run (fill in before submitting)

> The assignment asks for at least one logged end-to-end run on the real data. Run `bash scripts/run_pipeline.sh`, then paste the relevant parts of `logs/` below. Replace this block; do not leave it as is.

```
# logs/01_collect_and_annotate.log  ->  images collected, objects per class, "COCO schema validation PASSED ..."
# logs/02_train.log                 ->  per-epoch lines, best epoch / early-stopping message, final mAP@0.5
# logs/03_auditor_demo.md           ->  the five demo queries with tool calls (ideally with a real LLM backend)
```

## Testing

```bash
pytest -q
```

- `test_geometry.py`: letterbox maps, 90-degree rotation swaps width/height, flip mirrors boxes, clipping and visibility filtering, image-vs-box alignment at sub-pixel level, polygon-vs-warped-mask agreement over random affines, polygon boxes tighter than corner boxes, normalisation round trip, target-encoding peak, COCO validator accept/reject.
- `test_model.py`: output shapes, finite loss and gradients reaching *every* parameter, GIoU known values, overfitting a single batch, decoding to canvas pixels, scheduler shape, early stopping.
- `test_auditor.py`: each tool against a manual computation, injected defects are found, retrieval returns the right chunk kind, agent tool loop and citations, store persistence.

## Limitations and notes

- Zero-shot labels are noisy; boxes below the thresholds above are filtered but no human review is performed. The auditor exists to surface such issues, and the typical next step is to fix flagged annotations and retrain.
- Scraper CSS selectors target the current Wikimedia Commons layout. If the site changes, update `collect_file_pages` / `read_file_page`.
- Images carry their own licenses (see `data/sources.json`); do not redistribute the dataset without checking them.
- Training from scratch on ~150 images yields a modest detector. The point of the model is correct, well-justified machinery, not state-of-the-art accuracy.
