#!/usr/bin/env bash
# Seconds-long check of Phases 2 and 3 on synthetic data (no scraping, no
# foundation models, no API key needed).
set -euo pipefail
python scripts/make_synthetic_data.py --out data_synth --images 40
python - << 'PY'
from coco_utils import load_coco, save_coco
from collect_and_annotate import split_coco
coco = load_coco("data_synth/annotations/annotations.json")
train, val = split_coco(coco, 0.2, seed=0)
save_coco(train, "data_synth/annotations/train.json")
save_coco(val, "data_synth/annotations/val.json")
PY
python train.py --train-ann data_synth/annotations/train.json \
  --val-ann data_synth/annotations/val.json --images data_synth/images \
  --epochs 3 --repeat 2 --batch-size 8 --workers 0 --warmup-epochs 1 \
  --run-name smoke --logger tensorboard
python llm_auditor.py --coco data_synth/annotations/annotations.json \
  --metrics runs/smoke/metrics.jsonl --backend offline --demo
