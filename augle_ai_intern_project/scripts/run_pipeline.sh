#!/usr/bin/env bash
# Full end-to-end run. Logs are written to logs/ so they can be pasted into
# the README "Demo run" section.
set -euo pipefail
mkdir -p logs
RUN=${RUN:-demo}

python collect_and_annotate.py all --data-dir data --target 160 --use-sam \
  2>&1 | tee logs/01_collect_and_annotate.log

python dataset.py --ann data/annotations/train.json --images data/images \
  --out logs/augmentation_preview.jpg

python train.py --train-ann data/annotations/train.json \
  --val-ann data/annotations/val.json --images data/images \
  --run-name "$RUN" --logger tensorboard 2>&1 | tee logs/02_train.log

python llm_auditor.py --coco data/annotations/annotations.json \
  --metrics "runs/$RUN/metrics.jsonl" --demo --log logs/03_auditor_demo.md \
  2>&1 | tee logs/03_auditor_stdout.log
