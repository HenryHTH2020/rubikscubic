#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

conda run --no-capture-output -n MLE python -u deepcubea.py train \
  --iterations 10000 \
  --batch-size 10000 \
  --device cuda \
  --target-update-every 100 \
  --log-every 1 \
  --progress-every-seconds 10 \
  --checkpoint-every 10 \
  --checkpoint-dir checkpoints \
  --resume-latest \
  --save-versioned-model \
  --versioned-model-dir model_versions \
  --eval-every 200 \
  --eval-depths 15 16 17 20 22 25\
  --eval-samples 20 \
  --eval-search-samples 5 \
  --eval-search-batch-size 10000 \
  --eval-search-max-generated-nodes 10000000 \
  --eval-search-path-cost-weight 0.6 \
  --device cuda
