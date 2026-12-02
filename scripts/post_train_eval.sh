#!/usr/bin/env bash
# Post-training evaluation pipeline for Mask R-CNN v2.
# Waits for training PID to finish, then runs eval_maskrcnn.py and eval_against_dots.py.
# Usage: bash scripts/post_train_eval.sh <TRAIN_PID>
set -euo pipefail

TRAIN_PID="${1:-}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$REPO/.venv/bin/python"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
export PYTHONUNBUFFERED=1

echo "[post_train_eval] Started at $(date). Waiting for training PID $TRAIN_PID ..."

if [ -n "$TRAIN_PID" ]; then
    while kill -0 "$TRAIN_PID" 2>/dev/null; do
        sleep 60
    done
    echo "[post_train_eval] Training PID $TRAIN_PID exited at $(date)."
else
    echo "[post_train_eval] No PID given — running eval immediately."
fi

echo ""
echo "=== Step 1: Mask R-CNN COCO evaluation ==="
"$PYTHON" -u "$REPO/scripts/eval_maskrcnn.py" \
    --checkpoint "$REPO/models/maskrcnn_v2/best.pt" \
    --val-json    "$REPO/data/maskrcnn_coco_v2/val.json" \
    --output-dir  "$REPO/data/maskrcnn_v2_eval" \
    --device mps \
    --conf-threshold 0.05

echo ""
echo "=== Step 2: Dot-based scoring (class-agnostic and class-aware) ==="
"$PYTHON" -u "$REPO/scripts/eval_against_dots.py" \
    --preds    "$REPO/data/maskrcnn_v2_eval/predictions_dots.csv" \
    --dots-dir "$REPO/data/yolo_tiles_v2/dots/val"

echo ""
echo "[post_train_eval] All done at $(date)."
