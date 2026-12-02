#!/bin/bash
# Post-training evaluation for barnacle_seg_v2
# Run after training PID 17216 completes
set -e
cd /Users/novakm/Git/BarnacleCounter

WEIGHTS=models/yolo/barnacle_seg_v2/weights/best.pt
V2_YAML=data/yolo_tiles_v2/dataset.yaml
SCRATCH=models/yolo/barnacle_seg_v2_eval_scratch

echo "=== Post-training eval at $(date) ==="
echo "Best weights: $WEIGHTS"
ls -la $WEIGHTS

echo ""
echo "=== Official YOLO val: NEW model (v2) on v2 val set ==="
.venv/bin/python - <<'EOF'
import sys; sys.path.insert(0, '.')
from code.ml.trainer import validate_yolov8_seg
from pathlib import Path
w = Path('models/yolo/barnacle_seg_v2/weights/best.pt')
y = Path('data/yolo_tiles_v2/dataset.yaml')
print(f"Validating {w} ...")
metrics = validate_yolov8_seg(w, y, imgsz=1024, device='cpu', max_det=1500)
print("NEW model on v2 val:")
for k, v in metrics.items():
    print(f"  {k:<23} {v:>8.4f}")
EOF

echo ""
echo "=== Dot eval: NEW model vs v2 dots ==="
.venv/bin/python scripts/eval_against_dots.py \
    --weights $WEIGHTS \
    --val-images data/yolo_tiles_v2/images/val \
    --dots-dir data/yolo_tiles_v2/dots/val \
    --out-preds /tmp/preds_new_barnacle_seg_v2.csv \
    --device cpu \
    --conf-floor 0.01 \
    --max-det 3000

echo ""
echo "=== Done at $(date) ==="
