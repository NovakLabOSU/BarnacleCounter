"""
Launch YOLOv8n-seg training for barnacle_seg_v3 in background.

Writes stdout+stderr to logs/barnacle_seg_v3_train.log.
Prints PID so the caller can track progress.

Hyperparameters reused from barnacle_seg_v2 args.yaml:
  imgsz=1024, batch=2, device=mps, workers=0, amp=True,
  augmentation: degrees=15, flipud=0.5, fliplr=0.5,
  copy_paste=0.3, erasing=0.4, auto_augment=randaugment,
  close_mosaic=10, mask_ratio=4, overlap_mask=True,
  max_det=1500, save_period=10, seed=0, deterministic=True,
  lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
  warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1,
  box=7.5, cls=0.5, dfl=1.5

Starting from COCO pretrained yolov8n-seg.pt (nc=1, single-class).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

LOG_PATH = ROOT / "logs" / "barnacle_seg_v3_train.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

TRAIN_SCRIPT = str(ROOT / "scripts" / "_run_training_v3.py")

# Write the actual training script that ultralytics runs
_TRAIN_CODE = '''
import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")  # fresh COCO pretrained weights, nc=80 -> overridden by nc=1 in data.yaml

model.train(
    data=str(ROOT / "data" / "yolo_dataset_v3" / "data.yaml"),
    epochs=100,
    patience=20,
    imgsz=1024,
    batch=2,
    device="mps",
    workers=0,
    amp=True,
    project=str(ROOT / "models" / "yolo"),
    name="barnacle_seg_v3",
    exist_ok=False,
    save_period=10,
    seed=0,
    deterministic=True,
    # single_cls is False — nc=1 from data.yaml already makes this single-class
    close_mosaic=10,
    overlap_mask=True,
    mask_ratio=4,
    max_det=1500,
    # Learning rate
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,
    # Loss weights
    box=7.5,
    cls=0.5,
    dfl=1.5,
    # Augmentation
    degrees=15.0,
    flipud=0.5,
    fliplr=0.5,
    copy_paste=0.3,
    copy_paste_mode="flip",
    auto_augment="randaugment",
    erasing=0.4,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    translate=0.1,
    scale=0.5,
    mosaic=1.0,
    mixup=0.0,
    plots=True,
    verbose=True,
)
print("Training complete.")
'''

# Write the helper training script
helper_path = ROOT / "scripts" / "_run_training_v3.py"
helper_path.write_text(_TRAIN_CODE)

log_file = open(LOG_PATH, "w")
proc = subprocess.Popen(
    [sys.executable, str(helper_path)],
    stdout=log_file,
    stderr=subprocess.STDOUT,
    cwd=str(ROOT),
)

print(f"Training PID : {proc.pid}")
print(f"Log file     : {LOG_PATH}")
print("Process started in background. Check log for progress.")

# Write PID to a small file for easy lookup
pid_path = ROOT / "logs" / "barnacle_seg_v3_train.pid"
pid_path.write_text(str(proc.pid))
print(f"PID file     : {pid_path}")
