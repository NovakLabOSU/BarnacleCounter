import sys
sys.path.insert(0, '/Users/novakm/Git/BarnacleCounter')
from ultralytics import YOLO

model = YOLO('yolov8n-seg.pt')
model.train(
    data='/Users/novakm/Git/BarnacleCounter/data/yolo_dataset_v3b/data.yaml',
    epochs=100,
    patience=20,
    imgsz=1024,
    batch=1,            # reduced from 2 to lower memory pressure
    device='cpu',
    project='/Users/novakm/Git/BarnacleCounter/models/yolo',
    name='barnacle_seg_v3b',
    exist_ok=False,
    amp=False,          # disable mixed precision — prevents MPS hangs
    workers=0,
    # augmentation — copy_paste removed (MPS hang trigger at 1024px)
    copy_paste=0.0,
    degrees=15,
    flipud=0.5,
    fliplr=0.5,
    auto_augment='randaugment',
    erasing=0.4,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    scale=0.5,
    mosaic=1.0,
    close_mosaic=10,
    overlap_mask=True,
    mask_ratio=4,
    max_det=1500,
    save_period=10,
    seed=0,
    deterministic=False,
    box=7.5,
    cls=0.5,
    dfl=1.5,
)
