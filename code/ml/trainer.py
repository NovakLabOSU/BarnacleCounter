"""
YOLOv8-seg training module for BarnacleCounter active learning.

Wraps the Ultralytics YOLO API for fine-tuning on the tiled barnacle dataset.
Call train_yolov8_seg() from scripts/train_yolov8.py or the FastAPI /train route.
"""
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = ROOT / "models" / "yolo"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train_yolov8_seg(
    dataset_yaml: Path,
    base_model: str = "yolov8n-seg.pt",   # nano; switch to yolov8s-seg for more capacity
    output_name: str = "barnacle_seg",
    imgsz: int = 1024,
    epochs: int = 100,
    batch: int = 4,          # 4 tiles at 1024² fits ~24 GB GPU; use 2 for <16 GB
    patience: int = 20,       # early stopping
    device: Optional[str] = None,
    workers: int = 4,
    progress_file: Optional[Path] = None,  # write per-epoch JSON here if provided
    **extra_kwargs,
) -> Path:
    """
    Fine-tune YOLOv8-seg on the tiled barnacle dataset.

    Args:
        dataset_yaml: Path to the tiled dataset YAML (from prepare_yolo_tiles.py).
        base_model: Ultralytics model identifier or path to .pt weights.
        output_name: Name for the saved run (models/yolo/<output_name>/).
        imgsz: Training resolution (1024 matches tile size for barnacles).
        epochs: Maximum training epochs.
        batch: Batch size (reduce if OOM).
        patience: Early-stopping patience in epochs.
        device: "mps", "cuda:0", "cpu", or None for auto-detect.
        workers: DataLoader workers.
        **extra_kwargs: Passed directly to model.train().

    Returns:
        Path to the best checkpoint (best.pt).
    """
    from ultralytics import YOLO

    import os
    if device is None:
        import torch
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

    # MPS stability: disable high-watermark ratio and force workers=0 to prevent
    # Metal command-buffer hangs during long training runs on Apple Silicon.
    if device == "mps":
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
        workers = 0  # dataloader workers conflict with MPS memory management

    # Resume from last.pt if it exists (after a crash or interruption)
    last_pt = MODELS_DIR / output_name / "weights" / "last.pt"
    if last_pt.exists() and "resume" not in extra_kwargs:
        print(f"Resuming training from {last_pt}")
        model = YOLO(str(last_pt))
        extra_kwargs["resume"] = True
    else:
        model = YOLO(base_model)

    # Register per-epoch progress callback when a target file is provided.
    if progress_file is not None:
        import json as _json
        from datetime import datetime as _dt
        _pf = Path(progress_file)
        _total = epochs

        def _on_epoch_end(trainer):
            try:
                current = trainer.epoch + 1  # YOLO epochs are 0-indexed
                metrics = getattr(trainer, "metrics", {}) or {}
                train_loss = None
                if hasattr(trainer, "tloss") and trainer.tloss is not None:
                    try:
                        train_loss = float(trainer.tloss)
                    except Exception:
                        pass
                val_loss_raw = metrics.get("val/seg_loss", None)
                val_loss = float(val_loss_raw) if val_loss_raw is not None else None
                _pf.parent.mkdir(parents=True, exist_ok=True)
                _pf.write_text(_json.dumps({
                    "status": "running",
                    "current_epoch": current,
                    "total_epochs": _total,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "timestamp": _dt.utcnow().isoformat() + "Z",
                }))
            except Exception:
                pass  # never abort training due to progress-file errors

        model.add_callback("on_fit_epoch_end", _on_epoch_end)

    result = model.train(
        data=str(dataset_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        device=device,
        workers=workers,
        project=str(MODELS_DIR),
        name=output_name,
        # Augmentation — heavy for small training set
        hsv_h=0.015,     # hue shift ±1.5°
        hsv_s=0.7,       # saturation
        hsv_v=0.4,       # value
        degrees=15.0,    # rotation ±15°
        translate=0.1,   # translation ±10%
        scale=0.5,       # scale ±50%
        fliplr=0.5,      # horizontal flip
        flipud=0.5,      # vertical flip (OK for top-down photos)
        mosaic=1.0,      # mosaic augmentation (4 tiles combined)
        copy_paste=0.3,  # copy-paste barnacles between tiles
        # Small-object tuning
        overlap_mask=True,
        mask_ratio=4,
        single_cls=False,
        # Logging
        verbose=True,
        save=True,
        save_period=10,   # checkpoint every 10 epochs
        **extra_kwargs,
    )

    best_pt = Path(result.save_dir) / "weights" / "best.pt"
    # Also copy to a canonical location for easy reference
    canonical = MODELS_DIR / f"{output_name}_best.pt"
    if best_pt.exists():
        import shutil
        shutil.copy2(best_pt, canonical)
        print(f"\nBest checkpoint saved to: {canonical}")

    return canonical if canonical.exists() else best_pt


def validate_yolov8_seg(
    weights: Path,
    dataset_yaml: Path,
    imgsz: int = 1024,
    device: Optional[str] = None,
    max_det: int = 674,
) -> dict:
    """
    Run YOLO validation and return metrics dict.
    Keys: box/map50, box/map50-95, seg/map50, seg/map50-95, etc.
    """
    from ultralytics import YOLO

    if device is None:
        import torch
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

    model = YOLO(str(weights))
    metrics = model.val(data=str(dataset_yaml), imgsz=imgsz, device=device,
                        max_det=max_det)
    return {
        "box_map50":    float(metrics.box.map50),
        "box_map50_95": float(metrics.box.map),
        "seg_map50":    float(metrics.seg.map50),
        "seg_map50_95": float(metrics.seg.map),
    }


def predict_yolov8_seg(
    weights: Path,
    image_path: Path,
    imgsz: int = 1024,
    conf: float = 0.25,
    iou: float = 0.45,
    device: Optional[str] = None,
) -> list[dict]:
    """
    Run YOLO-seg inference on a single (tile-sized) image.

    Returns a list of dicts, one per detection:
    {cls, conf, bbox_xyxy: [x1,y1,x2,y2], mask_polygon: [[x,y],...]}
    """
    from ultralytics import YOLO
    import numpy as np

    if device is None:
        import torch
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

    model = YOLO(str(weights))
    results = model.predict(
        str(image_path),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
    )

    detections = []
    for r in results:
        if r.masks is None:
            continue
        for i in range(len(r.boxes)):
            box = r.boxes[i]
            mask_xy = r.masks.xy[i]  # (N,2) array in pixel coords
            detections.append({
                "cls": int(box.cls.item()),
                "conf": float(box.conf.item()),
                "bbox_xyxy": box.xyxy[0].tolist(),
                "mask_polygon": mask_xy.tolist(),
            })
    return detections
