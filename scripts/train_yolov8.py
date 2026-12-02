"""
Train YOLOv8-seg on the tiled barnacle dataset.

Run after prepare_yolo_tiles.py has created data/yolo_tiles/.

Usage:
    python scripts/train_yolov8.py [--model yolov8n-seg.pt] [--epochs 100]
                                    [--batch 4] [--imgsz 1024]
                                    [--data PATH/dataset.yaml] [--name barnacle_seg]
                                    [--max-det 674]

Outputs:
    models/yolo/barnacle_seg/   — full run artefacts
    models/yolo/barnacle_seg_best.pt — canonical best checkpoint
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from code.ml.trainer import train_yolov8_seg, validate_yolov8_seg

# Default dataset — v1 tiles; override with --data for v2
_DEFAULT_DATASET_YAML = ROOT / "data" / "yolo_tiles" / "dataset.yaml"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="yolov8n-seg.pt",
                        help="Base weights (default: yolov8n-seg.pt nano; use yolov8s-seg.pt for more capacity)")
    parser.add_argument("--epochs",  type=int, default=100)
    parser.add_argument("--batch",   type=int, default=4,
                        help="Batch size (reduce to 2 if OOM on 16 GB system)")
    parser.add_argument("--imgsz",   type=int, default=1024)
    parser.add_argument("--patience",type=int, default=20,
                        help="Early-stopping patience in epochs")
    parser.add_argument("--name",    default="barnacle_seg",
                        help="Run name for models/yolo/<name>/")
    parser.add_argument("--data",    default=None,
                        help="Path to dataset YAML "
                             "(default: data/yolo_tiles/dataset.yaml). "
                             "Pass data/yolo_tiles_v2/dataset.yaml for the v2 dataset.")
    parser.add_argument("--max-det", type=int, default=674,
                        help="Maximum detections per image during training/val "
                             "(default: 674, the v1 value; set >=1500 for v2 tiles).")
    args = parser.parse_args()

    dataset_yaml = Path(args.data) if args.data else _DEFAULT_DATASET_YAML

    if not dataset_yaml.exists():
        print(f"ERROR: {dataset_yaml} not found.")
        print("Run:  python scripts/prepare_yolo_tiles.py  first.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"BarnacleCounter — YOLOv8-seg Training")
    print(f"{'='*60}")
    print(f"  Base model : {args.model}")
    print(f"  Dataset    : {dataset_yaml}")
    print(f"  Epochs     : {args.epochs}  (patience={args.patience})")
    print(f"  Batch      : {args.batch}  imgsz={args.imgsz}")
    print(f"  max_det    : {args.max_det}")
    print(f"  Output     : models/yolo/{args.name}/")
    print(f"{'='*60}\n")

    t0 = time.time()
    best_pt = train_yolov8_seg(
        dataset_yaml=dataset_yaml,
        base_model=args.model,
        output_name=args.name,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        max_det=args.max_det,
    )
    elapsed = time.time() - t0

    print(f"\nTraining complete in {elapsed/60:.1f} min")
    print(f"Best checkpoint: {best_pt}")

    # Validate on the held-out val split
    if best_pt.exists():
        print("\nValidating best checkpoint on val split…")
        metrics = validate_yolov8_seg(best_pt, dataset_yaml, imgsz=args.imgsz,
                                      max_det=args.max_det)
        print(f"\n{'Metric':<25} {'Value':>8}")
        print("-" * 35)
        for k, v in metrics.items():
            print(f"  {k:<23} {v:>8.4f}")
        print()


if __name__ == "__main__":
    main()
