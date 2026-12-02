"""
Train Mask R-CNN (ResNet-50 + FPN) on the BarnacleCounter tiled dataset.

Replicates Huang et al. 2026 (doi:10.3390/ma19040691) adapted for two-species
barnacle segmentation on 1024×1024 tiles.

Mask loss note: torchvision Mask R-CNN computes BCE mask loss internally inside
RoIHeads.  Huang et al. add a Dice term on top; overriding the internal loss
cleanly requires subclassing RoIHeads and re-implementing forward(), which is
non-trivial.  This script therefore uses plain BCE (the torchvision default) and
says so clearly.  The dice_loss() helper below is kept for reference but is NOT
currently used in training.  To add Dice, subclass RoIHeads, override
mask_rcnn_loss(), sum BCE + dice_loss(), and pass the custom heads into
MaskRCNN().

Prerequisites:
    python scripts/yolo_to_coco.py   # convert to COCO JSON format

Usage:
    python scripts/train_maskrcnn.py [options]

Outputs:
    models/maskrcnn/best.pt   — best checkpoint by validation loss
    models/maskrcnn/last.pt   — most recent epoch checkpoint
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.utils.data
from PIL import Image
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms import functional as TF

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CLASS_NAMES = ["__background__", "white_barnacle", "dark_barnacle"]
NUM_CLASSES = 3  # background + 2 species

EPOCHS = 300
PATIENCE = 10
BATCH_SIZE = 1  # Dense tiles (~900 instance masks each) require batch=1 on MPS
CONF_THRESHOLD = 0.5
DEVICE_STR = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Dice loss helper (reference implementation; NOT hooked into training yet)
# ---------------------------------------------------------------------------

def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Binary Dice loss over (N, H, W) logit predictions vs binary targets.
    Kept for reference.  To use this in training, subclass RoIHeads and
    override mask_rcnn_loss() to call both BCE and this function.
    """
    pred = pred.sigmoid()
    inter = (pred * target).sum(dim=(1, 2))
    union = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    return (1.0 - (2.0 * inter + eps) / (union + eps)).mean()


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(num_classes: int = NUM_CLASSES) -> torch.nn.Module:
    """Build Mask R-CNN with small-object anchor sizes for barnacles.

    Detection-limit overrides (torchvision defaults are far too low for dense
    tiles with up to ~700 barnacles per 1024×1024 image):
      - box_detections_per_img : 100  → 1000
      - rpn_{pre,post}_nms_top_n_{train,test} : 2000/1000 → 3000
      - box_batch_size_per_image : 512 → 1024
    """
    model = maskrcnn_resnet50_fpn_v2(
        weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
        box_detections_per_img=1000,
        rpn_pre_nms_top_n_train=3000,
        rpn_pre_nms_top_n_test=3000,
        rpn_post_nms_top_n_train=3000,
        rpn_post_nms_top_n_test=3000,
        box_batch_size_per_image=1024,
    )

    # Adjust anchor generator for small barnacles (~20–80 px at 1024px tile)
    from torchvision.models.detection.rpn import AnchorGenerator
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    model.rpn.anchor_generator = anchor_generator

    # Replace box prediction head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Replace mask prediction head
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask, 256, num_classes
    )

    return model


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def _rasterise_polygon(polygon_xy: list, height: int, width: int) -> np.ndarray:
    """Fill a polygon (flat [x,y,x,y,...]) into a binary mask (H, W)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(polygon_xy, dtype=np.float32).reshape(-1, 2).astype(np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 1)
    return mask


def _copy_paste_augment(
    image: np.ndarray,
    masks: list,
    boxes: list,
    labels: list,
    n_paste: int = 5,
    max_area_px: int = 10000,
) -> tuple:
    """
    Copy small instances and paste copies at random non-overlapping locations.
    image: HWC uint8 numpy array
    masks/boxes/labels: parallel lists (numpy mask H×W, [x1,y1,x2,y2], int)
    Returns updated copies of all four.
    """
    H, W = image.shape[:2]
    small_idx = [
        i for i, b in enumerate(boxes)
        if (b[2] - b[0]) * (b[3] - b[1]) < max_area_px
    ]
    if not small_idx or n_paste == 0:
        return image, masks, boxes, labels

    image = image.copy()
    masks = [m.copy() for m in masks]
    boxes = list(boxes)
    labels = list(labels)

    rng = np.random.default_rng()
    for _ in range(n_paste):
        src = rng.choice(small_idx)
        src_mask = masks[src]
        src_box = boxes[src]
        bw = int(src_box[2] - src_box[0])
        bh = int(src_box[3] - src_box[1])
        if bw <= 0 or bh <= 0:
            continue
        # Random paste position
        px = rng.integers(0, max(1, W - bw))
        py = rng.integers(0, max(1, H - bh))
        # Crop source region from image
        cx1, cy1, cx2, cy2 = int(src_box[0]), int(src_box[1]), int(src_box[2]), int(src_box[3])
        patch = image[cy1:cy2, cx1:cx2]
        patch_mask = src_mask[cy1:cy2, cx1:cx2]
        # Paste into image where mask is active
        dest_region = image[py:py+bh, px:px+bw]
        if dest_region.shape[:2] != patch.shape[:2]:
            continue
        pm = patch_mask.astype(bool)
        dest_region[pm] = patch[pm]
        # New mask
        new_mask = np.zeros((H, W), dtype=np.uint8)
        nm = new_mask[py:py+bh, px:px+bw]
        if nm.shape[:2] == pm.shape[:2]:
            nm[pm] = 1
        new_box = [float(px), float(py), float(px + bw), float(py + bh)]
        masks.append(new_mask)
        boxes.append(new_box)
        labels.append(labels[src])

    return image, masks, boxes, labels


class BarnacleCocoDataset(torch.utils.data.Dataset):
    """
    Load barnacle tiles and COCO-format instance segmentation annotations.
    Returns (image_tensor, target_dict) pairs ready for torchvision Mask R-CNN.
    """

    def __init__(
        self,
        coco_json: Path,
        images_dir: Path,
        augment: bool = False,
        limit: int = 0,
    ):
        with open(coco_json) as f:
            coco = json.load(f)

        self.images_dir = Path(images_dir)
        self.augment = augment

        # Index annotations by image_id
        self._ann_by_image: dict[int, list] = {}
        for ann in coco["annotations"]:
            self._ann_by_image.setdefault(ann["image_id"], []).append(ann)

        images = coco["images"]  # list of {id, file_name, width, height}
        if limit and limit > 0:
            images = images[:limit]
        self._images = images

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int):
        img_info = self._images[idx]
        img_id = img_info["id"]
        H = img_info.get("height", 1024)
        W = img_info.get("width", 1024)

        # Load image
        img_path = Path(img_info["file_name"])
        if not img_path.is_absolute():
            img_path = self.images_dir / img_path
        image_np = np.array(Image.open(img_path).convert("RGB"))

        anns = self._ann_by_image.get(img_id, [])

        masks_np = []
        boxes = []
        labels = []

        for ann in anns:
            cat = ann["category_id"]  # 1 or 2
            seg = ann["segmentation"]
            if not seg:
                continue
            poly = seg[0]  # flat [x,y,x,y,...]
            mask = _rasterise_polygon(poly, H, W)
            if mask.sum() < 10:  # skip degenerate masks
                continue
            # Bounding box from mask
            ys, xs = np.where(mask)
            if len(xs) == 0:
                continue
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            masks_np.append(mask)
            boxes.append([x1, y1, x2, y2])
            labels.append(cat)

        # Augmentation
        if self.augment and masks_np:
            # Copy-paste small barnacles
            image_np, masks_np, boxes, labels = _copy_paste_augment(
                image_np, masks_np, boxes, labels, n_paste=5
            )
            # Geometric flips (consistent across image + all masks)
            if np.random.rand() < 0.5:  # horizontal flip
                image_np = np.fliplr(image_np).copy()
                masks_np = [np.fliplr(m).copy() for m in masks_np]
                boxes = [[W - b[2], b[1], W - b[0], b[3]] for b in boxes]
            if np.random.rand() < 0.5:  # vertical flip
                image_np = np.flipud(image_np).copy()
                masks_np = [np.flipud(m).copy() for m in masks_np]
                boxes = [[b[0], H - b[3], b[2], H - b[1]] for b in boxes]
            # Color jitter (image only)
            img_pil = Image.fromarray(image_np)
            img_pil = TF.adjust_brightness(img_pil, 0.7 + np.random.rand() * 0.6)
            img_pil = TF.adjust_contrast(img_pil, 0.7 + np.random.rand() * 0.6)
            img_pil = TF.adjust_saturation(img_pil, 0.7 + np.random.rand() * 0.6)
            image_np = np.array(img_pil)

        # Convert to tensors
        image_tensor = TF.to_tensor(Image.fromarray(image_np))

        if masks_np:
            masks_t = torch.as_tensor(np.stack(masks_np), dtype=torch.bool)
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            area_t = (masks_t.sum(dim=(1, 2))).float()
            iscrowd_t = torch.zeros(len(labels), dtype=torch.int64)
        else:
            masks_t = torch.zeros((0, H, W), dtype=torch.bool)
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros(0, dtype=torch.int64)
            area_t = torch.zeros(0, dtype=torch.float32)
            iscrowd_t = torch.zeros(0, dtype=torch.int64)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,
            "area": area_t,
            "iscrowd": iscrowd_t,
            "image_id": torch.tensor(img_id),
        }
        return image_tensor, target


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def collate_fn(batch):
    return tuple(zip(*batch))


def _compute_val_loss(model, loader, device) -> float:
    """
    Run one pass over the val set in train mode to get losses
    (torchvision Mask R-CNN only returns losses in train mode).
    """
    model.train()
    total = 0.0
    n = 0
    with torch.no_grad():
        for images, targets in loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            # Skip images with no annotations
            if all(len(t["labels"]) == 0 for t in targets):
                continue
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            total += loss.item()
            n += 1
    return total / max(n, 1)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(args):
    import os
    # MPS stability: allow CPU fallback for unsupported ops; disable memory cap
    # so the driver can reclaim all GPU RAM.  Set before model is built.
    if str(args.device) == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

    device = torch.device(args.device)
    print(f"\n{'='*60}")
    print(f"BarnacleCounter — Mask R-CNN Training (Huang et al. 2026)")
    print(f"{'='*60}")
    print(f"  Device      : {device}")
    print(f"  Train JSON  : {args.train_json}")
    print(f"  Val JSON    : {args.val_json}")
    print(f"  Output dir  : {args.output_dir}")
    print(f"  Epochs      : {args.epochs}  patience={args.patience}")
    print(f"  Batch size  : {args.batch_size}")
    print(f"{'='*60}\n")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Datasets
    train_ds = BarnacleCocoDataset(
        coco_json=Path(args.train_json),
        images_dir=Path(args.images_dir),
        augment=True,
        limit=args.limit,
    )
    val_ds = BarnacleCocoDataset(
        coco_json=Path(args.val_json),
        images_dir=Path(args.images_dir),
        augment=False,
        limit=args.limit // 2 if args.limit else 0,
    )
    print(f"Train tiles: {len(train_ds)}  |  Val tiles: {len(val_ds)}")

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # MPS requires num_workers=0
        collate_fn=collate_fn,
        pin_memory=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=False,
    )

    # Model
    model = build_model(NUM_CLASSES)
    model.to(device)

    start_epoch = 0
    best_val_loss = math.inf
    patience_count = 0

    # Optimizer — branch-specific LRs matching Huang et al.
    mask_params = [p for n, p in model.named_parameters() if "mask" in n and p.requires_grad]
    other_params = [p for n, p in model.named_parameters() if "mask" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": mask_params, "lr": 2e-4},
            {"params": other_params, "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # Resume from checkpoint
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", math.inf)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    # Training
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        epoch_losses: dict[str, float] = {}
        n_batches = 0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Skip batches with no annotations (empty tiles)
            if all(len(t["labels"]) == 0 for t in targets):
                continue

            loss_dict = model(images, targets)
            # loss_mask is plain BCE from torchvision's RoIHeads.
            # Dice is NOT added here (see module docstring for rationale).
            total_loss = sum(loss_dict.values())

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            # Accumulate for logging
            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v.item()
            epoch_losses["total"] = epoch_losses.get("total", 0.0) + total_loss.item()
            n_batches += 1

        scheduler.step()

        if n_batches == 0:
            print(f"Epoch {epoch+1}/{args.epochs}: no training batches (all empty) — skipping")
            continue

        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        lr_now = scheduler.get_last_lr()[0]

        # ── Validate ───────────────────────────────────────────────────────
        val_loss = _compute_val_loss(model, val_loader, device)

        # ── Logging ────────────────────────────────────────────────────────
        elapsed = (time.time() - t_start) / 60
        loss_str = "  ".join(
            f"{k}={v:.4f}"
            for k, v in avg.items()
            if k != "total"
        )
        print(
            f"Ep {epoch+1:3d}/{args.epochs} | "
            f"train={avg.get('total',0):.4f} ({loss_str}) | "
            f"val={val_loss:.4f} | "
            f"lr={lr_now:.2e} | "
            f"{elapsed:.1f}min"
        )

        # ── Checkpoint ─────────────────────────────────────────────────────
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "val_loss": val_loss,
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
        }
        torch.save(ckpt, output_dir / "last.pt")
        # Per-epoch checkpoint: overwrite epoch_prev.pt and write epoch_curr.pt
        # so the last two epochs are always on disk and training can be resumed.
        prev_ckpt = output_dir / f"epoch_{epoch - 1:03d}.pt"
        if prev_ckpt.exists():
            prev_ckpt.unlink()
        torch.save(ckpt, output_dir / f"epoch_{epoch:03d}.pt")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt["best_val_loss"] = best_val_loss
            torch.save(ckpt, output_dir / "best.pt")
            print(f"  ✓ New best val loss: {best_val_loss:.4f} → saved best.pt")
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= args.patience:
                print(f"\nEarly stopping at epoch {epoch+1} (patience={args.patience})")
                break

    total_time = (time.time() - t_start) / 60
    print(f"\nTraining complete in {total_time:.1f} min")
    print(f"Best val loss : {best_val_loss:.4f}")
    print(f"Best checkpoint: {output_dir / 'best.pt'}")
    print(f"\nNext step: python scripts/eval_maskrcnn.py --checkpoint {output_dir / 'best.pt'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train Mask R-CNN for barnacle instance segmentation"
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS,
        help=f"Maximum training epochs (default: {EPOCHS})"
    )
    parser.add_argument(
        "--patience", type=int, default=PATIENCE,
        help=f"Early-stopping patience in epochs (default: {PATIENCE})"
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"Batch size (default: {BATCH_SIZE}; reduce to 1 if OOM)"
    )
    parser.add_argument(
        "--train-json",
        default=str(ROOT / "data" / "maskrcnn_coco" / "train.json"),
        help="Path to COCO-format training JSON"
    )
    parser.add_argument(
        "--val-json",
        default=str(ROOT / "data" / "maskrcnn_coco" / "val.json"),
        help="Path to COCO-format validation JSON"
    )
    parser.add_argument(
        "--images-dir",
        default=str(ROOT / "data" / "yolo_tiles" / "images" / "train"),
        help="Fallback image directory when file_name in COCO JSON is relative. "
             "yolo_to_coco.py stores absolute paths so this is not normally needed."
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to checkpoint .pt to resume training from"
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "models" / "maskrcnn"),
        help="Directory to save checkpoints (default: models/maskrcnn/)"
    )
    parser.add_argument(
        "--device",
        default=DEVICE_STR,
        help=f"Device: mps | cpu | cuda (auto-detected: {DEVICE_STR})"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit training to first N tiles (0 = no limit; val is limited to N//2). "
             "Use for smoke tests, e.g. --limit 8."
    )
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
