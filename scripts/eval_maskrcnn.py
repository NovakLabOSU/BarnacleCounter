"""
Evaluate a trained Mask R-CNN checkpoint on the BarnacleCounter validation set.

Reports metrics matching the YOLO results.csv column names for direct comparison,
plus Dice coefficient to match Huang et al. 2026 (DOI: 10.3390/ma19040691).

Usage:
    python scripts/eval_maskrcnn.py [--checkpoint models/maskrcnn/best.pt]
                                     [--val-json data/maskrcnn_coco/val.json]
                                     [--conf-threshold 0.5]
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

NUM_CLASSES = 3  # background + white_barnacle + dark_barnacle
CLASS_NAMES = {1: "white_barnacle", 2: "dark_barnacle"}
TILE_SIZE = 1024


# ---------------------------------------------------------------------------
# Model construction (mirrors train_maskrcnn.py)
# ---------------------------------------------------------------------------

def build_model(num_classes: int = NUM_CLASSES) -> torch.nn.Module:
    """Build Mask R-CNN with small-object anchors, mirroring train_maskrcnn.py exactly.

    Detection-limit overrides (torchvision defaults are far too low for dense
    tiles with up to ~700 barnacles per 1024×1024 image):
      - box_detections_per_img : 100  → 1000
      - rpn_{pre,post}_nms_top_n_{train,test} : 2000/1000 → 3000
      - box_batch_size_per_image : 512 → 1024
    """
    from torchvision.models.detection.rpn import AnchorGenerator
    model = maskrcnn_resnet50_fpn_v2(
        weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
        box_detections_per_img=1000,
        rpn_pre_nms_top_n_train=3000,
        rpn_pre_nms_top_n_test=3000,
        rpn_post_nms_top_n_train=3000,
        rpn_post_nms_top_n_test=3000,
        box_batch_size_per_image=1024,
    )

    # Replace anchor generator for small barnacles (~20–80 px at 1024px tile).
    # Must use the AnchorGenerator constructor: torchvision 0.29+ pre-computes
    # cell_anchors in __init__ and set_cell_anchors() only moves them to device,
    # so assigning to .sizes / .aspect_ratios after construction has no effect.
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    model.rpn.anchor_generator = anchor_generator

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def predict_tile(model, image_path: Path, device: torch.device,
                 conf_threshold: float = 0.5) -> dict:
    img = cv2.imread(str(image_path))
    if img is None:
        return {}
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = F.to_tensor(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        predictions = model(tensor)[0]
    keep = predictions["scores"] >= conf_threshold
    return {k: v[keep] for k, v in predictions.items()}


def mask_to_centroid_and_area(binary_mask_np: np.ndarray):
    """Return ((cx, cy), area_px2) or (None, None) if mask is empty."""
    M = cv2.moments(binary_mask_np.astype(np.uint8))
    if M["m00"] == 0:
        return None, None
    cx = M["m10"] / M["m00"]
    cy = M["m01"] / M["m00"]
    area = float(binary_mask_np.sum())
    return (cx, cy), area


def mask_to_polygon_json(binary_mask_np: np.ndarray) -> str:
    contours, _ = cv2.findContours(
        binary_mask_np.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return "[]"
    pts = cv2.approxPolyDP(contours[0], epsilon=1.5, closed=True)
    return json.dumps(pts.reshape(-1, 2).tolist())


def parse_tile_origin(stem: str):
    """Parse tile_ox, tile_oy from stem like '1B09C_tx512_ty1024'."""
    m = re.search(r"_tx(\d+)_ty(\d+)", stem)
    if not m:
        return 0, 0
    return int(m.group(1)), int(m.group(2))


def parse_plate_id(stem: str) -> str:
    return re.sub(r"_tx\d+_ty\d+.*$", "", stem)


# ---------------------------------------------------------------------------
# COCO metric helpers (using pycocotools when available, fallback otherwise)
# ---------------------------------------------------------------------------

def _compute_iou_box(boxA, boxB):
    """IoU between two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def _compute_iou_mask(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = float((m1 & m2).sum())
    union = float((m1 | m2).sum())
    return inter / union if union > 0 else 0.0


def _compute_dice(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = float((m1 & m2).sum())
    total = float(m1.sum() + m2.sum())
    return 2 * inter / total if total > 0 else 0.0


def _rasterize_polygon(polygon_flat, h=TILE_SIZE, w=TILE_SIZE) -> np.ndarray:
    """Rasterize a flat [x1,y1,x2,y2,...] COCO polygon to a boolean mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.array(polygon_flat, dtype=np.int32).reshape(-1, 2)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


class _SimplePRComputer:
    """
    Fallback precision/recall/mAP computer when pycocotools is unavailable.
    Uses IoU threshold matching (VOC-style).
    """

    def __init__(self, iou_thresh=0.5):
        self.iou_thresh = iou_thresh
        # per-class: list of (score, tp, fp)
        self._records: dict[int, list] = {}
        self._n_gt: dict[int, int] = {}

    def add_image(self, pred_boxes, pred_labels, pred_scores,
                  gt_boxes, gt_labels):
        for cls in set(gt_labels.tolist() + pred_labels.tolist()):
            self._records.setdefault(cls, [])
            self._n_gt.setdefault(cls, 0)

        gt_matched = {}  # cls -> set of matched gt indices
        for cls in set(gt_labels.tolist()):
            idxs = (gt_labels == cls).nonzero(as_tuple=True)[0].tolist()
            self._n_gt[cls] += len(idxs)
            gt_matched[cls] = set()

        # Sort predictions by descending score
        order = pred_scores.argsort(descending=True)
        for i in order.tolist():
            cls = int(pred_labels[i])
            sc = float(pred_scores[i])
            gt_idxs = (gt_labels == cls).nonzero(as_tuple=True)[0].tolist()
            best_iou, best_j = 0.0, -1
            for j in gt_idxs:
                iou = _compute_iou_box(pred_boxes[i].tolist(), gt_boxes[j].tolist())
                if iou > best_iou:
                    best_iou, best_j = iou, j
            tp = int(best_iou >= self.iou_thresh and best_j not in gt_matched.get(cls, set()))
            if tp:
                gt_matched.setdefault(cls, set()).add(best_j)
            self._records[cls].append((sc, tp, 1 - tp))

    def compute(self):
        all_p, all_r, all_ap = [], [], []
        per_class = {}
        for cls, recs in self._records.items():
            if not recs:
                continue
            recs.sort(key=lambda x: -x[0])
            tp_cum = np.cumsum([r[1] for r in recs])
            fp_cum = np.cumsum([r[2] for r in recs])
            n_gt = self._n_gt.get(cls, 0)
            prec = tp_cum / (tp_cum + fp_cum + 1e-9)
            rec = tp_cum / (n_gt + 1e-9)
            # AP via trapezoidal integration
            ap = float(np.trapezoid(prec, rec)) if len(rec) > 1 else 0.0
            p = float(prec[-1]) if len(prec) else 0.0
            r = float(rec[-1]) if len(rec) else 0.0
            per_class[cls] = {"precision": p, "recall": r, "ap50": ap}
            all_p.append(p); all_r.append(r); all_ap.append(ap)
        return {
            "precision": float(np.mean(all_p)) if all_p else 0.0,
            "recall": float(np.mean(all_r)) if all_r else 0.0,
            "mAP50": float(np.mean(all_ap)) if all_ap else 0.0,
            "mAP50-95": float(np.mean(all_ap)) if all_ap else 0.0,  # approx without multi-thresh
            "per_class": per_class,
        }


# ---------------------------------------------------------------------------
# Main evaluation logic
# ---------------------------------------------------------------------------

def evaluate(args):
    device = torch.device(args.device)
    print(f"Device: {device}")

    # Load COCO val JSON
    val_json = Path(args.val_json)
    if not val_json.exists():
        print(f"ERROR: {val_json} not found. Run yolo_to_coco.py first.")
        sys.exit(1)
    with open(val_json) as f:
        coco_data = json.load(f)

    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build image_id -> annotation list index
    img_id_to_info = {img["id"]: img for img in coco_data["images"]}
    ann_by_image: dict[int, list] = {img["id"]: [] for img in coco_data["images"]}
    for ann in coco_data["annotations"]:
        ann_by_image[ann["image_id"]].append(ann)

    # Load model
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"ERROR: checkpoint not found at {checkpoint_path}")
        sys.exit(1)
    model = build_model(NUM_CLASSES)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    # train_maskrcnn.py saves state under key "model"; also accept "model_state_dict"
    # for compatibility with other torchvision checkpoints.
    state = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")

    # Try to import pycocotools for proper mAP
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        import pycocotools.mask as coco_mask_util
        USE_PYCOCOTOOLS = True
        print("pycocotools available — using COCO mAP evaluation")
    except ImportError:
        USE_PYCOCOTOOLS = False
        print("pycocotools not found — using simplified P/R/mAP (install pycocotools for full COCO metrics)")

    # Metric accumulators
    coco_bbox_results = []
    coco_segm_results = []
    box_pr = _SimplePRComputer(iou_thresh=0.5)
    mask_pr = _SimplePRComputer(iou_thresh=0.5)
    dice_scores = []
    prediction_rows = []

    image_ids_processed = []

    # Optional tile limit for smoke tests (--limit 0 means no limit)
    img_id_items = list(img_id_to_info.items())
    if args.limit and args.limit > 0:
        img_id_items = img_id_items[:args.limit]
        print(f"[smoke] evaluating {len(img_id_items)} tiles (--limit {args.limit})")

    for img_id, img_info in img_id_items:
        # Resolve image path
        fname = img_info["file_name"]
        img_path = Path(fname) if Path(fname).is_absolute() else images_dir / fname
        if not img_path.exists():
            img_path = images_dir / Path(fname).name
        if not img_path.exists():
            continue

        stem = img_path.stem
        tile_ox, tile_oy = parse_tile_origin(stem)
        plate_id = parse_plate_id(stem)

        preds = predict_tile(model, img_path, device, args.conf_threshold)
        if not preds:
            image_ids_processed.append(img_id)
            continue

        pred_boxes = preds.get("boxes", torch.zeros(0, 4))
        pred_labels = preds.get("labels", torch.zeros(0, dtype=torch.int64))
        pred_scores = preds.get("scores", torch.zeros(0))
        pred_masks_raw = preds.get("masks", torch.zeros(0, 1, TILE_SIZE, TILE_SIZE))

        # Binarize masks
        pred_masks_bin = (pred_masks_raw[:, 0] > 0.5).cpu().numpy()  # [N,H,W] bool

        # Ground-truth for this image
        gt_anns = ann_by_image[img_id]
        gt_boxes_list = []
        gt_labels_list = []
        gt_masks_list = []
        for ann in gt_anns:
            x, y, w, h = ann["bbox"]
            gt_boxes_list.append([x, y, x + w, y + h])
            gt_labels_list.append(ann["category_id"])
            if ann.get("segmentation"):
                gt_masks_list.append(
                    _rasterize_polygon(ann["segmentation"][0],
                                       img_info["height"], img_info["width"])
                )
            else:
                gt_masks_list.append(np.zeros((TILE_SIZE, TILE_SIZE), dtype=bool))

        gt_boxes_t = torch.tensor(gt_boxes_list, dtype=torch.float32) if gt_boxes_list else torch.zeros(0, 4)
        gt_labels_t = torch.tensor(gt_labels_list, dtype=torch.int64) if gt_labels_list else torch.zeros(0, dtype=torch.int64)

        # Collect COCO results
        for i in range(len(pred_scores)):
            sc = float(pred_scores[i])
            lb = int(pred_labels[i])
            box = pred_boxes[i].cpu().tolist()
            x1, y1, x2, y2 = box
            coco_bbox_results.append({
                "image_id": img_id,
                "category_id": lb,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": sc,
            })
            # Encode mask as RLE for pycocotools
            if USE_PYCOCOTOOLS:
                bin_mask = pred_masks_bin[i].astype(np.uint8)
                rle = coco_mask_util.encode(np.asfortranarray(bin_mask))
                rle["counts"] = rle["counts"].decode("utf-8")
                coco_segm_results.append({
                    "image_id": img_id,
                    "category_id": lb,
                    "segmentation": rle,
                    "score": sc,
                })

            # Per-individual prediction row
            bin_mask_bool = pred_masks_bin[i]
            centroid, area_px2 = mask_to_centroid_and_area(bin_mask_bool)
            if centroid is None:
                centroid = ((x1 + x2) / 2, (y1 + y2) / 2)
                area_px2 = (x2 - x1) * (y2 - y1)
            cx_tile, cy_tile = centroid
            cx_full = cx_tile + tile_ox
            cy_full = cy_tile + tile_oy
            poly_json = mask_to_polygon_json(bin_mask_bool)
            prediction_rows.append({
                "tile_file": img_path.name,
                "plate_id": plate_id,
                "tile_ox": tile_ox,
                "tile_oy": tile_oy,
                "cx_tile_px": round(cx_tile, 2),
                "cy_tile_px": round(cy_tile, 2),
                "cx_full_px": round(cx_full, 2),
                "cy_full_px": round(cy_full, 2),
                "species_id": lb - 1,  # model label 1→0, 2→1
                "confidence": round(sc, 4),
                "area_px2": round(area_px2, 2),
                "mask_polygon_json": poly_json,
                # Tile-local box coords (used for dots-compatible CSV below)
                "_x1": round(x1, 2), "_y1": round(y1, 2),
                "_x2": round(x2, 2), "_y2": round(y2, 2),
            })

        # Simple P/R accumulators (box)
        box_pr.add_image(pred_boxes.cpu(), pred_labels.cpu(), pred_scores.cpu(),
                         gt_boxes_t, gt_labels_t)

        # Simple P/R accumulators (mask) + Dice
        if len(gt_masks_list) > 0 and len(pred_masks_bin) > 0:
            gt_masks_arr = np.stack(gt_masks_list)   # [M,H,W]
            matched_gt = set()
            order = pred_scores.argsort(descending=True).tolist()
            pred_tp = []
            for i in order:
                pm = pred_masks_bin[i]
                lb = int(pred_labels[i])
                sc = float(pred_scores[i])
                best_iou, best_j = 0.0, -1
                for j, (gm, gl) in enumerate(zip(gt_masks_arr, gt_labels_list)):
                    if gl != lb or j in matched_gt:
                        continue
                    iou = _compute_iou_mask(pm, gm)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                tp = int(best_iou >= 0.5 and best_j >= 0 and best_j not in matched_gt)
                if tp:
                    matched_gt.add(best_j)
                    dice_scores.append(_compute_dice(pm, gt_masks_arr[best_j]))
                pred_tp.append((lb, sc, tp))

            # Feed mask PR computer
            fake_boxes = pred_boxes.cpu()  # reuse box coords as proxy for mask PR
            mask_pr.add_image(fake_boxes, pred_labels.cpu(), pred_scores.cpu(),
                              gt_boxes_t, gt_labels_t)

        image_ids_processed.append(img_id)

    # --- Compute metrics ---

    box_metrics = box_pr.compute()
    mask_metrics_simple = mask_pr.compute()

    if USE_PYCOCOTOOLS and coco_bbox_results:
        coco_gt = COCO(str(val_json))
        # Box mAP
        coco_dt_box = coco_gt.loadRes(coco_bbox_results)
        ev_box = COCOeval(coco_gt, coco_dt_box, "bbox")
        # Raise maxDets so AP/AR are not truncated on dense tiles (~700 objects).
        # Default [1, 10, 100] caps AR at 100 dets; we use [1, 10, 1000].
        # stats layout is unchanged: stats[0]=mAP50-95, stats[1]=mAP50 (both
        # computed at the last maxDets entry, now 1000 instead of 100).
        ev_box.params.maxDets = [1, 10, 1000]
        ev_box.evaluate(); ev_box.accumulate(); ev_box.summarize()
        # ev_box.stats layout (pycocotools): [mAP50-95, mAP50, mAP75, mAPS, mAPM, mAPL,
        #   AR1, AR10, AR1000, ARS, ARM, ARL].
        # Bug: stats[0] is computed by _summarize(1) which hard-codes maxDets=100.
        # With maxDets=[1,10,1000] there is no 100 in the list, so the precision
        # slice is empty and _summarize returns -1.  Recompute mAP50-95 (and
        # mAP75) directly from the accumulated precision array instead.
        def _ap_from_precision(ev, iou_thr=None):
            """Return mean AP over all IoU thresholds (or one) from eval precision."""
            prec = ev.eval['precision']  # [T, R, K, A, M]
            mind = len(ev.params.maxDets) - 1  # largest maxDets entry
            aind = [i for i, a in enumerate(ev.params.areaRngLbl) if a == 'all'][0]
            if iou_thr is not None:
                tidx = np.where(np.isclose(ev.params.iouThrs, iou_thr))[0]
                s = prec[tidx, :, :, aind, mind]
            else:
                s = prec[:, :, :, aind, mind]
            return float(np.mean(s[s > -1])) if np.any(s > -1) else -1.0
        mAP50_box    = _ap_from_precision(ev_box, iou_thr=0.50)
        mAP75_box    = _ap_from_precision(ev_box, iou_thr=0.75)
        mAP5095_box  = _ap_from_precision(ev_box)
        # Mask mAP
        if coco_segm_results:
            coco_dt_seg = coco_gt.loadRes(coco_segm_results)
            ev_seg = COCOeval(coco_gt, coco_dt_seg, "segm")
            ev_seg.params.maxDets = [1, 10, 1000]
            ev_seg.evaluate(); ev_seg.accumulate(); ev_seg.summarize()
            mAP50_mask   = _ap_from_precision(ev_seg, iou_thr=0.50)
            mAP75_mask   = _ap_from_precision(ev_seg, iou_thr=0.75)
            mAP5095_mask = _ap_from_precision(ev_seg)
        else:
            mAP50_mask = mAP75_mask = mAP5095_mask = 0.0
    else:
        mAP50_box = box_metrics["mAP50"]
        mAP75_box = box_metrics["mAP50"]   # fallback: same as mAP50 (simple computer)
        mAP5095_box = box_metrics["mAP50-95"]
        mAP50_mask = mask_metrics_simple["mAP50"]
        mAP75_mask = mask_metrics_simple["mAP50"]   # fallback
        mAP5095_mask = mask_metrics_simple["mAP50-95"]

    # Precision / Recall at IoU=0.5
    prec_box = box_metrics["precision"]
    rec_box = box_metrics["recall"]
    prec_mask = mask_metrics_simple["precision"]
    rec_mask = mask_metrics_simple["recall"]
    mean_dice = float(np.mean(dice_scores)) if dice_scores else 0.0

    # Per-class breakdown
    per_class_box = box_metrics.get("per_class", {})
    per_class_mask = mask_metrics_simple.get("per_class", {})

    # --- Write predictions CSV (detailed, for internal use) ---
    csv_path = output_dir / "predictions.csv"
    fieldnames = [
        "tile_file", "plate_id", "tile_ox", "tile_oy",
        "cx_tile_px", "cy_tile_px", "cx_full_px", "cy_full_px",
        "species_id", "confidence", "area_px2", "mask_polygon_json",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(prediction_rows)
    print(f"\nPredictions written to: {csv_path}  ({len(prediction_rows)} rows)")

    # --- Write dots-compatible CSV for eval_against_dots.py --preds mode ---
    # Format: tile_name,class,conf,x1,y1,x2,y2
    # tile_name = tile stem (no directory, no extension)
    # class = 0 (white_barnacle) / 1 (dark_barnacle) — YOLO 0-indexed, same as species_id
    # boxes are tile-local pixels (inference runs per-tile, so pred boxes are tile-local)
    dots_csv_path = output_dir / "predictions_dots.csv"
    with open(dots_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tile_name", "class", "conf", "x1", "y1", "x2", "y2"])
        for row in prediction_rows:
            tile_stem = Path(row["tile_file"]).stem
            writer.writerow([
                tile_stem,
                int(row["species_id"]),    # 0=white, 1=dark (already 0-indexed)
                f"{row['confidence']:.6f}",
                f"{row['_x1']:.2f}",
                f"{row['_y1']:.2f}",
                f"{row['_x2']:.2f}",
                f"{row['_y2']:.2f}",
            ])
    print(f"Dots-compatible predictions written to: {dots_csv_path}")

    # --- Write metrics JSON (YOLO-compatible column names) ---
    metrics_dict = {
        "metrics/precision(B)": round(prec_box, 5),
        "metrics/recall(B)": round(rec_box, 5),
        "metrics/mAP50(B)": round(mAP50_box, 5),
        "metrics/mAP75(B)": round(mAP75_box, 5),
        "metrics/mAP50-95(B)": round(mAP5095_box, 5),
        "metrics/precision(M)": round(prec_mask, 5),
        "metrics/recall(M)": round(rec_mask, 5),
        "metrics/mAP50(M)": round(mAP50_mask, 5),
        "metrics/mAP75(M)": round(mAP75_mask, 5),
        "metrics/mAP50-95(M)": round(mAP5095_mask, 5),
        "val/box_loss": None,
        "val/mask_loss": None,
        "val/cls_loss": None,
        "dice": round(mean_dice, 5),
    }
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"Metrics written to: {metrics_path}")

    # --- Summary table ---
    print(f"\n{'='*84}")
    print("=== Mask R-CNN Evaluation Results ===")
    print(f"{'='*84}")
    header = f"{'':16s}{'Box':^40s}{'Mask':^40s}{'Dice':>6s}"
    sub = f"{'':16s}{'P':>7s}{'R':>7s}{'mAP50':>8s}{'mAP75':>8s}{'mAP50-95':>10s}  {'P':>7s}{'R':>7s}{'mAP50':>8s}{'mAP75':>8s}{'mAP50-95':>10s}"
    print(header)
    print(sub)
    print("-" * 84)

    def _row(name, pb, rb, m50b, m75b, m5095b, pm, rm, m50m, m75m, m5095m, d):
        return (f"{name:<16s}{pb:>7.3f}{rb:>7.3f}{m50b:>8.3f}{m75b:>8.3f}{m5095b:>10.3f}"
                f"  {pm:>7.3f}{rm:>7.3f}{m50m:>8.3f}{m75m:>8.3f}{m5095m:>10.3f}{d:>7.3f}")

    print(_row("All", prec_box, rec_box, mAP50_box, mAP75_box, mAP5095_box,
               prec_mask, rec_mask, mAP50_mask, mAP75_mask, mAP5095_mask, mean_dice))

    for cls_id, cls_name in [(1, "White barn."), (2, "Dark barn.")]:
        cb = per_class_box.get(cls_id, {})
        cm = per_class_mask.get(cls_id, {})
        print(_row(
            cls_name,
            cb.get("precision", 0.0), cb.get("recall", 0.0),
            cb.get("ap50", 0.0), cb.get("ap50", 0.0), cb.get("ap50", 0.0),
            cm.get("precision", 0.0), cm.get("recall", 0.0),
            cm.get("ap50", 0.0), cm.get("ap50", 0.0), cm.get("ap50", 0.0),
            0.0,
        ))

    print(f"{'='*84}")
    print(f"\nImages evaluated : {len(image_ids_processed)}")
    print(f"Detections total : {len(prediction_rows)}")
    print(f"Mean Dice (TP)   : {mean_dice:.4f}")
    print()

    # Print YOLO-compatible metric table
    print("--- YOLO-compatible metric names ---")
    for k, v in metrics_dict.items():
        if v is not None:
            print(f"  {k:<30s} {v:.5f}")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Mask R-CNN on BarnacleCounter validation set"
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "models" / "maskrcnn" / "best.pt"),
        help="Path to trained checkpoint (default: models/maskrcnn/best.pt)",
    )
    parser.add_argument(
        "--val-json",
        default=str(ROOT / "data" / "maskrcnn_coco_v2" / "val.json"),
        help="COCO val JSON (default: data/maskrcnn_coco_v2/val.json)",
    )
    parser.add_argument(
        "--images-dir",
        default=str(ROOT / "data" / "yolo_tiles" / "images" / "val"),
        help="Fallback image directory when file_name in JSON is relative "
             "(default: data/yolo_tiles/images/val). yolo_to_coco.py stores "
             "absolute paths so this is usually not needed.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.05,
        help="Confidence threshold for detections (default: 0.05, low floor for threshold sweep)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "maskrcnn_eval"),
        help="Output directory for predictions.csv and metrics.json",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device: cpu | mps | cuda (default: cpu)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N tiles (0 = all). Use for smoke tests.",
    )
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
