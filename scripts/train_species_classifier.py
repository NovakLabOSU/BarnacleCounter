"""
train_species_classifier.py

Trains a standalone CNN species classifier (white vs dark barnacle) from
human dot annotations, then evaluates it on validation crops and end-to-end
against interim detector predictions.

Design notes
------------
Crops are pre-resized to MODEL_INPUT at load time so the DataLoader
only needs fast array augmentations (flip, 90° rotation, mild jitter).
Augmentation is applied per-sample in __getitem__ using fast numpy/PIL ops.
num_workers=2 so transform time is overlapped with model compute.
OMP_NUM_THREADS is set to 4 so total cores ≤ 6 (2 workers + 4 OMP = 6).

Outputs
-------
  models/species_classifier/best_{crop_size}.pth   -- best checkpoint
  data/species_classifier_diagnostics/             -- contact sheets, CSVs, log
  stdout                                           -- full report

Usage
-----
  .venv/bin/python scripts/train_species_classifier.py

Constraints honoured
--------------------
  CPU only; total threads ≤ 6.  Does NOT modify any existing project file.
"""

from __future__ import annotations

import csv
import os
import sys
import time
import json
import warnings
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

# ── Thread caps (before importing torch / numpy) ──────────────────────────────
os.environ.setdefault("OMP_NUM_THREADS",    "4")  # model threads
os.environ.setdefault("MKL_NUM_THREADS",    "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.models as models
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import SessionLocal
from sqlalchemy import text

# ── Constants ─────────────────────────────────────────────────────────────────
VAL_PLATES   = {"1B010N", "1B08N", "1B17N"}
IGNORE_PLATE = {"1B110N"}

CROP_SIZES  = [48, 80]   # source pixels
MODEL_INPUT = 64          # all crops resized to this for the CNN

SPECIES_MAP = {1: 0, 2: 1}
CLASS_NAMES = {0: "White", 1: "Dark"}

DIAG_DIR = ROOT / "data" / "species_classifier_diagnostics"
MODEL_DIR = ROOT / "models" / "species_classifier"
DIAG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DOTS_DIR_VAL = ROOT / "data" / "yolo_tiles_v2" / "dots" / "val"
PREDS_CSV    = Path("/tmp/barnacle_interim/preds_v2_interim.csv")

JITTER_PX     = 6      # centre jitter during train crop extraction
MAX_EPOCHS    = 6      # hard limit
BATCH         = 128
LR            = 1e-3
SEED          = 42
TIME_BUDGET   = 2400   # seconds per crop size (40 min)
EPOCH_SAMPLES = 15000  # sampled per epoch (class-balanced); full 66k in memory
NUM_WORKERS   = 2      # DataLoader workers (transforms + 4 OMP = 6 total)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

LOG_LINES: list[str] = []

def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG_LINES.append(msg)


# =============================================================================
# 1. DATA LOADING & CROP EXTRACTION
# =============================================================================

def load_annotations() -> tuple[dict, dict]:
    db = SessionLocal()
    try:
        rows = db.execute(text(
            "SELECT i.plate_id, i.filename, a.x_px, a.y_px, a.species_id "
            "FROM annotations a "
            "JOIN images i ON a.image_id = i.id "
            "WHERE a.species_id IS NOT NULL "
            "ORDER BY i.plate_id"
        )).fetchall()
    finally:
        db.close()

    by_plate: dict[str, list] = defaultdict(list)
    by_filename: dict[str, str] = {}
    for plate_id, filename, x_px, y_px, species_id in rows:
        if plate_id in IGNORE_PLATE:
            continue
        cls = SPECIES_MAP.get(species_id)
        if cls is None:
            continue
        by_plate[plate_id].append((float(x_px), float(y_px), cls))
        by_filename[plate_id] = filename
    return dict(by_plate), by_filename


def extract_crop(img: np.ndarray, cx: float, cy: float,
                 crop_half: int, jitter: int = 0,
                 rng: Optional[np.random.Generator] = None) -> Optional[np.ndarray]:
    if jitter > 0 and rng is not None:
        cx = cx + rng.integers(-jitter, jitter + 1)
        cy = cy + rng.integers(-jitter, jitter + 1)
    h, w = img.shape[:2]
    x0 = int(round(cx)) - crop_half
    y0 = int(round(cy)) - crop_half
    x1 = x0 + 2 * crop_half
    y1 = y0 + 2 * crop_half
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    return img[y0:y1, x0:x1].copy()


def build_split(
    by_plate: dict[str, list], by_filename: dict[str, str],
    plates: list[str], crop_half: int, jitter: int = 0,
    resize_to: int = MODEL_INPUT,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Extract crops, resize to resize_to×resize_to, return (crops_rgb, labels, slices).
    crops_rgb: (N, resize_to, resize_to, 3) uint8 RGB.
    slices: {plate_id: (start, end)} indices into the array.
    """
    rng = np.random.default_rng(SEED) if jitter > 0 else None
    all_crops: list[np.ndarray] = []
    all_labels: list[int] = []
    plate_slices: dict[str, tuple[int, int]] = {}

    for plate in sorted(plates):
        if plate not in by_plate:
            continue
        filename = by_filename.get(plate, "")
        img_path = ROOT / "images" / filename
        if not img_path.exists():
            log(f"  WARNING: image not found: {img_path}")
            plate_slices[plate] = (len(all_crops), len(all_crops))
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            log(f"  WARNING: could not read {img_path}")
            plate_slices[plate] = (len(all_crops), len(all_crops))
            continue

        dots = by_plate[plate]
        start = len(all_crops)
        n_ok = 0
        for x_px, y_px, cls in dots:
            crop = extract_crop(img, x_px, y_px, crop_half, jitter, rng)
            if crop is None:
                continue
            # Resize to MODEL_INPUT and convert BGR→RGB
            if resize_to != 2 * crop_half:
                crop = cv2.resize(crop, (resize_to, resize_to),
                                  interpolation=cv2.INTER_LINEAR)
            crop_rgb = crop[:, :, ::-1]  # BGR→RGB view
            all_crops.append(crop_rgb.copy())
            all_labels.append(cls)
            n_ok += 1

        plate_slices[plate] = (start, start + n_ok)
        log(f"  {filename}: {n_ok}/{len(dots)} crops")

    if not all_crops:
        return np.empty((0,), dtype=np.uint8), np.empty((0,), dtype=np.int64), {}

    crops_arr  = np.stack(all_crops, axis=0)   # (N, H, W, 3) uint8 RGB
    labels_arr = np.array(all_labels, dtype=np.int64)
    return crops_arr, labels_arr, plate_slices


# =============================================================================
# 2. DATASET (fast in-memory, pre-resized)
# =============================================================================

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor_normalized(crop_rgb: np.ndarray) -> torch.Tensor:
    """Convert (H, W, 3) uint8 RGB to normalised (3, H, W) float tensor."""
    t = torch.from_numpy(crop_rgb).float().div(255.0)
    t = t.permute(2, 0, 1)                           # (3, H, W)
    t = (t - torch.tensor(IMAGENET_MEAN)[:, None, None]) / \
         torch.tensor(IMAGENET_STD)[:, None, None]
    return t


class BarnacleDataset(Dataset):
    """In-memory dataset of pre-resized RGB uint8 crops.

    Training augmentation: random H/V flips + 90° rotation + brightness jitter.
    No hue jitter (colour is a primary cue; tiny hue shift is in note below).
    """

    def __init__(self, crops_rgb: np.ndarray, labels: np.ndarray, train: bool):
        # Keep a reference — do NOT copy the whole array
        self.crops  = crops_rgb
        self.labels = labels
        self.train  = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        crop = self.crops[idx].copy()  # (H, W, 3) uint8 RGB — copy for safety
        label = int(self.labels[idx])

        if self.train:
            # Flip
            if random.random() < 0.5:
                crop = crop[:, ::-1, :].copy()  # hflip
            if random.random() < 0.5:
                crop = crop[::-1, :, :].copy()  # vflip
            # 90° rotation (1/4 of images get each rotation)
            r = random.randint(0, 3)
            if r > 0:
                crop = np.rot90(crop, r).copy()
            # Mild brightness jitter (avoid PIL overhead; direct numpy)
            brightness = 1.0 + random.uniform(-0.25, 0.25)
            crop = np.clip(crop.astype(np.float32) * brightness, 0, 255).astype(np.uint8)
            # Very mild saturation jitter (keep hue untouched)
            if random.random() < 0.5:
                gray = crop.mean(axis=2, keepdims=True).astype(np.uint8)
                alpha = random.uniform(0.8, 1.2)
                crop = np.clip(alpha * crop + (1 - alpha) * gray, 0, 255).astype(np.uint8)

        x = to_tensor_normalized(crop)
        return x, label


# =============================================================================
# 3. BASELINES
# =============================================================================

def disc_lab_features(crops_rgb: np.ndarray, disc_frac: float = 0.4) -> np.ndarray:
    N = len(crops_rgb)
    feats = np.zeros((N, 6), dtype=np.float32)
    H, W = crops_rgb.shape[1], crops_rgb.shape[2]
    r = int(min(H, W) * disc_frac)
    cy_c, cx_c = H // 2, W // 2
    ys, xs = np.ogrid[:H, :W]
    disc_mask = ((xs - cx_c)**2 + (ys - cy_c)**2) <= r**2
    for i, rgb in enumerate(crops_rgb):
        bgr = rgb[:, :, ::-1]
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
        pixels = lab[disc_mask]
        feats[i, :3] = pixels.mean(axis=0)
        feats[i, 3:] = pixels.std(axis=0)
    return feats


def eval_logistic(
    train_crops: np.ndarray, train_labels: np.ndarray,
    val_crops: np.ndarray,   val_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    log("  Extracting LAB features ...")
    X_tr = disc_lab_features(train_crops)
    X_va = disc_lab_features(val_crops)
    sc   = StandardScaler().fit(X_tr)
    X_tr = sc.transform(X_tr)
    X_va = sc.transform(X_va)
    clf  = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs",
                              class_weight="balanced", random_state=SEED)
    clf.fit(X_tr, train_labels)
    preds = clf.predict(X_va)
    probs = clf.predict_proba(X_va)[:, 1]
    return preds, probs


# =============================================================================
# 4. CNN MODEL & TRAINING
# =============================================================================

def build_model() -> nn.Module:
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def train_cnn(
    train_crops: np.ndarray, train_labels: np.ndarray,
    val_crops:   np.ndarray, val_labels:   np.ndarray,
    crop_name: str,
) -> tuple[nn.Module, dict]:
    log(f"\n{'='*60}\nCNN training  ({crop_name})\n{'='*60}")
    log(f"  Train {len(train_labels)} crops  "
        f"cls0={int((train_labels==0).sum())}  cls1={int((train_labels==1).sum())}")

    cls_counts = np.bincount(train_labels, minlength=2).astype(float)
    cls_weights = torch.tensor(1.0 / np.maximum(cls_counts, 1), dtype=torch.float32)
    cls_weights = cls_weights / cls_weights.sum()
    sample_w = torch.tensor([cls_weights[int(l)].item() for l in train_labels],
                             dtype=torch.float32)
    n_per_epoch = min(len(train_labels), EPOCH_SAMPLES)
    sampler = WeightedRandomSampler(sample_w, n_per_epoch, replacement=True)

    train_ds = BarnacleDataset(train_crops, train_labels, train=True)
    val_ds   = BarnacleDataset(val_crops,   val_labels,   train=False)
    # num_workers=2: transforms happen in workers, model uses OMP_NUM_THREADS
    train_dl = DataLoader(train_ds, batch_size=BATCH, sampler=sampler,
                          num_workers=NUM_WORKERS, persistent_workers=True)
    val_dl   = DataLoader(val_ds, batch_size=256, shuffle=False,
                          num_workers=0)  # val is fast, no need for workers

    model = build_model()
    loss_fn = nn.CrossEntropyLoss(weight=cls_weights)

    # Epoch 0: head only
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.fc.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad,
                                        model.parameters()), lr=LR)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_state   = None
    n_epochs     = MAX_EPOCHS
    t_all        = time.time()

    for epoch in range(MAX_EPOCHS):
        if epoch == 1:
            for p in model.parameters():
                p.requires_grad_(True)
            optimizer = torch.optim.Adam(model.parameters(), lr=LR * 0.3)

        model.train()
        t0 = time.time()
        tloss = 0.0; nb = 0
        for xb, yb in train_dl:
            yb = yb.long()
            optimizer.zero_grad()
            out  = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            tloss += loss.item(); nb += 1
        t_ep = time.time() - t0

        model.eval()
        vloss = 0.0; correct = 0; nv = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                yb = yb.long()
                out = model(xb)
                vloss += loss_fn(out, yb).item()
                correct += (out.argmax(1) == yb).sum().item()
                nv += len(yb)

        avg_tl = tloss/max(nb,1); avg_vl = vloss/max(len(val_dl),1)
        val_ac = correct/max(nv,1)
        history["train_loss"].append(avg_tl)
        history["val_loss"].append(avg_vl)
        history["val_acc"].append(val_ac)

        log(f"  Epoch {epoch+1:2d}/{n_epochs}  "
            f"train={avg_tl:.4f}  val={avg_vl:.4f}  "
            f"acc={val_ac:.4f}  ({t_ep:.1f}s)")

        if epoch == 0:
            proj = t_ep * MAX_EPOCHS
            log(f"  Projected total: {proj/60:.1f} min for {MAX_EPOCHS} epochs")
            if proj > TIME_BUDGET:
                n_epochs = max(2, int(TIME_BUDGET / t_ep))
                log(f"  Reducing to {n_epochs} epochs")

        if val_ac > best_val_acc:
            best_val_acc = val_ac
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

        elapsed = time.time() - t_all
        if elapsed > TIME_BUDGET:
            log(f"  Time budget reached ({elapsed:.0f}s). Stopping.")
            break
        if epoch >= n_epochs - 1:
            break

    t_total = time.time() - t_all
    log(f"  Total: {t_total/60:.1f} min  best_val_acc={best_val_acc:.4f}")
    model.load_state_dict(best_state)
    return model, history


# =============================================================================
# 5. EVALUATION
# =============================================================================

def predict_cnn(model: nn.Module, crops_rgb: np.ndarray,
                batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    if len(crops_rgb) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    ds = BarnacleDataset(crops_rgb, np.zeros(len(crops_rgb), dtype=np.int64), train=False)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    all_p: list[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in dl:
            all_p.append(torch.softmax(model(xb), dim=1).numpy())
    pa = np.concatenate(all_p, axis=0)
    return pa.argmax(axis=1), pa[:, 1]


def eval_binary(preds: np.ndarray, labels: np.ndarray) -> dict:
    acc = float((preds == labels).mean()) if len(labels) > 0 else 0.0
    cm  = confusion_matrix(labels, preds, labels=[0, 1])
    res = {"accuracy": acc, "cm": cm}
    for c in range(2):
        tp = int(((preds==c)&(labels==c)).sum())
        fp = int(((preds==c)&(labels!=c)).sum())
        fn = int(((preds!=c)&(labels==c)).sum())
        p  = tp/(tp+fp) if (tp+fp)>0 else 0.0
        r  = tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1 = 2*p*r/(p+r) if (p+r)>0 else 0.0
        res[f"c{c}"] = dict(P=p, R=r, F1=f1, tp=tp, fp=fp, fn=fn)
    return res


def print_eval(r: dict, indent: str = "  ") -> None:
    log(f"{indent}Accuracy: {r['accuracy']:.4f}")
    for c in range(2):
        m = r[f"c{c}"]
        log(f"{indent}Class {c} ({CLASS_NAMES[c]:>5}): "
            f"P={m['P']:.4f}  R={m['R']:.4f}  F1={m['F1']:.4f}  "
            f"tp={m['tp']}  fp={m['fp']}  fn={m['fn']}")
    if "cm" in r:
        cm = r["cm"]
        log(f"{indent}Confusion (rows=true, cols=pred):")
        log(f"{indent}  White true: {cm[0,0]:6d}  {cm[0,1]:6d}")
        log(f"{indent}  Dark  true: {cm[1,0]:6d}  {cm[1,1]:6d}")


def confidence_calibration(labels: np.ndarray, probs_dark: np.ndarray) -> None:
    conf    = np.maximum(probs_dark, 1.0 - probs_dark)
    preds   = (probs_dark >= 0.5).astype(int)
    correct = (preds == labels).astype(int)
    log(f"  {'Conf>':>6}  {'Keep%':>7}  {'Acc_kept':>9}  {'Queue%':>7}")
    for t in [0.60, 0.70, 0.80, 0.90, 0.95]:
        mask = conf >= t
        kept = mask.mean()
        acc  = correct[mask].mean() if mask.any() else float("nan")
        log(f"  {t:6.2f}  {kept*100:7.1f}%  {acc:9.4f}  {(1-kept)*100:7.1f}%")


# =============================================================================
# 6. CONTACT SHEETS
# =============================================================================

def make_contact_sheet(
    crops_rgb: np.ndarray, labels: np.ndarray,
    preds: np.ndarray, confs: np.ndarray,
    out_path: Path, title: str = "",
    n_cols: int = 20, n_rows: int = 10,
    sort_by: str = "conf_desc",
) -> None:
    if len(crops_rgb) == 0:
        return
    N   = min(len(labels), n_cols * n_rows)
    idx = np.argsort(-confs if sort_by == "conf_desc" else confs)[:N]
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 1.1, n_rows * 1.3))
    fig.suptitle(title, fontsize=7)
    fl = axes.flatten()
    for ai, ci in enumerate(idx):
        ax = fl[ai]
        ax.imshow(crops_rgb[ci])
        t = int(labels[ci]); p = int(preds[ci]); c = float(confs[ci])
        ax.set_title(f"T:{CLASS_NAMES[t][0]} P:{CLASS_NAMES[p][0]} {c:.2f}",
                     fontsize=4, color="green" if t==p else "red", pad=1)
        ax.axis("off")
    for ai in range(len(idx), n_cols*n_rows):
        fl[ai].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=96, bbox_inches="tight")
    plt.close(fig)
    log(f"  Contact sheet: {out_path}")


# =============================================================================
# 7. END-TO-END EVALUATION
# =============================================================================

def load_preds_csv_e2e(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(dict(
                tile_name=row["tile_name"],
                cls=int(row["class"]), conf=float(row["conf"]),
                x1=float(row["x1"]), y1=float(row["y1"]),
                x2=float(row["x2"]), y2=float(row["y2"]),
            ))
    return rows


def load_dots_dir(dots_dir: Path) -> dict[str, list]:
    result: dict[str, list] = {}
    for f in sorted(dots_dir.glob("*.txt")):
        dots = []
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line: continue
            pts = line.split()
            if len(pts) >= 3:
                dots.append((int(pts[0]), float(pts[1]), float(pts[2])))
        result[f.stem] = dots
    return result


def score_e2e(
    all_preds: dict[str, list[tuple]],
    all_dots:  dict[str, list[tuple]],
    conf_thresh: float,
    class_agnostic: bool = False,
) -> dict:
    tp_tot = fp_tot = fn_tot = 0
    tp_cls = defaultdict(int); fp_cls = defaultdict(int); fn_cls = defaultdict(int)
    plate_tp=defaultdict(int); plate_fp=defaultdict(int)
    plate_fn=defaultdict(int); plate_pred=defaultdict(int); plate_dot=defaultdict(int)

    for stem in set(all_preds)|set(all_dots):
        plate = stem.rsplit("_tx", 1)[0]
        dots  = all_dots.get(stem, [])
        preds = sorted([p for p in all_preds.get(stem,[]) if p[1]>=conf_thresh],
                       key=lambda p:p[1], reverse=True)
        matched = [False]*len(dots)
        tile_tp=tile_fp=0
        for cls,conf,x1,y1,x2,y2 in preds:
            bd=float("inf"); bi=-1
            for di,(dcls,dx,dy) in enumerate(dots):
                if matched[di]: continue
                if not (x1<=dx<=x2 and y1<=dy<=y2): continue
                if not class_agnostic and dcls!=cls: continue
                d=(dx-(x1+x2)/2)**2+(dy-(y1+y2)/2)**2
                if d<bd: bd=d; bi=di
            if bi>=0:
                matched[bi]=True; tile_tp+=1; tp_cls[cls]+=1; plate_tp[plate]+=1
            else:
                tile_fp+=1; fp_cls[cls]+=1; plate_fp[plate]+=1
        tile_fn=sum(1 for m in matched if not m)
        for di,(dcls,dx,dy) in enumerate(dots):
            if not matched[di]: fn_cls[dcls]+=1
        tp_tot+=tile_tp; fp_tot+=tile_fp; fn_tot+=tile_fn
        plate_pred[plate]+=len(preds); plate_dot[plate]+=len(dots)
        plate_fn[plate]+=tile_fn

    def prf(tp,fp,fn):
        p=tp/(tp+fp) if (tp+fp)>0 else 0.0
        r=tp/(tp+fn) if (tp+fn)>0 else 0.0
        f1=2*p*r/(p+r) if (p+r)>0 else 0.0
        return p,r,f1

    p,r,f1=prf(tp_tot,fp_tot,fn_tot)
    per_class={}
    for c in sorted(set(list(tp_cls)+list(fp_cls)+list(fn_cls))):
        cp,cr,cf=prf(tp_cls[c],fp_cls[c],fn_cls[c])
        per_class[c]=dict(tp=tp_cls[c],fp=fp_cls[c],fn=fn_cls[c],P=cp,R=cr,F1=cf)
    per_plate={}
    for pl in sorted(set(list(plate_pred)+list(plate_dot))):
        pp,pr,pf=prf(plate_tp[pl],plate_fp[pl],plate_fn[pl])
        per_plate[pl]=dict(pred=plate_pred[pl],dots=plate_dot[pl],
                           tp=plate_tp[pl],fp=plate_fp[pl],fn=plate_fn[pl],
                           P=pp,R=pr,F1=pf)
    return dict(tp=tp_tot,fp=fp_tot,fn=fn_tot,P=p,R=r,F1=f1,
                per_class=per_class,per_plate=per_plate)


def run_e2e(model: nn.Module, crop_half: int,
            by_filename: dict[str, str],
            preds_csv: Path, dots_dir: Path,
            thresholds: list[float], tag: str) -> dict:
    log(f"\n--- End-to-end ({tag}) ---")
    raw_preds = load_preds_csv_e2e(preds_csv)
    all_dots  = load_dots_dir(dots_dir)
    log(f"  {len(raw_preds)} predictions,  {sum(len(v) for v in all_dots.values())} dots")

    by_tile: dict[str, list] = defaultdict(list)
    plates_needed: set[str] = set()
    for row in raw_preds:
        by_tile[row["tile_name"]].append(row)
        plates_needed.add(row["tile_name"].rsplit("_tx",1)[0])

    plate_imgs: dict[str, Optional[np.ndarray]] = {}
    for plate in sorted(plates_needed):
        fname = by_filename.get(plate)
        if fname is None:
            plate_imgs[plate] = None; continue
        img = cv2.imread(str(ROOT/"images"/fname))
        plate_imgs[plate] = img
        log(f"  {fname}: {'loaded' if img is not None else 'FAILED'}")

    det_tile: dict[str,list] = defaultdict(list)
    cnn_tile: dict[str,list] = defaultdict(list)
    n_classified=n_oob=n_no_img=0

    for tile_stem, plist in sorted(by_tile.items()):
        p_,tx,ty = (lambda s: (s.rsplit("_tx",1)[0],
                               int(s.rsplit("_tx",1)[1].split("_ty")[0]),
                               int(s.rsplit("_tx",1)[1].split("_ty")[1])))(tile_stem)
        img = plate_imgs.get(p_)

        crops_buf: list[np.ndarray] = []
        ok_idx: list[int] = []

        for pi, row in enumerate(plist):
            det_tile[tile_stem].append(
                (row["cls"],row["conf"],row["x1"],row["y1"],row["x2"],row["y2"])
            )
            if img is None:
                n_no_img+=1
                cnn_tile[tile_stem].append(
                    (row["cls"],row["conf"],row["x1"],row["y1"],row["x2"],row["y2"])
                )
                continue
            bcx=(row["x1"]+row["x2"])/2+tx
            bcy=(row["y1"]+row["y2"])/2+ty
            crop=extract_crop(img,bcx,bcy,crop_half)
            if crop is None:
                n_oob+=1
                cnn_tile[tile_stem].append(
                    (row["cls"],row["conf"],row["x1"],row["y1"],row["x2"],row["y2"])
                )
                continue
            # Resize and BGR→RGB
            if 2*crop_half != MODEL_INPUT:
                crop=cv2.resize(crop,(MODEL_INPUT,MODEL_INPUT),
                                interpolation=cv2.INTER_LINEAR)
            crops_buf.append(crop[:,:,::-1].copy())
            ok_idx.append(pi)

        if crops_buf:
            crops_arr=np.stack(crops_buf,axis=0)
            cls_p,_=predict_cnn(model,crops_arr)
            n_classified+=len(cls_p)
            for li,pi in enumerate(ok_idx):
                row=plist[pi]
                cnn_tile[tile_stem].append(
                    (int(cls_p[li]),row["conf"],row["x1"],row["y1"],row["x2"],row["y2"])
                )

    log(f"  classified={n_classified}  oob={n_oob}  no_img={n_no_img}")

    det_rows=[]; cnn_rows=[]
    for t in thresholds:
        d=score_e2e(dict(det_tile),all_dots,t); d["conf"]=t; det_rows.append(d)
        c=score_e2e(dict(cnn_tile),all_dots,t); c["conf"]=t; cnn_rows.append(c)
    return {"detector": det_rows, "cnn": cnn_rows}


def print_e2e_table(label: str, rows: list[dict]) -> None:
    log(f"\n{label}")
    hdr=f"  {'Conf':>5}  {'P':>6}  {'R':>6}  {'F1':>6}  {'TP':>6}  {'FP':>6}  {'FN':>6}"
    log(hdr); log("  "+"-"*(len(hdr)-2))
    for r in rows:
        log(f"  {r['conf']:5.2f}  {r['P']:6.4f}  {r['R']:6.4f}  {r['F1']:6.4f}  "
            f"{r['tp']:6d}  {r['fp']:6d}  {r['fn']:6d}")
    if rows:
        mid = rows[len(rows)//2]
        log(f"\n  Per class at conf={mid['conf']:.2f}:")
        for c,m in sorted(mid["per_class"].items()):
            log(f"    Class {c} ({CLASS_NAMES.get(c,'?'):>5}): "
                f"P={m['P']:.4f}  R={m['R']:.4f}  F1={m['F1']:.4f}  "
                f"tp={m['tp']}  fp={m['fp']}  fn={m['fn']}")
        log(f"\n  Per plate at conf={mid['conf']:.2f}:")
        for pl,m in sorted(mid["per_plate"].items()):
            log(f"    {pl:<14}  P={m['P']:.4f}  R={m['R']:.4f}  F1={m['F1']:.4f}  "
                f"pred={m['pred']}  dots={m['dots']}")


# =============================================================================
# 8. MAIN
# =============================================================================

def main():
    t0 = time.time()
    log("="*70)
    log("BarnacleCounter species classifier  —  training & evaluation")
    log("="*70)
    log(f"ROOT: {ROOT}")
    log(f"PyTorch {torch.__version__}  "
        f"OMP={os.environ['OMP_NUM_THREADS']}  "
        f"NUM_WORKERS={NUM_WORKERS}  "
        f"EPOCH_SAMPLES={EPOCH_SAMPLES}  MAX_EPOCHS={MAX_EPOCHS}")

    # 8.1 Annotations
    log("\n--- Annotations ---")
    by_plate, by_filename = load_annotations()
    train_plates = sorted(p for p in by_plate if p not in VAL_PLATES)
    val_plates   = sorted(p for p in by_plate if p     in VAL_PLATES)
    log(f"  Train plates ({len(train_plates)}): {train_plates}")
    log(f"  Val   plates ({len(val_plates)}):   {val_plates}")

    # 8.2 Colour classifier baseline
    log("\n--- Baseline A: existing colour-threshold classifier ---")
    with open(ROOT/"data"/"settings.json") as f:
        settings = json.load(f)
    has_hsv = any(sp.get("appearance_hsv") for sp in settings.get("species",[]))
    if not has_hsv:
        log("  appearance_hsv: NOT configured for any species.")
        log("  classify_barnacle() returns uncertain=True, conf=0.0 for all crops.")
        log("  => Colour-threshold classifier is NOT usable. Skipped.")

    # 8.3 Per crop size
    best_model: Optional[nn.Module] = None
    best_crop_half: int = CROP_SIZES[0] // 2
    best_val_acc: float = -1.0

    for crop_sz in CROP_SIZES:
        crop_half = crop_sz // 2
        cname = f"crop{crop_sz}px"
        log(f"\n{'='*70}\nCrop size: {crop_sz}px  ({cname})\n{'='*70}")

        log(f"\n--- Extracting training crops ---")
        tr_crops, tr_labels, tr_slices = build_split(
            by_plate, by_filename, train_plates, crop_half, jitter=JITTER_PX
        )
        log(f"  Train total: {len(tr_labels)}  "
            f"cls0={int((tr_labels==0).sum())}  cls1={int((tr_labels==1).sum())}")

        log(f"\n--- Extracting validation crops ---")
        va_crops, va_labels, va_slices = build_split(
            by_plate, by_filename, val_plates, crop_half, jitter=0
        )
        log(f"  Val total: {len(va_labels)}  "
            f"cls0={int((va_labels==0).sum())}  cls1={int((va_labels==1).sum())}")

        # Baseline B
        log(f"\n--- Baseline B: logistic regression on LAB features ({cname}) ---")
        lr_preds, lr_probs = eval_logistic(tr_crops, tr_labels, va_crops, va_labels)
        lr_res = eval_binary(lr_preds, va_labels)
        print_eval(lr_res)
        log(f"\n  Per-plate (LR):")
        for plate in sorted(val_plates):
            s,e = va_slices.get(plate,(0,0))
            if e<=s: continue
            r = eval_binary(lr_preds[s:e], va_labels[s:e])
            log(f"    {plate}: acc={r['accuracy']:.4f}  "
                f"W P={r['c0']['P']:.3f} R={r['c0']['R']:.3f}  "
                f"D P={r['c1']['P']:.3f} R={r['c1']['R']:.3f}")

        # CNN
        model, history = train_cnn(tr_crops, tr_labels, va_crops, va_labels, cname)
        ckpt = MODEL_DIR / f"best_{cname}.pth"
        torch.save(model.state_dict(), str(ckpt))
        log(f"  Saved: {ckpt}")

        # CNN eval
        log(f"\n--- CNN evaluation ({cname}) ---")
        cnn_preds, cnn_probs = predict_cnn(model, va_crops)
        cnn_res = eval_binary(cnn_preds, va_labels)
        print_eval(cnn_res)

        log(f"\n  Per-plate (CNN):")
        for plate in sorted(val_plates):
            s,e = va_slices.get(plate,(0,0))
            if e<=s: continue
            r = eval_binary(cnn_preds[s:e], va_labels[s:e])
            log(f"    {plate}: acc={r['accuracy']:.4f}  "
                f"W P={r['c0']['P']:.3f} R={r['c0']['R']:.3f}  "
                f"D P={r['c1']['P']:.3f} R={r['c1']['R']:.3f}")

        log(f"\n  Confidence calibration ({cname}):")
        confidence_calibration(va_labels, cnn_probs)

        log(f"\n--- Contact sheets ({cname}) ---")
        wrong = cnn_preds != va_labels
        log(f"  Errors: {wrong.sum()} / {len(va_labels)}  ({wrong.mean()*100:.1f}%)")
        if wrong.any():
            make_contact_sheet(
                va_crops[wrong], va_labels[wrong],
                cnn_preds[wrong], cnn_probs[wrong],
                DIAG_DIR/f"errors_highconf_{cname}.png",
                title=f"High-confidence errors — {cname}",
                sort_by="conf_desc",
            )
        make_contact_sheet(
            va_crops, va_labels, cnn_preds, cnn_probs,
            DIAG_DIR/f"lowconf_{cname}.png",
            title=f"Low-confidence cases — {cname}",
            sort_by="conf_asc",
        )

        if cnn_res["accuracy"] > best_val_acc:
            best_val_acc   = cnn_res["accuracy"]
            best_model     = model
            best_crop_half = crop_half

    # 8.4 End-to-end
    log("\n"+"="*70+"\nEND-TO-END EVALUATION\n"+"="*70)
    thresholds = [0.10, 0.15, 0.20, 0.25]
    e2e_per_crop: dict = {}

    if not PREDS_CSV.exists():
        log(f"ERROR: {PREDS_CSV} not found. Skipping end-to-end.")
    else:
        for crop_sz in CROP_SIZES:
            cname = f"crop{crop_sz}px"
            ckpt  = MODEL_DIR/f"best_{cname}.pth"
            if not ckpt.exists():
                log(f"  Checkpoint missing for {cname}. Skip."); continue
            m = build_model()
            m.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
            e2e = run_e2e(m, crop_sz//2, by_filename,
                          PREDS_CSV, DOTS_DIR_VAL, thresholds, cname)
            e2e_per_crop[cname] = e2e

        first = next(iter(e2e_per_crop.values())) if e2e_per_crop else None
        if first:
            print_e2e_table("=== Detector only (class-aware) ===",
                            first["detector"])
        for cname,e2e in sorted(e2e_per_crop.items()):
            print_e2e_table(f"=== Detector + CNN ({cname}) class-aware ===",
                            e2e["cnn"])

        # Save CSV
        csv_out = DIAG_DIR/"e2e_comparison.csv"
        with open(csv_out,"w",newline="") as fh:
            w=csv.writer(fh)
            w.writerow(["system","crop","conf","P","R","F1","TP","FP","FN",
                        "cls0_P","cls0_R","cls0_F1","cls1_P","cls1_R","cls1_F1"])
            for cname,e2e in sorted(e2e_per_crop.items()):
                for sn,rows in [("detector",e2e["detector"]),("cnn",e2e["cnn"])]:
                    for r in rows:
                        pc=r["per_class"]
                        w.writerow([sn,cname,r["conf"],
                                    f"{r['P']:.4f}",f"{r['R']:.4f}",f"{r['F1']:.4f}",
                                    r["tp"],r["fp"],r["fn"],
                                    f"{pc.get(0,{}).get('P',0):.4f}",
                                    f"{pc.get(0,{}).get('R',0):.4f}",
                                    f"{pc.get(0,{}).get('F1',0):.4f}",
                                    f"{pc.get(1,{}).get('P',0):.4f}",
                                    f"{pc.get(1,{}).get('R',0):.4f}",
                                    f"{pc.get(1,{}).get('F1',0):.4f}"])
        log(f"  Comparison CSV: {csv_out}")

    elapsed = time.time()-t0
    log(f"\n{'='*70}")
    log(f"Done. Total elapsed: {elapsed/60:.1f} min")
    log(f"Best model: crop{2*best_crop_half}px  val_acc={best_val_acc:.4f}")
    log(f"{'='*70}")
    log_path = DIAG_DIR/"training_log.txt"
    log_path.write_text("\n".join(LOG_LINES))
    log(f"Log: {log_path}")


if __name__ == "__main__":
    main()
