"""Training router — trigger YOLOv8-seg fine-tuning, report metrics."""
import csv
import io
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session

from code.data.database import Image, SessionLocal, get_db

ROOT = Path(__file__).parent.parent.parent.parent
TILES_DIR    = ROOT / "data" / "yolo_tiles_v3"
DATASET_YAML = ROOT / "data" / "yolo_dataset_v3" / "data.yaml"
MODELS_DIR   = ROOT / "models" / "yolo"
TRAIN_LOG    = ROOT / "data" / "train_log.json"
SETTINGS_PATH    = ROOT / "data" / "settings.json"
PROGRESS_FILE    = MODELS_DIR / "training_progress.json"
METRICS_BEFORE   = MODELS_DIR / "metrics_snapshot_before.json"

_DEFAULT_BGR = (180, 180, 180)


_RUN_NAME_RE = re.compile(r'^barnacle_seg_\d{8}_\d{6}$')


def _all_run_dirs() -> list[Path]:
    """Return timestamped YOLO training run dirs, newest first."""
    if not MODELS_DIR.exists():
        return []
    return sorted(
        (d for d in MODELS_DIR.iterdir()
         if d.is_dir() and (d / "args.yaml").exists()
         and _RUN_NAME_RE.match(d.name)),
        key=lambda d: d.name,
        reverse=True,
    )


def _load_species_meta() -> tuple[dict, dict, dict]:
    """Return (bgr_map, mpl_map, label_map) keyed by YOLO class index (species_id - 1)."""
    try:
        s = json.loads(SETTINGS_PATH.read_text())
        active = [sp for sp in s.get("species", []) if sp.get("active") and not sp.get("is_undifferentiated")]
        bgr, mpl, label = {}, {}, {}
        for i, sp in enumerate(active):
            h = sp.get("display_color_hex", "#888888").lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            bgr[i] = (b, g, r)
            mpl[i] = (r / 255, g / 255, b / 255)
            label[i] = sp.get("name", f"Class {i}")
        return bgr, mpl, label
    except Exception:
        return {0: (178, 114, 0)}, {0: (0/255, 114/255, 178/255)}, {0: "Barnacle"}


_SPECIES_BGR, _SPECIES_MPL, _SPECIES_LABEL = _load_species_meta()


def _build_batch_image(batch_index: int, grid: int = 4, tile_px: int = 256) -> bytes:
    """Generate a clean training-batch visualization.

    Picks ``grid×grid`` tiles from the training set that contain annotations,
    draws thin polygon outlines (no fill, no class-number text) in
    species-appropriate colours, and returns a JPEG as bytes.
    """
    img_dir   = TILES_DIR / "images" / "train"
    lbl_dir   = TILES_DIR / "labels" / "train"
    all_tiles = sorted(img_dir.glob("*.jpg"))
    if not all_tiles:
        raise HTTPException(status_code=404, detail="No training tiles found")

    # Deterministic shuffle per batch so each index shows different tiles
    rng = random.Random(batch_index * 1337)
    tiles_with_labels = [
        t for t in all_tiles
        if (lbl_dir / (t.stem + ".txt")).exists()
        and (lbl_dir / (t.stem + ".txt")).stat().st_size > 0
    ]
    rng.shuffle(tiles_with_labels)
    chosen = tiles_with_labels[: grid * grid]
    # Pad with tiles that may lack labels if fewer than grid² annotated tiles exist
    if len(chosen) < grid * grid:
        extras = [t for t in all_tiles if t not in chosen]
        rng.shuffle(extras)
        chosen += extras[: grid * grid - len(chosen)]

    canvas_size = tile_px * grid
    canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)

    for idx, tile_path in enumerate(chosen):
        row, col = divmod(idx, grid)
        img = cv2.imdecode(np.fromfile(str(tile_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            cell = np.zeros((tile_px, tile_px, 3), dtype=np.uint8)
        else:
            cell = cv2.resize(img, (tile_px, tile_px), interpolation=cv2.INTER_AREA)

        lbl_path = lbl_dir / (tile_path.stem + ".txt")
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                coords = list(map(float, parts[1:]))
                if len(coords) % 2 != 0:
                    coords = coords[:-1]
                pts = np.array(
                    [(int(x * tile_px), int(y * tile_px))
                     for x, y in zip(coords[0::2], coords[1::2])],
                    dtype=np.int32,
                )
                color = _SPECIES_BGR.get(cls, _DEFAULT_BGR)
                cv2.polylines(cell, [pts], isClosed=True, color=color,
                              thickness=1, lineType=cv2.LINE_AA)

        y0 = row * tile_px
        x0 = col * tile_px
        canvas[y0: y0 + tile_px, x0: x0 + tile_px] = cell

    # Thin grid lines to separate cells
    for i in range(1, grid):
        cv2.line(canvas, (i * tile_px, 0), (i * tile_px, canvas_size), (40, 40, 40), 1)
        cv2.line(canvas, (0, i * tile_px), (canvas_size, i * tile_px), (40, 40, 40), 1)

    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode batch image")
    return buf.tobytes()


def _build_confusion_image() -> bytes:
    """Two confusion matrix plots side by side (1×2 layout)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _FALLBACK_DIRS = _all_run_dirs()
    dark = "#1a1a2e"
    text_col = "#e0e0e0"
    border = "#2a3a5e"

    PANELS = [
        ("confusion_matrix_normalized.png", "Confusion Matrix (normalised)"),
        ("confusion_matrix.png",            "Confusion Matrix (counts)"),
    ]

    panels = []
    for fname, label in PANELS:
        path = next((d / fname for d in _FALLBACK_DIRS if (d / fname).exists()), None)
        if path is None:
            continue
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            continue
        panels.append((cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), label))

    if not panels:
        raise HTTPException(status_code=404, detail="No confusion matrix PNGs found")

    fig, axes = plt.subplots(1, len(panels), figsize=(10 * len(panels), 9))
    fig.patch.set_facecolor(dark)
    if len(panels) == 1:
        axes = [axes]
    for ax, (img, label) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(label, color=text_col, fontsize=13, pad=10)
        ax.axis("off")
        ax.set_facecolor(dark)
        for spine in ax.spines.values():
            spine.set_edgecolor(border)

    fig.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="jpeg", dpi=110, bbox_inches="tight",
                facecolor=dark, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _build_curves_image() -> bytes:
    """8 metric curves in a 4-row × 2-column layout (Mask then Box)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _FALLBACK_DIRS = _all_run_dirs()
    dark = "#1a1a2e"
    text_col = "#e0e0e0"
    border = "#2a3a5e"

    PANELS = [
        ("MaskF1_curve.png",  "Mask F1 Curve"),
        ("MaskPR_curve.png",  "Mask PR Curve"),
        ("MaskP_curve.png",   "Mask Precision"),
        ("MaskR_curve.png",   "Mask Recall"),
        ("BoxF1_curve.png",   "Box F1 Curve"),
        ("BoxPR_curve.png",   "Box PR Curve"),
        ("BoxP_curve.png",    "Box Precision"),
        ("BoxR_curve.png",    "Box Recall"),
    ]

    panels = []
    for fname, label in PANELS:
        path = next((d / fname for d in _FALLBACK_DIRS if (d / fname).exists()), None)
        if path is None:
            continue
        raw = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            continue
        panels.append((cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), label))

    if not panels:
        raise HTTPException(status_code=404, detail="No curve PNGs found")

    ncols = 2
    nrows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 7 * nrows))
    fig.patch.set_facecolor(dark)
    ax_flat = axes.flat if hasattr(axes, "flat") else [axes]
    for i, ax in enumerate(ax_flat):
        ax.set_facecolor(dark)
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
        if i < len(panels):
            img, label = panels[i]
            ax.imshow(img)
            ax.set_title(label, color=text_col, fontsize=13, pad=10)

    fig.tight_layout(pad=1.0)
    buf = io.BytesIO()
    fig.savefig(buf, format="jpeg", dpi=110, bbox_inches="tight",
                facecolor=dark, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _build_labels_image() -> bytes:
    """Generate a 4-panel dataset-statistics image to replace YOLO's labels.jpg.

    Panels (each with a clear header):
    1. Class Balance        — horizontal bar chart of annotation counts per species
    2. Spatial Distribution — scatter of polygon centroids within tile space (by species)
    3. Size Distribution    — histogram of polygon areas (tile px²)
    4. Annotations per Tile — histogram of barnacle count per tile
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lbl_dir = TILES_DIR / "labels" / "train"
    if not lbl_dir.exists():
        raise HTTPException(status_code=404, detail="No training labels found")

    import re

    counts: dict[int, int] = {}
    # Full-image coordinates, reconstructed from tile offset + normalised position
    fx_by_cls: dict[int, list] = {}
    fy_by_cls: dict[int, list] = {}
    areas: dict[int, list] = {}
    per_tile: list[int] = []

    # Tile size and full-image dimensions
    TILE_PX = 1024
    IMG_W, IMG_H = 5408, 3600

    _tx_re = re.compile(r"_tx(\d+)")
    _ty_re = re.compile(r"_ty(\d+)")

    for lbl_path in sorted(lbl_dir.glob("*.txt")):
        # Parse tile offset from filename, e.g. 1B09C_tx512_ty1024.txt
        mx = _tx_re.search(lbl_path.stem)
        my = _ty_re.search(lbl_path.stem)
        tile_ox = int(mx.group(1)) if mx else 0
        tile_oy = int(my.group(1)) if my else 0

        tile_n = 0
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            coords = list(map(float, parts[1:]))
            if len(coords) % 2 != 0:
                coords = coords[:-1]
            xs = coords[0::2]
            ys = coords[1::2]
            if not xs:
                continue
            counts[cls] = counts.get(cls, 0) + 1

            # Centroid in tile-normalised space → full image pixel → normalised
            cx_tile = sum(xs) / len(xs)
            cy_tile = sum(ys) / len(ys)
            fx = (tile_ox + cx_tile * TILE_PX) / IMG_W
            fy = (tile_oy + cy_tile * TILE_PX) / IMG_H
            fx_by_cls.setdefault(cls, []).append(fx)
            fy_by_cls.setdefault(cls, []).append(fy)

            # Shoelace polygon area (normalised → tile px²)
            n = len(xs)
            area = 0.0
            for i in range(n):
                j = (i + 1) % n
                area += xs[i] * ys[j] - xs[j] * ys[i]
            areas.setdefault(cls, []).append(abs(area) / 2 * TILE_PX * TILE_PX)
            tile_n += 1
        per_tile.append(tile_n)

    dark = "#1a1a2e"
    text_col = "#e0e0e0"
    muted = "#8899aa"
    border = "#2a3a5e"

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    fig.patch.set_facecolor(dark)
    for ax in axes.flat:
        ax.set_facecolor("#16213e")
        for spine in ax.spines.values():
            spine.set_edgecolor(border)
        ax.tick_params(colors=muted, labelsize=9)
        ax.xaxis.label.set_color(muted)
        ax.yaxis.label.set_color(muted)

    # ── Panel 1: Class Balance ─────────────────────────────────────────────
    ax = axes[0, 0]
    ax.set_title("Class Balance", color=text_col, fontsize=11, pad=8)
    cls_ids = sorted(counts)
    labels = [_SPECIES_LABEL.get(c, f"Class {c}") for c in cls_ids]
    vals = [counts[c] for c in cls_ids]
    colors = [_SPECIES_MPL.get(c, (0.6, 0.6, 0.6)) for c in cls_ids]
    bars = ax.barh(labels, vals, color=colors, height=0.5)
    ax.set_xlabel("Annotation count", color=muted, fontsize=9)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:,}", va="center", color=text_col, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.grid(axis="x", color=border, linewidth=0.5)
    ax.invert_yaxis()

    # ── Panel 2: Spatial Distribution (full-image coordinates) ────────────
    ax = axes[0, 1]
    ax.set_title("Spatial Distribution (full image)", color=text_col, fontsize=11, pad=8)
    for cls in sorted(fx_by_cls):
        xs = fx_by_cls[cls]
        ys = fy_by_cls[cls]
        if len(xs) > 3000:
            step = max(1, len(xs) // 3000)
            xs, ys = xs[::step], ys[::step]
        ax.scatter(xs, ys, s=1.0, alpha=0.25,
                   color=_SPECIES_MPL.get(cls, (0.6, 0.6, 0.6)),
                   label=_SPECIES_LABEL.get(cls, f"Class {cls}"),
                   rasterized=True)
    ax.set_xlabel("Normalised x (0 = left edge, 1 = right edge)", color=muted, fontsize=9)
    ax.set_ylabel("Normalised y (0 = top, 1 = bottom)", color=muted, fontsize=9)
    # Aspect ratio of the full image (5408 × 3600)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.invert_yaxis()
    ax.set_aspect(3600 / 5408)
    leg = ax.legend(loc="upper left", fontsize=8, framealpha=0.3,
                    labelcolor=text_col, facecolor="#16213e", edgecolor=border)

    # ── Panel 3: Size Distribution (log x-axis) ───────────────────────────
    ax = axes[1, 0]
    ax.set_title("Size Distribution (polygon area, tile px²)", color=text_col, fontsize=11, pad=8)
    import numpy as np
    all_areas = [a for cls_areas in areas.values() for a in cls_areas if a > 0]
    if all_areas:
        log_min = np.floor(np.log10(min(all_areas)))
        log_max = np.ceil(np.log10(max(all_areas)))
        bins = np.logspace(log_min, log_max, 40)
        for cls in sorted(areas):
            cls_areas = [a for a in areas[cls] if a > 0]
            ax.hist(cls_areas, bins=bins, color=_SPECIES_MPL.get(cls, (0.6, 0.6, 0.6)),
                    alpha=0.7, label=_SPECIES_LABEL.get(cls, f"Class {cls}"), edgecolor="none")
    ax.set_xscale("log")
    ax.set_xlabel("Polygon area (px², log scale)", color=muted, fontsize=9)
    ax.set_ylabel("Count", color=muted, fontsize=9)
    ax.legend(fontsize=8, framealpha=0.3, labelcolor=text_col,
              facecolor="#16213e", edgecolor=border)
    ax.grid(axis="y", color=border, linewidth=0.5)

    # ── Panel 4: Annotations per Tile ────────────────────────────────────
    ax = axes[1, 1]
    ax.set_title("Annotations per Tile", color=text_col, fontsize=11, pad=8)
    max_per_tile = max(per_tile) if per_tile else 1
    ax.hist(per_tile, bins=min(40, max_per_tile + 1), color=_SPECIES_MPL.get(0, (0.6, 0.6, 0.6)),
            alpha=0.8, edgecolor="none")
    ax.set_xlabel("Barnacles in tile", color=muted, fontsize=9)
    ax.set_ylabel("Tile count", color=muted, fontsize=9)
    ax.grid(axis="y", color=border, linewidth=0.5)
    total = sum(counts.values())
    ax.text(0.98, 0.95, f"Total: {total:,} annotations\n{len(per_tile)} tiles",
            transform=ax.transAxes, ha="right", va="top",
            color=muted, fontsize=8)

    fig.tight_layout(pad=1.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="jpeg", dpi=120, bbox_inches="tight",
                facecolor=dark, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return buf.read()

router = APIRouter()
_training_running = False
_last_metrics: Optional[dict] = None


# ---------------------------------------------------------------------------
# Status — reviewed count vs. threshold
# ---------------------------------------------------------------------------

@router.get("/status")
def training_status(db: Session = Depends(get_db)):
    global _training_running, _last_metrics
    reviewed = db.query(Image).filter(
        Image.review_status.in_(["reviewed", "confirmed_zero"])
    ).count()
    best_pt = MODELS_DIR / "barnacle_seg_best.pt"
    tiles_exist = DATASET_YAML.exists()

    log = {}
    if TRAIN_LOG.exists():
        try:
            log = json.loads(TRAIN_LOG.read_text())
        except Exception:
            pass

    reviewed_at_last_train = log.get("reviewed_at_last_train", 0)
    new_reviewed = max(0, reviewed - reviewed_at_last_train)

    return {
        "reviewed_images": reviewed,
        "new_reviewed_images": new_reviewed,
        "reviewed_at_last_train": reviewed_at_last_train,
        "training_running": _training_running,
        "model_exists": best_pt.exists(),
        "tiles_dataset_exists": tiles_exist,
        "last_metrics": _last_metrics or log.get("metrics"),
        "last_trained_at": log.get("trained_at"),
    }


# ---------------------------------------------------------------------------
# Trigger full training pipeline (background)
# ---------------------------------------------------------------------------

@router.post("/run")
def run_training(
    background_tasks: BackgroundTasks,
    model: str = "yolov8n-seg.pt",
    epochs: int = 100,
    batch: int = 2,
    db: Session = Depends(get_db),
):
    global _training_running
    # Primary guard: check the progress file so the 409 works across uvicorn workers.
    if PROGRESS_FILE.exists():
        try:
            prog = json.loads(PROGRESS_FILE.read_text())
            if prog.get("status") == "running":
                raise HTTPException(status_code=409, detail="Training already running")
        except HTTPException:
            raise
        except Exception:
            pass
    # Secondary guard: fast path for the common single-worker case.
    if _training_running:
        raise HTTPException(status_code=409, detail="Training already running")

    _training_running = True
    background_tasks.add_task(_training_pipeline, model, epochs, batch)
    return {"status": "started", "model": model, "epochs": epochs}


# ---------------------------------------------------------------------------
# Background pipeline: tile prep → train → validate → save metrics
# ---------------------------------------------------------------------------

def _training_pipeline(model: str, epochs: int, batch: int):
    global _training_running, _last_metrics
    import time
    from datetime import datetime

    try:
        # ── Preserve pre-training metrics for before/after comparison ──────
        _prev_run_dirs = _all_run_dirs()
        results_csv = _prev_run_dirs[0] / "results.csv" if _prev_run_dirs else None
        if results_csv and results_csv.exists():
            try:
                shutil.copy2(str(results_csv),
                             str(results_csv.parent / "results_before_retrain.csv"))
                rows: list = []
                with open(results_csv) as _f:
                    rows = list(csv.DictReader(_f))
                if rows:
                    best_row = max(
                        rows,
                        key=lambda r: float(r.get("metrics/mAP50(M)", 0) or 0),
                    )
                    snapshot = {
                        "epoch":      int(best_row.get("epoch", 0)),
                        "mAP50_box":  float(best_row.get("metrics/mAP50(B)", 0) or 0),
                        "mAP50_mask": float(best_row.get("metrics/mAP50(M)", 0) or 0),
                        "precision":  float(best_row.get("metrics/precision(B)", 0) or 0),
                        "recall":     float(best_row.get("metrics/recall(B)", 0) or 0),
                    }
                    METRICS_BEFORE.parent.mkdir(parents=True, exist_ok=True)
                    METRICS_BEFORE.write_text(json.dumps(snapshot, indent=2))
            except Exception as _e:
                print(f"Could not preserve pre-training metrics: {_e}")

        # ── Initialise progress file ───────────────────────────────────────
        PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
        PROGRESS_FILE.write_text(json.dumps({
            "status": "running",
            "current_epoch": 0,
            "total_epochs": epochs,
            "timestamp": datetime.now().isoformat(),
        }))

        # Snapshot reviewed count before training begins so images reviewed during
        # training register as new for the next cycle (not absorbed into the baseline).
        with SessionLocal() as _snap_db:
            _reviewed_at_train_start = _snap_db.query(Image).filter(
                Image.review_status.in_(["reviewed", "confirmed_zero"])
            ).count()

        # Step 1: prepare tiles (regenerate to include any new images)
        print("Step 1/3: Preparing training tiles…")
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "prepare_yolo_tiles.py"), "--force"],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        if result.returncode != 0:
            print("Tile preparation failed:", result.stderr)
            PROGRESS_FILE.write_text(json.dumps({
                "status": "error",
                "message": "Tile preparation failed: " + result.stderr[:500],
                "timestamp": datetime.now().isoformat(),
            }))
            return

        # Step 2: train
        print("Step 2/3: Training YOLOv8-seg…")
        from code.ml.trainer import train_yolov8_seg, validate_yolov8_seg

        t0 = time.time()
        run_name = f"barnacle_seg_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        best_pt = train_yolov8_seg(
            dataset_yaml=DATASET_YAML,
            base_model=model,
            output_name=run_name,
            epochs=epochs,
            batch=batch,
            progress_file=PROGRESS_FILE,
        )
        train_time_s = time.time() - t0

        # Step 3: validate
        print("Step 3/3: Validating…")
        metrics = {}
        if best_pt.exists():
            try:
                metrics = validate_yolov8_seg(best_pt, DATASET_YAML)
            except Exception as e:
                metrics = {"error": str(e)}

        _last_metrics = metrics
        log = {
            "trained_at": datetime.now().isoformat(),
            "model": model,
            "epochs": epochs,
            "train_time_s": train_time_s,
            "metrics": metrics,
            "reviewed_at_last_train": _reviewed_at_train_start,
        }
        TRAIN_LOG.write_text(json.dumps(log, indent=2))
        print("Training complete:", json.dumps(metrics, indent=2))

        # Update progress file: merge last epoch data with "complete" status
        try:
            prog = {}
            if PROGRESS_FILE.exists():
                prog = json.loads(PROGRESS_FILE.read_text())
            prog.update({"status": "complete", "timestamp": datetime.now().isoformat()})
            PROGRESS_FILE.write_text(json.dumps(prog))
        except Exception:
            pass

        # Promote the new best weights so detect.py / predict.py always use the
        # most recently trained checkpoint.
        new_best = MODELS_DIR / run_name / "weights" / "best.pt"
        canonical = MODELS_DIR / "barnacle_seg_best.pt"
        if new_best.exists():
            shutil.copy2(str(new_best), str(canonical))
            print(f"Promoted {new_best} → {canonical}")

    except Exception as exc:
        print(f"Training error: {exc}")
        try:
            PROGRESS_FILE.write_text(json.dumps({
                "status": "error",
                "message": str(exc),
                "timestamp": datetime.now().isoformat(),
            }))
        except Exception:
            pass
    finally:
        _training_running = False


# ---------------------------------------------------------------------------
# Metrics history
# ---------------------------------------------------------------------------

@router.get("/metrics")
def get_metrics():
    result = {}

    # Read train_log.json if present (completed training)
    if TRAIN_LOG.exists():
        try:
            result = json.loads(TRAIN_LOG.read_text())
        except Exception:
            pass

    # Also read live results.csv from the most recent training run
    _run_dirs = _all_run_dirs()
    results_csv = next((d / "results.csv" for d in _run_dirs if (d / "results.csv").exists()), None)
    if results_csv is not None:
        try:
            import csv
            rows = []
            with open(results_csv) as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            if rows:
                result["epochs_completed"] = int(rows[-1].get("epoch", 0))
                # Latest epoch key metrics
                latest = rows[-1]
                result["live_metrics"] = {
                    "epoch": int(latest.get("epoch", 0)),
                    "mAP50_box": float(latest.get("metrics/mAP50(B)", 0) or 0),
                    "mAP50_seg": float(latest.get("metrics/mAP50(M)", 0) or 0),
                    "mAP50_95_seg": float(latest.get("metrics/mAP50-95(M)", 0) or 0),
                    "precision": float(latest.get("metrics/precision(B)", 0) or 0),
                    "recall": float(latest.get("metrics/recall(B)", 0) or 0),
                    "val_seg_loss": float(latest.get("val/seg_loss", 0) or 0),
                }
                result["history"] = [
                    {
                        "epoch": int(r.get("epoch", 0)),
                        "mAP50_seg": float(r.get("metrics/mAP50(M)", 0) or 0),
                        "mAP50_box": float(r.get("metrics/mAP50(B)", 0) or 0),
                    }
                    for r in rows
                ]
        except Exception:
            pass

    if not result:
        return {"metrics": None, "message": "No training run recorded yet"}
    return result


# ---------------------------------------------------------------------------
# Live epoch progress (written per-epoch by the trainer callback)
# ---------------------------------------------------------------------------

@router.get("/progress")
def get_progress():
    """Return current training progress, or {"status": "idle"} when no run is active."""
    if not PROGRESS_FILE.exists():
        return {"status": "idle"}
    try:
        return json.loads(PROGRESS_FILE.read_text())
    except Exception:
        return {"status": "idle"}


# ---------------------------------------------------------------------------
# Pre-training metrics snapshot (before / after comparison)
# ---------------------------------------------------------------------------

@router.get("/metrics-before")
def get_metrics_before():
    """Return best-epoch metrics from the run that preceded the most recent retrain."""
    if not METRICS_BEFORE.exists():
        return {}
    try:
        return json.loads(METRICS_BEFORE.read_text())
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Training artifact images (confusion matrix, PR curve, etc.)
# ---------------------------------------------------------------------------

_SAFE_ARTIFACTS = {
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "results.png",
    # v1 names (single-head YOLO output)
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    # v2 names (newer YOLO splits box / mask curves)
    "BoxPR_curve.png",
    "BoxF1_curve.png",
    "BoxP_curve.png",
    "BoxR_curve.png",
    "MaskPR_curve.png",
    "MaskF1_curve.png",
    "MaskP_curve.png",
    "MaskR_curve.png",
    "labels.jpg",
    "train_batch0.jpg",
    "train_batch1.jpg",
    "train_batch2.jpg",
    "confusion_matrices.jpg",
    "metric_curves.jpg",
}


@router.get("/artifacts/{filename}")
def get_artifact(filename: str):
    if filename not in _SAFE_ARTIFACTS:
        raise HTTPException(status_code=404, detail="Artifact not available")

    # Batch and labels files: generate clean visualizations from tile data
    # rather than serving YOLO's auto-generated versions.
    _BATCH_FILES = {"train_batch0.jpg": 0, "train_batch1.jpg": 1, "train_batch2.jpg": 2}
    if filename in _BATCH_FILES:
        content = _build_batch_image(_BATCH_FILES[filename])
        return Response(content=content, media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache"})
    if filename == "labels.jpg":
        content = _build_labels_image()
        return Response(content=content, media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache"})
    if filename == "confusion_matrices.jpg":
        content = _build_confusion_image()
        return Response(content=content, media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache"})
    if filename == "metric_curves.jpg":
        content = _build_curves_image()
        return Response(content=content, media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache"})

    path = next((d / filename for d in _all_run_dirs() if (d / filename).exists()), None)
    if path is None:
        raise HTTPException(status_code=404, detail=f"{filename} not yet generated")
    media = "image/png" if filename.endswith(".png") else "image/jpeg"
    return Response(content=path.read_bytes(), media_type=media,
                    headers={"Cache-Control": "no-cache"})


@router.get("/artifacts")
def list_artifacts():
    """Return which artifact files are currently available."""
    _FALLBACK_DIRS = _all_run_dirs()
    _TILE_GENERATED = {"train_batch0.jpg", "train_batch1.jpg", "train_batch2.jpg", "labels.jpg"}
    # Individual PNGs folded into composite cards (confusion_matrices.jpg / metric_curves.jpg)
    _DIAGNOSTIC_PNGS = {
        "confusion_matrix.png", "confusion_matrix_normalized.png",
        "PR_curve.png", "F1_curve.png", "P_curve.png", "R_curve.png",
        "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png",
        "MaskPR_curve.png", "MaskF1_curve.png", "MaskP_curve.png", "MaskR_curve.png",
    }
    tiles_exist = (TILES_DIR / "images" / "train").exists()
    available = []
    confusion_added = False
    curves_added = False
    for f in _SAFE_ARTIFACTS:
        if f in _DIAGNOSTIC_PNGS:
            if not confusion_added and f in {"confusion_matrix.png", "confusion_matrix_normalized.png"}:
                if any((d / f).exists() for d in _FALLBACK_DIRS):
                    available.append("confusion_matrices.jpg")
                    confusion_added = True
            elif not curves_added and f not in {"confusion_matrix.png", "confusion_matrix_normalized.png"}:
                if any((d / f).exists() for d in _FALLBACK_DIRS):
                    available.append("metric_curves.jpg")
                    curves_added = True
        elif f in {"confusion_matrices.jpg", "metric_curves.jpg"}:
            pass  # handled via _DIAGNOSTIC_PNGS loop above
        elif f in _TILE_GENERATED:
            if tiles_exist:
                available.append(f)
        elif any((d / f).exists() for d in _FALLBACK_DIRS):
            available.append(f)
    return {"available": sorted(available)}


# ---------------------------------------------------------------------------
# Epoch learning-curve SVG (generated from results.csv)
# ---------------------------------------------------------------------------

@router.get("/epoch-plot.svg")
def epoch_plot():
    _run_dirs = _all_run_dirs()
    results_csv = next((d / "results.csv" for d in _run_dirs if (d / "results.csv").exists()), None)
    if results_csv is None:
        raise HTTPException(status_code=404, detail="No training results yet")

    rows = []
    with open(results_csv) as f:
        for r in csv.DictReader(f):
            rows.append({
                "epoch": int(r.get("epoch", 0)),
                "seg": float(r.get("metrics/mAP50(M)", 0) or 0),
                "box": float(r.get("metrics/mAP50(B)", 0) or 0),
                "val_loss": float(r.get("val/seg_loss", 0) or 0),
            })

    if not rows:
        raise HTTPException(status_code=404, detail="No rows in results.csv")

    W, H = 560, 300
    PAD = {"t": 20, "r": 20, "b": 50, "l": 55}
    pw = W - PAD["l"] - PAD["r"]
    ph = H - PAD["t"] - PAD["b"]

    max_epoch = max(r["epoch"] for r in rows)
    max_epoch = max(max_epoch, 1)
    max_y = max(max(r["seg"] for r in rows), max(r["box"] for r in rows), 0.01)
    max_y = min(1.0, max_y * 1.15)  # leave 15% headroom

    def ex(e): return PAD["l"] + e / max_epoch * pw
    def ey(v): return PAD["t"] + ph - v / max_y * ph

    def polyline(key, color):
        pts = " ".join(f"{ex(r['epoch']):.1f},{ey(r[key]):.1f}" for r in rows)
        return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'

    # Grid lines
    grid = ""
    for v in [0.2, 0.4, 0.6, 0.8, 1.0]:
        if v > max_y: continue
        y = ey(v)
        grid += f'<line x1="{PAD["l"]}" y1="{y:.1f}" x2="{W - PAD["r"]}" y2="{y:.1f}" stroke="#2a3a5e" stroke-width="1"/>'
        grid += f'<text x="{PAD["l"] - 5}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#8899aa">{v:.1f}</text>'

    # Epoch axis ticks
    ticks = ""
    step = max(1, max_epoch // 10)
    for e in range(0, max_epoch + 1, step):
        x = ex(e)
        ticks += f'<line x1="{x:.1f}" y1="{H - PAD["b"]}" x2="{x:.1f}" y2="{H - PAD["b"] + 4}" stroke="#8899aa"/>'
        ticks += f'<text x="{x:.1f}" y="{H - PAD["b"] + 16}" text-anchor="middle" font-size="10" fill="#8899aa">{e}</text>'

    # Axes
    axes = (
        f'<line x1="{PAD["l"]}" y1="{PAD["t"]}" x2="{PAD["l"]}" y2="{H - PAD["b"]}" stroke="#8899aa" stroke-width="1"/>'
        f'<line x1="{PAD["l"]}" y1="{H - PAD["b"]}" x2="{W - PAD["r"]}" y2="{H - PAD["b"]}" stroke="#8899aa" stroke-width="1"/>'
    )

    # Legend
    legend = (
        f'<rect x="{PAD["l"] + 8}" y="{PAD["t"] + 8}" width="12" height="3" fill="#0072b2"/>'
        f'<text x="{PAD["l"] + 24}" y="{PAD["t"] + 13}" font-size="11" fill="#e0e0e0">mAP50 seg</text>'
        f'<rect x="{PAD["l"] + 110}" y="{PAD["t"] + 8}" width="12" height="3" fill="#e69f00"/>'
        f'<text x="{PAD["l"] + 126}" y="{PAD["t"] + 13}" font-size="11" fill="#e0e0e0">mAP50 box</text>'
    )

    # Axis labels
    labels = (
        f'<text x="{W // 2}" y="{H - 6}" text-anchor="middle" font-size="11" fill="#8899aa">Epoch</text>'
        f'<text x="12" y="{H // 2}" text-anchor="middle" font-size="11" fill="#8899aa" '
        f'transform="rotate(-90, 12, {H // 2})">mAP50</text>'
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" style="background:#1a1a2e;border-radius:8px">
{grid}{ticks}{axes}
{polyline('seg', '#0072b2')}
{polyline('box', '#e69f00')}
{legend}{labels}
</svg>"""

    return Response(content=svg, media_type="image/svg+xml",
                    headers={"Cache-Control": "no-cache"})
