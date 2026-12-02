"""
make_species_contact_sheets.py

Generates readable diagnostic contact sheets for the 48 px species classifier
(ResNet-18 at models/species_classifier/best_crop48px.pth).

Output directory: data/species_classifier_diagnostics/readable/

Each sheet shows barnacle pairs (close view + context view) with a legible
caption strip.  Categories:
  a. High-confidence disagreements: human=white, model=dark  (top 60 by confidence)
  b. High-confidence disagreements: human=dark,  model=white (top 60 by confidence)
  c. Low-confidence cases (model near 50/50)                 (60 examples)
  d. Confident agreements: 20 white + 20 dark               (reference)

Usage
-----
  .venv/bin/python scripts/make_species_contact_sheets.py

Constraints honoured
--------------------
  CPU only; OMP/MKL threads capped at 6.  Does NOT modify any existing file.
"""

from __future__ import annotations

import csv
import os
import sys
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

# --- Thread caps (before importing torch / numpy) ----------------------------
os.environ.setdefault("OMP_NUM_THREADS",     "6")
os.environ.setdefault("MKL_NUM_THREADS",     "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS","6")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "6")

import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as tv_models
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw, ImageFont
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from code.data.database import SessionLocal

# =============================================================================
# Constants
# =============================================================================

VAL_PLATES  = {"1B010N", "1B08N", "1B17N"}
SPECIES_MAP = {1: 0, 2: 1}          # species_id → class
CLASS_NAMES = {0: "white", 1: "dark"}

MODEL_PATH  = ROOT / "models/species_classifier/best_crop48px.pth"
CROP_HALF   = 24           # 48 px source crop
MODEL_INPUT = 64           # CNN expects 64×64

OUT_DIR = ROOT / "data/species_classifier_diagnostics/readable"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Layout
DISPLAY_SIZE  = 256    # px each view is rendered at
CLOSE_SRC     = 64     # source pixels for close view  → 4× upscale
CONTEXT_SRC   = 192    # source pixels for context view → ~1.33× upscale
CAPTION_H     = 60     # height of caption strip (px)
VIEW_GAP      = 14     # horizontal gap between close and context
CELL_PAD_H    = 20     # horizontal padding between cells
CELL_PAD_V    = 20     # vertical padding between cells
PAGE_MARGIN   = 32     # outer page margin
N_COLS        = 4
N_ROWS        = 5
CELLS_PER_PAGE = N_COLS * N_ROWS

FONT_PATH     = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_SIZE_CAP = 17     # main caption font
FONT_SIZE_SUB = 14     # secondary info

# Colours (RGB)
PAGE_BG        = (230, 230, 230)
CAPTION_BG_OK  = (30, 70, 30)      # dark green: agreement
CAPTION_BG_ERR = (90, 20, 20)      # dark red:   disagreement
CAPTION_BG_LOW = (40, 40, 90)      # dark blue:  low confidence
CAPTION_BG_REF = (40, 60, 80)      # dark slate: reference
TEXT_COLOR     = (255, 255, 255)
RING_COLOR     = (255, 220, 0)     # yellow ring on context view
RING_RADIUS    = 26                # radius of marker ring (display px)
RING_WIDTH     = 2                 # line width

# ImageNet normalisation
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# =============================================================================
# 1. Database
# =============================================================================

def load_val_annotations() -> list[dict]:
    """Return every validation annotation with its database id."""
    db = SessionLocal()
    try:
        plate_list = "','".join(sorted(VAL_PLATES))
        rows = db.execute(text(
            f"SELECT a.id, i.plate_id, i.filename, a.x_px, a.y_px, a.species_id "
            f"FROM annotations a "
            f"JOIN images i ON a.image_id = i.id "
            f"WHERE a.species_id IS NOT NULL "
            f"  AND i.plate_id IN ('{plate_list}') "
            f"ORDER BY i.plate_id, a.id"
        )).fetchall()
    finally:
        db.close()

    result = []
    for ann_id, plate_id, filename, x_px, y_px, species_id in rows:
        cls = SPECIES_MAP.get(int(species_id))
        if cls is None:
            continue
        result.append(dict(
            ann_id=int(ann_id),
            plate_id=plate_id,
            filename=filename,
            x_px=float(x_px),
            y_px=float(y_px),
            human_cls=cls,
            human_label=CLASS_NAMES[cls],
        ))
    print(f"  Loaded {len(result)} validation annotations across plates "
          f"{sorted({r['plate_id'] for r in result})}")
    return result


# =============================================================================
# 2. Model
# =============================================================================

def build_model() -> nn.Module:
    m = tv_models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


def load_model() -> nn.Module:
    m = build_model()
    state = torch.load(str(MODEL_PATH), map_location="cpu")
    m.load_state_dict(state)
    m.eval()
    print(f"  Model loaded from {MODEL_PATH}")
    return m


# =============================================================================
# 3. Crop extraction & inference
# =============================================================================

def safe_crop(img_bgr: np.ndarray, cx: float, cy: float,
              half: int, pad_color: tuple = (128, 128, 128)) -> np.ndarray:
    """Extract a (2*half × 2*half) crop from img_bgr, padding if near edge."""
    h, w = img_bgr.shape[:2]
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x1 = x0 + 2 * half
    y1 = y0 + 2 * half

    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        return img_bgr[y0:y1, x0:x1].copy()

    # Needs padding
    out = np.full((2 * half, 2 * half, 3), pad_color, dtype=np.uint8)
    # Clamp to image bounds
    sx0 = max(x0, 0); sy0 = max(y0, 0)
    sx1 = min(x1, w);  sy1 = min(y1, h)
    dx0 = sx0 - x0;    dy0 = sy0 - y0
    dx1 = dx0 + (sx1 - sx0); dy1 = dy0 + (sy1 - sy0)
    if sx1 > sx0 and sy1 > sy0:
        out[dy0:dy1, dx0:dx1] = img_bgr[sy0:sy1, sx0:sx1]
    return out


def to_tensor(crop_rgb: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 RGB → normalised (3, H, W) float tensor."""
    t = torch.from_numpy(crop_rgb).float().div(255.0).permute(2, 0, 1)
    return (t - torch.tensor(IMAGENET_MEAN)[:, None, None]) / \
               torch.tensor(IMAGENET_STD)[:, None, None]


class InferDataset(Dataset):
    def __init__(self, crops_rgb: list[np.ndarray]):
        self.crops = crops_rgb

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, idx):
        return to_tensor(self.crops[idx])


def run_inference(model: nn.Module, annots: list[dict],
                  plate_imgs: dict[str, np.ndarray]) -> list[dict]:
    """
    For each annotation, extract 48px crop, infer species, return enriched dicts.
    Returns list of dicts with added keys: model_cls, model_label, model_conf, prob_dark.
    Skips annotations whose image is unavailable.
    """
    # Group by plate to avoid reloading
    by_plate: dict[str, list[int]] = defaultdict(list)
    for i, ann in enumerate(annots):
        by_plate[ann['plate_id']].append(i)

    results = [None] * len(annots)
    total_ok = 0

    for plate_id, indices in sorted(by_plate.items()):
        img_bgr = plate_imgs.get(plate_id)
        if img_bgr is None:
            print(f"  WARNING: no image for {plate_id}; skipping {len(indices)} dots")
            continue

        # Build crops
        crops_rgb: list[np.ndarray] = []
        ok_indices: list[int] = []
        for i in indices:
            ann = annots[i]
            crop_bgr = safe_crop(img_bgr, ann['x_px'], ann['y_px'], CROP_HALF)
            # Resize to MODEL_INPUT
            crop_bgr = cv2.resize(crop_bgr, (MODEL_INPUT, MODEL_INPUT),
                                  interpolation=cv2.INTER_LINEAR)
            crop_rgb = crop_bgr[:, :, ::-1].copy()
            crops_rgb.append(crop_rgb)
            ok_indices.append(i)

        if not crops_rgb:
            continue

        ds = InferDataset(crops_rgb)
        dl = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0)

        all_probs: list[np.ndarray] = []
        with torch.no_grad():
            for batch in dl:
                logits = model(batch)
                probs = torch.softmax(logits, dim=1).numpy()
                all_probs.append(probs)
        probs_arr = np.concatenate(all_probs, axis=0)   # (N, 2)

        pred_cls  = probs_arr.argmax(axis=1)
        prob_dark = probs_arr[:, 1]
        # Confidence = max prob
        conf      = probs_arr.max(axis=1)

        for li, i in enumerate(ok_indices):
            ann = annots[i].copy()
            mc  = int(pred_cls[li])
            ann['model_cls']   = mc
            ann['model_label'] = CLASS_NAMES[mc]
            ann['prob_dark']   = float(prob_dark[li])
            ann['model_conf']  = float(conf[li])
            results[i] = ann
            total_ok += 1

        print(f"  {plate_id}: {len(ok_indices)} dots inferred")

    # Filter out None (no image)
    valid = [r for r in results if r is not None]
    print(f"  Total inferred: {total_ok} / {len(annots)}")
    return valid


# =============================================================================
# 4. Case selection with plate spreading
# =============================================================================

def spread_across_plates(candidates: list[dict], n: int,
                          sort_key: str, reverse: bool = True) -> list[dict]:
    """
    Select up to n cases from candidates while spreading across plates.
    Within each plate, candidates are ordered by sort_key.
    Uses round-robin interleaving.
    Returns the selected cases in interleaved order.
    """
    by_plate: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        by_plate[c['plate_id']].append(c)

    # Sort each plate's list
    for plate in by_plate:
        by_plate[plate].sort(key=lambda x: x[sort_key], reverse=reverse)

    plate_iters = {p: iter(lst) for p, lst in sorted(by_plate.items())}
    plate_names = sorted(by_plate.keys())

    selected: list[dict] = []
    exhausted = set()
    while len(selected) < n and len(exhausted) < len(plate_names):
        for p in plate_names:
            if p in exhausted:
                continue
            try:
                selected.append(next(plate_iters[p]))
            except StopIteration:
                exhausted.add(p)
            if len(selected) >= n:
                break

    # Report plate distribution
    dist = defaultdict(int)
    for s in selected:
        dist[s['plate_id']] += 1
    print(f"    Plate distribution: {dict(sorted(dist.items()))}")
    return selected[:n]


# =============================================================================
# 5. Rendering utilities
# =============================================================================

def load_font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        # Fallback to Helvetica
        for path in ["/System/Library/Fonts/Helvetica.ttc",
                     "/System/Library/Fonts/Geneva.ttf"]:
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
        raise RuntimeError("Could not load any TrueType font")


def bgr_crop_to_pil(img_bgr: np.ndarray, cx: float, cy: float,
                    src_half: int, dst_size: int) -> Image.Image:
    """Extract src crop from img_bgr (centered on cx,cy), upsample to dst_size."""
    crop_bgr = safe_crop(img_bgr, cx, cy, src_half)
    crop_rgb = crop_bgr[:, :, ::-1].copy()
    pil = Image.fromarray(crop_rgb, mode='RGB')
    # LANCZOS for high-quality upscaling (or gentle downscaling if src > dst)
    pil = pil.resize((dst_size, dst_size), Image.LANCZOS)
    return pil


def draw_ring_marker(img_pil: Image.Image, cx: int, cy: int,
                     radius: int = RING_RADIUS, width: int = RING_WIDTH,
                     color: tuple = RING_COLOR) -> Image.Image:
    """Draw a thin ring on img_pil (in-place draw, returns same image)."""
    draw = ImageDraw.Draw(img_pil)
    bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
    draw.ellipse(bbox, outline=color, width=width)
    return img_pil


def make_cell(img_bgr: np.ndarray, cx: float, cy: float,
              caption_lines: list[str],
              caption_bg: tuple, font_cap: ImageFont.FreeTypeFont,
              font_sub: ImageFont.FreeTypeFont) -> Image.Image:
    """
    Build a single cell: caption strip on top, then [close view | context view].
    Returns a PIL Image.
    """
    cell_w = DISPLAY_SIZE + VIEW_GAP + DISPLAY_SIZE
    cell_h = CAPTION_H + DISPLAY_SIZE

    cell = Image.new('RGB', (cell_w, cell_h), PAGE_BG)

    # --- Caption strip ---
    cap = Image.new('RGB', (cell_w, CAPTION_H), caption_bg)
    draw = ImageDraw.Draw(cap)

    # Line 1: main info (human / model / confidence)
    line1 = caption_lines[0] if len(caption_lines) > 0 else ""
    # Line 2: plate + coordinates
    line2 = caption_lines[1] if len(caption_lines) > 1 else ""

    # Draw line 1
    draw.text((6, 4), line1, font=font_cap, fill=TEXT_COLOR)
    # Draw line 2
    draw.text((6, 4 + FONT_SIZE_CAP + 4), line2, font=font_sub, fill=(210, 210, 210))

    cell.paste(cap, (0, 0))

    # --- Close view (64px → 256px, 4× upscale) ---
    close_half = CLOSE_SRC // 2
    close_pil = bgr_crop_to_pil(img_bgr, cx, cy, close_half, DISPLAY_SIZE)
    cell.paste(close_pil, (0, CAPTION_H))

    # --- Context view (192px → 256px, ~1.33× upscale) ---
    ctx_half = CONTEXT_SRC // 2
    ctx_pil  = bgr_crop_to_pil(img_bgr, cx, cy, ctx_half, DISPLAY_SIZE)
    # Draw marker ring at centre of context view
    draw_ring_marker(ctx_pil, DISPLAY_SIZE // 2, DISPLAY_SIZE // 2)
    cell.paste(ctx_pil, (DISPLAY_SIZE + VIEW_GAP, CAPTION_H))

    return cell


def make_page(cells: list[Image.Image], page_title: str,
              font_title: ImageFont.FreeTypeFont) -> Image.Image:
    """Assemble up to CELLS_PER_PAGE cells into a grid page."""
    n = len(cells)
    cell_w = cells[0].width
    cell_h = cells[0].height

    n_cols = min(N_COLS, n)
    n_rows = (n + n_cols - 1) // n_cols

    title_h = 40
    page_w = PAGE_MARGIN + n_cols * (cell_w + CELL_PAD_H) - CELL_PAD_H + PAGE_MARGIN
    page_h = PAGE_MARGIN + title_h + n_rows * (cell_h + CELL_PAD_V) - CELL_PAD_V + PAGE_MARGIN

    page = Image.new('RGB', (page_w, page_h), PAGE_BG)
    draw = ImageDraw.Draw(page)

    # Page title
    draw.text((PAGE_MARGIN, PAGE_MARGIN), page_title, font=font_title,
              fill=(30, 30, 30))

    # Paste cells
    for i, cell in enumerate(cells):
        col = i % n_cols
        row = i // n_cols
        x = PAGE_MARGIN + col * (cell_w + CELL_PAD_H)
        y = PAGE_MARGIN + title_h + row * (cell_h + CELL_PAD_V)
        page.paste(cell, (x, y))

    return page


# =============================================================================
# 6. Sheet generation for one category
# =============================================================================

def generate_sheets(cases: list[dict],
                    plate_imgs: dict[str, np.ndarray],
                    category_prefix: str,
                    category_title: str,
                    caption_bg: tuple,
                    font_cap: ImageFont.FreeTypeFont,
                    font_sub: ImageFont.FreeTypeFont,
                    font_title: ImageFont.FreeTypeFont) -> list[tuple[Path, int, int]]:
    """
    Generate contact sheet PNG files for the given cases.
    Returns list of (path, width, height) tuples.
    """
    pages_info: list[tuple[Path, int, int]] = []
    total = len(cases)
    n_pages = (total + CELLS_PER_PAGE - 1) // CELLS_PER_PAGE

    for pg in range(n_pages):
        batch = cases[pg * CELLS_PER_PAGE : (pg + 1) * CELLS_PER_PAGE]
        cells: list[Image.Image] = []

        for case in batch:
            plate_id = case['plate_id']
            img_bgr  = plate_imgs.get(plate_id)
            if img_bgr is None:
                # Create a blank placeholder cell
                cell_w = DISPLAY_SIZE + VIEW_GAP + DISPLAY_SIZE
                cell_h = CAPTION_H + DISPLAY_SIZE
                cells.append(Image.new('RGB', (cell_w, cell_h), (100, 100, 100)))
                continue

            hl = case['human_label']
            ml = case['model_label']
            mc = f"{case['model_conf']:.2f}"
            line1 = f"Human: {hl}   Model: {ml}   Conf: {mc}"
            line2 = f"Plate: {plate_id}   x={int(case['x_px'])}  y={int(case['y_px'])}"

            cell = make_cell(
                img_bgr=img_bgr,
                cx=case['x_px'],
                cy=case['y_px'],
                caption_lines=[line1, line2],
                caption_bg=caption_bg,
                font_cap=font_cap,
                font_sub=font_sub,
            )
            cells.append(cell)

        page_title = f"{category_title}  —  page {pg+1}/{n_pages}  ({total} total)"
        page = make_page(cells, page_title, font_title)
        out_path = OUT_DIR / f"{category_prefix}_page{pg+1:02d}.png"
        # Save at full resolution — no downscaling
        page.save(str(out_path), format='PNG', optimize=False)
        pages_info.append((out_path, page.width, page.height))
        print(f"  Saved: {out_path}  ({page.width}×{page.height} px, "
              f"{out_path.stat().st_size // 1024} KB)")

    return pages_info


# =============================================================================
# 7. CSV output
# =============================================================================

def write_all_predictions_csv(all_preds: list[dict], out_path: Path) -> None:
    fieldnames = ['ann_id', 'plate_id', 'filename', 'x_px', 'y_px',
                  'human_cls', 'human_label', 'model_cls', 'model_label',
                  'prob_dark', 'model_conf']
    with open(out_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        w.writerows(all_preds)
    print(f"  All-predictions CSV: {out_path}  ({len(all_preds)} rows)")


def write_cases_csv(all_case_entries: list[dict], out_path: Path) -> None:
    fieldnames = ['category', 'page', 'position', 'plate_id', 'x_px', 'y_px',
                  'human_label', 'model_label', 'model_conf', 'ann_id']
    with open(out_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_case_entries)
    print(f"  Cases CSV: {out_path}  ({len(all_case_entries)} rows)")


# =============================================================================
# 8. Visual sanity check
# =============================================================================

def check_page(path: Path) -> None:
    """Open and report basic facts about a saved page."""
    img = Image.open(str(path))
    w, h = img.size
    # Sample some pixels from the caption area of the first cell to check colours
    # Caption starts at (PAGE_MARGIN, PAGE_MARGIN + 40)
    # Sample the page background corner
    corner = img.getpixel((4, 4))
    # Sample centre of first close view
    view_x = PAGE_MARGIN + DISPLAY_SIZE // 2
    view_y = PAGE_MARGIN + 40 + CAPTION_H + DISPLAY_SIZE // 2
    view_px = img.getpixel((view_x, view_y))
    print(f"  CHECK {path.name}: {w}×{h}px  "
          f"corner_rgb={corner}  first_close_centre_rgb={view_px}")
    # Verify it doesn't look like all-blue (BGR swap symptom)
    r, g, b = view_px[:3]
    if b > r + 60 and b > g + 60:
        print("  WARNING: image looks very blue — possible BGR/RGB swap!")
    img.close()


# =============================================================================
# 9. Main
# =============================================================================

def main() -> None:
    print("=" * 70)
    print("make_species_contact_sheets.py")
    print("=" * 70)

    # --- Fonts ---
    print("\n--- Loading fonts ---")
    font_cap   = load_font(FONT_SIZE_CAP)
    font_sub   = load_font(FONT_SIZE_SUB)
    font_title = load_font(FONT_SIZE_CAP + 2)
    print(f"  Font: {FONT_PATH}")

    # --- Annotations ---
    print("\n--- Loading annotations ---")
    annots = load_val_annotations()
    if not annots:
        raise RuntimeError("No validation annotations found!")

    # --- Plate images ---
    print("\n--- Loading plate images ---")
    # Collect unique filenames needed
    fn_by_plate: dict[str, str] = {}
    for a in annots:
        fn_by_plate[a['plate_id']] = a['filename']

    plate_imgs: dict[str, np.ndarray] = {}
    for plate_id, filename in sorted(fn_by_plate.items()):
        img_path = ROOT / "images" / filename
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"  WARNING: could not read {img_path}")
        else:
            h, w = img_bgr.shape[:2]
            print(f"  {filename}: {w}×{h} px")
        plate_imgs[plate_id] = img_bgr   # may be None

    # --- Model ---
    print("\n--- Loading model ---")
    model = load_model()

    # --- Inference ---
    print("\n--- Running inference ---")
    all_preds = run_inference(model, annots, plate_imgs)

    # --- Write all-predictions CSV ---
    all_preds_csv = OUT_DIR / "all_predictions.csv"
    write_all_predictions_csv(all_preds, all_preds_csv)

    # --- Disagreement statistics ---
    print("\n--- Disagreement statistics ---")
    agreements    = [p for p in all_preds if p['human_cls'] == p['model_cls']]
    disagreements = [p for p in all_preds if p['human_cls'] != p['model_cls']]
    white_as_dark = [p for p in disagreements
                     if p['human_cls'] == 0 and p['model_cls'] == 1]
    dark_as_white = [p for p in disagreements
                     if p['human_cls'] == 1 and p['model_cls'] == 0]

    total = len(all_preds)
    print(f"  Total dots inferred: {total}")
    print(f"  Agreements:          {len(agreements)} ({100*len(agreements)/total:.1f}%)")
    print(f"  Disagreements:       {len(disagreements)} ({100*len(disagreements)/total:.1f}%)")
    print(f"    human=white, model=dark: {len(white_as_dark)}")
    print(f"    human=dark,  model=white: {len(dark_as_white)}")

    # Per plate
    for plate_id in sorted(VAL_PLATES):
        sub = [p for p in all_preds if p['plate_id'] == plate_id]
        sub_dis = [p for p in sub if p['human_cls'] != p['model_cls']]
        sub_wad = [p for p in sub_dis if p['human_cls'] == 0]
        sub_daw = [p for p in sub_dis if p['human_cls'] == 1]
        print(f"  Plate {plate_id}: total={len(sub)}  disagree={len(sub_dis)} "
              f"  (w→d={len(sub_wad)}, d→w={len(sub_daw)})")

    # --- Case selection ---
    print("\n--- Selecting cases ---")
    N_SELECT = 60
    N_REF    = 20   # per class for reference

    # Category a: human=white, model=dark → sort by model_conf descending
    print(f"  Cat a: human=white, model=dark  ({len(white_as_dark)} candidates)")
    cat_a = spread_across_plates(white_as_dark, N_SELECT, 'model_conf', reverse=True)

    # Category b: human=dark, model=white → sort by model_conf descending
    print(f"  Cat b: human=dark, model=white  ({len(dark_as_white)} candidates)")
    cat_b = spread_across_plates(dark_as_white, N_SELECT, 'model_conf', reverse=True)

    # Category c: low confidence (model near 50/50) → sort by model_conf ascending
    # Use absolute distance from 0.5 on prob_dark
    for p in all_preds:
        p['_dist_from_half'] = abs(p['prob_dark'] - 0.5)
    low_conf = sorted(all_preds, key=lambda x: x['_dist_from_half'])
    print(f"  Cat c: low confidence — using distance from 0.5")
    # Spread across plates by ascending dist_from_half
    cat_c = spread_across_plates(low_conf, N_SELECT, '_dist_from_half', reverse=False)

    # Category d: confident agreements — 20 white, 20 dark
    white_agree = [p for p in agreements if p['human_cls'] == 0]
    dark_agree  = [p for p in agreements if p['human_cls'] == 1]
    print(f"  Cat d: ref white agreements ({len(white_agree)} candidates)")
    cat_d_white = spread_across_plates(white_agree, N_REF, 'model_conf', reverse=True)
    print(f"  Cat d: ref dark  agreements ({len(dark_agree)} candidates)")
    cat_d_dark  = spread_across_plates(dark_agree,  N_REF, 'model_conf', reverse=True)
    # Interleave white and dark for variety
    cat_d: list[dict] = []
    for w, d in zip(cat_d_white, cat_d_dark):
        cat_d.append(w); cat_d.append(d)

    # --- Generate sheets ---
    all_case_entries: list[dict] = []
    all_pages_info:   list[tuple] = []

    def register_cases(cases: list[dict], category_name: str) -> None:
        for i, case in enumerate(cases):
            page     = i // CELLS_PER_PAGE + 1
            position = i % CELLS_PER_PAGE + 1
            all_case_entries.append(dict(
                category=category_name,
                page=page,
                position=position,
                plate_id=case['plate_id'],
                x_px=int(case['x_px']),
                y_px=int(case['y_px']),
                human_label=case['human_label'],
                model_label=case['model_label'],
                model_conf=f"{case['model_conf']:.4f}",
                ann_id=case['ann_id'],
            ))

    print("\n--- Generating category a: human=white, model=dark ---")
    info = generate_sheets(
        cat_a, plate_imgs,
        "a_white_as_dark",
        "DISAGREEMENT: Human=white, Model=dark  (top 60 by confidence)",
        CAPTION_BG_ERR,
        font_cap, font_sub, font_title,
    )
    all_pages_info.extend(info)
    register_cases(cat_a, "a_white_as_dark")

    print("\n--- Generating category b: human=dark, model=white ---")
    info = generate_sheets(
        cat_b, plate_imgs,
        "b_dark_as_white",
        "DISAGREEMENT: Human=dark, Model=white  (top 60 by confidence)",
        CAPTION_BG_ERR,
        font_cap, font_sub, font_title,
    )
    all_pages_info.extend(info)
    register_cases(cat_b, "b_dark_as_white")

    print("\n--- Generating category c: low confidence ---")
    info = generate_sheets(
        cat_c, plate_imgs,
        "c_low_confidence",
        "LOW CONFIDENCE: model near 50/50  (60 examples by ascending confidence)",
        CAPTION_BG_LOW,
        font_cap, font_sub, font_title,
    )
    all_pages_info.extend(info)
    register_cases(cat_c, "c_low_confidence")

    print("\n--- Generating category d: confident agreements (reference) ---")
    info = generate_sheets(
        cat_d, plate_imgs,
        "d_reference_agreements",
        "REFERENCE: Confident agreements  (20 white + 20 dark interleaved)",
        CAPTION_BG_OK,
        font_cap, font_sub, font_title,
    )
    all_pages_info.extend(info)
    register_cases(cat_d, "d_reference_agreements")

    # --- CSVs ---
    print("\n--- Writing CSVs ---")
    cases_csv = OUT_DIR / "cases.csv"
    write_cases_csv(all_case_entries, cases_csv)

    # --- Visual sanity check ---
    print("\n--- Sanity checks (opening one page from each category) ---")
    # Find first page of each category by prefix
    for prefix in ["a_white_as_dark", "b_dark_as_white",
                   "c_low_confidence", "d_reference_agreements"]:
        pages = sorted(OUT_DIR.glob(f"{prefix}_page*.png"))
        if pages:
            check_page(pages[0])

    # --- Final summary ---
    print("\n" + "=" * 70)
    print("Summary of output files")
    print("=" * 70)
    all_files = sorted(OUT_DIR.iterdir())
    for f in all_files:
        if f.suffix in ('.png', '.csv'):
            size_kb = f.stat().st_size // 1024
            if f.suffix == '.png':
                try:
                    img = Image.open(str(f))
                    dims = f"{img.width}×{img.height}"
                    img.close()
                except Exception:
                    dims = "?"
                print(f"  {f.name:50s}  {dims:>12}  {size_kb:>6} KB")
            else:
                # Count rows in CSV
                with open(str(f), newline='') as fh:
                    nrows = sum(1 for _ in fh) - 1  # minus header
                print(f"  {f.name:50s}  {nrows:>5} rows  {size_kb:>6} KB")

    print("\nDisagreement summary:")
    print(f"  human=white, model=dark:  {len(white_as_dark):>6} total")
    print(f"  human=dark,  model=white: {len(dark_as_white):>6} total")
    print(f"  total disagreements:      {len(disagreements):>6}")
    print(f"  total agreements:         {len(agreements):>6}")
    print(f"  total dots:               {total:>6}")
    print(f"  overall accuracy:         {100*len(agreements)/total:.2f}%")

    print("\nDone.")


if __name__ == "__main__":
    main()
