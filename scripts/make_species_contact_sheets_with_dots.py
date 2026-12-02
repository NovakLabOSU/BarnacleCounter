"""
make_species_contact_sheets_with_dots.py
─────────────────────────────────────────
Re-generates the 220-case species diagnostic contact sheets, adding a third
panel that shows the same context window cut from the _dots.jpg image so the
annotator can see exactly what colour dot they drew.

Changes vs. make_species_contact_sheets.py
  • Third panel: context window from the _dots.jpg, with same ring marker.
  • Close view: 96 px of source at ~2.67× (instead of 64 px × 4×) for
    sharpness, since barnacles are only ~20-30 px across.
  • Caption: adds "dot=<colour>" from the independent dot-colour audit.
  • Cases: read from the existing cases.csv (no model re-inference needed).
  • Output dir: data/species_classifier_diagnostics/readable_with_dots/

Usage
-----
  .venv/bin/python scripts/make_species_contact_sheets_with_dots.py

Constraints
-----------
  CPU only; does NOT modify any existing file.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS",        "6")
os.environ.setdefault("MKL_NUM_THREADS",        "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS",   "6")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "6")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT      = Path(__file__).resolve().parent.parent
IMAGES    = ROOT / "images"
DIAG_DIR  = ROOT / "data" / "species_classifier_diagnostics"
CASES_CSV = DIAG_DIR / "readable" / "cases.csv"
AUDIT_CSV = DIAG_DIR / "dot_colour_audit.csv"
OUT_DIR   = DIAG_DIR / "readable_with_dots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Layout constants
# =============================================================================
DISPLAY_SIZE = 256       # each panel is rendered at this size (px)
CLOSE_SRC    = 96        # source pixels for close view → 256/96 ≈ 2.67× upscale
CONTEXT_SRC  = 192       # source pixels for context view → ~1.33× upscale
CAPTION_H    = 70        # height of caption strip (taller to fit extra line)
VIEW_GAP     = 10        # gap between panels
CELL_PAD_H   = 18
CELL_PAD_V   = 18
PAGE_MARGIN  = 30
N_COLS       = 4
N_ROWS       = 5
CELLS_PER_PAGE = N_COLS * N_ROWS

FONT_PATH     = "/System/Library/Fonts/Supplemental/Arial.ttf"
FONT_SIZE_CAP = 16
FONT_SIZE_SUB = 13

PAGE_BG        = (230, 230, 230)
CAPTION_BG_ERR = (90, 20, 20)    # dark red: disagreement
CAPTION_BG_LOW = (40, 40, 90)    # dark blue: low confidence
CAPTION_BG_OK  = (30, 70, 30)    # dark green: agreement
TEXT_COLOR     = (255, 255, 255)
RING_COLOR     = (255, 220, 0)   # yellow ring on context views
RING_RADIUS    = 26
RING_WIDTH     = 2


# =============================================================================
# Font
# =============================================================================

def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in [FONT_PATH,
                 "/System/Library/Fonts/Helvetica.ttc",
                 "/System/Library/Fonts/Geneva.ttf"]:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    raise RuntimeError("No TrueType font found")


# =============================================================================
# Image helpers
# =============================================================================

def safe_crop(img_bgr: np.ndarray, cx: float, cy: float,
              half: int, pad_color: tuple = (128, 128, 128)) -> np.ndarray:
    """Extract (2*half × 2*half) crop; pad if near edge."""
    H, W = img_bgr.shape[:2]
    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x1 = x0 + 2 * half
    y1 = y0 + 2 * half
    if x0 >= 0 and y0 >= 0 and x1 <= W and y1 <= H:
        return img_bgr[y0:y1, x0:x1].copy()
    out = np.full((2 * half, 2 * half, 3), pad_color, dtype=np.uint8)
    sx0 = max(x0, 0); sy0 = max(y0, 0)
    sx1 = min(x1, W); sy1 = min(y1, H)
    dx0 = sx0 - x0;   dy0 = sy0 - y0
    dx1 = dx0 + (sx1 - sx0); dy1 = dy0 + (sy1 - sy0)
    if sx1 > sx0 and sy1 > sy0:
        out[dy0:dy1, dx0:dx1] = img_bgr[sy0:sy1, sx0:sx1]
    return out


def bgr_to_pil(img_bgr: np.ndarray, cx: float, cy: float,
               src_half: int, dst_size: int) -> Image.Image:
    """Extract & resize crop from BGR image, return RGB PIL image."""
    crop = safe_crop(img_bgr, cx, cy, src_half)
    rgb  = crop[:, :, ::-1].copy()
    pil  = Image.fromarray(rgb, mode="RGB")
    return pil.resize((dst_size, dst_size), Image.LANCZOS)


def draw_ring(pil: Image.Image, cx: int, cy: int,
              radius: int = RING_RADIUS, width: int = RING_WIDTH,
              color: tuple = RING_COLOR) -> Image.Image:
    draw = ImageDraw.Draw(pil)
    bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
    draw.ellipse(bbox, outline=color, width=width)
    return pil


# =============================================================================
# Cell builder (3 panels)
# =============================================================================

def make_cell(photo_bgr: np.ndarray, dots_bgr: np.ndarray | None,
              cx: float, cy: float,
              caption_lines: list[str],
              caption_bg: tuple,
              font_cap: ImageFont.FreeTypeFont,
              font_sub: ImageFont.FreeTypeFont) -> Image.Image:
    """
    Build a single cell:
      [caption strip]
      [medium-close view | context view | dots context view]
    """
    n_panels = 3 if dots_bgr is not None else 2
    cell_w = n_panels * DISPLAY_SIZE + (n_panels - 1) * VIEW_GAP
    cell_h = CAPTION_H + DISPLAY_SIZE

    cell = Image.new("RGB", (cell_w, cell_h), PAGE_BG)

    # --- Caption strip ---
    cap  = Image.new("RGB", (cell_w, CAPTION_H), caption_bg)
    draw = ImageDraw.Draw(cap)
    y_text = 4
    for line in caption_lines:
        draw.text((6, y_text), line, font=font_cap, fill=TEXT_COLOR)
        font_cap_h = FONT_SIZE_CAP + 4
        y_text += font_cap_h
        font_cap = font_sub   # second line and onward in smaller font
    cell.paste(cap, (0, 0))

    # --- Panel 1: medium-close view (96px source → 256px ≈ 2.67×) ---
    close_half = CLOSE_SRC // 2
    close_pil  = bgr_to_pil(photo_bgr, cx, cy, close_half, DISPLAY_SIZE)
    cell.paste(close_pil, (0, CAPTION_H))

    # --- Panel 2: context view (192px source → 256px ≈ 1.33×) ---
    ctx_half = CONTEXT_SRC // 2
    ctx_pil  = bgr_to_pil(photo_bgr, cx, cy, ctx_half, DISPLAY_SIZE)
    draw_ring(ctx_pil, DISPLAY_SIZE // 2, DISPLAY_SIZE // 2)
    cell.paste(ctx_pil, (DISPLAY_SIZE + VIEW_GAP, CAPTION_H))

    # --- Panel 3: dots context view (same geometry as Panel 2) ---
    if dots_bgr is not None:
        d_pil = bgr_to_pil(dots_bgr, cx, cy, ctx_half, DISPLAY_SIZE)
        # Draw ring with same colour
        draw_ring(d_pil, DISPLAY_SIZE // 2, DISPLAY_SIZE // 2)
        cell.paste(d_pil, (2 * (DISPLAY_SIZE + VIEW_GAP), CAPTION_H))

    return cell


# =============================================================================
# Page builder
# =============================================================================

def make_page(cells: list[Image.Image], page_title: str,
              font_title: ImageFont.FreeTypeFont) -> Image.Image:
    n = len(cells)
    cell_w = cells[0].width
    cell_h = cells[0].height
    n_cols = min(N_COLS, n)
    n_rows = (n + n_cols - 1) // n_cols
    title_h = 42
    page_w = PAGE_MARGIN + n_cols * (cell_w + CELL_PAD_H) - CELL_PAD_H + PAGE_MARGIN
    page_h = PAGE_MARGIN + title_h + n_rows * (cell_h + CELL_PAD_V) - CELL_PAD_V + PAGE_MARGIN

    page = Image.new("RGB", (page_w, page_h), PAGE_BG)
    draw = ImageDraw.Draw(page)
    draw.text((PAGE_MARGIN, PAGE_MARGIN), page_title, font=font_title,
              fill=(30, 30, 30))

    for i, cell in enumerate(cells):
        col = i % n_cols
        row = i // n_cols
        x = PAGE_MARGIN + col * (cell_w + CELL_PAD_H)
        y = PAGE_MARGIN + title_h + row * (cell_h + CELL_PAD_V)
        page.paste(cell, (x, y))

    return page


# =============================================================================
# Data loading
# =============================================================================

def load_cases() -> list[dict]:
    rows = []
    with open(CASES_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append({
                "category":    row["category"],
                "page":        int(row["page"]),
                "position":    int(row["position"]),
                "plate_id":    row["plate_id"],
                "x_px":        float(row["x_px"]),
                "y_px":        float(row["y_px"]),
                "human_label": row["human_label"],
                "model_label": row["model_label"],
                "model_conf":  float(row["model_conf"]),
                "ann_id":      int(row["ann_id"]),
            })
    print(f"  Loaded {len(rows)} cases from cases.csv")
    return rows


def load_dot_colours() -> dict[int, str]:
    """Return {ann_id: dot_colour_label} from dot_colour_audit.csv."""
    if not AUDIT_CSV.exists():
        print(f"  WARNING: {AUDIT_CSV} not found; dot colours will show as 'unknown'")
        return {}
    result = {}
    with open(AUDIT_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                result[int(row["ann_id"])] = row["dot_colour"]
            except (KeyError, ValueError):
                pass
    print(f"  Loaded {len(result)} dot-colour labels")
    return result


# =============================================================================
# Sheet generation
# =============================================================================

def generate_sheets_for_category(
    cases: list[dict],
    plate_imgs: dict[str, np.ndarray],
    dots_imgs: dict[str, np.ndarray],
    dot_colours: dict[int, str],
    category_prefix: str,
    category_title: str,
    caption_bg: tuple,
    font_cap: ImageFont.FreeTypeFont,
    font_sub: ImageFont.FreeTypeFont,
    font_title: ImageFont.FreeTypeFont,
) -> list[Path]:
    pages_out: list[Path] = []
    total    = len(cases)
    n_pages  = (total + CELLS_PER_PAGE - 1) // CELLS_PER_PAGE

    for pg in range(n_pages):
        batch = cases[pg * CELLS_PER_PAGE : (pg + 1) * CELLS_PER_PAGE]
        cells: list[Image.Image] = []

        for case in batch:
            plate   = case["plate_id"]
            cx, cy  = case["x_px"], case["y_px"]
            photo   = plate_imgs.get(plate)
            dots    = dots_imgs.get(plate)

            if photo is None:
                # Blank placeholder
                cell_w = 3 * DISPLAY_SIZE + 2 * VIEW_GAP
                cell_h = CAPTION_H + DISPLAY_SIZE
                cells.append(Image.new("RGB", (cell_w, cell_h), (100, 100, 100)))
                continue

            hl       = case["human_label"]
            ml       = case["model_label"]
            mc       = f"{case['model_conf']:.2f}"
            dot_col  = dot_colours.get(case["ann_id"], "?")

            # Reset to cap font size for each cell
            fc = load_font(FONT_SIZE_CAP)
            fs = load_font(FONT_SIZE_SUB)

            line1 = f"Human: {hl}   Model: {ml}   Conf: {mc}   dot: {dot_col}"
            line2 = f"Plate: {plate}   x={int(cx)}  y={int(cy)}   ID: {case['ann_id']}"

            cell = make_cell(
                photo_bgr=photo,
                dots_bgr=dots,
                cx=cx, cy=cy,
                caption_lines=[line1, line2],
                caption_bg=caption_bg,
                font_cap=fc,
                font_sub=fs,
            )
            cells.append(cell)

        page_title = f"{category_title}  —  page {pg+1}/{n_pages}  ({total} total)"
        ft = load_font(FONT_SIZE_CAP + 2)
        page = make_page(cells, page_title, ft)
        out_path = OUT_DIR / f"{category_prefix}_page{pg+1:02d}.png"
        page.save(str(out_path), format="PNG", optimize=False)
        sz_kb = out_path.stat().st_size // 1024
        print(f"  Saved: {out_path.name}  ({page.width}×{page.height}, {sz_kb} KB)")
        pages_out.append(out_path)

    return pages_out


# =============================================================================
# Sanity check
# =============================================================================

def check_page(path: Path) -> None:
    img = Image.open(str(path))
    w, h = img.size
    # Check caption strip colour of first cell (should not be grey/bg)
    cap_px = img.getpixel((PAGE_MARGIN + 10, PAGE_MARGIN + 42 + 5))
    # Sample centre of panel 1 (close), panel 2 (context), panel 3 (dots)
    base_y = PAGE_MARGIN + 42 + CAPTION_H + DISPLAY_SIZE // 2
    close_x  = PAGE_MARGIN + DISPLAY_SIZE // 2
    ctx_x    = PAGE_MARGIN + DISPLAY_SIZE + VIEW_GAP + DISPLAY_SIZE // 2
    dots_x   = PAGE_MARGIN + 2 * (DISPLAY_SIZE + VIEW_GAP) + DISPLAY_SIZE // 2
    px_close = img.getpixel((close_x,  base_y))
    px_ctx   = img.getpixel((ctx_x,    base_y))
    px_dots  = img.getpixel((min(dots_x, w - 1), min(base_y, h - 1)))
    print(f"  CHECK {path.name}: {w}×{h}  "
          f"cap={cap_px}  close_centre={px_close}  ctx_centre={px_ctx}  dots_centre={px_dots}")
    # Flag if any panel looks all-white (dots image on a white background)
    for name, px in [("close", px_close), ("context", px_ctx), ("dots", px_dots)]:
        r, g, b = px[:3]
        if r > 240 and g > 240 and b > 240:
            print(f"    INFO: {name} panel centre looks white/background — expected for empty dots area")
    img.close()


# =============================================================================
# Main
# =============================================================================

CATEGORY_STYLES = {
    "a_white_as_dark":        ("DISAGREEMENT: Human=white, Model=dark",  CAPTION_BG_ERR),
    "b_dark_as_white":        ("DISAGREEMENT: Human=dark,  Model=white", CAPTION_BG_ERR),
    "c_low_confidence":       ("LOW CONFIDENCE: model near 50/50",        CAPTION_BG_LOW),
    "d_reference_agreements": ("REFERENCE: Confident agreements",         CAPTION_BG_OK),
}


def main() -> None:
    print("=" * 70)
    print("make_species_contact_sheets_with_dots.py")
    print("=" * 70)

    # --- Load cases ---
    print("\n--- Loading cases.csv ---")
    all_cases = load_cases()

    # --- Load dot-colour audit ---
    print("\n--- Loading dot-colour audit ---")
    dot_colours = load_dot_colours()

    # --- Collect unique plates needed ---
    plates_needed = sorted({c["plate_id"] for c in all_cases})
    print(f"\n--- Loading images for {len(plates_needed)} plates ---")
    plate_imgs: dict[str, np.ndarray] = {}
    dots_imgs:  dict[str, np.ndarray] = {}

    for plate in plates_needed:
        photo_path = IMAGES / f"{plate}.jpg"
        dots_path  = IMAGES / f"{plate}_dots.jpg"
        bgr = cv2.imread(str(photo_path))
        if bgr is None:
            print(f"  WARNING: cannot read {photo_path}")
        else:
            h, w = bgr.shape[:2]
            print(f"  {plate}.jpg: {w}×{h}")
        plate_imgs[plate] = bgr

        dbgr = cv2.imread(str(dots_path))
        if dbgr is None:
            print(f"  WARNING: cannot read {dots_path}")
        dots_imgs[plate] = dbgr

    # --- Group cases by category, preserving original order ---
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for case in all_cases:
        by_cat[case["category"]].append(case)

    # --- Generate sheets ---
    all_pages: list[Path] = []
    font_cap   = load_font(FONT_SIZE_CAP)
    font_sub   = load_font(FONT_SIZE_SUB)
    font_title = load_font(FONT_SIZE_CAP + 2)

    for cat_key in ["a_white_as_dark", "b_dark_as_white",
                    "c_low_confidence", "d_reference_agreements"]:
        cases = by_cat.get(cat_key, [])
        if not cases:
            print(f"\n  Category {cat_key}: no cases found, skipping")
            continue

        title, bg = CATEGORY_STYLES.get(cat_key, (cat_key, CAPTION_BG_ERR))
        print(f"\n--- Generating {cat_key} ({len(cases)} cases) ---")
        pages = generate_sheets_for_category(
            cases=cases,
            plate_imgs=plate_imgs,
            dots_imgs=dots_imgs,
            dot_colours=dot_colours,
            category_prefix=cat_key,
            category_title=title,
            caption_bg=bg,
            font_cap=font_cap,
            font_sub=font_sub,
            font_title=font_title,
        )
        all_pages.extend(pages)

    # --- Sanity checks: open first page of category a and b ---
    print("\n--- Sanity checks ---")
    for cat_key in ["a_white_as_dark", "b_dark_as_white"]:
        pages = sorted(OUT_DIR.glob(f"{cat_key}_page*.png"))
        if pages:
            check_page(pages[0])

    # --- Summary ---
    print(f"\n--- Output: {OUT_DIR} ---")
    for f in sorted(OUT_DIR.iterdir()):
        if f.suffix == ".png":
            img = Image.open(str(f))
            dims = f"{img.width}×{img.height}"
            img.close()
            print(f"  {f.name:52s}  {dims:>12}  {f.stat().st_size//1024:>6} KB")

    print("\nDone.")


if __name__ == "__main__":
    main()
