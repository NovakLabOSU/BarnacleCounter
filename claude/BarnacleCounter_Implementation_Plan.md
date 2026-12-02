# BarnacleCounter App — Implementation Plan

## Context

Build a **BarnacleCounter** app that automatically detects, counts, and measures barnacles in high-resolution (5408×3600 px) JPEG photographs of intertidal settling plates. Key requirements:

- Support a **configurable number of species (1–N)**, each with a user-defined name, annotation dot color, and display color
- Each plate has a central silver washer whose area is excluded; an optional edge-exclusion margin can also be subtracted
- Some plates carry green algae that obscures barnacles — detection must handle this
- Output per-individual data including **x/y coordinates in mm** (for downstream spatial statistics in R), area, and equivalent diameter
- **Uncertain individuals must be explicitly confirmed** by the user (species identity queued for manual confirmation before an image can be marked "reviewed")
- 15 annotated training images exist in `images/`; active learning grows the training set over time
- **Accuracy is the primary goal**; speed is secondary
- Each image is a one-time snapshot (no time-series/repeated-plate logic needed)
- Platform: **locally-hosted web app** (Python + FastAPI backend, browser frontend)

No existing tool handles N-species differentiation on algae-covered settling plates with individual area measurement and an interactive review workflow — this combination is novel.

---

## Hardware Requirements & Processing Time

The app auto-detects available hardware at startup and selects the appropriate SAM2 model variant. Estimated times for 200 images (each yields ~70 patches at 1024×1024):

| Hardware | SAM2 variant | Est. time (200 images) |
|---|---|---|
| NVIDIA GPU (≥8 GB VRAM) | SAM2-Large | 7–10 hours |
| Apple Silicon M2 Pro/Max (≥16 GB RAM) | SAM2-Large via MPS | 17–23 hours |
| CPU only | SAM2-Base (low-res mode) | 1.5–2 days |

**Low-resolution CPU mode**: downsample images to 2048 px wide before patching (~20 patches/image instead of 70). Area accuracy is reduced but counts remain usable. The app warns the user and shows the estimated processing time before each batch run.

**Minimum system requirements**: 16 GB RAM, 20 GB free disk space (1 GB images + 2.4 GB SAM2 weights + ~16 GB annotated exports at half-resolution PNG).

**Licensing note**: YOLOv8-seg (Ultralytics) is AGPL-3.0 for open-source use. If the app is ever distributed publicly or used commercially, AGPL-3.0 imposes copyleft requirements. SAM2 is Apache 2.0 (permissive). Document this in developer docs.

---

## Technology Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python 3.11 (pinned) | Required by SAM2 + PyTorch ≥ 2.3 |
| Web backend | FastAPI | Async, OpenAPI docs auto-generated, background tasks |
| ML — detection | YOLOv8-seg (Ultralytics, AGPL-3.0) | Fine-tunable from COCO; N-class with pseudo-bbox supervision |
| ML — segmentation | SAM2 (Meta, Apache 2.0) | Foundation model; zero-shot mask generation; prompted by YOLOv8 |
| ML — species | LAB color classifier + logistic regression | LAB color space more robust to lighting variation than HSV |
| Classical CV | OpenCV | Plate boundary, washer detection, label crop, tile pyramid |
| Image tiling | pyvips | Fast multi-resolution tile pyramid generation on ingest for smooth UI zoom |
| OCR | EasyOCR | Plate label reading |
| Database | SQLite (WAL mode) + SQLAlchemy + Alembic | Annotations, predictions, audit log; Alembic for schema migrations |
| Export | pandas + openpyxl | CSV / Excel output |
| Frontend | Vanilla HTML/CSS + Alpine.js | No build step; lightweight interactive canvas |
| Docs — developer | FastAPI auto-docs + pdoc | OpenAPI/Swagger at `/docs`; HTML code docs |
| Docs — user | Markdown → MkDocs | Static site in `docs/` |

---

## Project Structure

```
BarnacleCounter/
├── images/                         # All plate images (training, validation, production)
│   ├── 1B08N.jpg                   # Raw plate images
│   ├── 1B08N_dots.jpg              # Existing dot-annotation images
│   └── ...
├── code/
│   ├── app/
│   │   ├── main.py                 # FastAPI entry point
│   │   ├── routers/
│   │   │   ├── upload.py
│   │   │   ├── annotate.py
│   │   │   ├── predict.py
│   │   │   └── export.py
│   │   └── static/                 # HTML/JS/CSS frontend
│   ├── ml/
│   │   ├── plate_segmenter.py      # Plate boundary + washer detection
│   │   ├── barnacle_detector.py    # SAM2 + YOLOv8 pipeline
│   │   ├── species_classifier.py   # HSV + logistic classifier
│   │   └── trainer.py              # Active learning fine-tuning
│   ├── data/
│   │   ├── database.py             # SQLite schema + queries
│   │   ├── dot_importer.py         # Parse _dots.jpg → JSON annotations
│   │   └── calibration.py          # Pixel ↔ mm² conversion
│   └── utils/
│       └── visualization.py        # Overlay rendering
├── models/                         # Saved model weights (gitignored)
├── data/                           # SQLite DB + exported CSVs (gitignored)
├── exports/                        # Annotated images + CSV exports
└── docs/
    ├── user/                       # User-facing documentation (MkDocs site)
    │   ├── mkdocs.yml
    │   ├── index.md
    │   ├── getting-started.md
    │   ├── processing-workflow.md
    │   ├── review-and-correction.md
    │   ├── species-configuration.md
    │   ├── export-formats.md
    │   └── active-learning.md
    └── developer/                  # Developer-facing documentation
        ├── architecture.md
        ├── pipeline.md
        ├── database-schema.md
        ├── api/                    # Auto-generated from FastAPI (pdoc output)
        └── ml-models.md
```

---

## Species Configuration System

Species are configured via **Settings → Species** and stored in the database. The system is not hardcoded.

Per-species settings:
- Species name (e.g., "Chthamalus stellatus", "Balanus improvisus", or "Species 1")
- **Annotation dot color**: HSV range matching dots in `_dots.jpg` import files (e.g., red H 0–10°, S > 150, V > 150)
- **Display color**: color used in review UI overlays and exported annotated images
- Active / inactive toggle

Default configuration (colorblind-safe Wong 2011 palette as defaults):
- Species 1: "White barnacle" | dot color: Red | display: **Blue (#0072B2)**
- Species 2: "Dark barnacle" | dot color: Green | display: **Orange (#E69F00)**
- Species 3 (optional, off by default): "Dead shell" | display: Grey (#999999)
- Species 4 (optional, off by default): "Cyprid" | display: Purple (#CC79A7)

Dead shell and Cyprid categories are pre-configured but inactive by default; activate in Settings → Species. Cyprids (pre-metamorphosis settling larvae) may fall below the minimum barnacle size threshold — their threshold can be set separately. The uncertainty heatmap uses blue→yellow (not green→red) for colorblind accessibility.

Adding or removing species automatically updates the dot importer pipeline, the detection model's class list, and the CSV column schema.

---

## Processing Pipeline (per image)

### Step 1 — Ingest & Metadata

1. User uploads one or more images (drag-drop or folder selection).
2. **Plate label OCR**: crop the label area (top-right corner, identified as a white rectangle on dark background), run EasyOCR, extract plate ID string (e.g., `1B08N`).
3. **Filename cross-validation**: parse the filename stem using the convention `{Trial}{Site}{TreatmentCode}{PlateNum}{Placement}` and compare against the OCR result. Flag any mismatch with a yellow warning — user must confirm or correct before processing.
   - **Trial**: leading digit (1, 2, 3 …)
   - **Site**: single letter (B = Boiler; others may be added)
   - **TreatmentCode**: single digit — 0 = no predator, 1 = predator
   - **PlateNum**: 1–2 digit plate number (not zero-padded in the parsed value)
   - **Placement**: last letter — N = nonconsumptive, C = consumptive (trial 1); R = raised (same placement type as N), G = grounded (same placement type as C) (trials 2–3)
4. Parse filename into structured fields: trial, site, treatment_code, plate_num, placement. Store in database.
5. Auto-read JPEG EXIF `DateTimeOriginal` if present; store as capture date.

### Step 2 — Plate & Washer Segmentation (Classical CV)

1. Convert image to HSV. Threshold on value/hue difference to isolate the plate from the dark brown background.
2. Find the largest quadrilateral contour → plate boundary. Compute affine-corrected plate ROI.
3. Detect the central silver washer within the ROI using Hough circle transform on the V channel (bright, circular, centrally placed). Store centroid and radius.
4. Apply **edge exclusion margin** if configured (default 0 mm; set in Settings). Erode the plate boundary mask by this margin.
5. Compute `plate_area_px`, `washer_area_px`, `edge_margin_area_px`; derive `effective_area_px = plate_area - washer_area - edge_margin_area`.
6. Using user-supplied plate physical dimensions (mm × mm) entered in Settings, compute `px_per_mm` scale factor. Convert all areas to mm².

### Step 3 — Barnacle Detection & Segmentation

**Phase A — Zero-shot baseline (SAM2 Automatic Mask Generator):**

1. Crop to effective plate area, tile into overlapping **1024×1024 px patches** (stride 512 px).
2. Run SAM2's automatic mask generator on each patch.
3. Filter candidates by:
   - Area range: configurable min/max barnacle size in mm² (converted to px)
   - Circularity: `4π·area / perimeter² > threshold` (default 0.6)
   - Exclude masks overlapping the washer or edge margin zone
4. Stitch overlapping patch results using non-maximum suppression on mask centroids (IoU 0.5).
5. Assign each mask a **confidence score** from SAM2's internal stability score.

**Phase B — Fine-tuned detector (YOLOv8-seg, activated after active learning accumulates sufficient data):**

1. Convert point annotations to pseudo-bounding-boxes (fixed-size square centered on each dot, sized from median barnacle dimensions).
2. Fine-tune YOLOv8-seg-nano from COCO weights with N species classes. Patch-based training on 1024×1024 crops with heavy augmentation (flip, rotation, color jitter, mosaic).
3. At inference: YOLOv8-seg produces candidate boxes + rough masks; SAM2 is prompted with box coordinates to produce refined masks.
4. After sufficient reviewed data (configurable, default 30 images), Phase B becomes the primary detector; Phase A remains available as fallback.

### Step 4 — Species Classification & Uncertainty Confirmation

For each detected barnacle mask:

1. Extract mask-region pixel values from the original full-resolution image.
2. Compute mean H, S, V within the mask.
3. Apply HSV thresholds configured per species in Settings. Assign species if HSV falls clearly within one species' range.
4. **If ambiguous** (HSV overlaps two species' ranges, or falls outside all ranges):
   - Mark the barnacle as `species_uncertain = True`
   - Display it with a distinctive "question mark" overlay in the Review UI
   - **Queue it for mandatory species confirmation** — the image cannot be marked "reviewed" until every uncertain barnacle has been explicitly resolved

**Uncertain species confirmation workflow:**
- After automatic processing, the Review UI displays a "Confirm uncertain barnacles" panel showing each uncertain individual in turn (zoomed crop, surrounding context, its HSV values, and the two most likely species candidates with their confidence).
- The user clicks the correct species (or "Uncountable — exclude") for each one.
- Only after all uncertain barnacles are resolved does the "Mark as Reviewed" button become active.
- Confirmed species assignments are saved back to the database and used to refine the HSV classifier over time.

### Step 5 — Output Generation

**Per-image summary CSV row:**
`plate_id, trial, site, treatment_code, plate_num, placement, capture_date, [species_N_count for each active species], total_count, flagged_count, uncertain_resolved_count, plate_area_mm2, washer_area_mm2, edge_margin_area_mm2, effective_area_mm2, [species_N_density_per_cm2], [species_N_mean_area_mm2], [species_N_median_area_mm2], [species_N_mean_diameter_mm], model_version, review_status`

**Per-barnacle CSV (one row per individual, R-ready long format):**
`plate_id, barnacle_id, species_name, centroid_x_mm, centroid_y_mm, centroid_x_px, centroid_y_px, area_px2, area_mm2, equivalent_diameter_mm, confidence_score, species_uncertain, reviewer_confirmed`

- Both CSVs (per-plate and per-barnacle) are formatted as tidy, one-row-per-observation tables that load directly into R without reshaping.
- Coordinate origin: top-left corner of the effective plate area (post-washer-exclusion, post-edge-margin), in mm
- Equivalent diameter: `d = 2√(area_mm² / π)`

**Annotated image:** exported as **half-resolution PNG** (2704×1800 px, ~15 MB; lossless, no JPEG compression artifacts) to `exports/annotated/`. Full-resolution PNG available per image on request. Each annotated image includes:
- Per-species colored **mask outline + centroid dot** (preserves barnacle texture underneath)
- **Per-barnacle ID number** (small label, cross-referenceable with `barnacle_id` in the per-barnacle CSV; toggleable)
- **Scale bar in mm** (derived from px/mm calibration; bottom-left corner)
- Plate boundary, washer boundary, and edge exclusion margin (dashed line if non-zero)
- Uncertain/unresolved barnacles shown in yellow with a "?" marker

---

## Web Application (UI)

### Pages

**1. Upload & Process**
- Drag-drop or folder picker; batch queue with per-image progress
- OCR → filename cross-validation step with mismatch warning before processing
- **Pre-processing quality check** (before barnacle detection runs): assess blur (Laplacian variance threshold), exposure (mean/histogram clipping), plate boundary found (yes/no), washer found (yes/no). If any check fails, show a warning dialog listing the issues and ask the researcher to proceed or skip that image. Issues are logged to `quality_flag` and `quality_flag_reason` in the database regardless of the decision.

**2. Review & Correct**
- Full-resolution image with barnacle overlays (lazy-loaded tiles for performance)
- **Uncertainty heatmap**: overlay opacity/border encodes confidence (green = certain, red = uncertain); toggle on/off
- **Confidence threshold**: detections above the user-set threshold are auto-confirmed; below threshold shown with "needs review" indicator
- **Uncertain species confirmation panel**: shown automatically when any uncertain barnacles exist; steps through each one with zoomed crop, HSV display, and species-selector buttons; "Mark as Reviewed" is blocked until all are resolved
- Interactions: click to add barnacle (species picker or keyboard `1`–`9`), click existing to change species / delete / flag, drag to reposition
- Keyboard shortcuts: `Space` = next image, `Backspace` = delete selected, `F` = flag image for exclusion, `Ctrl+Z` / `Cmd+Z` = undo (20-action stack), `Ctrl+Shift+Z` = redo
- **Image tile server**: images served as multi-resolution tile pyramids (generated by pyvips on ingest); only tiles at the current zoom level are loaded — essential for smooth panning/zooming on 5408×3600 images
- **"Confirmed Zero" button**: explicitly marks a plate as having zero barnacles of all species; recorded in the database; included in export CSV with counts of 0. The "Mark as Reviewed" button and "Confirmed Zero" button are mutually exclusive paths to completing a plate.
- Blind review mode: hides all existing predictions for unbiased second-pass review; reviewer ID stored per annotation to support future inter-rater reliability analysis
- All edits written to audit log (timestamp, reviewer ID, action, old/new value)

**3. Annotate** *(raw images with no prior annotations)*
- Same interaction as Review but starting blank
- Save writes JSON annotation file + populates database

**4. Grid Review (Largo-style)**
- Select one species → see thumbnail crops of every detection of that species across all images
- Quickly spot-check consistency; click any thumbnail to jump to that image in Review mode

**5. Export**
- Filter by trial, site, treatment, placement, date range, review status
- Download summary CSV, per-barnacle CSV, ZIP of annotated images
- **Stratified validation subsample**: select N images (or N%) stratified by trial, treatment, placement, and algae presence (quality flag) to produce a representative subsample for independent manual recounting. Export the subsample as a separate CSV alongside the full dataset.
- Preview summary statistics in-browser before download

**6. Settings**
- **Species**: add/edit/remove; set name, dot color (HSV range picker), display color
- **Plate calibration**: plate dimensions (mm × mm), washer outer diameter (mm)
- **Barnacle size**: min/max area in mm², circularity threshold
- **Edge exclusion**: margin in mm (default 0)
- **Confidence threshold**: auto-confirm above this score
- **Active learning**: minimum reviewed images before re-train is enabled

**7. Training (Active Learning)**
- Count of reviewed images since last training run
- "Re-train model" button → background YOLOv8-seg fine-tuning
- Training log and progress bar; accuracy comparison (MAPE before vs. after) on held-out images
- Image selection combines **uncertainty sampling** (lowest confidence) + **diversity sampling** (most different from already-annotated images)

---

## Settings Storage, Backup & Restore

### Where settings are stored

All user-configurable settings are written to **`data/settings.json`** — a human-readable JSON file on disk. This is separate from the SQLite database so settings can be inspected and edited in a text editor if needed. Settings include:

- Plate physical dimensions (mm × mm) and washer outer diameter
- Edge exclusion margin
- Min/max barnacle area and circularity threshold
- Confidence auto-confirm threshold
- Active learning trigger threshold
- Species definitions (name, dot color HSV range, display color hex, active flag)
- App version (for forward-compatibility checks on restore)

All session data — images, annotations, predictions, audit log, plate geometry — lives in **`data/barnacle_counter.db`** (SQLite).

Both files are gitignored (they contain researcher data, not code).

### Backup

The **Settings → Backup** page provides a "Download backup" button that produces a single ZIP file named `barnacle_counter_backup_YYYYMMDD_HHMMSS.zip` containing:

```
barnacle_counter_backup_YYYYMMDD_HHMMSS.zip
├── settings.json          # All app settings
├── barnacle_counter.db    # Full SQLite database (annotations, predictions, audit log)
└── backup_manifest.json   # App version, backup date, image count, annotation count
```

Original images and model weights are **not** included (they are large and the researcher already holds them). The manifest records which image filenames were registered so the researcher can verify all images are still present when restoring.

### Restore

The **Settings → Restore** page accepts a backup ZIP upload. On import the app:

1. Reads `backup_manifest.json` and checks the app version; warns if the backup was made with a different version.
2. Replaces `data/settings.json` with the backed-up copy.
3. Replaces `data/barnacle_counter.db` with the backed-up database (after making an automatic snapshot of the current database first, saved as `data/pre_restore_snapshot.db`).
4. Checks that all image filenames referenced in the restored database are present in `images/`; lists any missing files so the researcher can locate them.
5. Restarts the settings in memory and returns the researcher to the home page.

The pre-restore snapshot (`pre_restore_snapshot.db`) means a bad restore can be manually undone by swapping files. The Settings page also shows the date of the most recent backup and warns if no backup has been taken for more than 30 days.

---

## Annotation Import (Bootstrap from `images/*_dots.jpg`)

One-time importer (`code/data/dot_importer.py`):

1. Load each `_dots.jpg` (white background, colored dots on 5408×3600 canvas).
2. For each configured species, threshold on that species' dot color (HSV range from Settings); find connected components → centroid per dot.
3. Also detect black pixels (undifferentiated total count; species = null).
4. Write JSON annotation file per image; populate `annotations` table with `source = imported`.
5. Report import summary (count per species per image) for researcher to verify.

---

## Database Schema (SQLite)

```sql
species         — id, name, dot_color_hsv_json, display_color_hex, active
images          — id, filename, plate_id, trial, site, treatment_code, plate_num, placement,
                  capture_date, review_status, quality_flag, quality_flag_reason
plate_geometry  — image_id, plate_area_px, washer_area_px, edge_margin_px,
                  effective_area_px, px_per_mm, plate_dims_mm
annotations     — id, image_id, x_px, y_px, x_mm, y_mm, species_id,
                  mask_polygon_json, area_px2, source, confidence,
                  species_uncertain, reviewer_confirmed, flagged
plate_geometry  — image_id, plate_area_px, washer_area_px, edge_margin_px,
                  effective_area_px, px_per_mm, plate_dims_mm,
                  affine_transform_json  ← stores px→mm transform for each image
                                           so review-added annotations convert correctly
audit_log       — id, timestamp, reviewer_id, image_id, annotation_id, action,
                  old_value_json, new_value_json
currently_editing — image_id, reviewer_id, started_at  ← concurrent edit lock (5-min TTL)
schema_version  — version string; checked on startup; Alembic runs pending migrations
-- reviewer_id stored per annotation to support future inter-rater reliability
-- metrics (Cohen's Kappa / ICC) without requiring a UI rebuild
```

---

## Documentation Plan

Both documentation outputs live in `docs/`.

### Installation (`scripts/setup.py` or `Makefile`)

A setup script handles the full first-run experience:
1. Detects hardware (NVIDIA GPU → Apple MPS → CPU) and prints the processing time estimate
2. Downloads SAM2-Large weights (~1.5 GB) to `models/sam2/` if not present
3. Downloads EasyOCR language model (~1.5 GB) to `models/easyocr/` if not present
4. Runs `alembic upgrade head` to initialise or migrate the database
5. Creates `data/settings.json` with defaults if it doesn't exist
6. Verifies the Python version (3.11 required) and PyTorch version (≥ 2.3)

Manual download paths are documented for firewall/offline environments. A `Dockerfile` is provided for Linux/Windows teams (note: Mac Docker has no MPS passthrough — native venv recommended on Mac).

### Collaborator Communication (`claude/`)

The `claude/` folder (not `.claude/`) stores planning documents and collaborator communication:
- `claude/BarnacleCounter_Overview_for_Review.md` — graduate student overview document

### User-Facing Documentation (`docs/user/`)

Generated as a static MkDocs site (run `mkdocs build` → outputs HTML). Covers:

- **Getting Started**: installation, launching the server, first-time settings (plate dimensions, species setup)
- **Processing Workflow**: how to upload images, what happens during processing, understanding the progress display
- **Review & Correction**: step-by-step guide to the review UI, keyboard shortcuts, resolving uncertain species, blind review mode
- **Species Configuration**: how to add/rename/remove species, setting dot colors for importing existing annotations
- **Export Formats**: CSV column definitions (both summary and per-barnacle), annotated image format, how to load the per-barnacle CSV into R for spatial analysis
- **Active Learning**: when and how to trigger re-training, interpreting the accuracy comparison, what the app learns from corrections
- **Field Photography Protocol**: required documentation for consistent results — camera height, zoom setting, lens type (rectilinear, not fisheye), lighting (overcast diffuse preferred over direct sun), manual white balance with grey card or auto white balance + software normalization. Radial lens distortion noted as a known limitation for area measurements at plate edges.
- **Troubleshooting**: common issues (plate not detected, washer missed, species colors overlapping, CPU-only processing time, duplicate filename warnings)

### Developer-Facing Documentation (`docs/developer/`)

- **Architecture overview**: system diagram, request flow, how the ML pipeline is organized
- **ML pipeline**: detailed description of plate segmentation, SAM2 automatic mask generation, YOLOv8-seg fine-tuning, species classification, patch tiling/stitching
- **Database schema**: entity-relationship description, field definitions, audit log structure
- **API reference**: auto-generated from FastAPI's OpenAPI schema using `pdoc` or `fastapi-code-generator`; available live at `http://localhost:8000/docs` when the server is running
- **Adding a new species**: step-by-step guide to adding a new barnacle species (database entry, HSV range calibration, re-importing existing annotations, re-training)
- **Extending the pipeline**: how to swap in a different foundation model or detection backbone

Documentation is written as Markdown files in `docs/` and updated alongside code changes. The user-facing MkDocs site is built with `mkdocs gh-deploy` if hosting online is desired.

---

## Implementation Phases

| Phase | Tasks | Estimate |
|---|---|---|
| 1 — Bootstrap | Project setup, `requirements.txt`, dot importer, verify import counts | 1–2 days |
| 2 — Plate/washer detection | `plate_segmenter.py`, calibration math, test on all 15 `images/` images | 2–3 days |
| 3 — Barnacle detection | SAM2 integration, patch tiling, size/shape filtering, species classifier | 3–5 days |
| 4 — Backend API | FastAPI routes: upload, predict, review save, export, settings | 3–4 days |
| 5 — Frontend | Upload, Review canvas + uncertain confirmation panel, Grid review, Export, Settings | 4–5 days |
| 6 — Active learning | YOLOv8-seg training pipeline, uncertainty+diversity sampling, re-train UI | 2–3 days |
| 7 — QA features | Confidence threshold, uncertainty heatmap, blind mode, audit log, Confirmed Zero button, pre-processing quality checks | 2–3 days |
| 8 — OCR + validation | Plate label OCR, filename cross-check, warning UI | 1 day |
| 9 — Documentation | MkDocs user docs, developer architecture + API docs in `docs/` | 2 days |
| 10 — Validation & tuning | Process all ~200 images, tune thresholds, iterate on algae-plate accuracy | Ongoing |

---

## Open Parameters (Enter in Settings Before First Use)

| Parameter | Description |
|---|---|
| Plate dimensions (mm × mm) | Physical outer plate size (to be measured) |
| Washer outer diameter (mm) | Washer physical diameter |
| Edge exclusion margin (mm) | Buffer from plate edge to exclude (default 0) |
| Min barnacle area (mm²) | Smallest object to count — calibrate by measuring a sample of barnacles from annotated images; start with 0.5 mm² and adjust |
| Max barnacle area (mm²) | Largest object to count — calibrate similarly; start with 20 mm² and adjust |
| Confidence threshold (0–1) | Auto-confirm above this; flag for review below |
| Species definitions | Names, dot colors (HSV ranges), display colors |

---

## Model Metrics: Training, Validation & Acceptance

### Training Metrics (used internally during YOLOv8-seg fine-tuning)

These are reported in the Training page log but do not require researcher interpretation — they guide the optimizer:

| Metric | What it measures |
|---|---|
| Box loss | How accurately the detector localizes barnacle bounding boxes |
| Classification loss | How accurately the N-class species head assigns species to detections |
| Segmentation loss | How well the predicted mask matches the pseudo-ground-truth mask |
| mAP50 | Mean Average Precision at IoU ≥ 0.50; primary detection quality metric |
| mAP50-95 | mAP averaged across IoU 0.50–0.95; stricter localization standard |
| Precision / Recall per species | Fraction of predictions correct; fraction of true barnacles found |

Training runs until validation loss stops improving (early stopping, patience = 20 epochs). The best checkpoint by mAP50 on the held-out validation fold is saved.

### Validation Strategy

With only 15 annotated images, the standard train/test split is too small. The app uses **leave-one-out cross-validation (LOOCV)**: train on 14 images, evaluate on the 1 held out, repeat for all 15. Aggregate metrics across all 15 held-out predictions.

As the annotated set grows via active learning, switch to **5-fold cross-validation** once ≥ 50 annotated images are available (configurable threshold).

A note on ground truth for area metrics: the dot annotations provide barnacle *positions* but not *masks*. For area validation, SAM2 is used to generate pseudo-ground-truth masks from each annotated dot (point-prompted SAM2) on a held-out subset; predicted mask areas are then compared against these. This is an approximation, and the app documents it as such.

### Validation Metrics (reported to the researcher)

Reported stratified by: (a) all images, (b) no-algae images only, (c) algae-covered images only, (d) per species.

**Counting accuracy:**

| Metric | Formula | Interpretation |
|---|---|---|
| MAE | mean \|predicted − manual\| | Average absolute count error per plate |
| MAPE | mean \|predicted − manual\| / manual × 100% | Relative error; comparable across plates of different densities |
| Bias | mean (predicted − manual) | Positive = systematic over-count; negative = under-count |
| R² | Pearson correlation² between predicted and manual counts | How linearly related are AI and human counts? Target ≥ 0.95 |
| Bland-Altman limits of agreement | Bias ± 1.96 × SD(predicted − manual) | The range within which 95% of individual plate errors fall |

The **Bland-Altman plot** (difference vs. mean) is the standard method in biology for comparing two measurement approaches. It directly shows whether the model's errors are acceptable for your scientific use case — displayed in the Training page and exportable as an image for publication.

**Detection quality (per-barnacle, using LOOCV):**

| Metric | Target |
|---|---|
| Precision | ≥ 0.90 (no-algae), ≥ 0.75 (algae) |
| Recall | ≥ 0.90 (no-algae), ≥ 0.75 (algae) |
| F1 score | ≥ 0.90 (no-algae), ≥ 0.75 (algae) |
| Species classification accuracy | ≥ 0.90 on confirmed detections |

Best published F1 for barnacle detection alone on settlement panels: 0.941 (Huang et al. 2026, Materials 19:691, single-species at low density). Multi-species + algae at our densities (3,000–8,700 per plate) will be harder.

**Area accuracy (approximate, SAM2 pseudo-masks):**

| Metric | Description |
|---|---|
| Mean area error (mm²) | Average \|predicted area − SAM2 reference area\| per barnacle |
| Size-frequency distribution shape | KS-test or visual comparison of predicted vs. reference histograms |

### Model Evaluation Dashboard (Training Page)

After each LOOCV run the Training page displays:

1. **Scatter plot**: predicted count vs. manual count per plate, with 1:1 reference line and R² annotation; colour-coded by algae presence
2. **Bland-Altman plot**: (predicted − manual) vs. (predicted + manual) / 2; horizontal lines at bias and ±1.96 SD
3. **Precision / Recall / F1 table**: per species, per algae stratum
4. **Confusion matrix**: species classification on confirmed detections
5. **Size-frequency overlay**: predicted (filled) vs. reference (outline) histogram per species
6. **Before / after comparison**: if this is a re-training run, all metrics shown as current vs. previous model side by side

All plots are exportable as PNG and all underlying numbers as CSV for inclusion in publications or reports.

### Acceptance Criteria ("Is the model good enough?")

The app displays a colour-coded summary on the Training page. The researcher decides when to rely on the model, but the following thresholds are recommended and pre-configured (adjustable in Settings):

| Criterion | Green (reliable) | Yellow (use with caution) | Red (not reliable) |
|---|---|---|---|
| R² (counts) | ≥ 0.95 | 0.85–0.95 | < 0.85 |
| MAPE (no-algae) | ≤ 10% | 10–20% | > 20% |
| MAPE (algae) | ≤ 20% | 20–35% | > 35% |
| F1 (no-algae) | ≥ 0.90 | 0.80–0.90 | < 0.80 |
| Bias | \|bias\| ≤ 5% of mean count | 5–10% | > 10% |
| Species accuracy | ≥ 90% | 80–90% | < 80% |

A model that is Green on all criteria for no-algae plates but Yellow on algae plates is a reasonable working state: use the model for no-algae plates and review all algae-plate predictions manually until more algae-plate training data accumulates.

**Practical guidance for the researcher**: the model is ready to trust when the Bland-Altman limits of agreement are narrower than the biological effect size you are trying to detect. For example, if cage vs. no-cage treatments differ by ~50 barnacles per plate, a model with limits of agreement of ±15 barnacles is reliable enough to detect that effect. The app cannot make this judgment — only the researcher can — but the Bland-Altman plot provides the evidence needed.

---

## Software Verification Tests

- **End-to-end test**: upload a known image, step through pipeline, confirm counts appear in Review UI, resolve all uncertain species, download CSV, verify all column values including per-barnacle coordinates.
- **OCR validation test**: deliberately misname a test image and confirm the app catches the discrepancy.
- **Coordinate sanity check**: export per-barnacle CSV; verify centroids fall within `[0, plate_width_mm] × [0, plate_height_mm]`; compute nearest-neighbor distances in R and confirm they exceed the minimum barnacle diameter.
- **Uncertain confirmation test**: inject a barnacle with ambiguous HSV values; confirm the Review UI blocks "Mark as Reviewed" until it is explicitly resolved.
- **Quality flag test**: supply an intentionally blurry or mis-framed image; confirm the app warns before processing and logs the flag reason.
- **Confirmed Zero test**: process a known zero-barnacle plate; click "Confirmed Zero"; confirm it appears in the export CSV with all species counts = 0 and `review_status = confirmed_zero`.
- **Stratified subsample test**: process ≥ 10 images spanning multiple trials, treatments, and placements; request a 30% stratified subsample; verify the subsample contains representation from each stratum.
- **Backup/restore test**: take a backup, delete `data/settings.json` and `data/barnacle_counter.db`, restore from backup, confirm all settings and annotations are recovered and all image filenames are accounted for.
