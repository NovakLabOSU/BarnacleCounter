# BarnacleCounter

A locally-hosted web app for automatically detecting, counting, and measuring barnacles in high-resolution photographs of intertidal settling plates.

## What it does

- Detects and segments two barnacle species (White barnacle and Dark barnacle) in 5408x3600 px JPEG images using a YOLOv8-seg model (`models/yolo/barnacle_seg_best.pt`)
- Applies a ResNet-18 species classifier to flag uncertain detections when YOLO and CNN predictions disagree, queuing them for manual confirmation before an image is marked reviewed
- Locates plate boundaries and central washers using classical computer vision; excludes the washer and an optional edge-exclusion margin from counts
- Outputs per-barnacle measurements — x/y coordinates in mm, area in mm2, equivalent diameter — in an R-ready CSV
- Supports active-learning retraining from a database of 15 annotated training plates (~92,000 hand-placed dots)

## Requirements

- Python 3.12+
- PyTorch with hardware acceleration: Apple Silicon MPS or NVIDIA CUDA GPU recommended; CPU-only is supported but slow
- 16 GB RAM minimum; 20 GB free disk space (images + model weights + annotated exports)
- Note: YOLOv8-seg (Ultralytics) is AGPL-3.0 licensed; copyleft requirements apply for any public distribution

## Setup

After cloning, download models and data from HuggingFace:

```bash
python scripts/download_assets.py
```

This pulls ~600 MB of model weights and training data from:

- Models: <https://huggingface.co/marknovak/barnacle-counter>
- Data: <https://huggingface.co/datasets/marknovak/barnacle-counter-data>

## Quick start

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install PyTorch for your hardware (MPS, CUDA, or CPU)
python scripts/setup.py

# 3. Install remaining dependencies
pip install -r requirements.txt

# 4. Launch the server
uvicorn code.app.main:app --reload
```

Open <http://localhost:8000> in your browser. The database and a default `data/settings.json` are created automatically on first launch.

## Image verification and model improvement (active learning/fine-tuning)

After detection runs on a plate, the image moves to the Review page, where you can confirm or correct the results before the image is counted as reviewed.

When the YOLO detector and the species classifier disagree on a barnacle's species, that barnacle is flagged as species-uncertain and queued in a confirmation panel. You then step through each one — shown as a zoomed crop with surrounding context — and click the correct species or mark it uncountable. The "Mark as Reviewed" button stays locked until every flagged barnacle is resolved.

On the full-resolution image the reviewer can also add barnacles the detector missed, delete false detections, change species assignments, and drag centroids to better positions. All edits are written to an audit log.

A second reviewer can enable blind review mode, which hides all existing predictions so they can annotate from scratch independently. The reviewer's ID is recorded per annotation, making later comparison between reviewers straightforward.

For each plate, a grid of every detected barnacle crop is saved to `data/species_classifier_diagnostics/readable_with_dots/`. Scanning this contact sheet is a quick way to spot systematic misclassification patterns across a whole plate at a glance.

Once enough plates have been marked reviewed (default: 10, set by `active_learning.min_reviewed_images`), the Training page unlocks a "Start retraining" button. After retraining, a before/after metrics table lets the researcher compare the new model against the previous one. If the new model performs better, its weights become active immediately without a server restart. This detect → review → retrain cycle is how the model improves progressively as more plate images are added to the database.

## Re-training

From the Training page, trigger a YOLOv8-seg fine-tuning run on all reviewed plates in the database. Retraining requires at least 10 reviewed images (configurable via `active_learning.min_reviewed_images`). Updated weights are saved to `models/yolo/` and the app reloads them without a server restart. Training runs on the same hardware device used for inference (MPS or CUDA).

## Project layout

```text
BarnacleCounter/
├── images/          # Raw plate JPEGs and dot-annotation reference images
├── code/
│   ├── app/
│   │   ├── main.py          # FastAPI entry point
│   │   ├── routers/         # images, annotations, predict, export, settings, train
│   │   └── static/          # Alpine.js frontend (HTML/CSS/JS, no build step)
│   └── ml/
│       ├── barnacle_detector.py    # Detection and measurement pipeline
│       ├── plate_segmenter.py      # Plate boundary and washer detection (classical CV)
│       ├── species_classifier.py   # ResNet-18 species classifier
│       └── trainer.py              # Active-learning fine-tuning
├── models/
│   ├── yolo/                # YOLOv8-seg weights (barnacle_seg_best.pt)
│   ├── species_classifier/  # ResNet-18 weights
│   └── sam2/                # SAM2 checkpoint
├── data/
│   ├── settings.json        # App configuration (plate dimensions, thresholds, species)
│   └── barnacle_counter.db  # SQLite database (SQLAlchemy + Alembic)
├── exports/         # Generated CSV and ZIP exports
├── scripts/         # setup.py, training helpers, evaluation scripts
├── docs/            # MkDocs documentation source
└── claude/          # Architecture notes and implementation plans
```
## Key settings

All runtime parameters are stored in `data/settings.json` and editable from the Settings page in the UI. Important fields:

| Setting | Default | Description |
| --- | --- | --- |
| `plate.width_mm` / `plate.height_mm` | null | Physical plate dimensions; required for mm coordinate output |
| `plate.washer_diameter_mm` | null | Excludes the central washer from counts |
| `plate.edge_exclusion_margin_mm` | 0 | Additional border width to exclude |
| `detection.min_barnacle_area_px` | 150.0 | Minimum barnacle area filter |
| `detection.max_barnacle_area_px` | 30000.0 | Maximum barnacle area filter |
| `detection.confidence_threshold` | 0.15 | YOLO detection confidence cutoff |
| `detection.species_uncertain_threshold` | 0.5 | Classifier score below which a detection is flagged for manual review |
| `detection.max_det` | 1500 | Maximum detections per image |
| `active_learning.min_reviewed_images` | 10 | Reviewed images required before retraining is enabled |

Species are configured in the `species` array. Two species are active by default: White barnacle (id 1) and Dark barnacle (id 2).

## Exports

Three export formats are available from the Export page:

- **Per-plate summary CSV** — total count per species, plate area, density
- **Per-barnacle CSV** — one row per individual with x\_mm, y\_mm, area\_mm2, equivalent\_diameter\_mm, and species; formatted for direct import into R
- **Annotated image ZIP** — plate photos with detection overlays drawn

---