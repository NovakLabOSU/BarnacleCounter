# BarnacleCounter

A locally-hosted web app for automatically detecting, counting, and measuring barnacles in high-resolution photographs of intertidal settling plates.

## What it does

- Detects and segments barnacles in 5408×3600 px JPEG images using a single-class YOLOv8-seg model
- Locates plate boundaries and central washers using classical computer vision; excludes the washer and an optional edge-exclusion margin from counts
- Outputs per-barnacle measurements — x/y coordinates in mm, area in mm2, equivalent diameter — in an R-ready CSV
- Supports active-learning retraining from a database of 15 annotated training plates (~92,000 hand-placed dots)

## Requirements

- Python 3.12+; tested on 3.12 to 3.14 (3.13 recommended). On Python 3.15 the install may fail for now, because some dependencies don't publish 3.15 builds yet
- Git with [Git LFS](https://git-lfs.com) installed before cloning. Clone the repository rather than downloading the ZIP from GitHub: the ZIP contains small placeholder files instead of the model weights and database
- PyTorch with hardware acceleration: Apple Silicon MPS or NVIDIA CUDA GPU recommended; CPU-only is supported but slow
- 16 GB RAM minimum; 20 GB free disk space (images + model weights + annotated exports)
- Note: YOLOv8-seg (Ultralytics) is AGPL-3.0 licensed; copyleft requirements apply for any public distribution

## Quick start

```bash
# 1. Set up environment (creates .venv, installs PyTorch for your hardware, all deps, SAM2 weights)
python3 scripts/setup.py

# 2. Activate the virtual environment
source .venv/bin/activate

# 3. Pull YOLO model weights via Git LFS; download SAM2 weights and training data
git lfs pull
python3 scripts/download_assets.py

# 4. Launch the server
uvicorn code.app.main:app --reload
```

On Windows (PowerShell), use the `py` launcher to pick a supported Python version, and the Windows activation script:

```powershell
py -3.13 scripts/setup.py
.venv\Scripts\Activate.ps1
git lfs pull
python scripts/download_assets.py
uvicorn code.app.main:app --reload
```

If you ran setup with an unsupported Python version first, delete the `.venv` folder before running it again.

Models are pulled from <https://huggingface.co/marknovak/barnacle-counter> and data from <https://huggingface.co/datasets/marknovak/barnacle-counter-data>.

Open <http://localhost:8000> in your browser. The database and a default `data/settings.json` are created automatically on first launch.

## Image verification and model improvement (active learning/fine-tuning)

After detection runs on a plate, the image moves to the Review page, where you can confirm or correct the results before the image is counted as reviewed.

Detections below the confidence threshold are flagged as uncertain and queued in a confirmation panel. You step through each one — shown as a zoomed crop with surrounding context — and confirm or mark it uncountable. The "Mark as Reviewed" button stays locked until every flagged detection is resolved.

On the full-resolution image the reviewer can also add barnacles the detector missed, delete false detections, and drag centroids to better positions. All edits are written to an audit log.

A second reviewer can enable blind review mode, which hides all existing predictions so they can annotate from scratch independently. The reviewer's ID is recorded per annotation, making later comparison between reviewers straightforward.

The **Barnacle Classifications** page provides a companion individual-level workflow: browse close-up crops of every detected barnacle, click **Keep** to confirm a true positive, or **Delete** to remove a false positive. A source filter lets you restrict the view to imported annotations, model detections, or manually added dots. Any Keep/Delete actions are saved immediately and reflected when the plate is next opened in the Review page.

Once enough plates have been marked reviewed at the plate level (default: 10, set by `active_learning.min_reviewed_images`), the Training page unlocks a **Start Retraining** button. Keep and Delete actions made on the Barnacle Classifications page count toward retraining once the corresponding plate is marked reviewed. A blue nudge banner on the Barnacle Classifications page indicates how many plates are ready for plate-level review. After retraining, a before/after metrics table lets the researcher compare the new model against the previous one; updated weights are reloaded without a server restart.

## Re-training

From the Training page, trigger a YOLOv8-seg fine-tuning run on all reviewed plates in the database. Retraining requires at least 10 reviewed images (configurable via `active_learning.min_reviewed_images`). Updated weights are saved to `models/yolo/` and the app reloads them without a server restart. Training runs on the same hardware device used for inference (MPS or CUDA).

After training completes, deploy the new model and record it as a GitHub release:

```bash
cp models/yolo/barnacle_seg_vXX/weights/best.pt models/yolo/barnacle_seg_best.pt
git add models/yolo/barnacle_seg_best.pt
git commit -m "Deploy vXX: mAP50=0.NNN, R=0.NNN"
git tag vXX-YYYY-MM-DD
git push && git push --tags
```

Then on GitHub: **Releases → Draft a new release** → select the tag → attach `barnacle_seg_best.pt` as a release asset → record metrics in the release notes. To roll back: download the `.pt` from the corresponding release and copy it to `models/yolo/barnacle_seg_best.pt`, or `git checkout <tag> -- models/yolo/barnacle_seg_best.pt`.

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
│       └── trainer.py              # Active-learning fine-tuning
├── models/
│   ├── yolo/                # YOLOv8-seg weights (barnacle_seg_best.pt)
│   └── sam2/                # SAM2 checkpoint
├── data/
│   ├── settings.json        # App configuration (plate dimensions, thresholds, species)
│   └── barnacle_counter.db  # SQLite database (SQLAlchemy)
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
| `detection.species_uncertain_threshold` | 0.5 | Confidence below which a detection is flagged for manual review |
| `detection.max_det` | 1500 | Maximum detections per image |
| `active_learning.min_reviewed_images` | 10 | Reviewed images required before retraining is enabled |

Species are configured in the `species` array. One species is active by default: Barnacle (id 1).

## Exports

Three export formats are available from the Export page:

- **Per-plate summary CSV** — total count per species, plate area, density
- **Per-barnacle CSV** — one row per individual with x\_mm, y\_mm, area\_mm2, equivalent\_diameter\_mm, and species; formatted for direct import into R
- **Annotated image ZIP** — plate photos with detection overlays drawn

---