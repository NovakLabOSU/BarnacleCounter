"""
download_assets.py — Pull models and data from HuggingFace after cloning.

Usage:
    python scripts/download_assets.py

Both repos are public; no token is required.
"""

import sys
import os

# ---------------------------------------------------------------------------
# Check that huggingface_hub is available before importing anything else
# ---------------------------------------------------------------------------
try:
    from huggingface_hub import hf_hub_download, snapshot_download
except ImportError:
    print(
        "ERROR: huggingface_hub is not installed.\n"
        "Install it with:  pip install huggingface_hub\n"
        "or install all project dependencies with:  pip install -r requirements.txt"
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Repo identifiers
# ---------------------------------------------------------------------------
MODEL_REPO = "marknovak/barnacle-counter"
DATA_REPO  = "marknovak/barnacle-counter-data"

# ---------------------------------------------------------------------------
# Resolve paths relative to the repo root (one level up from scripts/)
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def repo_path(*parts):
    return os.path.join(REPO_ROOT, *parts)

# ---------------------------------------------------------------------------
# Ensure destination directories exist
# ---------------------------------------------------------------------------
for d in [
    repo_path("models", "yolo"),
    repo_path("models", "yolo", "barnacle_seg_v2"),
    repo_path("models", "species_classifier"),
    repo_path("images"),
    repo_path("data"),
]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Download from the model repo
# ---------------------------------------------------------------------------
print("=== Downloading model weights from", MODEL_REPO, "===")

print("  barnacle_seg_best.pt ...")
hf_hub_download(
    repo_id=MODEL_REPO,
    repo_type="model",
    filename="barnacle_seg_best.pt",
    local_dir=repo_path("models", "yolo"),
)

print("  barnacle_seg_v2/ folder ...")
snapshot_download(
    repo_id=MODEL_REPO,
    repo_type="model",
    allow_patterns="barnacle_seg_v2/**",
    local_dir=repo_path("models", "yolo"),
)

print("  species_classifier/best_crop48px.pth ...")
hf_hub_download(
    repo_id=MODEL_REPO,
    repo_type="model",
    filename="species_classifier/best_crop48px.pth",
    local_dir=repo_path("models", "species_classifier"),
)

# ---------------------------------------------------------------------------
# Download from the dataset repo
# ---------------------------------------------------------------------------
print()
print("=== Downloading data from", DATA_REPO, "===")

print("  images/ folder ...")
snapshot_download(
    repo_id=DATA_REPO,
    repo_type="dataset",
    allow_patterns="images/**",
    local_dir=repo_path("images"),
)

print("  barnacle_counter.db ...")
hf_hub_download(
    repo_id=DATA_REPO,
    repo_type="dataset",
    filename="barnacle_counter.db",
    local_dir=repo_path("data"),
)

print("  yolo_tiles_v2/ folder ...")
snapshot_download(
    repo_id=DATA_REPO,
    repo_type="dataset",
    allow_patterns="yolo_tiles_v2/**",
    local_dir=repo_path("data"),
)

print("  yolo_dataset_v2/ folder ...")
snapshot_download(
    repo_id=DATA_REPO,
    repo_type="dataset",
    allow_patterns="yolo_dataset_v2/**",
    local_dir=repo_path("data"),
)

print("  species_classifier_diagnostics/ folder ...")
snapshot_download(
    repo_id=DATA_REPO,
    repo_type="dataset",
    allow_patterns="species_classifier_diagnostics/**",
    local_dir=repo_path("data"),
)

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
print()
print("Done. Launch the app with: uvicorn code.app.main:app --reload")
