#!/usr/bin/env python3
"""
BarnacleCounter setup script.
Run once after cloning:
    macOS/Linux:  python3 scripts/setup.py
    Windows:      py -3.13 scripts/setup.py
"""
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent.parent
VENV = ROOT / ".venv"
# A virtual environment keeps its programs in .venv/bin on macOS/Linux
# and in .venv\Scripts (as .exe files) on Windows.
IS_WINDOWS = platform.system() == "Windows"
VENV_BIN = VENV / ("Scripts" if IS_WINDOWS else "bin")
PYTHON = VENV_BIN / ("python.exe" if IS_WINDOWS else "python")
PIP = VENV_BIN / ("pip.exe" if IS_WINDOWS else "pip")
MODELS_SAM2 = ROOT / "models" / "sam2"

SAM2_WEIGHTS = {
    "sam2_hiera_large.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    "sam2_hiera_base_plus.pt": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
}


def run(cmd, **kwargs):
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def detect_hardware():
    """Return ('cuda'|'mps'|'cpu', description, recommended_sam2_variant)."""
    system = platform.system()
    machine = platform.machine()

    if system == "Darwin" and machine == "arm64":
        # Check unified memory
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
            )
            mem_gb = int(result.stdout.strip()) // (1024**3)
        except Exception:
            mem_gb = 8
        if mem_gb >= 16:
            return "mps", f"Apple Silicon ({mem_gb} GB unified RAM)", "large"
        return "mps", f"Apple Silicon ({mem_gb} GB unified RAM)", "base_plus"

    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory // (1024**3)
            variant = "large" if vram >= 8 else "base_plus"
            return "cuda", f"NVIDIA {name} ({vram} GB VRAM)", variant
    except ImportError:
        pass

    return "cpu", "CPU only (slow — consider Low-Resolution mode in app settings)", "base_plus"


def install_torch(backend: str):
    """Install the correct torch build for the detected backend."""
    if backend == "cuda":
        run([PIP, "install", "torch", "torchvision", "--index-url",
             "https://download.pytorch.org/whl/cu121"])
    elif backend == "mps":
        run([PIP, "install", "torch", "torchvision"])  # MPS included in default macOS build
    else:
        run([PIP, "install", "torch", "torchvision", "--index-url",
             "https://download.pytorch.org/whl/cpu"])


def download_sam2_weights(variant: str):
    """Download SAM2 model weights if not already present."""
    MODELS_SAM2.mkdir(parents=True, exist_ok=True)
    key = "sam2_hiera_large.pt" if variant == "large" else "sam2_hiera_base_plus.pt"
    dest = MODELS_SAM2 / key
    if dest.exists():
        print(f"  SAM2 weights already present: {dest.name}")
        return
    url = SAM2_WEIGHTS[key]
    print(f"  Downloading SAM2 weights ({key}) — ~1.5 GB, please wait...")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_progress)
        print()
        print(f"  Saved to {dest}")
    except Exception as e:
        print(f"  WARNING: Download failed ({e}). Download manually from:\n  {url}")
        print(f"  and place it at: {dest}")


def _progress(block, block_size, total):
    downloaded = block * block_size
    if total > 0:
        pct = min(downloaded * 100 / total, 100)
        bar = "=" * int(pct / 2)
        print(f"\r  [{bar:<50}] {pct:.0f}%", end="", flush=True)


def main():
    print("\n=== BarnacleCounter Setup ===\n")

    if sys.version_info < (3, 12):
        print("ERROR: Python 3.12+ required.")
        sys.exit(1)
    if sys.version_info >= (3, 15):
        # As of Dec 2026, pycocotools, and scikit-image and pyclipper (via
        # easyocr), don't publish Python 3.15 builds, so pip tries to compile
        # them, which usually fails without a C compiler (e.g. on Windows).
        print("WARNING: BarnacleCounter is tested on Python 3.12-3.14.")
        print("  On newer Python, some dependencies may need compiling and the")
        print("  install can fail. If it does, delete the .venv folder and rerun")
        print("  with an older Python, e.g. on Windows:  py -3.13 scripts/setup.py\n")

    if not VENV.exists():
        print("Creating virtual environment...")
        subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)

    backend, description, sam2_variant = detect_hardware()
    print(f"Detected hardware: {description}")
    print(f"Backend: {backend}  |  SAM2 variant: {sam2_variant}\n")

    # Estimate processing time
    times = {
        "cuda": ("7–10 hours", "SAM2-Large"),
        "mps": ("17–23 hours", "SAM2-Large"),
        "cpu": ("1.5–2 days (low-res mode)", "SAM2-Base+"),
    }
    est, model = times[backend]
    print(f"Estimated time for 200 images: {est} using {model}\n")

    print("Installing PyTorch...")
    install_torch(backend)

    print("\nInstalling remaining dependencies...")
    run([PIP, "install", "-r", ROOT / "requirements.txt"])

    print("\nDownloading SAM2 model weights...")
    download_sam2_weights(sam2_variant)

    print("\nInitialising database...")
    # No Alembic config ships with the repo; create any missing tables directly
    # (existing tables and data are left alone). The app does the same on start.
    run([PYTHON, "-c", "from code.data.database import init_db; init_db()"], cwd=ROOT)

    print("\n✓ Setup complete. Start the app with:\n")
    if IS_WINDOWS:
        print(r"    .venv\Scripts\Activate.ps1")
        print("    python scripts/download_assets.py")
    else:
        print("    source .venv/bin/activate")
        print("    python3 scripts/download_assets.py")
    print("    uvicorn code.app.main:app --reload\n")


if __name__ == "__main__":
    main()
