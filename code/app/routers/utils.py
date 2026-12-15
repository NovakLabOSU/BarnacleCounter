"""Shared utilities for routers."""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent.parent
SETTINGS_PATH = ROOT / "data" / "settings.json"


def load_conf_threshold() -> float:
    """Return the detection confidence_threshold from settings.json (default 0.15)."""
    try:
        s = json.loads(SETTINGS_PATH.read_text())
        return float(s.get("detection", {}).get("confidence_threshold", 0.15))
    except Exception:
        return 0.15
