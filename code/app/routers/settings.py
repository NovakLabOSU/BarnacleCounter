"""Settings router — read/write settings.json, backup/restore."""
import io
import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse

ROOT = Path(__file__).parent.parent.parent.parent
SETTINGS_PATH = ROOT / "data" / "settings.json"
DB_PATH = ROOT / "data" / "barnacle_counter.db"
DATA_DIR = ROOT / "data"

router = APIRouter()


# ---------------------------------------------------------------------------
# Read settings
# ---------------------------------------------------------------------------

@router.get("")
def get_settings():
    if not SETTINGS_PATH.exists():
        raise HTTPException(status_code=404, detail="settings.json not found")
    with open(SETTINGS_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Write settings
# ---------------------------------------------------------------------------

@router.put("")
def put_settings(body: dict):
    _validate_settings(body)
    SETTINGS_PATH.write_text(json.dumps(body, indent=2))
    return {"status": "saved"}


@router.patch("")
def patch_settings(body: dict):
    """Merge partial settings update into existing settings.json."""
    if not SETTINGS_PATH.exists():
        raise HTTPException(status_code=404, detail="settings.json not found")
    with open(SETTINGS_PATH) as f:
        current = json.load(f)
    _deep_merge(current, body)
    _validate_settings(current)
    SETTINGS_PATH.write_text(json.dumps(current, indent=2))
    return {"status": "updated"}


# ---------------------------------------------------------------------------
# Backup
# ---------------------------------------------------------------------------

@router.get("/backup.zip")
def download_backup():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if SETTINGS_PATH.exists():
            zf.write(SETTINGS_PATH, "settings.json")
        if DB_PATH.exists():
            zf.write(DB_PATH, "barnacle_counter.db")

        # Count records for manifest
        manifest = {
            "app_version": "0.1.0",
            "backup_date": datetime.now().isoformat(),
            "settings_included": SETTINGS_PATH.exists(),
            "database_included": DB_PATH.exists(),
        }
        zf.writestr("backup_manifest.json", json.dumps(manifest, indent=2))

    buf.seek(0)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=barnacle_counter_backup_{ts}.zip"},
    )


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------

@router.post("/restore")
async def restore_backup(file: UploadFile = File(...)):
    data = await file.read()
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Not a valid ZIP file")

    names = zf.namelist()
    if "backup_manifest.json" not in names:
        raise HTTPException(status_code=400, detail="Not a BarnacleCounter backup (missing manifest)")

    manifest = json.loads(zf.read("backup_manifest.json"))

    # Snapshot current DB before overwriting
    if DB_PATH.exists():
        snap = DATA_DIR / "pre_restore_snapshot.db"
        shutil.copy2(DB_PATH, snap)

    if "settings.json" in names:
        SETTINGS_PATH.write_bytes(zf.read("settings.json"))

    if "barnacle_counter.db" in names:
        DB_PATH.write_bytes(zf.read("barnacle_counter.db"))

    return {
        "status": "restored",
        "backup_date": manifest.get("backup_date"),
        "app_version": manifest.get("app_version"),
        "snapshot_saved": DB_PATH.exists(),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_settings(s: dict):
    if "species" not in s:
        raise HTTPException(status_code=422, detail="settings must include 'species'")
    for sp in s["species"]:
        if "id" not in sp or "name" not in sp:
            raise HTTPException(status_code=422, detail="Each species needs 'id' and 'name'")


def _deep_merge(base: dict, override: dict):
    for k, v in override.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
