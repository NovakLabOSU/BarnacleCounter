"""BarnacleCounter FastAPI application entry point."""
import json
import os
import signal
import threading
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from code.data.database import Base, engine
from code.app.routers import images, annotations, predict, export, settings, train

ROOT = Path(__file__).parent.parent.parent
SETTINGS_PATH = ROOT / "data" / "settings.json"
STATIC_DIR = Path(__file__).parent / "static"

Base.metadata.create_all(bind=engine)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Create default settings.json if it does not exist."""
    if not SETTINGS_PATH.exists():
        defaults = {
            "plate": {
                "width_mm": None,
                "height_mm": None,
                "washer_diameter_mm": None,
                "edge_exclusion_margin_mm": 0.0,
            },
            "detection": {
                "min_barnacle_area_px": 150.0,
                "max_barnacle_area_px": 30000.0,
                "circularity_threshold": 0.4,
                "confidence_threshold": 0.15,
            },
            "active_learning": {
                "min_reviewed_images": 10,
            },
            "species": [
                {
                    "id": 1,
                    "name": "Barnacle",
                    "active": True,
                    "is_undifferentiated": False,
                    "dot_color_hsv": {"h_min": 0, "h_max": 10, "s_min": 150, "s_max": 255, "v_min": 150, "v_max": 255},
                    "dot_color_hsv_wrap": {"h_min": 170, "h_max": 180, "s_min": 150, "s_max": 255, "v_min": 150, "v_max": 255},
                    "display_color_hex": "#0072B2",
                },
                {
                    "id": 0,
                    "name": "Undifferentiated",
                    "active": True,
                    "is_undifferentiated": True,
                    "dot_color_hsv": {"h_min": 0, "h_max": 180, "s_min": 0, "s_max": 50, "v_min": 0, "v_max": 50},
                    "display_color_hex": "#999999",
                },
            ],
        }
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(defaults, indent=2))
    yield


app = FastAPI(
    title="BarnacleCounter",
    description="Automated barnacle detection and counting for intertidal settling plates.",
    version="0.1.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(images.router,      prefix="/api/images",      tags=["images"])
app.include_router(annotations.router, prefix="/api/annotations",  tags=["annotations"])
app.include_router(predict.router,     prefix="/api/predict",      tags=["predict"])
app.include_router(export.router,      prefix="/api/export",       tags=["export"])
app.include_router(settings.router,    prefix="/api/settings",     tags=["settings"])
app.include_router(train.router,       prefix="/api/train",         tags=["training"])

@app.post("/api/shutdown")
def shutdown():
    """Gracefully shut down the server by sending SIGTERM after a short delay."""
    def _send_sigterm():
        import time
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_send_sigterm, daemon=True).start()
    return {"status": "shutting down"}


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
