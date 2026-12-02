"""SQLAlchemy models and database initialisation for BarnacleCounter."""
import json
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey,
    Integer, String, Text, create_engine, event,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

DB_PATH = Path(__file__).parent.parent.parent / "data" / "barnacle_counter.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

# Enable WAL mode for better concurrent read performance
@event.listens_for(engine, "connect")
def _set_wal_mode(dbapi_conn, _):
    dbapi_conn.execute("PRAGMA journal_mode=WAL")
    dbapi_conn.execute("PRAGMA foreign_keys=ON")


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Schema version — checked by Alembic on startup
# ---------------------------------------------------------------------------

class SchemaVersion(Base):
    __tablename__ = "schema_version"
    id = Column(Integer, primary_key=True)
    version = Column(String, nullable=False, default="0.1.0")
    applied_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Species configuration
# ---------------------------------------------------------------------------

class Species(Base):
    __tablename__ = "species"
    id = Column(Integer, primary_key=True)          # 0 = undifferentiated
    name = Column(String, nullable=False)
    dot_color_hsv_json = Column(Text)               # JSON: {h_min,h_max,s_min,s_max,v_min,v_max}
    dot_color_hsv_wrap_json = Column(Text)          # optional second HSV range (e.g. red wrap)
    display_color_hex = Column(String(9), nullable=False, default="#888888")
    active = Column(Boolean, nullable=False, default=True)
    is_undifferentiated = Column(Boolean, nullable=False, default=False)

    annotations = relationship("Annotation", back_populates="species")

    @property
    def dot_color_hsv(self):
        return json.loads(self.dot_color_hsv_json) if self.dot_color_hsv_json else None

    @property
    def dot_color_hsv_wrap(self):
        return json.loads(self.dot_color_hsv_wrap_json) if self.dot_color_hsv_wrap_json else None


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

class Image(Base):
    __tablename__ = "images"
    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String, nullable=False, unique=True)
    plate_id = Column(String)           # e.g. "1B08N"
    # LEGACY columns — do not use for analysis; kept because existing code may reference them.
    # `site` was mis-populated with the trial digit ('1'), NOT the site letter.
    #   Use `trial` (Integer) instead.
    site = Column(String)               # LEGACY: holds trial digit, not site. Use `trial`.
    # `block` was populated with the site letter ('B' = Boiler) but is poorly named.
    #   Use `site_letter` (TEXT) instead.
    block = Column(String)              # LEGACY: holds site letter. Use `site_letter`.
    # Parsed plate-ID fields (added via migration; nullable, no default)
    trial = Column(Integer)             # leading digit: 1, 2, 3 …
    site_letter = Column(String)        # site letter derived from block (e.g. 'B' = Boiler)
    treatment_code = Column(Integer)    # 0 = no predator, 1 = predator
    plate_num = Column(Integer)         # 1–2 digit plate number
    placement = Column(String)          # N/C (trial 1); R/G (trials 2–3)
    # NOTE: `zone`, `plot`, and `treatment` columns were dropped from the DB (2026-11-29)
    # as they contained only mis-parsed data from the old filename convention.
    capture_date = Column(DateTime)
    file_hash = Column(String(32))      # MD5, for duplicate detection
    review_status = Column(String, nullable=False, default="unprocessed")
    # unprocessed | processing | processed | reviewed | confirmed_zero | excluded
    quality_flag = Column(Boolean, default=False)
    quality_flag_reason = Column(Text)
    processing_status = Column(String, default="unprocessed")
    # unprocessed | success | plate_detection_failed | excluded_quality_flag
    currently_editing_by = Column(String)   # reviewer name, None if not locked
    editing_started_at = Column(DateTime)

    geometry = relationship("PlateGeometry", back_populates="image", uselist=False)
    annotations = relationship("Annotation", back_populates="image", cascade="all, delete-orphan")
    audit_entries = relationship("AuditLog", back_populates="image", cascade="all, delete-orphan")


# ---------------------------------------------------------------------------
# Plate geometry — derived during processing
# ---------------------------------------------------------------------------

class PlateGeometry(Base):
    __tablename__ = "plate_geometry"
    id = Column(Integer, primary_key=True, autoincrement=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, unique=True)

    # Raw pixel measurements
    plate_area_px = Column(Float)
    washer_area_px = Column(Float)
    edge_margin_area_px = Column(Float)
    effective_area_px = Column(Float)

    # Scale calibration
    px_per_mm = Column(Float)
    plate_width_mm = Column(Float)
    plate_height_mm = Column(Float)

    # Real-world areas (mm²)
    plate_area_mm2 = Column(Float)
    washer_area_mm2 = Column(Float)
    edge_margin_area_mm2 = Column(Float)
    effective_area_mm2 = Column(Float)

    # Affine transform from full image px to plate mm coordinates
    # Stored as JSON 3×3 matrix: [[a,b,c],[d,e,f],[0,0,1]]
    affine_transform_json = Column(Text)

    # Plate boundary corners in original image px (JSON: [[x0,y0],[x1,y1],[x2,y2],[x3,y3]])
    plate_corners_json = Column(Text)
    # Washer in original image px (JSON: {cx, cy, radius})
    washer_json = Column(Text)

    image = relationship("Image", back_populates="geometry")

    @property
    def affine_transform(self):
        return json.loads(self.affine_transform_json) if self.affine_transform_json else None

    @property
    def plate_corners(self):
        return json.loads(self.plate_corners_json) if self.plate_corners_json else None

    @property
    def washer(self):
        return json.loads(self.washer_json) if self.washer_json else None


# ---------------------------------------------------------------------------
# Annotations — one row per detected / annotated barnacle
# ---------------------------------------------------------------------------

class Annotation(Base):
    __tablename__ = "annotations"
    id = Column(Integer, primary_key=True, autoincrement=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False)
    species_id = Column(Integer, ForeignKey("species.id"), nullable=True)  # None = uncertain

    # Coordinates in original image pixels
    x_px = Column(Float)
    y_px = Column(Float)
    # Coordinates in plate mm space (origin = top-left of effective plate area)
    x_mm = Column(Float)
    y_mm = Column(Float)

    # Segmentation mask as JSON polygon [[x,y], ...]
    mask_polygon_json = Column(Text)
    area_px2 = Column(Float)
    area_mm2 = Column(Float)
    equivalent_diameter_mm = Column(Float)

    # Provenance
    source = Column(String, nullable=False, default="predicted")
    # imported | manual | predicted | predicted_v2 | ...
    model_version = Column(String)
    confidence = Column(Float)

    # Review state
    species_uncertain = Column(Boolean, default=False)
    reviewer_confirmed = Column(Boolean, default=False)
    reviewer_id = Column(String)       # for future inter-rater reliability
    flagged = Column(Boolean, default=False)

    image = relationship("Image", back_populates="annotations")
    species = relationship("Species", back_populates="annotations")

    @property
    def mask_polygon(self):
        return json.loads(self.mask_polygon_json) if self.mask_polygon_json else None


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------

class AuditLog(Base):
    __tablename__ = "audit_log"
    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    reviewer_id = Column(String)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=True)
    annotation_id = Column(Integer, nullable=True)  # may reference deleted rows
    action = Column(String, nullable=False)
    # add | delete | change_species | change_position | confirm_species |
    # mark_reviewed | confirmed_zero | flag_image | quality_flag
    old_value_json = Column(Text)
    new_value_json = Column(Text)

    image = relationship("Image", back_populates="audit_entries")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_db():
    """FastAPI dependency — yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables. Called on first run before Alembic takes over."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)


def seed_species_from_settings(db: Session, settings_path: Path):
    """Populate the species table from settings.json if empty."""
    if db.query(Species).count() > 0:
        return
    with open(settings_path) as f:
        settings = json.load(f)
    for sp in settings["species"]:
        db.add(Species(
            id=sp["id"],
            name=sp["name"],
            dot_color_hsv_json=json.dumps(sp["dot_color_hsv"]) if sp.get("dot_color_hsv") else None,
            dot_color_hsv_wrap_json=json.dumps(sp["dot_color_hsv_wrap"]) if sp.get("dot_color_hsv_wrap") else None,
            display_color_hex=sp["display_color_hex"],
            active=sp["active"],
            is_undifferentiated=sp.get("is_undifferentiated", False),
        ))
    db.commit()
