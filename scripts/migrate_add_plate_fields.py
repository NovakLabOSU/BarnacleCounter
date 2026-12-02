"""Migration: add parsed plate-ID columns to the images table.

New columns (added only if absent):
  trial INTEGER, treatment_code INTEGER, plate_num INTEGER, placement TEXT
  (site TEXT is skipped — it already exists in the schema)

Plate ID regex: ^(\d)([A-Z])([01])(\d{1,2})([A-Z])$
"""
import re
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "data" / "barnacle_counter.db"
PLATE_RE = re.compile(r"^(\d)([A-Z])([01])(\d{1,2})([A-Z])$")

# Columns to add: (column_name, sql_type)
NEW_COLUMNS = [
    ("trial", "INTEGER"),
    # "site" skipped — already exists in the schema
    ("treatment_code", "INTEGER"),
    ("plate_num", "INTEGER"),
    ("placement", "TEXT"),
]


def get_existing_columns(conn):
    cur = conn.execute("PRAGMA table_info(images)")
    return {row[1] for row in cur.fetchall()}


def add_missing_columns(conn, existing):
    added = []
    for col, col_type in NEW_COLUMNS:
        if col not in existing:
            conn.execute(f"ALTER TABLE images ADD COLUMN {col} {col_type}")
            added.append(col)
            print(f"  Added column: {col} {col_type}")
        else:
            print(f"  Skipped (already exists): {col}")
    conn.commit()
    return added


def parse_plate_id(plate_id):
    """Return (trial, site_letter, treatment_code, plate_num, placement) or None."""
    if not plate_id:
        return None
    m = PLATE_RE.match(plate_id)
    if not m:
        return None
    return (
        int(m.group(1)),   # trial
        m.group(2),         # site letter
        int(m.group(3)),   # treatment_code
        int(m.group(4)),   # plate_num
        m.group(5),         # placement
    )


def populate_columns(conn):
    rows = conn.execute("SELECT id, plate_id, filename FROM images").fetchall()
    skipped = []
    updated = 0

    for row_id, plate_id, filename in rows:
        # Fall back to filename stem if plate_id is absent
        source = plate_id or Path(filename).stem
        parsed = parse_plate_id(source)
        if parsed is None:
            skipped.append((row_id, source))
            continue
        trial, _site, treatment_code, plate_num, placement = parsed
        conn.execute(
            """UPDATE images
               SET trial = ?, treatment_code = ?, plate_num = ?, placement = ?
               WHERE id = ?""",
            (trial, treatment_code, plate_num, placement, row_id),
        )
        updated += 1

    conn.commit()
    return updated, skipped


def verify(conn):
    cur = conn.execute(
        """SELECT plate_id, trial, site, treatment_code, plate_num, placement
           FROM images
           ORDER BY plate_id"""
    )
    rows = cur.fetchall()
    header = f"{'plate_id':<12} {'trial':>5} {'site':>6} {'treatment_code':>14} {'plate_num':>9} {'placement':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        plate_id, trial, site, tc, pnum, placement = r
        print(f"{str(plate_id):<12} {str(trial):>5} {str(site):>6} {str(tc):>14} {str(pnum):>9} {str(placement):>9}")
    return rows


def main():
    print(f"Database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)

    print("\n=== Step 1: Existing columns ===")
    existing = get_existing_columns(conn)
    print("  " + ", ".join(sorted(existing)))

    print("\n=== Step 2: Adding new columns ===")
    added = add_missing_columns(conn, existing)

    print("\n=== Step 3: Populating parsed values ===")
    updated, skipped = populate_columns(conn)
    print(f"  Updated {updated} rows.")
    if skipped:
        print(f"  Skipped {len(skipped)} rows (no regex match):")
        for row_id, pid in skipped:
            print(f"    id={row_id}  plate_id/stem={pid!r}")
    else:
        print("  No rows skipped — all plate IDs parsed successfully.")

    print("\n=== Step 4: Verification ===")
    rows = verify(conn)

    print(f"\n  Total rows verified: {len(rows)}")

    conn.close()
    print("\nMigration complete.")


if __name__ == "__main__":
    main()
