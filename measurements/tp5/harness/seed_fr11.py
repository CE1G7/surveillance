"""Seed a dataset for VT-11.1 (FR-11 search and filter correctness).

VT-11.1 needs at least two hundred events with known camera, area, detection
time, review status and detection confidence. The demo fixture carries twelve,
so this writes a controlled set on top of it.

Rows are written straight to the database rather than through the edge ingest
endpoint, because this fixture exists to exercise dashboard querying and not
ingest. Identifiers are uuid5 over a fixed namespace, so a second run replaces
the same rows and `--clean` removes exactly these and nothing else.

Run from the api directory with its venv, so that python-dotenv finds api/.env:
    cd api && ./venv/Scripts/python.exe ../measurements/tp5/harness/seed_fr11.py
"""
import argparse, json, sys, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "api"))

from sqlalchemy import delete, select, text          # noqa: E402
from app.config import database_url                    # noqa: E402
from app.db import SessionLocal, init_engine           # noqa: E402
from app.models import Camera, Event                   # noqa: E402

NS = uuid.uuid5(uuid.NAMESPACE_URL, "tp5-fr11-fixture")
COUNT = 220
# Confidence values are drawn from a closed set, so that a threshold can be set
# exactly equal to a stored value. VT-11.1 requires that such a threshold
# include the event, which the backend's >= comparison should satisfy.
CONFIDENCES = [0.30, 0.45, 0.50, 0.615, 0.72, 0.80, 0.915, 0.99]
# Detection times land inside six whole UTC days. The last day is the boundary
# the end-date criterion is tested on.
DAY0 = datetime(2026, 12, 10, tzinfo=timezone.utc)
DAYS = 6


def rows(cameras):
    out = []
    for i in range(COUNT):
        cam = cameras[i % len(cameras)]
        day = i % DAYS
        # spread within the day, and put a few events late on the last day
        hour = (i * 7) % 24
        minute = (i * 13) % 60
        detected = DAY0 + timedelta(days=day, hours=hour, minutes=minute, seconds=i % 60)
        conf = CONFIDENCES[i % len(CONFIDENCES)]
        starred = (i % 5 == 0)
        has_clip = (i % 3 != 0)
        out.append(dict(
            id=uuid.uuid5(NS, str(i)),
            camera_id=cam.id,
            area_id=cam.area_id,
            detected_at=detected,
            confidence=conf,
            starred=starred,
            clip_path=f"tp5-fr11/{i}.mp4" if has_clip else None,
            clip_size_bytes=1024 + i if has_clip else None,
            snapshot_path=f"tp5-fr11/{i}.jpg",
            config_version=1,
            zone_id=None,
            bbox=None,
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", help="delete this fixture's rows and exit")
    args = ap.parse_args()
    init_engine(database_url())
    with SessionLocal() as s:
        cameras = list(s.scalars(select(Camera).order_by(Camera.id)))
        if not cameras:
            sys.exit("no cameras; seed the demo fixture first")
        data = rows(cameras)
        ids = [r["id"] for r in data]
        n = s.execute(delete(Event).where(Event.id.in_(ids))).rowcount
        if args.clean:
            s.commit()
            print(f"removed {n} fixture rows")
            return
        for r in data:
            s.add(Event(**r))
        s.commit()
        total = s.scalar(text("select count(*) from events"))
        print(f"replaced {n}, inserted {len(data)}, events in table now {total}")
    truth = [
        {k: (str(v) if isinstance(v, uuid.UUID) else v.isoformat() if isinstance(v, datetime) else v)
         for k, v in r.items()}
        for r in data
    ]
    out = Path(__file__).resolve().parents[1] / "fr11-ground-truth.json"
    out.write_text(json.dumps({
        "cameras": [{"id": c.id, "area_id": c.area_id} for c in cameras],
        "count": len(truth), "events": truth}, indent=1), encoding="utf-8")
    print(f"ground truth -> {out.name}")


if __name__ == "__main__":
    main()
