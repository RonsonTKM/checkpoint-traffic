#!/usr/bin/env python3
"""Save sample images from every logged camera at a few peak times into docs/samples/ (for drawing lane zones)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect, backfill, datetime as dt

TIMES = ["05/12/2026 07:00", "04/12/2026 18:30", "06/12/2026 21:00", "07/12/2026 07:00"]  # Sat AM, Fri PM, Sun PM, Mon AM
out = collect.ROOT / "docs" / "samples"
out.mkdir(parents=True, exist_ok=True)
for t in TIMES:
    at = dt.datetime.strptime(t, "%d/%m/%Y %H:%M").replace(tzinfo=collect.SGT)
    for cid, info in backfill.snapshot(at).items():
        r = collect.session.get(info["url"], timeout=30)
        if r.ok:
            (out / f"{cid}_{at:%Y%m%d_%H%M}.jpg").write_bytes(r.content)
            print("saved", cid, t)
