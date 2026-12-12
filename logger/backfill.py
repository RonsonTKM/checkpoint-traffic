#!/usr/bin/env python3
"""
Backfill historical checkpoint counts from the data.gov.sg traffic image archive.

  python logger/backfill.py probe
      Checks how far back archived images can still be downloaded.
      Writes data/backfill/probe.txt.

  python logger/backfill.py range --start 01/06/2026 --end 30/06/2026 --step-min 10 --tag 2026-06a
      Counts vehicles for every --step-min minutes in [start, end] (SGT, inclusive),
      writes data/backfill/counts/<tag>.csv (same columns as data/counts).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect  # noqa: E402

SGT = collect.SGT
OUT = collect.DATA / "backfill"
MIN_GAP_S = 1.8  # stay under 6 calls / 10 s (anonymous data.gov.sg limit)
_last_call = 0.0


def snapshot(at: dt.datetime) -> dict[str, dict]:
    """Camera list as it was at `at` (SGT)."""
    global _last_call
    wait = MIN_GAP_S - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    params = {"date_time": at.strftime("%Y-%m-%dT%H:%M:%S")}
    for attempt in range(5):
        _last_call = time.time()
        r = collect.session.get(collect.DATAGOV_URL, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        break
    else:
        raise RuntimeError("rate limited repeatedly")
    items = r.json().get("items", [])
    out = {}
    for cam in (items[0].get("cameras", []) if items else []):
        cid = str(cam.get("camera_id"))
        if cid in collect.CAMERAS:
            meta = cam.get("image_metadata") or {}
            out[cid] = {"url": cam["image"], "time": cam.get("timestamp"), "md5": meta.get("md5"),
                        "w": meta.get("width"), "h": meta.get("height")}
    return out


def probe() -> None:
    now = dt.datetime.now(SGT).replace(second=0, microsecond=0)
    lines = [f"Probe run {now:%d/%m/%Y %H:%M} SGT", ""]
    for days in (1, 7, 30, 60, 90, 180, 365, 730, 1095):
        at = (now - dt.timedelta(days=days)).replace(hour=7, minute=30)
        try:
            cams = snapshot(at)
        except Exception as e:
            lines.append(f"{days:>5} days ago ({at:%d/%m/%Y}): API error {e!r}")
            continue
        if not cams:
            lines.append(f"{days:>5} days ago ({at:%d/%m/%Y}): no checkpoint cameras in API")
            continue
        res = []
        for cid in ("2701", "4703"):
            if cid in cams:
                try:
                    code = collect.session.get(cams[cid]["url"], timeout=30).status_code
                except requests.RequestException as e:
                    code = repr(e)
                res.append(f"{cid}: image HTTP {code}, {cams[cid]['w']}x{cams[cid]['h']}")
        lines.append(f"{days:>5} days ago ({at:%d/%m/%Y}): {len(cams)} cams; " + "; ".join(res))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def run_range(start: dt.datetime, end: dt.datetime, step_min: int, tag: str) -> None:
    detector = collect.Detector()
    out_csv = OUT / "counts" / f"{tag}.csv"
    if out_csv.exists() and out_csv.open().readline().strip().split(",") != collect.COUNT_FIELDS:
        out_csv = out_csv.with_name(out_csv.stem + "_v2.csv")
    done = set()
    if out_csv.exists():  # resume: skip timepoints already processed
        import csv
        with out_csv.open() as f:
            done = {row["logged_at_sgt"] for row in csv.DictReader(f)}
    seen: dict[str, str] = {}
    t, n_rows, fails = start, 0, 0
    while t <= end:
        stamp = t.isoformat(timespec="seconds")
        if stamp not in done:
            try:
                cams = snapshot(t)
                rows = []
                for cid, info in sorted(cams.items()):
                    if seen.get(cid) == info["md5"]:
                        continue
                    img = collect.session.get(info["url"], timeout=30)
                    if img.status_code != 200:
                        continue
                    try:
                        counts, w, h = detector.count(img.content, cid)
                    except Exception as e:
                        print(f"{stamp} camera {cid}: bad image ({e!r:.80}), skipped", file=sys.stderr)
                        continue
                    seen[cid] = info["md5"]
                    rows.append({"logged_at_sgt": stamp, "image_time_sgt": collect.to_sgt(info["time"]),
                                 "checkpoint": collect.CAMERAS[cid][0], "camera_id": cid, **counts,
                                 "total": sum(counts[k] for k in collect.COCO_VEHICLES.values()), "img_w": w, "img_h": h, "md5": info["md5"]})
                collect.append_rows(out_csv, collect.COUNT_FIELDS, rows)
                n_rows += len(rows)
                fails = 0
            except Exception as e:
                fails += 1
                print(f"{stamp}: failed {e!r}", file=sys.stderr)
                if fails >= 20:
                    sys.exit("Too many consecutive failures.")
        if t.minute == 0 and t.hour == 0:
            print(f"{t:%d/%m/%Y}: {n_rows} rows so far", flush=True)
        t += dt.timedelta(minutes=step_min)
    print(f"Done {tag}: {n_rows} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    r = sub.add_parser("range")
    r.add_argument("--start", required=True, help="DD/MM/YYYY (SGT)")
    r.add_argument("--end", required=True, help="DD/MM/YYYY (SGT), inclusive")
    r.add_argument("--step-min", type=int, default=10)
    r.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "probe":
        probe()
    else:
        s = dt.datetime.strptime(a.start, "%d/%m/%Y").replace(tzinfo=SGT)
        e = dt.datetime.strptime(a.end, "%d/%m/%Y").replace(tzinfo=SGT, hour=23, minute=59)
        run_range(s, e, a.step_min, a.tag)


if __name__ == "__main__":
    main()
