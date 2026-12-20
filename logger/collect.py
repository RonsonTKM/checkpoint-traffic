#!/usr/bin/env python3
"""
Checkpoint traffic logger (phase 1: data collection).

Every --interval seconds it:
  1. Pulls the latest LTA traffic camera snapshots for the Woodlands and Tuas
     checkpoint cameras (data.gov.sg real-time API, no key needed).
  2. Counts vehicles in each image with YOLOX-m run on overlapping full-resolution
     tiles (Apache-2.0 licence, OK for commercial use), split by direction (zones.py).
  3. Appends one row per camera to data/counts/YYYY-MM-DD.csv (SGT timestamps), and one row per queue lane
     to data/jam/YYYY-MM-DD.csv (clear / busy / packed, from logger/jam_check.py)
     and refreshes docs/data/latest.json for the dashboard.
  4. Optionally logs LTA DataMall expressway travel times (BKE/AYE) if an
     LTA_ACCOUNT_KEY is set.
  5. Keeps a sampled copy of each image (every --save-every minutes) so the
     model can be re-trained or the counts checked later.

Run locally:   python logger/collect.py --once
Run in CI:     python logger/collect.py --duration-min 345 --interval 120
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zones  # noqa: E402

SGT = ZoneInfo("Asia/Singapore")
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES = ROOT / "images"

# Camera IDs from LTA's traffic image feed. Descriptions from LTA camera list.
CAMERAS = {
    "2701": ("woodlands", "Woodlands Causeway (towards Johor)"),
    "2702": ("woodlands", "Woodlands Checkpoint (towards BKE)"),
    "2704": ("woodlands", "BKE Woodlands Flyover (towards checkpoint)"),
    "2706": ("woodlands", "BKE after KJE exit"),
    "4703": ("tuas", "Second Link at Tuas"),
    "4713": ("tuas", "Tuas Checkpoint"),
    "4712": ("tuas", "AYE after Tuas West Road"),
    "4707": ("tuas", "AYE entrance from Jln Ahmad Ibrahim"),
}

DATAGOV_URL = "https://api.data.gov.sg/v1/transport/traffic-images"
LTA_IMAGES_URL = "https://datamall2.mytransport.sg/ltaodataservice/Traffic-Imagesv2"
LTA_TRAVEL_URL = "https://datamall2.mytransport.sg/ltaodataservice/EstTravelTimes"
# Expressways that feed the two checkpoints.
TRAVEL_EXPRESSWAYS = {"BKE", "AYE", "KJE"}

COCO_VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # class names used in CSV columns
COUNT_FIELDS = [
    "logged_at_sgt", "image_time_sgt", "checkpoint", "camera_id",
    "car", "motorcycle", "bus", "truck", "total", "img_w", "img_h", "md5",
    "sg_to_jb", "jb_to_sg", "unassigned",
]
JAM_FIELDS = [  # jammed-lane check (logger/jam_check.py): one row per queue lane
    "logged_at_sgt", "image_time_sgt", "camera_id", "direction", "level", "p_clear", "p_busy", "p_packed",
]
TRAVEL_FIELDS = [
    "logged_at_sgt", "expressway", "direction", "far_end_point",
    "start_point", "end_point", "est_time_min",
]

session = requests.Session()
session.headers["User-Agent"] = "checkpoint-traffic-logger/1.0"


# ---------------------------------------------------------------- fetching --
def fetch_camera_list() -> dict[str, dict]:
    """Return {camera_id: {"url", "time", "md5"}} for our cameras.

    data.gov.sg first (gives image timestamp + md5, no key needed);
    falls back to LTA DataMall if that fails and LTA_ACCOUNT_KEY is set.
    """
    out: dict[str, dict] = {}
    try:
        headers = {}
        if os.environ.get("DATAGOV_API_KEY"):
            headers["x-api-key"] = os.environ["DATAGOV_API_KEY"].strip()
        r = session.get(DATAGOV_URL, headers=headers, timeout=30)
        r.raise_for_status()
        items = r.json().get("items", [])
        for cam in (items[0].get("cameras", []) if items else []):
            cid = str(cam.get("camera_id"))
            if cid in CAMERAS:
                meta = cam.get("image_metadata") or {}
                out[cid] = {"url": cam["image"], "time": cam.get("timestamp"), "md5": meta.get("md5")}
        if out:
            return out
        print("data.gov.sg returned no checkpoint cameras", file=sys.stderr)
    except (requests.RequestException, ValueError, KeyError) as e:
        print(f"data.gov.sg failed: {e!r}", file=sys.stderr)

    key = os.environ.get("LTA_ACCOUNT_KEY", "").strip()
    if key:
        r = session.get(LTA_IMAGES_URL, headers={"AccountKey": key, "accept": "application/json"}, timeout=30)
        r.raise_for_status()
        for cam in r.json().get("value", []):
            cid = str(cam.get("CameraID"))
            if cid in CAMERAS:
                # DataMall has no image timestamp; md5 of the bytes is used to skip repeats.
                out[cid] = {"url": cam["ImageLink"], "time": None, "md5": None}
    return out


def fetch_travel_times() -> list[dict]:
    key = os.environ.get("LTA_ACCOUNT_KEY", "").strip()
    if not key:
        return []
    r = session.get(LTA_TRAVEL_URL, headers={"AccountKey": key, "accept": "application/json"}, timeout=30)
    r.raise_for_status()
    return [v for v in r.json().get("value", []) if v.get("Name") in TRAVEL_EXPRESSWAYS]


# --------------------------------------------------------------- detection --
class Detector:
    """Vehicle detector: tiled YOLOX-m on ONNX Runtime (Apache-2.0, fine for commercial use)."""

    def __init__(self, model: str = "yolox_m", score_threshold: float = 0.3):
        from yolox_detector import YoloxDetector
        self.model = YoloxDetector(model, score_threshold)

    def detect(self, jpeg: bytes) -> tuple[list[tuple[str, float, float, list[float]]], int, int]:
        """Return [(class, cx, cy, box_px)], width, height. cx/cy are normalised box centres."""
        import io
        import numpy as np
        from PIL import Image
        img = Image.open(io.BytesIO(jpeg))
        img.load()  # raises on truncated files
        rgb = np.asarray(img.convert("RGB"))
        h, w = rgb.shape[:2]
        return self.model.detect_array(rgb), w, h

    def count(self, jpeg: bytes, camera_id: str = "") -> tuple[dict[str, int], int, int]:
        """Counts per vehicle class, plus per direction (sg_to_jb / jb_to_sg / unassigned)."""
        dets, w, h = self.detect(jpeg)
        counts = {name: 0 for name in COCO_VEHICLES.values()}
        counts.update({d: 0 for d in zones.DIRECTIONS})
        for cls, cx, cy, _ in dets:
            counts[cls] += 1
            counts[zones.direction(camera_id, cx, cy)] += 1
        return counts, w, h


# ------------------------------------------------------------------ output --
def append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open() as f:
            header = f.readline().strip().split(",")
        if header != fields:  # older file layout: start a new file rather than mix columns
            path = path.with_name(path.stem + "_v2" + path.suffix)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def to_sgt(ts: str | None) -> str:
    if not ts:
        return ""
    try:
        return dt.datetime.fromisoformat(ts).astimezone(SGT).isoformat(timespec="seconds")
    except ValueError:
        return ts


def update_latest(rows: list[dict], cams: dict[str, dict]) -> None:
    """Keep docs/data/latest.json = newest reading + image link per camera (for the dashboard)."""
    path = ROOT / "docs" / "data" / "latest.json"
    try:
        latest = json.loads(path.read_text())
    except (OSError, ValueError):
        latest = {}
    for r in rows:
        cid = r["camera_id"]
        latest[cid] = {
            "name": CAMERAS[cid][1], "checkpoint": CAMERAS[cid][0],
            "image_time_sgt": r["image_time_sgt"] or r["logged_at_sgt"],
            "image_url": cams[cid]["url"], "total": r["total"],
            "counts": {k: r[k] for k in COCO_VEHICLES.values()},
            "directions": {k: r[k] for k in zones.DIRECTIONS} if zones.splits(cid) else None,
        }
        if r.get("_jam"):
            latest[cid]["jam"] = r["_jam"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(latest, indent=1, sort_keys=True))


# -------------------------------------------------------------------- main --
def run_once(detector: Detector | None, seen: dict[str, str], last_saved: dict[str, float],
             save_every_s: int, log_travel: bool, jam=None) -> int:
    now = dt.datetime.now(SGT)
    stamp = now.isoformat(timespec="seconds")
    cams = fetch_camera_list()
    missing = sorted(set(CAMERAS) - set(cams))
    if missing:
        print(f"[{stamp}] warning: cameras not in feed: {', '.join(missing)}", file=sys.stderr)

    rows, jam_rows = [], []
    for cid, info in sorted(cams.items()):
        try:
            img = session.get(info["url"], timeout=30)
            img.raise_for_status()
        except requests.RequestException as e:
            print(f"[{stamp}] camera {cid}: download failed: {e}", file=sys.stderr)
            continue
        jpeg = img.content
        md5 = info["md5"] or hashlib.md5(jpeg).hexdigest()
        if seen.get(cid) == md5:
            continue  # image not refreshed since last poll
        seen[cid] = md5

        if detector:
            try:
                counts, w, h = detector.count(jpeg, cid)
            except Exception as e:  # truncated/corrupt image: skip this camera, retry next poll
                print(f"[{stamp}] camera {cid}: bad image ({e!r:.80}), skipped", file=sys.stderr)
                seen.pop(cid, None)
                continue
        else:
            counts, w, h = {n: "" for n in (*COCO_VEHICLES.values(), *zones.DIRECTIONS)}, "", ""
        total = sum(counts[k] for k in COCO_VEHICLES.values()) if detector else ""
        rows.append({
            "logged_at_sgt": stamp, "image_time_sgt": to_sgt(info["time"]),
            "checkpoint": CAMERAS[cid][0], "camera_id": cid, **counts,
            "total": total, "img_w": w, "img_h": h, "md5": md5,
        })
        if jam:
            img_time = rows[-1]["image_time_sgt"] or stamp
            try:
                t = dt.datetime.fromisoformat(img_time)
                lanes = jam.score(jpeg, cid, t.hour + t.minute / 60)
            except Exception as e:
                print(f"[{stamp}] camera {cid}: jam check failed ({e!r:.80})", file=sys.stderr)
                lanes = {}
            for d, v in lanes.items():
                jam_rows.append({"logged_at_sgt": stamp, "image_time_sgt": img_time, "camera_id": cid,
                                 "direction": d, "level": v["level"], "p_clear": v["p"][0],
                                 "p_busy": v["p"][1], "p_packed": v["p"][2]})
            if lanes:
                rows[-1]["_jam"] = {d: {"level": v["level"], "p_packed": v["p"][2]} for d, v in lanes.items()}

        if save_every_s > 0 and time.time() - last_saved.get(cid, 0) >= save_every_s:
            p = IMAGES / now.strftime("%Y-%m-%d") / cid / f"{now:%H%M}.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(jpeg)
            last_saved[cid] = time.time()

    append_rows(DATA / "counts" / f"{now:%Y-%m-%d}.csv", COUNT_FIELDS,
                [{k: v for k, v in r.items() if k in COUNT_FIELDS} for r in rows])
    append_rows(DATA / "jam" / f"{now:%Y-%m-%d}.csv", JAM_FIELDS, jam_rows)
    update_latest(rows, cams)

    if log_travel:
        try:
            tt = fetch_travel_times()
        except Exception as e:
            print(f"[{stamp}] travel times failed: {e!r}", file=sys.stderr)
            tt = []
        append_rows(DATA / "travel_times" / f"{now:%Y-%m}.csv", TRAVEL_FIELDS, [{
            "logged_at_sgt": stamp, "expressway": v.get("Name"), "direction": v.get("Direction"),
            "far_end_point": v.get("FarEndPoint"), "start_point": v.get("StartPoint"),
            "end_point": v.get("EndPoint"), "est_time_min": v.get("EstTime"),
        } for v in tt])

    if log_travel:
        import extras
        extras.log_buses_safe(stamp, f"{now:%Y-%m-%d}")

    summary = ", ".join(f"{r['camera_id']}={r['total']}" for r in rows) or "no new images"
    print(f"[{stamp}] {summary}")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--once", action="store_true", help="poll once and exit")
    ap.add_argument("--interval", type=int, default=120, help="seconds between polls (default 120)")
    ap.add_argument("--duration-min", type=float, default=0, help="stop after N minutes (0 = forever)")
    ap.add_argument("--save-every", type=int, default=10, help="keep an image per camera every N minutes (0 = never)")
    ap.add_argument("--no-detect", action="store_true", help="skip vehicle counting")
    ap.add_argument("--no-extras", action="store_true", help="skip rain / speed band / bus / incident logging")
    ap.add_argument("--no-jam", action="store_true", help="skip the jammed-lane check")
    args = ap.parse_args()

    detector = None if args.no_detect else Detector()
    jam = None
    if detector and not args.no_jam:
        try:
            from jam_check import JamModel
            jam = JamModel()
        except Exception as e:  # missing model file or onnx package: keep logging counts
            print(f"jammed-lane check off: {e!r:.120}", file=sys.stderr)
    if not args.no_extras:
        import extras  # rain always; speed bands, buses, incidents when LTA_ACCOUNT_KEY works
        now = dt.datetime.now(SGT)
        extras.log_all(now.isoformat(timespec="seconds"), f"{now:%Y-%m-%d}")
    log_travel = bool(os.environ.get("LTA_ACCOUNT_KEY"))
    seen: dict[str, str] = {}
    last_saved: dict[str, float] = {}
    end = time.time() + args.duration_min * 60 if args.duration_min else float("inf")
    failures = 0

    while True:
        started = time.time()
        try:
            run_once(detector, seen, last_saved, args.save_every * 60, log_travel, jam)
            failures = 0
        except Exception as e:  # keep the long-running job alive through API blips
            failures += 1
            print(f"poll failed ({failures} in a row): {e!r}", file=sys.stderr)
            if failures >= 15:
                sys.exit("Too many consecutive failures, stopping.")
        if args.once or time.time() + args.interval > end:
            break
        time.sleep(max(0, args.interval - (time.time() - started)))


if __name__ == "__main__":
    main()
