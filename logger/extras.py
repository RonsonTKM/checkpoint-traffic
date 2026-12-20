"""
Extra data logged once per collector chunk (~every 5 minutes):

  Always (no key):    rainfall near each checkpoint (data.gov.sg)          -> data/rain/
  With LTA key:       traffic speed bands on the approach roads             -> data/speedbands/
                      bus arrivals at checkpoint bus stops (160/170/950...) -> data/buses/
                      traffic incidents near the checkpoints                -> data/incidents/

Speed bands show how far back the slow traffic reaches on the SG side.
Bus arrivals give a measured crossing-time signal: cross-border buses report their
position and ETA, so the time between JB-side and SG-side stops tracks the real delay.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect  # noqa: E402

DATA = collect.DATA
DM = "https://datamall2.mytransport.sg/ltaodataservice/"
# lat_min, lon_min, lat_max, lon_max
BOXES = {"woodlands": (1.405, 103.750, 1.465, 103.795), "tuas": (1.315, 103.615, 1.365, 103.665)}
CHECKPOINTS = {"woodlands": (1.4455, 103.7685), "tuas": (1.3480, 103.6360)}
BUS_SERVICES = {"160", "170", "170X", "950"}  # LTA-listed cross-border services


def _box_of(lat: float, lon: float) -> str | None:
    for name, (a, b, c, d) in BOXES.items():
        if a <= lat <= c and b <= lon <= d:
            return name
    return None


def _km(lat1, lon1, lat2, lon2) -> float:
    return 6371 * 2 * math.asin(math.sqrt(math.sin(math.radians(lat2 - lat1) / 2) ** 2 + math.cos(math.radians(lat1))
                                          * math.cos(math.radians(lat2)) * math.sin(math.radians(lon2 - lon1) / 2) ** 2))


def _append(sub: str, day: str, fields: list[str], rows: list[dict]) -> None:
    collect.append_rows(DATA / sub / f"{day}.csv", fields, rows)


def _dm_get(path: str, key: str, params: dict | None = None):
    r = collect.session.get(DM + path, headers={"AccountKey": key, "accept": "application/json"},
                            params=params or {}, timeout=30)
    r.raise_for_status()
    return r.json()


def _dm_all(paths: list[str], key: str, params: dict | None = None) -> list[dict]:
    """Fetch every page ($skip=500) of the first endpoint version that works.
    On failure, raise the FIRST error: a 401 (bad key) on the current endpoint matters more than a 404 on an old one."""
    first = None
    for path in paths:
        try:
            out, skip = [], 0
            while True:
                page = _dm_get(path, key, {**(params or {}), "$skip": skip}).get("value", [])
                out += page
                if len(page) < 500:
                    return out
                skip += 500
        except requests.HTTPError as e:
            first = first or e
    raise first or RuntimeError("no endpoint worked")


# ------------------------------------------------------------------- rain --
def log_rain(stamp: str, day: str) -> None:
    r = collect.session.get("https://api.data.gov.sg/v1/environment/rainfall", timeout=30)
    r.raise_for_status()
    j = r.json()
    stations = {s["id"]: s for s in j.get("metadata", {}).get("stations", [])}
    items = j.get("items", [])
    readings = {x["station_id"]: x["value"] for x in (items[0].get("readings", []) if items else [])}
    rows = []
    for cp, (lat, lon) in CHECKPOINTS.items():
        near = [s for s in sorted(stations.values(), key=lambda s: _km(lat, lon, s["location"]["latitude"], s["location"]["longitude"]))
                if _km(lat, lon, s["location"]["latitude"], s["location"]["longitude"]) <= 8][:3]
        for s in near:
            if s["id"] in readings:
                rows.append({"logged_at_sgt": stamp, "checkpoint": cp, "station_id": s["id"], "station": s.get("name", ""),
                             "km": round(_km(lat, lon, s["location"]["latitude"], s["location"]["longitude"]), 2),
                             "rain_mm_5min": readings[s["id"]]})
    _append("rain", day, ["logged_at_sgt", "checkpoint", "station_id", "station", "km", "rain_mm_5min"], rows)


# ------------------------------------------------------------- LTA extras --
def log_speedbands(key: str, stamp: str, day: str) -> None:
    links = _dm_all(["v4/TrafficSpeedBands"], key)  # v3 was retired; v4 is the current DataMall endpoint
    rows = []
    for l in links:
        try:
            lat, lon = float(l["StartLat"]), float(l["StartLon"])
        except (KeyError, ValueError):
            continue
        cp = _box_of(lat, lon)
        if cp:
            rows.append({"logged_at_sgt": stamp, "checkpoint": cp, "link_id": l.get("LinkID"), "road": l.get("RoadName"),
                         "category": l.get("RoadCategory"), "speed_band": l.get("SpeedBand"),
                         "min_kmh": l.get("MinimumSpeed"), "max_kmh": l.get("MaximumSpeed"),
                         "start_lat": l.get("StartLat"), "start_lon": l.get("StartLon"),
                         "end_lat": l.get("EndLat"), "end_lon": l.get("EndLon"),
                         "km_to_checkpoint": round(_km(*CHECKPOINTS[cp], lat, lon), 3)})
    _append("speedbands", day, list(rows[0].keys()) if rows else ["logged_at_sgt"], rows)


def checkpoint_bus_stops(key: str) -> list[dict]:
    """Bus stops inside the checkpoint boxes (cached in data/bus_stops_checkpoint.json)."""
    cache = DATA / "bus_stops_checkpoint.json"
    if cache.exists():
        return json.loads(cache.read_text())
    stops = [s for s in _dm_all(["BusStops"], key) if _box_of(float(s["Latitude"]), float(s["Longitude"]))]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(stops, indent=1))
    return stops


def log_buses(key: str, stamp: str, day: str) -> None:
    rows = []
    for stop in checkpoint_bus_stops(key):
        code = stop["BusStopCode"]
        j = None
        j = _dm_get("v3/BusArrival", key, {"BusStopCode": code})  # BusArrivalv2 was retired
        for svc in (j or {}).get("Services", []):
            if svc.get("ServiceNo") not in BUS_SERVICES:
                continue
            for k in ("NextBus", "NextBus2", "NextBus3"):
                b = svc.get(k) or {}
                if b.get("EstimatedArrival"):
                    rows.append({"logged_at_sgt": stamp, "stop": code, "stop_name": stop.get("Description"),
                                 "service": svc["ServiceNo"], "which": k, "eta": b["EstimatedArrival"],
                                 "origin": b.get("OriginCode"), "destination": b.get("DestinationCode"),
                                 "bus_lat": b.get("Latitude"), "bus_lon": b.get("Longitude"),
                                 "monitored": b.get("Monitored"), "load": b.get("Load")})
    _append("buses", day, ["logged_at_sgt", "stop", "stop_name", "service", "which", "eta", "origin", "destination",
                           "bus_lat", "bus_lon", "monitored", "load"], rows)


def log_incidents(key: str, stamp: str, day: str) -> None:
    rows = [{"logged_at_sgt": stamp, "checkpoint": cp, "type": i.get("Type"), "message": i.get("Message"),
             "lat": i.get("Latitude"), "lon": i.get("Longitude")}
            for i in _dm_get("TrafficIncidents", key).get("value", [])
            if (cp := _box_of(float(i.get("Latitude", 0)), float(i.get("Longitude", 0))))
            or any(w in str(i.get("Message", "")).upper() for w in ("CHECKPOINT", "CAUSEWAY", "SECOND LINK", "BKE", "TUAS"))]
    for r in rows:
        r["checkpoint"] = r["checkpoint"] or ""
    _append("incidents", day, ["logged_at_sgt", "checkpoint", "type", "message", "lat", "lon"], rows)


def log_buses_safe(stamp: str, day: str) -> None:
    """Bus positions every poll (not just once per chunk): successive GPS fixes of the same bus through the
    checkpoint give a measured crossing time, the ground truth for calibrating minutes."""
    key = os.environ.get("LTA_ACCOUNT_KEY", "").strip()
    if not key:
        return
    try:
        log_buses(key, stamp, day)
    except Exception as e:
        print(f"[{stamp}] buses failed: {e!r:.200}", file=sys.stderr)


def log_all(stamp: str, day: str) -> None:
    jobs = [("rain", lambda: log_rain(stamp, day))]
    key = os.environ.get("LTA_ACCOUNT_KEY", "").strip()
    if key:
        jobs += [("speedbands", lambda: log_speedbands(key, stamp, day)),
                 ("incidents", lambda: log_incidents(key, stamp, day))]
    for name, fn in jobs:
        try:
            fn()
        except Exception as e:  # never let an extra feed stop the camera logging
            print(f"[{stamp}] {name} failed: {e!r:.200}", file=sys.stderr)
