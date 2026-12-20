#!/usr/bin/env python3
"""
Train the jammed-lane check (logger/jam_check.py) from frames labelled by eye.

Labels: analysis/jam_labels.csv  (frame, direction, label: 0 clear / 1 busy / 2 packed)
Frames: docs/samples/<frame>.jpg
Output: logger/jam_model.json (numpy-only weights; the logger needs no scikit-learn)

Honest accuracy: every score is from leave-one-DAY-out testing (the model never saw that day's frames),
reported for day and night separately and against a "camera + time of day only" baseline.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "logger"))
from jam_check import LaneFeatures, is_night, lane_key, MODEL_PATH, LEVELS  # noqa: E402
from lanes import LANES  # noqa: E402

LABELS = ROOT / "analysis" / "jam_labels.csv"
CACHE = Path.home() / ".cache" / "checkpoint-jam-feats.pkl"
C = 0.1  # picked by leave-one-day-out testing (0.01 / 0.1 / 1 compared on 294 lanes, 14/12-20/12/2026)


def frame_hour(frame: str) -> float:
    t = frame.split("_")[2]
    return int(t[:2]) + int(t[2:]) / 60


def load():
    rows = list(csv.DictReader(LABELS.open()))
    cache = pickle.load(CACHE.open("rb")) if CACHE.exists() else {}
    lf = None
    for frame in sorted({r["frame"] for r in rows}):
        if any((frame, d) not in cache for d in LANES.get(frame[:4], {})):
            lf = lf or LaneFeatures()
            for d, v in lf.lanes((ROOT / "docs" / "samples" / f"{frame}.jpg").read_bytes(), frame[:4],
                                 frame_hour(frame)).items():
                cache[(frame, d)] = v
    CACHE.write_bytes(pickle.dumps(cache))
    keys = sorted({lane_key(c, d) for c, ls in LANES.items() for d in ls})
    X, y, day, night, hour = [], [], [], [], []
    for r in rows:
        v = cache[(r["frame"], r["direction"])].copy()
        h = frame_hour(r["frame"])
        v[8] = float(is_night(h))  # older cache entries used a brightness test
        oh = np.zeros(len(keys), np.float32)
        oh[keys.index(lane_key(r["frame"][:4], r["direction"]))] = 1
        X.append(np.concatenate([v, oh]))
        y.append(int(r["label"]))
        day.append(r["frame"].split("_")[1])
        night.append(is_night(h))
        hour.append(h)
    return rows, keys, np.array(X), np.array(y), np.array(day), np.array(night), np.array(hour)


def fit(X, y):
    sc = StandardScaler().fit(X)
    sc.scale_[sc.scale_ == 0] = 1
    m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X), y)
    return sc, m


def leave_one_day_out(X, y, day):
    pred = np.zeros(len(y), int)
    for d in np.unique(day):
        te = day == d
        sc, m = fit(X[~te], y[~te])
        pred[te] = m.classes_[m.predict_proba(sc.transform(X[te])).argmax(1)]
    return pred


def main():
    rows, keys, X, y, day, night, hour = load()
    pred = leave_one_day_out(X, y, day)
    nkeys = len(keys)
    tt = np.c_[np.sin(hour / 24 * 2 * np.pi), np.cos(hour / 24 * 2 * np.pi),
               np.sin(hour / 12 * 2 * np.pi), np.cos(hour / 12 * 2 * np.pi)]
    base = leave_one_day_out(np.c_[X[:, -nkeys:], tt], y, day)

    def acc(p, s=slice(None)):
        return round(float((p == y)[s].mean()), 3)

    packed_ok = (pred == 2) == (y == 2)
    cv = {
        "lanes": int(len(y)), "days": int(len(np.unique(day))),
        "exact": acc(pred), "exact_day": acc(pred, ~night), "exact_night": acc(pred, night),
        "packed_or_not": round(float(packed_ok.mean()), 3),
        "off_by_two": int((abs(pred - y) == 2).sum()),
        "baseline_time_only": acc(base),
        "per_lane": {k: acc(pred, X[:, -nkeys + i] == 1) for i, k in enumerate(keys)},
    }
    print(json.dumps(cv, indent=1))
    print("confusion (rows = my label clear/busy/packed, cols = model):")
    print(np.array([[((y == a) & (pred == b)).sum() for b in range(3)] for a in range(3)]))

    sc, m = fit(X, y)
    MODEL_PATH.write_text(json.dumps({
        "levels": LEVELS, "lane_keys": keys, "C": C,
        "trained_on": f"{len(y)} lanes from {len(np.unique(day))} days, {dt.date.today():%d/%m/%Y}",
        "cv": cv,
        "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
        "coef": m.coef_.round(6).tolist(), "intercept": m.intercept_.round(6).tolist(),
    }))
    print("wrote", MODEL_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
