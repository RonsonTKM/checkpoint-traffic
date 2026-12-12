#!/usr/bin/env python3
"""
Builds the JSON files the dashboard (docs/index.html) reads.

  docs/data/today.json     every run: today's 15-min congestion index per checkpoint and direction,
                           the usual pattern for today's weekday, and a "now" verdict
  docs/data/baseline.json  rebuilt at most once an hour: usual index per weekday x 15-min slot
                           (plus per-camera scale), from live + backfilled history

Congestion index = mean over the stream's cameras of (vehicles going that way / that camera's 95th pct),
so 1.0 means "as busy as the busiest 5% of the time".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_predictability import LABELS, SLOT, STREAMS, congestion_index, load_counts, stream_scale  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data"
SGT = "Asia/Singapore"


def level(x: float) -> str:
    if np.isnan(x):
        return "No data"
    return "Light" if x < 0.35 else "Moderate" if x < 0.6 else "Heavy" if x < 0.85 else "Very heavy"


def vs_usual(now: float, usual: float) -> str:
    if np.isnan(now) or np.isnan(usual) or usual <= 0:
        return "Not enough history yet"
    r = now / usual - 1
    if abs(r) < 0.15:
        return "About usual"
    return f"{abs(r) * 100:.0f}% {'busier' if r > 0 else 'quieter'} than usual"


def build_baseline(df: pd.DataFrame) -> dict:
    out = {"built_sgt": pd.Timestamp.now(tz=SGT).isoformat(timespec="minutes"),
           "days_of_history": 0, "scale": {}, "streams": {}}
    for key in STREAMS:
        scale = stream_scale(df, key)
        out["scale"][key] = scale
        s = congestion_index(df, key, scale).dropna()
        if s.empty:
            continue
        out["days_of_history"] = max(out["days_of_history"], int(pd.Series(s.index.date).nunique()))
        g = pd.DataFrame({"v": s, "dow": s.index.day_of_week, "slot": s.index.hour * 4 + s.index.minute // 15})
        agg = g.groupby(["dow", "slot"])["v"].agg(["mean", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
        agg.columns = ["mean", "p25", "p75"]
        out["streams"][key] = {
            str(d): {k: [None if np.isnan(v) else round(float(v), 3) for v in agg.loc[d][k].reindex(range(96)).to_numpy()]
                     for k in ("mean", "p25", "p75")}
            for d in sorted(agg.index.get_level_values(0).unique())
        }
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_counts()
    base_path = OUT / "baseline.json"
    today = pd.Timestamp.now(tz=SGT).normalize()
    try:
        base = json.loads(base_path.read_text())
        built = pd.Timestamp(base.get("built_sgt"))
        stale = (pd.Timestamp.now(tz=SGT) - built) > pd.Timedelta(hours=1) or "streams" not in base
    except (OSError, ValueError, TypeError):
        base, stale = None, True
    if stale:
        base = build_baseline(df)
        base_path.write_text(json.dumps(base, separators=(",", ":")))

    dow = str(today.day_of_week)
    now_ts = pd.Timestamp.now(tz=SGT)
    now_slot = now_ts.hour * 4 + now_ts.minute // 15
    days = base.get("days_of_history", 0)
    result = {"updated_sgt": now_ts.isoformat(timespec="minutes"), "days_of_history": days, "streams": {}}
    for key, (cp, col, cams) in STREAMS.items():
        s = congestion_index(df[df["t"] >= today], key, base["scale"].get(key, {}))
        vals = s.reindex(pd.date_range(today, periods=96, freq=SLOT)).to_numpy() if len(s) else np.full(96, np.nan)
        usual = base["streams"].get(key, {}).get(dow, {})
        recent = [v for v in vals[: now_slot + 1][-2:] if not np.isnan(v)]
        now = recent[-1] if recent else float("nan")
        u = (usual.get("mean") or [None] * 96)[now_slot]
        result["streams"][key] = {
            "label": LABELS[key], "checkpoint": cp, "direction": col, "cameras": cams,
            "today": [None if np.isnan(v) else round(float(v), 3) for v in vals],
            "usual": usual,
            "now_index": None if np.isnan(now) else round(float(now), 3),
            "level": level(now) if days >= 7 else ("Calibrating" if not np.isnan(now) else "No data"),
            "vs_usual": vs_usual(now, float("nan") if u is None else u),
        }
    (OUT / "today.json").write_text(json.dumps(result, separators=(",", ":")))
    print(f"dashboard: {result['updated_sgt']} " +
          ", ".join(f"{k}={v['level']}/{v['vs_usual']}" for k, v in result["streams"].items()))


if __name__ == "__main__":
    main()
