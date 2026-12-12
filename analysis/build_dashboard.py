#!/usr/bin/env python3
"""
Builds the JSON files the dashboard (docs/index.html) reads.

  docs/data/today.json     every run: today's 15-min congestion index per checkpoint,
                           the usual pattern for today's weekday, and a "now" verdict
  docs/data/baseline.json  rebuilt at most once an hour: usual index per weekday x 15-min slot
                           (plus per-camera scale), from live + backfilled history

Congestion index = mean over the queue cameras of (vehicles / that camera's 95th percentile),
so 1.0 means "as busy as the busiest 5% of the time".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_predictability import QUEUE_CAMS, SLOT, load_counts  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data"
SGT = "Asia/Singapore"


def index_series(df: pd.DataFrame, cp: str, scale: dict[str, float]) -> pd.Series:
    sub = df[(df["checkpoint"] == cp) & df["camera_id"].isin(QUEUE_CAMS[cp])]
    if sub.empty:
        return pd.Series(dtype=float)
    wide = sub.pivot_table(index="t", columns="camera_id", values="total", aggfunc="mean")
    for c in wide.columns:
        wide[c] = wide[c] / scale.get(c, np.nan)
    return wide.mean(axis=1).resample(SLOT).mean()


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
    scale = {c: float(v) for c, v in df.groupby("camera_id")["total"].quantile(0.95).items() if v > 0}
    out = {"built_sgt": pd.Timestamp.now(tz=SGT).isoformat(timespec="minutes"),
           "days_of_history": int(df["t"].dt.date.nunique()), "scale": scale, "checkpoints": {}}
    for cp in QUEUE_CAMS:
        s = index_series(df, cp, scale).dropna()
        if s.empty:
            continue
        g = pd.DataFrame({"v": s, "dow": s.index.day_of_week, "slot": s.index.hour * 4 + s.index.minute // 15})
        agg = g.groupby(["dow", "slot"])["v"].agg(["mean", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75), "count"])
        agg.columns = ["mean", "p25", "p75", "n"]
        out["checkpoints"][cp] = {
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
        stale = (pd.Timestamp.now(tz=SGT) - built) > pd.Timedelta(hours=1)
    except (OSError, ValueError):
        base, stale = None, True
    if stale:
        base = build_baseline(df)
        base_path.write_text(json.dumps(base, separators=(",", ":")))

    dow = str(today.day_of_week)
    now_slot = (pd.Timestamp.now(tz=SGT).hour * 4 + pd.Timestamp.now(tz=SGT).minute // 15)
    result = {"updated_sgt": pd.Timestamp.now(tz=SGT).isoformat(timespec="minutes"),
              "days_of_history": base.get("days_of_history", 0), "checkpoints": {}}
    for cp in QUEUE_CAMS:
        s = index_series(df[df["t"] >= today], cp, base["scale"])
        vals = s.reindex(pd.date_range(today, periods=96, freq=SLOT)).to_numpy()
        usual = base["checkpoints"].get(cp, {}).get(dow, {})
        recent = [v for v in vals[: now_slot + 1][-2:] if not np.isnan(v)]
        now = recent[-1] if recent else float("nan")
        u = (usual.get("mean") or [None] * 96)[now_slot]
        result["checkpoints"][cp] = {
            "today": [None if np.isnan(v) else round(float(v), 3) for v in vals],
            "usual": usual,
            "now_index": None if np.isnan(now) else round(float(now), 3),
            "level": level(now) if base.get("days_of_history", 0) >= 7 else "Calibrating",
            "vs_usual": vs_usual(now, float("nan") if u is None else u),
        }
    (OUT / "today.json").write_text(json.dumps(result, separators=(",", ":")))
    print(f"dashboard: {result['updated_sgt']} " +
          ", ".join(f"{k}={v['level']}/{v['vs_usual']}" for k, v in result["checkpoints"].items()))


if __name__ == "__main__":
    main()
