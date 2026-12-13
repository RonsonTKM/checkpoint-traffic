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


# Cameras from the border outward: if the outer ones are jammed, the queue reaches back that far.
CHAINS = {
    "woodlands_sg_to_jb": [("2701", "onto the Causeway"), ("2702", "back to the checkpoint approach"),
                           ("2704", "back onto the BKE (Woodlands Flyover)")],
    "woodlands_jb_to_sg": [("2701", "along the Causeway into SG")],
    "tuas_sg_to_jb": [("4703", "on the Second Link ramp"), ("4713", "back to Tuas Checkpoint"),
                      ("4712", "back onto the AYE (after Tuas West Rd)")],
    "tuas_jb_to_sg": [("4703", "in the Tuas arrival plaza"), ("4713", "past Tuas Checkpoint")],
}
JAM_RATIO = 0.6  # camera counts >= 60% of its 'very busy' level => treat that stretch as queued


def queue_reach(df: pd.DataFrame, key: str, scale: dict[str, float], now_ts: pd.Timestamp) -> str:
    col = STREAMS[key][1]
    recent = df[(df["t"] >= now_ts - pd.Timedelta(minutes=10)) & df[col].notna()]
    reach = None
    for cid, label in CHAINS[key]:
        v = recent.loc[recent["camera_id"] == cid, col]
        if v.empty or cid not in scale:
            continue
        if v.mean() / scale[cid] >= JAM_RATIO:
            reach = label
    return f"Queue {reach}" if reach else "No queue visible on SG cameras"


def trend(vals: np.ndarray, now_slot: int) -> str:
    """Compare the latest 15-min value with 30 min earlier."""
    seq = vals[: now_slot + 1]
    cur = next((v for v in seq[::-1] if not np.isnan(v)), np.nan)
    past = seq[-3] if len(seq) >= 3 else np.nan
    if np.isnan(cur) or np.isnan(past):
        return "Trend: not enough data yet"
    d = cur - past
    if abs(d) < max(0.08, 0.15 * past):
        return "Steady over the last 30 min"
    return ("Worsening" if d > 0 else "Easing") + f" over the last 30 min ({past:.2f} → {cur:.2f})"


def _rising(vals: np.ndarray, now_slot: int):
    seq = [v for v in vals[: now_slot + 1] if not np.isnan(v)]
    if len(seq) < 3:
        return None
    return seq[-1] > seq[-3]


def outlook(usual_mean: list, now_slot: int, now: float, with_clear_time: bool = True) -> str:
    """What usually happens next, from the usual curve for today's weekday."""
    if not usual_mean or now_slot + 4 >= 96 or np.isnan(now):
        return ""
    nxt = usual_mean[now_slot + 4]
    if nxt is None:
        return ""
    if abs(nxt - now) < max(0.08, 0.15 * now):
        msg = "Usually similar in an hour"
    else:
        msg = "Usually builds over the next hour" if nxt > now else "Usually eases over the next hour"
    if with_clear_time and now >= 0.35:  # currently above Light: find when it usually drops to Light
        for i in range(now_slot + 1, 96):
            v = usual_mean[i]
            if v is not None and v < 0.35:
                msg += f"; usually back to light by {i // 4:02d}:{(i % 4) * 15:02d}"
                break
    return msg


JAM_LEVEL = 0.35  # below this = Light


def how_bad(hist: pd.Series, now: float) -> str:
    """Where 'now' sits in the stream's full history (all 15-min slots)."""
    h = hist.dropna()
    if np.isnan(now) or len(h) < 96 * 7:
        return ""
    pct = min(99.0, float((h < now).mean() * 100))
    if now < JAM_LEVEL:
        return "No real jam right now"
    peaks = h.groupby(h.index.date).max()
    pk = min(99.0, float((peaks < now).mean() * 100))
    return f"Busier than {pct:.0f}% of all times, and than {pk:.0f}% of daily peaks"


def time_to_clear(hist: pd.Series, now: float, now_ts: pd.Timestamp, rising: bool | None) -> str:
    """How long did similar past jams (similar level, similar time of day, same trend) take to drop to Light?"""
    h = hist.dropna()
    if np.isnan(now) or len(h) < 96 * 7:
        return ""
    if now < JAM_LEVEL:
        return ""
    tol = max(0.1, 0.2 * now)
    mins_of_day = h.index.hour * 60 + h.index.minute
    now_m = now_ts.hour * 60 + now_ts.minute
    diff = np.abs(((mins_of_day - now_m) + 720) % 1440 - 720)
    prev = h.shift(2)  # 30 min earlier
    cand = h[(np.abs(h - now) <= tol) & (diff <= 120) & (h.index < now_ts - pd.Timedelta(hours=8))]
    if rising is not None:
        cand = cand[((cand - prev.reindex(cand.index)) > 0) == rising]
    waits, last = [], None
    for t in cand.index:
        if last is not None and t - last < pd.Timedelta(hours=3):  # one case per jam
            continue
        after = h[(h.index > t) & (h.index <= t + pd.Timedelta(hours=8))]
        below = after[after < JAM_LEVEL]
        if len(below):
            waits.append((below.index[0] - t).total_seconds() / 60)
            last = t
    if len(waits) < 5:
        return "Not enough similar past jams yet to estimate a clear time"
    q1, med, q3 = np.percentile(waits, [25, 50, 75])
    f = lambda m: f"{int(m // 60)}h {int(m % 60):02d}m" if m >= 60 else f"{int(m)} min"
    return f"Similar jams cleared in about {f(med)} (usually {f(q1)} to {f(q3)}, {len(waits)} past cases)"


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
        hist = congestion_index(df, key, base["scale"].get(key, {}))
        s = hist[hist.index >= today] if len(hist) else hist
        vals = s.reindex(pd.date_range(today, periods=96, freq=SLOT)).to_numpy() if len(s) else np.full(96, np.nan)
        usual = base["streams"].get(key, {}).get(dow, {})
        recent = [v for v in vals[: now_slot + 1][-2:] if not np.isnan(v)]
        now = recent[-1] if recent else float("nan")
        u = (usual.get("mean") or [None] * 96)[now_slot]
        clear = time_to_clear(hist, now, now_ts, _rising(vals, now_slot))
        result["streams"][key] = {
            "label": LABELS[key], "checkpoint": cp, "direction": col, "cameras": cams,
            "today": [None if np.isnan(v) else round(float(v), 3) for v in vals],
            "usual": usual,
            "now_index": None if np.isnan(now) else round(float(now), 3),
            "level": level(now) if days >= 7 else ("Calibrating" if not np.isnan(now) else "No data"),
            "vs_usual": vs_usual(now, float("nan") if u is None else u),
            "trend": trend(vals, now_slot),
            "how_bad": how_bad(hist, now),
            "clear": clear,
            "outlook": outlook(usual.get("mean") or [], now_slot, now, not clear) if days >= 7 else "",
            "queue_reach": queue_reach(df, key, base["scale"].get(key, {}), now_ts),
        }
    sys.path.insert(0, str(ROOT / "logger"))
    import zones
    (OUT / "zones.json").write_text(json.dumps(zones.ZONES))
    (OUT / "today.json").write_text(json.dumps(result, separators=(",", ":")))
    print(f"dashboard: {result['updated_sgt']} " +
          ", ".join(f"{k}={v['level']}/{v['vs_usual']}" for k, v in result["streams"].items()))


if __name__ == "__main__":
    main()
