#!/usr/bin/env python3
"""
Go / no-go test: can a forecast beat "just look at the live camera"?

Reads data/counts/*.csv, builds a 15-minute congestion index per checkpoint,
then compares three ways of predicting the index 30, 60 and 120 minutes ahead:

  persistence  = what you see on the camera now (what today's apps give you)
  profile      = average for that weekday-type and time slot in past weeks
  model        = gradient-boosted trees on time, day, holiday flag and recent values

Training uses the earlier 75% of days; the score is on the latest 25%.
Rule of thumb: build the app only if, at 60 minutes, the model beats the live
camera by 15%+ AND the plain historical average by 10%+ (because Beat the Jam
already offers a history-based forecast).

Usage:
  python analysis/check_predictability.py
  python analysis/check_predictability.py --holidays holidays.csv   # one date per line, DD/MM/YYYY
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SLOT = "15min"
HORIZONS_MIN = [30, 60, 120]
# Cameras that show the queue itself (used for the index).
QUEUE_CAMS = {"woodlands": ["2701", "2702", "2704"], "tuas": ["4703", "4713", "4712"]}


def load_counts() -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / "data" / "counts" / "*.csv")) + glob.glob(str(ROOT / "data" / "backfill" / "counts" / "*.csv")))
    if not files:
        raise SystemExit("No data yet in data/counts/. Let the logger run first.")
    df = pd.concat((pd.read_csv(f, dtype={"camera_id": str}) for f in files), ignore_index=True)
    df["t"] = pd.to_datetime(df["image_time_sgt"].fillna(df["logged_at_sgt"]), utc=True, format="ISO8601")
    df["t"] = df["t"].dt.tz_convert("Asia/Singapore")
    return df.dropna(subset=["total"])


def congestion_index(df: pd.DataFrame, checkpoint: str) -> pd.Series:
    """Mean vehicles per queue camera per 15-min slot, each camera scaled 0-1 by its 95th pct."""
    sub = df[(df["checkpoint"] == checkpoint) & (df["camera_id"].isin(QUEUE_CAMS[checkpoint]))]
    if sub.empty:
        return pd.Series(dtype=float)
    wide = sub.pivot_table(index="t", columns="camera_id", values="total", aggfunc="mean")
    wide = wide / wide.quantile(0.95).replace(0, np.nan)
    s = wide.mean(axis=1).resample(SLOT).mean()
    return s.interpolate(limit=2)  # fill gaps up to 30 min only


def features(s: pd.Series, horizon_slots: int, holidays: set) -> pd.DataFrame:
    d = pd.DataFrame({"y": s})
    origin = d.index.to_series().shift(horizon_slots)  # time the forecast is made
    d["now"] = s.shift(horizon_slots)
    d["now_m30"] = s.shift(horizon_slots + 2)
    d["now_m60"] = s.shift(horizon_slots + 4)
    d["slot"] = d.index.hour * 4 + d.index.minute // 15
    d["dow"] = d.index.day_of_week
    d["is_holiday"] = [int(x.date() in holidays) for x in d.index]
    d["eve_of_holiday"] = [int((x + pd.Timedelta(days=1)).date() in holidays) for x in d.index]
    d["daytype"] = np.where(d["is_holiday"] == 1, 7, d["dow"])
    d["origin"] = origin
    return d.dropna(subset=["y", "now"])


def evaluate(s: pd.Series, holidays: set) -> list[dict]:
    days = sorted(set(s.dropna().index.date))
    if len(days) < 14:
        raise SystemExit(f"Only {len(days)} days of data. Need at least 14, ideally 30+.")
    cut = days[int(len(days) * 0.75)]
    results = []
    for h in HORIZONS_MIN:
        d = features(s, h // 15, holidays)
        train, test = d[d.index.date < cut], d[d.index.date >= cut]

        prof = train.groupby(["daytype", "slot"])["y"].mean()
        prof_fallback = train.groupby("slot")["y"].mean()
        p_profile = [prof.get((a, b), prof_fallback.get(b, np.nan)) for a, b in zip(test["daytype"], test["slot"])]

        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
            cols = ["now", "now_m30", "now_m60", "slot", "dow", "is_holiday", "eve_of_holiday"]
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05)
            m.fit(train[cols], train["y"])
            p_model = m.predict(test[cols])
        except ImportError:
            p_model = np.full(len(test), np.nan)

        mae = lambda p: float(np.nanmean(np.abs(np.asarray(p, dtype=float) - test["y"].to_numpy())))
        base = mae(test["now"])
        row = {"horizon_min": h, "test_slots": len(test),
               "mae_persistence": base, "mae_profile": mae(p_profile), "mae_model": mae(p_model)}
        row["model_gain_vs_camera_%"] = 100 * (1 - row["mae_model"] / base) if base else np.nan
        # Beat the Jam already sells a history-based forecast, so also beat the profile.
        row["model_gain_vs_profile_%"] = 100 * (1 - row["mae_model"] / row["mae_profile"]) if row["mae_profile"] else np.nan
        results.append(row)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holidays", help="file with one date per line, DD/MM/YYYY (SG + Johor holidays, school holidays)")
    args = ap.parse_args()
    holidays = set()
    if args.holidays:
        holidays = {pd.to_datetime(x.strip(), dayfirst=True).date()
                    for x in Path(args.holidays).read_text().splitlines() if x.strip()}

    df = load_counts()
    print(f"Data: {df['t'].min():%d/%m/%Y %H:%M} to {df['t'].max():%d/%m/%Y %H:%M} SGT, {len(df):,} rows\n")
    for cp in ("woodlands", "tuas"):
        s = congestion_index(df, cp)
        if s.dropna().empty:
            print(f"{cp}: no data\n")
            continue
        res = pd.DataFrame(evaluate(s, holidays)).set_index("horizon_min")
        print(f"=== {cp.title()} (lower MAE is better) ===")
        print(res.round(3).to_string(), "\n")
        g60 = res.loc[60, "model_gain_vs_camera_%"]
        p60 = res.loc[60, "model_gain_vs_profile_%"]
        if g60 >= 15 and p60 >= 10:
            verdict = "GO: beats both the live camera and a plain historical average"
        elif g60 >= 15:
            verdict = "WEAK GO: beats the camera, but a simple average does nearly as well (competitors can match it)"
        elif g60 >= 5:
            verdict = "MAYBE: some gain, collect more data"
        else:
            verdict = "NO-GO for now: forecast is not better than the live camera"
        print(f"At 60 min: {g60:.1f}% better than camera, {p60:.1f}% better than historical average")
        print(f"Verdict: {verdict}\n")


if __name__ == "__main__":
    main()
