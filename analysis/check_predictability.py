#!/usr/bin/env python3
"""
Go / no-go test: can a forecast beat "just look at the live camera"?

Reads data/counts/*.csv, builds a 15-minute congestion index per checkpoint and direction,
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
  python analysis/check_predictability.py --holidays extra.csv   # adds dates (DD/MM/YYYY), e.g. school holidays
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
# Traffic streams: (checkpoint, direction column, cameras that show that queue).
# Direction columns come from logger/zones.py; rows logged before the split have none.
STREAMS = {
    "woodlands_sg_to_jb": ("woodlands", "sg_to_jb", ["2701", "2702", "2704"]),
    # JB->SG: only cameras BEFORE SG immigration see the queue. 2702/4713 JB->SG lanes are after it:
    # busy there means traffic is flowing out, not queuing (14/12/2026 check against checkpoint.sg).
    "woodlands_jb_to_sg": ("woodlands", "jb_to_sg", ["2701"]),
    "tuas_sg_to_jb": ("tuas", "sg_to_jb", ["4703", "4713", "4712"]),
    "tuas_jb_to_sg": ("tuas", "jb_to_sg", ["4703"]),
}
LABELS = {
    "woodlands_sg_to_jb": "Woodlands, SG to JB", "woodlands_jb_to_sg": "Woodlands, JB to SG",
    "tuas_sg_to_jb": "Tuas, SG to JB", "tuas_jb_to_sg": "Tuas, JB to SG",
}


def load_counts() -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / "data" / "counts" / "*.csv"))
                   + glob.glob(str(ROOT / "data" / "backfill" / "counts" / "*.csv")))
    if not files:
        raise SystemExit("No data yet in data/counts/. Let the logger run first.")
    df = pd.concat((pd.read_csv(f, dtype={"camera_id": str}) for f in files), ignore_index=True)
    for col in ("sg_to_jb", "jb_to_sg", "unassigned"):
        if col not in df:
            df[col] = np.nan
    df["t"] = pd.to_datetime(df["image_time_sgt"].fillna(df["logged_at_sgt"]), utc=True, format="ISO8601")
    df["t"] = df["t"].dt.tz_convert("Asia/Singapore")
    return df.dropna(subset=["total"])


def stream_scale(df: pd.DataFrame, key: str) -> dict[str, float]:
    """95th percentile of the directional count per camera (the 'very busy' reference)."""
    _, col, cams = STREAMS[key]
    sub = df[df["camera_id"].isin(cams)].dropna(subset=[col])
    return {c: float(v) for c, v in sub.groupby("camera_id")[col].quantile(0.95).items() if v > 0}


def congestion_index(df: pd.DataFrame, key: str, scale: dict[str, float] | None = None) -> pd.Series:
    """Mean over the stream's cameras of (directional vehicles / camera's 95th pct), per 15-min slot."""
    _, col, cams = STREAMS[key]
    sub = df[df["camera_id"].isin(cams)].dropna(subset=[col])
    if sub.empty:
        return pd.Series(dtype=float)
    scale = scale if scale is not None else stream_scale(df, key)
    wide = sub.pivot_table(index="t", columns="camera_id", values=col, aggfunc="mean")
    for c in wide.columns:
        wide[c] = wide[c] / scale.get(c, np.nan)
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
    try:  # SG + Malaysia (Johor) public holidays from the 'holidays' package
        import holidays as hol
        years = range(2023, 2029)
        holidays = set(hol.Singapore(years=years)) | set(hol.Malaysia(subdiv="01", years=years))
    except Exception as e:
        print(f"(holidays package unavailable: {e}; holiday features off)")
    if args.holidays:
        holidays |= {pd.to_datetime(x.strip(), dayfirst=True).date()
                    for x in Path(args.holidays).read_text().splitlines() if x.strip()}

    df = load_counts()
    print(f"Data: {df['t'].min():%d/%m/%Y %H:%M} to {df['t'].max():%d/%m/%Y %H:%M} SGT, {len(df):,} rows\n")
    for key in STREAMS:
        s = congestion_index(df, key)
        if s.dropna().empty:
            print(f"{LABELS[key]}: no direction data yet\n")
            continue
        res = pd.DataFrame(evaluate(s, holidays)).set_index("horizon_min")
        print(f"=== {LABELS[key]} (lower MAE is better) ===")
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
