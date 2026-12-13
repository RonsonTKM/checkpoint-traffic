"""
"How long until this jam clears, if I leave now / in 30 min / ... / in 6 h?"

Analog method: find past moments that looked like now (similar congestion level, similar time of day,
same kind of day, same trend), then follow what happened next in each of them. For a leave time
now + h, each past case gives "minutes from case + h until the index first fell below JAM_LEVEL"
(0 if it was already light). The median of those is the estimate; the 25th-75th percentiles are the range.

Times are on a regular 15-min grid. Gaps in the data are skipped, not counted as jams.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

JAM_LEVEL = 0.35      # index below this = Light
STEP_MIN = 15
MAX_WAIT = 8 * 4      # follow each case for at most 8 h (in 15-min steps)
HORIZON = 6 * 4       # leave-time chart reaches 6 h ahead
MIN_CASES = 5


def day_group(ts) -> np.ndarray:
    """Mon-Thu = 0, Fri = 1, Sat = 2, Sun = 3."""
    d = np.asarray(ts.dayofweek)
    return np.where(d <= 3, 0, d - 3)


class Analogs:
    def __init__(self, hist: pd.Series):
        h = hist.dropna()
        if h.empty:
            self.ok = False
            return
        self.ok = True
        grid = pd.date_range(h.index.min(), h.index.max(), freq=f"{STEP_MIN}min")
        g = h.reindex(grid)
        self.t = grid
        self.v = g.to_numpy(dtype=float)
        n = len(self.v)
        self.tod = np.asarray(grid.hour * 60 + grid.minute)
        self.grp = day_group(grid)
        self.prev = np.concatenate([[np.nan, np.nan], self.v[:-2]])
        # first index >= i whose value is below JAM_LEVEL (n if none)
        below = self.v < JAM_LEVEL
        nb = np.full(n + 1, n)
        for i in range(n - 1, -1, -1):
            nb[i] = i if below[i] else nb[i + 1]
        self.nb = nb
        self.nan_cum = np.concatenate([[0], np.cumsum(np.isnan(self.v))])

    def _cases(self, level: float, at: pd.Timestamp, rising: bool | None, cv: bool = False) -> np.ndarray:
        tol = max(0.1, 0.2 * level)
        at_m = at.hour * 60 + at.minute
        diff = np.abs(((self.tod - at_m) + 720) % 1440 - 720)
        span = HORIZON + MAX_WAIT
        n = len(self.v)
        idx = np.arange(n)
        cutoff = at - pd.Timedelta(minutes=STEP_MIN * span)
        # cv=True (backtests only): use every case at least 3 days away from 'at', before or after
        timeok = (np.abs(self.t - at) > pd.Timedelta(days=3)) if cv else (self.t < cutoff)
        base = (np.abs(self.v - level) <= tol) & (diff <= 120) & timeok & (idx + span < n)
        # a jam only matches past jams, a clear road only past clear roads
        base &= (self.v >= JAM_LEVEL) if level >= JAM_LEVEL else (self.v < JAM_LEVEL)
        # enough data afterwards (<= 30% missing over the follow-up window)
        end = np.minimum(idx + span, n)
        base &= (self.nan_cum[end] - self.nan_cum[idx]) <= 0.3 * span
        tries = []
        grp = day_group(pd.DatetimeIndex([at]))[0]
        rise = None if rising is None else ((self.v - self.prev) > 0) == rising
        for use_grp, use_rise in ((True, True), (False, True), (True, False), (False, False)):
            m = base.copy()
            if use_grp:
                m &= self.grp == grp
            if use_rise and rise is not None:
                m &= rise
            tries.append(m)
            if self._dedupe(np.flatnonzero(m)).size >= 8:
                break
        return self._dedupe(np.flatnonzero(tries[-1]))

    @staticmethod
    def _dedupe(ix: np.ndarray) -> np.ndarray:
        out, last = [], -10**9
        for i in ix:
            if i - last >= 12:  # one case per 3 h
                out.append(i)
                last = i
        return np.asarray(out, dtype=int)

    def wait_after(self, i: int, k: int) -> float:
        """Minutes from case i + k steps until the index is below JAM_LEVEL (capped at 8 h)."""
        j = i + k
        w = self.nb[j] - j
        return float(min(w, MAX_WAIT) * STEP_MIN)

    def forecast(self, level: float, at: pd.Timestamp, rising: bool | None, steps: list[int], cv: bool = False) -> dict | None:
        if not self.ok or np.isnan(level):
            return None
        cases = self._cases(level, at, rising, cv)
        if cases.size < MIN_CASES:
            return {"n": int(cases.size), "points": None}
        pts = []
        for k in steps:
            waits = np.array([self.wait_after(i, k) for i in cases])
            lv = self.v[cases + k]
            lv = lv[~np.isnan(lv)]
            q1, med, q3 = np.percentile(waits, [25, 50, 75])
            pts.append({"k": k, "med": round(float(med)), "q1": round(float(q1)), "q3": round(float(q3)),
                        "level": None if lv.size == 0 else round(float(np.median(lv)), 3),
                        "p_jam": round(float((waits > 0).mean()), 2)})
        return {"n": int(cases.size), "points": pts}


def fmt_min(m: float) -> str:
    if m >= MAX_WAIT * STEP_MIN:
        return "8h+"
    m = int(round(m / 5) * 5)
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m} min"
