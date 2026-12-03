"""Rhythm, part 3: the current absence under the user's own gap distribution, and time-of-visit habits.

Survival-style view (churn studies on game logs model time between sessions with survival methods):
- absence_gap_pct: share of the user's past gaps between session starts that were shorter than the
  current absence (hours since the last event). Near 1 = longer away than ever before.
- n_gaps_longer_than_absence: how many times the user came back after an even longer break.
- mean_residual_gap_hr: mean of (gap - absence) over past gaps longer than the absence, i.e. how much
  longer the user usually stayed away once already this long away (NaN if never).
Time-of-visit habits (circular statistics; 1 = always the same hour/weekday, 0 = spread out):
- hour_regularity, weekday_regularity of session starts, and last_start_hour_dev, the circular
  distance (0..1) between the last session's start hour and the user's mean start hour.
Users with fewer than 2 sessions get NaN for gap features.
"""
import numpy as np
import pandas as pd


def _circular(angle, users):
    """Mean resultant length and mean angle per user."""
    c, s = np.cos(angle), np.sin(angle)
    g = pd.DataFrame({"c": c, "s": s}).groupby(users.to_numpy())
    m = g.mean()
    return np.hypot(m["c"], m["s"]), np.arctan2(m["s"], m["c"])


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "sessionId", "time"]]
    starts = ev.groupby(["userId", "sessionId"], sort=False)["time"].min().reset_index()
    starts = starts.sort_values(["userId", "time"], kind="stable").reset_index(drop=True)
    starts["gap"] = starts.groupby("userId")["time"].diff().dt.total_seconds() / 3600
    absence = (ctx.cutoff - ctx.base["last_seen"]).dt.total_seconds() / 3600
    gaps = starts.dropna(subset=["gap"]).copy()
    gaps["absence"] = gaps["userId"].map(absence)
    gaps["shorter"] = gaps["gap"] < gaps["absence"]
    gaps["excess"] = (gaps["gap"] - gaps["absence"]).where(~gaps["shorter"])
    g = gaps.groupby("userId")
    out = pd.DataFrame(index=ctx.users)
    out["absence_gap_pct"] = g["shorter"].mean()
    out["n_gaps_longer_than_absence"] = (~gaps["shorter"]).groupby(gaps["userId"]).sum().reindex(out.index)
    out["mean_residual_gap_hr"] = g["excess"].mean()
    hour = starts["time"].dt.hour + starts["time"].dt.minute / 60
    r_h, mean_h = _circular(2 * np.pi * hour / 24, starts["userId"])
    r_w, _ = _circular(2 * np.pi * starts["time"].dt.dayofweek / 7, starts["userId"])
    out["hour_regularity"] = r_h
    out["weekday_regularity"] = r_w
    last_hour = (2 * np.pi * hour / 24).groupby(starts["userId"]).last()
    out["last_start_hour_dev"] = np.abs(np.angle(np.exp(1j * (last_hour - mean_h)))) / np.pi
    n_sessions = starts.groupby("userId").size().reindex(out.index)
    out.loc[n_sessions < 2, ["hour_regularity", "weekday_regularity", "last_start_hour_dev"]] = np.nan
    return out
