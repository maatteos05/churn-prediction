"""Session rhythm: how regular a user's visits are, and how unusual the current absence is.

Game-churn studies use session lengths and the intervals between sessions. Here the key signal is a
ratio: hours since the last event divided by the user's own usual gap between session starts. Ratios
of the user's own behaviour barely depend on how much history the snapshot has.
Users with one session have no gap: their gap features are NaN.
"""
import numpy as np
import pandas as pd


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "sessionId", "time"]]
    starts = ev.groupby(["userId", "sessionId"], sort=False)["time"].min().reset_index()
    starts = starts.sort_values(["userId", "time"], kind="stable")
    gap = starts.groupby("userId")["time"].diff().dt.total_seconds() / 3600
    starts["gap"] = gap
    g = starts.dropna(subset=["gap"]).groupby("userId")["gap"]
    out = pd.DataFrame(index=ctx.users)
    out["gap_mean_hr"] = g.mean()
    out["gap_median_hr"] = g.median()
    out["gap_cv"] = g.std() / (g.mean() + 1)
    out["gap_last_hr"] = g.last()
    out["gap_last_vs_mean"] = out["gap_last_hr"] / (out["gap_mean_hr"] + 1)
    absence = (ctx.cutoff - ctx.base["last_seen"]).dt.total_seconds() / 3600
    out["absence_vs_mean_gap"] = absence / (out["gap_mean_hr"] + 1)
    out["absence_vs_median_gap"] = absence / (out["gap_median_hr"] + 1)
    out["absence_vs_max_gap"] = absence / (g.max().reindex(out.index) + 1)
    # sessions in the last 7 days vs the user's average weekly pace over the observed history
    week = ctx.sessions(7)
    weeks_seen = np.maximum(ctx.observed_days / 7, 1)
    out["sessions_7d_vs_pace"] = week / (ctx.base["sessions"] / weeks_seen + 1)
    return out
