"""Rhythm 2b: the rhythm2 trends over a longer recent window (last 5 sessions, last 14 days).

rhythm2 compares the last 3 sessions / last 7 days with the user's own average and helped both offline
and on the public LB. This block adds the same ratios one step further back, so the model can see
whether a slowdown is recent or has been building up:
- session length and songs per session in the last 5 sessions vs the user's average,
- the last 5 gaps between session starts vs the user's average gap (needs at least 6 gaps),
- active days in the last 14 days vs the user's usual share of active days.
"""
import numpy as np
import pandas as pd

K, DAYS = 5, 14


def build(ctx) -> pd.DataFrame:
    return build_window(ctx, K, DAYS)


def build_window(ctx, K, DAYS) -> pd.DataFrame:
    """The rhythm2 ratios over the last K sessions and the last DAYS days (also used by rhythm2c)."""
    ev = ctx.obs[["userId", "sessionId", "time", "page"]]
    sess = ev.assign(song=(ev["page"] == "NextSong")).groupby(["userId", "sessionId"], sort=False).agg(
        start=("time", "min"), end=("time", "max"), songs=("song", "sum")).reset_index()
    sess = sess.sort_values(["userId", "start"], kind="stable")
    sess["dur_hr"] = (sess["end"] - sess["start"]).dt.total_seconds() / 3600
    sess["gap_hr"] = sess.groupby("userId")["start"].diff().dt.total_seconds() / 3600
    g = sess.groupby("userId")
    lastk = sess.groupby("userId").tail(K).groupby("userId")
    gaps = sess.dropna(subset=["gap_hr"])
    out = pd.DataFrame(index=ctx.users)
    out[f"sess_dur_last{K}_vs_mean"] = lastk["dur_hr"].mean() / (g["dur_hr"].mean() + 0.1)
    out[f"songs_last{K}_vs_mean"] = lastk["songs"].mean() / (g["songs"].mean() + 1)
    n_gaps = gaps.groupby("userId").size().reindex(out.index)
    ratio = gaps.groupby("userId").tail(K).groupby("userId")["gap_hr"].mean() / (gaps.groupby("userId")["gap_hr"].mean() + 1)
    out[f"gap_last{K}_vs_mean"] = ratio.where(n_gaps >= K + 1)
    usual_share = ctx.base["active_days"] / np.ceil(ctx.observed_days)
    out[f"active_days_{DAYS}d_vs_usual"] = (ctx.active_days(DAYS) / DAYS) / (usual_share + 0.05)
    return out
