"""Rhythm, part 2: is the user's engagement fading compared with their own habits?

The rhythm block (gaps between sessions, absence vs usual gap) helped both offline and on the public LB.
This block adds trends of the same kind, all as ratios to the user's own average so they barely
depend on how much history the snapshot has:
- session length and songs per session in the last 3 sessions vs the user's average,
- the last 3 gaps between session starts vs the user's average gap,
- active days in the last 7 days vs the user's usual share of active days,
- how many of the last weeks (7-day blocks back from the cutoff) were active, as a share of observed weeks.
Users with too few sessions get NaN where a ratio is undefined.
"""
import numpy as np
import pandas as pd


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "sessionId", "time", "page"]]
    sess = ev.assign(song=(ev["page"] == "NextSong")).groupby(["userId", "sessionId"], sort=False).agg(
        start=("time", "min"), end=("time", "max"), songs=("song", "sum")).reset_index()
    sess = sess.sort_values(["userId", "start"], kind="stable")
    sess["dur_hr"] = (sess["end"] - sess["start"]).dt.total_seconds() / 3600
    sess["gap_hr"] = sess.groupby("userId")["start"].diff().dt.total_seconds() / 3600
    g = sess.groupby("userId")
    last3 = sess.groupby("userId").tail(3).groupby("userId")
    gaps = sess.dropna(subset=["gap_hr"])
    out = pd.DataFrame(index=ctx.users)
    out["sess_dur_last3_vs_mean"] = last3["dur_hr"].mean() / (g["dur_hr"].mean() + 0.1)
    out["sess_dur_last_vs_mean"] = g["dur_hr"].last() / (g["dur_hr"].mean() + 0.1)
    out["songs_last3_vs_mean"] = last3["songs"].mean() / (g["songs"].mean() + 1)
    n_gaps = gaps.groupby("userId").size().reindex(out.index)
    gap_ratio = gaps.groupby("userId").tail(3).groupby("userId")["gap_hr"].mean() / (
        gaps.groupby("userId")["gap_hr"].mean() + 1)
    out["gap_last3_vs_mean"] = gap_ratio.where(n_gaps >= 4)  # needs older gaps to compare with
    usual_share = ctx.base["active_days"] / np.ceil(ctx.observed_days)
    out["active_days_7d_vs_usual"] = (ctx.active_days(7) / 7) / (usual_share + 0.05)
    weeks_ago = np.floor((ctx.cutoff - ev["time"]).dt.total_seconds() / (7 * 86400)).astype(int)
    active_weeks = weeks_ago.groupby(ev["userId"]).nunique().reindex(out.index, fill_value=0)
    out["active_week_share"] = active_weeks / np.ceil(ctx.observed_days / 7)
    return out
