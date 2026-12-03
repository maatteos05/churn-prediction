"""Rhythm 4: active-day streaks and listening pace, each compared with the user's own habits.

The rhythm blocks that helped all compare recent behaviour with the user's own average. Two
dimensions they do not cover:
- streaks of consecutive active days: the streak that ends on the user's last active day vs the
  mean length of their streaks (a user who usually comes back several days in a row but whose last
  visit was a one-day blip looks different from one in the middle of a long streak),
- listening pace: songs per hour of session time in the last 3 sessions vs the user's overall pace.
Users with one active day have a streak ratio of 1; pace is NaN without session time.
"""
import numpy as np
import pandas as pd


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "sessionId", "time", "page"]]
    out = pd.DataFrame(index=ctx.users)

    days = ev[["userId"]].assign(day=ev["time"].dt.floor("D")).drop_duplicates().sort_values(["userId", "day"], kind="stable")
    new_streak = days.groupby("userId")["day"].diff().dt.days.ne(1)  # first day of each streak (NaN diff -> True)
    days["streak"] = new_streak.groupby(days["userId"]).cumsum()
    lengths = days.groupby(["userId", "streak"]).size()
    out["current_streak_days"] = lengths.groupby(level="userId").last()
    out["mean_streak_days"] = lengths.groupby(level="userId").mean()
    out["streak_vs_mean"] = out["current_streak_days"] / out["mean_streak_days"]

    sess = ev.assign(song=(ev["page"] == "NextSong")).groupby(["userId", "sessionId"], sort=False).agg(
        start=("time", "min"), end=("time", "max"), songs=("song", "sum")).reset_index()
    sess = sess.sort_values(["userId", "start"], kind="stable")
    sess["hours"] = (sess["end"] - sess["start"]).dt.total_seconds() / 3600
    pace = lambda s: s["songs"].sum() / s["hours"].sum() if s["hours"].sum() > 0 else np.nan
    overall = sess.groupby("userId").apply(pace, include_groups=False)
    recent = sess.groupby("userId").tail(3).groupby("userId").apply(pace, include_groups=False)
    out["pace_last3_vs_mean"] = recent / (overall + 1)
    return out
