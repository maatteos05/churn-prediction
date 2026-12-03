"""Dissatisfaction and friction now vs the user's own history (same idea as rhythm2, for page mix).

Churn is triggered by Downgrade / Roll Advert / Settings / Thumbs Down visits, and its risk rises with
past dissatisfaction. Here each user's last 3 sessions are compared with their whole observed history:
- thumbs down, thumbs up, ads and friction pages per song: last 3 sessions minus history,
- positive engagement (playlist adds + friends) per song: last 3 sessions minus history,
- "sentiment flip": hours since the last thumbs up minus hours since the last thumbs down
  (positive when the most recent opinion was negative; NaN if either never happened).
Rates use (count + prior) / (songs + 10) so users with few songs stay near their history.
"""
import numpy as np
import pandas as pd

FRICTION = ["Downgrade", "Settings", "Help", "Error"]
POSITIVE = ["Add to Playlist", "Add Friend"]
PAGES = {"td": ["Thumbs Down"], "tu": ["Thumbs Up"], "ad": ["Roll Advert"], "fr": FRICTION, "pos": POSITIVE}


def _counts(ev, users):
    songs = (ev["page"] == "NextSong").groupby(ev["userId"]).sum().reindex(users, fill_value=0)
    out = {k: ev["page"].isin(p).groupby(ev["userId"]).sum().reindex(users, fill_value=0) for k, p in PAGES.items()}
    return songs, out


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "sessionId", "time", "page"]]
    users = ctx.users
    starts = ev.groupby(["userId", "sessionId"], sort=False)["time"].min().reset_index()
    starts = starts.sort_values(["userId", "time"], kind="stable")
    last3 = starts.groupby("userId").tail(3)[["userId", "sessionId"]]
    recent = ev.merge(last3, on=["userId", "sessionId"])
    h_songs, h = _counts(ev, users)
    r_songs, r = _counts(recent, users)
    out = pd.DataFrame(index=users)
    for k in PAGES:
        hist_rate = h[k] / (h_songs + 10)
        out[f"{k}_per_song_last3_minus_hist"] = (r[k] + hist_rate * 10) / (r_songs + 10) - hist_rate
    last = lambda page: ev.loc[ev["page"] == page].groupby("userId")["time"].max().reindex(users)
    hours = lambda t: (ctx.cutoff - t).dt.total_seconds() / 3600
    out["sentiment_flip_hr"] = hours(last("Thumbs Up")) - hours(last("Thumbs Down"))
    return out
