"""Song skips and full plays, as a proxy for dissatisfaction (E3).

Listening ratio = (time from a NextSong to the next event in the same session) / track length.
Below 0.50 counts as a skip, 0.85 or more as a full play. Only ratios in [0, 2] are used. A pause or a
visit to another page also ends the interval, so this only approximates real skips.

Events after the cutoff are already filtered out, so a song whose next event comes later is dropped.
The averages come only from train events up to AVERAGES_UNTIL, before every snapshot's label window.
Reproduce them with scripts/estimate_listening_averages.py.
"""
import pandas as pd

AVERAGES_UNTIL = pd.Timestamp("2018-10-11")
SKIP_BELOW, FULL_FROM, MAX_RATIO = 0.50, 0.85, 2.0
SKIP_AVERAGE = 0.16942927
FULL_PLAY_AVERAGE = 0.82153062
SHRINK_SONGS = 50  # fixed in advance, not tuned


def song_ratios(events: pd.DataFrame) -> pd.DataFrame:
    """userId, time and listening ratio of every valid song, in file order (chronological per user)."""
    next_time = events["time"].groupby([events["userId"], events["sessionId"]], sort=False).shift(-1)
    songs = events.loc[events["page"] == "NextSong", ["userId", "time", "length"]]
    ratio = (next_time.loc[songs.index] - songs["time"]).dt.total_seconds() / songs["length"]
    valid = ratio.between(0, MAX_RATIO) & (songs["length"] > 0)  # also drops songs with no next event
    return songs.loc[valid, ["userId", "time"]].assign(ratio=ratio[valid])


def estimate_averages(events: pd.DataFrame) -> dict:
    ratio = song_ratios(events.loc[events["time"] <= AVERAGES_UNTIL])["ratio"]
    return {"SKIP_AVERAGE": float((ratio < SKIP_BELOW).mean()),
            "FULL_PLAY_AVERAGE": float((ratio >= FULL_FROM).mean())}


def build(ctx) -> pd.DataFrame:
    songs = song_ratios(ctx.obs)
    songs["skip"] = (songs["ratio"] < SKIP_BELOW).astype(float)
    songs["full_play"] = (songs["ratio"] >= FULL_FROM).astype(float)
    recent = songs["time"] > ctx.cutoff - pd.Timedelta(days=20)  # same window as ctx.window(20)
    cols = ["skip", "full_play"]
    mean_20d = songs.loc[recent].groupby("userId")[cols].mean().reindex(ctx.users)  # NaN without valid songs
    full = songs.groupby("userId")[cols].agg(["sum", "count"]).reindex(ctx.users, fill_value=0)
    out = pd.DataFrame(index=ctx.users)
    for col, average in (("skip", SKIP_AVERAGE), ("full_play", FULL_PLAY_AVERAGE)):
        out[f"{col}_rate_20d"] = mean_20d[col]
        out[f"{col}_rate_full"] = (full[(col, "sum")] + SHRINK_SONGS * average) / (full[(col, "count")] + SHRINK_SONGS)
    return out
