"""Fixed 20-day window: volume, sessions, page counts and friction rates."""
import pandas as pd

from src import config as C
from src.features.context import page_column


def build(ctx) -> pd.DataFrame:
    w, users = ctx.window(20), ctx.users
    by_user = w.groupby("userId")
    out = pd.DataFrame(index=users)
    out["events_20d"] = by_user.size()
    out["sessions_20d"] = ctx.sessions(20)
    out["active_days_20d"] = ctx.active_days(20)
    out["listen_sec_20d"] = by_user["length"].sum()
    out["unique_artists_20d"] = by_user["artist"].nunique()
    out["paid_ratio_20d"] = (w["level"] == "paid").groupby(w["userId"]).mean()
    out["errors_404_20d"] = (w["status"] == 404).groupby(w["userId"]).sum()
    out = out.fillna(0)  # inactive in the window

    # Session durations and gaps stay NaN when undefined
    sess = w.groupby(["userId", "sessionId"])["time"].agg(["min", "max"]).reset_index()
    sess["dur"] = (sess["max"] - sess["min"]).dt.total_seconds() / 60.0
    sess = sess.sort_values(["userId", "min"])
    sess["gap"] = sess.groupby("userId")["min"].diff().dt.total_seconds() / 3600.0
    out = out.join(sess.groupby("userId").agg(
        avg_sess_min_20d=("dur", "mean"), max_sess_min_20d=("dur", "max"),
        std_sess_min_20d=("dur", "std"), mean_gap_hr_20d=("gap", "mean"),
        max_gap_hr_20d=("gap", "max"),
    ))

    p = ctx.pages(20)
    for page in C.KEY_PAGES:
        out["c20_" + page_column(page)] = p[page]
    songs, sessions = p["NextSong"], out["sessions_20d"]
    out["thumbs_down_per_song_20d"] = p["Thumbs Down"] / (songs + 1)
    out["thumbs_ratio_20d"] = p["Thumbs Down"] / (p["Thumbs Up"] + 1)
    out["ads_per_song_20d"] = p["Roll Advert"] / (songs + 1)
    out["ads_per_session_20d"] = p["Roll Advert"] / (sessions + 1)
    out["downgrade_per_sess_20d"] = p["Downgrade"] / (sessions + 1)
    return out
