"""Full-history rates (normalised by time, songs or sessions)."""
import numpy as np
import pandas as pd


def build(ctx) -> pd.DataFrame:
    b, p, days = ctx.base, ctx.pages(), ctx.observed_days
    songs, sessions = p["NextSong"], b["sessions"]
    span = np.maximum((b["last_seen"] - b["first_seen"]).dt.total_seconds() / 86400, 1.0)
    out = pd.DataFrame(index=ctx.users)
    out["full_paid_ratio"] = (ctx.obs["level"] == "paid").groupby(ctx.obs["userId"]).mean()
    out["full_events_per_day"] = b["events"] / days
    out["full_songs_per_day"] = songs / days
    out["full_sessions_per_day"] = sessions / days
    out["full_active_day_ratio"] = b["active_days"] / days
    out["full_songs_per_active_day"] = songs / np.maximum(b["active_days"], 1)
    out["full_songs_per_session"] = songs / np.maximum(sessions, 1)
    out["full_listen_per_day"] = b["listen_sec"] / days
    out["full_span_vs_obs_ratio"] = span / days
    out["full_thumbs_down_per_song"] = p["Thumbs Down"] / (songs + 1)
    out["full_thumbs_up_per_song"] = p["Thumbs Up"] / (songs + 1)
    out["full_thumbs_ratio"] = p["Thumbs Down"] / (p["Thumbs Up"] + 1)
    out["full_ads_per_song"] = p["Roll Advert"] / (songs + 1)
    out["full_ads_per_session"] = p["Roll Advert"] / (sessions + 1)
    out["full_downgrade_per_sess"] = p["Downgrade"] / (sessions + 1)
    out["full_playlist_per_song"] = p["Add to Playlist"] / (songs + 1)
    out["full_friend_per_sess"] = p["Add Friend"] / (sessions + 1)
    out["full_help_per_sess"] = p["Help"] / (sessions + 1)
    return out
