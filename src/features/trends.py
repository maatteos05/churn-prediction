"""Recent activity relative to longer baselines."""
import pandas as pd


def build(ctx) -> pd.DataFrame:
    songs7 = ctx.pages(7)["NextSong"]
    songs_per_day = ctx.pages()["NextSong"] / ctx.observed_days
    out = pd.DataFrame(index=ctx.users)
    out["song_rate_7d_vs_full"] = (songs7 / 7.0) / (songs_per_day + 0.1)
    out["song_rate_3d_vs_7d"] = (ctx.pages(3)["NextSong"] / 3.0) / ((songs7 / 7.0) + 0.1)
    out["sess_rate_7d_vs_20d"] = (ctx.sessions(7) / 7.0) / ((ctx.sessions(20) / 20.0) + 0.05)
    out["thumbs_down_7d_share"] = ctx.pages(7)["Thumbs Down"] / (ctx.pages(20)["Thumbs Down"] + 1)
    return out
