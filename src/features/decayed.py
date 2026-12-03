"""Exponentially time-decayed activity (KKBox churn winner style: features relative to the prediction date).

Each event counts exp(-age / half_life * ln 2), age in days before the cutoff. With half-lives of 3 and 10
days, events older than ~30 days weigh almost nothing, so the features barely depend on how much history
a user has (40 days at Nov 10, 50 in test). Ratios use decayed songs as the denominator, +1 smoothing.
"""
import numpy as np
import pandas as pd

from src.features.context import page_column

HALF_LIVES = (3, 10)
PAGES = ["NextSong", "Thumbs Up", "Thumbs Down", "Roll Advert", "Downgrade", "Add Friend", "Add to Playlist"]


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "time", "page"]]
    age = (ctx.cutoff - ev["time"]).dt.total_seconds().to_numpy() / 86400
    keep = ev["page"].isin(PAGES).to_numpy()
    out = pd.DataFrame(index=ctx.users)
    for h in HALF_LIVES:
        w = np.exp(-age * np.log(2) / h)
        all_events = pd.Series(w, index=ev.index).groupby(ev["userId"]).sum()
        out[f"dec{h}_events"] = all_events
        sub = pd.DataFrame({"userId": ev["userId"].to_numpy()[keep], "page": ev["page"][keep].astype(str).to_numpy(),
                            "w": w[keep]})
        sums = sub.pivot_table(index="userId", columns="page", values="w", aggfunc="sum", fill_value=0.0)
        sums = sums.reindex(columns=PAGES, fill_value=0.0).reindex(ctx.users, fill_value=0.0)
        songs = sums["NextSong"]
        out[f"dec{h}_songs"] = songs
        for page in PAGES[1:]:
            out[f"dec{h}_{page_column(page)}_per_song"] = sums[page] / (songs + 1)
    out = out.fillna({c: 0.0 for c in out.columns if c.endswith("_events")})
    out["dec_momentum_songs"] = out["dec3_songs"] / (out["dec10_songs"] + 1)
    out["dec_momentum_events"] = out["dec3_events"] / (out["dec10_events"] + 1)
    return out
