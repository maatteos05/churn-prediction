"""Last moments before the cutoff (planned block E + the "last-3-events triggers" idea).

Every `Cancel` directly follows a visit to Downgrade, Roll Advert, Settings or Thumbs Down, so what a
user was doing at the very end of their history may matter more than their averages:
- last session: size, length, songs, friction, and its length relative to the user's usual session;
- last 20 events: page mix and how long they took;
- last 3 events: how many were trigger pages (Help included as a friction signal).

Events are ordered by time with a stable sort, so ties keep file order (chronological per user).
Users with no event in the observed history (possible only with a history cap) get NaN.
"""
import numpy as np
import pandas as pd

from src.features.context import page_column

TRIGGERS = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down", "Help"]
FRICTION = ["Thumbs Down", "Roll Advert", "Downgrade", "Settings", "Help", "Error"]
LAST20_PAGES = ["NextSong", "Thumbs Down", "Roll Advert", "Downgrade", "Settings", "Help", "Error"]
LAST_N, LAST_K = 20, 3


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "time", "page", "sessionId"]].sort_values(["userId", "time"], kind="stable")
    uid = ev["userId"]
    back = ev.groupby("userId", sort=False).cumcount(ascending=False).to_numpy()  # 0 = last event
    out = pd.DataFrame(index=ctx.users)

    # last session: the session of the user's last event
    last_sid = ev.loc[back == 0].set_index("userId")["sessionId"]
    in_last = ev["sessionId"].to_numpy() == uid.map(last_sid).to_numpy()
    s = ev.loc[in_last]
    g = s.groupby("userId")
    out["last_sess_events"] = g.size()
    out["last_sess_songs"] = (s["page"] == "NextSong").groupby(s["userId"]).sum()
    out["last_sess_min"] = (g["time"].max() - g["time"].min()).dt.total_seconds() / 60
    out["last_sess_thumbs_down"] = (s["page"] == "Thumbs Down").groupby(s["userId"]).sum()
    out["last_sess_ads"] = (s["page"] == "Roll Advert").groupby(s["userId"]).sum()
    out["last_sess_friction"] = s["page"].isin(FRICTION).groupby(s["userId"]).sum()
    out["last_sess_friction_share"] = out["last_sess_friction"] / out["last_sess_events"]
    sess = ev.groupby(["userId", "sessionId"], sort=False)["time"].agg(["min", "max"])
    avg_min = ((sess["max"] - sess["min"]).dt.total_seconds() / 60).groupby(level="userId").mean()
    out["last_sess_vs_avg_min"] = out["last_sess_min"] / (avg_min.reindex(out.index) + 1)

    # last 20 events: page mix and time span
    w = ev.loc[back < LAST_N]
    for page in LAST20_PAGES:
        out[f"last{LAST_N}_share_{page_column(page)}"] = (w["page"] == page).groupby(w["userId"]).mean()
    gw = w.groupby("userId")["time"]
    out[f"last{LAST_N}_span_hr"] = (gw.max() - gw.min()).dt.total_seconds() / 3600

    # last 3 events: trigger pages
    t = ev.loc[back < LAST_K]
    for page in TRIGGERS:
        out[f"last{LAST_K}_{page_column(page)}"] = (t["page"] == page).groupby(t["userId"]).sum()
    out[f"last{LAST_K}_triggers"] = t["page"].isin(TRIGGERS).groupby(t["userId"]).sum()

    seen = out.index.isin(ev["userId"].unique())
    return out.astype(float).where(pd.Series(seen, index=out.index), np.nan)
