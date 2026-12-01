"""Cancellation risk from page visits, and dissatisfaction (E1).

The event right before every `Cancel` is a visit to one of four pages. Each visit gets a fixed rate:
the chance that the user's next event is `Cancel`, by page and plan. The features add up these rates
over past visits, as a forecast of the risk the user will face, and measure dissatisfaction separately.

The constants come only from train events up to RATES_UNTIL. Users who cancelled by then are excluded
from every snapshot (the earliest cutoff is Oct 11), so no snapshot's labels are used.
Reproduce them with scripts/estimate_exposure_rates.py.
"""
import numpy as np
import pandas as pd

RATES_UNTIL = pd.Timestamp("2018-10-11")
RISK_PAGES = ["Downgrade", "Roll Advert", "Settings", "Thumbs Down"]

# (page, plan) -> P(next event is Cancel). Pairs that never occur have no risk.
RATES = {
    ("Downgrade", "paid"): 0.01351877,
    ("Roll Advert", "free"): 0.00413501,
    ("Roll Advert", "paid"): 0.02628399,
    ("Settings", "free"): 0.00951949,
    ("Settings", "paid"): 0.00719319,
    ("Thumbs Down", "free"): 0.00468158,
    ("Thumbs Down", "paid"): 0.00183873,
}
THUMBS_DOWN_SHARE = 0.18082667  # thumbs down / all thumbs
THUMBS_UP_PER_SONG = 0.05463155

# Fixed in advance, not tuned
SHRINK_THUMBS, SHRINK_SONGS = 20, 100
HALF_LIVES = (5, 10)


def estimate_constants(events: pd.DataFrame) -> dict:
    """Rates and averages from events up to RATES_UNTIL, in file order (chronological per user)."""
    ev = events.loc[events["time"] <= RATES_UNTIL, ["userId", "page", "level"]]
    page, level = ev["page"].astype(object), ev["level"].astype(object)
    to_cancel = page.groupby(ev["userId"]).shift(-1) == "Cancel"
    risky = page.isin(RISK_PAGES)
    rates = to_cancel[risky].groupby([page[risky], level[risky]]).mean()
    n = page.value_counts()
    return {
        "RATES": {key: float(rate) for key, rate in rates.items()},
        "THUMBS_DOWN_SHARE": float(n["Thumbs Down"] / (n["Thumbs Down"] + n["Thumbs Up"])),
        "THUMBS_UP_PER_SONG": float(n["Thumbs Up"] / n["NextSong"]),
    }


def build(ctx) -> pd.DataFrame:
    users, p = ctx.users, ctx.pages()
    ev = ctx.obs.loc[ctx.obs["page"].isin(RISK_PAGES), ["userId", "time", "page", "level"]]
    page, level = ev["page"].astype(object), ev["level"].astype(object)
    risk = pd.Series([RATES.get(key, 0.0) for key in zip(page, level)], index=ev.index, dtype=float)
    age = ctx.days_since(ev["time"])
    recent = age < 20  # same window as ctx.window(20): (cutoff - 20d, cutoff]
    total = lambda values: values.groupby(ev.loc[values.index, "userId"]).sum().reindex(users, fill_value=0.0)

    days, days_20 = ctx.observed_days, np.minimum(ctx.observed_days, 20)
    risk_20d, sessions_20d = total(risk[recent]), ctx.sessions(20)
    out = pd.DataFrame(index=users)
    out["risk_20d_per_day"] = risk_20d / days_20
    out["risk_full_per_day"] = total(risk) / days
    out["risk_per_session_20d"] = (risk_20d / sessions_20d.where(sessions_20d > 0)).fillna(0.0)
    for h in HALF_LIVES:
        # recency-weighted risk / the same weights integrated over the observed days
        weight = h / np.log(2) * (1 - 0.5 ** (days / h))
        out[f"risk_ewma_{h}d"] = total(risk * 0.5 ** (age / h)) / weight
    paid_ad = ((page == "Roll Advert") & (level == "paid")).astype(float)
    out["paid_ads_20d_per_day"] = total(paid_ad[recent]) / days_20

    down, up = p["Thumbs Down"], p["Thumbs Up"]
    out["dissat_shrunk"] = (down + SHRINK_THUMBS * THUMBS_DOWN_SHARE) / (down + up + SHRINK_THUMBS)
    out["thumbs_up_per_song_shrunk"] = (up + SHRINK_SONGS * THUMBS_UP_PER_SONG) / (p["NextSong"] + SHRINK_SONGS)
    relative = out["dissat_shrunk"] / THUMBS_DOWN_SHARE
    out["risk_20d_x_dissat"] = out["risk_20d_per_day"] * relative
    out["risk_ewma_10d_x_dissat"] = out["risk_ewma_10d"] * relative
    return out
