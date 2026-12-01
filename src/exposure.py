"""Cancel-risk exposure over the label window, used only to TRAIN the two-stage model (S2).

A user's exposure is the sum of the fixed rates in exposure_risk.RATES over the risky pages they actually
visited in (cutoff, cutoff + 10 days], the same window as the label. Visits stop when a user cancels.

It looks into the future, so it must never be a feature. It sits next to `target` in labeled matrices,
is listed in matrix.META, and doesn't exist in the test or unlabeled matrices.
"""
import pandas as pd

from src import config as C
from src.features.exposure_risk import RATES, RISK_PAGES

MIN_RATE = min(RATES.values())


def window_exposure(events: pd.DataFrame, user_ids, cutoff) -> pd.Series:
    """Exposure per user (0 without risky visits), in the order of `user_ids`."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=C.HORIZON_DAYS)
    inside = (events["time"] > cutoff) & (events["time"] <= end) & events["page"].isin(RISK_PAGES)
    ev = events.loc[inside, ["userId", "page", "level"]]
    keys = zip(ev["page"].astype(object), ev["level"].astype(object))
    rates = pd.Series([RATES.get(key, 0.0) for key in keys], index=ev.index, dtype=float)
    return rates.groupby(ev["userId"]).sum().reindex(user_ids, fill_value=0.0)
