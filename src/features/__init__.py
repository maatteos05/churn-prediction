"""Feature blocks. A feature set is a list of block names (configs/feature_sets.yaml)."""
import pandas as pd

from src.features import (
    decayed, event_recency, exposure_risk, history_rates, last_moments, listening, plan_events, plan_switches, profile, rhythm, rhythm2, rhythm2b, rhythm2c, rhythm3, rhythm4, self_trend, short_windows, trends, window_20d,
)
from src.features.context import Context

BLOCKS = {
    "profile": profile.build,
    "history_rates": history_rates.build,
    "plan_switches": plan_switches.build,
    "event_recency": event_recency.build,
    "window_20d": window_20d.build,
    "short_windows": short_windows.build,
    "trends": trends.build,
    "exposure_risk": exposure_risk.build,
    "listening": listening.build,
    "last_moments": last_moments.build,
    "decayed": decayed.build,
    "rhythm": rhythm.build,
    "rhythm2": rhythm2.build,
    "rhythm2b": rhythm2b.build,
    "rhythm2c": rhythm2c.build,
    "rhythm3": rhythm3.build,
    "rhythm4": rhythm4.build,
    "self_trend": self_trend.build,
    "plan_events": plan_events.build,
}


def build_features(events: pd.DataFrame, cutoff, blocks, cap_days=None) -> pd.DataFrame:
    """One row per eligible user, indexed by integer userId. `cap_days`: history cap (see Context)."""
    ctx = Context(events, cutoff, cap_days)
    out = pd.concat([BLOCKS[b](ctx) for b in blocks], axis=1)
    if not out.columns.is_unique:
        raise ValueError(f"duplicate features: {list(out.columns[out.columns.duplicated()])}")
    if not out.index.equals(ctx.users):
        raise ValueError("a block changed the set or order of users")
    return out
