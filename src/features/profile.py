"""Static profile, last state and recency."""
import numpy as np
import pandas as pd


def build(ctx) -> pd.DataFrame:
    b = ctx.base
    out = pd.DataFrame(index=ctx.users)
    out["gender"] = b["gender"].astype(object)
    out["last_level"] = ctx.last_state["level"].astype(object)
    out["last_page"] = ctx.last_state["page"].astype(object)
    ua = b["userAgent"].astype(object).fillna("")
    out["device_os"] = np.select(
        [
            ua.str.contains("iPhone|iPad", case=False),
            ua.str.contains("Macintosh", case=False),
            ua.str.contains("Windows", case=False),
            ua.str.contains("Linux|X11", case=False),
        ],
        ["iOS", "Mac", "Windows", "Linux"], default="Other",
    )
    out["tenure_days"] = ctx.days_since(b["registration"])
    out["days_since_last_seen"] = ctx.days_since(b["last_seen"])
    out["hours_since_last_seen"] = (ctx.cutoff - b["last_seen"]).dt.total_seconds() / 3600
    return out
