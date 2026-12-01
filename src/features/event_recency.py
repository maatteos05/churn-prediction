"""Days since specific friction/engagement events (NaN = never happened)."""
import pandas as pd

EVENTS = {
    "Thumbs Down": "days_since_thumbs_down",
    "Thumbs Up": "days_since_thumbs_up",
    "Downgrade": "days_since_downgrade",
    "Submit Downgrade": "days_since_submit_downgrade",
    "Roll Advert": "days_since_ad",
    "Help": "days_since_help",
}


def build(ctx) -> pd.DataFrame:
    out = pd.DataFrame(index=ctx.users)
    for page, name in EVENTS.items():
        last = ctx.obs.loc[ctx.obs["page"] == page].groupby("userId")["time"].max()
        out[name] = ctx.days_since(pd.to_datetime(last.reindex(ctx.users)))
    return out
