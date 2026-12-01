"""Counts over the last 7, 3 and 1 days."""
import pandas as pd

from src.features.context import page_column

PAGES = {
    7: ["NextSong", "Thumbs Up", "Thumbs Down", "Roll Advert", "Downgrade", "Submit Downgrade"],
    3: ["NextSong", "Thumbs Down", "Roll Advert", "Downgrade"],
    1: ["NextSong", "Thumbs Down", "Roll Advert", "Downgrade"],
}


def build(ctx) -> pd.DataFrame:
    out = pd.DataFrame(index=ctx.users)
    for days, pages in PAGES.items():
        p = ctx.pages(days)
        for page in pages:
            out[f"c{days}_{page_column(page)}"] = p[page]
        if days >= 3:
            out[f"sessions_{days}d"] = ctx.sessions(days)
        if days == 7:
            out["active_days_7d"] = ctx.active_days(7)
    return out
