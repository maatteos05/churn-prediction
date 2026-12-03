"""Plan changes and their timing.

The teammate's notes: paid users cancel heavily right after an upgrade (201 of 717 cancellations up to
Oct 21 happened the same day). The model had no "time since the last plan change" feature: plan_switches
only counts switches over the full history, and it was dropped from the final model.
Hours since an event are NaN when it never happened in the observed history.
"""
import numpy as np
import pandas as pd

PAGES = {"Submit Upgrade": "submit_upgrade", "Submit Downgrade": "submit_downgrade",
         "Upgrade": "upgrade_page", "Downgrade": "downgrade_page"}


def build(ctx) -> pd.DataFrame:
    ev = ctx.obs[["userId", "time", "page", "level"]].sort_values(["userId", "time"], kind="stable")
    out = pd.DataFrame(index=ctx.users)
    hours = lambda t: (ctx.cutoff - t).dt.total_seconds() / 3600
    for page, name in PAGES.items():
        last = ev.loc[ev["page"] == page].groupby("userId")["time"].max()
        out[f"hours_since_{name}"] = hours(last.reindex(out.index))
    level = ev["level"].astype(str)
    changed = level.ne(level.groupby(ev["userId"]).shift()) & ev["userId"].eq(ev["userId"].shift())
    last_change = ev.loc[changed].groupby("userId")["time"].max()
    out["hours_since_level_change"] = hours(last_change.reindex(out.index))
    out["level_changes_20d"] = changed[ev["time"] > ctx.cutoff - pd.Timedelta(days=20)].groupby(
        ev["userId"]).sum().reindex(out.index).fillna(0)
    w7 = ev.loc[ev["time"] > ctx.cutoff - pd.Timedelta(days=7)]
    out["paid_share_7d"] = (w7["level"].astype(str) == "paid").groupby(w7["userId"]).mean()
    out["upgraded_last_7d"] = (out["hours_since_submit_upgrade"] <= 168).astype(float)
    out["paid_and_recent_upgrade_hr"] = np.where(ctx.last_state["level"].astype(str).reindex(out.index) == "paid",
                                                 out["hours_since_submit_upgrade"], np.nan)
    return out
