"""Shared, leakage-safe view of the events for one cutoff.

This is the ONLY place where events are filtered by time. Blocks receive a context and
must never touch raw events or another block's output, so each can be ablated alone.
"""
from functools import cached_property

import numpy as np
import pandas as pd

from src import config as C


class Context:
    def __init__(self, events: pd.DataFrame, cutoff):
        self.cutoff = pd.Timestamp(cutoff)
        obs = events.loc[events["time"] <= self.cutoff]
        churned = obs.loc[obs["page"] == C.CHURN_PAGE, "userId"].unique()
        if len(churned):
            obs = obs.loc[~obs["userId"].isin(churned)]
        self.obs = obs
        self._windows = {}
        self._pages = {}

    @cached_property
    def base(self) -> pd.DataFrame:
        base = self.obs.groupby("userId").agg(
            gender=("gender", "first"), registration=("registration", "first"),
            userAgent=("userAgent", "first"), first_seen=("time", "min"), last_seen=("time", "max"),
            events=("page", "size"), sessions=("sessionId", "nunique"), listen_sec=("length", "sum"),
        )
        base["active_days"] = self.obs["time"].dt.floor("D").groupby(self.obs["userId"]).nunique()
        return base

    @property
    def users(self) -> pd.Index:
        return self.base.index

    @cached_property
    def last_state(self) -> pd.DataFrame:
        return (
            self.obs[["userId", "time", "level", "page"]]
            .sort_values("time", kind="stable")  # ties keep file order, which is chronological per user
            .drop_duplicates("userId", keep="last")
            .set_index("userId")
        )

    def days_since(self, times: pd.Series) -> pd.Series:
        return (self.cutoff - times).dt.total_seconds() / 86400

    @cached_property
    def observed_days(self) -> pd.Series:
        return np.maximum(self.days_since(self.base["first_seen"]), 1.0)

    def window(self, days) -> pd.DataFrame:
        """Events in (cutoff - days, cutoff]; days=None means all history."""
        if days is None:
            return self.obs
        if days not in self._windows:
            self._windows[days] = self.obs.loc[self.obs["time"] > self.cutoff - pd.Timedelta(days=days)]
        return self._windows[days]

    def pages(self, days=None) -> pd.DataFrame:
        """Key-page counts per user (0 when absent), one row per eligible user."""
        if days not in self._pages:
            w = self.window(days)
            counts = w.groupby(["userId", "page"], observed=True).size().unstack(fill_value=0)
            counts.columns = counts.columns.astype(str)
            self._pages[days] = (
                counts.reindex(columns=C.KEY_PAGES, fill_value=0).reindex(self.users, fill_value=0)
            )
        return self._pages[days]

    def sessions(self, days) -> pd.Series:
        return self.window(days).groupby("userId")["sessionId"].nunique().reindex(self.users, fill_value=0)

    def active_days(self, days) -> pd.Series:
        w = self.window(days)
        return w["time"].dt.floor("D").groupby(w["userId"]).nunique().reindex(self.users, fill_value=0)


def page_column(page: str) -> str:
    return page.lower().replace(" ", "_")
