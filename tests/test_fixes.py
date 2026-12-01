"""One regression test per migration fix."""
import numpy as np
import pandas as pd

from src import config as C
from src.data import load_events
from src.features import build_features


def test_tied_last_page_follows_file_order(project):
    """Events sharing a user's last timestamp: the last one in the file is the last page."""
    ev = load_events("train")
    cutoff = pd.Timestamp("2018-11-05")
    obs = ev[ev["time"] <= cutoff]
    tied = obs.loc[obs.groupby("userId")["time"].idxmax()]
    extra = pd.concat([tied.assign(page=p) for p in ["Help", "Settings", "Home"]])
    ev = pd.concat([ev.astype({"page": object}), extra.astype({"page": object})], ignore_index=True)
    last = build_features(ev, cutoff, ["profile"])["last_page"]
    assert (last == "Home").all()
