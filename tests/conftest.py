import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# keep pytest's temp folders inside the repo (the end-to-end tests' subprocesses inherit this)
TMP = Path(__file__).resolve().parents[1] / ".tmp"
TMP.mkdir(exist_ok=True)
os.environ["PYTEST_DEBUG_TEMPROOT"] = os.environ["TMPDIR"] = str(TMP)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C

PAGES = ["NextSong"] * 12 + [
    "Thumbs Up", "Thumbs Down", "Roll Advert", "Downgrade", "Help", "Home", "Settings", "Add Friend",
    "Submit Upgrade", "Submit Downgrade",
]


def make_events(first_id, n_users, churn_share, seed):
    rng, rows = np.random.default_rng(seed), []
    start = pd.Timestamp("2018-10-01")
    for i in range(n_users):
        uid, reg = str(first_id + i), start - pd.Timedelta(days=int(rng.integers(1, 90)))
        end = rng.uniform(12, 50) if rng.random() < churn_share else None
        days = np.sort(rng.uniform(0, end or 50, rng.integers(20, 60)))
        for j, d in enumerate(days):
            page = str(rng.choice(PAGES))
            rows.append((uid, start + pd.Timedelta(days=float(d)), page, j // 8))
        if end:
            rows.append((uid, start + pd.Timedelta(days=float(end), seconds=1), C.CHURN_PAGE, 99))
    df = pd.DataFrame(rows, columns=["userId", "time", "page", "sessionId"])
    df["time"] = df["time"].astype("datetime64[us]")
    song = df["page"] == "NextSong"
    df["length"] = np.where(song, rng.uniform(100, 300, len(df)), np.nan)
    df["artist"] = np.where(song, rng.choice(["a", "b", "c"], len(df)), None)
    df["status"] = rng.choice([200, 307, 404], len(df))
    df["level"] = rng.choice(["paid", "free"], len(df))
    num = df["userId"].astype(int)
    df["gender"] = np.where(num % 2 == 0, "M", "F")
    df["userAgent"] = np.where(num % 3 == 0, "Windows NT", "Macintosh")
    df["registration"] = (start - pd.to_timedelta(num % 60 + 1, unit="D")).astype("datetime64[us]")
    return df


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Synthetic raw data plus output paths redirected to a temp folder."""
    for name, sub in [("RAW", "raw"), ("PROCESSED", "processed"), ("EXPERIMENTS", "experiments")]:
        (tmp_path / sub).mkdir()
        monkeypatch.setattr(C, name, tmp_path / sub)
    monkeypatch.setattr(C, "SCOREBOARD", tmp_path / "results" / "scoreboard.csv")
    make_events(1000000, 260, 0.6, 0).to_parquet(C.RAW / "train.parquet")
    make_events(2000000, 40, 0.0, 1).to_parquet(C.RAW / "test.parquet")
    return tmp_path
