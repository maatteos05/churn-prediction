"""Paths, competition constants, and config loading."""
import os
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
EXPERIMENTS = ROOT / "experiments"
SUBMISSIONS = ROOT / "submissions"
# Cluster jobs run side by side, so each writes its own one-row file (CHURN_SCOREBOARD) instead of
# rewriting the shared scoreboard; scripts/cluster.py merges them into results/scoreboard.csv.
SCOREBOARD = Path(os.environ.get("CHURN_SCOREBOARD") or ROOT / "results" / "scoreboard.csv")
FEATURE_SETS = ROOT / "configs" / "feature_sets.yaml"

CHURN_PAGE = "Cancellation Confirmation"
HORIZON_DAYS = 10
TEST_CUTOFF = pd.Timestamp("2018-11-20")
VALID_CUTOFF = pd.Timestamp("2018-11-10")
SECOND_CUTOFF = pd.Timestamp("2018-10-31")  # second forward date (decision 8): its churners differ from Nov 10's
# Logged-out traffic pooled under one id (test only, 15% of test rows). Never train on it or include it
# in drift or churn-rate statistics. Its submission row is required and is always 0.
LOGGED_OUT_USER = "1261737"
CATEGORICALS = ["last_level", "gender", "device_os", "last_page"]  # never `state`

KEY_PAGES = [
    "NextSong", "Thumbs Up", "Thumbs Down", "Roll Advert",
    "Downgrade", "Submit Downgrade", "Upgrade", "Submit Upgrade",
    "Add to Playlist", "Add Friend", "Help", "Settings", "Error", "Cancel",
]

REQUIRED_KEYS = {"name", "feature_set", "cutoffs", "model", "seed", "split_seeds", "n_splits"}
OPTIONAL_KEYS = {"add_blocks", "drop_blocks", "params", "history_cap_days", "n_bags", "stayers", "notes", "drop_features", "user_balance", "rank_features", "min_sessions_20d", "inactive_weight"}
STAYERS = ("all", "active")  # active: train only on churners + stayers with an event in their label window


def load_config(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    missing, unknown = REQUIRED_KEYS - set(cfg), set(cfg) - REQUIRED_KEYS - OPTIONAL_KEYS
    if missing or unknown:
        raise ValueError(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    if cfg.get("stayers", "all") not in STAYERS:
        raise ValueError(f"{path}: stayers must be one of {STAYERS}")
    cap = cfg.get("history_cap_days")
    if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 1):
        raise ValueError(f"{path}: history_cap_days must be a positive integer (days)")
    # {"2018-11-10": 1.0} -> cutoff: sample weight
    cfg["cutoffs"] = {str(pd.Timestamp(k).date()): float(v) for k, v in cfg["cutoffs"].items()}
    cfg["blocks"] = resolve_blocks(cfg["feature_set"], cfg.get("add_blocks"), cfg.get("drop_blocks"))
    return cfg


def resolve_blocks(feature_set, add=None, drop=None) -> list:
    """Named feature set, plus/minus blocks. Wrong block names raise, so ablations can't silently no-op."""
    blocks = list(yaml.safe_load(FEATURE_SETS.read_text())[feature_set])
    for b in drop or []:
        if b not in blocks:
            raise ValueError(f"cannot drop '{b}': not in feature set '{feature_set}'")
        blocks.remove(b)
    for b in add or []:
        if b in blocks:
            raise ValueError(f"cannot add '{b}': already in feature set '{feature_set}'")
        blocks.append(b)
    return blocks
