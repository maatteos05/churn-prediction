"""Recompute the constants in src/features/exposure_risk.py, and check that the stored ones match.

    python scripts/estimate_exposure_rates.py

Uses only train events up to Oct 11, 00:00. Exits with an error if a stored constant differs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data import load_events
from src.features import exposure_risk as E

if __name__ == "__main__":
    new = E.estimate_constants(load_events("train", ["userId", "time", "page", "level"]))
    print("RATES = {")
    for key, rate in new["RATES"].items():
        print(f"    {key!r}: {rate:.8f},")
    print("}")
    print(f"THUMBS_DOWN_SHARE = {new['THUMBS_DOWN_SHARE']:.8f}")
    print(f"THUMBS_UP_PER_SONG = {new['THUMBS_UP_PER_SONG']:.8f}")
    stored = pd.Series({**E.RATES, "down": E.THUMBS_DOWN_SHARE, "up": E.THUMBS_UP_PER_SONG}, dtype=float)
    fresh = pd.Series({**new["RATES"], "down": new["THUMBS_DOWN_SHARE"], "up": new["THUMBS_UP_PER_SONG"]})
    if set(stored.index) != set(fresh.index) or (stored.reindex(fresh.index) - fresh).abs().max() > 1e-7:
        sys.exit("The stored constants differ from these values")
    print("The stored constants match")
