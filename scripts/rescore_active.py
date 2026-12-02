"""Score an experiment's saved forward predictions on churners + active stayers only (s7).

    python scripts/rescore_active.py --tag s4_lean_bag5_more_cutoffs

A stayer is active if they have any event in (cutoff, cutoff + 10 days], the label window. Writes
experiments/<tag>/folds_forward_active.csv and folds_forward_oct31_active.csv, and refuses to
overwrite them. Each fold keeps its own training-churn-rate threshold.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src.data import active_in_window, load_events
from src.validation import subset_fold_scores

FILES = {"oof_forward.parquet": "folds_forward_active.csv", "oof_forward_oct31.parquet": "folds_forward_oct31_active.csv"}


def active_rows(oof: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    flags = pd.concat([active_in_window(events, ids.astype("int64").unique(), cutoff).rename(cutoff)
                       for cutoff, ids in oof.groupby("cutoff")["userId"]], axis=1)
    active = [flags.at[int(u), c] for u, c in zip(oof["userId"], oof["cutoff"])]
    return (oof["target"] == 1) | pd.Series(active, index=oof.index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    out = C.EXPERIMENTS / ap.parse_args().tag
    events = load_events("train", ["userId", "time"])
    for source, target in FILES.items():
        oof = pd.read_parquet(out / source)
        rows = active_rows(oof, events)
        folds = subset_fold_scores(oof, rows)
        with (out / target).open("x") as f:
            folds.to_csv(f, index=False)
        print(f"{target}: kept {rows.mean():.3f} of rows | AUC {folds['auc'].mean():.4f} | "
              f"BalAcc {folds['balacc_prior'].mean():.4f} | flagged {folds['flagged_prior'].mean():.3f}")
