"""Does the training-churn-rate threshold carry over to a refit on later snapshots?

    python scripts/threshold_study.py --config configs/v3_lgbm.yaml --tag s2_v3_lgbm

Replays deployment one step earlier. An old model (trained on Oct 21) is scored on held-out users at
Oct 31, and its tuned threshold is kept. The new model (Oct 21/26/31, scored at Nov 10, read from the
experiment) is then thresholded with either:
- transferred: the old model's threshold, tuned on the other folds' users;
- prior: the new model's own training churn rate.
`nested` (tuned at Nov 10 on the other folds) is a reference only: test has no labels to tune on.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config as C
from src.compare import paired
from src.config import load_config
from src.matrix import load_dataset
from src.validation import balacc, best_threshold, repeated_forward_cv, summarize

OLD_CUTOFF = pd.Timestamp("2018-10-31")


def main(cfg, tag):
    path = C.EXPERIMENTS / tag / "threshold_study.json"
    if path.exists():
        raise FileExistsError(path)
    train, test = load_dataset(cfg)
    old = repeated_forward_cv(train, test, cfg, valid_cutoff=OLD_CUTOFF)
    new, rows = pd.read_parquet(C.EXPERIMENTS / tag / "oof_forward.parquet"), []
    for (seed, fold), held in new.groupby(["split_seed", "fold"]):
        ref = old["oof"][(old["oof"]["split_seed"] == seed) & (old["oof"]["fold"] != fold)]
        flagged = held["pred"] >= best_threshold(ref["target"], ref["pred"])
        rows.append({"split_seed": seed, "fold": fold, "flagged_transferred": flagged.mean(),
                     "balacc_transferred": balacc(held["target"], flagged)})
    folds = pd.read_csv(C.EXPERIMENTS / tag / "folds_forward.csv").merge(
        pd.DataFrame(rows), on=["split_seed", "fold"], validate="one_to_one")
    res = {
        "scored_oct31": summarize(old["folds"]),
        "scored_nov10": summarize(folds),
        "nov10_prior_minus_transferred": paired(folds, folds, "balacc_prior", "balacc_transferred"),
        "nov10_prior_minus_nested": paired(folds, folds, "balacc_prior", "balacc_nested"),
        "oct31_prior_minus_nested": paired(old["folds"], old["folds"], "balacc_prior", "balacc_nested"),
    }
    path.write_text(json.dumps(res, indent=2, default=float))
    print(tag)
    for name, values in res.items():
        if name.startswith("scored"):
            values = {k: round(v, 4) for k, v in values.items() if not k.startswith("flagged") or k.endswith("mean")}
        print(f"  {name}: {json.dumps(values)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    main(load_config(args.config), args.tag)
