"""Null-importance feature selection (Kaggle "Feature Selection with Null Importances").

    python scripts/null_importance.py --name s12_nullimp

Pool = every feature block. LightGBM is trained on the real labels (3 seeds) and on shuffled labels
(N_NULL runs). A feature is kept if its real gain beats the 75th percentile of its null gains.

Leakage guard: only the Oct 11 and Oct 16 snapshots are used. Their label windows close by Oct 26,
before every evaluated snapshot (Oct 31 and Nov 10), so the selection never sees evaluated labels.
Labels are shuffled within each snapshot. Writes results/null_importance_<name>.csv and
configs/<name>.yaml (the final model's setup + the selected pool, screen tier).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src import config as C
from src.config import resolve_blocks
from src.features import BLOCKS
from src.matrix import feature_columns, feature_matrices
from src.models import fit_lgbm

SELECTION_CUTOFFS = ["2018-10-11", "2018-10-16"]
N_REAL, N_NULL, ROUNDS, QUANTILE = 3, 40, 300, 0.75


def main(name):
    blocks = resolve_blocks("v3", add=[b for b in BLOCKS if b not in resolve_blocks("v3")])
    snaps = feature_matrices("train", SELECTION_CUTOFFS, blocks, "pool", labels=True)
    df = pd.concat([m.assign(cutoff=c) for c, m in snaps.items()], ignore_index=True)
    cols = [c for c in feature_columns(df) if c != "cutoff"]
    X = df[cols].copy()
    for col in C.CATEGORICALS:
        X[col] = X[col].astype("category")
    y = df["target"].to_numpy()
    base = yaml.safe_load((C.ROOT / "configs" / "s9_screen_ref.yaml").read_text())
    params = base["params"]
    real = pd.concat([fit_lgbm(X, y, np.ones(len(y)), s, params, rounds=ROUNDS).importance for s in range(N_REAL)],
                     axis=1).mean(axis=1)
    rng, nulls = np.random.default_rng(0), []
    for i in range(N_NULL):
        shuffled = df.groupby("cutoff")["target"].transform(lambda t: rng.permutation(t.to_numpy())).to_numpy()
        nulls.append(fit_lgbm(X, shuffled, np.ones(len(y)), 100 + i, params, rounds=ROUNDS).importance)
        print(f"null run {i + 1}/{N_NULL}", flush=True)
    null = pd.concat(nulls, axis=1)
    table = pd.DataFrame({"real_gain": real, "null_p75": null.quantile(QUANTILE, axis=1), "null_max": null.max(axis=1)})
    table["score"] = np.log((table["real_gain"] + 1e-10) / (table["null_p75"] + 1e-10))
    table["kept"] = table["real_gain"] > table["null_p75"]
    table = table.sort_values("score", ascending=False)
    table.to_csv(C.ROOT / "results" / f"null_importance_{name}.csv", index_label="feature")

    extra = [b for b in blocks if b not in resolve_blocks("v3")]  # pool = v3 (no block dropped) + every other block
    cfg = {**base, "name": name, "add_blocks": extra, "drop_blocks": [],
           "drop_features": sorted(table.index[~table["kept"]]),
           "notes": (f"Null-importance selection from every block ({len(cols)} features), kept "
                     f"{int(table['kept'].sum())}: real gain > p75 of {N_NULL} shuffled-label runs, on the Oct 11/16 "
                     "snapshots only. Screen, fixed before the run: goes to the full tier if the Nov-10 AUC change "
                     "vs s9_screen_ref is > 0 and at least 3 of the 4 mean changes are > 0.")}
    (C.ROOT / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"kept {int(table['kept'].sum())} of {len(cols)} features -> configs/{name}.yaml")
    print(table.head(25).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    main(ap.parse_args().name)
