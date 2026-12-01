"""Drift checks and test churn-rate estimates, from one run's forward-split predictions.

    python scripts/stage1_diagnostics.py --config configs/v3_lgbm.yaml --pred-dir experiments/<tag>

Reads oof_forward, test_forward and nov20_forward.parquet. Writes diagnostics.json and
drift_gain_*.csv to the same folder. Uses no test labels or leaderboard scores.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src import config as C
from src.config import load_config
from src.data import all_users, is_real_user
from src.matrix import feature_columns, load_dataset, load_train_at_test_cutoff
from src.shift import adversarial, bbse_by_threshold, estimate_churn
from src.validation import user_folds

BAND_FEATURES = ["events_20d", "active_days_20d"]


def main(cfg, folder):
    train, test = load_dataset(cfg)
    nov20 = load_train_at_test_cutoff(cfg, like=train)
    test = test[is_real_user(test["userId"])].reset_index(drop=True)
    nov10 = train[train["cutoff"] == C.VALID_CUTOFF].reset_index(drop=True)
    cols, report = feature_columns(train), {}

    print("== Drift (adversarial AUC, 0.5 = none) ==")
    half = user_folds(all_users("train"), 2, cfg["seed"])
    pairs = {
        "a_nov10_train_vs_test": (nov10, test),
        "b_nov20_train_vs_test": (nov20, test),
        "c_nov10_vs_nov20_train_other_users": (nov10[nov10["userId"].map(half) == 1],
                                               nov20[nov20["userId"].map(half) == 2]),
    }
    for name, (a, b) in pairs.items():
        res, gain = adversarial(a, b, cols, cfg["seed"])
        report[name] = res
        gain.rename("gain").to_csv(folder / f"drift_gain_{name}.csv", index_label="feature")
        share = (gain / gain.sum()).head(8).round(3)
        print(f"{name}: {res['auc_mean']:.3f} ± {res['auc_std']:.3f} | gain share {share.to_dict()}", flush=True)

    # one split seed, so that each held-out user appears once and its models match the test columns
    seed = cfg["split_seeds"][0]
    read = lambda name: pd.read_parquet(folder / f"{name}_forward.parquet")
    oof = read("oof").query("split_seed == @seed").set_index("userId")
    test_pred = read("test").set_index("userId").filter(like=f"seed{seed}_fold_")
    placebo = read("nov20").query("split_seed == @seed").set_index("userId")[["pred"]]
    targets = {"test": (test, test_pred), "placebo": (nov20, placebo)}

    print("\n== Churn-rate estimates (90% bootstrap interval) ==")
    for name, (frame, pred) in targets.items():
        tp = pred.loc[frame["userId"]].to_numpy()
        res = estimate_churn(oof["target"], oof["pred"], tp, seed=cfg["seed"])
        by_t = bbse_by_threshold(oof["target"], oof["pred"], tp)
        report[f"churn_{name}"] = {**res, "bbse_by_flagged_share": {str(k): v for k, v in by_t.items()}}
        print(f"{name}: BBSE {res['bbse']:.3f} [{res['bbse_lo']:.3f}, {res['bbse_hi']:.3f}] | "
              f"EM {res['em']:.3f} [{res['em_lo']:.3f}, {res['em_hi']:.3f}] | "
              f"BBSE by share of Nov-10 flagged {by_t.round(3).to_dict()}", flush=True)

    print("\n== Within activity bands (Nov-10 quartiles) ==")
    for feat in BAND_FEATURES:
        edges = np.unique(nov10[feat].quantile([0.25, 0.5, 0.75]))
        band = lambda f: np.searchsorted(edges, f[feat].to_numpy(), side="left")
        src_band, rows = pd.Series(band(nov10), index=nov10["userId"]).loc[oof.index].to_numpy(), []
        for b in range(len(edges) + 1):
            s = oof[src_band == b]
            row = {"band": b, "nov10_rate": s["target"].mean(), "nov10_pos": int(s["target"].sum())}
            for name, (frame, pred) in targets.items():
                members = frame.loc[band(frame) == b, "userId"]
                res = estimate_churn(s["target"], s["pred"], pred.loc[members].to_numpy(), 100, cfg["seed"])
                row.update({f"{name}_share": len(members) / len(frame), f"{name}_bbse": res["bbse"],
                            f"{name}_em": res["em"], f"{name}_em_lo": res["em_lo"], f"{name}_em_hi": res["em_hi"]})
            rows.append(row)
        table = pd.DataFrame(rows)
        report[f"bands_{feat}"] = {"edges": edges.tolist(), "rows": rows}
        print(f"\n{feat}, quartile edges {edges.tolist()}\n{table.round(3).to_string(index=False)}", flush=True)

    (folder / "diagnostics.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--pred-dir", required=True, type=Path)
    args = ap.parse_args()
    main(load_config(args.config), args.pred_dir)
