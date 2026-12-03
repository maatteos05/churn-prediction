"""Equal-weight blend of recorded experiments. No training, so no model library is loaded.

    python scripts/blend_experiment.py --members tag1 tag2 ... --tag s2_blend

Compares the two blending methods on the forward split, compares the averaged probabilities with the
best single model, and records the blend as an experiment. The recorded blend always uses averaged
probabilities thresholded at the training churn rate. If the percentile blend beats that, nothing is
recorded: its test scores need a separate, comparable set of models (decision 4).
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import yaml

from src import config as C
from src.blending import percentile_blend_folds, probability_blend_folds
from src.compare import paired, promoted
from src.data import is_real_user
from src.experiment import append_row, git_state
from src.validation import pooled_scores, summarize

KEYS = ["split_seed", "fold", "userId", "target"]


def load_oof(members, name="oof_forward.parquet") -> pd.DataFrame:
    """OOF scores side by side, after checking that members share rows, folds and training churn rates."""
    wide = None
    for m in members:
        f = pd.read_parquet(C.EXPERIMENTS / m / name)[KEYS + ["train_rate", "pred"]]
        f = f.rename(columns={"pred": m})
        if wide is None:
            wide = f
            continue
        n = len(wide)
        wide = wide.merge(f.rename(columns={"train_rate": "rate"}), on=KEYS, validate="one_to_one")
        if len(wide) != n or len(f) != n:
            raise ValueError(f"{m} was not scored on the same users and folds")
        if not np.allclose(wide["train_rate"], wide.pop("rate")):
            raise ValueError(f"{m} was trained at a different churn rate")
    return wide


def final_blend(members):
    """Averaged test probabilities of the final refits, and their shared training churn rate."""
    preds, rates = [], []
    for m in members:
        preds.append(pd.read_parquet(C.EXPERIMENTS / m / "test_final.parquet").set_index("userId")["pred"])
        rates.append(json.loads((C.EXPERIMENTS / m / "metrics.json").read_text())["final"]["train_rate"])
    if not np.allclose(rates, rates[0]):
        raise ValueError("the final models were trained at different churn rates")
    if any(set(p.index) != set(preds[0].index) for p in preds):
        raise ValueError("the final models scored different test users")
    return pd.concat([p.reindex(preds[0].index) for p in preds], axis=1).mean(axis=1), rates[0]


def main(members, tag):
    out = C.EXPERIMENTS / tag
    if out.exists():
        raise FileExistsError(out)
    oof = load_oof(members)
    seeds = list(oof.groupby("split_seed"))
    per_seed = lambda f: pd.concat([f(g, members).assign(split_seed=s) for s, g in seeds], ignore_index=True)
    prob, pct = per_seed(probability_blend_folds), per_seed(percentile_blend_folds)
    single = {m: pd.read_csv(C.EXPERIMENTS / m / "folds_forward.csv") for m in members}

    corr = {k: sum(g[members].corr(k) for _, g in seeds) / len(seeds) for k in ("spearman", "pearson")}
    for kind, table in corr.items():
        print(f"\nOOF correlation ({kind}, mean over split seeds)\n{table.round(3).to_string()}")
    scores = {"percentile blend": summarize(pct), "probability blend": summarize(prob)}
    scores.update({m: summarize(f) for m, f in single.items()})
    print("\n" + pd.DataFrame(scores).T.round(4).to_string())

    method = {"balacc": paired(pct, prob, "balacc_nested", "balacc_prior"), "auc": paired(pct, prob, "auc")}
    print("\npercentile blend (nested) minus probability blend (training churn rate):", json.dumps(method))
    if method["balacc"]["beats_noise"]:
        sys.exit("The percentile blend wins, so it needs its own test predictions. Nothing was recorded.")
    print("-> the simpler method matches: averaged probabilities + training churn rate")

    best = max(members, key=lambda m: single[m]["balacc_prior"].mean())
    versus = {m: {"balacc": paired(prob, f, "balacc_prior"), "auc": paired(prob, f, "auc")}
              for m, f in single.items()}
    wins = promoted(prob, single[best], "balacc_prior")
    for m, v in versus.items():
        print(f"blend minus {m}: {json.dumps(v)}")
    print(f"best single model by BalAcc at the training churn rate: {best} | blend promoted over it: {wins}")
    rules = {m: paired(f, f, "balacc_prior", "balacc_nested") for m, f in {**single, "blend": prob}.items()}
    print("\ntraining-churn-rate threshold minus nested threshold (BalAcc):")
    for m, v in rules.items():
        print(f"  {m}: {json.dumps(v)}")

    final, rate = final_blend(members)
    pooled = [pooled_scores(g["target"], g[members].mean(axis=1)) for _, g in seeds]
    metrics = {
        "forward": {**summarize(prob), **{k: float(np.mean([p[k] for p in pooled])) for k in pooled[0]}},
        "forward_percentile": summarize(pct),
        "final": {"train_rate": rate, "test_flagged_prior": float((final >= rate)[is_real_user(final.index)].mean())},
        "comparisons": {"percentile_minus_probability": method, "best_single": best, "blend_minus_single": versus,
                        "blend_promoted": wins, "prior_minus_nested_threshold": rules},
        "oof_correlation": {k: v.round(4).to_dict() for k, v in corr.items()},
    }
    # second forward date (Oct 31), so blends face the same four-score rules as single models
    if all((C.EXPERIMENTS / m / "oof_forward_oct31.parquet").exists() for m in members):
        oof31 = load_oof(members, "oof_forward_oct31.parquet")
        prob31 = pd.concat([probability_blend_folds(g, members).assign(split_seed=s)
                            for s, g in oof31.groupby("split_seed")], ignore_index=True)
        metrics["forward_oct31"] = summarize(prob31)
    else:
        prob31 = None
    out.mkdir(parents=True)
    commit = git_state()
    (out / "config.yaml").write_text(yaml.safe_dump(
        {"name": tag, "members": members, "weights": "equal", "git_commit": commit}, sort_keys=False))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    prob.to_csv(out / "folds_forward.csv", index=False)
    if prob31 is not None:
        prob31.to_csv(out / "folds_forward_oct31.csv", index=False)
    pct.to_csv(out / "folds_forward_percentile.csv", index=False)
    oof.assign(pred=oof[members].mean(axis=1)).to_parquet(out / "oof_forward.parquet")
    final.rename("pred").rename_axis("userId").reset_index().to_parquet(out / "test_final.parquet")
    (out / "notes.md").write_text(
        f"# {tag}\n\nEqual-weight average of the probabilities of {', '.join(members)}.\n"
        "The percentile blend's fold scores are in folds_forward_percentile.csv.\n")
    row = {"tag": tag, "created": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
           "model": "blend(" + "+".join(members) + ")", "split_seeds": "+".join(str(s) for s, _ in seeds)}
    for name in ("forward", "final"):
        row.update({f"{name}_{k}": v for k, v in metrics[name].items()})
    append_row(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    main(args.members, args.tag)
