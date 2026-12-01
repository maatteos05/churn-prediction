"""Paired comparison of two experiments on the same forward folds (decision 8)."""
import pandas as pd

KEYS = ["split_seed", "fold"]


def paired(new: pd.DataFrame, base: pd.DataFrame, metric: str, base_metric: str = None) -> dict:
    """Per-fold `new - base`. `beats_noise`: the mean difference is larger than the std of the differences."""
    a, b = new.set_index(KEYS)[metric], base.set_index(KEYS)[base_metric or metric]
    if not a.index.is_unique or not b.index.is_unique or set(a.index) != set(b.index):
        raise ValueError("the experiments don't have the same split seeds and folds")
    d = a - b.reindex(a.index)
    return {"mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)), "folds_better": int((d > 0).sum()),
            "n_folds": len(d), "beats_noise": bool(d.mean() > d.std(ddof=1))}


def promoted(new: pd.DataFrame, base: pd.DataFrame, balacc_metric: str) -> bool:
    """Stage 2 rule, kept so that Stage 2 can be reproduced: beat the noise on both AUC and BalAcc."""
    return all(paired(new, base, m)["beats_noise"] for m in ("auc", balacc_metric))


# Decision 8. Margins and dates were fixed before any Stage 3 run.
SAFETY_AUC, SAFETY_BALACC = -0.001, -0.003


def two_date_check(new: dict, base: dict, rule: str) -> dict:
    """Apply decision 8. `new` and `base` are {"nov10": folds, "oct31": folds}.

    promote: Nov 10 needs an AUC gain above the std of the differences and a BalAcc gain > 0,
             and Oct 31 needs both mean gains > 0.
    safety:  at both dates, mean AUC change >= -0.001 and mean BalAcc change >= -0.003. Only for
             robustness changes named in advance.
    robust:  all four mean changes >= 0. User's rule, set after Stage 3, for robustness changes
             (bagging, more training data), never for new features.
    BalAcc always uses the training-churn-rate threshold.
    """
    if rule not in ("promote", "safety", "robust"):
        raise ValueError(rule)
    diffs = {d: {"auc": paired(new[d], base[d], "auc"), "balacc": paired(new[d], base[d], "balacc_prior")}
             for d in ("nov10", "oct31")}
    gain = lambda d, m: diffs[d][m]["mean_diff"]
    if rule == "promote":
        checks = {
            "nov10_auc_beats_noise": diffs["nov10"]["auc"]["beats_noise"],
            "nov10_balacc_gain": gain("nov10", "balacc") > 0,
            "oct31_auc_gain": gain("oct31", "auc") > 0,
            "oct31_balacc_gain": gain("oct31", "balacc") > 0,
        }
    elif rule == "robust":
        checks = {f"{d}_{m}_not_negative": gain(d, m) >= 0 for d in diffs for m in ("auc", "balacc")}
    else:
        checks = {f"{d}_{m}_safe": gain(d, m) >= limit for d in diffs
                  for m, limit in (("auc", SAFETY_AUC), ("balacc", SAFETY_BALACC))}
    return {"rule": rule, "passed": all(checks.values()), "checks": checks, "differences": diffs}
