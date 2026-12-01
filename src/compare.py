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
    """Decision 8: the change must beat the noise on both AUC and BalAcc."""
    return all(paired(new, base, m)["beats_noise"] for m in ("auc", balacc_metric))
