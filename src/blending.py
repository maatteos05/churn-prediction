"""Equal-weight blending in OOF-percentile space.

Each model's scores are replaced by their percentile within that model's OOF scores (the empirical
CDF), then averaged. OOF and test scores go through the same fixed mapping, so a threshold chosen on
the OOF blend applies directly to the test blend. Test scores are never ranked among themselves: at a
different churn rate their internal ranks shift, and that would force the share flagged.

Weights are equal: searched weights overfit ~660 positives (decision 4).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.validation import balacc, best_threshold, fold_scores


def oof_percentile(scores, oof) -> np.ndarray:
    """Share of OOF scores <= each score. Non-decreasing, and it only depends on `oof`."""
    scores, oof = np.asarray(scores, dtype=float), np.asarray(oof, dtype=float)
    if np.isnan(scores).any() or np.isnan(oof).any() or len(oof) == 0:
        raise ValueError("scores must not be empty or contain NaN")
    return np.searchsorted(np.sort(oof), scores, side="right") / len(oof)


def blend(oof: dict, test: dict):
    """Blend {model: scores indexed by userId}. Returns (OOF blend, test blend).

    OOF scores must be one per user (Nov-10 rows only). Models are aligned on userId.
    """
    if not oof or set(oof) != set(test):
        raise ValueError("OOF and test need the same models")
    out = []
    for split in (oof, test):
        users = next(iter(split.values())).index
        for name, s in split.items():
            if not s.index.is_unique or len(s) != len(users) or set(s.index) != set(users):
                raise ValueError(f"{name}: users are duplicated or differ between models")
        mapped = [oof_percentile(s.reindex(users), oof[name]) for name, s in split.items()]
        out.append(pd.Series(np.mean(mapped, axis=0), index=users))
    return tuple(out)


def percentile_blend_folds(oof: pd.DataFrame, models: list) -> pd.DataFrame:
    """Forward-fold scores of the percentile blend, for one split seed. Scored as it would be used on
    test: the percentile mapping and the threshold both come from the other folds only."""
    rows = []
    for k in sorted(oof["fold"].unique()):
        ref, held = oof[oof["fold"] != k], oof[oof["fold"] == k]
        ref_blend, held_blend = (
            np.mean([oof_percentile(part[m], ref[m]) for m in models], axis=0) for part in (ref, held))
        flagged = held_blend >= best_threshold(ref["target"], ref_blend)
        rows.append({"fold": int(k), "auc": roc_auc_score(held["target"], held_blend),
                     "balacc_nested": balacc(held["target"], flagged), "flagged_nested": flagged.mean()})
    return pd.DataFrame(rows)


def probability_blend_folds(oof: pd.DataFrame, models: list) -> pd.DataFrame:
    """Forward-fold scores of the averaged probabilities, for one split seed. `prior` thresholds them
    at the churn rate of the rows that trained the fold's models."""
    return fold_scores(oof["target"], oof[models].mean(axis=1), oof["fold"], oof["train_rate"])
