"""Blending. Equal-weight rank average only: searched weights overfit ~660 positives (decision 4)."""
import numpy as np
from scipy.stats import rankdata


def rank_average(preds) -> np.ndarray:
    """Mean of each model's within-sample percentile ranks.

    Ranks depend on the sample, so a score threshold chosen on blended OOF ranks does NOT carry
    over to blended test ranks. See decision 3 before using this for raw-threshold submissions.
    """
    return np.mean([rankdata(p) / len(p) for p in preds], axis=0)
