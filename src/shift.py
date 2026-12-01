"""Drift checks and test churn-rate estimates. No test labels or leaderboard scores are used.

Callers must drop the logged-out pseudo-user first (src.data.is_real_user).

BBSE and EM both assume pure label shift: p(features | churn) is the same in source and target.
Always read them next to the placebo (train users at Nov 20) and the checks across thresholds and
activity bands. If those disagree, the assumption fails and the estimates can't be trusted.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.validation import best_threshold


def adversarial(a: pd.DataFrame, b: pd.DataFrame, cols, seed=0):
    """How well a classifier tells a from b (0.5 = not at all). One row per user, no user in both.

    Returns ({auc_mean, auc_std}, gain per feature).
    """
    import lightgbm as lgb
    X = pd.concat([a[cols], b[cols]], ignore_index=True)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int)
    aucs, gains = [], []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=60, colsample_bytree=0.7,
            subsample=0.8, subsample_freq=1, reg_lambda=5.0, random_state=seed, verbose=-1,
        ).fit(X.iloc[tr], y[tr])
        aucs.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
        gains.append(pd.Series(m.booster_.feature_importance("gain"), index=cols))
    gain = pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False)
    return {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs, ddof=1))}, gain


def bbse(y, p, target, threshold) -> float:
    """Invert the held-out confusion matrix. Not clipped, so impossible values stay visible.
    NaN if the classifier barely separates the classes."""
    y, flagged = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    tpr, fpr = flagged[y].mean(), flagged[~y].mean()
    if tpr - fpr < 0.1:
        return np.nan
    return float(((np.asarray(target) >= threshold).mean() - fpr) / (tpr - fpr))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def em_prior(y, p, target, max_iter=2000, tol=1e-7) -> float:
    """Saerens et al. (2002). Scores are first calibrated on the held-out rows (Platt scaling),
    because EM needs probabilities calibrated at the source churn rate."""
    cal = LogisticRegression(C=1e6).fit(_logit(p), y)
    post, source = cal.predict_proba(_logit(target))[:, 1], float(np.mean(y))
    prior = source
    for _ in range(max_iter):
        a, b = post * prior / source, (1 - post) * (1 - prior) / (1 - source)
        new = float(np.mean(a / (a + b)))
        if abs(new - prior) < tol:
            return new
        prior = new
    return prior


def estimate_churn(y, p, target, n_boot=200, seed=0) -> dict:
    """BBSE and EM estimates with 90% bootstrap intervals.

    `target` is (users, models): one column per fold model for test, a single column for the placebo.
    The bootstrap resamples users, and resamples held-out rows within each class. It doesn't cover
    model retraining or violations of label shift.
    """
    y, p, target = np.asarray(y).astype(int), np.asarray(p), np.asarray(target, dtype=float)
    target = target.reshape(len(target), -1)
    t = best_threshold(y, p)

    def both(yy, pp, tt):
        return bbse(yy, pp, tt.ravel(), t), em_prior(yy, pp, tt.ravel())

    point = both(y, p, target)
    rng, pos, neg, boots = np.random.default_rng(seed), np.flatnonzero(y == 1), np.flatnonzero(y == 0), []
    for _ in range(n_boot):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        boots.append(both(y[i], p[i], target[rng.integers(0, len(target), len(target))]))
    out = {"n_target": len(target), "n_pos": int(y.sum()), "source_rate": float(y.mean())}
    for j, name in enumerate(["bbse", "em"]):
        lo, hi = np.nanpercentile([b[j] for b in boots], [5, 95])
        out.update({name: point[j], f"{name}_lo": float(lo), f"{name}_hi": float(hi)})
    return out


def bbse_by_threshold(y, p, target, shares=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6)) -> pd.Series:
    """BBSE at thresholds flagging different shares of the source. Under pure label shift they agree."""
    target = np.asarray(target).ravel()
    return pd.Series({s: bbse(y, p, target, np.quantile(p, 1 - s)) for s in shares})
