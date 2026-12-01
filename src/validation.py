"""Cross-validation schemes and metrics.

Secondary scheme (here): stacked StratifiedGroupKFold, scored on the Nov-10 rows.
The primary forward-in-time scheme is added in Stage 1.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src import config as C
from src.matrix import feature_columns
from src.models import fit_model


def balacc_curve(y, p):
    """BalAcc of `p >= t` at every distinct score t (ties handled together)."""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p, kind="stable")
    y, p = y[order], p[order]
    last = np.r_[p[1:] != p[:-1], True]
    tpr = np.cumsum(y)[last] / y.sum()
    fpr = np.cumsum(1 - y)[last] / (1 - y).sum()
    return p[last], (tpr + 1 - fpr) / 2


def best_threshold(y, p) -> float:
    thresholds, score = balacc_curve(y, p)
    return float(thresholds[np.argmax(score)])


def balacc(y, flagged) -> float:
    y, flagged = np.asarray(y).astype(bool), np.asarray(flagged).astype(bool)
    return float((flagged[y].mean() + (~flagged[~y]).mean()) / 2)


def score_folds(y, p, fold) -> dict:
    """Per-fold mean and std. Each fold's threshold is chosen on the other folds only (nested)."""
    y, p, fold = np.asarray(y), np.asarray(p), np.asarray(fold)
    aucs, baccs, flagged = [], [], []
    for k in np.unique(fold):
        held = fold == k
        t = best_threshold(y[~held], p[~held])
        aucs.append(roc_auc_score(y[held], p[held]))
        baccs.append(balacc(y[held], p[held] >= t))
        flagged.append((p[held] >= t).mean())
    return {
        "auc_mean": np.mean(aucs), "auc_std": np.std(aucs, ddof=1), "auc_pooled": roc_auc_score(y, p),
        "ap_pooled": average_precision_score(y, p),
        "balacc_nested_mean": np.mean(baccs), "balacc_nested_std": np.std(baccs, ddof=1),
        "flagged_mean": np.mean(flagged), "threshold_pooled": best_threshold(y, p),
        "n": int(len(y)), "n_pos": int(y.sum()),
    }


def stacked_cv(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> dict:
    cols, y = feature_columns(train), train["target"].to_numpy()
    X, w, groups = train[cols], train["weight"].to_numpy(), train["userId"].to_numpy()
    cv = StratifiedGroupKFold(cfg["n_splits"], shuffle=True, random_state=cfg["seed"])
    oof, fold_id = np.full(len(train), np.nan), np.full(len(train), -1)
    test_pred, gains, iters = np.zeros(len(test)), [], []
    for k, (tr, va) in enumerate(cv.split(X, y, groups), 1):
        fitted = fit_model(
            cfg["model"], X.iloc[tr], y[tr], w[tr], groups[tr], cfg["seed"] + k, cfg.get("params") or {},
            valid=(X.iloc[va], y[va]),
        )
        oof[va], fold_id[va] = fitted.predict(X.iloc[va]), k
        test_pred += fitted.predict(test[cols]) / cfg["n_splits"]
        iters.append(fitted.best_iteration)
        if fitted.importance is not None:
            gains.append(fitted.importance)
    nov10 = (train["cutoff"] == C.VALID_CUTOFF).to_numpy()
    return {
        "metrics": {**score_folds(y[nov10], oof[nov10], fold_id[nov10]), "best_iterations": iters},
        "oof": train[["userId", "cutoff", "target"]].assign(fold=fold_id, pred=oof),
        "test": test[["userId"]].assign(pred=test_pred),
        "importance": pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False) if gains else None,
    }
