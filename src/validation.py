"""Cross-validation schemes and metrics.

Primary: forward_cv, forward in time and user-disjoint, scored on the Nov-10 rows.
Secondary: stacked_cv, stacked StratifiedGroupKFold, scored on the Nov-10 rows.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src import config as C
from src.data import all_users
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


def plateau(y, p, tolerance=0.005) -> dict:
    """How wide the optimum is: flagged shares around the best threshold whose BalAcc stays within
    `tolerance` of the maximum. A narrow range means the threshold sits on a spike."""
    thresholds, score = balacc_curve(y, p)
    best, ok = int(np.argmax(score)), score >= score.max() - tolerance
    lo = hi = best
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(ok) - 1 and ok[hi + 1]:
        hi += 1
    p = np.asarray(p)
    return {"plateau_flagged_min": float((p >= thresholds[lo]).mean()),
            "plateau_flagged_max": float((p >= thresholds[hi]).mean())}


def user_folds(users, n_splits, seed) -> pd.Series:
    """userId -> fold (1..n_splits). Pass every train user, so that folds don't depend on the
    feature set or cutoffs and experiments with the same seed are compared on the same folds."""
    users = np.array(sorted(users))
    folds = pd.Series(0, index=users)
    cv = GroupKFold(n_splits, shuffle=True, random_state=seed)
    for k, (_, held) in enumerate(cv.split(users, groups=users), 1):
        folds.iloc[held] = k
    return folds


def forward_rows(train: pd.DataFrame):
    """Masks (can train, is evaluated). A snapshot can train only if its label window has closed
    by the Nov-10 cutoff, which rules out Nov 5 and Nov 10."""
    closed = train["cutoff"] + pd.Timedelta(days=C.HORIZON_DAYS) <= C.VALID_CUTOFF
    evaluated = train["cutoff"] == C.VALID_CUTOFF
    if not closed.any() or not evaluated.any():
        raise ValueError("the forward split needs the Nov-10 snapshot and at least one cutoff <= Oct 31")
    return closed.to_numpy(), evaluated.to_numpy()


def forward_cv(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, nov20: pd.DataFrame = None) -> dict:
    """Train on closed snapshots of the other folds' users, score the held-out users at Nov 10.

    All users are split, including those who churned before Nov 10. Every training positive is one of
    them, so always training on them would inflate the training churn rate and shift the threshold.

    `nov20` (train users at the Nov-20 cutoff, unlabeled) is scored by each user's held-out model. It is
    the placebo for the churn-rate estimates: same dates and history length as test, ordinary users.
    """
    cols, y = feature_columns(train), train["target"].to_numpy()
    X, w, groups = train[cols], train["weight"].to_numpy(), train["userId"].to_numpy()
    fold = train["userId"].map(user_folds(all_users("train"), cfg["n_splits"], cfg["seed"])).to_numpy()
    closed, evaluated = forward_rows(train)
    if nov20 is not None:
        nov20_fold = nov20["userId"].map(user_folds(all_users("train"), cfg["n_splits"], cfg["seed"])).to_numpy()
        nov20_pred = np.full(len(nov20), np.nan)
    pred, test_pred = np.full(len(train), np.nan), test[["userId"]].copy()
    gains, iters, prior_bacc = [], [], []
    for k in range(1, cfg["n_splits"] + 1):
        tr, va = np.flatnonzero(closed & (fold != k)), np.flatnonzero(evaluated & (fold == k))
        fitted = fit_model(
            cfg["model"], X.iloc[tr], y[tr], w[tr], groups[tr], cfg["seed"] + k, cfg.get("params") or {},
        )
        pred[va] = fitted.predict(X.iloc[va])
        test_pred[f"fold_{k}"] = fitted.predict(test[cols])
        if nov20 is not None:
            held = nov20_fold == k
            nov20_pred[held] = fitted.predict(nov20.loc[held, cols])
        # no fitted threshold: for calibrated scores, the training base rate is BalAcc-optimal
        prior_bacc.append(balacc(y[va], pred[va] >= np.average(y[tr], weights=w[tr])))
        iters.append(fitted.best_iteration)
        if fitted.importance is not None:
            gains.append(fitted.importance)
    ye, pe = y[evaluated], pred[evaluated]
    return {
        "metrics": {
            **score_folds(ye, pe, fold[evaluated]), **plateau(ye, pe),
            "balacc_prior_mean": np.mean(prior_bacc), "balacc_prior_std": np.std(prior_bacc, ddof=1),
            "best_iterations": iters,
        },
        "oof": train.loc[evaluated, ["userId", "cutoff", "target"]].assign(fold=fold[evaluated], pred=pe),
        # one column per fold model: the OOF rows of fold k and test column fold_k share a model
        "test": test_pred.assign(pred=test_pred.filter(like="fold_").mean(axis=1)),
        "nov20": None if nov20 is None else nov20[["userId"]].assign(fold=nov20_fold, pred=nov20_pred),
        "importance": pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False) if gains else None,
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
