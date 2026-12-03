"""Cross-validation schemes and metrics.

Primary: forward_cv, forward in time and user-disjoint, scored on the Nov-10 rows.
Secondary: stacked_cv, stacked StratifiedGroupKFold, scored on the Nov-10 rows.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src import config as C
from src.data import all_users, is_real_user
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


def fold_scores(y, p, fold, train_rate=None) -> pd.DataFrame:
    """One row per fold.

    nested: threshold chosen on the other folds. prior: threshold = churn rate of the rows that
    trained the fold's model (`train_rate`), so it uses no validation labels.
    """
    y, p, fold, rows = np.asarray(y), np.asarray(p), np.asarray(fold), []
    for k in np.unique(fold):
        held = fold == k
        flagged = p[held] >= best_threshold(y[~held], p[~held])
        row = {"fold": int(k), "auc": roc_auc_score(y[held], p[held]),
               "balacc_nested": balacc(y[held], flagged), "flagged_nested": flagged.mean()}
        if train_rate is not None:
            flagged = p[held] >= np.asarray(train_rate)[held]
            row.update(balacc_prior=balacc(y[held], flagged), flagged_prior=flagged.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(folds: pd.DataFrame) -> dict:
    """Mean and std over folds (and split seeds, if there are several)."""
    out = {}
    for col in folds.columns.difference(["fold", "split_seed"], sort=False):
        out[f"{col}_mean"], out[f"{col}_std"] = float(folds[col].mean()), float(folds[col].std(ddof=1))
    return out


def pooled_scores(y, p) -> dict:
    """In-sample summaries. `threshold_pooled` and the plateau are descriptive, not validated."""
    return {"auc_pooled": roc_auc_score(y, p), "ap_pooled": average_precision_score(y, p),
            "threshold_pooled": best_threshold(y, p), **plateau(y, p)}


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


def trainable(train: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Rows that may train a model. With `stayers: active`, only churners and stayers with an event in
    their label window (test may contain only such stayers). Evaluated rows are never filtered."""
    keep = np.ones(len(train), dtype=bool)
    if cfg.get("stayers", "all") != "all":
        keep &= ((train["target"] == 1) | train["active_in_window"]).to_numpy()
    if cfg.get("min_sessions_20d"):
        # pre-cutoff information only (a feature), so the same rule could apply to test users
        keep &= (train["sessions_20d"] >= cfg["min_sessions_20d"]).to_numpy()
    return keep


def forward_rows(train: pd.DataFrame, valid_cutoff=C.VALID_CUTOFF):
    """Masks (can train, is evaluated). A snapshot can train only if its label window has closed
    by the evaluation cutoff. For Nov 10, that rules out Nov 5 and Nov 10."""
    closed = train["cutoff"] + pd.Timedelta(days=C.HORIZON_DAYS) <= valid_cutoff
    evaluated = train["cutoff"] == valid_cutoff
    if not closed.any() or not evaluated.any():
        raise ValueError("the forward split needs its evaluation snapshot and a training cutoff at least 10 days earlier")
    return closed.to_numpy(), evaluated.to_numpy()


def forward_cv(train: pd.DataFrame, test: pd.DataFrame, cfg: dict, nov20: pd.DataFrame = None,
               valid_cutoff=C.VALID_CUTOFF) -> dict:
    """Train on closed snapshots of the other folds' users, score the held-out users at Nov 10.

    All users are split, including those who churned before Nov 10. Every training positive is one of
    them, so always training on them would inflate the training churn rate and shift the threshold.

    `nov20` (train users at the Nov-20 cutoff, unlabeled) is scored by each user's held-out model. It is
    the placebo for the churn-rate estimates: same dates and history length as test, ordinary users.
    """
    cols, y = feature_columns(train), train["target"].to_numpy()
    X, w, groups = train[cols], train["weight"].to_numpy(), train["userId"].to_numpy()
    exposure = train["exposure"].to_numpy()
    fold = train["userId"].map(user_folds(all_users("train"), cfg["n_splits"], cfg["seed"])).to_numpy()
    closed, evaluated = forward_rows(train, valid_cutoff)
    keep = trainable(train, cfg)
    if nov20 is not None:
        nov20_fold = nov20["userId"].map(user_folds(all_users("train"), cfg["n_splits"], cfg["seed"])).to_numpy()
        nov20_pred = np.full(len(nov20), np.nan)
    pred, test_pred = np.full(len(train), np.nan), test[["userId"]].copy()
    rate, gains, iters = np.full(len(train), np.nan), [], []
    for k in range(1, cfg["n_splits"] + 1):
        tr, va = np.flatnonzero(closed & (fold != k) & keep), np.flatnonzero(evaluated & (fold == k))
        fitted = fit_model(
            cfg["model"], X.iloc[tr], y[tr], w[tr], groups[tr], cfg["seed"] + k, cfg.get("params") or {},
            n_bags=cfg.get("n_bags", 1), exposure=exposure[tr],
        )
        pred[va] = fitted.predict(X.iloc[va])
        test_pred[f"fold_{k}"] = fitted.predict(test[cols])
        if nov20 is not None:
            held = nov20_fold == k
            nov20_pred[held] = fitted.predict(nov20.loc[held, cols])
        # for calibrated scores, the training churn rate is the BalAcc-optimal threshold
        rate[va] = np.average(y[tr], weights=w[tr])
        iters.append(fitted.best_iteration)
        if fitted.importance is not None:
            gains.append(fitted.importance)
    ye, pe, fe, re = y[evaluated], pred[evaluated], fold[evaluated], rate[evaluated]
    folds = fold_scores(ye, pe, fe, re)
    return {
        "metrics": {
            **summarize(folds), **pooled_scores(ye, pe), "n": len(ye), "n_pos": int(ye.sum()),
            "best_iterations": iters,
        },
        "folds": folds,
        "oof": train.loc[evaluated, ["userId", "cutoff", "target"]].assign(
            fold=fe, train_rate=re, pred=pe),
        # one column per fold model: the OOF rows of fold k and test column fold_k share a model
        "test": test_pred.assign(pred=test_pred.filter(like="fold_").mean(axis=1)),
        "nov20": None if nov20 is None else nov20[["userId"]].assign(fold=nov20_fold, pred=nov20_pred),
        "importance": pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False) if gains else None,
    }


def subset_fold_scores(oof: pd.DataFrame, rows) -> pd.DataFrame:
    """Fold scores of saved forward OOF predictions on a subset of the evaluated rows, per split seed,
    with each fold's own training churn rate as the threshold."""
    oof = oof[np.asarray(rows, dtype=bool)]
    return pd.concat([fold_scores(g["target"], g["pred"], g["fold"], g["train_rate"]).assign(split_seed=s)
                      for s, g in oof.groupby("split_seed", sort=False)], ignore_index=True)


def repeated_forward_cv(train, test, cfg, nov20=None, valid_cutoff=C.VALID_CUTOFF) -> dict:
    """forward_cv once per split seed. Means and stds cover every seed x fold; pooled scores are
    averaged over seeds."""
    runs = {s: forward_cv(train, test, {**cfg, "seed": s}, nov20, valid_cutoff) for s in cfg["split_seeds"]}
    stack = lambda key: pd.concat([r[key].assign(split_seed=s) for s, r in runs.items()], ignore_index=True)
    folds, first = stack("folds"), next(iter(runs.values()))
    test_pred = pd.concat([test[["userId"]]] + [
        r["test"].filter(like="fold_").add_prefix(f"seed{s}_") for s, r in runs.items()], axis=1)
    pooled = [k for k in first["metrics"] if k.endswith("_pooled") or k.startswith("plateau_")]
    return {
        "metrics": {
            **summarize(folds),
            **{k: float(np.mean([r["metrics"][k] for r in runs.values()])) for k in pooled},
            "n": first["metrics"]["n"], "n_pos": first["metrics"]["n_pos"],
            "best_iterations": [r["metrics"]["best_iterations"] for r in runs.values()],
        },
        "folds": folds, "oof": stack("oof"),
        "test": test_pred.assign(pred=test_pred.filter(like="_fold_").mean(axis=1)),
        "nov20": None if nov20 is None else stack("nov20"),
        "importance": None if first["importance"] is None else pd.concat(
            [r["importance"] for r in runs.values()], axis=1).mean(axis=1).sort_values(ascending=False),
    }


def fit_final(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> dict:
    """One model refit on every snapshot and user, as used for submissions. Its threshold is the
    churn rate of its own training rows, the same rule that the forward split scores as `prior`."""
    rows = train[trainable(train, cfg)]
    cols, y, w = feature_columns(rows), rows["target"].to_numpy(), rows["weight"].to_numpy()
    fitted = fit_model(cfg["model"], rows[cols], y, w, rows["userId"].to_numpy(), cfg["seed"],
                       cfg.get("params") or {}, n_bags=cfg.get("n_bags", 1),
                       exposure=rows["exposure"].to_numpy())
    pred, rate = fitted.predict(test[cols]), float(np.average(y, weights=w))
    flagged = (pred >= rate)[is_real_user(test["userId"])]
    return {
        "metrics": {"train_rate": rate, "test_flagged_prior": float(flagged.mean()),
                    "best_iteration": fitted.best_iteration},
        "test": test[["userId"]].assign(pred=pred), "importance": fitted.importance,
    }


def stacked_cv(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> dict:
    cols, y = feature_columns(train), train["target"].to_numpy()
    X, w, groups = train[cols], train["weight"].to_numpy(), train["userId"].to_numpy()
    exposure = train["exposure"].to_numpy()
    cv = StratifiedGroupKFold(cfg["n_splits"], shuffle=True, random_state=cfg["seed"])
    oof, fold_id = np.full(len(train), np.nan), np.full(len(train), -1)
    test_pred, gains, iters = np.zeros(len(test)), [], []
    keep = trainable(train, cfg)
    for k, (tr, va) in enumerate(cv.split(X, y, groups), 1):
        tr = tr[keep[tr]]
        fitted = fit_model(
            cfg["model"], X.iloc[tr], y[tr], w[tr], groups[tr], cfg["seed"] + k, cfg.get("params") or {},
            n_bags=cfg.get("n_bags", 1), exposure=exposure[tr],
        )
        oof[va], fold_id[va] = fitted.predict(X.iloc[va]), k
        test_pred += fitted.predict(test[cols]) / cfg["n_splits"]
        iters.append(fitted.best_iteration)
        if fitted.importance is not None:
            gains.append(fitted.importance)
    nov10 = (train["cutoff"] == C.VALID_CUTOFF).to_numpy()
    return {
        "metrics": {**summarize(fold_scores(y[nov10], oof[nov10], fold_id[nov10])),
                    **pooled_scores(y[nov10], oof[nov10]), "n": int(nov10.sum()),
                    "n_pos": int(y[nov10].sum()), "best_iterations": iters},
        "oof": train[["userId", "cutoff", "target"]].assign(fold=fold_id, pred=oof),
        "test": test[["userId"]].assign(pred=test_pred),
        "importance": pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False) if gains else None,
    }
