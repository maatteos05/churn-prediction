"""Model families behind one interface.

fit_model(...) -> Fitted(predict, importance, best_iteration)
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.exposure import MIN_RATE

# Threads only change speed, never predictions: on the real data LightGBM gave identical predictions
# with 12, 6, 4 or 2 threads (Dec 3). Physical cores were slightly faster than all logical threads.
# Training the 5 bags side by side was also identical but no faster, so bags stay sequential.
try:
    from joblib import cpu_count
    PHYSICAL_CORES = max(1, cpu_count(only_physical_cores=True))
except Exception:  # pragma: no cover
    PHYSICAL_CORES = 1

ROUNDS, PATIENCE = 3000, 75
INNER_SPLITS = 5  # 1/5 of the training users choose the number of rounds


@dataclass
class Fitted:
    predict: Callable
    importance: Optional[pd.Series]
    best_iteration: Optional[int]


def _cats(X):
    return list(X.select_dtypes("category").columns)


def fit_lgbm(X, y, w, seed, params, valid=None, rounds=None):
    import lightgbm as lgb
    params = dict(params)
    patience = params.pop("early_stopping_patience", PATIENCE)  # optional, our own key (not a LightGBM one)
    model = lgb.LGBMClassifier(
        **{"subsample_freq": 1, "verbose": -1, "n_jobs": PHYSICAL_CORES, **params},
        n_estimators=rounds or ROUNDS, random_state=seed,
    )
    kw = {}
    if valid:
        kw = dict(eval_set=[valid], eval_metric="auc",
                  callbacks=[lgb.early_stopping(patience, verbose=False)])
    model.fit(X, y, sample_weight=w, **kw)
    gain = pd.Series(model.booster_.feature_importance("gain"), index=X.columns)
    return Fitted(lambda Z: model.predict_proba(Z)[:, 1], gain, model.best_iteration_ if valid else rounds)


def fit_xgb(X, y, w, seed, params, valid=None, rounds=None):
    import xgboost as xgb
    model = xgb.XGBClassifier(
        **{"tree_method": "hist", "enable_categorical": True, "eval_metric": "auc", "n_jobs": -1, **params},
        n_estimators=rounds or ROUNDS, random_state=seed,
        early_stopping_rounds=PATIENCE if valid else None,
    )
    model.fit(X, y, sample_weight=w, eval_set=[valid] if valid else None, verbose=False)
    gain = pd.Series(model.get_booster().get_score(importance_type="total_gain"))
    return Fitted(lambda Z: model.predict_proba(Z)[:, 1], gain.reindex(X.columns).fillna(0),
                  model.best_iteration + 1 if valid else rounds)


def catboost_frame(X):
    X = X.copy()
    for col in _cats(X):
        # fill first: astype(str) would turn NaN into the string "nan"
        X[col] = X[col].astype(object).where(X[col].notna(), "MISSING").astype(str)
    return X


def fit_catboost(X, y, w, seed, params, valid=None, rounds=None):
    from catboost import CatBoostClassifier
    cats = _cats(X)
    model = CatBoostClassifier(
        **{"eval_metric": "Logloss", "verbose": 0, "allow_writing_files": False, **params},
        iterations=rounds or ROUNDS, random_seed=seed,
    )
    kw = {}
    if valid:
        kw = dict(eval_set=(catboost_frame(valid[0]), valid[1]), early_stopping_rounds=PATIENCE)
    model.fit(catboost_frame(X), y, cat_features=cats, sample_weight=w, **kw)
    gain = pd.Series(model.get_feature_importance(), index=X.columns)
    return Fitted(lambda Z: model.predict_proba(catboost_frame(Z))[:, 1], gain,
                  model.get_best_iteration() + 1 if valid else rounds)


def fit_logreg(X, y, w, seed, params, valid=None, rounds=None):
    """No early stopping, so `valid` and `rounds` are ignored."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
    cats = _cats(X)
    nums = [c for c in X if c not in cats]
    # sklearn cannot mix NaN with strings in a category, so make missing values explicit
    prep = lambda Z: Z.assign(**{c: Z[c].astype(object).where(Z[c].notna(), "MISSING") for c in cats})
    model = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, len(X)), random_state=seed),
            ), nums),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ]),
        LogisticRegression(max_iter=2000, **params),
    )
    model.fit(prep(X), y, logisticregression__sample_weight=w)
    return Fitted(lambda Z: model.predict_proba(prep(Z))[:, 1], None, None)


FAMILIES = {"lgbm": fit_lgbm, "xgb": fit_xgb, "catboost": fit_catboost, "logreg": fit_logreg}


NO_EARLY_STOPPING = {"logreg"}

TWO_STAGE = "lgbm_two_stage"  # average of the direct LightGBM and fit_two_stage
FORECAST_ROUNDS, MULTIPLIER_ROUNDS = 300, 150  # fixed before S2, from the Oct-21 prototype


def fit_two_stage(X, y, w, exposure, seed, params) -> Callable:
    """P(churn) = 1 - exp(-forecast * multiplier).

    forecast: expected exposure over the next 10 days. multiplier: churn per unit of actual exposure,
    learned with a fixed log(exposure) offset. Exposure is only needed for training.
    """
    import lightgbm as lgb
    y, w, exposure = np.asarray(y), np.asarray(w), np.asarray(exposure, dtype=float)
    poisson = lambda rounds, **kw: lgb.LGBMRegressor(
        **{"subsample_freq": 1, "verbose": -1, "n_jobs": -1, **params},
        objective="poisson", n_estimators=rounds, random_state=seed, **kw,
    )
    forecast = poisson(FORECAST_ROUNDS).fit(X, exposure, sample_weight=w)
    floored = np.where((y == 1) & (exposure <= 0), MIN_RATE, exposure)
    keep = floored > 0  # users without any exposure say nothing about the risk per visit
    multiplier = poisson(MULTIPLIER_ROUNDS, boost_from_average=False).fit(
        X[keep], y[keep], sample_weight=w[keep], init_score=np.log(floored[keep]))
    # the raw score leaves out the offset, so exp(raw score) is the multiplier
    return lambda Z: 1 - np.exp(-forecast.predict(Z) * np.exp(multiplier.predict(Z, raw_score=True)))


BAG_SEED_STEP = 1000  # far from the fold and split seeds, so no two models share a seed


def fit_model(family, X, y, w, groups, seed, params, n_bags=1, exposure=None) -> Fitted:
    """Average `n_bags` models fit on the same rows with different seeds.

    Each model picks its own inner early-stopping split, and probabilities are averaged with equal
    weights. The first bag uses `seed`, so n_bags=1 is exactly the unbagged model.
    `exposure` (training rows only) is used by the two-stage family and ignored by the others.
    """
    bags = [_fit_one(family, X, y, w, groups, seed + BAG_SEED_STEP * b, params, exposure) for b in range(n_bags)]
    if n_bags == 1:
        return bags[0]
    importance = None if bags[0].importance is None else pd.concat([b.importance for b in bags], axis=1).mean(axis=1)
    return Fitted(lambda Z: np.mean([b.predict(Z) for b in bags], axis=0), importance,
                  [b.best_iteration for b in bags])


def _fit_one(family, X, y, w, groups, seed, params, exposure=None) -> Fitted:
    """Fit on the given rows only. There is deliberately no argument for a scored fold.

    Boosting rounds are chosen on an inner split of these rows (no user on both sides),
    then the model is refit on all of them with that number of rounds.
    """
    if family == TWO_STAGE:
        if exposure is None:
            raise ValueError("the two-stage model needs the training rows' exposure")
        direct = _fit_one("lgbm", X, y, w, groups, seed, params)  # exactly the plain LightGBM model
        staged = fit_two_stage(X, y, w, exposure, seed, params)
        # importance and best_iteration describe the direct half
        return Fitted(lambda Z: (direct.predict(Z) + staged(Z)) / 2, direct.importance, direct.best_iteration)
    fit = FAMILIES[family]
    if family in NO_EARLY_STOPPING:
        return fit(X, y, w, seed, params)
    inner = StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=seed)
    tr, va = next(inner.split(X, y, groups))
    probe = fit(X.iloc[tr], y[tr], w[tr], seed, params, valid=(X.iloc[va], y[va]))
    return fit(X, y, w, seed, params, rounds=probe.best_iteration)
