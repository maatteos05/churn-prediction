import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import models, validation
from src.config import load_config
from src.exposure import MIN_RATE, window_exposure
from src.features.exposure_risk import RATES
from src.matrix import feature_columns, load_dataset, load_train_at_test_cutoff

CUTOFF, SECOND = pd.Timestamp("2018-11-05"), pd.Timedelta(seconds=1)
END = CUTOFF + pd.Timedelta(days=10)
PARAMS = {"min_child_samples": 5, "subsample": 0.5, "colsample_bytree": 0.5}


def test_exposure_window_and_rates():
    rows = [
        (1, CUTOFF, "Downgrade", "paid"),  # exactly at the cutoff: outside
        (1, CUTOFF + SECOND, "Roll Advert", "paid"),
        (1, END, "Settings", "free"),  # exactly 10 days later: inside
        (1, END + SECOND, "Downgrade", "paid"),  # outside
        (2, CUTOFF + SECOND, "Downgrade", "free"),  # pair without a rate
        (2, CUTOFF + SECOND, "NextSong", "paid"),
        (9, CUTOFF + SECOND, "Downgrade", "paid"),  # not requested
    ]
    ev = pd.DataFrame(rows, columns=["userId", "time", "page", "level"])
    for frame in (ev, ev.astype({"page": "category", "level": "category"})):
        out = window_exposure(frame, [3, 2, 1], CUTOFF)
        assert out.index.tolist() == [3, 2, 1] and out.loc[[3, 2]].tolist() == [0, 0]
        assert out.loc[1] == pytest.approx(RATES["Roll Advert", "paid"] + RATES["Settings", "free"])
    later = ev.copy()
    later.loc[later["time"] > END, ["page", "level"]] = ["Roll Advert", "paid"]
    extra = pd.concat([later, later[later["time"] > END]], ignore_index=True)
    pd.testing.assert_series_equal(window_exposure(extra, [1, 2], CUTOFF), window_exposure(ev, [1, 2], CUTOFF))


def test_exposure_is_never_a_feature_and_only_exists_for_labeled_rows(project):
    cfg = load_config(C.ROOT / "configs" / "s5_two_stage.yaml")
    train, test = load_dataset(cfg)
    nov20 = load_train_at_test_cutoff(cfg, train)
    assert "exposure" in train and train["exposure"].notna().all() and (train["exposure"] > 0).any()
    assert "exposure" not in feature_columns(train)
    assert "exposure" not in test and "exposure" not in nov20
    base = load_config(C.ROOT / "configs" / "s4_lean_bag5_more_cutoffs.yaml")
    assert {k for k in cfg if cfg[k] != base[k]} == {"name", "model", "notes"}


@pytest.mark.parametrize("valid", [C.VALID_CUTOFF, C.SECOND_CUTOFF])
def test_only_training_rows_exposure_reaches_the_model(project, monkeypatch, valid):
    """Each fit gets exactly its own training rows' exposure: closed windows, other users."""
    cfg = {**load_config(C.ROOT / "configs" / "s5_two_stage.yaml"), "n_splits": 3}
    train, test = load_dataset(cfg)
    calls = []

    def fake_fit(family, X, y, w, groups, seed, params, n_bags=1, exposure=None):
        rows = train.loc[X.index]
        assert family == models.TWO_STAGE and n_bags == 5
        assert np.array_equal(exposure, rows["exposure"])
        assert (rows["cutoff"] + pd.Timedelta(days=10) <= valid).all()
        calls.append(set(groups))
        return models.Fitted(lambda Z: np.linspace(0, 1, len(Z)), None, 1)

    monkeypatch.setattr(validation, "fit_model", fake_fit)
    oof = validation.forward_cv(train, test, cfg, valid_cutoff=valid)["oof"]
    assert len(calls) == 3
    assert all(not users & set(oof.loc[oof["fold"] == k, "userId"]) for k, users in enumerate(calls, 1))


def test_exposure_of_held_out_users_and_open_windows_never_changes_predictions(project, monkeypatch):
    for name in ("ROUNDS", "FORECAST_ROUNDS", "MULTIPLIER_ROUNDS"):
        monkeypatch.setattr(models, name, 10)
    cfg = {**load_config(C.ROOT / "configs" / "s5_two_stage.yaml"), "n_splits": 3, "n_bags": 1}
    train, test = load_dataset(cfg)
    closed, _ = validation.forward_rows(train)
    fold = train["userId"].map(validation.user_folds(validation.all_users("train"), 3, cfg["seed"]))
    base = validation.forward_cv(train, test, cfg)

    def fold_1(changed_rows):
        changed = train.copy()
        changed.loc[changed_rows, "exposure"] = changed.loc[changed_rows, "exposure"] * 50 + 1
        out = validation.forward_cv(changed, test, cfg)
        return out["oof"].query("fold == 1")["pred"], out["test"]["fold_1"]

    expected = base["oof"].query("fold == 1")["pred"], base["test"]["fold_1"]
    for got, want in zip(fold_1((fold == 1) | ~closed), expected):
        assert np.array_equal(got, want)
    # the same change on its training rows does matter, so the check above can fail
    assert not np.array_equal(fold_1((fold != 1) & closed & (train["target"] == 0))[0], expected[0])


def data(n=600):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    exposure = np.where(rng.random(n) < 0.2, 0.0, rng.gamma(2, 0.1, n))
    y = (rng.random(n) < 1 - np.exp(-2 * exposure)).astype(int)
    return X, y, rng.uniform(0.6, 1, n), np.arange(n) // 3, exposure


def test_two_stage_matches_a_hand_built_model(monkeypatch):
    monkeypatch.setattr(models, "FORECAST_ROUNDS", 20)
    monkeypatch.setattr(models, "MULTIPLIER_ROUNDS", 10)
    X, y, w, _, exposure = data()
    y = y.copy()
    y[np.flatnonzero(exposure == 0)[0]] = 1  # a churner without exposure: floored, not dropped
    common = dict(PARAMS, objective="poisson", subsample_freq=1, verbose=-1, random_state=7)
    forecast = lgb.LGBMRegressor(**common, n_estimators=20).fit(X, exposure, sample_weight=w)
    e = exposure.copy()
    e[(y == 1) & (e == 0)] = MIN_RATE
    k = e > 0
    assert (y[~k] == 0).all() and (~k).any()
    risk = lgb.LGBMRegressor(**common, n_estimators=10, boost_from_average=False).fit(
        X[k], y[k], sample_weight=w[k], init_score=np.log(e[k]))
    p = models.fit_two_stage(X, y, w, exposure, 7, PARAMS)(X)
    assert np.allclose(p, 1 - np.exp(-forecast.predict(X) * np.exp(risk.predict(X, raw_score=True))))
    assert ((p > 0) & (p < 1)).all()


def test_final_model_averages_the_unchanged_direct_model_with_the_two_stage_bags(monkeypatch):
    for name in ("ROUNDS", "FORECAST_ROUNDS", "MULTIPLIER_ROUNDS"):
        monkeypatch.setattr(models, name, 20)
    X, y, w, groups, exposure = data()
    args = (X, y, w, groups, 7, PARAMS)
    direct = models.fit_model("lgbm", *args, n_bags=2)
    seeds = [7, 7 + models.BAG_SEED_STEP]
    staged = np.mean([models.fit_two_stage(X, y, w, exposure, s, PARAMS)(X) for s in seeds], axis=0)
    both = models.fit_model(models.TWO_STAGE, *args, n_bags=2, exposure=exposure)
    assert np.allclose(both.predict(X), (direct.predict(X) + staged) / 2)
    assert both.best_iteration == direct.best_iteration
    # exposure can't affect the direct model
    assert np.array_equal(models.fit_model("lgbm", *args, n_bags=2, exposure=exposure * 5).predict(X), direct.predict(X))
    with pytest.raises(ValueError, match="exposure"):
        models.fit_model(models.TWO_STAGE, *args)


def test_s3_is_s2_with_s1s_cutoffs():
    s1, s2, s3 = (load_config(C.ROOT / "configs" / f"{n}.yaml")
                  for n in ("s5_daily_cutoffs", "s5_two_stage", "s5_daily_two_stage"))
    assert s3["cutoffs"] == s1["cutoffs"] and s3["model"] == s2["model"] == models.TWO_STAGE
    assert {k for k in s3 if s3[k] != s2[k]} == {"name", "cutoffs", "notes"}
