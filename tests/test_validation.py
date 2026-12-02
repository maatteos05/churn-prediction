import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import models, validation
from src.config import load_config
from src.data import all_users
from src.matrix import load_dataset


def test_forward_cv_is_forward_in_time_and_user_disjoint(project, monkeypatch):
    cfg = {**load_config(C.ROOT / "configs" / "v3_lgbm.yaml"), "n_splits": 3}
    train, test = load_dataset(cfg)
    trained, scored = [], []

    def fake_fit(family, X, y, w, groups, seed, params, n_bags=1, exposure=None):
        trained.append(train.loc[X.index])

        def predict(Z):
            if len(Z) and Z.index.isin(train.index).all() and not Z.index.equals(test.index):
                scored.append(train.loc[Z.index])
            return np.linspace(0, 1, len(Z))

        return models.Fitted(predict, None, 1)

    monkeypatch.setattr(validation, "fit_model", fake_fit)
    out = validation.forward_cv(train, test, cfg)

    assert len(trained) == len(scored) == 3
    for tr, va in zip(trained, scored):
        assert (tr["cutoff"] + pd.Timedelta(days=10) <= C.VALID_CUTOFF).all()
        assert set(tr["cutoff"].dt.strftime("%m-%d")) == {"10-21", "10-26", "10-31"}
        assert (va["cutoff"] == C.VALID_CUTOFF).all()
        assert not set(tr["userId"]) & set(va["userId"])
    nov10 = train[train["cutoff"] == C.VALID_CUTOFF]
    assert sorted(out["oof"]["userId"]) == sorted(nov10["userId"])  # each scored exactly once
    assert out["oof"]["pred"].notna().all()
    assert [c for c in out["test"] if c.startswith("fold_")] == ["fold_1", "fold_2", "fold_3"]
    # already-churned users are split too: each positive is left out of exactly one fold's training
    closed, _ = validation.forward_rows(train)
    positives = set(train.index[closed & (train["target"] == 1)])
    assert positives and all(sum(i in tr.index for tr in trained) == 2 for i in positives)


def test_default_stayers_keeps_every_row(project):
    cfg = load_config(C.ROOT / "configs" / "v3_lgbm.yaml")
    train, _ = load_dataset(cfg)
    assert cfg.get("stayers", "all") == "all" and validation.trainable(train, cfg).all()


def test_folds_do_not_depend_on_the_schedule(project):
    users = all_users("train")
    a = validation.user_folds(users, 5, 42)
    pd.testing.assert_series_equal(a, validation.user_folds(users[::-1], 5, 42))
    assert a.value_counts().max() - a.value_counts().min() <= 1


def test_forward_split_needs_both_sides():
    with pytest.raises(ValueError):
        validation.forward_rows(pd.DataFrame({"cutoff": pd.to_datetime(["2018-11-05", "2018-11-10"])}))


def test_plateau_is_wide_for_flat_and_narrow_for_spiky_curves():
    y = np.r_[np.ones(50), np.zeros(50)].astype(int)
    spike = validation.plateau(y, np.arange(100)[::-1] / 100)
    assert 0.48 <= spike["plateau_flagged_min"] <= spike["plateau_flagged_max"] <= 0.52
    rng = np.random.default_rng(0)
    wide = validation.plateau(y, rng.random(100), tolerance=1.0)
    assert wide["plateau_flagged_min"] < 0.05 and wide["plateau_flagged_max"] == 1.0
