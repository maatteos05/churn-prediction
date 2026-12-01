import numpy as np
import pandas as pd
import pytest

from src import models


def data(n=600):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = (rng.random(n) < 1 / (1 + np.exp(1 - X["a"]))).astype(int).to_numpy()
    return X, y, np.ones(n), np.arange(n) // 3


def test_one_bag_is_exactly_the_unbagged_model(monkeypatch):
    monkeypatch.setattr(models, "ROUNDS", 30)
    X, y, w, groups = data()
    # row and column subsampling, so that the seed matters
    args = ("lgbm", X, y, w, groups, 7, {"min_child_samples": 5, "subsample": 0.5, "colsample_bytree": 0.5})
    plain, one, two = models._fit_one(*args), models.fit_model(*args), models.fit_model(*args, n_bags=2)
    assert (plain.predict(X) == one.predict(X)).all() and plain.best_iteration == one.best_iteration
    pd.testing.assert_series_equal(plain.importance, one.importance)
    second = models._fit_one(*args[:5], 7 + models.BAG_SEED_STEP, args[6])
    assert not np.array_equal(plain.predict(X), second.predict(X))
    assert np.allclose(two.predict(X), (plain.predict(X) + second.predict(X)) / 2)


@pytest.mark.parametrize("family", ["lgbm", "xgb", "catboost"])
def test_every_bag_refits_on_all_rows_with_its_own_inner_split(monkeypatch, family):
    X, y, w, groups = data()
    probes, finals = [], []

    def fake_fit(X, y, w, seed, params, valid=None, rounds=None):
        (probes if valid else finals).append((seed, tuple(X.index), rounds))
        if valid:
            assert not set(groups[list(X.index)]) & set(groups[list(valid[0].index)])
        return models.Fitted(lambda Z: np.full(len(Z), float(seed)), None, seed if valid else rounds)

    monkeypatch.setitem(models.FAMILIES, family, fake_fit)
    fitted = models.fit_model(family, X, y, w, groups, 42, {}, n_bags=5)
    seeds = [42 + 1000 * b for b in range(5)]
    assert [f[0] for f in finals] == seeds and [f[2] for f in finals] == seeds  # each uses its own rounds
    assert all(f[1] == tuple(X.index) for f in finals)  # every bag: same rows
    assert len({p[1] for p in probes}) == 5  # but a different early-stopping split
    assert (fitted.predict(X) == np.mean(seeds)).all() and fitted.best_iteration == seeds
