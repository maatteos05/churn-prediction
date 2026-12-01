"""Decision 8, checked one condition at a time."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import validation
from src.compare import two_date_check
from src.config import load_config
from src.matrix import load_dataset

BASE = pd.DataFrame({"split_seed": [1, 1, 2, 2], "fold": [1, 2, 1, 2],
                     "auc": [0.70, 0.80, 0.72, 0.78], "balacc_prior": [0.60, 0.70, 0.62, 0.68]})


def shifted(auc=0.0, balacc=0.0, noise=0.0):
    """BASE plus mean shifts. The noise sums to zero, so it changes the std but not the mean."""
    wobble = noise * np.array([1, -1, 1, -1])
    return BASE.assign(auc=BASE["auc"] + auc + wobble, balacc_prior=BASE["balacc_prior"] + balacc)


def verdict(nov10, oct31, rule):
    return two_date_check({"nov10": nov10, "oct31": oct31}, {"nov10": BASE, "oct31": BASE}, rule)["passed"]


def test_promotion_needs_every_condition():
    good = shifted(0.01, 0.001)
    assert verdict(good, shifted(0.001, 0.001), "promote")
    assert not verdict(shifted(0.01, 0.001, noise=0.02), good, "promote")  # Nov-10 AUC gain within the noise
    assert not verdict(shifted(0.01, -0.001), good, "promote")  # Nov-10 BalAcc loss
    assert not verdict(good, shifted(-0.001, 0.001), "promote")  # Oct-31 AUC loss
    assert not verdict(good, shifted(0.001, -0.001), "promote")  # Oct-31 BalAcc loss
    assert verdict(good, shifted(0.001, 0.001, noise=0.02), "promote")  # Oct 31 only needs positive means


def test_safety_rule_uses_its_margins_at_both_dates():
    ok = shifted(-0.0009, -0.0029)
    assert verdict(ok, ok, "safety")
    for bad in (shifted(-0.0011, 0.01), shifted(0.01, -0.0031)):
        assert not verdict(bad, ok, "safety")
        assert not verdict(ok, bad, "safety")
    assert not verdict(ok, ok, "promote")
    with pytest.raises(ValueError):
        verdict(ok, ok, "other")


def test_robust_rule_needs_all_four_means_at_or_above_zero():
    noisy = shifted(0.001, 0.001, noise=0.02)
    assert verdict(BASE, BASE, "robust")  # exactly zero is enough
    assert verdict(noisy, noisy, "robust")  # gains don't have to beat the noise
    for bad in (shifted(-0.0001, 0.01), shifted(0.01, -0.0001)):
        assert not verdict(bad, noisy, "robust")
        assert not verdict(noisy, bad, "robust")


def test_oct31_split_only_trains_on_closed_windows(project):
    train, _ = load_dataset(load_config(C.ROOT / "configs" / "v3_lgbm.yaml"))
    closed, evaluated = validation.forward_rows(train, C.SECOND_CUTOFF)
    assert set(train.loc[closed, "cutoff"].dt.strftime("%m-%d")) == {"10-21"}
    assert set(train.loc[evaluated, "cutoff"].dt.strftime("%m-%d")) == {"10-31"}


@pytest.mark.parametrize("valid, trained", [
    (C.VALID_CUTOFF, {"10-11", "10-16", "10-21", "10-26", "10-31"}),
    (C.SECOND_CUTOFF, {"10-11", "10-16", "10-21"}),
])
def test_e2_schedule_only_trains_on_closed_windows_and_other_users(project, monkeypatch, valid, trained):
    cfg = {**load_config(C.ROOT / "configs" / "s3_e2_more_cutoffs.yaml"), "n_splits": 3}
    train, test = load_dataset(cfg)
    calls = []

    def fake_fit(family, X, y, w, groups, seed, params, n_bags=1, exposure=None):
        calls.append((set(train.loc[X.index, "cutoff"].dt.strftime("%m-%d")), set(groups)))
        return validation_fitted

    class validation_fitted:
        importance, best_iteration = None, 1

        @staticmethod
        def predict(Z):
            return np.linspace(0, 1, len(Z))

    monkeypatch.setattr(validation, "fit_model", fake_fit)
    oof = validation.forward_cv(train, test, cfg, valid_cutoff=valid)["oof"]
    assert len(calls) == 3
    for k, (cutoffs, users) in enumerate(calls, 1):
        assert cutoffs == trained
        assert not users & set(oof.loc[oof["fold"] == k, "userId"])
    assert (oof["cutoff"] == valid).all()


def test_s1_daily_schedule_keeps_v3_weights_and_only_trains_on_closed_windows():
    base, s1 = (load_config(C.ROOT / "configs" / f"{n}.yaml") for n in ("s4_lean_bag5_more_cutoffs", "s5_daily_cutoffs"))
    assert {k for k in s1 if s1[k] != base[k]} == {"name", "cutoffs", "notes"}
    days = [str(d.date()) for d in pd.date_range("2018-10-07", "2018-11-10")]
    assert list(s1["cutoffs"]) == days and len(days) == 35
    for d, weight in s1["cutoffs"].items():
        late = max(0, (pd.Timestamp(d) - pd.Timestamp("2018-10-21")).days)
        assert weight == pytest.approx(0.6 + 0.02 * late)
    assert {d: s1["cutoffs"][d] for d in base["cutoffs"]} == base["cutoffs"]  # includes V3's five cutoffs
    frame = pd.DataFrame({"cutoff": pd.to_datetime(days)})
    for valid, last in ((C.VALID_CUTOFF, "2018-10-31"), (C.SECOND_CUTOFF, "2018-10-21")):
        closed, evaluated = validation.forward_rows(frame, valid)
        assert [d for d, c in zip(days, closed) if c] == [d for d in days if d <= last]
        assert [d for d, e in zip(days, evaluated) if e] == [str(valid.date())]
