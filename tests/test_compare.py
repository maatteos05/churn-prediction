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


def test_oct31_split_only_trains_on_closed_windows(project):
    train, _ = load_dataset(load_config(C.ROOT / "configs" / "v3_lgbm.yaml"))
    closed, evaluated = validation.forward_rows(train, C.SECOND_CUTOFF)
    assert set(train.loc[closed, "cutoff"].dt.strftime("%m-%d")) == {"10-21"}
    assert set(train.loc[evaluated, "cutoff"].dt.strftime("%m-%d")) == {"10-31"}
