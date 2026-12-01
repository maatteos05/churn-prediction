import numpy as np
import pandas as pd
import pytest

from src.shift import adversarial, bbse_by_threshold, estimate_churn


def sample(rng, n, churn, models=1):
    y = (rng.random(n) < churn).astype(int)
    s = y * 1.0 - 3.5 + rng.normal(size=n)
    noise = 0.0 if models == 1 else 0.05 * rng.normal(size=(n, models))
    return y, 1 / (1 + np.exp(-(s[:, None] + noise)))


@pytest.mark.parametrize("truth", [0.04, 0.25, 0.5])
def test_estimators_recover_the_churn_rate_under_label_shift(truth):
    rng = np.random.default_rng(0)
    y, p = sample(rng, 15000, 0.043)
    _, target = sample(rng, 3000, truth, models=5)
    r = estimate_churn(y, p[:, 0], target, n_boot=20)
    assert r["n_target"] == 3000
    assert r["bbse"] == pytest.approx(truth, abs=0.07)
    assert r["em"] == pytest.approx(truth, abs=0.07)
    assert r["bbse_lo"] < r["bbse"] < r["bbse_hi"]
    assert bbse_by_threshold(y, p[:, 0], target).sub(truth).abs().max() < 0.12


def test_adversarial_auc_is_half_without_drift_and_finds_the_drifting_feature():
    rng = np.random.default_rng(0)
    make = lambda n, shift: pd.DataFrame({"x": rng.normal(size=n), "d": rng.normal(shift, 1, n)})
    same, _ = adversarial(make(1500, 0), make(1500, 0), ["x", "d"])
    moved, gain = adversarial(make(1500, 0), make(1500, 1.5), ["x", "d"])
    assert abs(same["auc_mean"] - 0.5) < 0.05
    assert moved["auc_mean"] > 0.8 and gain.index[0] == "d"
