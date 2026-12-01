import numpy as np
import pandas as pd
import pytest

from src.blending import blend, oof_percentile
from src.validation import best_threshold


def users(values, prefix):
    return pd.Series(values, index=[f"{prefix}{i}" for i in range(len(values))])


def simulate(rng, n, churn, scales):
    """Same score distribution per class; only the churn rate changes (label shift)."""
    y = (rng.random(n) < churn).astype(int)
    return y, [s * (y * 1.0 + rng.normal(size=n)) for s in scales]


def test_one_model_gives_the_same_flags_as_its_raw_threshold():
    rng = np.random.default_rng(0)
    y, (p,) = simulate(rng, 2000, 0.05, [1])
    _, (q,) = simulate(rng, 1000, 0.5, [1])
    p, q = users(p.round(2), "o"), users(q.round(2), "t")  # rounding forces ties
    oof_b, test_b = blend({"m": p}, {"m": q})
    raw, mapped = best_threshold(y, p), best_threshold(y, oof_b)
    assert ((p >= raw) == (oof_b >= mapped)).all()
    assert ((q >= raw) == (test_b >= mapped)).all()


def test_flagged_share_follows_the_churn_rate_and_rates_carry_over():
    rng = np.random.default_rng(1)
    y, p = simulate(rng, 40000, 0.05, [1, 30])  # very different score scales
    z, q = simulate(rng, 40000, 0.50, [1, 30])
    oof_b, test_b = blend({m: users(s, "o") for m, s in zip("ab", p)},
                          {m: users(s, "t") for m, s in zip("ab", q)})
    t = best_threshold(y, oof_b)
    f, g = (oof_b >= t).to_numpy(), (test_b >= t).to_numpy()
    assert g.mean() > f.mean() + 0.1  # ranking test on itself would keep these about equal
    assert g[z == 1].mean() == pytest.approx(f[y == 1].mean(), abs=0.03)
    assert g[z == 0].mean() == pytest.approx(f[y == 0].mean(), abs=0.03)


def test_each_score_is_mapped_independently_of_the_other_test_users():
    rng = np.random.default_rng(2)
    oof, test = users(rng.random(100), "o"), users(rng.random(50), "t")
    _, full = blend({"m": oof}, {"m": test})
    _, part = blend({"m": oof}, {"m": test.iloc[:5]})
    pd.testing.assert_series_equal(full.iloc[:5], part)
    assert oof_percentile([-1, 2], oof).tolist() == [0, 1]


def test_models_are_aligned_on_user_and_mismatches_are_refused():
    a, b = users([0.1, 0.2, 0.3], "o"), users([0.3, 0.1, 0.2], "o")
    t = users([0.15, 0.25], "t")
    one, _ = blend({"a": a, "b": b}, {"a": t, "b": t})
    two, _ = blend({"a": a, "b": b[::-1]}, {"a": t, "b": t})
    pd.testing.assert_series_equal(one, two)
    with pytest.raises(ValueError, match="differ"):
        blend({"a": a, "b": b.iloc[:2]}, {"a": t, "b": t})
    with pytest.raises(ValueError, match="duplicated"):
        blend({"a": pd.concat([a, a])}, {"a": t})
    with pytest.raises(ValueError, match="NaN"):
        blend({"a": a}, {"a": users([np.nan], "t")})
