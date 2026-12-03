import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import models, validation
from src.config import load_config
from src.data import active_in_window
from src.matrix import feature_columns, load_dataset, load_train_at_test_cutoff
from src.validation import fold_scores, subset_fold_scores

CUTOFF, SECOND = pd.Timestamp("2018-11-05"), pd.Timedelta(seconds=1)
END = CUTOFF + pd.Timedelta(days=10)


def test_activity_window_boundaries():
    ev = pd.DataFrame({"userId": [1, 2, 3, 4, 9], "time": [CUTOFF, CUTOFF + SECOND, END, END + SECOND, END]})
    assert active_in_window(ev, [4, 3, 2, 1, 5], CUTOFF).tolist() == [False, True, True, False, False]


def test_flag_is_never_a_feature_and_churners_are_active(project):
    cfg = load_config(C.ROOT / "configs" / "s7_active_stayers.yaml")
    train, test = load_dataset(cfg)
    nov20 = load_train_at_test_cutoff(cfg, train)
    assert "active_in_window" not in feature_columns(train)
    assert "active_in_window" not in test and "active_in_window" not in nov20
    assert train.loc[train["target"] == 1, "active_in_window"].all()
    assert (~train["active_in_window"]).any()  # the filter has something to remove
    base = load_config(C.ROOT / "configs" / "s4_lean_bag5_more_cutoffs.yaml")
    assert {k for k in cfg if cfg.get(k) != base.get(k)} == {"name", "stayers", "notes"}


def test_unknown_stayers_value_is_refused(tmp_path):
    text = (C.ROOT / "configs" / "s7_active_stayers.yaml").read_text().replace("stayers: active", "stayers: some")
    (tmp_path / "c.yaml").write_text(text)
    with pytest.raises(ValueError, match="stayers"):
        load_config(tmp_path / "c.yaml")


def record_fits(monkeypatch, train):
    calls = []

    def fake_fit(family, X, y, w, groups, seed, params, n_bags=1, exposure=None):
        rows = train.loc[X.index]
        assert np.array_equal(y, rows["target"]) and np.array_equal(exposure, rows["exposure"])
        calls.append(rows)
        return models.Fitted(lambda Z: np.linspace(0, 1, len(Z)), None, 1)

    monkeypatch.setattr(validation, "fit_model", fake_fit)
    return calls


@pytest.mark.parametrize("valid", [C.VALID_CUTOFF, C.SECOND_CUTOFF])
def test_only_training_rows_are_filtered(project, monkeypatch, valid):
    cfg = {**load_config(C.ROOT / "configs" / "s7_active_stayers.yaml"), "n_splits": 3}
    train, test = load_dataset(cfg)
    outs = {}
    for stayers in ("all", "active"):
        calls = record_fits(monkeypatch, train)
        outs[stayers] = validation.forward_cv(train, test, {**cfg, "stayers": stayers}, valid_cutoff=valid)
        for rows in calls:
            ok = (rows["target"] == 1) | rows["active_in_window"]
            assert ok.all() if stayers == "active" else (~ok).any()
            assert (rows["cutoff"] + pd.Timedelta(days=10) <= valid).all()
        # threshold = weighted churn rate of the rows that trained each fold
        oof = outs[stayers]["oof"]
        for k, rows in enumerate(calls, 1):
            rate = np.average(rows["target"], weights=rows["weight"])
            assert np.allclose(oof.loc[oof["fold"] == k, "train_rate"], rate)
    a, b = outs["all"]["oof"], outs["active"]["oof"]
    assert a[["userId", "cutoff", "fold", "target"]].equals(b[["userId", "cutoff", "fold", "target"]])  # same evaluated rows
    assert (b["train_rate"] > a["train_rate"]).all()


def test_final_refit_and_stacked_cv_are_filtered_too(project, monkeypatch):
    cfg = {**load_config(C.ROOT / "configs" / "s7_active_stayers.yaml"), "n_splits": 3}
    train, test = load_dataset(cfg)
    calls = record_fits(monkeypatch, train)
    final = validation.fit_final(train, test, cfg)
    validation.stacked_cv(train, test, cfg)
    assert len(calls) == 4
    for rows in calls:
        assert ((rows["target"] == 1) | rows["active_in_window"]).all()
    kept = train[(train["target"] == 1) | train["active_in_window"]]
    assert len(calls[0]) == len(kept)
    assert final["metrics"]["train_rate"] == pytest.approx(np.average(kept["target"], weights=kept["weight"]))


def test_subset_fold_scores_match_a_direct_calculation():
    rng = np.random.default_rng(0)
    n = 400
    oof = pd.DataFrame({"target": rng.integers(0, 2, n), "pred": rng.random(n), "fold": rng.integers(1, 4, n),
                        "train_rate": rng.uniform(0.3, 0.6, n), "split_seed": np.repeat([1, 2], n // 2)})
    keep = rng.random(n) < 0.7
    got = subset_fold_scores(oof, keep)
    for s in (1, 2):
        g = oof[keep & (oof["split_seed"] == s)]
        want = fold_scores(g["target"], g["pred"], g["fold"], g["train_rate"])
        pd.testing.assert_frame_equal(got[got["split_seed"] == s].drop(columns="split_seed").reset_index(drop=True), want)


def test_min_sessions_20d_filters_only_on_pre_cutoff_activity():
    from src.validation import trainable
    df = pd.DataFrame({"target": [1, 0, 0, 1], "active_in_window": [False, True, False, False], "sessions_20d": [0, 2, 1, 3]})
    assert trainable(df, {"min_sessions_20d": 1}).tolist() == [False, True, True, True]
    assert trainable(df, {}).tolist() == [True] * 4
    assert trainable(df, {"stayers": "active", "min_sessions_20d": 1}).tolist() == [False, True, False, True]
