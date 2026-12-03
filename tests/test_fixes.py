"""One regression test per migration fix."""
import inspect

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import models, submission
from src.config import load_config
from src.data import load_events
from src.features import build_features
from src.matrix import load_dataset
from src.models import catboost_frame


def test_tied_last_page_follows_file_order(project):
    """Events sharing a user's last timestamp: the last one in the file is the last page."""
    ev = load_events("train")
    cutoff = pd.Timestamp("2018-11-05")
    obs = ev[ev["time"] <= cutoff]
    tied = obs.loc[obs.groupby("userId")["time"].idxmax()]
    extra = pd.concat([tied.assign(page=p) for p in ["Help", "Settings", "Home"]])
    ev = pd.concat([ev.astype({"page": object}), extra.astype({"page": object})], ignore_index=True)
    last = build_features(ev, cutoff, ["profile"])["last_page"]
    assert (last == "Home").all()


def test_logged_out_user_is_zero_and_takes_no_quantile_slot(project, monkeypatch):
    ids = [C.LOGGED_OUT_USER, "11", "12", "13", "14"]
    pred = np.array([0.99, 0.9, 0.8, 0.2, 0.1])
    monkeypatch.setattr(submission, "N_ROWS", len(ids))
    pd.DataFrame({"id": ids[::-1], "target": 0}).to_csv(C.RAW / submission.TEMPLATE, index=False)

    flags = submission.quantile_flags(ids, pred, 0.5)
    assert flags.tolist() == [0, 1, 1, 0, 0]
    sub = submission.build_submission(ids, submission.raw_threshold_flags(pred, 0.5))
    assert sub["id"].tolist() == ids[::-1]  # template order, required row kept
    assert sub.set_index("id")["target"].to_dict() == {C.LOGGED_OUT_USER: 0, "11": 1, "12": 1, "13": 0, "14": 0}


def test_logged_out_user_is_never_trained_on(project):
    raw = pd.read_parquet(C.RAW / "train.parquet")
    raw["userId"] = raw["userId"].replace(raw["userId"].iloc[0], C.LOGGED_OUT_USER)
    raw.to_parquet(C.RAW / "train.parquet")
    train, test = load_dataset(load_config(C.ROOT / "configs" / "v3_lgbm.yaml"))
    assert C.LOGGED_OUT_USER not in set(train["userId"])


def test_real_template_gives_a_valid_submission():
    """Uses the committed template, so a wrong filename or format fails here."""
    ids = pd.read_csv(C.RAW / submission.TEMPLATE, dtype={"id": str})["id"]
    sub = submission.build_submission(ids[::-1], np.ones(len(ids), dtype=int))
    assert sub["id"].tolist() == ids.tolist()
    assert sub["target"].sum() == submission.N_ROWS - 1  # all but the pseudo-user


def test_catboost_missing_categories_become_an_explicit_level():
    X = pd.DataFrame({"c": pd.Categorical(["a", None, "b"]), "x": [1.0, np.nan, 2.0]})
    out = catboost_frame(X)
    assert out["c"].tolist() == ["a", "MISSING", "b"]
    assert all(type(v) is str for v in out["c"])
    assert np.isnan(out["x"].iloc[1])  # numeric NaN is left for CatBoost
    assert X["c"].isna().sum() == 1  # the input is not modified


@pytest.mark.parametrize("family", ["lgbm", "xgb", "catboost"])
def test_rounds_come_from_a_user_disjoint_inner_split(monkeypatch, family):
    calls = []

    def fake_fit(X, y, w, seed, params, valid=None, rounds=None):
        calls.append((X, valid, rounds))
        return models.Fitted(lambda Z: np.zeros(len(Z)), None, 17 if valid else rounds)

    monkeypatch.setitem(models.FAMILIES, family, fake_fit)
    groups = np.repeat(np.arange(100), 5)  # 5 snapshots per user
    X, y = pd.DataFrame({"x": np.arange(500.0)}), (groups % 10 == 0).astype(int)
    fitted = models.fit_model(family, X, y, np.ones(500), groups, 0, {})

    (probe_X, valid, _), (final_X, final_valid, rounds) = calls
    fit_rows, stop_rows = set(probe_X.index), set(valid[0].index)
    assert not set(groups[list(fit_rows)]) & set(groups[list(stop_rows)])  # no shared users
    assert fit_rows | stop_rows == set(X.index)
    assert len(final_X) == len(X) and final_valid is None and rounds == 17
    assert fitted.best_iteration == 17
    assert "valid" not in inspect.signature(models.fit_model).parameters


def test_scoreboard_accepts_a_second_row(project):
    """Windows regression: Path.rename refused to overwrite the existing scoreboard."""
    from src.experiment import append_row
    append_row({"tag": "a", "x": 1})
    append_row({"tag": "b", "x": 2})
    assert pd.read_csv(C.SCOREBOARD)["tag"].tolist() == ["a", "b"]
