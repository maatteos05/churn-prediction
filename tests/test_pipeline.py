import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import models
from src.config import load_config
from src.experiment import run_experiment
from src.validation import balacc, best_threshold


@pytest.mark.parametrize("model", ["lgbm", "lgbm_two_stage", "xgb", "catboost", "logreg"])
def test_end_to_end(request, model):
    """One process per family: LightGBM and XGBoost load different libomp copies on this Mac and
    deadlock when both train in the same process. The timeout turns any new hang into a failure."""
    if os.environ.get("CHURN_TEST_FAMILY") != model:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"{__file__}::test_end_to_end[{model}]"],
            env={**os.environ, "CHURN_TEST_FAMILY": model}, cwd=C.ROOT, capture_output=True, text=True, timeout=120,
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return
    request.getfixturevalue("project")
    monkeypatch = request.getfixturevalue("monkeypatch")
    monkeypatch.setattr(models, "ROUNDS", 25)
    name = "s5_two_stage" if model == "lgbm_two_stage" else f"v3_{model}"
    cfg = load_config(C.ROOT / "configs" / f"{name}.yaml")
    tag = run_experiment({**cfg, "n_splits": 3, "split_seeds": [1, 2]}, "smoke")
    out = C.EXPERIMENTS / tag
    for name in ["config.yaml", "metrics.json", "notes.md", "oof_stacked.parquet", "test_stacked.parquet",
                 "oof_forward.parquet", "test_forward.parquet", "nov20_forward.parquet",
                 "folds_forward.csv", "test_final.parquet",
                 "folds_forward_oct31.csv", "oof_forward_oct31.parquet"]:
        assert (out / name).exists()
    folds = pd.read_csv(out / "folds_forward.csv")
    assert sorted(zip(folds["split_seed"], folds["fold"])) == [(s, k) for s in (1, 2) for k in (1, 2, 3)]
    forward = pd.read_parquet(out / "oof_forward.parquet")
    assert not forward.duplicated(["split_seed", "userId"]).any() and forward["train_rate"].between(0, 1).all()
    oof = pd.read_parquet(out / "oof_stacked.parquet")
    assert oof["pred"].between(0, 1).all()
    assert (oof.groupby("userId")["fold"].nunique() == 1).all()  # a user never spans folds
    assert pd.read_parquet(out / "test_stacked.parquet")["pred"].between(0, 1).all()
    assert pd.read_csv(C.SCOREBOARD)["tag"].tolist() == ["smoke"]
    with pytest.raises(FileExistsError):
        run_experiment(cfg, "smoke")


def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 300), rng.random(300).round(2)  # rounding forces tied scores
    t = best_threshold(y, p)
    assert balacc(y, p >= t) == pytest.approx(max(balacc(y, p >= u) for u in np.unique(p)))
