"""Submission building and format checks. Nothing in the pipeline calls this automatically."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

N_ROWS = 2904
TEMPLATE = "sample_submission.csv"


def raw_threshold_flags(test_pred, threshold) -> np.ndarray:
    """Primary mode: a score threshold chosen on validation predictions."""
    return (np.asarray(test_pred) >= threshold).astype(int)


def quantile_flags(test_pred, share) -> np.ndarray:
    """Secondary mode: flag exactly the top `share` of test users."""
    p = np.asarray(test_pred)
    flags = np.zeros(len(p), dtype=int)
    flags[np.argsort(-p, kind="stable")[: int(round(share * len(p)))]] = 1
    return flags


def build_submission(user_ids, flags) -> pd.DataFrame:
    template = pd.read_csv(C.RAW / TEMPLATE, dtype={"id": str})
    pred = pd.Series(np.asarray(flags), index=pd.Index(user_ids).astype(str))
    sub = template[["id"]].assign(target=template["id"].map(pred))
    if sub["target"].isna().any():
        raise ValueError(f"no prediction for ids {sub.loc[sub['target'].isna(), 'id'].tolist()[:5]}")
    sub["target"] = sub["target"].astype(int)
    check_format(sub, template)
    return sub


def check_format(sub: pd.DataFrame, template: pd.DataFrame):
    assert list(sub.columns) == ["id", "target"], "wrong header"
    assert len(sub) == N_ROWS, f"expected {N_ROWS} rows, got {len(sub)}"
    assert sub["id"].tolist() == template["id"].tolist(), "ids or order differ from the template"
    assert not sub.isna().any().any(), "NaN values"
    assert pd.api.types.is_integer_dtype(sub["target"]), "target is not an integer"
    assert sub["target"].isin([0, 1]).all(), "target is not 0/1"


def write_submission(sub: pd.DataFrame, path):
    path = Path(path)
    with path.open("x") as f:  # "x" refuses to overwrite
        sub.to_csv(f, index=False)
