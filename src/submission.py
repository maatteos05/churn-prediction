"""Submission building and format checks. Nothing in the pipeline calls this automatically."""
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.data import is_real_user

N_ROWS = 2904
TEMPLATE = "example_submission.csv"


def raw_threshold_flags(test_pred, threshold) -> np.ndarray:
    """Primary mode: a score threshold chosen on validation predictions."""
    return (np.asarray(test_pred) >= threshold).astype(int)


def quantile_flags(user_ids, test_pred, share) -> np.ndarray:
    """Secondary mode: flag exactly the top `share` of real test users (the pseudo-user takes no slot)."""
    real = is_real_user(user_ids)
    p = np.where(real, np.asarray(test_pred, dtype=float), -np.inf)
    flags = np.zeros(len(p), dtype=int)
    flags[np.argsort(-p, kind="stable")[: int(round(share * real.sum()))]] = 1
    return flags


def build_submission(user_ids, flags) -> pd.DataFrame:
    template = pd.read_csv(C.RAW / TEMPLATE, dtype={"id": str})
    pred = pd.Series(np.asarray(flags), index=pd.Index(user_ids).astype(str))
    sub = template[["id"]].assign(target=template["id"].map(pred))
    if sub["target"].isna().any():
        raise ValueError(f"no prediction for ids {sub.loc[sub['target'].isna(), 'id'].tolist()[:5]}")
    sub["target"] = sub["target"].astype(int)
    sub.loc[~is_real_user(sub["id"]), "target"] = 0  # logged-out pseudo-user: explicit rule, row kept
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
    # "x" refuses to overwrite. newline="" and "\n" line ends: in Windows text mode, pandas' "\r\n"
    # became "\r\r\n" (Dec 3 bug: Kaggle rejected those files).
    with path.open("x", newline="") as f:
        sub.to_csv(f, index=False, lineterminator="\n")
    data = path.read_bytes()
    if b"\r" in data or not data.startswith(b"id,target\n"):
        raise ValueError(f"{path}: unexpected bytes in the written file")


def record_submission(sub: pd.DataFrame, tag: str, mode: str, forward: dict, version_only: bool = False) -> Path:
    """Save submissions/<date>_<tag>_<mode>.csv, copy it to latest.csv and
    submission.csv (the filename Kaggle requires), and add a row to log.csv.

    version_only: save submissions/versions/<tag>_<mode>.csv instead and leave latest.csv and
    submission.csv untouched. One file per model version, to be uploaded and scored by the user.

    `forward` holds the experiment's forward-split metrics. BalAcc is the one at the training churn rate,
    because that is the threshold used. The user fills in public_lb, so existing rows are kept as text.
    """
    check_format(sub, pd.read_csv(C.RAW / TEMPLATE, dtype={"id": str}))
    folder = C.SUBMISSIONS / "versions" if version_only else C.SUBMISSIONS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (f"{tag}_{mode}.csv" if version_only else f"{date.today().isoformat()}_{tag}_{mode}.csv")
    write_submission(sub, path)
    if not version_only:
        for copy in ("latest.csv", "submission.csv"):  # overwritten each time
            shutil.copyfile(path, C.SUBMISSIONS / copy)
    pm = lambda m: f"{forward[f'{m}_mean']:.4f} ± {forward[f'{m}_std']:.4f}"
    row = pd.DataFrame([{
        "filename": path.relative_to(C.SUBMISSIONS).as_posix(), "exp_tag": tag, "forward_auc": pm("auc"), "forward_balacc": pm("balacc_prior"),
        "test_flagged_share": f"{sub.loc[is_real_user(sub['id']), 'target'].mean():.4f}", "public_lb": "",
    }])
    log = C.SUBMISSIONS / "log.csv"
    if log.exists():
        row = pd.concat([pd.read_csv(log, dtype=str, keep_default_na=False), row], ignore_index=True)
    row.to_csv(log, index=False)
    return path
