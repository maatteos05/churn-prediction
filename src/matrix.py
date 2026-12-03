"""Build, cache and stack feature matrices."""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import active_in_window, churn_times, is_real_user, load_events, make_labels
from src.exposure import window_exposure
from src.features import build_features

META = ["userId", "cutoff", "weight", "target", "exposure", "active_in_window"]  # never features; they use the label window


def _cache_key(split, blocks) -> str:
    """Hash of everything that can change a matrix: feature code, loading code, constants, blocks, raw file."""
    h = hashlib.sha256()
    code = sorted((C.ROOT / "src" / "features").glob("*.py"))
    for path in code + [C.ROOT / "src" / "exposure.py", C.ROOT / "src" / "data.py", C.ROOT / "src" / "config.py", C.ROOT / "src" / "matrix.py"]:
        h.update(path.name.encode() + path.read_bytes())
    raw = (C.RAW / f"{split}.parquet").stat()
    h.update(json.dumps([split, list(blocks), raw.st_size, raw.st_mtime_ns]).encode())
    return h.hexdigest()[:12]


def feature_matrices(split: str, cutoffs, blocks, set_name: str, labels: bool, cap_days=None) -> dict:
    """{cutoff: matrix}. One cached file per cutoff, so any schedule can reuse them.

    Raw events are loaded once, and only if at least one cutoff is missing from the cache.
    """
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    key, events, churn, out = _cache_key(split, blocks), None, None, {}
    for cutoff in cutoffs:
        tag = ("labeled" if labels else "unlabeled") + ("" if cap_days is None else f"__cap{cap_days}")
        path = C.PROCESSED / f"{set_name}__{split}__{cutoff}__{tag}__{key}.parquet"
        if not path.exists():
            if events is None:
                events = load_events(split)
                churn = churn_times(events)
            m = build_features(events, cutoff, blocks, cap_days)
            if labels:
                end = pd.Timestamp(cutoff) + pd.Timedelta(days=C.HORIZON_DAYS)
                if end > C.TEST_CUTOFF:
                    raise ValueError(f"labels for {cutoff} are not fully observed (window ends {end})")
                m["target"] = make_labels(churn, m.index, cutoff)
                m["exposure"] = window_exposure(events, m.index, cutoff)
                m["active_in_window"] = active_in_window(events, m.index, cutoff)
            m.index = m.index.astype(str)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")  # jobs building the same file can't collide
            m.reset_index(names="userId").to_parquet(tmp)
            try:
                tmp.replace(path)  # replace overwrites on every OS (rename fails on Windows)
            except PermissionError:
                # Windows refuses to replace a file another run has open. That run built the same
                # file (same cache key, deterministic content), so keep it and drop this copy.
                if not path.exists():
                    raise
                tmp.unlink()
        out[cutoff] = _read_retrying(path)
    return out


def _read_retrying(path, attempts=6):
    """On the cluster's NFS, a read can hit "stale file handle" while another job replaces the same
    cache file (with identical content). Retry after a short wait instead of failing the job."""
    for i in range(attempts):
        try:
            return pd.read_parquet(path)
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(5 * (i + 1))


def load_dataset(cfg: dict):
    """Stacked train snapshots and the Nov-20 test matrix, with shared category levels."""
    name = cfg["feature_set"]
    cap = cfg.get("history_cap_days")
    snaps = feature_matrices("train", list(cfg["cutoffs"]), cfg["blocks"], name, labels=True, cap_days=cap)
    frames = [m.assign(cutoff=pd.Timestamp(c), weight=cfg["cutoffs"][c]) for c, m in snaps.items()]
    train = pd.concat(frames, ignore_index=True)
    train = train[is_real_user(train["userId"])].reset_index(drop=True)
    if cfg.get("user_balance"):
        # each user's rows share one unit of weight (times the snapshot weights' mean), so long-lived
        # stayers with many snapshots don't dominate; test has one row per user. The threshold uses
        # these same weights, so it stays consistent with the model.
        n = train.groupby("userId")["userId"].transform("size")
        train["weight"] = train["weight"] / n * (len(train) / train["userId"].nunique())
    train = apply_inactive_weight(train, cfg)
    day = str(C.TEST_CUTOFF.date())
    test = feature_matrices("test", [day], cfg["blocks"], name, labels=False, cap_days=cap)[day]
    train, test = drop_features(train, cfg), drop_features(test, cfg)
    train, test = rank_features(train, cfg, by="cutoff"), rank_features(test, cfg)
    for col in [c for c in C.CATEGORICALS if c in train]:
        levels = sorted(set(train[col].dropna()) | set(test[col].dropna()))
        train[col] = pd.Categorical(train[col], categories=levels)
        test[col] = pd.Categorical(test[col], categories=levels)
    return train, test


def load_train_at_test_cutoff(cfg: dict, like: pd.DataFrame) -> pd.DataFrame:
    """Unlabeled train users at the Nov-20 cutoff, with the category levels of `like`.

    Same dates and history length as test. Never train on it: its labels are unknown.
    """
    day = str(C.TEST_CUTOFF.date())
    out = feature_matrices("train", [day], cfg["blocks"], cfg["feature_set"], labels=False,
                           cap_days=cfg.get("history_cap_days"))[day]
    out = drop_features(out[is_real_user(out["userId"])].reset_index(drop=True), cfg)
    out = rank_features(out, cfg)
    for col in like.select_dtypes("category"):
        out[col] = pd.Categorical(out[col], categories=like[col].cat.categories)
    return out


def apply_inactive_weight(train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Optional (`inactive_weight`): multiply the weight of rows with no session in the 20 days before the
    snapshot (pre-cutoff information only). The threshold uses these same weights, so it stays consistent."""
    if cfg.get("inactive_weight") is None:
        return train
    train = train.copy()
    train.loc[train["sessions_20d"] == 0, "weight"] *= float(cfg["inactive_weight"])
    return train


def rank_features(df: pd.DataFrame, cfg: dict, by=None) -> pd.DataFrame:
    """Optional (`rank_features`: "all" or a list of names): replace features by their percentile rank among
    the real users of the same snapshot (train: each cutoff; test and the Nov-20 placebo: their one date).
    Idea: a feature's meaning is often relative to the population at that date (history length grows from
    20 to 50 days between snapshots and test). NaN stays NaN; the logged-out pseudo-user is not ranked."""
    names = cfg.get("rank_features")
    if not names:
        return df
    numeric = [c for c in df.columns if c not in META and c not in C.CATEGORICALS and pd.api.types.is_numeric_dtype(df[c])]
    cols = numeric if names == "all" else list(names)
    unknown = [c for c in cols if c not in numeric]
    if unknown:
        raise ValueError(f"cannot rank unknown or non-numeric features: {unknown}")
    df = df.copy()
    real = is_real_user(df["userId"])
    part = df.loc[real, cols]
    ranked = part.groupby(df.loc[real, by]).rank(pct=True) if by else part.rank(pct=True)
    df[cols] = df[cols].astype(float)
    df.loc[real, cols] = ranked
    df.loc[~real, cols] = np.nan
    return df


def drop_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Remove single features named in the config (`drop_features`). Unknown names raise, so a typo can't
    silently keep a feature."""
    names = cfg.get("drop_features") or []
    unknown = [n for n in names if n not in df.columns or n in META]
    if unknown:
        raise ValueError(f"cannot drop unknown features: {unknown}")
    return df.drop(columns=names)


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in META]


def check_matrix(df: pd.DataFrame):
    num = df[feature_columns(df)].select_dtypes("number")
    if np.isinf(num.to_numpy(dtype=float)).any():
        raise ValueError("infinite feature values")
