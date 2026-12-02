"""Memory-conscious event loading and label construction."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config as C

EVENT_COLUMNS = [
    "userId", "time", "page", "sessionId", "length", "status",
    "level", "gender", "registration", "artist", "userAgent",
]
DICT_COLUMNS = ["page", "level", "gender", "artist", "userAgent"]


def load_events(split: str, columns=None) -> pd.DataFrame:
    """Load `train` or `test` in file order. Text columns become categoricals, userId becomes an int."""
    columns = columns or EVENT_COLUMNS
    df = pq.read_table(
        C.RAW / f"{split}.parquet", columns=columns,
        read_dictionary=[c for c in DICT_COLUMNS if c in columns],
    ).to_pandas(split_blocks=True, self_destruct=True)
    df = df.reset_index(drop=True)
    ids = df["userId"].drop_duplicates()
    if not (ids.astype("int64").astype(str) == ids).all():
        raise ValueError("userId does not survive the str -> int -> str round trip")
    df["userId"] = df["userId"].astype("int64")
    return df


def all_users(split: str) -> np.ndarray:
    """Every real userId in a split (strings, sorted), without loading the events."""
    ids = pq.read_table(C.RAW / f"{split}.parquet", columns=["userId"], read_dictionary=["userId"])
    ids = np.array(sorted(ids["userId"].unique().to_pylist()))
    return ids[is_real_user(ids)]


def is_real_user(user_ids) -> np.ndarray:
    """False for the logged-out pseudo-user. Use it for training and for any test-set statistic."""
    return np.asarray(pd.Index(user_ids).astype(str) != C.LOGGED_OUT_USER)


def churn_times(events: pd.DataFrame) -> pd.Series:
    """First cancellation time per user."""
    return events.loc[events["page"] == C.CHURN_PAGE].groupby("userId")["time"].min()


def active_in_window(events: pd.DataFrame, user_ids, cutoff) -> pd.Series:
    """True if the user has any event in (cutoff, cutoff + 10 days], the label window. Churners always do.

    It looks into the future like the label, so it is never a feature (see matrix.META).
    """
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=C.HORIZON_DAYS)
    inside = events.loc[(events["time"] > cutoff) & (events["time"] <= end), "userId"].unique()
    return pd.Series(pd.Index(user_ids).isin(inside), index=user_ids)


def make_labels(churn: pd.Series, user_ids, cutoff) -> pd.Series:
    """1 if the user cancels in (cutoff, cutoff + 10 days]."""
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=C.HORIZON_DAYS)
    positives = churn.index[(churn > cutoff) & (churn <= end)]
    return pd.Series(pd.Index(user_ids).isin(positives).astype("int8"), index=user_ids)
