import pandas as pd
import pytest

from src import config as C
from src.config import resolve_blocks
from src.data import churn_times, load_events, make_labels
from src.features import BLOCKS, build_features

CUTOFF = pd.Timestamp("2018-11-05")
ALL_BLOCKS = resolve_blocks("v3", add=[b for b in BLOCKS if b not in resolve_blocks("v3")])


def test_future_events_never_change_features(project):
    ev = load_events("train")
    expected = build_features(ev[ev["time"] <= CUTOFF], CUTOFF, ALL_BLOCKS)
    future = ev["time"] > CUTOFF
    assert future.any()
    corrupted = ev.copy()
    corrupted.loc[future, "page"] = "Thumbs Down"
    corrupted.loc[future, "length"] = 1e9
    corrupted.loc[future, "status"] = 404
    for variant in (ev, corrupted):
        pd.testing.assert_frame_equal(build_features(variant, CUTOFF, ALL_BLOCKS), expected)


def test_earlier_churners_excluded_and_later_churners_kept(project):
    ev = load_events("train")
    churn = churn_times(ev)
    users = build_features(ev, CUTOFF, ["plan_switches"]).index
    assert not set(churn.index[churn <= CUTOFF]) & set(users)
    assert set(churn.index[churn > CUTOFF]) <= set(users)


def test_label_window_boundaries():
    d = pd.Timedelta(days=10)
    s = pd.Timedelta(seconds=1)
    churn = pd.Series({1: CUTOFF, 2: CUTOFF + s, 3: CUTOFF + d, 4: CUTOFF + d + s})
    assert make_labels(churn, [1, 2, 3, 4, 5], CUTOFF).tolist() == [0, 1, 1, 0, 0]


def test_unobserved_label_window_is_refused(project):
    from src.matrix import feature_matrices
    with pytest.raises(ValueError, match="not fully observed"):
        feature_matrices("train", ["2018-11-11"], ["plan_switches"], "t", labels=True)


@pytest.mark.parametrize("block", sorted(BLOCKS))
def test_each_block_is_independent(project, block):
    """Dropping a block must not change any other feature, so ablations are clean."""
    ev = load_events("train")
    full = build_features(ev, CUTOFF, ALL_BLOCKS)
    rest = build_features(ev, CUTOFF, [b for b in ALL_BLOCKS if b != block])
    pd.testing.assert_frame_equal(rest, full[rest.columns])
    assert len(full.columns) > len(rest.columns)


def test_unknown_block_is_refused():
    with pytest.raises(ValueError):
        resolve_blocks("v3", drop=["typo"])
