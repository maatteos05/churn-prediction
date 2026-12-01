import numpy as np
import pandas as pd
import pytest

from src.data import load_events
from src.features import build_features
from src.features import listening as L

CUTOFF = pd.Timestamp("2018-11-10")


def events(rows):
    """rows: (userId, seconds before the cutoff, page, sessionId, length)"""
    df = pd.DataFrame(rows, columns=["userId", "ago", "page", "sessionId", "length"])
    df["time"] = CUTOFF - pd.to_timedelta(df.pop("ago"), unit="s")
    for col, value in [("gender", "M"), ("userAgent", "x"), ("level", "paid")]:
        df[col] = value
    df["registration"] = pd.Timestamp("2018-09-01")
    return df


DAY = 86400


def example(last_gap=50):
    return events([
        (1, 30 * DAY, "NextSong", 1, 100.0),  # full play, but more than 20 days ago
        (1, 30 * DAY - 100, "Home", 1, np.nan),
        (1, 5000, "NextSong", 2, 200.0),  # 40 s / 200 s: skip
        (1, 4960, "NextSong", 2, 200.0),  # 170 s / 200 s: full play, exactly at the 0.85 limit
        (1, 4790, "NextSong", 2, 200.0),  # 100 s / 200 s: exactly 0.5, so neither
        (1, 4690, "NextSong", 2, 100.0),  # 300 s / 100 s: above 2, so not valid
        (1, 4390, "NextSong", 2, 100.0),  # last event of session 2: the next one is in session 3
        (1, 4380, "Home", 3, np.nan),
        (1, last_gap, "NextSong", 4, 100.0),  # its next event comes after the cutoff
        (1, last_gap - 60, "Home", 4, np.nan),
        (2, 100, "Home", 5, np.nan),  # no songs
    ])


def test_features_match_a_hand_computed_example():
    out = build_features(example(), CUTOFF, ["listening"])
    s, f = L.SKIP_AVERAGE, L.FULL_PLAY_AVERAGE
    u = out.loc[1]  # valid songs: 3 in the window, 4 in total
    assert u["skip_rate_20d"] == pytest.approx(1 / 3)
    assert u["full_play_rate_20d"] == pytest.approx(1 / 3)
    assert u["skip_rate_full"] == pytest.approx((1 + 50 * s) / 54)
    assert u["full_play_rate_full"] == pytest.approx((2 + 50 * f) / 54)
    quiet = out.loc[2]
    assert np.isnan(quiet["skip_rate_20d"]) and np.isnan(quiet["full_play_rate_20d"])
    assert quiet["skip_rate_full"] == pytest.approx(s) and quiet["full_play_rate_full"] == pytest.approx(f)
    assert out.shape == (2, 4)


def test_next_event_counts_only_up_to_the_cutoff():
    """Same last song: its next event is 60 s later, after the cutoff (50 s before it) or exactly at it."""
    after = build_features(example(50), CUTOFF, ["listening"])
    at = build_features(example(60), CUTOFF, ["listening"])
    assert after.loc[1, "skip_rate_20d"] == pytest.approx(1 / 3)
    assert at.loc[1, "skip_rate_20d"] == pytest.approx(1 / 4)  # 60 s / 100 s is valid, but neither kind


def test_averages_ignore_everything_after_oct_11(project):
    ev = load_events("train", ["userId", "time", "page", "sessionId", "length"])
    expected = L.estimate_averages(ev[ev["time"] <= L.AVERAGES_UNTIL])
    later = ev.copy()
    later.loc[later["time"] > L.AVERAGES_UNTIL, "length"] = 1e9  # would turn every later song into a skip
    assert L.estimate_averages(ev) == expected == L.estimate_averages(later)
