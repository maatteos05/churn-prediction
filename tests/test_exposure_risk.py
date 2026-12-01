import numpy as np
import pandas as pd
import pytest

from src.data import load_events
from src.features import build_features
from src.features import exposure_risk as E

CUTOFF = pd.Timestamp("2018-11-10")


def events(rows):
    """rows: (userId, days before the cutoff, page, level, sessionId)"""
    df = pd.DataFrame(rows, columns=["userId", "ago", "page", "level", "sessionId"])
    df["time"] = CUTOFF - pd.to_timedelta(df.pop("ago"), unit="D")
    for col, value in [("gender", "M"), ("userAgent", "x"), ("length", 1.0)]:
        df[col] = value
    df["registration"] = pd.Timestamp("2018-09-01")
    return df


def test_features_match_a_hand_computed_example():
    out = build_features(events([
        (1, 40, "NextSong", "free", 1),  # first event: 40 observed days
        (1, 30, "Settings", "free", 2),  # outside the 20-day window
        (1, 20, "Thumbs Down", "paid", 3),  # exactly 20 days ago: also outside
        (1, 10, "Roll Advert", "paid", 4),
        (1, 10, "Downgrade", "paid", 4),
        (1, 5, "Downgrade", "free", 5),  # pair without a rate: no risk
        (1, 5, "Thumbs Up", "free", 5),
        (2, 0.25, "NextSong", "free", 6),  # under a day of history: 1 observed day, no risky page
    ]), CUTOFF, ["exposure_risk"])
    ad, down, sett, td = (E.RATES[k] for k in [("Roll Advert", "paid"), ("Downgrade", "paid"),
                                               ("Settings", "free"), ("Thumbs Down", "paid")])
    u = out.loc[1]
    assert u["risk_20d_per_day"] == pytest.approx((ad + down) / 20)
    assert u["risk_full_per_day"] == pytest.approx((ad + down + sett + td) / 40)
    assert u["risk_per_session_20d"] == pytest.approx((ad + down) / 2)  # sessions 4 and 5
    assert u["paid_ads_20d_per_day"] == pytest.approx(1 / 20)
    for h in (5, 10):
        decayed = (ad + down) * 0.5 ** (10 / h) + td * 0.5 ** (20 / h) + sett * 0.5 ** (30 / h)
        assert u[f"risk_ewma_{h}d"] == pytest.approx(decayed * np.log(2) / h / (1 - 0.5 ** (40 / h)))
    b, a = E.THUMBS_DOWN_SHARE, E.THUMBS_UP_PER_SONG
    dissat = (1 + 20 * b) / (2 + 20)
    assert u["dissat_shrunk"] == pytest.approx(dissat)
    assert u["thumbs_up_per_song_shrunk"] == pytest.approx((1 + 100 * a) / (1 + 100))
    assert u["risk_20d_x_dissat"] == pytest.approx((ad + down) / 20 * dissat / b)
    assert u["risk_ewma_10d_x_dissat"] == pytest.approx(u["risk_ewma_10d"] * dissat / b)

    assert out.shape == (2, 10) and np.isfinite(out.to_numpy()).all()
    assert (out.loc[2].filter(like="risk") == 0).all() and out.loc[2, "dissat_shrunk"] == pytest.approx(b)


def test_constants_ignore_everything_after_oct_11(project):
    ev = load_events("train", ["userId", "time", "page", "level"])
    early = ev[ev["time"] <= E.RATES_UNTIL]
    expected = E.estimate_constants(early)
    later = ev.copy()
    later["page"] = later["page"].astype(object)
    later.loc[later["time"] > E.RATES_UNTIL, "page"] = "Cancel"  # would raise every rate if it were used
    assert E.estimate_constants(ev) == expected == E.estimate_constants(later)


def test_rate_is_the_chance_that_the_same_users_next_event_is_cancel():
    start = pd.Timestamp("2018-10-02")
    rows = [(1, "Settings", "paid"), (2, "Cancel", "paid"), (1, "Cancel", "paid"),  # 1 cancels right after Settings
            (3, "Settings", "paid"), (3, "Home", "paid"), (3, "Cancel", "paid"),  # 3 doesn't
            (4, "Thumbs Up", "free"), (4, "Thumbs Down", "free"), (4, "NextSong", "free")]
    ev = pd.DataFrame(rows, columns=["userId", "page", "level"])
    ev["time"] = start + pd.to_timedelta(np.arange(len(ev)), unit="min")
    out = E.estimate_constants(ev)
    assert out["RATES"] == {("Settings", "paid"): 0.5, ("Thumbs Down", "free"): 0.0}
    assert out["THUMBS_DOWN_SHARE"] == 0.5 and out["THUMBS_UP_PER_SONG"] == 1.0
