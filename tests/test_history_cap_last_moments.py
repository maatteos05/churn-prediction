"""History cap (decision 7) and the last_moments block."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src import config as C
from src.config import load_config, resolve_blocks
from src.data import load_events
from src.features import BLOCKS, build_features

CUTOFF = pd.Timestamp("2018-11-05")
ALL_BLOCKS = resolve_blocks("v3", add=[b for b in BLOCKS if b not in resolve_blocks("v3")])


def events(rows, cutoff=CUTOFF):
    """rows: (userId, days before the cutoff, page, sessionId)"""
    df = pd.DataFrame(rows, columns=["userId", "ago", "page", "sessionId"])
    df["time"] = cutoff - pd.to_timedelta(df.pop("ago"), unit="D")
    for col, value in [("gender", "M"), ("userAgent", "x"), ("length", 1.0), ("level", "free"),
                       ("artist", "a"), ("status", 200)]:
        df[col] = value
    df["registration"] = pd.Timestamp("2018-09-01")
    return df


def test_no_cap_and_a_huge_cap_give_identical_features(project):
    ev = load_events("train")
    pd.testing.assert_frame_equal(build_features(ev, CUTOFF, ALL_BLOCKS, cap_days=10_000),
                                  build_features(ev, CUTOFF, ALL_BLOCKS))


def test_cap_ignores_activity_before_the_window_but_keeps_every_user(project):
    ev = load_events("train")
    cap = 10
    before = ev["time"] <= CUTOFF - pd.Timedelta(days=cap)
    corrupted = ev.copy()
    old = before & (ev["page"] != C.CHURN_PAGE)  # eligibility still uses the full history
    corrupted["page"] = corrupted["page"].astype(object)
    corrupted.loc[old, "page"] = "Thumbs Down"
    corrupted.loc[old, "length"] = 1e9
    expected = build_features(ev, CUTOFF, ALL_BLOCKS, cap_days=cap)
    pd.testing.assert_frame_equal(build_features(corrupted, CUTOFF, ALL_BLOCKS, cap_days=cap), expected,
                                  check_categorical=False)
    assert expected.index.equals(build_features(ev, CUTOFF, ["profile"]).index)


def test_user_silent_in_the_capped_window_keeps_a_row_with_static_features():
    ev = events([(1, 25, "NextSong", 1), (2, 3, "NextSong", 2)])
    out = build_features(ev, CUTOFF, ["profile", "history_rates", "window_20d", "last_moments"], cap_days=20)
    assert out.index.tolist() == [1, 2]
    assert out.loc[1, "gender"] == "M" and out.loc[1, "tenure_days"] == pytest.approx((CUTOFF - pd.Timestamp("2018-09-01")).days)
    assert np.isnan(out.loc[1, "days_since_last_seen"]) and np.isnan(out.loc[1, "last_sess_events"])
    assert out.loc[1, "events_20d"] == 0
    assert out.loc[2, "days_since_last_seen"] == pytest.approx(3)


def test_last_moments_match_a_hand_computed_example():
    ev = events([
        (1, 5.0, "NextSong", 1),
        (1, 4.0, "Thumbs Down", 1),  # older session
        (1, 2.0, "NextSong", 2),  # last session: 2 days ago, 60 minutes long
        (1, 2.0 - 30 / 1440, "Roll Advert", 2),
        (1, 2.0 - 45 / 1440, "Settings", 2),
        (1, 2.0 - 60 / 1440, "NextSong", 2),
        (2, 1.0, "NextSong", 3),
    ])
    out = build_features(ev, CUTOFF, ["last_moments"])
    u = out.loc[1]
    assert u["last_sess_events"] == 4 and u["last_sess_songs"] == 2
    assert u["last_sess_min"] == pytest.approx(60)
    assert u["last_sess_ads"] == 1 and u["last_sess_thumbs_down"] == 0
    assert u["last_sess_friction"] == 2 and u["last_sess_friction_share"] == pytest.approx(0.5)
    assert u["last_sess_vs_avg_min"] == pytest.approx(60 / ((24 * 60 + 60) / 2 + 1))
    assert u["last20_share_nextsong"] == pytest.approx(3 / 6)
    assert u["last20_span_hr"] == pytest.approx((5.0 - (2.0 - 60 / 1440)) * 24)
    # last 3 events: Roll Advert, Settings, NextSong
    assert (u["last3_roll_advert"], u["last3_settings"], u["last3_thumbs_down"]) == (1, 1, 0)
    assert u["last3_triggers"] == 2
    assert out.loc[2, "last_sess_events"] == 1 and out.loc[2, "last_sess_min"] == 0


def test_last_events_ties_follow_file_order():
    ev = events([(1, 1.0, "NextSong", 1), (1, 1.0, "Thumbs Down", 1), (1, 1.0, "Downgrade", 1)])
    out = build_features(ev.iloc[::-1].reset_index(drop=True), CUTOFF, ["last_moments"])
    assert out.loc[1, "last3_triggers"] == 2  # same timestamps: order inside the block doesn't matter


@pytest.mark.parametrize("cap", [0, -5, 2.5, True, "30"])
def test_bad_history_cap_is_refused(tmp_path, cap):
    cfg = yaml.safe_load((C.ROOT / "configs" / "s4_lean_bag5_more_cutoffs.yaml").read_text())
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({**cfg, "history_cap_days": cap}))
    with pytest.raises(ValueError, match="history_cap_days"):
        load_config(path)


def test_history_cap_is_part_of_the_cache_name(project):
    from src.matrix import feature_matrices
    feature_matrices("train", ["2018-10-21"], ["profile"], "t", labels=True)
    feature_matrices("train", ["2018-10-21"], ["profile"], "t", labels=True, cap_days=15)
    names = sorted(p.name for p in C.PROCESSED.glob("*.parquet"))
    assert len(names) == 2 and sum("__cap15__" in n for n in names) == 1


def test_decayed_features_match_a_hand_computed_example():
    ev = events([(1, 3.0, "NextSong", 1), (1, 0.0, "NextSong", 1), (1, 0.0, "Thumbs Down", 1), (1, 6.0, "Home", 1)])
    out = build_features(ev, CUTOFF, ["decayed"]).loc[1]
    assert out["dec3_songs"] == pytest.approx(1 + 0.5)
    assert out["dec3_events"] == pytest.approx(1 + 0.5 + 1 + 0.25)
    assert out["dec3_thumbs_down_per_song"] == pytest.approx(1 / 2.5)
    assert out["dec10_songs"] == pytest.approx(1 + 0.5 ** 0.3)
    assert out["dec_momentum_songs"] == pytest.approx(1.5 / (1 + 0.5 ** 0.3 + 1))


def test_drop_features_removes_named_features_and_refuses_typos():
    from src.matrix import drop_features
    df = pd.DataFrame({"userId": ["1"], "a": [1], "b": [2]})
    assert list(drop_features(df, {"drop_features": ["a"]}).columns) == ["userId", "b"]
    assert list(drop_features(df, {}).columns) == ["userId", "a", "b"]
    for bad in (["typo"], ["userId"]):
        with pytest.raises(ValueError, match="unknown features"):
            drop_features(df, {"drop_features": bad})


def test_rhythm_matches_a_hand_computed_example():
    # session starts 10 h and 4 h before... in days: 3.0, 2.0, 0.5 -> gaps 24 h and 36 h; last event 0.5 d ago
    ev = events([(1, 3.0, "NextSong", 1), (1, 2.0, "NextSong", 2), (1, 0.5, "NextSong", 3), (2, 1.0, "NextSong", 4)])
    out = build_features(ev, CUTOFF, ["rhythm"])
    u = out.loc[1]
    assert u["gap_mean_hr"] == pytest.approx(30) and u["gap_median_hr"] == pytest.approx(30)
    assert u["gap_last_hr"] == pytest.approx(36)
    assert u["gap_last_vs_mean"] == pytest.approx(36 / 31)
    assert u["absence_vs_mean_gap"] == pytest.approx(12 / 31)
    assert u["absence_vs_max_gap"] == pytest.approx(12 / 37)
    assert np.isnan(out.loc[2, "gap_mean_hr"])  # one session: no gap


def test_plan_events_match_a_hand_computed_example():
    ev = events([(1, 10.0, "NextSong", 1), (1, 2.0, "Submit Upgrade", 2), (1, 1.0, "NextSong", 3), (2, 1.0, "NextSong", 4)])
    ev.loc[ev.index[2:3], "level"] = "paid"  # user 1 is paid from 1 day before the cutoff
    out = build_features(ev, CUTOFF, ["plan_events"])
    u = out.loc[1]
    assert u["hours_since_submit_upgrade"] == pytest.approx(48)
    assert u["hours_since_level_change"] == pytest.approx(24)
    assert u["level_changes_20d"] == 1 and u["upgraded_last_7d"] == 1
    assert u["paid_and_recent_upgrade_hr"] == pytest.approx(48)
    assert np.isnan(u["hours_since_submit_downgrade"])
    assert out.loc[2, "level_changes_20d"] == 0 and np.isnan(out.loc[2, "hours_since_level_change"])


def test_rhythm2_matches_a_hand_computed_example():
    # user 1: sessions at 20, 13, 6, 3 and 1 days ago (one event each, so 0-hour sessions); gaps 168, 168, 72, 48 h
    rows = [(1, d, "NextSong", i) for i, d in enumerate([20.0, 13.0, 6.0, 3.0, 1.0], 1)] + [(2, 1.0, "Home", 9)]
    out = build_features(events(rows), CUTOFF, ["rhythm2"])
    u = out.loc[1]
    assert u["gap_last3_vs_mean"] == pytest.approx(((168 + 72 + 48) / 3) / (456 / 4 + 1))
    assert u["songs_last3_vs_mean"] == pytest.approx(1 / 2)
    assert u["sess_dur_last_vs_mean"] == pytest.approx(0)
    # active days: 5 of ceil(20) observed days; last 7 days: 2 active (6 and 3... and 1 days ago -> 3 days)
    assert u["active_days_7d_vs_usual"] == pytest.approx((3 / 7) / (5 / 20 + 0.05))
    # weeks ago: 20d -> 2, 13d -> 1, 6/3/1d -> 0: 3 active weeks of ceil(20/7) = 3
    assert u["active_week_share"] == pytest.approx(1.0)
    assert np.isnan(out.loc[2, "gap_last3_vs_mean"]) and out.loc[2, "songs_last3_vs_mean"] == 0


def test_user_balance_gives_each_user_equal_total_weight(project):
    from src.matrix import load_dataset
    cfg = load_config(C.ROOT / "configs" / "s15_sh_rhythm.yaml")
    cfg["cutoffs"] = {"2018-10-11": 0.6, "2018-10-16": 0.6}
    plain, _ = load_dataset(cfg)
    balanced, _ = load_dataset({**cfg, "user_balance": True})
    totals = balanced.groupby("userId")["weight"].sum()
    assert totals.max() == pytest.approx(totals.min())  # equal snapshot weights -> equal user totals
    assert balanced["weight"].sum() == pytest.approx(plain["weight"].sum())


def test_self_trend_matches_a_hand_computed_example():
    # user 1: an old session with 10 songs, then 3 recent sessions with 1 song + 1 thumbs down each
    rows = [(1, 10.0, "NextSong", 1)] * 10 + [(1, 9.0, "Thumbs Up", 1)]
    for sid, d in [(2, 3.0), (3, 2.0), (4, 1.0)]:
        rows += [(1, d, "NextSong", sid), (1, d - 0.01, "Thumbs Down", sid)]
    rows += [(2, 1.0, "NextSong", 9)]
    out = build_features(events(rows), CUTOFF, ["self_trend"])
    u = out.loc[1]
    hist = 3 / (13 + 10)  # 3 thumbs down over 13 songs, with the +10 prior
    assert u["td_per_song_last3_minus_hist"] == pytest.approx((3 + hist * 10) / (3 + 10) - hist)
    assert u["sentiment_flip_hr"] == pytest.approx(9 * 24 - 0.99 * 24)
    assert np.isnan(out.loc[2, "sentiment_flip_hr"]) and out.loc[2, "td_per_song_last3_minus_hist"] == 0


def test_rank_features_ranks_within_each_snapshot():
    from src.matrix import rank_features
    df = pd.DataFrame({"userId": ["1", "2", "3", "4"], "cutoff": ["a", "a", "b", "b"],
                       "x": [10.0, 20.0, 1.0, np.nan], "y": [1, 2, 3, 4]})
    out = rank_features(df, {"rank_features": ["x"]}, by="cutoff")
    assert out["x"].tolist()[:3] == [0.5, 1.0, 1.0] and np.isnan(out["x"].iloc[3])
    assert out["y"].tolist() == [1, 2, 3, 4]  # not listed: untouched
    assert rank_features(df, {}) is df
    with pytest.raises(ValueError, match="cannot rank"):
        rank_features(df, {"rank_features": ["typo"]})


def test_rhythm3_matches_a_hand_computed_example():
    # user 1: session starts 10, 8, 7 and 2 days ago -> gaps 48, 24, 120 h; absence 48 h (last event 2 days ago)
    rows = [(1, d, "NextSong", i) for i, d in enumerate([10.0, 8.0, 7.0, 2.0], 1)] + [(2, 1.0, "NextSong", 9)]
    out = build_features(events(rows), CUTOFF, ["rhythm3"])
    u = out.loc[1]
    assert u["absence_gap_pct"] == pytest.approx(1 / 3)  # only the 24 h gap is shorter than 48 h
    assert u["n_gaps_longer_than_absence"] == 2  # 48 (equal) and 120
    assert u["mean_residual_gap_hr"] == pytest.approx((0 + 72) / 2)
    assert u["hour_regularity"] == pytest.approx(1.0)  # every session starts at the same clock time
    assert u["last_start_hour_dev"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(out.loc[2, "absence_gap_pct"]) and np.isnan(out.loc[2, "hour_regularity"])


def test_rhythm2b_matches_a_hand_computed_example():
    # user 1: 7 one-event sessions, days ago 30, 25, 20, 15, 10, 5, 1 -> gaps 120 h x5, then 96 h
    rows = [(1, d, "NextSong", i) for i, d in enumerate([30.0, 25.0, 20.0, 15.0, 10.0, 5.0, 1.0], 1)] + [(2, 1.0, "Home", 9)]
    out = build_features(events(rows), CUTOFF, ["rhythm2b"])
    u = out.loc[1]
    assert u["gap_last5_vs_mean"] == pytest.approx(((120 * 4 + 96) / 5) / ((120 * 5 + 96) / 6 + 1))
    assert u["songs_last5_vs_mean"] == pytest.approx(1 / 2)
    assert u["active_days_14d_vs_usual"] == pytest.approx((3 / 14) / (7 / 30 + 0.05))  # 10, 5, 1 days ago
    assert np.isnan(out.loc[2, "gap_last5_vs_mean"])


def test_rhythm2c_uses_the_longer_window():
    rows = [(1, d, "NextSong", i) for i, d in enumerate([30.0, 25.0, 20.0, 15.0, 10.0, 5.0, 1.0], 1)]
    out = build_features(events(rows), CUTOFF, ["rhythm2c"])
    assert list(out.columns) == ["sess_dur_last10_vs_mean", "songs_last10_vs_mean", "gap_last10_vs_mean", "active_days_21d_vs_usual"]
    assert np.isnan(out.loc[1, "gap_last10_vs_mean"])  # 6 gaps < 11 needed
    assert out.loc[1, "active_days_21d_vs_usual"] == pytest.approx((5 / 21) / (7 / 30 + 0.05))  # 20, 15, 10, 5, 1 days ago


def test_rhythm4_matches_a_hand_computed_example():
    # user 1 active on days 10, 9, 8 (streak 3), 5 (streak 1), 2, 1 (streak 2, current) before the cutoff
    rows = [(1, d + 0.5, "NextSong", i) for i, d in enumerate([10, 9, 8, 5, 2, 1], 1)] + [(2, 1.0, "NextSong", 9)]
    out = build_features(events(rows), CUTOFF, ["rhythm4"])
    u = out.loc[1]
    assert u["current_streak_days"] == 2 and u["mean_streak_days"] == pytest.approx(2.0)
    assert u["streak_vs_mean"] == pytest.approx(1.0)
    assert np.isnan(u["pace_last3_vs_mean"])  # one-event sessions have no session time
    assert out.loc[2, "current_streak_days"] == 1


def test_inactive_weight_scales_only_inactive_rows():
    from src.matrix import apply_inactive_weight
    df = pd.DataFrame({"sessions_20d": [0, 3, 0, 1], "weight": [0.6, 0.6, 1.0, 1.0]})
    out = apply_inactive_weight(df, {"inactive_weight": 0.3})
    assert np.allclose(out["weight"], [0.18, 0.6, 0.3, 1.0])
    assert apply_inactive_weight(df, {}) is df
