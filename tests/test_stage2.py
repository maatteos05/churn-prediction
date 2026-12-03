import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import submission
from src.blending import percentile_blend_folds, probability_blend_folds
from src.compare import paired, promoted


def folds(auc, balacc):
    return pd.DataFrame({"split_seed": [1, 1, 2, 2], "fold": [1, 2, 1, 2], "auc": auc, "b": balacc})


def test_paired_comparison_matches_folds_and_needs_both_metrics():
    base = folds([0.70, 0.80, 0.70, 0.80], [0.6, 0.7, 0.6, 0.7])  # folds differ a lot from each other
    better = folds([0.71, 0.812, 0.71, 0.812], [0.61, 0.712, 0.61, 0.712])  # but the gain is steady
    shuffled = better.sample(frac=1, random_state=0)
    res = paired(shuffled, base, "auc")
    assert res["mean_diff"] == pytest.approx(0.011) and res["folds_better"] == 4 and res["beats_noise"]
    assert promoted(shuffled, base, "b")
    assert not promoted(better.assign(b=base["b"]), base, "b")  # AUC alone is not enough
    with pytest.raises(ValueError, match="same split seeds"):
        paired(better.iloc[:3], base, "auc")


def make_oof(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.1).astype(int)
    score = lambda: 1 / (1 + np.exp(-(y * 1.5 - 2.5 + rng.normal(size=n))))
    return pd.DataFrame({"target": y, "fold": np.arange(n) % 5 + 1, "train_rate": 0.1, "a": score(), "b": score()})


def test_held_out_labels_only_affect_the_held_out_score():
    """Changing one fold's labels must not change which of its users are flagged."""
    oof = make_oof()
    changed = oof.copy()
    held = changed["fold"] == 1
    changed.loc[held, "target"] = 1 - changed.loc[held, "target"]
    for f, share in [(percentile_blend_folds, "flagged_nested"), (probability_blend_folds, "flagged_prior")]:
        one, two = f(oof, ["a", "b"]).set_index("fold"), f(changed, ["a", "b"]).set_index("fold")
        assert one.loc[1, share] == two.loc[1, share]
        assert one.loc[1, "auc"] != two.loc[1, "auc"]


def test_percentile_blend_of_one_model_equals_its_nested_threshold():
    oof = make_oof(1)
    cols = ["auc", "balacc_nested", "flagged_nested"]
    pct = percentile_blend_folds(oof, ["a"])
    raw = probability_blend_folds(oof, ["a"])
    # the AUC can differ slightly: held-out scores between two reference scores become ties
    pd.testing.assert_frame_equal(pct[cols[1:]], raw[cols[1:]])
    assert np.allclose(pct["auc"], raw["auc"], atol=0.005)


def test_submission_log_keeps_lb_scores_and_never_overwrites(project, monkeypatch):
    ids = [C.LOGGED_OUT_USER, "11", "12", "13"]
    monkeypatch.setattr(submission, "N_ROWS", len(ids))
    monkeypatch.setattr(C, "SUBMISSIONS", project / "submissions")
    pd.DataFrame({"id": ids, "target": 0}).to_csv(C.RAW / submission.TEMPLATE, index=False)
    sub = submission.build_submission(ids, [1, 1, 0, 1])
    forward = {"auc_mean": 0.75, "auc_std": 0.02, "balacc_prior_mean": 0.69, "balacc_prior_std": 0.01}

    first = submission.record_submission(sub, "exp1", "raw", forward)
    assert first.name.endswith("_exp1_raw.csv")
    with pytest.raises(FileExistsError):
        submission.record_submission(sub, "exp1", "raw", forward)
    log = C.SUBMISSIONS / "log.csv"
    rows = pd.read_csv(log, dtype=str, keep_default_na=False)
    assert rows.to_dict("records") == [{
        "filename": first.name, "exp_tag": "exp1", "forward_auc": "0.7500 ± 0.0200",
        "forward_balacc": "0.6900 ± 0.0100", "test_flagged_share": "0.6667", "public_lb": ""}]

    rows.assign(public_lb="0.68400").to_csv(log, index=False)  # as the user would type it
    second = submission.record_submission(sub, "exp2", "raw", forward)
    assert pd.read_csv(log, dtype=str, keep_default_na=False)["public_lb"].tolist() == ["0.68400", ""]
    for copy in ("latest.csv", "submission.csv"):
        assert (C.SUBMISSIONS / copy).read_bytes() == second.read_bytes()


def test_version_only_submission_leaves_the_current_final_file_alone(project, monkeypatch):
    ids = [C.LOGGED_OUT_USER, "11", "12", "13"]
    monkeypatch.setattr(submission, "N_ROWS", len(ids))
    monkeypatch.setattr(C, "SUBMISSIONS", project / "submissions")
    pd.DataFrame({"id": ids, "target": 0}).to_csv(C.RAW / submission.TEMPLATE, index=False)
    forward = {"auc_mean": 0.75, "auc_std": 0.02, "balacc_prior_mean": 0.69, "balacc_prior_std": 0.01}
    final = submission.record_submission(submission.build_submission(ids, [0, 1, 0, 0]), "final", "raw", forward)

    path = submission.record_submission(submission.build_submission(ids, [1, 1, 1, 1]), "v2", "raw", forward,
                                        version_only=True)
    assert path == C.SUBMISSIONS / "versions" / "v2_raw.csv"
    assert pd.read_csv(path)["target"].tolist() == [0, 1, 1, 1]  # pseudo-user still forced to 0
    for copy in ("latest.csv", "submission.csv"):
        assert (C.SUBMISSIONS / copy).read_bytes() == final.read_bytes()
    log = pd.read_csv(C.SUBMISSIONS / "log.csv", dtype=str)
    assert log["filename"].tolist() == [final.name, "versions/v2_raw.csv"]
    with pytest.raises(FileExistsError):
        submission.record_submission(submission.build_submission(ids, [1, 1, 1, 1]), "v2", "raw", forward,
                                     version_only=True)


def test_submission_file_has_plain_line_endings(project, monkeypatch):
    """Windows regression: text mode turned pandas' line ends into \r\r\n, which Kaggle rejected."""
    ids = [C.LOGGED_OUT_USER, "11", "12"]
    monkeypatch.setattr(submission, "N_ROWS", len(ids))
    pd.DataFrame({"id": ids, "target": 0}).to_csv(C.RAW / submission.TEMPLATE, index=False)
    path = project / "sub.csv"
    submission.write_submission(submission.build_submission(ids, [1, 1, 0]), path)
    assert path.read_bytes() == f"id,target\n{C.LOGGED_OUT_USER},0\n11,1\n12,0\n".encode()
