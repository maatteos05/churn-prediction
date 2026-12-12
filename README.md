# Sparkify churn prediction (Kaggle)

The goal is to predict which users of a music-streaming service cancel in the 10 days after **Nov 20, 2018** (`page == "Cancellation Confirmation"`), from their event logs up to that date. The metric is **Balanced Accuracy**, and the leaderboard that counts is the private one, so the work favours checks of generalization over the public score.

**Final Kaggle selection:**
- **`s31_full_r2_col09`** (teammate): LightGBM with 7 leaves on lean V3 features + `rhythm` + `rhythm2`, public LB **0.70904**.
- **`s4_lean_bag5_more_cutoffs`** (ours) as the hedge: LightGBM with 31 leaves on the lean V3 features, public LB 0.69419.

Both use the same 7 training snapshots, 5-seed bagging and a raw probability threshold.

**Presentation notebook:** [`notebooks/presentation.ipynb`](notebooks/presentation.ipynb) explains the data engineering and EDA step by step, with every number computed in the notebook. Its figures are in `notebooks/figures/`.

---

## Data
- `train.parquet` has 17.5 M events from 19,140 users. `test.parquet` has 2,904 users, with no overlap with train. Both cover Oct 1 to Nov 20.
- Test labels cover Nov 20–30 and are hidden. Train labels are built at earlier **cutoffs**: label = 1 if the user cancels within 10 days of the cutoff.
- Test user `1261737` is a pseudo-user that pools logged-out traffic (15% of test events). It's excluded from training and from every statistic, and always gets 0, while keeping its required row.
- Raw data isn't in the repo. Put `train.parquet`, `test.parquet` and `example_submission.csv` in `data/raw/`.

## Approach

### 1. Validation built to mimic the test
- **Forward split (primary).** Train on snapshots whose 10-day label window has closed, and evaluate on a later snapshot for **held-out users only**. Nov 10 evaluation trains on Oct 11–31, and Oct 31 evaluation trains on Oct 11–21.
- Users are split with `GroupKFold` over all train users, including those who already churned, so folds don't depend on features or cutoffs.
- Early stopping uses an inner user-disjoint split of the training rows only.
- Every comparison uses **paired per-fold differences** over 6 split seeds × 5 folds, at **both dates**. Oct 31 adds churners that Nov 10 doesn't have. The decision rules were fixed before each run and applied by `scripts/compare_experiments.py`; failed experiments stay on `results/scoreboard.csv`.
- Stacked StratifiedGroupKFold is a secondary score only.

### 2. Threshold
- The threshold is the weighted churn rate of the model's own training rows (the BalAcc-optimal threshold for calibrated probabilities). No out-of-fold tuning is needed, and the final refit uses its own rate.
- A public-LB sweep with the lean + bagging model scored 35–45% flagged as a plateau within noise, with the best of the six at **45% (0.69377)**, where the raw threshold lands (45.0%, 0.69332). So the raw threshold was kept, with no further tuning.

### 3. Drift and the test population
- **Adversarial AUC** between Nov-10 train rows and test is 0.91, but mostly from history length (40 vs 50 days). Between train and test users at the same date (Nov 20), it's 0.61.
- **Test users are more active**: 4.7% vs 9.7% had no activity in the 20 days before Nov 20.
- **Test churn rate:** our estimate has ranged from 39–40% (BBSE and EM, which assume a pure churn-rate shift) down to about **20–25%** (the selection hypothesis below). It isn't known.
- **Selection hypothesis:** test may contain churners plus only those stayers who stay active in the label window. Under that assumption, activity and dissatisfaction features imply the same churn rate (about 0.22–0.24). It's supported but can't be confirmed without the hidden labels.
- If that's right, forward scores overstate test performance: the final model scores BalAcc 0.667 on churners + active stayers vs 0.698 on all users at Nov 10.

### 4. Features
- The V3 features are scale-invariant full-history rates, plus 20-day window counts and ratios, a profile block and recency weights per snapshot (0.6 → 1.0).
- The final model uses the **lean** set of 56 features (blocks `profile`, `history_rates`, `window_20d`).
- State/location was removed: it overfit repeated users.
- The teammate's final model adds **`rhythm`** (gaps between sessions, absence vs the user's usual gap) and **`rhythm2`** (recent sessions, gaps and active days vs the user's own habits): 71 features.

### 5. Experiments (mean change vs the current best; forward split, 30 folds unless noted)

| Stage | Experiment | Result |
|---|---|---|
| 2 | XGBoost, CatBoost, logistic regression, 4-model blend | No better than LightGBM (boosted models correlate 0.95–0.98). |
| 3 | E1: visit-risk × dissatisfaction features | Failed: Oct-31 BalAcc −0.0094. |
| 3 | E2: add Oct 11 and Oct 16 cutoffs | Narrow fail alone; Oct-31 AUC +0.0114 (14/15 folds). |
| 3 | E3: song-skip features | Failed: all four changes negative. |
| 3 | E4: lean features; E5: 5-seed bagging | Safe; adopted as the robustness changes. |
| — | **Lean + bagging + E2 cutoffs (final)** | vs V3: Nov 10 AUC +0.0051, BalAcc +0.0039; Oct 31 AUC +0.0182, BalAcc +0.0140. |
| 4 | S0: more regularized LightGBM | Safe, but Nov-10 BalAcc −0.0001, so not adopted. |
| 4 | S1: 35 daily cutoffs | Passed safety; BalAcc ≈ 0 (+0.0003 on average). |
| 4 | **S2: two-stage + direct (earlier hedge)** | Passed: all four changes positive (Nov-10 BalAcc +0.0023). Lost on the public LB. |
| 4 | Feature audit: 8 groups, unused columns, partial label windows | Nothing beat a shuffled placebo; adding everything hurt. |
| 4 | s7: train only on churners + active stayers | Failed: Oct-31 AUC −0.0003 on the test-like users, and worse on all users. |
| Teammate | 7-leaf trees (`s16`); + rhythm, rhythm2 (`s24`); colsample 0.9 (**`s31`**) | Beat our combination on the same folds at both dates; about half the gain from the trees. About 174 versions; see `results/RECAP.md`. |

**S2** averages the direct model with a two-stage model: a forecast of each user's exposure to the four pages that precede cancellation (Downgrade, Roll Advert, Settings, Thumbs Down), times a learned per-visit risk.

### 6. Final scores

| Submission | Nov 10 AUC / BalAcc | Oct 31 AUC / BalAcc | Test flagged | Public LB |
|---|---|---|---|---|
| **`s31` (final, teammate)** | 0.7648 / 0.7036 | 0.7515 / 0.6838 | 44.3% | **0.70904** |
| **Combination (hedge, ours)** | 0.7598 / 0.6983 | 0.7469 / 0.6804 | 43.4% | 0.69419 |
| S2 (our earlier hedge) | 0.7619 / 0.7006 | 0.7505 / 0.6811 | 44.2% | 0.68749 |
| Lean + bagging | 0.7563 / 0.6945 | 0.7363 / 0.6713 | 45.0% | 0.69332 |
| V3 baseline | 0.7546 / 0.6943 | 0.7287 / 0.6665 | 45.1% | 0.68660 |

**How the selection changed:**
- **Dec 2:** an LB rule fixed in advance picked our combination over S2.
- **Dec 4:** after a read-only review of the teammate's work, the final selection became `s31` + our combination.
  - `s31` beats the combination on the same 30 folds: Nov 10 AUC +0.0050, BalAcc +0.0053; Oct 31 AUC +0.0046, BalAcc +0.0034.
  - The review found no leak.
  - Its scores are somewhat optimistic: many versions were tuned on the same folds, and some choices used LB scores.
  - The two files differ on 140 of 2,903 real test users.

---

## Reproduce the submissions
Our combination (the hedge) is reproduced below; the teammate's `s31` uses the same commands with its own config. These steps use the conda `base` environment (pandas, pyarrow, LightGBM, scikit-learn; see `requirements.txt`).

```bash
export TMPDIR="$PWD/.tmp"   # logs and temp files stay inside the repo
python -m pytest -q          # 115 tests, about 45 s

# about 20 min on a MacBook Air; the tag must be new, because existing tags are refused
python run.py --config configs/s4_lean_bag5_more_cutoffs.yaml --tag final_repro

# writes submissions/<today>_final_repro_raw.csv, copies it to latest.csv and submission.csv, and logs it
python scripts/make_submission.py --tag final_repro
```

- **Expected result:** the new file is identical to `submissions/2026-12-01_s4_lean_bag5_more_cutoffs_raw.csv` (SHA-256 `6fda26a0910db0ebdc22263a859e2d7b4d5d2564b43997471764583630f70156`). It flags 1,261 of 2,903 real test users. A refit on Dec 2 reproduced the test predictions exactly.
- **The teammate's `s31`:** `python run.py --config configs/s31_full_r2_col09.yaml --tag s31_repro`, then `python scripts/make_submission.py --tag s31_repro`. That took about 17 minutes on the teammate's machine. The recorded file is `submissions/versions/s31_full_r2_col09_raw.csv` (SHA-256 `db3f66ac7ab67596203949468456674a53ca74d1afb37caf66e96ff8ef535403`). Our rerun of `s31` with split seed 42 only (`experiments/s31_seed42_check/`) reproduced the teammate's recorded seed-42 fold scores exactly at both dates.
- **Our earlier hedge (S2):** use `configs/s5_two_stage.yaml`. It takes about 6.6 hours.
- **Platform:** LightGBM and XGBoost must not train in the same process on this Mac (`libomp` deadlock). `run.py` trains one family per call.

## Repository layout
- `src/`: loading (`data.py`), feature blocks (`features/`), matrices and cache (`matrix.py`), models (`models.py`), validation (`validation.py`), comparison rules (`compare.py`), submissions (`submission.py`).
- `configs/`: one YAML per experiment.
- `experiments/<tag>/`: its config, metrics, per-fold scores and verdicts. Prediction files are `.parquet` and aren't committed.
- `results/scoreboard.csv`: one row per run, including failures.
- `submissions/`: every submission file and `log.csv` with public-LB scores.
- `scripts/`: comparisons, submissions, rescoring and diagnostics.
- `tests/`: unit, leakage and end-to-end tests.
- `notebooks/presentation.ipynb` and `notebooks/figures/`: the presentation notebook and its figures.
- `results/RECAP.md`: the teammate's table of every version and its LB score.
- `CLAUDE.md`: the full working log, with every decision, rule and result.
