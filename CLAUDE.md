# CLAUDE.md — Sparkify Churn (Kaggle)

## Goal
Finish **#1 on the PRIVATE leaderboard**. Generalization beats public-LB score: use the public LB only as decision 1 allows. **Deadline: Sunday, Dec 6, 2026.**

## Competition facts
- **Data**: Sparkify-schema event-level streaming logs.
  - `train.parquet`: 17,499,636 rows, 19 columns, 19,140 users, `2018-10-01 00:00:01` → `2018-11-20 00:00:00`, no empty `userId`.
  - `test.parquet`: 2,904 users, `2018-10-01 00:00:06` → `2018-11-20 00:00:00`, 0 user overlap with train, 0 pre-cutoff `Cancellation Confirmation`.
  - Columns: `status, gender, firstName, level, lastName, userId, ts, auth, page, sessionId, location, itemInSession, userAgent, method, length, song, artist, time, registration`.
- **Label**: 1 if the user triggers `page == 'Cancellation Confirmation'` in `(cutoff, cutoff + 10 days]`.
  - Test cutoff = `2018-11-20`; hidden label window Nov 20 → Nov 30.
  - Train uses shifted cutoffs (labels observable until Nov 20): Oct 21, Oct 26, Oct 31, Nov 5, Nov 10.
- **Train churn rate by snapshot** (survivor drift, trending down): Oct 21 5.29% · Oct 26 4.86% · Oct 31 5.08% · Nov 5 4.76% · Nov 10 4.34% (663 positives / 15,276 eligible). Other snapshots have 735–817 positives.
- **Metric**: Balanced Accuracy.
- **Submission**: CSV `id,target`, exactly 2,904 rows, `id` = `userId`, `target` strict integer 0/1, no NaN. Template file is `example_submission.csv` (NOT `sample_submission.csv`). Keep the template's id order.

## Environment
- MacBook Air, 16 GB RAM. Use **conda base** (has pandas, pyarrow, lightgbm, xgboost, catboost, scikit-learn). `myenv` lacks the packages.
- Memory: load only needed columns, use categorical dtypes, build features one cutoff at a time, cache every feature matrix. Loading 8 columns of both files peaked at ~3 GB.

## History (V1 → V3)
| Version | Strategy | Nov-10 OOF AUC | Public LB | Key finding |
|---|---|---|---|---|
| V1 | Single Nov-10 cutoff, 15 cumulative counts, stratified 5-fold LGBM | 0.7353 | — | High fold variance (0.7145–0.7511); raw counts inflate ~25% on test (50 vs 40 days of history). |
| V2 | 5 stacked snapshots, strict 20d window, recency clipped at 20d, added `state`, StratifiedGroupKFold | 0.7312 | — | `state` became #1 feature and overfit repeated users → **permanently removed**. Clipping recency at 20d erased real signal. |
| V3 | No `state`; scale-invariant full-history rates; 20d/7d/3d/1d windows; `last_page`; event recencies; recency sample weights (0.6 → 1.0) | **0.7636** (verified in notebook output) | **0.68404** | +0.028 AUC. Claimed OOF BalAcc 0.705 (in-sample threshold 0.0462) is **not verified**. 46.8% of test flagged as 1. |

**V3 LightGBM (`s2_v3_lgbm`, rerun as `s3_ref_lgbm`) is the baseline.** It stays the comparison base for offline experiments. **Final Kaggle selection (Dec 4): the teammate's `s31_full_r2_col09` + our combination as the hedge** (see Final selection). Our combination (`s4_lean_bag5_more_cutoffs`) was our best submission: public LB 0.69419, vs 0.69332 for lean + bagging (`s3_e5_bag5`) and 0.68660 for V3. Its +0.00087 over lean + bagging comes from 102 different users, so it's within noise.

## Final selection (Dec 4)
**Selected on Kaggle: `s31_full_r2_col09` (teammate) + `s4_lean_bag5_more_cutoffs` (ours) as the hedge.** This replaces the Dec-2 choice below (combination + S2).
- **`s31`:** lean V3 features + `rhythm` + `rhythm2` (71 features), LightGBM with 7 leaves and colsample 0.9, 5 bags. Same 7 cutoffs, weights, training rows, threshold rule and folds as our combination. Public LB **0.70904**. File: `submissions/versions/s31_full_r2_col09_raw.csv` (SHA-256 `db3f66ac…5403`), flagging 44.3% of real test users.
- **Evidence:** on the same 30 folds, `s31` vs the combination: Nov 10 AUC +0.0050 (25/30), BalAcc +0.0053; Oct 31 AUC +0.0046 (27/30), BalAcc +0.0034. About half of that comes from the shallower trees alone (`s16_full_shallow`: +0.0029 / +0.0023 AUC). The teammate's rerun of our combination (`s8_ref_windows`) reproduced our fold scores exactly.
- **Review of the teammate's work (Dec 3, read-only):**
  - 116 commits on `main`, about 174 versions. Labels, cutoffs, eligibility and the user split are unchanged.
  - No leak found: the new blocks only read events up to the cutoff, nothing uses the stored row index, and nothing is fitted on test.
  - Caveats: settings were tuned on the same folds, and `s31` and the activity filter were chosen partly by LB, so both its offline and public scores are optimistic.
  - The two selected files differ on 140 of 2,903 real test users.
- **Not re-run by us:** `s31` itself. `experiments/s52_seed42_presentation/` reruns `s52` (`s31` + the pre-cutoff activity filter) with split seed 42 only. Its folds match the teammate's recorded seed-42 folds exactly. It was used for one illustration, and its scoreboard row was not added to `results/scoreboard.csv`.
- **`submissions/submission.csv` still holds our combination's file.** The `s31` file is uploaded from `submissions/versions/`.
- **Presentation notebook:** `notebooks/presentation.ipynb`, with figures in `notebooks/figures/`.
  - Part A: raw data, the target, rows to exclude, the stored row index.
  - Part B: cutoffs, a worked example, stacking, splitting by user.
  - Part C: churn mechanics, features, train vs test, training rows, validation, threshold.
  - Part D: final pipeline, limits, decision log, key takeaways.
  - Appendix: secondary figures.
  - Every number is computed in the notebook. Static tables are labelled with their `CLAUDE.md` source. The optional permutation fit runs only with `RUN_SLOW = True`.
  - The stored Parquet row index (`__index_level_0__`) numbers a larger original log: 25.66 M rows, 3.77 M of them in neither file. It could leak removed events, so it is never used.

## Status on Dec 2 (superseded by the final selection above)
**Final submission as of Dec 2: the combination `s4_lean_bag5_more_cutoffs`** (lean V3 features + Oct 11/16 cutoffs + 5-seed bagging, raw threshold). **Hedge: S2 `s5_two_stage`.** `submissions/submission.csv` and `latest.csv` hold the combination's file (SHA-256 `6fda26a0…0156`). On Dec 2, a refit with the current code reproduced its test predictions and file exactly.

Mean forward scores over 6 split seeds × 5 folds (AUC / BalAcc at the training-churn-rate threshold):

| Submission | Nov 10 | Oct 31 | Test flagged | Public LB |
|---|---|---|---|---|
| **Combination (final)** | 0.7598 / 0.6983 | 0.7469 / 0.6804 | 43.4% | **0.69419** |
| S2, two-stage + direct (hedge) | 0.7619 / 0.7006 | 0.7505 / 0.6811 | 44.2% | 0.68749 |
| Lean + 5 bags (`s3_e5_bag5`) | 0.7563 / 0.6945 | 0.7363 / 0.6713 | 45.0% | 0.69332 |
| V3 (`s2_v3_lgbm`) | 0.7546 / 0.6943 | 0.7287 / 0.6665 | 45.1% | 0.68660 |

S2 was the best offline, but the agreed LB rule picked the combination: it beat S2 by 0.0067, more than the 0.005 margin. The two files differ on only 103 users, so that gap is close to noise. On churners + active stayers (the test-selection hypothesis), the combination scores 0.7213 / 0.6669 at Nov 10.

**What didn't work, and why** (details in the sections below):
- **E1 exposure features**: Oct 31 got worse (BalAcc −0.0094), even though the features ranked top 3 by gain.
- **E3 song skips**: all four changes were negative.
- **Lean + bagging (E4 + E5)**: Nov-10 BalAcc changed sign on new seeds, so it wasn't adopted under the first rule. It was accepted later under the user's robustness rule.
- **E2 extra cutoffs**: narrowly failed at first (noise check), then gained inside the combination.
- **S0 more regularized**: safe, but not the direct model (Nov-10 BalAcc −0.0001).
- **S1 daily cutoffs**: passed, but BalAcc was about 0 (+0.0003 on average).
- **S2**: passed offline, but lost on the LB (see above).
- **S3 (S1 + S2)**: dropped by the user (+0.0003 from S1, an estimated 12–16 h run).
- **Threshold sweep (35–60%)**: a plateau within noise at 35–45% that peaks at 45% (where the raw threshold lands), so the raw threshold stays.
- **Feature audit** (8 groups, unused raw columns, partial label windows): nothing beat a shuffled placebo, and adding everything hurt.
- **Prototypes**: test-like reweighting and a GRU sequence model lost.
- **s7 active stayers**: failed rule 1 (Oct-31 AUC −0.0003 on churners + active stayers) and was worse on all users.

**Gap to the top public score (0.72)**: not closed. Under the test-selection hypothesis (supported, not proven), our forward scores overstate performance on test (about 0.667 vs 0.698 BalAcc at Nov 10), and test churn is about 20–25%.

## Status of "V4" (important)
- A modular V4 codebase was *designed* in another chat but **never existed on disk**. The only code is `EDA.ipynb` (V3 features + an LGBM/XGB/CatBoost blend cell).
- The blend cell has **never run successfully**. Known bugs:
  1. `save_binary_submission` is never defined → `NameError` at the end.
  2. CatBoost categoricals: `astype(str).fillna('MISSING')` is in the wrong order. `astype(str)` turns NaN into the string `'nan'` first, so `fillna` does nothing. Fill missing values first, then cast to str.
  3. CatBoost `eval_metric='AUC'` is very slow on CPU (AUC is re-sorted every iteration). Use `Logloss` for early stopping, and one-hot low-cardinality categoricals (`one_hot_max_size`).
  4. Early stopping uses the same fold that is scored → optimistic OOF. Use an inner user-disjoint split from the training rows.
  5. Blend weights are grid-searched on the same Nov-10 OOF used to report the score → optimistic. The threshold `best_t` is also picked in-sample.
  6. Per-fold AUCs are printed over all stacked snapshots, while the comparison metric is Nov-10 only (inconsistent).
- **Plan**: migrate V3 faithfully first. Then rebuild each planned V4 feature block below as a **separate experiment**, measured on the forward split.

### Planned feature blocks (each one is its own ablation)
- **A. Profile, cycle & recency**: `gender`, `last_level`, `last_page`, `device_os` (parsed from userAgent), `tenure_days`, `tenure_mod_30` (billing-cycle proximity), `registered_after_oct1`, unclipped `days_since_last_seen`.
- **B. Scale-invariant history rates & plan switches**: `h_paid_ratio`; events/songs/sessions/listen-hours per day; active-day ratio; songs per active day / per session; thumbs down/up/net per song; ads per song/session/listen-hour; downgrade/friend/help per session; playlist per song; `days_since_level_change`, `last_change_to_free`, `ever_downgraded`, `ever_upgraded`; recency of thumbs down, downgrade, submit downgrade, ad, help.
- **C. Fixed 20-day window**: events, sessions, active days, listen seconds, paid ratio, 404 errors, unique artists/songs, artist diversity, song repeat ratio, weekend and night (22:00–06:00) ratios, session duration mean/std, gap mean/max; **song-skip proxy** (`skip_rate_20d`: time to next song / track length < 0.50; `full_play_rate_20d`: ≥ 0.85; valid ratios in [0, 2]); counts of the 14 key pages; thumbs down and ads per song.
- **D. Period trends**: last 0–10d vs previous 10–20d (songs, sessions, thumbs down, ads, ratios and differences) + 3-day counts (NextSong, Thumbs Down, Roll Advert, Downgrade).
- **E. Last-session & last-20-events anatomy**: last session duration/events/songs/thumbs down/ads/friction, last session vs average duration; composition of the last 20 events + their time span.
- Key pages: NextSong, Thumbs Up, Thumbs Down, Roll Advert, Downgrade, Submit Downgrade, Upgrade, Submit Upgrade, Add to Playlist, Add Friend, Help, Settings, Error, Cancel.
- Categoricals: `last_level`, `gender`, `device_os`, `last_page` (never `state`).

### Model starting points
- LightGBM: lr 0.03, num_leaves 31, min_child_samples 60, colsample 0.7, subsample 0.8, reg_alpha 1.5, reg_lambda 5.
- XGBoost: lr 0.04, max_depth 5, min_child_weight 30, hist, max_bin 256, enable_categorical, early stopping 50.
- CatBoost: lr 0.05, depth 6, l2_leaf_reg 6, one_hot_max_size 25, eval_metric Logloss.
- Logistic regression for diversity: median impute → QuantileTransformer(normal) → one-hot → L2, C = 0.05.

## Stage 0 audit findings (Dec 1)
- **No label-window leakage** in V3 features: features use `<= cutoff`, labels use `(cutoff, cutoff+10d]`. Earlier churners are excluded; each churner cancels once and has no later events. Registration and gender are constant per user. Train and test use the same feature function.
- **Logged-out pseudo-user `1261737`** (test only): 653,681 rows (15% of test), 134,438 sessions. Exclude it from training, drift statistics and prevalence estimates. Predict **0** for it via an explicit rule, but keep its required row.
- **Unstable `last_page`**: the time sort doesn't preserve tie order (254 train / 28 test users have different pages tied for last). Use a stable sort; file order is chronological within each user.
- **History-length drift**: up to 20 days of history at Oct 21, 40 at Nov 10, 50 in test. Per-day normalization does not fix `ever_*`, `n_level_switches`, `days_since_*` or smoothed ratios. This is drift, not leakage.
- **Optimistic scoring**: see bugs 4–5 above.
- **Hypothesis: test churn ≈ 50%** (unconfirmed). After removing `1261737`, test users' 20-day activity sits between Nov-10 stayers and churners. Mixing proportions imply 43–56% churn across sessions, songs, thumbs down, friends added and paid share. Alternative explanation: test users were selected by activity. These features are correlated, so they are not independent evidence.

## Stage 1 findings (Dec 1)
One LightGBM run on V3 features, one split seed. Test statistics exclude `1261737`.
- **Forward split**: AUC 0.757 ± 0.020, nested BalAcc 0.687 ± 0.007. Stacked CV: 0.762 ± 0.012 and 0.698 ± 0.010. Split **all** train users, including churned ones: every forward training positive has churned by Nov 10, so always keeping them would inflate the training churn rate.
- **Threshold**: thresholding at the training churn rate gives BalAcc 0.6925 ± 0.012, as good as the tuned threshold within noise. Pooled BalAcc stays within 0.005 of its best when flagging 26–35% of users.
- **Drift (adversarial AUC)**: Nov-10 train vs test 0.908. Nov-10 train vs other train users at Nov 20: 0.899, so most of that drift also appears between train dates (dates and history length change together). Nov-20 train vs test 0.605. Top drifting features: `full_span_vs_obs_ratio`, `days_since_last_seen`, `tenure_days`.
- **Test churn ≈ 30–50%** (not confirmed, no exact figure). BBSE 39%, EM 40%, but BBSE moves from 30% to 51% with the threshold, so pure label shift doesn't hold exactly. The placebo (held-out train users at Nov 20) gives about 0–1%, so date drift doesn't explain the high estimate. Activity bands alone don't explain it either; other kinds of selection are possible.
- **Use the raw threshold**: at the forward threshold, 28.8% of Nov-10 users, 27.2% of the placebo and 43.2% of test are flagged. Matching the OOF flagged share would flag far too few test users.
- **Never train several model families in one process**: LightGBM and XGBoost load different `libomp` copies and deadlock. Use one `run.py` call per family.

## Pre-Stage 3 analysis (Dec 1)
Candidate features were only explored on October data (events up to Nov 10, labels up to Oct 31). Nov-10 labels were only used to describe the baseline's errors and churner/stayer differences.
- **How churn works**: the event right before every `Cancel` is Downgrade (42%), Roll Advert (30%), Settings (17%) or Thumbs Down (11%). The chance that a visit leads straight to `Cancel` is stable over time. It depends on plan (an ad: 2.2% for paid, 0.4% for free) and rises about 2–3× with past thumbs-down share. So churn risk ≈ the sum over future visits of rate(page, plan, dissatisfaction). Short windows add little: recall is about 64–70% for days 1–10.
- **Rough ceiling**: even knowing users' future visits, BalAcc is only about 0.75–0.76 (if that mechanism is complete). An LB score near 0.75 would be suspicious. **Later: this ceiling isn't reliable and may be too low**, because fixed visit rates miss important differences between users (see Stage 4).
- **Errors** (score averaged over seeds: TPR 0.685, FPR 0.295): users with ≤ 2 active days in 20 are 44% of missed churners. Users with 8+ active days are 52% of false alarms (FPR 0.78). Within a narrow score band, no single V3 feature clearly separates churners from stayers. Comparing misses with false alarms directly is misleading, because they are in different score bands by definition.
- **Signal vs drift**: permutation AUC loss is 0.092 for `window_20d`, 0.078 for `history_rates`, 0.009 for `profile` and about 0 for the other four blocks. The main history rates drift little; `days_since_*` and `tenure_days` drift most.
- **Test users differ beyond the churn rate**: thumbs ratios imply 22–25% extra churn, activity features 48–51%, so it isn't a pure churn-rate shift. They are more active (no activity in 20 days: 4.7% vs 9.7% of train users at Nov 20). If train + test were the whole population with a stable rate, at most 27–31% of test could churn (unverified). **Treat test churn as 25–50%**; BBSE/EM may be too high. More active stayers would raise the FPR, so private BalAcc could be below the forward score.
- **Public LB**: 0.68660 for `s2_v3_lgbm` (previous file 0.68404; they agree on 96.3% of users). One LB score can't show that the forward split is reliable. Later: 0.69332 for `s3_e5_bag5`. Its file differs from V3's on only 118 real users, so this is encouraging but not proof.
- **Off limits**: outside copies of this dataset (they could contain the hidden labels), and any use of LB scores beyond decision 1.

## Stage 3 results (Dec 1)
Mean paired changes ± std over 15 folds (not independent). E1–E4 are compared with `s3_ref_lgbm`, E5 with E4. BalAcc uses the training-churn-rate threshold. V3 reference (AUC / BalAcc): 0.7555 / 0.6953 at Nov 10, 0.7327 / 0.6710 at Oct 31.

| Experiment | Nov-10 AUC | Nov-10 BalAcc | Oct-31 AUC | Oct-31 BalAcc | Verdict |
|---|---|---|---|---|---|
| E1 `s3_e1_exposure` | +0.0017 ± 0.0046 | +0.0011 ± 0.0096 | −0.0051 ± 0.0148 | −0.0094 ± 0.0214 | Failed |
| E2 `s3_e2_more_cutoffs` | +0.0023 ± 0.0035 | +0.0011 ± 0.0131 | +0.0114 ± 0.0082 | +0.0080 ± 0.0113 | Failed narrowly |
| E3 `s3_e3_skips` | −0.0012 ± 0.0055 | −0.0016 ± 0.0092 | −0.0008 ± 0.0086 | −0.0014 ± 0.0128 | Failed |
| E4 `s3_e4_lean` | +0.0007 ± 0.0031 | −0.0002 ± 0.0109 | −0.0002 ± 0.0072 | −0.0027 ± 0.0107 | Passed safety rule |
| E5 `s3_e5_bag5` | −0.0000 ± 0.0015 | −0.0015 ± 0.0071 | +0.0047 ± 0.0087 | +0.0028 ± 0.0106 | Passed safety rule |
| E4 + E5 vs V3, original seeds | +0.0006 ± 0.0026 | −0.0018 ± 0.0080 | +0.0045 ± 0.0074 | +0.0001 ± 0.0115 | Passed safety rule |
| E4 + E5 vs V3, new seeds (`s3_check_winner` vs `s3_check_ref`) | +0.0026 ± 0.0038 | +0.0020 ± 0.0105 | +0.0106 ± 0.0136 | +0.0096 ± 0.0134 | Passed safety rule, **sign check failed** |

- **First decision (later replaced, see below): keep V3.** Lean + 5-seed bagging was not adopted. Its Nov-10 BalAcc change flipped sign on the new seeds, and the rule fixed in advance (any of the 4 changes flips, in either direction → not recommended) applies. The flip was in its favour, and every change was smaller than its std, so it isn't shown to be better or worse than V3. The new seeds reuse the same users and labels: not independent confirmation.
- **E1**: its features ranked top 3 by gain without improving predictions. High gain doesn't prove added value. V3's counts may already carry this signal (untested).
- **E2**: failed only the Nov-10 AUC noise check. Oct-31 AUC improved in 14/15 folds, the strongest Stage 3 result. It added 54% more unique churners to Nov-10 training. It still counts as a fail. Reopening it needs a new plan with its rule fixed in advance, and would be weaker evidence because it was picked after seeing its results. It hasn't been tested together with E4 + E5.
- **E3**: the skip proxy is clean (99.2% of songs up to Oct 11 have a valid ratio), but all four mean changes were negative.
- **E4**: close to the Oct-31 BalAcc limit (−0.003). **Drift didn't improve**: adversarial AUC 0.908 → 0.913 (Nov-10 train vs test), 0.605 → 0.607 (Nov-20 train vs test). It's simpler, not more robust to drift.
- **E5**: all changes within noise. Passing the safety rule is not evidence of a gain. Its effect on the stability of test flags wasn't measured.
- **Final decision (user, Dec 1, after seeing these results)**: robustness changes (bagging, more training data) are accepted on consistent sign, not significance, because their priors are favorable. Lean + 5-seed bagging is accepted for submission; the recorded verdicts above don't change. Caveat: the signs aren't fully consistent (its Nov-10 BalAcc change was −0.0018 on the original seeds, +0.0020 on the new ones).
- **One fixed experiment** (written before its run): `s4_lean_bag5_more_cutoffs` = lean + 5 bags + E2's Oct 11 and Oct 16 cutoffs, vs V3 (`s3_ref_lgbm` + `s3_check_ref`) on all 6 split seeds (42–542, 30 folds). Adopt it only if all 4 mean changes (AUC and BalAcc, both dates) are ≥ 0. No variants or retries. The rule and E2 were both chosen after seeing Stage 3 results on the same users and labels, so this isn't independent confirmation.
- **Result: adopted** (`s4_lean_bag5_more_cutoffs`, all 4 checks passed). Mean changes vs V3 over 30 folds: Nov 10 AUC +0.0051 ± 0.0047 (26/30 folds better), BalAcc +0.0039 ± 0.0110 (20/30); Oct 31 AUC +0.0182 ± 0.0123 (29/30), BalAcc +0.0140 ± 0.0130 (26/30). Scores (AUC / BalAcc): 0.7598 / 0.6983 at Nov 10, 0.7469 / 0.6804 at Oct 31. All 4 changes are positive on both seed sets. Only Nov-10 BalAcc is smaller than its std. Information only, vs lean + bagging: all 4 mean changes are positive (+0.0035, +0.0038, +0.0106, +0.0091, same order). The final refit's threshold is 0.0501 and it flags 43.4% of real test users. Its public LB is 0.69419, the best so far.
- **Submissions**: one from lean + bagging (`s3_e5_bag5`) whatever the result, and one from the combination only if it's adopted. If both exist, the combination is saved last, so `submission.csv` holds it. (Exception: when it was saved, `submission.csv` held the user's 40% sweep file, so only its dated file, `latest.csv` and the log were updated.)

## Stage 4 plan (approved Dec 1; fixed before any run)
Baseline: `s4_lean_bag5_more_cutoffs` (the combination). Goal: better ranking. Guessed total gain: 0 to +0.008 BalAcc, so it probably won't close the whole gap to 0.72.

**Prototypes** (in memory, trained on Oct 11 features, scored only on Oct-21 labels; AUC changes vs the direct model at 0.7435, 15 folds; all users / 8+ active days):
- Daily cutoffs (Oct 7–11): +0.0017 ± 0.0084 / +0.0053 ± 0.0115. Two-stage alone: −0.0031 ± 0.0063 / +0.0099 ± 0.0133. Direct + two-stage (rank average): +0.0015 ± 0.0033 / +0.0097 ± 0.0057 (15/15 folds).
- Visit forecast × fixed rates: −0.0355 ± 0.0126. Hazard target (rates × dissatisfaction): −0.0364 ± 0.0128. Cancel risk per visit differs between users beyond page, plan and dissatisfaction, so the old ceiling is doubtful.
- Not run in Stage 4: test-like reweighting (−0.0018 ± 0.0050, and −0.0031 ± 0.0040 under test-like evaluation weights) and a small GRU (AUC 0.7195 and 0.7018 on 2 seeds; one untuned design, not a paired comparison).
- Limits: short histories, several ideas tried on the same labels, no BalAcc or calibration results. Oct-21 users and labels overlap with later training data.

**Experiments, in order. No tuning, variants or retries:**
- **S0 `s5_regularized`** (added by the user): the combination with num_leaves 15, min_child_samples 200, learning_rate 0.02, colsample 0.5, reg_lambda 10; subsample 0.8 and reg_alpha 1.0 unchanged. **It becomes the direct model for S1–S3 only if all 4 mean changes vs the combination (AUC and BalAcc, both dates) are ≥ 0** (robustness rule, `--rule robust`; set by the user during the run, before any result was seen). If any change is below 0, even within the safety limits, S1–S3 keep the combination's parameters. The safety rule still decides whether S0 can be a finalist. **Result: not adopted, so S1–S3 keep the combination's parameters.** Mean changes over 30 folds: Nov 10 AUC +0.0009 ± 0.0020 (20/30), BalAcc −0.0001 ± 0.0056 (13/30; unrounded −0.000108); Oct 31 AUC +0.0023 ± 0.0018 (27/30), BalAcc +0.0010 ± 0.0061 (16/30). It passed the safety rule, so it can be a finalist.
- **S1 `s5_daily_cutoffs`**: 35 daily cutoffs, Oct 7 to Nov 10. Weight 0.6 through Oct 21, then +0.02 per day up to 1.0. No weight rescaling. **Result: passed the safety rule.** Mean changes over 30 folds: Nov 10 AUC +0.0032 ± 0.0031 (27/30), BalAcc +0.0008 ± 0.0076 (16/30); Oct 31 AUC +0.0019 ± 0.0042 (20/30), BalAcc −0.0002 ± 0.0115 (13/30).
- **S2 `s5_two_stage`**: the combination's 7 cutoffs. Final probability = ½ direct + ½ two-stage. Two-stage = 1 − exp(−forecast × multiplier). Exposure = sum of `RATES` over risky visits in (cutoff, cutoff + 10d]: used only in training, never a feature. Forecast: Poisson on exposure, 300 rounds. Multiplier: Poisson on the label with a log(exposure) offset and no automatic starting average, 150 rounds, on rows with exposure > 0 (churners with none are floored at the smallest rate, and counted). Both stages use the recency weights and the **original** LightGBM parameters (their rounds were chosen with them), even if S0 is adopted. 5 bags. No calibration fix afterwards. **Result: passed the safety rule, with all 4 changes positive.** Mean changes over 30 folds: Nov 10 AUC +0.0021 ± 0.0024 (26/30), BalAcc +0.0023 ± 0.0088 (18/30); Oct 31 AUC +0.0036 ± 0.0028 (28/30), BalAcc +0.0006 ± 0.0067 (14/30). Mean predictions at Nov 10: direct 0.0491, two-stage 0.0463, actual 0.0434 (threshold 0.0528). Two-stage alone has AUC 0.7608, vs 0.7598 for the direct model. Runtime 6.6 h.
- **S3 `s5_daily_two_stage`**: S2 with S1's cutoffs and weights, only if S1 and S2 both pass. **Dropped (user, Dec 2)**: started at 10:33 after S1 and S2 both passed, then stopped with no results. S1 added almost nothing (average BalAcc change +0.0003), S2 took 6.6 h, and S3 would have taken an estimated 12–16 h. Its config and test stay committed, but it has no experiment folder or scoreboard row.

**No-harm check (S0–S3)**: the safety rule vs the combination, on 6 seeds and both dates (`--rule safety`). If S0 is adopted as the direct model, S1–S3 are also compared with S0, for information only. Passing isn't proof of a gain. Test flagged share and the 8+ active-day AUC never decide anything.

**Finalists**: at most 3 = the combination + at most 2 candidates that passed (S0 counts), with the highest average of the two mean BalAcc changes vs the combination. Raw threshold only, no sweep. **LB rule**: start with the finalist that has the best average BalAcc change (the combination counts as 0). Switch only if another finalist, or lean + bagging (0.69332), beats it on the LB by more than 0.005; if several do, take the highest. Report how many users differ between files. Create finalist files only when the user asks.

**Finalists chosen (user, Dec 2)**: the combination (LB 0.69419) and S2 `s5_two_stage` (average BalAcc change +0.0015, the highest; S0 +0.0004 and S1 +0.0003 weren't chosen). Under the LB rule, S2 is the starting choice, and the combination replaces it only if it beats S2's LB score by more than 0.005. **LB rule applied (Dec 2)**: S2 scored 0.68749. The combination (0.69419, +0.00670) and lean + bagging (0.69332, +0.00583) both beat it by more than 0.005, so the rule picks the higher one: **the combination `s4_lean_bag5_more_cutoffs` is the final choice.** Caveat: S2 and the combination differ on only 103 users, so the 0.0067 gap is close to the noise of such a small change, and S2's offline results were better. The rule was fixed before the score was known.

**Schedule**: report by Fri, Dec 4; experiments end Sat, Dec 5; final choice Sun, Dec 6. If S2 isn't tested and running by Friday noon, drop S2 and S3.

## Feature and data audit (Dec 2; screened on Oct-21 labels only)
**Decision (user): no new feature experiment.** F1 (time of day) was proposed as the only optional test and declined. The finalists stay the combination and S2.

**Raw columns that add nothing**:
- `status` and `method` are fixed by `page`: 404 appears only on `Error`, and 307 only on submit-type pages.
- `auth` is only `Logged In`, or `Cancelled` on the cancellation event itself.
- Logged-out periods exist only in test, pooled under `1261737`, so a model can't learn from them.
- `ts` is the same as `time`.

**Screen setup**: LightGBM with the lean set plus one group, 150 rounds. Trained on daily cutoffs Oct 7–11 (labels close by Oct 21), scored on held-out users at Oct 21; 3 seeds × 5 folds. A placebo (G7 shuffled within each snapshot) shows the noise. Drift is |AUC − 0.5| between train and test users at Nov 20. Training histories are at most 11 days long, so long-history ideas get a weak test.

AUC change vs lean (folds better out of 15), with drift at Nov 20:

| Group | AUC change | Drift |
|---|---|---|
| **Placebo** | **−0.0009 ± 0.0031 (6)** | — |
| G1 taste (popularity, niche, top artist, repeats, new artists) | −0.0019 ± 0.0048 (6) | up to 0.097 |
| G2 session items (`itemInSession`) | +0.0012 ± 0.0038 (8) | 0.02–0.04 |
| G3 Logout/Home/About/Save Settings per session | +0.0009 ± 0.0038 (9) | 0.02–0.04 |
| G4 location (region + out-of-fold state rate) | −0.0036 ± 0.0058 (4) | 0.036 |
| G5 user agent (browser, OS version, mobile) | −0.0028 ± 0.0043 (4) | 0.012 |
| G6 billing and plan timing | +0.0005 ± 0.0036 (7) | 0.01–0.02 |
| G7 own baseline (activity z-scores, recent vs own thumbs/ads, gap ratio) | +0.0000 ± 0.0037 (6) | 0.03–0.06 |
| G8 time of day (night, weekend, hour entropy) | +0.0013 ± 0.0033 (10) | 0.01–0.09 |
| All 31 features together | **−0.0080 ± 0.0075 (1)** | — |
| Partial label windows, Poisson (Oct 12–20 cutoffs) | −0.0107 ± 0.0138 (2) | — |
| Same Poisson model, full windows only | −0.0112 ± 0.0084 (1) | — |

- **No group stands out from the placebo**, and adding all of them hurts. The strongest single features mostly measure activity: hour entropy (AUC 0.663), song repeats (0.656) and top-artist share (0.650) drift like activity features (0.08–0.10). Song popularity carries no signal (0.50).
- **No billing cycle**: up to Oct 21, cancellations are spread evenly over tenure mod 30 (paid p = 0.37, free p = 0.63). Paid users cancel heavily right after an upgrade (201 of 717 on the same day), but that's recency, not a monthly bill.
- **Using the data differently**:
  - Daily cutoffs (S1): about 0.
  - Partial windows: the Poisson objective already loses 0.011 against the 0/1 model, and partial windows only recover about 0.0005. Not used, including for Nov 11–19 snapshots in the final model.
  - Test users' own earlier snapshots: not usable, because they all survive to Nov 20, so every label would be 0 (survivorship bias).
  - Nov-20 train users: their labels are unknown.

## Test-selection hypothesis (Dec 2)
**Hypothesis (user)**: test = churners in (Nov 20, Nov 30] + only those stayers with ≥ 1 event in that window. Checked in memory; Nov-10 and Oct-31 labels were only used to describe groups and rescore saved predictions, and the prototype used Oct-21 labels only.
- **Inactive stayers** (no event in their label window): 17.4% (Oct 11) rising to **25.9% (Nov 10; 3,788 of 14,613)**. No activity in the 20 days before the cutoff: Nov-10 churners 3.2%, all stayers 8.3%, active stayers 5.5%, **test 4.7%**, Nov-20 train users 9.7%.
- **Implied churn becomes consistent**: modelling test as a mix of Nov-10 churners and stayers, activity features implied 0.39–0.45 with all stayers but **0.15–0.28 with active stayers only**, close to dissatisfaction's 0.17–0.32 (averages 0.22 vs 0.24). **Revised test churn estimate: about 20–25%** (BBSE/EM's 39–40% look inflated by more active test stayers). The paid share still implies 0.42.
- **Adversarial AUC drops slightly**: test vs a Nov-10 mix at 10% churn is 0.666 with all stayers and **0.647 with active stayers**. Date drift is larger (all Nov-10 users vs test 0.668; Nov-20 train users vs test 0.605).
- **Forward scores look optimistic if this holds**: on churners + active stayers, the combination scores AUC 0.7213 / BalAcc 0.6669 at Nov 10 (all users: 0.7598 / 0.6983). Only about 11% of inactive stayers are flagged, so they're easy negatives.
- **Prototype** (train Oct 7–11, score Oct 21, 15 folds): training on churners + active stayers changed AUC/BalAcc by +0.0037 (13/15) / +0.0068 (12/15) on churners + active stayers, and +0.0002 / +0.0036 on all users.
- **Supported but not proven.** It's an assumption about how test was built, and only the LB can check it.

**Experiment `s7_active_stayers` (fixed before the run)**: the combination with one change. Every **training** snapshot keeps all churners plus stayers with ≥ 1 event in (cutoff, cutoff + 10 days], in every forward fold, stacked CV and the final refit. Threshold = the filtered training rows' churn rate. The activity flag is never a feature. Evaluated rows don't change; OOF predictions are scored on churners + active stayers (`folds_forward*_active.csv`, primary) and on all users (as before). The combination's saved OOF is rescored the same way.
- **Rule 1 (offline)**: on churners + active stayers, all 4 mean changes vs the combination (AUC and BalAcc, Nov 10 and Oct 31) ≥ 0. If it fails, record it and keep the combination. No variants or retries.
- **Rule 3 (LB, user's version)**: if it passes rule 1, submit it once (raw threshold) and report how many test users differ from the combination's file.
  - If its 4 mean changes on **all evaluated users** are also ≥ 0, it helps under both hypotheses: **adopt it unless its LB is more than 0.005 below 0.69419**.
  - If it passes only on churners + active stayers: **adopt it only if its LB beats 0.69419 by more than 0.005**.
- **Result: failed rule 1, so it isn't submitted and the combination stays the final choice.** Mean changes over 30 folds:

  | | Nov-10 AUC | Nov-10 BalAcc | Oct-31 AUC | Oct-31 BalAcc |
  |---|---|---|---|---|
  | Churners + active stayers | +0.0049 ± 0.0046 (25/30) | +0.0003 ± 0.0091 (13/30) | **−0.0003** ± 0.0035 (12/30) | +0.0035 ± 0.0094 (19/30) |
  | All users | −0.0025 ± 0.0044 (8/30) | −0.0051 ± 0.0091 (9/30) | −0.0079 ± 0.0036 (1/30) | −0.0013 ± 0.0093 (15/30) |

  On churners + active stayers, the combination scores 0.7213 / 0.6669 (Nov 10) and 0.7156 / 0.6543 (Oct 31). The final refit's threshold rises from 0.0501 to 0.0634, and the share of real test users flagged falls from 43.4% to 40.0%. The miss is small (−0.0003, far below its std), but on all users it's clearly worse (Oct-31 AUC lower in 29 of 30 folds). So it doesn't help whichever way test was built. Runtime 17 min.

## Working decisions
1. **LB policy (user, Dec 1; replaces "never a selection tool")**: the top public LB score is 0.72 and submissions are unlimited. Test users differ from train users, and the public LB is our only labelled signal about them. Use it **only for low-dimensional choices: the threshold, and choosing between 2–3 finalists. Never for feature selection.** It's noisy: the public BalAcc standard error is about ±0.013–0.015 at 50% churn and ±0.03–0.04 at 4.3%. The best of several LB scores is biased upwards, so for the threshold prefer a broad plateau over a single peak. Files scored on the same users share much of this noise, so their differences are less noisy than each score, but differences on few users still are.
2. **Primary validation = forward-in-time, user-disjoint split.** Train on snapshots Oct 21/26/31 (label windows end ≤ Nov 10) and evaluate on the Nov-10 snapshot of held-out users only (GroupKFold on userId). Never train on Nov 5 when evaluating Nov 10 (its label window overlaps). This mirrors test: new users, 10 days later. Stacked StratifiedGroupKFold Nov-10 OOF is the secondary metric. Early stopping uses an inner user-disjoint split from the training rows.
3. **Thresholding.** Balanced Accuracy doesn't depend on the churn rate. Under a pure churn-rate shift, the optimal *score* threshold transfers, but the *share flagged* does not. For calibrated probabilities the BalAcc-optimal threshold is p > the training base rate. → **The raw score threshold is the primary submission mode; the quantile mode is secondary.** If test is ~50% churn, matching the OOF flagged share would flag far too few users. Check that the threshold sits on a broad plateau, not a spike. The public LB may now be used to choose the threshold (decision 1): the sweep in `submissions/sweep/` flags fixed shares (35–60%) of real test users. **User's conclusion (Dec 1)**: among the six shares tested, the LB peaks at 45% (0.69377), where the training-churn-rate threshold lands (45.0%, 0.69332). The raw-threshold rule is confirmed on the test population, so **don't tune the threshold further**. The gap to 0.72 is attributed to ranking quality. **Caveat**: one 5-point step changes 145 users, with an SE of about 0.004–0.007, so 35–45% is a plateau within noise. The drop after 45% is the clearest signal. The sweep supports the rule but can't show that 45% is exactly the best, and the gap also includes LB noise.
4. **Threshold and blending** (decided in Stage 2). Default threshold = the weighted churn rate of the model's own training rows, so a refit on all five snapshots needs no OOF threshold. Default blend = equal-weight average of the models' probabilities with that same threshold, because the percentile blend below didn't beat it on the forward split. A blend must still pass decision 8 against the best single model. Equal weights only (searched weights overfit ~650–820 positives per snapshot). **Percentile blend (alternative)**: map each model's scores onto its own OOF score distribution (empirical CDF: the percentile of each score within that model's OOF scores), average the percentiles, and apply the threshold chosen on the OOF blend. OOF and test scores go through the same fixed mapping, so the raw threshold carries over. **Never rank test scores among themselves**: at a different churn rate their ranks shift. The OOF scores must come from models comparable to the ones scoring test.
5. **Drift checks**: (a) adversarial Nov-10 train vs Nov-20 test; (b) train users at the Nov-20 cutoff vs test users at Nov-20 (no labels needed). AUC > 0.5 in (b) can come from a different churn mix, not only different users, so pair it with a churn-rate estimate. Always exclude `1261737`.
6. **Estimate the test churn rate from model scores, never with LB probes** (corrected: probes *can* reveal information. Comparing almost identical files, such as top45 and the raw file, which differ by one user, can reveal a hidden label). **Never submit near-identical files as probes, and never infer labels or the churn rate from LB differences**. Use BBSE (invert the held-out confusion matrix) and EM prior adjustment (Saerens et al. 2002). Compare against the activity-selection explanation with within-activity-band checks.
7. **History-length invariance is a priority**, because the raw-threshold mode needs test scores not to drift. Example: a uniform history cap so Oct 21 / Nov 10 / Nov 20 all see the same window. Measure the effect on the forward split and in the drift checks.
8. **Promotion rule ("AUC + two dates")**: compare **paired per-fold differences** against the current best, with the same 3 split seeds × 5 folds (same seed = same folds). A change is kept only if **all** of these hold. **Nov 10**: mean AUC gain > std of the paired differences, and mean BalAcc gain > 0. **Oct 31** (train on closed label windows only, different churners): mean AUC gain > 0 and mean BalAcc gain > 0. BalAcc uses the training-churn-rate threshold. **Safety rule**, only for robustness changes named in advance (lean features, seed bagging): at both dates, mean AUC change ≥ −0.001 and mean BalAcc change ≥ −0.003. **Robustness rule** (user, after Stage 3; only for robustness changes such as bagging or more training data, never new features): all 4 mean changes vs V3 (AUC and BalAcc, both dates) ≥ 0, over 6 split seeds (`--rule robust`). It doesn't need to beat the noise, so passing isn't proof of a gain. Folds from different seeds reuse the same users, so never treat them as independent. The test flagged share is never a criterion for choosing features or promoting experiments (the LB threshold sweep is separate, see decision 1). Apply the rules with `scripts/compare_experiments.py`, not by eye. Always report mean ± std, and keep failed experiments on the scoreboard.
9. **Error analysis** focuses on users near the operating threshold, not the most confident errors.

## Repo organization
- `data/raw/` inputs; `data/processed/` cached feature matrices. The cache key = feature-set name + cutoff schedule + code/config hash.
- `src/`: reusable code only (config, loading, features, validation, models, blending, submission). `src/features/` has one module per feature block; feature sets are named combinations of blocks defined in config.
- `configs/`: one config per experiment (feature set, cutoffs, history cap, model, hyperparameters, seed).
- `experiments/<exp_tag>/`: config used, metrics (forward split + stacked CV, mean ± std), OOF and test predictions, importances, `notes.md`.
- `results/scoreboard.csv`: one row per experiment, for comparing models (same features) and feature ablations (same model, one block on/off).
- `submissions/`: every submission, named `<date>_<exp_tag>_<mode>.csv` (never overwritten) and copied to `submissions/latest.csv`. `submissions/log.csv` has one row per file: filename, exp_tag, forward AUC and BalAcc (mean ± std), test flagged share, and `public_lb`, which the user fills in. **Exception**: threshold sweeps go in `submissions/sweep/` as `<date>_<exp_tag>_top<share>.csv` (`scripts/threshold_sweep.py`). They're logged with an empty forward BalAcc and never change `latest.csv` or `submission.csv`.
- `notebooks/`: exploration and inspection only; they import from `src/`. `EDA.ipynb` is kept as a legacy copy.
- `run.py --config configs/<name>.yaml` is the CLI entry point.
- git: ignore data, caches and large prediction files.

## Roadmap
1. **Migration**: git + structure; port V3; reproduce the notebook's V3 feature matrices exactly (only tied `last_page` may differ); then apply each fix in its own commit (stable sort, `1261737` rule, filename, CatBoost NaN order, inner early stopping).
2. **Stage 1, validation upgrades**: forward split as primary scorer; drift checks (a) and (b); test churn-rate estimation (BBSE + EM).
3. **Stage 2, first real runs**: V3 baseline under the new validation, LGBM first, then the other families. Report: scoreboard (mean ± std), top-20 gain, top drift features for both checks, OOF vs test flagged rates, correlation between models' OOF predictions.
4. **Stage 3 (done; V3 kept, see Stage 3 results). Fixed list, in order; no variants or retries**: E1 `exposure_risk` block → E2 add the Oct 11 and Oct 16 cutoffs (weight 0.6) → E3 `listening` block (skips) → E4 remove `short_windows`, `trends`, `event_recency` and `plan_switches` together (safety rule) → E5 average 5 model seeds (safety rule). Then check the winning setup against the Stage 3 reference once, on split seeds 342/442/542, and stop. A history cap is considered only if E4 fails. Other ideas need a new plan.
5. **After Stage 3 (experiment done, combination adopted)**: one fixed experiment (lean + bagging + E2's cutoffs, see the Stage 3 results), then the submissions, then stop.
7. **Final (Dec 4)**: teammate's work reviewed; final selection `s31` + our combination; presentation notebook built (see Final selection).
6. **Done (Dec 2)**: experiments finished; see Final status. Stage 4 (experiments done): S0 safe (not the direct model), S1 passed, S2 passed (best), S3 dropped. Finalists: the combination and S2. S2's LB score (0.68749) is in; the LB rule picked the combination as the final choice. The feature and data audit (Dec 2) found nothing worth testing, so no further experiments are planned.
7. **Later ideas**: sentiment flip (`days_since_thumbs_up − days_since_thumbs_down`); friction streaks; last-3-events triggers (Downgrade/Help/Settings/Thumbs Down); daily activity regularity; recent-vs-personal-baseline ratios (`paid_ratio_20d − h_paid_ratio`, `r10_td_per_song − h_thumbs_down_per_song`); Optuna on the top 1–2 models; MLP for diversity; 3–5 seed bagging.

## Rules
- **Work only inside this repo.** Don't read, create, modify or delete anything outside it, and don't install, upgrade or remove packages in conda base, without asking first. Logs and temp files go in `.tmp/` (git-ignored); set `TMPDIR` to it when running code.
- Plan before large changes and explain why. Stop after each stage, summarize, and wait for approval.
- Small, reproducible changes; commit after each working step. Never overwrite past results: every experiment gets a unique tag.
- No final submission until asked. When asked, produce the raw-threshold version (primary) and the quantile version, both passing format asserts (header, 2,904 rows, ids match the template, int 0/1, no NaN).
