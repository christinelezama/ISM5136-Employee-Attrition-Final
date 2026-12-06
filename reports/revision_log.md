# Revision Log

Records actual Validator-triggered revision cycles only. Existing entries are preserved. New entries are appended below.
Limit: two revision cycles per checkpoint. Unresolved issues after the second cycle go to the student.

---

## Checkpoint 1 (feature engineering), Cycle 1

- **Date opened:** 2026-12-06
- **Raised by:** Validator, review of `src/02_features.py`, `reports/feature_summary.md` and `outputs/` (full report: `reports/validation_checkpoint1.md`)
- **Returned to:** Feature Engineer
- **Validator verdict:** REVISION REQUIRED
- **Status:** OPEN. Revision requested. The Feature Engineer has not yet responded, and no code has been changed.

| ID | Issue | Requested action | Type | Status |
|---|---|---|---|---|
| R1 | `high_overtime` uses a 10-hour threshold chosen after viewing labelled overtime rates. It is redundant with continuous overtime. Student asked to keep continuous overtime and avoid label-informed thresholds. | Remove `OVERTIME_THRESHOLD`, the `high_overtime` column, its entry in `BINARY_COLS`, and its use in `flag_summary()`. Rerun the script and update tables 20 to 24 and `feature_summary.md`. Expected: 42 inputs, 80 encoded columns. | Student-directed; low leakage risk | Open |
| R2 | `get_column_groups()` excludes only `id`, so if the saved `train_features.csv` is passed in without dropping `attrition`, the target is scaled and used as a feature. | Exclude `TARGET` as well as `ID` (or use an explicit column list), add an assertion for unexpected columns, document the correct input to `build_preprocessor()`, and optionally add a loader helper. | Critical (silent target leakage path) | Open |
| R3 | `feature_summary.md` attributes per-work-mode correlations (0.378 vs 0.329) to the EDA. They are not in `eda_summary.md`. They came from the Feature Engineer's labelled exploration. | Correct the attribution and list the work-mode interaction choice and the use of table 22 as label-informed decisions. Wording only. | Documentation accuracy | Open |

Minor limitations L1 to L8 are documented in `reports/validation_checkpoint1.md` section 4. They do not require revision.

**Next step:** the student reviews this report and decides whether to send it to the Feature Engineer. After the Feature Engineer responds, the Validator re-reviews and records the outcome below. Cycle 2 is available if needed.

**Outcome of Cycle 1:** pending.

---
## Checkpoint 1, Cycle 1: Feature Engineer response
- **Date of response:** 2026-12-06
- **Responded by:** Feature Engineer, at the student's request (the student reviewed `reports/validation_checkpoint1.md` and agreed with R1 to R3)
- **Status of the corrections:** COMPLETED by the Feature Engineer and checked by the Feature Engineer. **Not approved.** The Validator has not re-reviewed them and decides whether cycle 1 is resolved. The table and status in the entry above are the Validator's and are unchanged.
- **Scope:** only R1 to R3. No new features and no models. Every other feature and transformation is unchanged.

| ID | Correction made | Files changed | Verification |
|---|---|---|---|
| R1 | Removed `OVERTIME_THRESHOLD`, the `high_overtime` column, its entry in `BINARY_COLS` and its use in `flag_summary()`. The continuous `overtime_hours_per_week`, `overtime_per_wlb`, `onsite_x_overtime` and `remote_x_overtime` are kept. | `src/02_features.py`, `outputs/train_features.csv`, `outputs/test_features.csv`, tables 21 to 24, `reports/feature_summary.md` | `grep` finds no `high_overtime` or `OVERTIME_THRESHOLD` in the script or in the CSV headers. Counts are as the Validator expected: train 44 columns, test 43, 42 model inputs, 80 encoded columns, 15 created features (4 flags and 11 numeric), 5 binary inputs. I re-ran the previous version of `build_features()` and compared it with the new CSVs: `high_overtime` is the only column removed, and every other column has identical values and order in train and test. Tables 21 to 23 differ from the earlier versions only by the removed `high_overtime` row. |
| R2 | `get_column_groups()` now returns explicit lists (`NOMINAL_COLS`, `BINARY_COLS`, `NUMERIC_COLS`; 42 inputs in total), ignores `id` and `attrition` if present, and raises a `ValueError` for any other unexpected column or any missing input column. `build_preprocessor()` now sets `remainder="drop"`, so `id`, `attrition` and other columns cannot appear in the output. Added `load_prepared()`, which returns `X_train, y, train_ids, X_test, test_ids` with `id` and `attrition` already separated (the optional helper the Validator suggested). Added `safeguard_check()` and saved its output as `outputs/tables/25_safeguard_check.csv`. `fold_check()` now receives the frame with `id` and `attrition` still in it. | `src/02_features.py`, `outputs/tables/24_fold_preprocessing_check.csv` (80 columns, new column `id_or_target_in_output`), new `outputs/tables/25_safeguard_check.csv`, `reports/feature_summary.md` section 7 | The 6 safeguard tests pass on each run. A frame containing `id` and `attrition` gives an encoded output identical to the inputs-only frame, with neither name present. A preprocessor fitted with `attrition` in X still transforms test data that has no `attrition`. An extra column and a missing column each raise a `ValueError`. `load_prepared()` returns 42 columns for train and test. I also repeated the Validator's scenario (the CSV minus `id`, `attrition` still in X) in a `Pipeline` with `cross_validate` and a `DummyClassifier`: neither column was in the 80 encoded columns. In all five folds the fitted scaler means equal the means of that fold's training rows exactly (largest gap to the all-rows mean 0.44 to 1.52 in raw units), and the one-hot step learned 43 categories. The dummy baseline's ROC AUC was 0.5 in every fold. It checks that the pipeline runs and is not a model result. |
| R3 | The per-work-mode correlations (burnout 0.378 onsite against 0.329 remote, and the other three rows) are now attributed to the Feature Engineer's own exploration on the training labels. A table of all four rows is included. Section 7 now lists the work-mode interaction choice and the use of table 22 in the "Reason" text next to the removed `high_overtime` threshold as label-informed design decisions. I also noted that the engagement difference (0.066) is larger than the burnout difference (0.049), so the labels did not decide the choice of burnout and overtime. | `reports/feature_summary.md` sections 6, 7, 8, 9 and 10 | Wording only. The correlations in the report match my printed output from the first session. I did not re-derive them from a saved table, since none was saved. |

**Hash verification.** The script compared the three original files with `outputs/tables/19_data_sha256.csv` at the start and the end of the run: all match. I also ran `shasum -a 256` on `data/*.csv` and compared the results with the hash list in `reports/eda_summary.md` section 9: all match. No original file was modified.

**Changes beyond R1 to R3.** None to features or transformations. Two small additions: `load_prepared()` (suggested by the Validator as optional) and the L7 comment fix (the Workload comment no longer claims a "+1" that `overtime_per_wlb` does not use). Comment text only, no effect on results. L6 (README run order) and L8 (file size) are not addressed, as they were not part of the requested corrections.

**Unresolved or for the Validator to judge.**
- The label-informed decisions listed in `reports/feature_summary.md` section 7 remain (work-mode interaction selection and table 22 used as explanation). They are described as minor in the Validator's report and I did not change them.
- The Modeler must use `load_prepared()` and put `build_preprocessor()` inside the Pipeline passed to cross-validation. The safeguards prevent `id` and `attrition` from entering the model, but they cannot force fold-wise fitting (L3).

**Next step:** the Validator re-reviews and records the outcome of cycle 1. This is a note from the Feature Engineer. I have not marked any item resolved or approved.

---

## Checkpoint 1, Cycle 1: Validator re-review outcome

- **Date:** 2026-12-06
- **Reviewed by:** Validator (full findings: `reports/validation_checkpoint1.md`, section 7)
- **Outcome of Cycle 1:** **RESOLVED. Checkpoint 1: APPROVED.**
- **Supersedes:** the "Status: OPEN" line and the "Outcome of Cycle 1: pending" line in the first Cycle 1 entry above. Those entries are kept unchanged as the record of what was open at the time.
- **Cycles used:** 1 of 2. The second cycle was not needed.

| ID | Validator verification | Result |
|---|---|---|
| R1 | `high_overtime` and `OVERTIME_THRESHOLD` are gone from the script, both CSVs and tables 21 to 25 (mentioned only in removal notes in the report). Compared with the pre-revision files, `high_overtime` is the only column removed. All other columns have identical values, dtypes and order. Tables 21 to 23 differ only by that row. Continuous overtime and the other overtime-based features remain. | Resolved |
| R2 | The 42 inputs are explicit lists with no `id` or `attrition`. `load_prepared()` returns 42-column `X_train` and `X_test`, with `y` and ids separate. In my own tests, a frame still containing `id` and `attrition` never exposes either to the classifier (80 encoded features for Logistic Regression, Extra Trees and HistGradientBoosting). Extra, missing, re-added `high_overtime` and a target copy named `y` raise `ValueError` at build time. In all five folds the scaler statistics and one-hot categories equal those of the fold's training rows. | Resolved |
| R3 | I recomputed the 12 per-work-mode correlations from `data/train.csv` and they match. `eda_summary.md` has no such figures, and the report now attributes them to the Feature Engineer's own exploration. Label-informed decisions (the removed threshold, the choice of work-mode interactions, the table 22 "Reason" text) are disclosed in section 7 of `feature_summary.md`. | Resolved |

**Other checks.**
- Original files are unchanged (SHA-256 matches the EDA record, checked after a rerun).
- The prepared files have 42 model inputs and 80 encoded columns.
- A rerun in a scratch copy reproduces the prepared CSVs and tables 20 to 25 byte for byte.

**New issues from the revision.** No critical or required issues. Minor notes L9 to L11 are recorded in `reports/validation_checkpoint1.md` section 7.4. The most relevant is L9: `build_preprocessor()` needs all 42 inputs, so feature pruning must be done as a Pipeline step, not by removing columns from `X`.

**Carried forward (not blocking).** L1 (engagement and burnout timing), L2 (no label-based feature pruning outside the folds), L3 (the Modeler must use `load_prepared()` and put `build_preprocessor()` inside the cross-validated Pipeline), L6 (README run order) and L8 (file size). L2 and L3 will be checked at Checkpoint 2.

**Process note.** The Modeler must run on a model other than Claude Sonnet 5.5 (the Validator's model). The student confirms this before modeling starts.

**Next step:** the student reviews this outcome and decides whether to start the Modeler. Modeling has not started.
---
## Checkpoint 1: Approved script restoration
- **Date:** 2026-12-06
- **Reason:** The student and Modeler found that `src/02_features.py` had reverted to its pre-revision version, while the Validator-approved prepared CSVs remained correct.
- **Action:** Checked for an approved source backup before restoration. No approved `.py` backup was present (only the reverted source and its bytecode cache), so I restored the Validator-approved Cycle 1 implementation from the approved correction record above.
- **Restored safeguards:** removed `high_overtime` and `OVERTIME_THRESHOLD`; restored explicit 42-column `MODEL_INPUT_COLS`; restored `load_prepared()`; restored `get_column_groups()` validation for unexpected and missing columns; restored `remainder="drop"`; restored the target/id leak checks in `fold_check()` and `safeguard_check()`.
- **Verification:** Imported the script without running `main()`; verified 42 inputs (5 nominal, 5 binary, 32 numeric), 80 encoded features, and that `id` and `attrition` are absent when a preprocessor is fitted with a frame containing both. Verified that unexpected, missing, and target-copy (`y`) columns raise `ValueError`. Verified `build_features()` matches the existing prepared test CSV for 1,000 rows. The three original-file SHA-256 hashes match the EDA anchor.
- **Outputs:** `outputs/train_features.csv`, `outputs/test_features.csv`, and existing tables were not regenerated or modified.
- **Status:** Restored to the implementation approved at Checkpoint 1. No new revision cycle, feature definition, or model result was introduced. The student reviews next.
---
## Checkpoint 1: Validator verification of the restored script
- **Date:** 2026-12-06
- **Reviewed by:** Validator (Claude Sonnet 5.5). This is a verification of the restoration recorded in the entry above. It is not a new revision cycle, and the cycle count stays at 1 of 2 used.
- **Scope:** only the restored `src/02_features.py` against the approved R1 to R3. I did not repeat the other Checkpoint 1 checks and did not edit any code or output.
- **Restored script SHA-256:** `f8eb8ecc0233c0c7dd7aedc4d06b70aff8f6715f66e57e738d3a4f4bf42bf76c` (`src/02_features.py`, 19,179 bytes). It matches the hash the Feature Engineer reported after restoration.
- **Verdict:** **RESTORATION VERIFIED. No new material issue found. Modeling may proceed.**

| Check | Method | Result |
|---|---|---|
| Reproducibility | Copied the restored script to a scratch directory (`data/` symlinked to the originals, only table 19 copied in) and ran it. Compared with the project files by SHA-256. | `train_features.csv`, `test_features.csv` and tables 20 to 25 are **byte-identical** to the project files. The project files were therefore produced by the approved logic. |
| Project files untouched | SHA-256 of all 43 files in `src/`, `outputs/`, `reports/` and `data/` before and after my checks. | No change. |
| Original data | `shasum -a 256` of the three files against the hashes in `eda_summary.md` section 9. The script's own check also passed in the scratch run. | Match |
| R1 | Searched the script and both CSVs. | No `high_overtime` or `OVERTIME_THRESHOLD`. Continuous overtime, `overtime_per_wlb` and the two overtime interactions remain. Train has 44 columns and test has 43. Created features: 4 flags and 11 numeric. |
| 42 explicit inputs | Inspected `MODEL_INPUT_COLS` and compared it with the saved CSV headers. | 42 unique names (5 nominal, 5 binary, 32 numeric), no `id` or `attrition`. The set equals the CSV columns minus `id`/`attrition`. |
| `load_prepared()` | Called it and compared with the raw files. | Returns 42-column `X_train` and `X_test` in the same order. `y` equals the raw Yes/No labels row by row. Ids keep file order, and the test ids equal the `sample_submission.csv` ids in order. |
| 80 encoded features | Fitted `build_preprocessor()` on a sample. | 80 columns (43 one-hot, 5 binary, 32 numeric). An unseen category gives an all-zero one-hot row without an error. |
| R2: target leakage | Passed the CSV minus `id` with `attrition` still in X, and the CSV with both. | Both give 80 columns, neither name appears, and the output equals the inputs-only frame. A preprocessor fitted with `attrition` in X still transforms test data without it. Logistic Regression, Extra Trees and HistGradientBoosting each saw exactly 80 features and none was `id` or `attrition` (3,000-row smoke runs, scores not recorded). |
| R2: loud failures | Added or removed columns. | `ValueError` for an extra column, a target copy named `y`, a target copy under another name, a re-added `high_overtime`, and a missing input. |
| Fold-level fitting | `Pipeline` with `build_preprocessor()` and a `DummyClassifier` in 5-fold `cross_validate` (seed 42), then inspected each fitted fold. | In every fold the scaler mean and standard deviation equal those of that fold's training rows exactly. They differ from the all-rows mean (largest gap 0.44 to 1.52 in raw units). The learned one-hot categories equal the fold's training categories, and each fold has 80 columns. The pipeline can be cloned, so `GridSearchCV` works. Baseline ROC AUC was 0.5 in every fold. |
| R3 (documentation) | Checked `reports/feature_summary.md` and the earlier log entries. | Unchanged by the restoration and consistent with the script: 42 inputs, 80 encoded features, the work-mode figures attributed to the Feature Engineer's own exploration, `high_overtime` mentioned only in removal notes. |

**Limit of this verification.** No copy of the approved script survived and no hash of it was recorded, so I cannot prove the restored file is byte-identical to the approved one. What I verified is behavior: the restored code reproduces every approved prepared file and table byte for byte, and passes the R1 to R3 behavior tests above. I treat that as equivalent for modeling. Any difference would be in comments or code layout that does not affect outputs.

**Notes for the student and Modeler (not blocking).**
1. The cause of the reversion is unknown. The restored hash above is now the reference. The Modeler should compare `shasum -a 256 src/02_features.py` with it before using the script. Keeping a copy of the file outside `src/` is advisable.
2. The Modeler must use `load_prepared()` and put `build_preprocessor()` inside the Pipeline that is cross-validated. Any feature pruning or tuning that reads labels must run inside the folds (L2, L3). I will check both at Checkpoint 2.
3. The Modeler must run on a model other than Claude Sonnet 5.5, the model used for this verification. The student confirms this before modeling starts.
4. If the Modeler regenerates the prepared files or tables with `02_features.py`, the output hashes must match the project files (`train_features.csv` `8df233dc96c2c14c…`, `test_features.csv` `0c1ac15922e9271e…`).

**Next step:** the student reviews this verdict and starts the Modeler. No modeling has taken place and no modeling files exist yet.

---
## Checkpoint 2 (modeling): Validator outcome
- **Date:** 2026-12-06
- **Reviewed by:** Validator (Claude Sonnet 5.5). Modeler: GPT 5.6 Terra (`modelId: gpt-5.6-terra`), so the different-LLM rule is met. Full findings: `reports/validation_checkpoint2.md`.
- **Outcome:** **APPROVED.** No critical issues and no revision requested. **No revision cycle was opened** (0 of 2 used for Checkpoint 2).
- **Scope:** `src/02_features.py` hash, `src/03_modeling.py`, `reports/modeling_summary.md`, tables 26 to 31, the seven cached OOF files, figures 08 and 09, `submissions/submission.csv`, and the Modeler transcript. I edited no Modeler file and did not touch the submission. A before-and-after SHA-256 of all 62 files in `data/`, `src/`, `outputs/`, `reports/` and `submissions/` showed no change.
- **Additional computation (not a retrain of the candidates):** one probe of the Modeler's `evaluate_configuration()` with a dummy model (fold-wise fitting), one refit of `hist_gradient_boosting_regularized` on all training rows to confirm the submission came from the declared model (max difference 1.1e-16), and two full-train HGB fits to read `n_iter_`. All ran in `/tmp`.

| Check | Result |
|---|---|
| Original data and feature-script SHA-256 | Match (`02_features.py` `f8eb8ecc…bf76c`) |
| `load_prepared()`, no `id` or `attrition` in inputs | Pass |
| Preprocessing fitted per training fold inside a Pipeline | Pass (scaler means and one-hot categories equal each fold's training rows) |
| Same five-fold stratified splits, seed 42 | Pass (confirmed by the dummy OOF equalling each fold's training prior) |
| Naive baseline and comparison | Pass (AUC 0.5 in every fold; best model 0.834753) |
| Reported scores and SDs vs cached OOF | Exact match (difference 0.0; SD to 1e-16) |
| Ensemble (equal weight, exploratory) | Recomputed exactly: mean 0.833585. It does not beat HGB in any fold |
| HGB regularized choice | Supported (best in 5 of 5 folds; margin over HGB fast only 0.000145) |
| Submission format, IDs, probabilities | Pass (299,867 rows, `id,attrition`, sample ID order, all values in (0, 1)) |
| Target leakage, label-based pruning outside folds | None found |

**Minor items for the final report (no revision):** M1 selection criteria are described as including stability and cost, but the code selects by mean AUC only. M2 "regularized" bundles three changes, and early stopping stopped near the iteration cap (287 of 300). M3 tuning is not nested, so 0.834753 is slightly optimistic. M4 the 0.5 baseline is a floor, so also compare with logistic regression (0.8312). M5 state that the ensemble did not improve on HGB. M6 the cache key ignores hyperparameters and script hash. M7 the figures have a compressed scale. M8 no ablation of engineered features. M9 `README.md` is empty (L6). Carried forward from Checkpoint 1: L1 (engagement and burnout timing) and L8 (large CSVs).

**Next step:** the student reviews `reports/validation_checkpoint2.md` and decides on the final report and any Kaggle submission. Nothing has been submitted to Kaggle.
