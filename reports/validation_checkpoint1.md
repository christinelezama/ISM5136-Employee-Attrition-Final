# Validator Checkpoint 1: Feature Engineering Review

**Current status: APPROVED** after re-review of the cycle 1 revision (section 7). Sections 1 to 6 are the initial review and are kept unchanged as the record of what was found. The initial verdict below was REVISION REQUIRED and is superseded by section 7.

Reviewer: Validator (Claude Sonnet 5.5). Date: 2026-12-06. Review cycle: 1 of 2 allowed.
Reviewed: `src/01_eda.py`, `src/02_features.py`, `reports/eda_summary.md`, `reports/feature_summary.md`, `outputs/train_features.csv`, `outputs/test_features.csv`, `outputs/tables/19` to `24`, and the Feature Engineer transcript (`transcripts/agent2log/`).

I did not modify any of the Feature Engineer's files. I reran `src/02_features.py` in a scratch copy under `/tmp`, with `data/` symlinked to the original files, so the project's own outputs were not overwritten. The script only reads from `data/`, and I confirmed the hashes again afterward. I trained no predictive models. The "API smoke" runs in check 7 used 3,000 rows and 10 trees or iterations only to confirm the pipeline runs. I did not record or interpret their scores.

## Initial verdict (superseded by section 7): REVISION REQUIRED

The data preparation is sound. The checks the checkpoint asks for (hashes, target, id, consistency, missing/infinite values, fold-wise fitting, reproducibility) all pass. Three items need correction before modeling. Two are small code and documentation changes. The third is your decision to drop `high_overtime`. Details are in section 3.

## 1. Verification results

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Original datasets unchanged | **Pass** | I ran `shasum -a 256` on all three files. They match `outputs/tables/19_data_sha256.csv` and the hashes written in `eda_summary.md` section 9. I ran them again after rerunning the script. `train.csv` `ea78fe32…b784`, `test.csv` `224af40e…69af`, `sample_submission.csv` `d96572c5…8b60`. |
| 2a | Target encoding | **Pass** | `attrition` = 1 for "Yes", 0 for "No". It matches the raw labels in all 699,689 rows (124,487 ones, 575,202 zeros, 17.79%). |
| 2b | `id` excluded from features | **Pass, with a caveat** | `id` is the first column of both files. It is kept out of the preprocessor output. Train and test ids are in the same order as `train.csv`, `test.csv` and `sample_submission.csv`. The caveat for the target column is finding R2. |
| 3 | Train/test consistency | **Pass** | Columns are identical in name, order and dtype (22 float, 18 int, 5 object). Test has no `attrition` column. The five object columns are the five nominal variables. No unseen categories. |
| 4 | Missing, infinite, unsupported values | **Pass** | 0 missing and 0 infinite values in either file. The smallest denominators are `work_life_balance_score` = 1.0 and `job_level` = 1 in both train and test, so the unguarded divisions are safe. Ratio ranges are finite and similar in train and test. |
| 4b | Original values preserved | **Pass** | Every raw column except the two intentionally converted ones is identical to the source. `uses_ai_tools_at_work` is the same truth value as 0/1. `education_rank` is a fixed 0 to 3 mapping with no nulls. |
| 5 | Engineered features | **Pass, with notes** | See section 2. |
| 6 | Learned preprocessing fitted in folds | **Pass** | I ran `cross_validate` with `build_preprocessor()` inside a `Pipeline` and a `DummyClassifier`, then inspected each fold's fitted scaler. In all five folds `StandardScaler.mean_` equals the mean of that fold's training rows exactly. The largest gap between a fold's learned mean and the all-rows mean was 0.44 to 1.52 (in raw units, depending on the fold), which shows the all-rows mean is not used. The one-hot step learned 43 categories. |
| 7 | `build_preprocessor()` in a Pipeline | **Pass, with one hazard (R2)** | The pipeline works with `clone`, `set_params` and `cross_validate` (so `GridSearchCV` will work). It outputs a DataFrame with 81 columns. The smoke runs with Logistic Regression, Extra Trees and HistGradientBoosting all reached `predict_proba` on test rows. `scale=False` works for the tree models. |
| 8 | Reproducibility | **Pass** | In the scratch copy I reran `02_features.py`. `train_features.csv`, `test_features.csv` and tables 20 to 24 are byte-identical (same SHA-256) to the Feature Engineer's files. Environment: Python 3.13.18, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.3.5, scipy 1.18.1. These match `requirements.txt`. Seed 42. The script uses relative paths. |

Claims in `feature_summary.md` that I rechecked against the data and found accurate: flag counts (2,065 / 876 / 17 / 18,070 train; 878 / 366 / 3 / 7,596 test), 35,267 rows with 0 years at company, 418 with 0 working years, the 87% remote-with-commute share (125,003 of 143,068), the univariate AUCs in table 22, and the 43-input / 81-encoded-column counts.

## 2. Assessment of feature decisions

**Reasonable and supported by the EDA.** The wellbeing, workload ratio, career and pay features were all named in `eda_summary.md` section 8 or in your Feature Engineer instructions. The four inconsistency flags follow your decision 3 and EDA table 16. None of them was picked or dropped using the labels. The code has no path where a label statistic decides whether a column stays: `univariate_auc()` writes a table and nothing reads it. No feature was dropped. Excluding the remote-with-commute flag, keeping the original gender levels, and skipping group-statistic features all match your decisions.

**Label-informed design decisions.** You asked me to look beyond `high_overtime`. These are all the places where the labels shaped a design choice:

| Decision | How labels were involved | Impact | Disposition |
|---|---|---|---|
| `high_overtime` at 10 hours | The Feature Engineer printed attrition rates by overtime bin (the transcript shows cut points 0.5, 2, 4, 6, 8, 10, 12, 15) and also had the EDA decile table, then chose 10. | One chosen parameter on 700k rows. Likely a very small effect on CV scores. I did not measure it, since that would need a model. | **Revision R1.** It also adds nothing. See below. |
| Work-mode interactions only for burnout and overtime | The Feature Engineer printed attrition correlations by work mode (`corrwith(y)` for burnout, overtime, engagement, manager support) and then built interactions for two of the four. | Four deterministic columns. No threshold. The stronger differences were for engagement (-0.395 onsite vs -0.329 remote), so the choice of burnout and overtime is not obviously driven by the labels. | Keep. Document as label-informed (R3). Minor. |
| Univariate AUC table 22 | Computed on all training labels. | Descriptive. Not used to select. The feature summary quotes it as "reason" text for some features. | Keep. Do not use it for pruning outside folds (L2). |

On `high_overtime`: it is redundant as well as label-informed. Continuous `overtime_hours_per_week`, `overtime_per_wlb`, `onsite_x_overtime` and `remote_x_overtime` already carry the same information. Tree models find their own thresholds. A regularized logistic regression has no need for it once the continuous column exists. Its single-column AUC (0.580) is lower than the continuous column (0.664). I agree with your preference to keep continuous overtime and remove the flag. The remaining overtime feature `overtime_per_wlb` is a ratio of two existing columns with no threshold, so it does not raise the same concern.

## 3. Findings requiring revision (return to Feature Engineer)

### R1. Remove `high_overtime` (your decision; low leakage risk, cheap to fix)
- **Problem.** The 10-hour cut was chosen after viewing labelled overtime rates. The feature adds no information beyond the continuous column.
- **Requested change.** In `src/02_features.py`, remove the `OVERTIME_THRESHOLD` constant, the `high_overtime` column in `build_features()`, its entry in `BINARY_COLS`, and it from the `flag_summary()` loop. Keep `overtime_hours_per_week`, `overtime_per_wlb`, `onsite_x_overtime` and `remote_x_overtime`.
- **Rerun and update.** Rerun the script and update `reports/feature_summary.md` (sections 3, 4, 6, 7, 9 and any counts).
- **Expected result after the change.** 42 model inputs (before encoding), 80 columns after encoding, 15 created features (4 flags and 11 numeric), 5 binary columns (`uses_ai_tools_at_work` plus the 4 flags), `train_features.csv` 44 columns, `test_features.csv` 43 columns. Tables 20 to 24 should be regenerated. The "Items worth a decision" bullet on the threshold in section 7 should be replaced by a note that the flag was removed and why.

### R2. `get_column_groups()` treats any extra column as a numeric feature, including the target
- **Problem.** `get_column_groups()` excludes only `id`. Every other column not listed as nominal or binary becomes numeric. I confirmed: if the Modeler reads `outputs/train_features.csv`, drops `id`, and passes the frame to `build_preprocessor()`, `attrition` is scaled and passed to the model as a feature. That is silent target leakage. It would show up as a near-perfect AUC, but it is an avoidable trap in the one function the Modeler is told to use. The documentation says only that `id` is left out.
- **Requested change.** Make the function exclude both `ID` and `TARGET`, or build the numeric list explicitly from the column catalog. Either way, add an assertion that fails loudly if an unexpected column is present, and say in the docstring and report section 7 that the Modeler should pass `train_features.csv` minus `id` and `attrition`. Optionally add a small helper (for example `load_prepared()`) that returns `X_train, y, ids, X_test, test_ids`, so the Modeler does not reimplement this.
- **How I will check.** I will repeat my test of passing the CSV minus `id` only, and expect either a clean result or a clear error. The target must not appear in the encoded output.

### R3. Documentation accuracy in `feature_summary.md`
- **Problem.** Section 6 says "The EDA found onsite employees have the strongest burnout and engagement relationships and remote employees the weakest" and quotes 0.378 vs 0.329. `eda_summary.md` contains no per-work-mode correlations. I could reproduce the numbers (Onsite 0.378, Hybrid 0.370, Remote 0.329 for burnout), but they came from the Feature Engineer's own labelled exploration, not from the EDA. Section 7 also lists only the overtime threshold as label-informed.
- **Requested change.** Attribute those figures to the Feature Engineer's exploration, and list the work-mode interaction choice (and the use of table 22 in the "reason" columns) next to the threshold as places where labels informed a design choice. This is a wording fix. It does not change any feature.

## 4. Minor limitations (document, no revision needed)

| ID | Limitation | Note for the student and Modeler |
|---|---|---|
| L1 | **Engagement and burnout timing.** Your decision 1 stands. Three of the strongest features (`burnout_minus_engagement`, `engagement_x_manager_support`, `overtime_per_wlb`) are built from these or related scores. If the scores were collected near the exit date, high AUC will overstate early-warning ability. | Carry into the final report. |
| L2 | **Univariate AUCs use all training labels.** | The Modeler must not drop features using table 22 or any full-train statistic. Any feature pruning or tuning that reads labels must run inside the folds. I will check this at Checkpoint 2, including whether the reported CV score is from tuning done on the same folds. |
| L3 | **The fold check is a demonstration, not an enforcement.** `fold_check()` shows the preprocessor can be fitted per fold. Leak safety depends on the Modeler putting `build_preprocessor()` inside the Pipeline passed to cross-validation. | I verified this works. I will verify the Modeler actually does it. |
| L4 | **Redundant columns.** `burnout_minus_engagement` is an exact linear combination of two raw columns. One-hot columns are not dropped. | Harmless for trees and for regularized logistic regression. Avoid unregularized regression. |
| L5 | **Weak engineered features.** `income_per_job_level`, `income_per_career_year`, `tenure_to_career`, `remote_x_burnout`, `remote_x_overtime`, and the very rare flags have univariate AUC near 0.5. `started_working_too_early` flags 17 train and 3 test rows, so it cannot carry measurable signal. | Kept on purpose so the Modeler can test them. Not harmful. |
| L6 | **Run order and hash anchor.** `02_features.py` reads `outputs/tables/19_data_sha256.csv` and stops with an error if `01_eda.py` was never run. Table 19 is rewritten every time the EDA script runs, so by itself it only proves the files did not change since the last EDA run. The independent anchor is the hash list in `eda_summary.md` section 9, which I compared against. | Put the run order (`01_eda.py`, then `02_features.py`) in the README. |
| L7 | **Inaccurate code comment.** The comment above the Workload block says "+1 in a denominator avoids division by zero", but `overtime_per_wlb` has no +1. It is safe because `work_life_balance_score` is at least 1. | Fix the comment when the file is next edited. No effect on results. |
| L8 | **Large outputs.** `train_features.csv` is 148 MB and `test_features.csv` is 63 MB. | They can be regenerated. Consider leaving them out of any repository. |

## 5. Process notes for the student
- **Validator and Modeler models.** The project rule says the Validator must use a different LLM from the Modeler. The Feature Engineer session (`transcripts/agent2log/.../session.json`) and this Validator review both ran on Claude Sonnet 5.5. That is allowed. The Modeler has not run yet, and its agent file does not specify a model. **The Modeler session must use a model other than Claude Sonnet 5.5**, or the Checkpoint 2 review would not satisfy the rule. Please check this when you start the Modeler.
- **Validator independence from the Feature Engineer.** Same underlying model as the Feature Engineer. The rules do not forbid this. I reduced the risk by recomputing everything from the raw files and not relying on the Feature Engineer's tables.
- **Revision cycles.** This is cycle 1 of 2 for Checkpoint 1. If R1 to R3 are not resolved after the Feature Engineer's revision and my re-review, the second cycle is the last. Anything unresolved after that comes to you for decision.

## 6. What I will recheck after the revision
1. SHA-256 of the three original files.
2. Column counts (42 inputs, 80 encoded), no `high_overtime` or `OVERTIME_THRESHOLD` anywhere in code, outputs or report.
3. R2: the CSV-minus-`id` test and the per-fold scaler check.
4. A scratch-copy rerun for byte-identical reproducibility.
5. `feature_summary.md` counts and the work-mode and label-use wording.

## Initial decision (superseded by the final decision in section 7)

**REVISION REQUIRED.** Nothing found so far invalidates the data or shows leakage in the saved datasets. The required changes are R1 (remove the label-informed `high_overtime`, as you asked), R2 (stop `build_preprocessor()` from accepting the target column as a feature), and R3 (correct the source of the work-mode figures). Modeling should not begin until the Feature Engineer addresses them and I re-review. I am stopping here for your review.

---

## 7. Re-review after revision cycle 1

Date: 2026-12-06. Scope: R1 to R3 and anything the revision introduced. I did not repeat the full initial audit. I did not edit the Feature Engineer's code or reports, and I trained no predictive models. The classifier runs below used 4,000 rows and 10 trees or iterations only to confirm the pipeline accepts the inputs. I did not record or interpret their scores.

Method: I compared the revised outputs with the pre-revision snapshot I saved in `/tmp` during the initial review. I reran the revised script in a fresh scratch copy (`data/` symlinked, project outputs not touched). I stress-tested the new safeguards with my own script, not the Feature Engineer's `safeguard_check()`.

### 7.1 Results

| Item | Result | Evidence |
|---|---|---|
| R1: `high_overtime` removed | **Resolved** | No `high_overtime` or `OVERTIME_THRESHOLD` in `src/02_features.py`, the CSV headers, or tables 21 to 25. The only mentions are the removal notes in `feature_summary.md` sections 6, 7 and 8. Against my pre-revision snapshot, `high_overtime` is the only column removed from train and test. Nothing was added. Every remaining column has identical values and dtype, and the column order is preserved. Tables 21, 22 and 23 differ from the earlier versions by exactly the `high_overtime` row (checked with `diff`). Continuous `overtime_hours_per_week`, `overtime_per_wlb`, `onsite_x_overtime` and `remote_x_overtime` are all still present. |
| R2: `id` and `attrition` cannot enter model inputs | **Resolved** | See 7.2. |
| R3: documentation of work-mode figures and label-informed decisions | **Resolved** | See 7.3. |
| Original hashes unchanged | **Pass** | `shasum -a 256` on `data/*.csv` gives `ea78fe32…b784` (train), `224af40e…69af` (test) and `d96572c5…8b60` (sample submission). These match `outputs/tables/19_data_sha256.csv` and `eda_summary.md` section 9. I checked again after rerunning the script. File timestamps for `data/` are from 00:52 to 00:53, before any later stage. |
| 42 model inputs, 80 encoded features | **Pass** | `train_features.csv` has 699,689 rows and 44 columns (`id`, 42 inputs, `attrition`). `test_features.csv` has 299,867 rows and 43 columns. Every pipeline I ran produced 80 encoded columns, and each fitted classifier reported `n_features_in_` = 80. Feature catalog: 20 original numeric, 5 nominal, 1 boolean (26 retained), 1 transformed (`education_rank`), 15 created (4 flags and 11 numeric). Target still matches the raw labels in all rows. Ids still match the raw files and the sample submission order. No missing or infinite values. Train and test dtypes are equal. |
| Reproducibility | **Pass** | A fresh scratch rerun reproduced `train_features.csv`, `test_features.csv` and tables 20 to 25 byte for byte (identical SHA-256). The script finished with exit 0, "all files match", 42 inputs and 80 encoded columns. |

### 7.2 R2 detail: safeguards

- **Explicit lists.** `MODEL_INPUT_COLS` has 42 unique names. `NOMINAL_COLS`, `BINARY_COLS` and `NUMERIC_COLS` do not overlap. The set equals the input columns of the saved CSVs. `id` and `attrition` are in none of the lists. The nominal columns are the only object columns, the binary columns contain only 0 and 1, and the numeric columns are numeric.
- **`load_prepared()`.** Returns `X_train` (699,689 x 42), `X_test` (299,867 x 42), `y` (int, mean 0.1779), `train_ids` and `test_ids`. Neither X frame contains `id` or `attrition`. Column order is the same in both. Train ids match the raw file. Test ids match `sample_submission.csv` order.
- **The failure I reported in the initial review.** I passed the saved CSV with `id` and `attrition` still in the frame (and later the CSV minus `id` only) to `build_preprocessor()`. In a `Pipeline` with `cross_validate`, neither column appears in the encoded feature names. The width is 80 in all five folds, for both the clean and the dirty frame.
- **Classifiers.** For Logistic Regression, Extra Trees and HistGradientBoosting, I fitted on a frame that still held `id` and `attrition`. Each classifier received 80 features with neither name among them, and `predict_proba` worked on a test frame that has `id` and no `attrition`.
- **Strictness.** A frame with an unknown extra column, a missing input column, a re-added `high_overtime`, or a copy of the target under another name (`y`) each raises `ValueError` at `build_preprocessor()`. If an extra column appears only after the preprocessor is built, `remainder="drop"` drops it, and it does not reach the output.
- **Fold-level fitting.** For both the clean and dirty frames, in all five folds the fitted `StandardScaler` means and standard deviations equal the statistics of that fold's training rows. The one-hot category lists equal the categories found in that fold's training rows. I confirmed `fold_check()` output (table 24: 80 columns, `id_or_target_in_output` = False in every fold) and a dummy-classifier ROC AUC of 0.5 in every fold. The dummy only shows the pipeline runs.
- **`scale=False`.** Gives 80 columns and leaves raw numeric values unscaled.

### 7.3 R3 detail: documentation

- I recomputed the per-work-mode correlations from `data/train.csv`. All 12 values in the new table in `feature_summary.md` section 6 match (for example burnout 0.370 / 0.378 / 0.329, engagement -0.372 / -0.395 / -0.329). The stated gaps match too (engagement 0.066 and burnout 0.049 between onsite and remote).
- `eda_summary.md` contains none of these figures. The report now says so and attributes them to the Feature Engineer's own exploration on the training labels.
- Section 7 now lists the label-informed decisions: the `high_overtime` cut (removed), the choice of burnout and overtime for work-mode interactions, and the use of table 22 in the "Reason" column. It also says the effect cannot be measured without training a model, which is accurate.
- The univariate AUCs quoted in the report match table 22. The counts in the report (42 inputs, 80 encoded columns, 15 created, 44 and 43 file columns) match the regenerated files. I found no stale references to 81, 43 inputs, or 16 created features.

### 7.4 New issues from the revision

No critical or required issues. Minor points, to document:

| ID | Observation | Handling |
|---|---|---|
| L9 | **Dropping features requires care.** `get_column_groups()` raises an error if any of the 42 inputs is missing, so the Modeler cannot test removing a raw column by dropping it from `X`. `feature_summary.md` sections 8 and 9 say the Modeler "can test dropping" weak features. That is true only if the drop happens after the preprocessor (for example a selection step on the encoded output) or if the Feature Engineer edits the lists. | The Modeler must not edit `02_features.py`. If feature pruning is wanted, do it as a Pipeline step, and any label-based pruning must stay inside the folds (L2). |
| L10 | **Work-mode correlations are not saved to a table.** They exist only in the report and in the Feature Engineer's transcript. I reproduced them, so the figures are verified. | Documentation only. |
| L11 | **Safeguard strictness applies at build time.** An extra column added after `build_preprocessor()` is silently ignored (dropped), not flagged. This is safe because it never reaches the output. | No action. |

Still open from the initial review and not part of the required corrections. None blocks modeling:
- L1 (engagement and burnout timing limitation) carries into the final report.
- L2 (no label-based pruning outside folds) and L3 (the Modeler must put `build_preprocessor()` inside the Pipeline passed to cross-validation, using `load_prepared()`) are my first checks at Checkpoint 2. The Feature Engineer noted the same in the revision log.
- L4, L5 and L7 are unchanged or fixed. L7 (inaccurate comment) is fixed. L6 (run order in `README.md`; `README.md` is currently empty) and L8 (large CSVs) are not addressed.

### 7.5 Process notes carried forward
- The Modeler must run on a model other than Claude Sonnet 5.5, or the Checkpoint 2 review would not meet the project rule that the Validator uses a different LLM from the Modeler. Please confirm this before starting the Modeler.
- Revision cycle 1 resolved all three required items. The second cycle for this checkpoint was not needed.

## Final decision: APPROVED

R1, R2 and R3 are resolved and verified independently. The original files are unchanged, the prepared datasets have 42 model inputs that encode to 80 columns, and `id` and `attrition` cannot reach a model through `build_preprocessor()` or `load_prepared()`. The revision introduced no material issues. Modeling may begin once you have reviewed this report. I have not started it.
