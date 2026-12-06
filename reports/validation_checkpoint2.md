# Validator Checkpoint 2: Modeling Review

**Verdict: APPROVED.** No critical issues. Nine minor items (M1 to M9) are listed in section 4 for the final report. No revision cycle was opened.

Reviewer: Validator (Claude Sonnet 5.5). Modeler: GPT 5.6 Terra (`modelId: gpt-5.6-terra` in `transcripts/agent4log/.../session.json`). The models differ, so the project rule is met. Date: 2026-12-06. Review cycle: 1 of 2 allowed (none used).
Reviewed: `src/02_features.py`, `src/03_modeling.py`, `reports/modeling_summary.md`, `reports/validation_checkpoint1.md`, `reports/revision_log.md`, tables 26 to 31, the seven cached OOF files in `outputs/models/`, `modeling_run.log`, figures 08 and 09, `submissions/submission.csv`, and the Modeler transcript.

## How I verified

I recomputed every reported metric from the cached out-of-fold (OOF) probabilities. I did not retrain the seven candidates. I ran three small extra computations, listed here so you can judge them:

1. **Probe of the Modeler's own `evaluate_configuration()`** with a `DummyClassifier`, writing its cache to `/tmp`. Five preprocessor fits, no model scores used. Purpose: observe what the Pipeline learns in each fold.
2. **One refit of `hist_gradient_boosting_regularized` on all training rows**, using the Modeler's own `fit_final_predictor()`, in `/tmp`. Reason: the cache holds OOF predictions only, so nothing saved could show that `submission.csv` came from the declared model. The submission is the deliverable, so I judged one fit (58 s) worth it.
3. **Two full-train fits of the two HGB configurations** to read `n_iter_` (early stopping). Reason: to describe the tuning accurately (finding M2).

Nothing was written to the project. I hashed all 62 files in `data/`, `src/`, `outputs/`, `reports/` and `submissions/` before and after: no differences. I did not edit any code or the submission. Nothing was sent to Kaggle.

## 1. Results for the ten requested checks

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Originals unchanged; feature script hash | **Pass** | `shasum -a 256`: `train.csv` `ea78fe32…b784`, `test.csv` `224af40e…69af`, `sample_submission.csv` `d96572c5…8b60`. All match `eda_summary.md` section 9 and tables 19 and 20. `src/02_features.py` is `f8eb8ecc0233c0c7dd7aedc4d06b70aff8f6715f66e57e738d3a4f4bf42bf76c`, the hash I recorded in the Checkpoint 1 restoration verification. `train_features.csv` (`8df233dc…a282`) and `test_features.csv` (`0c1ac159…9142`) match the hashes I recorded then. `03_modeling.py` checks the script hash before fitting and raises an error on a mismatch. |
| 2 | `load_prepared()`; `id`/`attrition` excluded | **Pass** | `03_modeling.py` calls `feature_module.load_prepared()` and then checks the column list equals the 42 `MODEL_INPUT_COLS`, with no `id` or `attrition`. I confirmed: `X_train` 699,689 x 42, `X_test` 299,867 x 42, neither has `id` or `attrition`, `y` equals the raw Yes/No labels on all rows, train ids equal the raw file. The encoded output has 80 columns in every fold and contains neither name. `X` and `y` use a 0..n-1 index, so `iloc` alignment is correct. |
| 3 | Learned preprocessing fitted inside folds via Pipeline | **Pass** | Each fold builds `Pipeline([preprocessor, model])` and calls `fit()` on the training rows only. `build_preprocessor(X_train)` returns an unfitted transformer, and `X` is used only to check column names. In my probe, the Modeler's function built five preprocessors. In all five, `StandardScaler.mean_` equals the mean of that fold's training rows, `n_samples_seen_` equals the training fold size (559,751 or 559,752), the gap to the all-rows mean is 0.44 to 1.52 in raw units, and the one-hot categories equal that fold's training categories. `scale=False` uses a pass-through for the three tree-based families. |
| 4 | Same five stratified folds, seed 42 | **Pass** | The script builds `StratifiedKFold(5, shuffle=True, random_state=42)` once in `main()` and passes the same list to every candidate. Empirical proof: the dummy OOF value in each validation fold equals the training-fold prior of my seed-42 folds exactly (0.177918, 0.177918, 0.177917, 0.177917, 0.177918). Under a different seed (7) the dummy predictions take 3 values within each fold, and the HGB fold scores change (0.8322 to 0.8363). Every cached model reproduces its stored fold scores on my seed-42 folds with a maximum difference of 0.0. Folds hold 139,938 rows (139,937 in fold 5) at prevalence 0.17791 to 0.17792. |
| 5 | Naive baseline | **Pass** | `DummyClassifier(strategy="prior")`. The OOF value is constant inside each fold, so AUC is 0.5 in all five folds (mean 0.500000, SD 0). Every candidate beats it by at least 0.329 (best 0.3348), and in every fold. A constant predictor always scores 0.5, so this is a floor and not a strong test. See M4 for a more useful reference. |
| 6 | Reported scores, SDs and comparisons vs OOF | **Pass** | Recomputed from the caches: fold scores match table 26 and the cache `fold_scores` with a maximum difference of 0.0. Means, minimum and maximum match table 27 exactly, and fold SDs (`ddof=1`) match to 1e-16. Tables 27 and 28 are identical. The report values match: HGB regularized mean 0.834753 and SD 0.000542, baseline 0.500000, ensemble 0.833585 and SD 0.000555. All OOF vectors are complete, finite and in [0, 1]. Mean OOF probability is 0.1779 to 0.1792 against a prevalence of 0.1779. |
| 7 | Tuning and selection described accurately | **Pass with corrections** | The run was a pre-specified grid of 6 configurations (2 each for Logistic Regression, Extra Trees and HGB) plus the dummy. The transcript shows one run of `03_modeling.py` and no other scored experiments. There was no hidden tuning. The statement of limitations is mostly accurate, but see M1 (selection criteria wording), M2 (what "regularized" means) and M3 (not nested). |
| 8 | Equal-weight ensemble | **Pass** | Selected members: `logistic_c_0_3`, `extra_trees_leaf_15`, `hist_gradient_boosting_regularized`, the top configuration of each family. I rebuilt the one-third average and got identical fold scores to table 29 (difference 0.0): mean 0.833585, SD 0.000555, pooled OOF 0.833581. Weights were not tuned. The report and code both state it is exploratory because the same OOF data chose the members. The ensemble is not in the submission. See M5. |
| 9 | Choice of regularized HGB | **Supported** | HGB regularized beats every other configuration in all 5 of 5 folds. Paired mean differences: Logistic 0.0035, Extra Trees (leaf 15) 0.0048, Extra Trees (leaf 5) 0.0061, ensemble 0.0012, HGB fast 0.000145 (paired SD 0.00009, still 5 of 5 folds). The HGB family is clearly best. The regularized-over-fast choice is real in every fold but tiny. Both HGB settings would be a reasonable submission. |
| 10 | Submission | **Pass** | 299,867 rows. Columns `id,attrition`, same as the sample. The `id` column equals `sample_submission.csv` and `test.csv` in the same order, with no duplicates. dtypes int64 and float64 as in the sample. No missing or infinite values. Range 0.001634 to 0.941341, all strictly between 0 and 1. Mean 0.1781 (train prevalence 0.1779). 299,867 distinct values. LF line endings. Table 31 agrees. **Reproducibility:** my single refit of the declared model through `fit_final_predictor()` matches `submission.csv` with a maximum absolute difference of 1.1e-16 and correlation 1.0. The file is the declared model's prediction. |

## 2. Leakage and Checkpoint 1 carry-forward items

| Item | Status |
|---|---|
| Target leakage | **None found.** `y` is passed to `fit()` separately. `load_prepared()` and `load_inputs()` exclude `id` and `attrition`. All 42 inputs are model-input columns from the approved script. |
| L2: label-based pruning outside folds | **Did not occur.** `03_modeling.py` has no feature selection, no reading of table 22 and no univariate screening (I searched for those terms). All 42 inputs were used by every model. The only label-dependent steps are the in-pipeline model fits and the fold-wise preprocessing. HGB early stopping holds out 10% of each training fold internally, so it never sees the validation fold. |
| L3: preprocessor inside the CV Pipeline | **Confirmed** (check 3). |
| L1: engagement and burnout timing | **Disclosed** in the modeling summary. It remains a real limitation for any early-warning claim. Carry it into the final report. |
| L9: pruning only as Pipeline step | Not applicable. No pruning was done. |
| L6 (README run order), L8 (large CSVs) | **Still open.** `README.md` is empty (0 bytes). |

## 3. Interpretation for the business reader

- Cross-validated ROC AUC is about 0.835 for the best model. Given one employee who left and one who stayed, the model scores the leaver higher about 83% of the time.
- A regularized logistic regression already reaches 0.8312. HGB adds 0.0035. Most of the signal is close to linear in the engineered features, so the simpler model gives most of the benefit and is easier to explain to HR. This is the more informative "baseline" for the final report.
- Fold SDs are about 0.0004 to 0.0008, and each fold has about 140,000 rows. Differences between families (0.003 to 0.006) are consistent across folds. Differences inside a family (0.00001 to 0.0013) are not worth acting on.
- The CV estimate is for the Kaggle-style random split. It does not address the timing limitation (L1) or calibration or fairness across groups.

## 4. Minor items (document in the final report, no revision needed)

| ID | Item | Suggested handling |
|---|---|---|
| M1 | **Selection criteria are described inaccurately.** `modeling_summary.md` says the choice "prioritizes the observed cross-validated ROC AUC, then fold-to-fold stability and practical fitting cost." The code selects only by highest mean AUC (`summary.iloc[0]`). Stability and cost played no role. HGB is not the most stable model (logistic regression has the lowest fold SD, 0.000431, against 0.000542). The model was not chosen for stability. | Final report: say it was selected by mean five-fold ROC AUC only. The Modeler may correct the sentence in `modeling_summary.md`. |
| M2 | **"Regularized" is a label for a bundle of changes.** Compared with "fast", the "regularized" model changes learning rate (0.08 to 0.05), maximum iterations (200 to 300) and L2 (1.0 to 2.0) together. The gain cannot be assigned to regularization. Early stopping also applies: on a full-train refit, `n_iter_` was 287 of 300 (regularized) and 186 of 200 (fast). Both stopped near their cap, so the iteration limit probably bounded performance and further gains may be available. | Final report: describe it as "lower learning rate, more iterations, stronger L2." Avoid claiming regularization caused the gain. Note that tuning was small and limited. |
| M3 | **Tuning is not nested.** The same five folds chose each family's setting, ranked the families and produced the quoted score, so 0.834753 is slightly optimistic. With six candidates and the margins above, the bias is much smaller than the family differences, but it is not zero. The report notes that CV information is reused but does not say the headline score is therefore not a clean estimate. | Final report: add one sentence. The Kaggle public score is a separate check. |
| M4 | **The baseline is a floor.** AUC 0.5 for a constant prediction is guaranteed. The comparison proves signal exists but not how much the boosting adds. | Final report: also compare with the logistic regression (0.8312). |
| M5 | **Ensemble result is not stated plainly.** The report gives the ensemble numbers but never says it scored lower than the best single model (0.833585 against 0.834753, lower in all 5 folds). The comment in `main()` ("If the blend has a higher mean...") describes a case that did not occur. Table 29 holds fold and pooled scores but no mean row. | Final report: state that the ensemble did not improve on HGB. |
| M6 | **Cache key is weak.** `CACHE_VERSION` is a fixed string. It does not include the hyperparameters, the feature-script hash or the data hash. A later edit to a configuration would silently reuse the old OOF file. This did not affect the current results: all caches came from the single run, and I recomputed every score from them. | Delete `outputs/models/*.npz` before any rerun with changed settings. |
| M7 | **Figures are low in information.** The baseline at 0.5 stretches the axis, so the model bars and fold lines in figures 08 and 09 overlap. The error bars are barely visible. The numbers are right. | Optional: zoom the axis to 0.82 to 0.84 for the report figure, and show the baseline as a text note. |
| M8 | **No ablation of engineered features.** All 42 inputs were used and no comparison against the raw columns was run, so the report cannot say the engineered features helped. | Final report: state this as untested. |
| M9 | `README.md` is empty (0 bytes), so the run order is undocumented (L6). `requirements.txt` has pinned versions. | Add run order before submission to the course. |

## 5. Process notes
- `modeling_summary.md` says "All configurations were fitted in this run." The log, cache timestamps and transcript agree (one run launched at 07:18 UTC, no cache reuse).
- Measured environment: `/opt/anaconda3/envs/attrition` (scikit-learn 1.7.2, pandas 2.3.3, numpy 2.3.5), the same versions as `requirements.txt`.
- The submission has not been uploaded. Nothing else is pending for the Validator.

## Final decision: APPROVED

Data integrity, input exclusions, in-fold preprocessing, shared seed-42 stratified folds, baseline, reported metrics, ensemble handling and submission format all verified independently, and the submission was reproduced exactly from the declared pipeline. The HGB family is clearly the best, and the specific choice of the regularized setting is supported only by a very small margin. Items M1 to M9 are wording or documentation points for the final report. None changes a number or the submission. I stopped here for your review.
