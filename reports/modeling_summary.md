# Modeling Summary: Employee Attrition

Script: `src/03_modeling.py`. Random seed: 42. Primary metric: ROC AUC.

## Data and leakage controls

- The approved feature script hash was verified before fitting: `f8eb8ecc0233c0c7dd7aedc4d06b70aff8f6715f66e57e738d3a4f4bf42bf76c`.
- `load_prepared()` returned 42 approved inputs for both train and test. `id` and `attrition` were absent from model matrices.
- Each candidate was a scikit-learn `Pipeline` containing `build_preprocessor()`. The preprocessor was fitted separately on each training fold. Numerical values were scaled for Logistic Regression only.
- Five `StratifiedKFold` splits used `shuffle=True` and `random_state=42`. The same saved-in-memory folds were used for every candidate.
- `All configurations were fitted in this run.` Cached files contain only completed out-of-fold probabilities and fold scores; they avoid refitting the same configuration on a later run.

## Baseline and tuning

The `DummyClassifier(strategy="prior")` baseline reports a constant class-prior probability. Its expected ROC AUC is 0.5; the measured fold values and all candidate results are in `outputs/tables/26_model_cv_fold_scores.csv` and `outputs/tables/27_model_performance_summary.csv`.

The tuning set was deliberately small because the dataset has 699,689 training rows. Two regularization values were assessed for Logistic Regression, two leaf-size settings for Extra Trees, and two learning-rate/iteration/regularization settings for Histogram Gradient Boosting. Hyperparameters and fold-level results are recorded, rather than hiding configuration selection behind one reported score. The selected best configuration per requested algorithm was: Logistic regression: `logistic_c_0_3`, Extra Trees: `extra_trees_leaf_15`, Histogram Gradient Boosting: `hist_gradient_boosting_regularized`.

## Results and selection

The highest individual configuration by mean five-fold ROC AUC was `hist_gradient_boosting_regularized` (Histogram Gradient Boosting), with mean 0.834753 and fold standard deviation 0.000542. The naive baseline mean was 0.500000.

An equal-weight blend of the selected Logistic Regression, Extra Trees, and Histogram Gradient Boosting models was evaluated with pre-specified one-third weights. Its mean fold ROC AUC was 0.833585 with standard deviation 0.000555. The weights were not optimized. However, because the same out-of-fold predictions also selected each model configuration, the ensemble result is exploratory and is not an independent performance estimate.

The final submission uses **hist_gradient_boosting_regularized**. The choice prioritizes the observed cross-validated ROC AUC, then fold-to-fold stability and practical fitting cost. The submission validation table confirms 299,867 rows, exact sample columns and ID order, no missing probabilities, and probabilities in [0, 1].

## Business interpretation and limitations

The model predicts an attrition risk score, not a causal explanation. The strong engagement and burnout variables may have been recorded close to an employee's departure decision. If so, their apparent predictive value would overstate performance for an early-warning HR use case. Cross-validation estimates performance on a dataset with a train/test distribution similar to the Kaggle test data; it does not resolve that timing limitation.

The CV results support a comparison among the specified models, but the small tuning exercise and ensemble assessment reuse cross-validation information. A future production setting should reserve a time-based holdout dataset and re-evaluate calibration, fairness, and the availability timing of all predictors.

## Files

- Fold scores: `outputs/tables/26_model_cv_fold_scores.csv`
- Candidate summary and hyperparameters: `outputs/tables/27_model_performance_summary.csv`
- Ensemble scores: `outputs/tables/29_ensemble_performance.csv`
- Final decision: `outputs/tables/30_final_model_selection.csv`
- Submission validation: `outputs/tables/31_submission_validation.csv`
- Figures: `outputs/figures/08_model_cv_roc_auc.png`, `outputs/figures/09_model_fold_roc_auc.png`
- Submission: `submissions/submission.csv`

Status: modeling is complete. Stop here for student review before Validator Checkpoint 2.
