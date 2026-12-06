"""03_modeling.py - Cross-validated models for employee attrition.

This script uses the approved prepared data and feature-preprocessing API from
02_features.py. Every fitted model is a Pipeline, so encoding and scaling are
learned from the training portion of each cross-validation fold only.

Run from the project root (or any directory):
    /opt/anaconda3/envs/attrition/bin/python src/03_modeling.py

Completed out-of-fold probability files are cached in outputs/models/. A later
run reuses a cache only when it was created by this script version with the
same seed and five-fold split configuration.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

# Limit parallel work before NumPy/scikit-learn import. Extra Trees is the only
# model configured to use more than one worker, and it is capped at two.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

SEED = 42
N_SPLITS = 5
EXPECTED_FEATURE_SCRIPT_SHA256 = "f8eb8ecc0233c0c7dd7aedc4d06b70aff8f6715f66e57e738d3a4f4bf42bf76c"
CACHE_VERSION = "modeling_v1_seed42_fivefold"

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
MODELS = OUT / "models"
REPORTS = ROOT / "reports"
SUBMISSIONS = ROOT / "submissions"
SAMPLE_SUBMISSION = ROOT / "data" / "sample_submission.csv"


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hash for one file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_feature_module():
    """Load and verify the approved feature-engineering API."""
    feature_script = SRC / "02_features.py"
    actual_hash = sha256_of(feature_script)
    if actual_hash != EXPECTED_FEATURE_SCRIPT_SHA256:
        raise RuntimeError(
            "src/02_features.py does not match the approved restored hash. "
            f"Expected {EXPECTED_FEATURE_SCRIPT_SHA256}; found {actual_hash}."
        )

    sys.path.insert(0, str(SRC))
    feature_module = importlib.import_module("02_features")
    if not hasattr(feature_module, "load_prepared"):
        raise RuntimeError("Approved load_prepared() is unavailable in src/02_features.py.")
    if len(feature_module.MODEL_INPUT_COLS) != 42:
        raise RuntimeError("The approved feature script must define exactly 42 model inputs.")
    return feature_module, actual_hash


def load_inputs(feature_module):
    """Load approved X/y data and verify its model-facing schema."""
    X_train, y, train_ids, X_test, test_ids = feature_module.load_prepared()
    expected_columns = list(feature_module.MODEL_INPUT_COLS)
    for name, frame in (("X_train", X_train), ("X_test", X_test)):
        if list(frame.columns) != expected_columns or frame.shape[1] != 42:
            raise RuntimeError(f"{name} does not contain the approved 42 input columns.")
        if feature_module.ID in frame.columns or feature_module.TARGET in frame.columns:
            raise RuntimeError(f"{name} contains an identifier or target column.")
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise RuntimeError("The training target must be a complete binary 0/1 series.")
    if len(X_train) != len(y) or len(X_test) != len(test_ids):
        raise RuntimeError("Prepared feature rows and IDs are misaligned.")
    return X_train, y, train_ids, X_test, test_ids


def model_definitions():
    """Return the small, pre-specified tuning set used for every CV fold."""
    return [
        {
            "name": "dummy_prior",
            "algorithm": "Dummy classifier",
            "scale": False,
            "parameters": {"strategy": "prior"},
            "estimator": DummyClassifier(strategy="prior"),
        },
        {
            "name": "logistic_c_0_3",
            "algorithm": "Logistic regression",
            "scale": True,
            "parameters": {"C": 0.3, "solver": "lbfgs", "max_iter": 400},
            "estimator": LogisticRegression(C=0.3, solver="lbfgs", max_iter=400, random_state=SEED),
        },
        {
            "name": "logistic_c_1_0",
            "algorithm": "Logistic regression",
            "scale": True,
            "parameters": {"C": 1.0, "solver": "lbfgs", "max_iter": 400},
            "estimator": LogisticRegression(C=1.0, solver="lbfgs", max_iter=400, random_state=SEED),
        },
        {
            "name": "extra_trees_leaf_5",
            "algorithm": "Extra Trees",
            "scale": False,
            "parameters": {"n_estimators": 150, "max_features": 0.7, "min_samples_leaf": 5, "n_jobs": 2},
            "estimator": ExtraTreesClassifier(
                n_estimators=150, max_features=0.7, min_samples_leaf=5,
                random_state=SEED, n_jobs=2,
            ),
        },
        {
            "name": "extra_trees_leaf_15",
            "algorithm": "Extra Trees",
            "scale": False,
            "parameters": {"n_estimators": 150, "max_features": 0.7, "min_samples_leaf": 15, "n_jobs": 2},
            "estimator": ExtraTreesClassifier(
                n_estimators=150, max_features=0.7, min_samples_leaf=15,
                random_state=SEED, n_jobs=2,
            ),
        },
        {
            "name": "hist_gradient_boosting_fast",
            "algorithm": "Histogram Gradient Boosting",
            "scale": False,
            "parameters": {"learning_rate": 0.08, "max_iter": 200, "max_leaf_nodes": 31, "l2_regularization": 1.0},
            "estimator": HistGradientBoostingClassifier(
                learning_rate=0.08, max_iter=200, max_leaf_nodes=31,
                l2_regularization=1.0, early_stopping=True, random_state=SEED,
            ),
        },
        {
            "name": "hist_gradient_boosting_regularized",
            "algorithm": "Histogram Gradient Boosting",
            "scale": False,
            "parameters": {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31, "l2_regularization": 2.0},
            "estimator": HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                l2_regularization=2.0, early_stopping=True, random_state=SEED,
            ),
        },
    ]


def cache_path(config_name: str) -> Path:
    return MODELS / f"{config_name}_oof.npz"


def load_cached_result(config_name: str, n_rows: int):
    """Load a compatible completed experiment, otherwise return None."""
    path = cache_path(config_name)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as cache:
        if str(cache["cache_version"]) != CACHE_VERSION:
            return None
        oof = cache["oof_probabilities"]
        fold_scores = cache["fold_scores"]
        if len(oof) != n_rows or len(fold_scores) != N_SPLITS:
            return None
        return oof, fold_scores


def evaluate_configuration(config, X_train, y, folds, feature_module):
    """Produce cached or newly fitted five-fold out-of-fold probabilities."""
    cached = load_cached_result(config["name"], len(X_train))
    if cached is not None:
        print(f"Reusing cached five-fold results: {config['name']}", flush=True)
        return cached, True

    oof = np.full(len(X_train), np.nan, dtype=float)
    fold_scores = []
    for fold_number, (train_index, validation_index) in enumerate(folds, start=1):
        pipeline = Pipeline([
            ("preprocessor", feature_module.build_preprocessor(X_train, scale=config["scale"])),
            ("model", clone(config["estimator"])),
        ])
        pipeline.fit(X_train.iloc[train_index], y.iloc[train_index])
        probabilities = pipeline.predict_proba(X_train.iloc[validation_index])[:, 1]
        oof[validation_index] = probabilities
        score = roc_auc_score(y.iloc[validation_index], probabilities)
        fold_scores.append(score)
        print(f"{config['name']}: fold {fold_number}/{N_SPLITS} ROC AUC = {score:.6f}", flush=True)

    if np.isnan(oof).any() or not np.isfinite(oof).all():
        raise RuntimeError(f"{config['name']} did not produce complete finite OOF probabilities.")
    np.savez_compressed(
        cache_path(config["name"]), cache_version=np.array(CACHE_VERSION),
        oof_probabilities=oof, fold_scores=np.asarray(fold_scores),
    )
    return (oof, np.asarray(fold_scores)), False


def result_tables(configurations, results):
    """Build long fold-level and concise model-summary tables."""
    fold_rows, summary_rows = [], []
    for config in configurations:
        probabilities, scores = results[config["name"]]
        for fold_number, score in enumerate(scores, start=1):
            fold_rows.append({
                "algorithm": config["algorithm"], "configuration": config["name"],
                "fold": fold_number, "roc_auc": score,
            })
        summary_rows.append({
            "algorithm": config["algorithm"],
            "configuration": config["name"],
            "mean_roc_auc": float(np.mean(scores)),
            "std_roc_auc": float(np.std(scores, ddof=1)),
            "minimum_fold_roc_auc": float(np.min(scores)),
            "maximum_fold_roc_auc": float(np.max(scores)),
            "hyperparameters": json.dumps(config["parameters"], sort_keys=True),
        })
    folds = pd.DataFrame(fold_rows)
    summary = pd.DataFrame(summary_rows).sort_values("mean_roc_auc", ascending=False).reset_index(drop=True)
    return folds, summary


def best_configurations(configurations, summary):
    """Select the highest mean-AUC configuration within each requested algorithm."""
    choices = []
    for algorithm in ("Logistic regression", "Extra Trees", "Histogram Gradient Boosting"):
        eligible = summary.loc[summary["algorithm"] == algorithm]
        selected_name = eligible.iloc[0]["configuration"]
        choices.append(next(config for config in configurations if config["name"] == selected_name))
    return choices


def evaluate_equal_weight_ensemble(selected_configs, results, y, folds):
    """Evaluate a pre-specified equal-weight blend using OOF probabilities.

    Equal weights were chosen before inspecting model scores. As the same OOF
    data selected the individual configurations, this remains exploratory rather
    than an independent estimate of a final ensemble's generalization.
    """
    oof = np.mean([results[config["name"]][0] for config in selected_configs], axis=0)
    rows = []
    for fold_number, (_, validation_index) in enumerate(folds, start=1):
        rows.append({
            "configuration": "equal_weight_three_model_ensemble",
            "fold": fold_number,
            "roc_auc": roc_auc_score(y.iloc[validation_index], oof[validation_index]),
        })
    rows.append({
        "configuration": "equal_weight_three_model_ensemble",
        "fold": "overall_oof",
        "roc_auc": roc_auc_score(y, oof),
    })
    ensemble_table = pd.DataFrame(rows)
    fold_scores = ensemble_table.loc[ensemble_table["fold"] != "overall_oof", "roc_auc"].to_numpy(dtype=float)
    return oof, fold_scores, ensemble_table


def create_figures(summary, fold_scores, ensemble_scores):
    """Save concise figures for cross-validated ROC AUC comparisons."""
    plot_summary = summary.sort_values("mean_roc_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(plot_summary["configuration"], plot_summary["mean_roc_auc"],
            xerr=plot_summary["std_roc_auc"], color="#3977a5", capsize=4)
    ax.set_xlabel("Five-fold mean ROC AUC (error bars: fold standard deviation)")
    ax.set_xlim(max(0.45, plot_summary["mean_roc_auc"].min() - 0.04), 1.0)
    ax.set_title("Employee attrition model comparison")
    fig.tight_layout()
    fig.savefig(FIGURES / "08_model_cv_roc_auc.png", dpi=160)
    plt.close(fig)

    display = fold_scores.pivot(index="fold", columns="configuration", values="roc_auc")
    display["equal_weight_three_model_ensemble"] = ensemble_scores
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for column in display.columns:
        ax.plot(display.index, display[column], marker="o", label=column)
    ax.set_xlabel("Cross-validation fold")
    ax.set_ylabel("ROC AUC")
    ax.set_xticks(range(1, N_SPLITS + 1))
    ax.set_title("ROC AUC stability by fold")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "09_model_fold_roc_auc.png", dpi=160)
    plt.close(fig)


def fit_final_predictor(final_config, X_train, y, X_test, feature_module):
    """Fit one approved pipeline on all training rows and predict test probabilities."""
    pipeline = Pipeline([
        ("preprocessor", feature_module.build_preprocessor(X_train, scale=final_config["scale"])),
        ("model", clone(final_config["estimator"])),
    ])
    pipeline.fit(X_train, y)
    return pipeline.predict_proba(X_test)[:, 1]


def write_submission(probabilities, test_ids):
    """Write and validate a submission in exactly the sample-submission format."""
    sample = pd.read_csv(SAMPLE_SUBMISSION)
    if list(sample.columns) != ["id", "attrition"]:
        raise RuntimeError("sample_submission.csv does not have the expected id and attrition columns.")
    if not sample["id"].equals(test_ids.reset_index(drop=True)):
        raise RuntimeError("Test IDs are not in the exact sample submission order.")
    submission = sample.copy()
    submission["attrition"] = probabilities
    if submission.isna().any().any() or not np.isfinite(submission["attrition"]).all():
        raise RuntimeError("Submission contains missing or non-finite probabilities.")
    if not submission["attrition"].between(0, 1).all():
        raise RuntimeError("Submission probabilities must be between zero and one.")
    submission.to_csv(SUBMISSIONS / "submission.csv", index=False)
    validation = pd.DataFrame([{
        "rows": len(submission), "columns_match_sample": list(submission.columns) == list(sample.columns),
        "id_order_matches_sample": submission["id"].equals(sample["id"]),
        "missing_probability_count": int(submission["attrition"].isna().sum()),
        "minimum_probability": float(submission["attrition"].min()),
        "maximum_probability": float(submission["attrition"].max()),
        "probabilities_in_zero_one": bool(submission["attrition"].between(0, 1).all()),
    }])
    validation.to_csv(TABLES / "31_submission_validation.csv", index=False)
    return validation


def write_report(feature_hash, summary, selected_configs, ensemble_scores, final_choice, validation, used_cache):
    """Write a measured-results report after all artifacts exist."""
    best = summary.iloc[0]
    baseline = summary.loc[summary["configuration"] == "dummy_prior"].iloc[0]
    selected_text = ", ".join(f"{config['algorithm']}: `{config['name']}`" for config in selected_configs)
    cache_text = "Some completed configurations were reused from the script cache." if any(used_cache.values()) else "All configurations were fitted in this run."
    report = f"""# Modeling Summary: Employee Attrition

Script: `src/03_modeling.py`. Random seed: {SEED}. Primary metric: ROC AUC.

## Data and leakage controls

- The approved feature script hash was verified before fitting: `{feature_hash}`.
- `load_prepared()` returned 42 approved inputs for both train and test. `id` and `attrition` were absent from model matrices.
- Each candidate was a scikit-learn `Pipeline` containing `build_preprocessor()`. The preprocessor was fitted separately on each training fold. Numerical values were scaled for Logistic Regression only.
- Five `StratifiedKFold` splits used `shuffle=True` and `random_state={SEED}`. The same saved-in-memory folds were used for every candidate.
- `{cache_text}` Cached files contain only completed out-of-fold probabilities and fold scores; they avoid refitting the same configuration on a later run.

## Baseline and tuning

The `DummyClassifier(strategy="prior")` baseline reports a constant class-prior probability. Its expected ROC AUC is 0.5; the measured fold values and all candidate results are in `outputs/tables/26_model_cv_fold_scores.csv` and `outputs/tables/27_model_performance_summary.csv`.

The tuning set was deliberately small because the dataset has 699,689 training rows. Two regularization values were assessed for Logistic Regression, two leaf-size settings for Extra Trees, and two learning-rate/iteration/regularization settings for Histogram Gradient Boosting. Hyperparameters and fold-level results are recorded, rather than hiding configuration selection behind one reported score. The selected best configuration per requested algorithm was: {selected_text}.

## Results and selection

The highest individual configuration by mean five-fold ROC AUC was `{best['configuration']}` ({best['algorithm']}), with mean {best['mean_roc_auc']:.6f} and fold standard deviation {best['std_roc_auc']:.6f}. The naive baseline mean was {baseline['mean_roc_auc']:.6f}.

An equal-weight blend of the selected Logistic Regression, Extra Trees, and Histogram Gradient Boosting models was evaluated with pre-specified one-third weights. Its mean fold ROC AUC was {np.mean(ensemble_scores):.6f} with standard deviation {np.std(ensemble_scores, ddof=1):.6f}. The weights were not optimized. However, because the same out-of-fold predictions also selected each model configuration, the ensemble result is exploratory and is not an independent performance estimate.

The final submission uses **{final_choice}**. The choice prioritizes the observed cross-validated ROC AUC, then fold-to-fold stability and practical fitting cost. The submission validation table confirms {int(validation.iloc[0]['rows']):,} rows, exact sample columns and ID order, no missing probabilities, and probabilities in [0, 1].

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
"""
    (REPORTS / "modeling_summary.md").write_text(report, encoding="utf-8")


def main():
    for directory in (TABLES, FIGURES, MODELS, REPORTS, SUBMISSIONS):
        directory.mkdir(parents=True, exist_ok=True)

    feature_module, feature_hash = load_feature_module()
    X_train, y, train_ids, X_test, test_ids = load_inputs(feature_module)
    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_train, y))

    configurations = model_definitions()
    results, used_cache = {}, {}
    for config in configurations:
        result, from_cache = evaluate_configuration(config, X_train, y, folds, feature_module)
        results[config["name"]] = result
        used_cache[config["name"]] = from_cache

    fold_table, summary = result_tables(configurations, results)
    fold_table.to_csv(TABLES / "26_model_cv_fold_scores.csv", index=False)
    summary.to_csv(TABLES / "27_model_performance_summary.csv", index=False)
    summary.to_csv(TABLES / "28_model_tuning_comparison.csv", index=False)

    selected_configs = best_configurations(configurations, summary)
    _, ensemble_scores, ensemble_table = evaluate_equal_weight_ensemble(selected_configs, results, y, folds)
    ensemble_table.to_csv(TABLES / "29_ensemble_performance.csv", index=False)
    create_figures(summary, fold_table, ensemble_scores)

    # The submission uses an individual model because it is less costly and easier
    # to reproduce. If the equal-weight blend has a higher mean than that model,
    # record it as exploratory rather than choosing it from the same OOF results.
    best_individual_name = summary.loc[summary["configuration"] != "dummy_prior"].iloc[0]["configuration"]
    final_config = next(config for config in configurations if config["name"] == best_individual_name)
    final_probabilities = fit_final_predictor(final_config, X_train, y, X_test, feature_module)
    validation = write_submission(final_probabilities, test_ids)

    final_table = pd.DataFrame([{
        "selected_submission_model": final_config["name"],
        "algorithm": final_config["algorithm"],
        "selection_mean_roc_auc": float(summary.loc[summary["configuration"] == final_config["name"], "mean_roc_auc"].iloc[0]),
        "selection_std_roc_auc": float(summary.loc[summary["configuration"] == final_config["name"], "std_roc_auc"].iloc[0]),
        "ensemble_mean_roc_auc_exploratory": float(np.mean(ensemble_scores)),
        "ensemble_selected_for_submission": False,
        "reason": "Best individual mean ROC AUC; ensemble retained as exploratory because selection and evaluation share OOF predictions.",
    }])
    final_table.to_csv(TABLES / "30_final_model_selection.csv", index=False)
    write_report(feature_hash, summary, selected_configs, ensemble_scores, final_config["name"], validation, used_cache)

    print("\nModeling completed.")
    print(summary.to_string(index=False))
    print("\nSubmission model:", final_config["name"])
    print(validation.to_string(index=False))


if __name__ == "__main__":
    main()
