"""02_features.py - Feature engineering for employee attrition (Kaggle PS S6E12).

What this script does
  1. Verifies the original CSVs against the SHA-256 hashes recorded by 01_eda.py.
  2. Builds features with row-by-row rules only (no statistic is learned from
     the data), so train and test are transformed identically and nothing leaks.
  3. Saves the prepared datasets and summary tables to outputs/.
  4. Defines build_preprocessor(), the ONLY place where anything is learned from
     data (category lists, scaling). It is meant to be fitted inside each
     training fold. A short check below shows this works fold by fold.
  5. Defines load_prepared(), which returns X_train, y, ids, X_test, test_ids with
     `id` and `attrition` already separated from the 42 model inputs.

No predictive model is trained. Original files are only read.
Run from anywhere: paths are relative to the project root.
    conda activate attrition && python src/02_features.py
The Modeler can reuse the functions with:
    import importlib; f = importlib.import_module("02_features")   # src/ on sys.path
    X_train, y, ids, X_test, test_ids = f.load_prepared()
    pre = f.build_preprocessor(X_train, scale=True)   # put inside a Pipeline
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
TAB = OUT / "tables"

ID = "id"
TARGET = "attrition"

# Fixed, documented rules (not learned from data)
MIN_AGE_TO_WORK = 14           # used only for the "started working too early" flag
EDUCATION_ORDER = {"High School": 0, "Bachelors": 1, "Masters": 2, "PhD": 3}

# The model inputs, listed explicitly. Anything not listed here (id, attrition,
# or an unexpected extra column) can never reach a model through this file.
# Columns one-hot encoded by the preprocessor (no natural order)
NOMINAL_COLS = ["gender", "marital_status", "department", "job_role", "work_mode"]
# 0/1 columns, passed through unscaled
FLAG_COLS = ["tenure_exceeds_career", "promotion_gap_exceeds_tenure",
             "started_working_too_early", "zero_commute"]
BINARY_COLS = ["uses_ai_tools_at_work"] + FLAG_COLS
# Numeric columns: scaled inside folds when scale=True
NUMERIC_COLS = [
    "age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct",
    "years_at_company", "total_working_years", "years_since_promotion",
    "num_prior_companies", "commute_minutes", "overtime_hours_per_week",
    "business_travel_days_per_year", "training_hours", "manager_support_score",
    "burnout_score", "engagement_score", "work_life_balance_score",
    "performance_rating", "last_review_score", "perceived_ai_job_risk",
    "education_rank",
    "burnout_minus_engagement", "engagement_x_manager_support", "overtime_per_wlb",
    "promo_gap_to_tenure", "tenure_to_career", "income_per_job_level",
    "income_per_career_year", "onsite_x_burnout", "onsite_x_overtime",
    "remote_x_burnout", "remote_x_overtime"]
MODEL_INPUT_COLS = NOMINAL_COLS + BINARY_COLS + NUMERIC_COLS   # 42 columns
NOT_INPUTS = [ID, TARGET]      # kept in the saved files, never model inputs


# ------------------------------------------------------------ 1. Data integrity
def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_original_files():
    """Compare current file hashes with the ones saved by the EDA step."""
    expected = pd.read_csv(TAB / "19_data_sha256.csv")
    rows = []
    for _, r in expected.iterrows():
        current = sha256_of(ROOT / r["file"])
        rows.append({"file": r["file"], "expected_sha256": r["sha256"],
                     "current_sha256": current, "match": current == r["sha256"]})
    result = pd.DataFrame(rows)
    result.to_csv(TAB / "20_hash_verification.csv", index=False)
    if not result["match"].all():
        print(result.to_string(index=False))
        sys.exit("STOP: an original data file differs from the EDA hash.")
    return result


# ------------------------------------------------------- 2. Row-wise features
def build_features(df):
    """Return model-ready columns for train or test. Uses no fitted statistics.

    Original values are never changed or removed. New columns are added next to them.
    """
    out = df.drop(columns=[TARGET], errors="ignore").copy()

    # Cleaning / encoding with fixed rules
    out["uses_ai_tools_at_work"] = out["uses_ai_tools_at_work"].astype(int)
    out["education_rank"] = out["education_level"].map(EDUCATION_ORDER)  # ordered 0-3
    out = out.drop(columns=["education_level"])

    # Indicator flags for inconsistent observations (values left as they are)
    out["tenure_exceeds_career"] = (out["years_at_company"] > out["total_working_years"]).astype(int)
    out["promotion_gap_exceeds_tenure"] = (out["years_since_promotion"] > out["years_at_company"]).astype(int)
    out["started_working_too_early"] = (out["total_working_years"] > out["age"] - MIN_AGE_TO_WORK).astype(int)
    out["zero_commute"] = (out["commute_minutes"] == 0).astype(int)

    # Wellbeing
    out["burnout_minus_engagement"] = out["burnout_score"] - out["engagement_score"]
    out["engagement_x_manager_support"] = out["engagement_score"] * out["manager_support_score"]

    # Workload (work_life_balance_score is at least 1 in train and test, so no division by zero)
    out["overtime_per_wlb"] = out["overtime_hours_per_week"] / out["work_life_balance_score"]

    # Career progression and pay (+1 in a denominator avoids division by zero;
    # job_level is at least 1)
    out["promo_gap_to_tenure"] = out["years_since_promotion"] / (out["years_at_company"] + 1)
    out["tenure_to_career"] = out["years_at_company"] / (out["total_working_years"] + 1)
    out["income_per_job_level"] = out["monthly_income"] / out["job_level"]
    out["income_per_career_year"] = out["monthly_income"] / (out["total_working_years"] + 1)

    # Work mode interactions (Hybrid is the reference group)
    onsite = (out["work_mode"] == "Onsite").astype(int)
    remote = (out["work_mode"] == "Remote").astype(int)
    out["onsite_x_burnout"] = onsite * out["burnout_score"]
    out["onsite_x_overtime"] = onsite * out["overtime_hours_per_week"]
    out["remote_x_burnout"] = remote * out["burnout_score"]
    out["remote_x_overtime"] = remote * out["overtime_hours_per_week"]

    # Keep file size reasonable and output tidy
    float_cols = out.select_dtypes("float").columns
    out[float_cols] = out[float_cols].round(6)
    return out


# --------------------------------------- 3. Learned preprocessing (fit in folds)
def get_column_groups(features):
    """Return (nominal, binary, numeric) column lists for a feature DataFrame.

    Safeguards:
    - The groups are explicit lists, so a column is a model input only if it is
      named in this file. `id` and `attrition` are never in any group.
    - `id` and `attrition` may be present in `features` (the saved CSVs contain
      them). They are ignored.
    - Any other column that is not a known input raises an error, and so does
      a missing input column.
    """
    extra = [c for c in features.columns if c not in MODEL_INPUT_COLS + NOT_INPUTS]
    missing = [c for c in MODEL_INPUT_COLS if c not in features.columns]
    if extra or missing:
        raise ValueError(f"Unexpected columns {extra}; missing columns {missing}. "
                         f"Pass the output of build_features() or load_prepared().")
    return list(NOMINAL_COLS), list(BINARY_COLS), list(NUMERIC_COLS)


def build_preprocessor(features, scale=True):
    """Unfitted preprocessor. Call .fit() on TRAINING rows only, then .transform().

    Input: X from load_prepared(), or any frame with the 42 model input columns.
    `id` and `attrition` are never used as inputs. If they are still in the frame,
    remainder="drop" removes them from the output. The target `y` is passed to
    the model's fit() separately, not inside X.

    - One-hot encoding learns the category list. Unseen categories become all zeros.
    - StandardScaler learns each column's mean and standard deviation.
      Use scale=True for logistic regression; scale=False for tree models.
    - Binary columns pass through unchanged.
    Put this in a sklearn Pipeline with the model so cross-validation refits it
    inside every training fold.
    """
    nominal, binary, numeric = get_column_groups(features)
    numeric_step = StandardScaler() if scale else "passthrough"
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
         ("bin", "passthrough", binary),
         ("num", numeric_step, numeric)],
        remainder="drop",            # id, attrition and anything else are dropped
        verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre


def load_prepared():
    """Read the saved datasets and split them safely for modeling.

    Returns X_train, y, train_ids, X_test, test_ids. X_train and X_test contain
    only the 42 model input columns, so neither `id` nor `attrition` is in them.
    """
    train = pd.read_csv(OUT / "train_features.csv")
    test = pd.read_csv(OUT / "test_features.csv")
    X_train, X_test = train[MODEL_INPUT_COLS], test[MODEL_INPUT_COLS]
    return X_train, train[TARGET], train[ID], X_test, test[ID]


# ------------------------------------------------------------------- 4. Checks
def feature_catalog(train_feat, raw_cols):
    """One row per modeling column: where it came from and what it is."""
    nominal, binary, numeric = get_column_groups(train_feat)
    rows = []
    for c in [c for c in train_feat.columns if c not in NOT_INPUTS]:
        if c in raw_cols:
            status = "retained (original)"
        elif c == "education_rank":
            status = "transformed (from education_level)"
        else:
            status = "created"
        kind = "nominal (one-hot)" if c in nominal else "binary" if c in binary else "numeric"
        rows.append({"feature": c, "type": kind, "status": status})
    return pd.DataFrame(rows)


def univariate_auc(train_feat, y):
    """Descriptive only: ROC AUC of each single column against attrition.
    0.5 means no signal. Uses all training labels, so it is for explanation,
    not for fitting any parameter."""
    _, binary, numeric = get_column_groups(train_feat)
    rows = []
    for c in numeric + binary:
        auc = roc_auc_score(y, train_feat[c])
        rows.append({"feature": c, "auc": round(auc, 4),
                     "direction": "higher = more attrition" if auc >= 0.5 else "higher = less attrition",
                     "strength": round(abs(auc - 0.5) + 0.5, 4)})
    return pd.DataFrame(rows).sort_values("strength", ascending=False)


def flag_summary(train_feat, test_feat, y):
    rows = []
    for c in FLAG_COLS:
        flagged = train_feat[c] == 1
        rows.append({"flag": c,
                     "train_rows": int(flagged.sum()),
                     "train_pct": round(100 * flagged.mean(), 2),
                     "test_rows": int(test_feat[c].sum()),
                     "test_pct": round(100 * test_feat[c].mean(), 2),
                     "train_attrition_rate_flagged": round(y[flagged].mean(), 4),
                     "train_attrition_rate_not_flagged": round(y[~flagged].mean(), 4)})
    return pd.DataFrame(rows)


def fold_check(train_out, y, n_splits=5):
    """Show that preprocessing is fitted on each training fold only.
    No model is trained: we fit the preprocessor, transform both parts, and compare.
    `train_out` is the saved training frame WITH id and attrition still in it, on
    purpose, to show they never reach the encoded output."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    X = train_out
    full_mean = X["overtime_hours_per_week"].mean()
    rows, first_cols = [], None
    for k, (tr, va) in enumerate(skf.split(X, y), start=1):
        pre = build_preprocessor(X, scale=True)
        X_tr = pre.fit_transform(X.iloc[tr])      # learns only from the training fold
        X_va = pre.transform(X.iloc[va])           # applies what was learned
        first_cols = list(X_tr.columns) if first_cols is None else first_cols
        rows.append({
            "fold": k, "train_rows": len(tr), "validation_rows": len(va),
            "output_columns": X_tr.shape[1],
            "same_columns_as_fold_1": list(X_va.columns) == first_cols and list(X_tr.columns) == first_cols,
            "missing_values": int(X_tr.isna().sum().sum() + X_va.isna().sum().sum()),
            "id_or_target_in_output": any(c in X_tr.columns for c in NOT_INPUTS),
            "overtime_mean_learned_in_fold": round(pre.named_transformers_["num"].mean_[
                get_column_groups(X)[2].index("overtime_hours_per_week")], 5),
            "overtime_mean_all_train_rows": round(full_mean, 5),
            "scaled_overtime_mean_train_part": round(X_tr["overtime_hours_per_week"].mean(), 5),
            "scaled_overtime_mean_validation_part": round(X_va["overtime_hours_per_week"].mean(), 5)})
    return pd.DataFrame(rows), first_cols


def safeguard_check(train_out, test_feat):
    """Show that id and attrition cannot become model inputs. Uses a 50,000-row sample."""
    sample = train_out.sample(50000, random_state=SEED)
    clean = sample[MODEL_INPUT_COLS]                     # inputs only
    dirty = sample                                       # still has id and attrition
    enc_clean = build_preprocessor(clean).fit_transform(clean)
    enc_dirty = build_preprocessor(dirty).fit_transform(dirty)
    rows = []

    def record(test, passed, detail):
        rows.append({"test": test, "passed": bool(passed), "detail": detail})

    record("frame containing id and attrition: neither appears in encoded columns",
           not any(c in enc_dirty.columns for c in NOT_INPUTS), f"{enc_dirty.shape[1]} encoded columns")
    record("frame containing id and attrition: output identical to inputs-only frame",
           enc_dirty.equals(enc_clean), "same values, same column order")
    pre = build_preprocessor(dirty).fit(dirty)           # fitted WITH the target column in X
    enc_test = pre.transform(test_feat)                  # test has id but no attrition
    record("fitted with attrition in X, then applied to test (no attrition column)",
           list(enc_test.columns) == list(enc_clean.columns), f"{enc_test.shape[1]} encoded columns")
    for name, bad in [("extra column 'leak_col'", dirty.assign(leak_col=1)),
                      ("missing input column", dirty.drop(columns=["burnout_score"]))]:
        try:
            build_preprocessor(bad)
            record(f"{name}: raises an error", False, "no error raised")
        except ValueError as err:
            record(f"{name}: raises an error", True, str(err)[:70])
    X_tr, y_tr, ids_tr, X_te, ids_te = load_prepared()
    record("load_prepared(): no id or attrition in X_train / X_test",
           not any(c in X.columns for X in (X_tr, X_te) for c in NOT_INPUTS)
           and X_tr.shape[1] == X_te.shape[1] == len(MODEL_INPUT_COLS),
           f"X_train {X_tr.shape}, X_test {X_te.shape}")
    return pd.DataFrame(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)

    # 1. Integrity
    hashes = verify_original_files()
    print("SHA-256 check:", "all files match" if hashes["match"].all() else "MISMATCH")

    # 2. Load (read-only) and prepare the target
    train_raw = pd.read_csv(DATA / "train.csv")
    test_raw = pd.read_csv(DATA / "test.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    raw_cols = set(test_raw.columns)
    assert set(train_raw[TARGET].unique()) == {"Yes", "No"}, "unexpected target labels"
    y = (train_raw[TARGET] == "Yes").astype(int)          # 1 = leaves, 0 = stays

    # 3. Build features with the same function for both datasets
    train_feat = build_features(train_raw)
    test_feat = build_features(test_raw)
    assert list(train_feat.columns) == list(test_feat.columns), "train/test columns differ"
    assert (train_feat.dtypes == test_feat.dtypes).all(), "train/test dtypes differ"
    for name, d in [("train", train_feat), ("test", test_feat)]:
        numeric = d.select_dtypes("number")
        assert not d.isna().any().any(), f"missing values in {name}"
        assert np.isfinite(numeric).all().all(), f"infinite values in {name}"
    assert set(test_feat["id"]) == set(sample["id"]) and len(test_feat) == len(sample)
    unseen = {c: sorted(set(test_feat[c]) - set(train_feat[c])) for c in NOMINAL_COLS}
    assert all(len(v) == 0 for v in unseen.values()), f"unseen categories in test: {unseen}"
    # Original values untouched
    for c in ["age", "years_at_company", "total_working_years", "commute_minutes"]:
        assert (train_feat[c] == train_raw[c]).all() and (test_feat[c] == test_raw[c]).all()

    # 4. Save prepared datasets (id kept in the first column; target last in train)
    train_out = train_feat.copy()
    train_out[TARGET] = y.values
    train_out.to_csv(OUT / "train_features.csv", index=False)
    test_feat.to_csv(OUT / "test_features.csv", index=False)

    # 5. Tables for the report
    feature_catalog(train_feat, raw_cols).to_csv(TAB / "21_feature_catalog.csv", index=False)
    univariate_auc(train_feat, y).to_csv(TAB / "22_univariate_auc.csv", index=False)
    flag_summary(train_feat, test_feat, y).to_csv(TAB / "23_flag_summary.csv", index=False)
    folds, cols = fold_check(train_out, y)
    folds.to_csv(TAB / "24_fold_preprocessing_check.csv", index=False)
    safeguards = safeguard_check(train_out, test_feat)
    safeguards.to_csv(TAB / "25_safeguard_check.csv", index=False)
    assert safeguards["passed"].all(), "a safeguard check failed"
    assert len(cols) == 80 and not any(c in cols for c in NOT_INPUTS)

    # 6. Fit on all training rows, apply to test: columns must match exactly
    X_train = train_feat[MODEL_INPUT_COLS]
    X_test = test_feat[MODEL_INPUT_COLS]
    pre = build_preprocessor(X_train, scale=True)
    enc_train = pre.fit_transform(X_train)
    enc_test = pre.transform(X_test)
    assert list(enc_train.columns) == list(enc_test.columns) == cols
    assert not enc_test.isna().any().any()

    # 7. Confirm the originals are still unchanged
    verify_original_files()

    print(f"train_features: {train_out.shape}, test_features: {test_feat.shape}")
    print(f"model input columns: {X_train.shape[1]} before encoding, {enc_train.shape[1]} after encoding")
    print(f"target rate (1 = Yes): {y.mean():.4f}")
    print(folds.to_string(index=False))
    print(safeguards.to_string(index=False))
    print(flag_summary(train_feat, test_feat, y).to_string(index=False))
    print(univariate_auc(train_feat, y).to_string(index=False))


if __name__ == "__main__":
    main()
