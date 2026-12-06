"""01_eda.py - Exploratory data analysis for employee attrition (Kaggle PS S6E12).

Reads data/train.csv and data/test.csv (read-only), writes tables to
outputs/tables/ and figures to outputs/figures/. No models are trained.
Run from anywhere: paths are relative to the project root.
"""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

TARGET = "attrition"
ID = "id"


def save_table(df, name, index=True):
    df.to_csv(TAB / name, index=index)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=120)
    plt.close()


train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
sample = pd.read_csv(DATA / "sample_submission.csv")

# Target as 0/1 in a separate column (original files are never written to)
train["y"] = (train[TARGET] == "Yes").astype(int)

features = [c for c in test.columns if c != ID]
cat_cols = [c for c in features if test[c].dtype == "object" or test[c].dtype == "bool"]
num_cols = [c for c in features if c not in cat_cols]
# Low-cardinality integer columns that behave like ordered categories
ordinal_like = [c for c in num_cols if train[c].nunique() <= 10]

# ---------------------------------------------------------------- 1. Overview
overview = pd.DataFrame({
    "dataset": ["train", "test", "sample_submission"],
    "rows": [len(train), len(test), len(sample)],
    "columns": [train.shape[1] - 1, test.shape[1], sample.shape[1]],  # train minus helper y
})
save_table(overview, "01_dataset_dimensions.csv", index=False)

dtypes = pd.DataFrame({
    "dtype": train.drop(columns="y").dtypes.astype(str),
    "n_unique_train": train.drop(columns="y").nunique(),
    "missing_train": train.drop(columns="y").isna().sum(),
    "missing_pct_train": (train.drop(columns="y").isna().mean() * 100).round(4),
})
dtypes["missing_test"] = test.isna().sum().reindex(dtypes.index)
save_table(dtypes, "02_dtypes_and_missing.csv")

dup_train = int(train.drop(columns=[ID, "y"]).duplicated().sum())
dup_test = int(test.drop(columns=[ID]).duplicated().sum())
dups = pd.DataFrame({
    "check": ["duplicate rows excluding id (train)", "duplicate rows excluding id (test)",
              "duplicate ids (train)", "duplicate ids (test)",
              "ids shared between train and test",
              "test ids match sample_submission ids"],
    "result": [dup_train, dup_test, int(train[ID].duplicated().sum()),
               int(test[ID].duplicated().sum()),
               len(set(train[ID]) & set(test[ID])),
               bool(set(test[ID]) == set(sample[ID]))],
})
save_table(dups, "03_duplicate_checks.csv", index=False)

# ---------------------------------------------------------------- 2. Target
target_counts = train[TARGET].value_counts()
target_tbl = pd.DataFrame({"count": target_counts,
                           "percent": (target_counts / len(train) * 100).round(3)})
save_table(target_tbl, "04_target_distribution.csv")
attr_rate = train["y"].mean()

plt.figure(figsize=(4.5, 4))
plt.bar(target_tbl.index, target_tbl["count"], color=["#4c72b0", "#c44e52"])
for i, (n, p) in enumerate(zip(target_tbl["count"], target_tbl["percent"])):
    plt.text(i, n, f"{p:.1f}%", ha="center", va="bottom")
plt.ylabel("Employees")
plt.title("Attrition target distribution")
save_fig("01_target_distribution.png")

# ---------------------------------------------------------------- 3. Descriptives
num_desc = train[num_cols].describe().T
num_desc["skew"] = train[num_cols].skew()
num_desc["n_zero"] = (train[num_cols] == 0).sum()
save_table(num_desc.round(3), "05_numeric_descriptives_train.csv")
save_table(test[num_cols].describe().T.round(3), "06_numeric_descriptives_test.csv")

cat_rows = []
for c in cat_cols:
    vc = train[c].astype(str).value_counts()
    for level, n in vc.items():
        cat_rows.append({"variable": c, "level": level, "count": n,
                         "percent": round(n / len(train) * 100, 2)})
save_table(pd.DataFrame(cat_rows), "07_categorical_descriptives_train.csv", index=False)

# Histograms of numeric features
n = len(num_cols)
ncols = 4
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3 * nrows))
for ax, c in zip(axes.ravel(), num_cols):
    ax.hist(train[c].dropna(), bins=40, color="#4c72b0")
    ax.set_title(c, fontsize=9)
for ax in axes.ravel()[n:]:
    ax.axis("off")
plt.suptitle("Numeric feature distributions (train)", y=1.0)
save_fig("02_numeric_histograms.png")

# ---------------------------------------------------------------- 4. Relationships
# 4a. Numeric: group means, standardized difference, correlation with target
rows = []
for c in num_cols:
    m1 = train.loc[train.y == 1, c].mean()
    m0 = train.loc[train.y == 0, c].mean()
    sd = train[c].std()
    rows.append({"feature": c, "mean_stayed": m0, "mean_left": m1,
                 "std_diff": (m1 - m0) / sd if sd > 0 else np.nan,
                 "corr_with_attrition": train[c].corr(train["y"])})
num_rel = pd.DataFrame(rows).set_index("feature")
num_rel = num_rel.reindex(num_rel["corr_with_attrition"].abs().sort_values(ascending=False).index)
save_table(num_rel.round(4), "08_numeric_vs_attrition.csv")

top = num_rel.head(12).iloc[::-1]
plt.figure(figsize=(7, 5))
plt.barh(top.index, top["corr_with_attrition"],
         color=["#c44e52" if v > 0 else "#4c72b0" for v in top["corr_with_attrition"]])
plt.axvline(0, color="black", lw=0.8)
plt.xlabel("Correlation with attrition (1 = left)")
plt.title("Top numeric features by |correlation| with attrition")
save_fig("03_numeric_correlation_with_target.png")

# 4b. Attrition rate by decile / level of numeric features
def binned_rate(col, q=10):
    if train[col].nunique() <= 12:
        grp = train[col]
    else:
        grp = pd.qcut(train[col], q=q, duplicates="drop")
    out = train.groupby(grp, observed=True)["y"].agg(["mean", "count"])
    out.index = out.index.astype(str)
    return out

rate_rows = []
for c in num_cols:
    r = binned_rate(c).reset_index()
    r.columns = ["bin", "attrition_rate", "count"]
    r.insert(0, "feature", c)
    rate_rows.append(r)
save_table(pd.concat(rate_rows), "09_attrition_rate_by_numeric_bin.csv", index=False)

top_feats = list(num_rel.index[:8])
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, c in zip(axes.ravel(), top_feats):
    r = binned_rate(c)
    ax.plot(range(len(r)), r["mean"], marker="o", color="#c44e52")
    ax.axhline(attr_rate, color="gray", ls="--", lw=0.8)
    ax.set_xticks(range(len(r)))
    ax.set_xticklabels([f"{i + 1}" for i in range(len(r))], fontsize=7)
    ax.set_title(c, fontsize=9)
    ax.set_xlabel("bin (low to high)", fontsize=8)
    ax.set_ylabel("attrition rate", fontsize=8)
plt.suptitle("Attrition rate by bin of top numeric features (dashed = overall rate)")
save_fig("04_attrition_rate_top_numeric.png")

# 4c. Categorical: attrition rate by level
cat_rate_rows = []
for c in cat_cols:
    g = train.groupby(train[c].astype(str))["y"].agg(["mean", "count"]).reset_index()
    g.columns = ["level", "attrition_rate", "count"]
    g.insert(0, "variable", c)
    cat_rate_rows.append(g)
cat_rate = pd.concat(cat_rate_rows)
save_table(cat_rate, "10_attrition_rate_by_category.csv", index=False)

spread = (cat_rate.groupby("variable")["attrition_rate"].agg(lambda s: s.max() - s.min())
          .sort_values(ascending=False).rename("rate_spread_max_minus_min"))
save_table(spread.round(4), "11_categorical_rate_spread.csv")

fig, axes = plt.subplots(3, 3, figsize=(16, 12))
for ax, c in zip(axes.ravel(), cat_cols):
    g = cat_rate[cat_rate.variable == c].sort_values("attrition_rate")
    ax.barh(g["level"], g["attrition_rate"], color="#4c72b0")
    ax.axvline(attr_rate, color="gray", ls="--", lw=0.8)
    ax.set_title(c, fontsize=10)
    ax.tick_params(labelsize=8)
for ax in axes.ravel()[len(cat_cols):]:
    ax.axis("off")
plt.suptitle("Attrition rate by category level (dashed = overall rate)")
save_fig("05_attrition_rate_by_category.png")

# 4d. Correlation heatmap among numeric features
corr = train[num_cols + ["y"]].corr()
save_table(corr.round(3), "12_numeric_correlation_matrix.csv")
plt.figure(figsize=(10, 8))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="correlation")
plt.xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
plt.yticks(range(len(corr)), corr.columns, fontsize=7)
plt.title("Correlation matrix (y = attrition)")
save_fig("06_correlation_heatmap.png")

# Strongly correlated feature pairs (multicollinearity)
pairs = []
for i, a in enumerate(num_cols):
    for b in num_cols[i + 1:]:
        pairs.append({"feature_a": a, "feature_b": b, "corr": corr.loc[a, b]})
pairs = pd.DataFrame(pairs)
pairs = pairs.reindex(pairs["corr"].abs().sort_values(ascending=False).index).head(10)
save_table(pairs.round(3), "13_top_feature_pairs_correlation.csv", index=False)

# ---------------------------------------------------------------- 5. Train vs test
def ks_stat(a, b, n=50000):
    """Two-sample Kolmogorov-Smirnov statistic on random samples (numpy only)."""
    rng = np.random.default_rng(SEED)
    a = rng.choice(a.dropna().to_numpy(), size=min(n, len(a)), replace=False)
    b = rng.choice(b.dropna().to_numpy(), size=min(n, len(b)), replace=False)
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return np.abs(cdf_a - cdf_b).max()

shift_rows = []
for c in num_cols:
    sd = train[c].std()
    shift_rows.append({"feature": c, "train_mean": train[c].mean(), "test_mean": test[c].mean(),
                       "std_mean_diff": (test[c].mean() - train[c].mean()) / sd if sd > 0 else np.nan,
                       "ks_statistic": ks_stat(train[c], test[c])})
shift = pd.DataFrame(shift_rows).set_index("feature")
save_table(shift.round(4), "14_train_vs_test_numeric.csv")

cat_shift_rows = []
for c in cat_cols:
    p_tr = train[c].astype(str).value_counts(normalize=True)
    p_te = test[c].astype(str).value_counts(normalize=True)
    both = pd.concat([p_tr.rename("train"), p_te.rename("test")], axis=1).fillna(0)
    both["abs_diff"] = (both["train"] - both["test"]).abs()
    both.insert(0, "variable", c)
    both.index.name = "level"
    cat_shift_rows.append(both.reset_index())
cat_shift = pd.concat(cat_shift_rows)
save_table(cat_shift.round(4), "15_train_vs_test_categorical.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
s = shift["ks_statistic"].sort_values()
ax.barh(s.index, s.values, color="#4c72b0")
ax.set_xlabel("KS statistic (train vs test)")
ax.set_title("Numeric feature shift")
ax.tick_params(labelsize=7)
ax = axes[1]
d = cat_shift.groupby("variable")["abs_diff"].max().sort_values()
ax.barh(d.index, d.values, color="#55a868")
ax.set_xlabel("Largest category proportion difference")
ax.set_title("Categorical feature shift")
save_fig("07_train_vs_test_shift.png")

# ---------------------------------------------------------------- 6. Quality / leakage checks
checks = []
def add(name, n_rows, note=""):
    checks.append({"check": name, "rows_train": n_rows[0], "rows_test": n_rows[1], "note": note})

def both(cond):
    return int(cond(train).sum()), int(cond(test).sum())

add("years_at_company > total_working_years", both(lambda d: d.years_at_company > d.total_working_years),
    "tenure cannot exceed career length")
add("years_since_promotion > years_at_company", both(lambda d: d.years_since_promotion > d.years_at_company),
    "promotion gap longer than tenure")
add("total_working_years > age - 14", both(lambda d: d.total_working_years > d.age - 14),
    "worked since before age 14")
add("monthly_income <= 0", both(lambda d: d.monthly_income <= 0))
add("commute_minutes == 0", both(lambda d: d.commute_minutes == 0), "may be remote workers")
add("work_mode == Remote and commute_minutes > 0",
    both(lambda d: (d.work_mode == "Remote") & (d.commute_minutes > 0)), "inconsistent if commute counts")
add("uses_ai_tools_at_work False and perceived_ai_job_risk > 0",
    both(lambda d: (d.uses_ai_tools_at_work.astype(str) == "False") & (d.perceived_ai_job_risk > 0)),
    "informational")
checks = pd.DataFrame(checks)
save_table(checks, "16_data_quality_checks.csv", index=False)

# Outlier share per numeric column (outside 1.5 IQR fences)
out_rows = []
for c in num_cols:
    q1, q3 = train[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    share = ((train[c] < q1 - 1.5 * iqr) | (train[c] > q3 + 1.5 * iqr)).mean() * 100
    out_rows.append({"feature": c, "pct_outside_1.5IQR": round(share, 2)})
save_table(pd.DataFrame(out_rows), "17_outlier_share.csv", index=False)

# Leakage probe: does row order (id) relate to the target?
train["id_decile"] = pd.qcut(train[ID], 10, labels=False)
id_rate = train.groupby("id_decile")["y"].mean()
save_table(id_rate.rename("attrition_rate").to_frame(), "18_attrition_rate_by_id_decile.csv")
print("Attrition rate by id decile:\n", id_rate.round(4).to_string())


# ---------------------------------------------------------------- 7. Data integrity
def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()

hash_tbl = pd.DataFrame({"file": [f"data/{n}" for n in ["train.csv", "test.csv", "sample_submission.csv"]],
                         "sha256": [sha256(DATA / n) for n in ["train.csv", "test.csv", "sample_submission.csv"]]})
save_table(hash_tbl, "19_data_sha256.csv", index=False)
print("\nSHA-256 of original files:\n", hash_tbl.to_string(index=False))

# Rounding / granularity: many Playground columns are synthetic and rounded
print("\n--- Console summary ---")
print(overview.to_string(index=False))
print(dups.to_string(index=False))
print(target_tbl)
print("\nTop numeric correlations:\n", num_rel[["std_diff", "corr_with_attrition"]].head(10).round(4))
print("\nCategorical rate spread:\n", spread.round(4))
print("\nTrain/test KS (max):", shift["ks_statistic"].max().round(4))
print("Cat shift (max abs diff):", cat_shift["abs_diff"].max().round(4))
print("\nQuality checks:\n", checks.to_string(index=False))
print("\nOutputs written to", FIG, "and", TAB)
