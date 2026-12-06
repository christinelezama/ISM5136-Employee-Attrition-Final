# EDA Summary: Employee Attrition (Kaggle PS S6E12)

Author: Exploratory Analyst. Script: `src/01_eda.py`. Tables: `outputs/tables/`. Figures: `outputs/figures/`.
All numbers below come from the script output. No models were trained and the original files were not modified.

## 1. Dataset structure

| Dataset | Rows | Columns |
|---|---|---|
| train.csv | 699,689 | 29 (id, 27 features, `attrition`) |
| test.csv | 299,867 | 28 (id, 27 features) |
| sample_submission.csv | 299,867 | 2 (`id`, `attrition`) |

- Features: 20 numeric (including small-integer scales such as `job_level` 1-5, `performance_rating` 2-5, `stock_option_level` 0-3) and 7 categorical (`gender`, `marital_status`, `education_level`, `department`, `job_role`, `work_mode`, plus boolean `uses_ai_tools_at_work`). `id` is an identifier.
- **Missing values: none** in train or test (table 02).
- **Duplicates: none.** No duplicate rows when `id` is excluded, no duplicate ids, and no ids shared between train and test (table 03).
- Test ids match the sample submission ids exactly.
- Target is stored as text ("Yes"/"No"). The submission file expects a probability in the `attrition` column, so predictions must be probabilities of "Yes" for ROC AUC.

## 2. Target distribution

| attrition | Count | Percent |
|---|---|---|
| No | 575,202 | 82.21% |
| Yes | 124,487 | 17.79% |

The classes are moderately imbalanced (about 4.6 to 1). A model that always predicts "No" gets 82.2% accuracy but a ROC AUC of 0.5, so accuracy is not a useful metric here. ROC AUC, the project metric, is not affected by the imbalance. The sample submission's constant value (0.1779) equals the training attrition rate, which is a natural naive baseline. Figure 01.

## 3. Descriptive statistics

Full tables: 05 (numeric), 06 (test numeric), 07 (categorical).

- Scores (`engagement`, `burnout`, `manager_support`, `work_life_balance`, `perceived_ai_job_risk`) are bounded 1-10 and roughly symmetric.
- Right-skewed: `monthly_income` (skew 0.77), `years_since_promotion` (1.17), `overtime_hours_per_week` (1.13), `business_travel_days_per_year` (1.01).
- Zero-heavy columns: `stock_option_level` (38% zero), `num_prior_companies` (14%), `years_at_company` (5%), `years_since_promotion` (9%), `commute_minutes` (2.6%), `training_hours` (2%).
- Outliers by the 1.5 IQR rule are small, at most 6% of rows per column (table 17). Values are plausible, so no removal is suggested.
- Categorical: `job_role` has 25 levels, `department` 8. `gender` has two rare levels ("Non-binary" 3,215 rows and "Prefer not to say" 3,074 rows, each under 0.5%). Figure 02 shows the numeric histograms.

## 4. Relationships with attrition

### Numeric features (table 08, figures 03, 04)

The strongest signals are employee experience and workload measures. Correlation is with attrition = Yes.

| Feature | Corr. | Attrition rate, lowest to highest bin |
|---|---|---|
| engagement_score | -0.379 | 52.2% (lowest decile) to 1.6% (highest) |
| burnout_score | +0.377 | 1.7% to 51.8% |
| manager_support_score | -0.291 | 42.5% to 3.8% |
| work_life_balance_score | -0.250 | 37.6% to 4.9% (verified, table 09) |
| overtime_hours_per_week | +0.241 | 6.8% to 38.2% |
| performance_rating | -0.190 | 41.1% (rating 2) to 5.6% (rating 5) |
| salary_hike_pct | -0.169 | 32.8% to 9.6% (verified, table 09) |
| years_since_promotion | +0.122 | 14.6% (lowest bin), 12.6% (second bin), then rising to 28.9% (verified, table 09) |

Observations:
- Several relationships are non-linear. Attrition accelerates at high burnout and high overtime, and at very low engagement. Tree-based models will capture this directly; linear models would benefit from binned or transformed versions.
- `years_since_promotion` is U-shaped at the low end (the lowest bin is slightly higher than the next two), then rises.
- Demographic and structural variables are weak: `age`, `total_working_years`, `training_hours`, `stock_option_level`, `business_travel_days_per_year` all have |corr| below 0.04. `job_level` (-0.053) and `monthly_income` (-0.054) are weakly negative (job level 1: 21.4% attrition, level 5: 14.2%).

### Categorical features (tables 10, 11, figure 05)

| Variable | Rate spread (max - min) | Note |
|---|---|---|
| work_mode | 12.5 points | Onsite 23.8%, Hybrid 17.1%, Remote 11.3%. By far the strongest categorical signal. |
| job_role | 3.4 points | Account Executive 19.2% vs R&D Manager 16.0%. Managers are lower. |
| gender | 3.1 points | Driven by the tiny "Prefer not to say" group (14.9%, n=3,074). Female/Male differ by 0.2 points. |
| department | 1.3 points | Sales highest (18.6%), Engineering lowest (17.3%). |
| marital_status, education_level, uses_ai_tools_at_work | under 1 point | Little signal. |

Business reading: attrition is driven mainly by the work experience (disengagement, burnout, low manager support, long overtime, poor work-life balance) and by flexibility (onsite staff leave most). These are levers HR can act on, unlike demographics.

### Correlations among features (table 13, figure 06)

Top pairs: `years_at_company` and `total_working_years` (0.82), `age` and `total_working_years` (0.77), `job_level` and `monthly_income` (0.76), `job_level` and `years_at_company` (0.72), `manager_support_score` and `engagement_score` (0.66), `overtime_hours_per_week` and `work_life_balance_score` (-0.62). Moderate collinearity matters for logistic regression coefficients but not for tree models.

## 5. Train versus test

- Numeric: the largest two-sample KS statistic (50,000-row samples) is 0.0085 and standardized mean differences are near zero (table 14). That is consistent with sampling noise.
- Categorical: the largest difference in any level's share is 0.14 percentage points (table 15).
- No unseen categories in test. Figure 07.
- Conclusion: train and test look drawn from the same distribution, so cross-validation on train should be a reliable guide to test performance.

## 6. Data quality observations (table 16)

| Check | Train rows | Test rows |
|---|---|---|
| years_at_company > total_working_years | 2,065 (0.30%) | 878 |
| years_since_promotion > years_at_company | 876 (0.13%) | 366 |
| total_working_years > age - 14 | 17 | 3 |
| Remote workers with commute_minutes > 0 | 125,003 | 53,780 |

- Small share of logically inconsistent rows. The data is synthetic (Playground series), so these are likely generator noise. They appear at the same rate in test, so keep the rows and consider flag features.
- `commute_minutes` is not zero for most Remote employees (125,003 of 143,068). It probably does not mean a real commute for them, so interpret it with caution.
- No placeholder values or impossible negatives were found. `monthly_income` minimum is 1,500, with no values at or below zero.

## 7. Leakage concerns

1. **Identifier:** `id` has no relationship with the target (attrition rate by id decile ranges from 17.52% to 18.03%, a spread of 0.5 points, against an overall rate of 17.79%; verified in table 18). Exclude it from model inputs anyway.
2. **No obvious target leakage columns.** No feature is a post-departure field (such as exit interview or termination date). Nothing perfectly separates the classes.
3. **Review-type scores** (`engagement_score`, `burnout_score`, `last_review_score`) might be measured close to the departure date in real life, which would make them symptoms of leaving and not early-warning predictors. That is a timing question I cannot answer from the data. It is worth the student's judgement for the business interpretation.
4. **Preprocessing leakage (process risk):** any scaling, encoding, imputation, binning thresholds, or target encoding must be fitted inside training folds only. Train and test do not share ids, so there is no row-level leakage.
5. Do not use the test set to compute statistics such as quantile bin edges.

## 8. Recommended features for the Feature Engineer

Keep the raw features and add simple, explainable ones.

- **Wellbeing interactions:** `burnout_score - engagement_score`, `engagement_score * manager_support_score`, and a combined "stress" index such as the mean of burnout, overtime (scaled), and reversed work-life balance.
- **Workload:** `overtime_hours_per_week` bins or a high-overtime flag (top deciles carry most of the risk), `overtime / work_life_balance_score`.
- **Career progression:** `years_since_promotion / years_at_company` (guard against zero), `years_at_company / total_working_years`, `income per job level`, `monthly_income / total_working_years`.
- **Compensation:** `salary_hike_pct` relative to the job-level or department average (computed within training folds only).
- **Work mode:** one-hot encode `work_mode`; interactions such as `work_mode x overtime` or `work_mode x burnout`.
- **Data quality flags:** `tenure_exceeds_career`, `promotion_gap_exceeds_tenure`, `zero_commute`.
- **Encoding:** one-hot for low-cardinality categoricals; for `job_role` (25 levels) use one-hot or frequency encoding (it has a weak effect). Merge or keep rare `gender` levels as "Other" for stability.
- **Low value:** `uses_ai_tools_at_work`, `education_level`, `marital_status`, `stock_option_level`, `business_travel_days_per_year`, `training_hours` show little marginal signal. Keep them for the models but do not spend effort on them.
- **Scaling:** needed for logistic regression and not for trees. Fit it inside folds.

## 9. Data integrity: SHA-256 of original files

Computed by `src/01_eda.py` (section 7) and saved in `outputs/tables/19_data_sha256.csv`. They were also checked against `shasum -a 256` and match. Recompute and compare before modeling to confirm the originals are unchanged.

| File | SHA-256 |
|---|---|
| data/train.csv | `ea78fe32aa737b9408455a424ecf45865c3d67957989d47fd7713ed82016b784` |
| data/test.csv | `224af40e82143ecb66cff90f9791b28f3b667c87d4b5fd8efe320af55b5869af` |
| data/sample_submission.csv | `d96572c5b2d1a4d138950b9665179f96ec9875c511e44153a17aa0c2e35e8b60` |

## 10. Student decisions (after review of this report)

1. **Keep `engagement_score` and `burnout_score` as predictors** because of their strong relationship with attrition. **Limitation to document:** the data does not say when these scores were collected relative to the departure decision. If they were recorded close to the exit date, they may reflect the decision to leave and not predict it, which would overstate how well the model works as an early-warning tool. Model results should be read with this in mind.
2. **Keep `job_role`** for now and evaluate its usefulness during modeling.
3. **Keep the inconsistent observations.** Do not remove or change values, since the correct values are unknown. The Feature Engineer should add indicator flags (for example `tenure_exceeds_career`, `promotion_gap_exceeds_tenure`, `zero_commute`) so models can use or ignore them.



Status: feature engineering has not started and no models have been trained.
