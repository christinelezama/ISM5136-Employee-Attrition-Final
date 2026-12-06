Follow the project steering instructions and your assigned role as the Feature Engineer.

Review reports/eda_summary.md before beginning. Use the Exploratory Analyst's findings and my documented decisions to prepare the data for modeling.

Please complete the following:

1. Verify that the original datasets match the SHA-256 hashes recorded during exploratory analysis.
2. Prepare the target variable for binary classification and exclude id from the predictive features while preserving it for submission.
3. Handle categorical and numerical variables appropriately.
4. Retain engagement, burnout, and job_role based on the previous analysis.
5. Explore useful engineered features, including burnout minus engagement, engagement and manager support interactions, promotion and income ratios, overtime indicators, and work mode interactions.
6. Create indicator flags for inconsistent observations rather than removing or modifying the original values.
7. Ensure training and testing features are consistent.
8. Prevent data leakage by ensuring that any preprocessing that learns from the data can be fitted separately within each training fold during cross-validation.
9. Explain which features were retained, created, or excluded and why.

Keep the code simple and appropriate for a graduate business analytics project. Avoid unnecessary feature engineering and additional libraries.

Save the script as src/02_features.py, prepared datasets in outputs/, and a summary of the transformations in reports/feature_summary.md.

Use the attrition Conda environment to execute and verify your script. Do not modify the original datasets or train predictive models.

Stop after completing feature engineering so I can review the results before the first Validator checkpoint.

I reviewed the findings from Validator Checkpoint 1 and agree with the three required revisions.

Please review reports/validation_checkpoint1.md and reports/revision_log.md.

Complete the following corrections:

R1: Remove high_overtime from the engineered features and retain the original continuous overtime variable.

R2: Update get_column_groups() and the preprocessing safeguards to ensure that attrition and id cannot accidentally be included as model inputs. Verify that the safeguards work even if the Modeler passes a dataframe containing the target column.

R3: Correct feature_summary.md to accurately attribute the work-mode correlations to your own exploratory analysis rather than the Exploratory Analyst. Document that the work-mode interaction choices were informed by the training labels.

Keep all other approved features and transformations unchanged. Do not introduce additional features or models.

Regenerate the affected datasets and tables, verify the original dataset hashes, and confirm that the preprocessing still works correctly within cross-validation folds.

Update feature_summary.md and append your completed corrections to revision_log.md. Do not overwrite previous entries or mark the revision cycle as approved. The Validator will make that decision.

Stop once the three corrections have been completed and verified. Do not begin modeling.