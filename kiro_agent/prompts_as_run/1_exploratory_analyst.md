I am working on an employee attrition prediction project for my ISM 5136 Data Analytics and Mining for Business course.

Follow the project steering instructions and your assigned role as the Exploratory Analyst.

Use the original datasets in the data folder to conduct an exploratory analysis.

Please complete the following:

1. Examine the dataset dimensions, variables, data types, missing values, and duplicates.
2. Examine the distribution of the attrition target variable and identify any class imbalance.
3. Generate descriptive statistics for numerical and categorical variables.
4. Analyze the relationships between employee characteristics and attrition.
5. Create relevant visualizations that help explain the main findings.
6. Compare the training and testing datasets for potential distribution differences.
7. Identify potential data leakage concerns and recommend useful features for the Feature Engineer.

Keep the code straightforward and appropriate for a graduate business analytics project. Use pandas, NumPy, and matplotlib.

Save the Python script as src/01_eda.py, the visualizations in outputs/figures/, the summary tables in outputs/tables/, and the findings in reports/eda_summary.md.

Use the attrition Conda environment to execute the script. Do not modify the original datasets or train any predictive models.

Run the script, verify the outputs, and summarize your findings. Stop after completing the exploratory analysis so I can review the results before proceeding to feature engineering.
Thank you. I reviewed the exploratory analysis and would like to proceed with the following decisions:

1. Keep engagement and burnout as predictors since they show strong relationships with attrition. However, document the uncertainty regarding when these scores were collected as a potential limitation.
2. Keep job_role in the dataset for now and evaluate its usefulness during modeling.
3. Keep the inconsistent observations and recommend creating indicator flags rather than removing or changing values without knowing the correct information.

Please verify the work-life balance, salary hike, and ID decile statistics directly from the data rather than relying on visual estimates.

Also, verify and record the SHA-256 hashes of the original datasets for future data integrity checks.

Update eda_summary.md with the verified statistics and my decisions. Do not begin feature engineering or train any models. Stop after completing these updates.