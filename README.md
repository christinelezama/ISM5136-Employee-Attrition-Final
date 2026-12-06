# Employee Attrition Prediction

ISM 5136 – Data Analytics and Mining for Business  
Florida State University  
Christine Lezama and Anna Castillo


## Project Overview

For this project, we chose the Kaggle Playground Series Season 6, Episode 12 competition, which focuses on predicting employee attrition. Our goal was to understand what factors are associated with employees leaving a company and determine which classification model performs best.

Competition link: https://www.kaggle.com/competitions/playground-series-s6e12

## Data

The training dataset contains 699,689 observations, and the testing dataset contains 299,867 observations. The original data contains 27 predictor variables, including information about employee demographics, compensation, work environment, engagement, and burnout.

After feature engineering, we had 42 input variables. The target variable is attrition, and the competition uses ROC AUC to evaluate model performance.

The original datasets can be downloaded directly from Kaggle.

## Agent Workflow

We used four agents in Kiro to complete the project:

- Exploratory Analyst: Claude Sonnet 5.5
- Feature Engineer: Claude Sonnet 5.5
- Modeler: GPT 5.6 Terra
- Validator: Claude Sonnet 5.5

The Validator reviewed the work after feature engineering and again after modeling. During the first checkpoint, three issues were identified and returned to the Feature Engineer for correction. The corrections were reviewed and approved. A later issue with the saved feature engineering script was also resolved and verified.

The second checkpoint was approved without requiring additional revisions.

## Model Results

We compared three classification algorithms using five-fold stratified cross-validation. We also included a naive baseline and tested an ensemble to see whether combining the models improved performance.

The mean ROC AUC scores were:

- Naive baseline: 0.50000
- Logistic Regression: 0.83121
- Extra Trees: 0.82999
- Histogram Gradient Boosting: 0.83475
- Ensemble: 0.83359

We selected Histogram Gradient Boosting because it had the highest mean ROC AUC. The ensemble did not improve performance, so we decided to use the individual model for our final submission.

Our final Kaggle public leaderboard score was 0.83599.

## Folder Organization

- .kiro: Agent configurations and steering instructions
- kiro_agent: Agent instructions and prompts
- kiro_steering: Project rules
- data: Original datasets
- src: Python scripts
- outputs: Figures, tables, and generated data
- reports: Agent summaries, validation reports, and revision log
- transcripts: Exported agent conversations
- submissions: Final prediction file
- submission_proof: Screenshot of the Kaggle submission

## Running the Code

The project was completed using Python 3.13. The required libraries are listed in requirements.txt.

Install the libraries using:

`python -m pip install -r requirements.txt`

Make sure train.csv, test.csv, and sample_submission.csv are in the data folder.

Run the scripts in the following order:

1. `python src/01_eda.py`
2. `python src/02_features.py`
3. `python src/03_modeling.py`

The final predictions are saved in submissions/submission.csv.

If the model parameters or preprocessing are changed, delete the existing .npz files in outputs/models before running the modeling script again.

## Limitations

One limitation is that we do not know when the engagement and burnout scores were collected relative to an employee leaving the company. We also used the same cross-validation folds for hyperparameter selection and model evaluation, which could slightly overestimate performance. Although we created several new features, we did not individually test how much each contributed to the final model's performance.