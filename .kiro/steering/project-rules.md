---
inclusion: always
---

# Project Guidelines

## Project Objective

Predict employee attrition using the Kaggle Playground Series S6E12 dataset. Compare multiple classification models using ROC AUC and generate a valid Kaggle submission.

## General Rules

- Keep Python code simple, readable, and organized.
- Use pandas, NumPy, matplotlib, and scikit-learn where appropriate.
- Use relative file paths so the project can run on other computers.
- Do not modify the original datasets.
- Use a consistent random seed for reproducibility.
- Do not fabricate results or performance metrics.
- Explain important decisions from a business analytics perspective.

## Agent Workflow

1. Exploratory Analyst
2. Feature Engineer
3. Validator - Checkpoint 1
4. Modeler
5. Validator - Checkpoint 2

Each agent must review the relevant outputs from the previous stage before beginning its work.

The Feature Engineer must receive approval from the Validator before modeling begins.

## Validation Rules

- The Validator must use a different underlying LLM from the Modeler.
- The Validator should identify and explain problems without directly fixing another agent's code.
- Return any necessary corrections to the responsible agent.
- Allow up to two revision cycles per checkpoint. Unresolved issues must be reviewed by the student.
- Compare final model performance against a naive baseline.
- Check for data leakage and ensure learned preprocessing is fitted within training folds.
- Verify the final submission against sample_submission.csv.

## Documentation

- Save Python scripts in src/.
- Save figures in outputs/figures/.
- Save summary tables in outputs/tables/.
- Save analysis summaries and validation reports in reports/.
- Record all actual revision cycles in reports/revision_log.md.
- Preserve previous revision entries rather than overwriting them.
- Save final predictions in submissions/submission.csv.
- Preserve authentic agent conversation exports in transcripts/.
- The student reviews each stage and makes the final decisions.

## Human Oversight

Do not automatically proceed to the next agent or stage. Present findings, explain important decisions, and allow the student to review the work before continuing.