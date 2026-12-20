# Predicting 30-Day Hospital Readmission
This BrightLearn case study uses Python in Databricks to examine whether information available at discharge can identify admissions likely to lead to a hospital return within 30 days. The analysis considers both how many readmissions a model detects and how much follow-up work its alerts would generate.
# Data and workflow
The dataset contains 3,000 hospital admissions, including 866 that ended in a 30-day readmission (28.9%). The eight predictors cover age, recorded gender, admission type, length of stay, number of diagnoses, blood pressure, blood sugar and previous admissions.
1. Audited missing values, duplicate rows, repeated admission IDs and numeric ranges.
2. Explored predictor distributions, subgroup readmission rates and relationships with the outcome.
3. Used statistical tests, effect sizes and mutual information on the training data to assess individual predictors. All eight predictors were carried forward for model comparison.
4. Compared logistic regression, a decision tree and a random forest with a majority-class baseline using five-fold stratified cross-validation. Encoding, scaling and oversampling were fitted within the training folds.
5. Tuned logistic regression and random forest, selected a model using cross-validation average precision, and evaluated its threshold and performance on a 600-admission hold-out.

# Results

| Model | Mean validation average precision | Test average precision | Test ROC AUC | Test F1 at 0.50 |
| --- | ---: | ---: | ---: | ---: |
| Majority-class baseline | 0.289 | 0.288 | 0.500 | 0.000 |
| Logistic regression | 0.302 | 0.322 | 0.517 | 0.398 |
| Decision tree | 0.293 | 0.281 | 0.479 | 0.259 |
| Random forest | 0.309 | 0.270 | 0.478 | 0.096 |
| Tuned logistic regression | 0.302 | 0.322 | 0.517 | 0.398 |
| Tuned random forest | 0.312 | 0.279 | 0.472 | 0.194 |

The tuned random forest led during cross-validation, while logistic regression had the highest test average precision. At the selected threshold of 0.20, the tuned forest detected all 173 test readmissions but flagged 598 of 600 admissions, including 425 false alerts.

# Tools Used

| Tool | How it was used |
| --- | --- |
| Databricks | Ran the Python notebook and displayed the tables and charts. |
| PySpark | Loaded the source table for analysis. |
| Python, pandas and NumPy | Audited the data, prepared predictors and calculated summary statistics. |
| SciPy | Tested associations between predictors and readmission. |
| scikit-learn | Built preprocessing pipelines, trained and tuned models, and evaluated performance. |
| imbalanced-learn | Applied random oversampling within the training folds. |
| Matplotlib and seaborn | Visualised distributions, readmission rates, feature importance and model performance. |
# Skills Learnt
- Auditing data quality by checking missing values, duplicate records and identifiers, and numeric ranges.
- Using statistical tests, effect sizes and mutual information to assess predictors.
- Building preprocessing and resampling pipelines that keep validation data separate from model fitting.
- Comparing classifiers with stratified cross-validation and tuning hyperparameters with grid search.
- Interpreting average precision, ROC AUC and learning curves to assess performance and identify overfitting.
- Evaluating decision thresholds by weighing detected readmissions against false alerts and follow-up workload.
