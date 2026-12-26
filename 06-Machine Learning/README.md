
 Machine Learning Fundamentals

A practical collection of my Machine Learning learning journey using
Python, Pandas, NumPy, Matplotlib, and Scikit-Learn.

This section focuses on understanding the complete Machine Learning
workflow — from preparing data to training, evaluating, and comparing models.



 Topics Covered

 1. Scikit-Learn ML Workflow
- Loading datasets
- Features and target
- Train/Test Split
- Model training
- Predictions
- Basic evaluation

### 2. Data Preprocessing
- Handling missing values
- Numerical and categorical data
- Encoding categorical variables
- Feature preparation
- Data transformation

 3. Regression
- Regression problems
- Random Forest Regressor
- Making predictions
- MAE
- MSE
- RMSE
- R² Score

 4. Classification
- Classification problems
- Feature and target selection
- Train/Test Split
- Categorical encoding
- Random Forest Classifier
- Predictions
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

 5. Model Evaluation
- Model comparison
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report
- Cross-Validation



 Technologies & Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn
- Jupyter Notebook

---

 Repository Structure

```text
06-Machine-Learning/
│
├── README.md
│
├── 01-Scikit-Learn-ML-Workflow.ipynb
├── 02-Data-Preprocessing.ipynb
├── 03-Regression.ipynb
├── 04-Classification-Employee-Attrition.ipynb
├── 05-Model-Evaluation.ipynb
│
└── data/
    ├── car-sales-extended-missing-data.csv
    ├── diabetes-regression.csv
    ├── employee-attrition-classification.csv
    └── iris-model-evaluation.csv


## Probability calibration

Evaluate confidence separately from classification accuracy with the [calibration diagnostics](../../docs/PROBABILITY_CALIBRATION.md). The helper reports Brier score, equal-width expected calibration error (ECE), and reliability-bin statistics on held-out predictions; it does not fit or tune the model.
