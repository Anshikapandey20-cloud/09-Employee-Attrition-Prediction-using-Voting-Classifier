# Employee Attrition Prediction Using Voting Classifier

## Overview

This project builds a supervised binary classification pipeline to predict **employee attrition** (`Attrition`: `Yes` / `No`) using **Voting Classifier** ensembles in Python. By combining multiple diverse tree-based algorithms—**Random Forest**, **Gradient Boosting**, and **XGBoost**—the ensemble improves prediction stability and enables HR teams to identify at-risk employees early for targeted retention planning.

## Objectives

- Perform thorough Exploratory Data Analysis (EDA) across demographic, role-based, satisfaction, compensation, and static metadata features.
- Preprocess features cleanly without data leakage (dropping zero-variance/identifier columns, applying `OneHotEncoder` and `StandardScaler` inside a `ColumnTransformer` fit only on training data).
- Tune three base models (`RandomForestClassifier`, `GradientBoostingClassifier`, `XGBClassifier`) using 5-fold stratified `RandomizedSearchCV` optimizing ROC-AUC.
- Construct and compare three Voting Classifier architectures:
  1. **Hard Voting (Majority Rule)**
  2. **Soft Voting (Weighted Average)**
  3. **Soft Voting (Simple Average)**
- Evaluate all models on unseen test data using Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, and ROC Curves.

## Repository Structure

```text
09-Employee-Attrition-Prediction-Using-Voting-Classifier/
├── dataset/
│   └── original_dataset.csv
├── employee_attrition_voting_classifier.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset Description

- **Source**: `dataset/original_dataset.csv`
- **Dimensions**: 1,470 rows × 35 columns (0 missing values, 0 duplicate rows)
- **Target Variable**: `Attrition` (`Yes` = 16.1% / `No` = 83.9%)
- **Feature Categories**:
  - **Demographics & Profile**: `Age`, `Gender`, `MaritalStatus`, `Education`, `EducationField`, `DistanceFromHome`
  - **Role & Tenure**: `Department`, `JobRole`, `JobLevel`, `JobInvolvement`, `OverTime`, `BusinessTravel`, `TotalWorkingYears`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`, `NumCompaniesWorked`
  - **Satisfaction Indicators**: `EnvironmentSatisfaction`, `JobSatisfaction`, `RelationshipSatisfaction`, `WorkLifeBalance`
  - **Compensation & Performance**: `MonthlyIncome`, `DailyRate`, `HourlyRate`, `MonthlyRate`, `PercentSalaryHike`, `PerformanceRating`, `StockOptionLevel`, `TrainingTimesLastYear`
  - **Static / Identifier Metadata (Dropped)**: `EmployeeCount`, `EmployeeNumber`, `StandardHours`, `Over18`

## Methodology

1. **EDA**: Inspected target imbalance, static columns, categorical distributions, attrition rates across key groups (`OverTime`, `Department`, `BusinessTravel`, `MaritalStatus`), pairplots, correlation heatmap, and boxplots.
2. **Preprocessing (Leak-Free)**: Dropped the 4 static/identifier columns, mapped `Attrition` (`Yes` → 1, `No` → 0), performed a 75/25 stratified train-test split (`1,102` train / `368` test), and fit `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) exclusively on `X_train`.
3. **Base Model Tuning**: Tuned `RandomForestClassifier`, `GradientBoostingClassifier`, and `XGBClassifier` with 5-fold `StratifiedKFold` `RandomizedSearchCV` (`scoring='roc_auc'`).
4. **Ensemble Construction**: Built Hard Voting, Weighted Soft Voting (`weights=[1, 2, 2]`), and Simple Soft Voting (`VotingClassifier`) models and evaluated all on the held-out test set.

## Installation & Usage

1. Clone or navigate to the project directory:
   ```bash
   cd 09-Employee-Attrition-Prediction-Using-Voting-Classifier
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter and open `employee_attrition_voting_classifier.ipynb` to view or re-run all cells sequentially.

## Actual Results (Unseen Test Set, n = 368)

| Model | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (Tuned) | 0.8424 | 0.5385 | 0.1186 | 0.1944 | 0.7717 |
| Gradient Boosting (Tuned) | 0.8614 | 0.7000 | 0.2373 | 0.3544 | 0.8012 |
| XGBoost (Tuned) | 0.8641 | 0.6957 | 0.2712 | 0.3902 | 0.7839 |
| **Voting (Hard)** | **0.8641** | **0.7143** | 0.2542 | 0.3750 | — |
| **Voting (Soft - Weighted)** | **0.8641** | **0.7143** | 0.2542 | 0.3750 | **0.7943** |
| **Voting (Soft - Simple)** | 0.8587 | 0.6842 | 0.2203 | 0.3333 | 0.7921 |

- **Best Cross-Validation ROC-AUC**: Gradient Boosting (`0.8338`), followed by XGBoost (`0.8275`) and Random Forest (`0.8256`).
- **Best Test ROC-AUC among Ensembles**: **Soft Voting (Weighted)** (`0.7943`), matching Hard Voting's highest test accuracy (`0.8641`) and highest precision (`0.7143`) while providing calibrated probability scores for risk ranking.

## Conclusion

- **Weighted Soft Voting** (`weights=[1, 2, 2]`) outperformed Simple Soft Voting across every test metric and matched Hard Voting's top accuracy (`86.41%`) and precision (`71.43%`), while also enabling probability-based risk ranking (`ROC-AUC = 0.7943`).
- Because employee attrition is imbalanced (~16.1% positive class), high-precision ensembles are effective for high-confidence retention interventions, while probability thresholds from Soft Voting can be lowered when HR wants higher recall to cast a wider retention net.
