# Heart Disease Prediction (Framingham 10-Year CHD Risk)

End-to-end machine learning and exploratory data analysis (EDA) pipeline predicting 10-year risk of Coronary Heart Disease (`TenYearCHD`) on the Framingham Heart Study dataset.

## Project Overview

This project builds a reproducible binary classification pipeline in [Heart_Disease_Prediction.ipynb](Heart_Disease_Prediction.ipynb) using [framingham.csv](framingham.csv) (**4,240 records, 16 columns**). It covers:

- Data auditing, missing-value visualization (`missingno`), mean imputation, and row filtering
- Categorical feature engineering (`Age_grp`, `BMI_Group`) and encoding (`LabelEncoder`, one-hot encoding example)
- Univariate, bivariate, and multivariate EDA across demographic, behavioral, and clinical features
- Leak-free train/test splitting, **SMOTE** class balancing, and feature standardization
- Baseline (continuous features) vs. optimized (continuous + categorical features) **Logistic Regression**
- **10-fold Stratified Cross-Validation** inside an `imblearn` pipeline (`ROC-AUC`, `Log Loss`, `Accuracy`)
- Confusion matrix, classification report, and standardized feature coefficient analysis

---

## Repository Structure

| File | Description |
| :--- | :--- |
| [framingham.csv](framingham.csv) | Raw Framingham Heart Study dataset (`4,240` rows × `16` columns) |
| [Heart_Disease_Prediction.ipynb](Heart_Disease_Prediction.ipynb) | Full notebook containing cleaning, EDA, SMOTE balancing, modeling, CV, and interpretation |
| [README.md](README.md) | Project summary and technical documentation |

---

## Dataset & Data Cleaning

### Raw Dataset (`framingham.csv`)
- **Shape:** `4,240` rows × `16` columns (`9 float64`, `7 int64`)
- **Target:** `TenYearCHD` (`0` = No CHD, `1` = 10-year CHD)
- **Non-clinical feature dropped:** `education` (had 105 missing values)

### Missing Value Handling
Missing values across the 15 retained columns before cleaning:

| Feature | Missing Count | Missing % | Handling Strategy |
| :--- | :---: | :---: | :--- |
| `glucose` | 388 | 9.15% | Imputed with column mean |
| `BPMeds` | 53 | 1.25% | Rows dropped (`dropna`) |
| `totChol` | 50 | 1.18% | Imputed with column mean |
| `cigsPerDay` | 29 | 0.68% | Rows dropped (`dropna`) |
| `BMI` | 19 | 0.45% | Rows dropped (`dropna`) |
| `heartRate` | 1 | 0.02% | Rows dropped (`dropna`) |
| Remaining 9 columns | 0 | 0.00% | No action needed |

- **Cleaned shape:** `4,138` rows × `15` columns (`0%` missing values, `0` duplicate rows).

### Feature Engineering (EDA)
- `Age_grp`: Binned `age` into `youth` `(0, 25]`, `young_adults` `(25, 40]`, `adults` `(40, 55]`, `middle_aged` `(55, 70]`, and `old` `(70, 120]`.
- `BMI_Group`: Binned `BMI` into `<18 Underweight`, `18-24.9 Normal`, `25-39.9 Overweight`, and `>=40 Morbid Obesity`, encoded numerically as `BMI_Group_enc` via `LabelEncoder`.
- `sex_cat`: Readable sex label mapping (`1` → `male`, `0` → `female`) for EDA plots.

---

## Exploratory Data Analysis (EDA) Highlights

- **Class Imbalance (cleaned dataset, n = 4,138):**
  - `TenYearCHD = 0` (No CHD): **3,518** (**85.02%**)
  - `TenYearCHD = 1` (CHD): **620** (**14.98%**)
- **Sex-stratified CHD Risk:**
  - Males (`1`): **18.88%** (`0.188796`)
  - Females (`0`): **12.03%** (`0.120272`)
- **Feature Grouping (`< 10` unique values treated as categorical):**
  - **8 Continuous Features:** `age`, `cigsPerDay`, `totChol`, `sysBP`, `diaBP`, `BMI`, `heartRate`, `glucose`
  - **6 Binary Clinical/Behavioral Predictors:** `male`, `currentSmoker`, `BPMeds`, `prevalentStroke`, `prevalentHyp`, `diabetes`
- **Visualizations Generated:** `missingno` bar/matrix/heatmap plots, target distribution bar & pie charts, `sysBP` vs. `totChol` scatter/regression plots, categorical countplots split by `TenYearCHD`, continuous feature boxplots and correlation heatmap, and `FacetGrid` views across `sex_cat` and `Age_grp`.

---

## Modeling & Validation Pipeline

### Leak-Free Preprocessing
1. **Stratified Split:** `train_test_split(..., test_size=0.3, random_state=0, stratify=y)` yielding **2,896** training records and **1,242** holdout test records (`1,056` negative, `186` positive).
2. **Class Balancing:** `SMOTE(random_state=0)` applied strictly to the training split, expanding training data to **4,924** balanced records (`2,462` per class).
3. **Scaling:** `StandardScaler` fit strictly on the SMOTE-resampled training set and applied to transform both training and test sets.

### Model Results (`LogisticRegression(solver='liblinear')`)

| Model | Features | Train Accuracy | Test Accuracy |
| :--- | :--- | :---: | :---: |
| **Baseline** | 8 continuous features | 65.76% | 65.22% |
| **Optimized** | 14 features (8 continuous + 6 categorical) | 68.34% | 65.38% |

### 10-Fold Stratified Cross-Validation (Leak-Free `ImbPipeline`)
Evaluated on the training partition (`X1_train`, `y1_train`) using `ImbPipeline([('smote', SMOTE(random_state=0)), ('scaler', StandardScaler()), ('lr', LogisticRegression(solver='liblinear'))])` with `StratifiedKFold(n_splits=10, random_state=7, shuffle=True)`:

| Metric | 10-Fold CV Score |
| :--- | :---: |
| **Accuracy** | `66.23% (+/- 2.74%)` |
| **Log Loss** (`neg_log_loss`) | `-0.620 (+/- 0.027)` |
| **ROC-AUC** | `0.675 (+/- 0.022)` |

### Holdout Test Classification Report (Optimized Model, n = 1,242)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `0` (No CHD) | 0.89 | 0.67 | 0.77 | 1,056 |
| `1` (CHD) | 0.23 | 0.54 | 0.32 | 186 |
| **Accuracy** | — | — | **0.65** | **1,242** |
| **Macro Avg** | 0.56 | 0.61 | 0.54 | 1,242 |
| **Weighted Avg** | 0.79 | 0.65 | 0.70 | 1,242 |

---

## Feature Coefficient Analysis

Standardized Logistic Regression coefficients (`lr_1.coef_`, sorted descending):

| Feature | Coefficient | Direction |
| :--- | :---: | :--- |
| `cigsPerDay` | `+0.709019` | Strongest positive risk factor |
| `age` | `+0.577471` | Strong positive risk factor |
| `sysBP` | `+0.385277` | Positive risk factor |
| `glucose` | `+0.349361` | Positive risk factor |
| `diaBP` | `+0.209608` | Positive risk factor |
| `BPMeds` | `+0.169621` | Positive risk factor |
| `totChol` | `+0.052686` | Mild positive risk factor |
| `BMI` | `-0.016207` | Near-zero / slightly negative |
| `heartRate` | `-0.018492` | Near-zero / slightly negative |
| `diabetes` | `-0.076391` | Negative conditional weight |
| `prevalentStroke` | `-0.093103` | Negative conditional weight |
| `male` | `-0.229378` | Negative conditional weight |
| `prevalentHyp` | `-0.287098` | Negative conditional weight |
| `currentSmoker` | `-0.469451` | Negative conditional weight |

> **Note:** In a multivariate linear model where correlated continuous and binary indicators are both included (e.g., `cigsPerDay` with `currentSmoker`, `sysBP`/`diaBP` with `prevalentHyp`, `glucose` with `diabetes`), individual conditional weights reflect partial effects after controlling for the continuous measurements.

---

## Tech Stack

- **Language:** Python
- **Data & Numerics:** `pandas`, `NumPy`
- **Visualization:** `matplotlib`, `seaborn`, `missingno`
- **Modeling & Preprocessing:** `scikit-learn` (`LabelEncoder`, `StandardScaler`, `LogisticRegression`, `train_test_split`, `StratifiedKFold`, `cross_val_score`, `confusion_matrix`, `classification_report`), `imbalanced-learn` (`SMOTE`, `Pipeline`)

---

## How to Run

1. Ensure Python and the required libraries (`pandas`, `numpy`, `matplotlib`, `seaborn`, `missingno`, `scikit-learn`, `imbalanced-learn`, `jupyter`) are installed.
2. Keep `framingham.csv` in the same directory as `Heart_Disease_Prediction.ipynb`.
3. Open and run all cells in [Heart_Disease_Prediction.ipynb](Heart_Disease_Prediction.ipynb).
