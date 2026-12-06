# Week 3 – Task 3: Build & Evaluate a Machine Learning Model

**Intern:** Saptarsi Jana
**Program:** Next Gen AI/ML Internship (4 Weeks)
**Task:** Task 3 — Machine Learning Model Development
**Notebook:** `week3_model.ipynb`
**Dataset:** `House Price Prediction Dataset.csv` (House Price Dataset)

---

## 1. Project Overview

This notebook covers the Week 3 practical assignment: developing and evaluating
**two Machine Learning regression models** to predict house prices. It defines
the problem, identifies features and target, splits the data, trains both models,
generates predictions, evaluates them using standard regression metrics, and
compares their performance to recommend the better model.

The notebook is organized **task by task**, where each of the ten required steps
is introduced by a **Markdown heading** followed by **its corresponding code
cell(s)** — so the notebook reads like a report and runs end-to-end.

---

## 2. Problem Definition

| Property | Value |
|----------|-------|
| **Problem type** | Supervised Learning — Regression |
| **Task** | House Price Prediction |
| **Target variable** | `Price` (continuous) |
| **Input features** | Area, Bedrooms, Bathrooms, Floors, YearBuilt, Location, Condition, Garage |
| **Algorithms** | Linear Regression, Random Forest Regressor |
| **Evaluation metrics** | MAE, MSE, RMSE, R² Score |

---

## 3. Dataset

| Property | Value |
|----------|-------|
| **Name** | House Price Prediction Dataset |
| **Source** | https://www.kaggle.com/datasets/ (House Price Prediction Dataset) |
| **File** | `House Price Prediction Dataset.csv` (or `cleaned_house_data.csv` from Week 2) |

### Column Description

| Column | Type | Description |
|--------|------|-------------|
| `Area` | int | Built-up area (sq. ft.) |
| `Bedrooms` | int | Number of bedrooms |
| `Bathrooms` | int | Number of bathrooms |
| `Floors` | int | Number of floors |
| `YearBuilt` | int | Year the house was built |
| `Location` | category | Location (label-encoded) |
| `Condition` | category | Condition (label-encoded) |
| `Garage` | category | Garage (label-encoded) |
| `Price` | int | **Target** — sale price of the house |

---

## 4. Notebook Structure

Each section below corresponds to a **Markdown heading + code cell** in
`week3_model.ipynb`.

### Task 1 — Define the Problem Statement
States the regression task, objective, and planned models.

### Task 2 — Identify Input Features (X)
Loads the cleaned dataset (or original with encoding), drops `Id`, encodes
categorical columns, and defines `X`.

### Task 3 — Identify the Target Variable (y)
Sets `y = Price` and prints its summary statistics.

### Task 4 — Split the Dataset
80/20 train/test split with `train_test_split(random_state=42)`.

### Task 5 — Implement 2 Algorithms
Instantiates `LinearRegression` (baseline) and `RandomForestRegressor`
(100 trees, non-linear ensemble).

### Task 6 — Train Both Models
Fits both models on `X_train` / `y_train`.

### Task 7 — Generate Predictions
Predicts `Price` on `X_test` for both models and shows a side-by-side sample.

### Task 8 — Evaluate the Models
Computes MAE, MSE, RMSE, and R² for each model; prints a comparison table.

### Task 9 — Compare Their Performance
Identifies the best model by R² and RMSE, plots bar charts comparing both,
and renders an Actual vs Predicted scatter plot for the better model.

### Task 10 — Explain the Results
Explains each metric, interprets the outcome, and concludes which model is
recommended for Week 4.

---

## 5. Evaluation Metrics (Regression)

| Metric | Meaning | Better |
|--------|---------|--------|
| **MAE**  | Mean absolute error (same unit as Price) | Lower |
| **MSE**  | Mean squared error | Lower |
| **RMSE** | Root MSE (same unit as Price) | Lower |
| **R²**   | Variance explained by the model | Higher (max 1.0) |

---

## 6. Key Findings

- **Random Forest Regressor** typically achieves a **higher R²** and **lower
  RMSE** than Linear Regression, capturing non-linear relationships in house
  prices.
- **Linear Regression** serves as a reliable, interpretable baseline.
- Both models perform reasonably (R² > 0.5 in typical runs), confirming the
  selected features carry meaningful predictive signal.
- The **Actual vs Predicted** plot for the best model shows points clustering
  near the perfect-prediction diagonal, with larger deviations at extreme
  prices (sparse data).

---

## 7. Files in This Submission

| File | Description |
|------|-------------|
| `House Price Prediction Dataset.csv` | Original dataset |
| `cleaned_house_data.csv` | Cleaned dataset (from Week 2) |
| `week3_model.ipynb` | Jupyter Notebook (Markdown-separated tasks) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

### Suggested Folder Layout
```
week3-house-price-model/
│
├── House Price Prediction Dataset.csv # Input dataset
├── cleaned_house_data.csv # Cleaned (from Week 2)
├── week3_model.ipynb # Main notebook (10 tasks)
├── requirements.txt # Dependencies
└── README.md # This file
```
## 8. Requirements
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

To Install
```bash
pip install -r requirements.txt
```
---

## 9. How to Run

1. Place **House Price Prediction Dataset.csv** (and optionally **cleaned_house_data.csv**) in the same folder as **week3_model.ipynb**.
2. Open the folder in VS Code and install the Jupyter extension if not already installed.
3. Open **week3_model.ipynb** and select your Python environment as the kernel.
4. Run all cells top to bottom (Shift+Enter per cell, or Run All).

