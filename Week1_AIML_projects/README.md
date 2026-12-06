# Week 1 – Python & Data Analysis Fundamentals

**Intern:** Saptarsi Jana
**Program:** Next Gen AI/ML Internship (4 Weeks)
**Task:** Task 1 — Python for Data Science
**Notebook:** `task1_analysis.ipynb`
**Dataset:** `train.csv` (Titanic – Training Set)

---

## 1. Project Overview

This notebook covers the Week 1 practical assignment: loading a CSV dataset with
Pandas, inspecting its structure, cleaning it, generating statistical insights, and
producing at least three data visualizations with Matplotlib.

The notebook is organized **section by section**, where each task step is introduced
by a **Markdown heading** followed by **its corresponding code cell(s)** — so the
notebook reads like a report and runs end-to-end.

---

## 2. Dataset

| Property | Value |
|----------|-------|
| **Name** | Titanic – Training Set |
| **Source** | https://www.kaggle.com/c/titanic/data |
| **File** | `train.csv` |
| **Rows** | 891 |
| **Columns** | 12 |

### Column Description

| Column | Type | Description |
|--------|------|-------------|
| `PassengerId` | int | Unique passenger ID (dropped after cleaning) |
| `Survived` | int | Target — 0 = Died, 1 = Survived |
| `Pclass` | int | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| `Name` | string | Passenger name (dropped) |
| `Sex` | category | Male / Female |
| `Age` | float | Age in years (missing values) |
| `SibSp` | int | # siblings/spouses aboard |
| `Parch` | int | # parents/children aboard |
| `Ticket` | string | Ticket number (dropped) |
| `Fare` | float | Passenger fare |
| `Cabin` | string | Cabin number (~77% missing → dropped) |
| `Embarked` | category | Port of embarkation (C, Q, S) |

---

## 3. Notebook Structure

Each section below corresponds to a **Markdown heading + code cell** in
`week1_task.ipynb`.

### Section 0 — Setup & Imports
Imports `numpy`, `pandas`, `matplotlib.pyplot`; sets `%matplotlib inline`,
plot style, and pandas display options.

### Section 1 — Load the Dataset
Reads `train.csv` with `pd.read_csv()` and previews the first 5 rows.

### Section 2 — Rows and Columns
Reports dataset shape (`891 × 12`).

### Section 3 — Dataset Structure & Data Types
Uses `df.info()` and `df.dtypes` to inspect columns, non-null counts, and types.

### Section 4 — Missing Values
Computes missing count and percentage per column; highlights `Age`, `Cabin`,
`Embarked`.

### Section 5 — Duplicate Records
Counts duplicates with `df.duplicated().sum()` and removes them (0 found).

### Section 6 — Basic Data Cleaning
- Fills `Age` with the **median**
- Fills `Embarked` with the **mode**
- Drops `Cabin` (too sparse)
- Drops `PassengerId`, `Name`, `Ticket` (non-informative)
- Converts `Sex` and `Embarked` to `category` dtype
- Verifies no missing values remain

### Section 7 — Basic Statistical Insights
Uses `df.describe()`, categorical summaries, and quick metrics
(survival rate, mean age, mean/median fare, counts by sex, class, port).

### Section 8 — Data Visualizations (Matplotlib)
Four charts, each saved as a PNG:

| # | Chart | File | Purpose |
|---|-------|------|---------|
| 1 | Survival Count (Bar) | `viz1_survival_count.png` | Survivors vs. non-survivors |
| 2 | Age Distribution (Histogram) | `viz2_age_distribution.png` | Age spread, mean & median lines |
| 3 | Fare vs. Survival (Box Plot) | `viz3_fare_vs_survival.png` | Fare distribution by outcome |
| 4 | Survival Rate by Sex (Bar) | `viz4_survival_by_sex.png` | Sex vs. survival % |

> **Note on Matplotlib compatibility:** in Matplotlib ≥ 3.9, `plt.boxplot()`
> renamed the `labels` parameter to `tick_labels`. The notebook uses the
> version-safe approach (`plt.xticks([1, 2], [...])` after plotting) so it
> runs on any Matplotlib version.

### Section 9 — Save Cleaned Dataset
Writes `train_cleaned.csv` (used in Week 2).

---

## 4. Key Findings

- **Overall survival rate ≈ 38.4%** (342 survived out of 891).
- **Sex** is the strongest single predictor: female survival ≈ 74% vs. male ≈ 19%.
- **1st-class** passengers had a markedly higher survival rate than 3rd-class.
- **Fare** is right-skewed; survivors had a higher median fare.
- **Age**: most passengers were 20–40 years old; children show a survival advantage.
- Missing data: `Cabin` (~77%) was too sparse to impute → dropped; `Age` (~20%)
  imputed with median; `Embarked` (~0.2%) imputed with mode.
- No duplicate rows were present in `train.csv`.

---

## 5. Files in This Submission

| File | Description |
|------|-------------|
| `train.csv` | Original dataset (source) |
| `train_cleaned.csv` | Cleaned dataset (output; reused in Week 2) |
| `task1_analysis.ipynb` | Jupyter Notebook (Markdown-separated sections) |
| `viz1_survival_count.png` | Bar chart – survival counts |
| `viz2_age_distribution.png` | Histogram – age distribution |
| `viz3_fare_vs_survival.png` | Box plot – fare by survival |
| `viz4_survival_by_sex.png` | Bar chart – survival rate by sex |
| `README.md` | This file |

### Suggested Folder Layout
