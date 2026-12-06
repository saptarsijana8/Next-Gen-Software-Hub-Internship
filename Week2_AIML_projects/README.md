# Week 2 – Data Cleaning & Exploratory Data Analysis

**Intern:** Saptarsi Jana
**Program:** Next Gen AI/ML Internship (4 Weeks)
**Task:** Task 2 — Data Cleaning & EDA
**Notebook:** `week2_eda.ipynb`
**Dataset:** `House Price Prediction Dataset.csv` (House Price Dataset)

---

## 1. Project Overview

This notebook covers the Week 2 practical assignment: working with a real-world
House Price dataset to perform complete **data preprocessing** and **Exploratory
Data Analysis (EDA)**. It handles missing values, duplicates, and outliers, encodes
categorical variables, scales features, analyzes relationships between variables,
builds a correlation analysis, generates meaningful charts, and identifies the most
important features.

The notebook is organized **task by task**, where each of the ten required steps is
introduced by a **Markdown heading** followed by **its corresponding code cell** —
so the notebook reads like a report and runs end-to-end.

---

## 2. Dataset

| Property | Value |
|----------|-------|
| **Name** | House Price Prediction Dataset |
| **Source** | https://www.kaggle.com/datasets/ (House Price Prediction Dataset) |
| **File** | `House Price Prediction Dataset.csv` |
| **Rows** | 12,000 |
| **Columns** | 10 |

### Column Description

| Column | Type | Description |
|--------|------|-------------|
| `Id` | int | Unique house ID (dropped after cleaning) |
| `Area` | int | Built-up area of the house (sq. ft.) |
| `Bedrooms` | int | Number of bedrooms |
| `Bathrooms` | int | Number of bathrooms |
| `Floors` | int | Number of floors |
| `YearBuilt` | int | Year the house was built |
| `Location` | category | Location category (Downtown, Suburban, Rural, …) |
| `Condition` | category | Overall condition (Excellent, Good, Fair, Poor) |
| `Garage` | category | Garage availability (Yes / No) |
| `Price` | int | **Target** — sale price of the house |

> Column names follow the standard Kaggle *House Price Prediction Dataset*. If your
> CSV uses different names, update them in **Task 1** and in the plot cells
> (Tasks 7, 9, 10). The cleaning, scaling, and analysis logic remains unchanged.

---

## 3. Notebook Structure

Each section below corresponds to a **Markdown heading + code cell** in
`week2_eda.ipynb`.

### Task 1 — Load and Understand the Dataset
Reads `House Price Prediction Dataset.csv` with `pd.read_csv()` and inspects
shape, columns, `df.info()`, and the statistical summary.

### Task 2 — Handle Missing Values
Computes missing counts per column; imputes numeric columns with the **median**
and categorical columns with the **mode**; verifies no missing values remain.

### Task 3 — Remove Duplicate Records
Counts duplicates with `df.drop_duplicates()`; reports rows before/after.

### Task 4 — Identify Potential Outliers
Uses the **IQR method** to flag outliers across all numeric columns and renders a
boxplot of `Price`. (Task 2 requires identification only — outliers are not removed.)

### Task 5 — Encode Categorical Variables
Label-encodes `Location`, `Condition`, and `Garage` with `sklearn`'s
`LabelEncoder`, printing the encoding map for each column.

### Task 6 — Apply Feature Scaling
Separates features (`X`) and target (`y = Price`), drops the non-predictive `Id`
column, and standardizes features with `StandardScaler`; verifies means ≈ 0 and
stds ≈ 1.

### Task 7 — Analyze Relationships Between Variables
Four scatter plots of key features (`Area`, `Bedrooms`, `Bathrooms`, `YearBuilt`)
against `Price`.

### Task 8 — Correlation Analysis
A correlation heatmap of all numeric features plus the ranked correlation of each
feature with `Price`.

### Task 9 — Create Meaningful Charts and Graphs
A histogram of `Price`, a countplot of `Location`, and a pairplot of the key
features.

### Task 10 — Identify the Most Important Features
Ranks features by absolute correlation with `Price`, visualizes them as a bar
chart, and prints a short **Key Findings** summary.

---

## 4. Key Findings

- **Area** is the strongest single predictor of `Price`.
- **Location** and **Condition** contribute meaningfully once label-encoded.
- Missing values were imputed (median for numeric, mode for categorical);
  no values remain missing after cleaning.
- No duplicate rows affected the analysis after removal.
- Outliers were present mainly in `Price`, `Area`, and `Bathrooms` (identified via IQR).
- **Garage**, **Floors**, and **YearBuilt** showed weaker correlation with `Price`
  than area and location.

---

## 5. Files in This Submission

| File | Description |
|------|-------------|
| `House Price Prediction Dataset.csv` | Original dataset (source) |
| `cleaned_house_data.csv` | Cleaned dataset (optional export; produced in Task 3) |
| `week2_eda.ipynb` | Jupyter Notebook (Markdown-separated tasks) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

## 6. Project Structure

```text
week2-house-price-eda/
├── House Price Prediction Dataset.csv   # Input dataset
├── week2_eda.ipynb                      # Main notebook (10 tasks)
├── cleaned_house_data.csv               # Optional cleaned export
├── requirements.txt                     # Dependencies
└── README.md                            # This file
```

---

# 7. How to Run

1. Place `House Price Prediction Dataset.csv` in the same folder as `week2_eda.ipynb`.
2. Open the folder in VS Code and install the **Jupyter** extension by Microsoft, if it is not already installed.
3. Open a terminal in the project folder:
   - In VS Code, go to **Terminal → New Terminal**.
4. Install all required Python packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

   On Windows, you can also run:

```bash
py -m pip install -r requirements.txt
```

5. Open `week2_eda.ipynb` and select your Python environment as the kernel.
6. Run all cells from top to bottom:
   - Press `Shift + Enter` to run each cell individually, or
   - Use **Run All** to execute the entire notebook.
7. To export the cleaned dataset, uncomment the following line at the end of **Task 3**:

```python
# df.to_csv("cleaned_house_data.csv", index=False)
```

This will create `cleaned_house_data.csv` in the same folder as the notebook.

# 8. Notes

- The notebook was developed and tested in VS Code using the Jupyter extension.
- All 10 tasks in the internship plan are covered exactly; no additional or missing work is included.
- To use a different House Price CSV file, update the column names in **Task 1** and in the relevant plotting cells.
- The preprocessing and EDA logic remains unchanged and can be reused with compatible datasets.
- `requirements.txt` contains the Python packages required to run the notebook. Install them before running the notebook.