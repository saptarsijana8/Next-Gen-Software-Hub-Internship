# Next Gen Software Hub — AI & ML Internship (4-Week Practical Program)

| Field | Details |
|-------|---------|
| **Intern** | Saptarsi Jana |
| **Offer Letter ID** | `OL-2026-2600` |
| **Organization** | Next Gen Software Hub |
| **Domain** | Artificial Intelligence & Machine Learning (AI & ML) |
| **Start Date** | 12th November 2026 |
| **Duration** | 4 Weeks (4 Practical Tasks) |
| **License** | [MIT License](LICENSE) |

---

## Internship Objective

The objective of this 4-week internship is to gain hands-on practical experience in Artificial Intelligence and Machine Learning — progressing from Python and data analysis fundamentals, through real-world data preprocessing and Exploratory Data Analysis (EDA), to building, evaluating, and deploying an end-to-end Machine Learning project.

---

## Repository Structure

```text
Next-Gen-Software-Hub-Internship/
├── Week1_AIML_projects/          # Week 1: Python & Data Analysis Fundamentals (Titanic)
│   ├── task1_analysis.ipynb
│   ├── train.csv
│   ├── train_cleaned.csv
│   ├── viz1_survival_count.png
│   ├── viz2_age_distribution.png
│   ├── viz3_fare_vs_survival.png
│   ├── viz4_survival_by_sex.png
│   └── README.md
├── Week2_AIML_projects/          # Week 2: Data Preprocessing & EDA (House Price)
│   ├── Task-2.ipynb
│   ├── House Price Prediction Dataset.csv
│   ├── cleaned_house_data.csv
│   ├── requirements.txt
│   └── README.md
├── Week3_AIML_projects/          # Week 3: ML Model Development (Regression)
│   ├── task3_house_price_models.ipynb
│   ├── House Price Prediction Dataset.csv
│   ├── cleaned_house_data.csv
│   ├── linear_regression_house_price.pkl
│   ├── random_forest_house_price.pkl
│   ├── evaluation_results.csv
│   ├── model_comparison.png
│   ├── requirements.txt
│   └── README.md
├── Week4_AIML_project/           # Week 4: End-to-End Movie Recommendation System
│   ├── Movie_Recommendation_System.ipynb
│   ├── main.py
│   ├── app.py                    # Streamlit web application
│   ├── processed_movies.csv
│   ├── PROJECT_REPORT.md
│   ├── requirements.txt
│   ├── notebooks/                # Stage-by-stage notebooks (01, 02, 03)
│   ├── src/                      # Modular pipeline (data_pipeline, eda, recommender, evaluate)
│   ├── outputs/                  # JSON stats, evaluation results, sample outputs, figures
│   └── README.md
├── .gitignore
├── LICENSE
└── README.md
```

---

## Weekly Projects Overview

### Week 1 — Python & Data Analysis Fundamentals (`Week1_AIML_projects/`)
- **Task:** Task 1 — Python for Data Science
- **Dataset:** Titanic – Training Set (`train.csv`, 891 rows × 12 columns)
- **Work Done:**
  - Loaded and inspected dataset structure, dimensions, and data types using Pandas and NumPy.
  - Checked for missing values (`Age`, `Cabin`, `Embarked`) and duplicate records.
  - Performed data cleaning (median/mode imputation, dropping sparse/non-informative columns) and exported `train_cleaned.csv`.
  - Generated statistical summaries and 4 Matplotlib visualizations (`viz1_survival_count.png`, `viz2_age_distribution.png`, `viz3_fare_vs_survival.png`, `viz4_survival_by_sex.png`).
- **Key Findings:** Overall survival rate was ~38.4%; sex (`~74%` female vs. `~19%` male survival) and passenger class were the strongest survival indicators.

### Week 2 — Data Preprocessing & Exploratory Data Analysis (`Week2_AIML_projects/`)
- **Task:** Task 2 — Data Cleaning & EDA
- **Dataset:** House Price Prediction Dataset (`House Price Prediction Dataset.csv`, 12,000 rows × 10 columns)
- **Work Done:**
  - Handled missing values (median for numeric, mode for categorical) and removed duplicate records.
  - Identified potential outliers using the IQR method and box plots.
  - Applied `LabelEncoder` to categorical features (`Location`, `Condition`, `Garage`) and `StandardScaler` for feature scaling.
  - Conducted relationship, distribution, and correlation analyses with Matplotlib/Seaborn and exported `cleaned_house_data.csv`.

### Week 3 — Machine Learning Model Development (`Week3_AIML_projects/`)
- **Task:** Task 3 — Build & Evaluate a Machine Learning Model (Regression)
- **Dataset:** House Price Prediction Dataset (`cleaned_house_data.csv` / `House Price Prediction Dataset.csv`)
- **Models Trained:** `LinearRegression` and `RandomForestRegressor` (80/20 train-test split)
- **Evaluation Metrics:** MAE, MSE, RMSE, and $R^2$ Score (saved in `evaluation_results.csv` with comparison chart `model_comparison.png`).
  - **Linear Regression:** MAE `244,420.00` | RMSE `280,587.64`
  - **Random Forest:** MAE `253,932.66` | RMSE `293,525.47`
- **Artifacts:** Serialized models saved as `linear_regression_house_price.pkl` and `random_forest_house_price.pkl`.

### Week 4 — Final AI/ML Project: Movie Recommendation System (`Week4_AIML_project/`)
- **Task:** Task 4 — End-to-End Machine Learning Project (Content-Based Filtering)
- **Dataset:** `processed_movies.csv` (21,215 raw records; 21,099 after cleaning)
- **Architecture & Features:**
  - Modular Python codebase (`src/data_pipeline.py`, `src/eda.py`, `src/recommender.py`, `src/evaluate.py`), CLI runner (`main.py`), stage-by-stage notebooks, and a **Streamlit** web app (`app.py`).
  - Built a TF-IDF (`(21099, 5000)` matrix) + Cosine Similarity content-based recommender.
  - **Evaluation Results (500-movie sample):** `Precision@5 = 0.8136`, `Precision@10 = 0.8078`.
  - Includes a full 15-section project report (`PROJECT_REPORT.md`) and generated EDA figures in `outputs/figures/`.

---

## Tech Stack

- **Language:** Python 3.x
- **Data Manipulation & Analysis:** NumPy, Pandas
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning & NLP:** Scikit-learn (`LabelEncoder`, `StandardScaler`, `LinearRegression`, `RandomForestRegressor`, `TfidfVectorizer`, `cosine_similarity`)
- **Web App / Deployment:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code, Git & GitHub

---

## Datasets Summary

| Week | Dataset File | Records | Target / Purpose | Source |
|------|--------------|---------|------------------|--------|
| Week 1 | `train.csv` | 891 × 12 | Titanic survival analysis & cleaning | [Kaggle Titanic](https://www.kaggle.com/c/titanic/data) |
| Week 2 & 3 | `House Price Prediction Dataset.csv` | 12,000 × 10 | EDA, preprocessing & house price regression | [Kaggle Datasets](https://www.kaggle.com/datasets/) |
| Week 4 | `processed_movies.csv` | 21,215 (21,099 cleaned) | Content-based movie recommendation | Processed TMDB/Movie metadata |

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/saptarsijana8/Next-Gen-Software-Hub-Internship.git
   cd Next-Gen-Software-Hub-Internship
   ```

2. **Install dependencies** (for example, for Week 4):
   ```bash
   pip install -r Week4_AIML_project/requirements.txt
   ```

3. **Run the Week 4 CLI or Streamlit app:**
   ```bash
   cd Week4_AIML_project
   python main.py --movie "The Dark Knight" --top-n 5
   streamlit run app.py
   ```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
Copyright (c) 2026 Saptarsi Jana.
