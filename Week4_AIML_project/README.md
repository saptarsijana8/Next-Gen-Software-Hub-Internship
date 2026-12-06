# Movie Recommendation System Based on Content Filtering

A content-based movie recommendation engine built with Python, Scikit-learn (TF-IDF + Cosine Similarity), Matplotlib/Seaborn, Jupyter Notebooks, and Streamlit on a 21,215-movie dataset (`processed_movies.csv`).

## Project Structure

```text
Week4_AIML_project/
├── processed_movies.csv                  # Movie dataset (21,215 records)
├── Movie_Recommendation_System.ipynb     # Complete end-to-end project notebook
├── main.py                               # End-to-end CLI pipeline (clean, train, EDA, evaluate)
├── app.py                                # Streamlit web application
├── requirements.txt                      # Python dependencies
├── PROJECT_REPORT.md                     # Full 15-section project report
├── notebooks/
│   ├── 01_data_cleaning.ipynb            # Data loading, cleaning, poster validation, tags
│   ├── 02_exploratory_data_analysis.ipynb# Genre distribution, token length, top TF-IDF terms
│   └── 03_model_and_evaluation.ipynb     # TF-IDF, cosine similarity, Precision@K, predictions
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py                  # Data cleaning, poster validation, tag & genre extraction
│   ├── recommender.py                    # TF-IDF vectorizer & cosine similarity engine
│   ├── eda.py                            # Generates 3 EDA visualizations
│   └── evaluate.py                       # Precision@5 / Precision@10 & qualitative evaluation
└── outputs/
    ├── dataset_stats.json                # Raw & cleaned dataset statistics
    ├── evaluation_results.json           # Quantitative metrics & showcase outputs
    ├── sample_recommendations.csv
    └── figures/
        ├── 01_genre_distribution.png
        ├── 02_token_length_distribution.png
        └── 03_top_tfidf_terms.png
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Run via Jupyter Notebooks
Open `Movie_Recommendation_System.ipynb` for the complete end-to-end workflow, or run the stage-by-stage notebooks inside `notebooks/`:
- `notebooks/01_data_cleaning.ipynb`
- `notebooks/02_exploratory_data_analysis.ipynb`
- `notebooks/03_model_and_evaluation.ipynb`

### 2. Run via Python CLI
```bash
python main.py
```

Query a specific movie directly:
```bash
python main.py --movie "The Dark Knight" --top-n 5
```

### 3. Launch the Streamlit Web App
```bash
streamlit run app.py
```

## Evaluation Summary
- **Cleaned Dataset Size:** 21,099 movies (116 rows with missing `keywords` removed)
- **TF-IDF Matrix Shape:** `(21099, 5000)`
- **Precision@5 (500-movie sample):** `0.8136`
- **Precision@10 (500-movie sample):** `0.8078`
