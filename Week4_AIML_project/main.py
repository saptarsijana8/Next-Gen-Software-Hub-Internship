"""End-to-end CLI pipeline for data cleaning, EDA, model training, evaluation, and prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data_pipeline import load_and_clean_data
from src.eda import generate_eda_charts
from src.evaluate import run_evaluation
from src.recommender import ContentBasedRecommender


def main() -> None:
    parser = argparse.ArgumentParser(description="Movie Recommendation System Pipeline")
    parser.add_argument("--data", default="processed_movies.csv", help="Path to the movie CSV dataset")
    parser.add_argument("--movie", default=None, help="Optional movie title to query recommendations for")
    parser.add_argument("--top-n", type=int, default=5, help="Number of recommendations to return")
    args = parser.parse_args()

    print("1. Loading and cleaning dataset...")
    df, stats = load_and_clean_data(args.data)
    print(
        f"   Raw records: {stats['raw_rows']:,} | Cleaned records: {stats['cleaned_rows']:,} | "
        f"Dropped: {stats['dropped_rows']:,}"
    )

    print("2. Fitting TF-IDF vectorizer and recommendation model...")
    recommender = ContentBasedRecommender(max_features=5000, stop_words="english").fit(df)
    print(f"   TF-IDF matrix shape: {recommender.tfidf_matrix.shape}")

    if args.movie:
        print(f"\nRecommendations for '{args.movie}':")
        recs = recommender.recommend(args.movie, top_n=args.top_n)
        print(recs[["rank", "title", "similarity_score", "genres"]].to_string(index=False))
        return

    print("3. Generating EDA visualizations...")
    charts = generate_eda_charts(df, recommender, output_dir="outputs/figures")
    for chart in charts:
        print(f"   Saved chart: {chart}")

    print("4. Running model evaluation...")
    eval_summary = run_evaluation(recommender, output_dir="outputs", sample_size=500)
    Path("outputs/dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    metrics = eval_summary["quantitative_metrics"]
    print(
        f"   Evaluated movies: {int(metrics['evaluated_movies'])} | "
        f"Precision@5: {metrics['precision_at_5']:.4f} | "
        f"Precision@10: {metrics['precision_at_10']:.4f}"
    )

    print("\n5. Sample Recommendations:")
    for title, recs in eval_summary["showcase_recommendations"].items():
        rec_titles = [f"{r['title']} ({r['similarity_score']:.3f})" for r in recs]
        print(f"   {title} -> {', '.join(rec_titles)}")


if __name__ == "__main__":
    main()
