"""Quantitative and qualitative evaluation for the content-based recommender."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.recommender import ContentBasedRecommender


SHOWCASE_MOVIES: tuple[str, ...] = (
    "The Dark Knight",
    "Inception",
    "Toy Story",
)


def compute_precision_at_k(
    recommender: ContentBasedRecommender,
    sample_size: int = 500,
    k_values: tuple[int, ...] = (5, 10),
    random_state: int = 42,
) -> dict[str, float]:
    """Compute mean Precision@K (genre overlap) and mean similarity over sampled movies."""
    if recommender.df is None:
        raise RuntimeError("Recommender must be fitted before evaluation.")

    df = recommender.df
    eligible = df[df["genres"].map(len) > 0]
    sample_df = eligible.sample(n=min(sample_size, len(eligible)), random_state=random_state)

    max_k = max(k_values)
    precisions: dict[int, list[float]] = {k: [] for k in k_values}
    sim_scores: dict[int, list[float]] = {k: [] for k in k_values}

    for _, row in sample_df.iterrows():
        query_genres = set(row["genres"])
        recs = recommender.recommend(row["title"], top_n=max_k)
        for k in k_values:
            top_k = recs.head(k)
            hits = sum(1 for g_list in top_k["genres"] if query_genres.intersection(g_list))
            precisions[k].append(hits / k)
            sim_scores[k].append(float(top_k["similarity_score"].mean()))

    metrics: dict[str, float] = {"evaluated_movies": float(len(sample_df))}
    for k in k_values:
        metrics[f"precision_at_{k}"] = round(float(np.mean(precisions[k])), 4)
        metrics[f"mean_similarity_at_{k}"] = round(float(np.mean(sim_scores[k])), 4)
    return metrics


def run_evaluation(
    recommender: ContentBasedRecommender,
    output_dir: str | Path = "outputs",
    sample_size: int = 500,
) -> dict[str, Any]:
    """Run quantitative and qualitative evaluations and save results to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    metrics = compute_precision_at_k(recommender, sample_size=sample_size, k_values=(5, 10))

    showcase_results: dict[str, list[dict[str, Any]]] = {}
    csv_rows: list[dict[str, Any]] = []

    for query_title in SHOWCASE_MOVIES:
        recs = recommender.recommend(query_title, top_n=5)
        records = recs.to_dict(orient="records")
        showcase_results[query_title] = records
        for rec in records:
            csv_rows.append(
                {
                    "query_movie": query_title,
                    "rank": rec["rank"],
                    "recommended_title": rec["title"],
                    "movie_id": rec["movie_id"],
                    "similarity_score": rec["similarity_score"],
                    "genres": ", ".join(rec["genres"]),
                    "shared_terms": ", ".join(rec["shared_terms"]),
                }
            )

    summary: dict[str, Any] = {
        "quantitative_metrics": metrics,
        "showcase_recommendations": showcase_results,
    }

    with (out_path / "evaluation_results.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame(csv_rows).to_csv(out_path / "sample_recommendations.csv", index=False)
    return summary
