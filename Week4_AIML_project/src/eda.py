"""Exploratory Data Analysis (EDA) visualizations for the movie dataset."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.recommender import ContentBasedRecommender


def generate_eda_charts(
    df: pd.DataFrame,
    recommender: ContentBasedRecommender,
    output_dir: str | Path = "outputs/figures",
) -> list[Path]:
    """Generate and save EDA charts to output_dir and return the file paths."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    saved_files: list[Path] = []

    # 1. Top 12 Genre Distribution
    genre_counts = Counter(genre for genres in df["genres"] for genre in genres)
    top_genres = pd.DataFrame(genre_counts.most_common(12), columns=["Genre", "Count"])

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=top_genres, y="Genre", x="Count", hue="Genre", palette="viridis", legend=False, ax=ax)
    ax.set_title("Top 12 Movie Genres in Cleaned Dataset (n = {:,})".format(len(df)), fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Movies", fontsize=11)
    ax.set_ylabel("Genre", fontsize=11)
    max_count = top_genres["Count"].max()
    ax.set_xlim(0, max_count * 1.15)
    for bar in ax.patches:
        width = bar.get_width()
        pct = (width / len(df)) * 100
        ax.text(
            width + max_count * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,} ({pct:.1f}%)",
            va="center",
            fontsize=9.5,
        )
    fig.tight_layout()
    chart1 = out_path / "01_genre_distribution.png"
    fig.savefig(chart1, dpi=300)
    plt.close(fig)
    saved_files.append(chart1)

    # 2. Metadata Token Length Distribution
    token_counts = df["token_count"]
    mean_tokens = float(token_counts.mean())
    median_tokens = float(token_counts.median())
    p99_tokens = float(token_counts.quantile(0.99))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    clipped = token_counts[token_counts <= p99_tokens]
    sns.histplot(clipped, bins=35, kde=True, color="#2b6cb0", edgecolor="white", ax=ax)
    ax.axvline(mean_tokens, color="#e53e3e", linestyle="--", linewidth=1.8, label=f"Mean: {mean_tokens:.1f} tokens")
    ax.axvline(median_tokens, color="#38a169", linestyle="-.", linewidth=1.8, label=f"Median: {median_tokens:.0f} tokens")
    ax.set_title("Distribution of Metadata Token Count per Movie (up to 99th Percentile)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Tokens in Keywords Field", fontsize=11)
    ax.set_ylabel("Number of Movies", fontsize=11)
    ax.legend(frameon=True)
    fig.tight_layout()
    chart2 = out_path / "02_token_length_distribution.png"
    fig.savefig(chart2, dpi=300)
    plt.close(fig)
    saved_files.append(chart2)

    # 3. Top 15 Terms by Mean TF-IDF Weight
    top_terms = recommender.get_top_tfidf_terms(top_n=15)
    terms_df = pd.DataFrame(top_terms, columns=["Term", "Mean_TFIDF"])

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=terms_df, y="Term", x="Mean_TFIDF", hue="Term", palette="magma", legend=False, ax=ax)
    ax.set_title("Top 15 Terms by Mean TF-IDF Score Across Movie Corpus", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean TF-IDF Weight", fontsize=11)
    ax.set_ylabel("Token", fontsize=11)
    max_w = terms_df["Mean_TFIDF"].max()
    ax.set_xlim(0, max_w * 1.15)
    for bar in ax.patches:
        width = bar.get_width()
        ax.text(
            width + max_w * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            fontsize=9.5,
        )
    fig.tight_layout()
    chart3 = out_path / "03_top_tfidf_terms.png"
    fig.savefig(chart3, dpi=300)
    plt.close(fig)
    saved_files.append(chart3)

    return saved_files
