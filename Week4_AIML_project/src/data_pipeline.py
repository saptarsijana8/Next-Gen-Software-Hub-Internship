"""Data loading, cleaning, and feature construction pipeline."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

KNOWN_GENRES: tuple[str, ...] = (
    "action",
    "adventure",
    "animation",
    "biography",
    "comedy",
    "crime",
    "documentary",
    "drama",
    "family",
    "fantasy",
    "history",
    "horror",
    "music",
    "musical",
    "mystery",
    "romance",
    "sci fi",
    "sport",
    "thriller",
    "war",
    "western",
)

_GENRE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(g) for g in sorted(KNOWN_GENRES, key=len, reverse=True)) + r")\b"
)


def extract_genres(text: str) -> list[str]:
    """Extract unique known genre tokens from a movie's keyword metadata."""
    if not isinstance(text, str) or not text:
        return []
    seen: dict[str, None] = {}
    for match in _GENRE_PATTERN.findall(text.lower()):
        label = "Sci-Fi" if match == "sci fi" else match.title()
        seen.setdefault(label, None)
    return list(seen.keys())


def _is_valid_poster(url: Any) -> bool:
    """Return True if a TMDB poster URL is valid and non-placeholder."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    if not cleaned.startswith("http"):
        return False
    lowered = cleaned.lower()
    return not lowered.endswith(("nan", "none", "null", "/"))


def load_and_clean_data(csv_path: str | Path = "processed_movies.csv") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the movie dataset, clean records, validate posters, and build combined text tags."""
    path = Path(csv_path)
    raw_df = pd.read_csv(path)

    missing_before = {col: int(cnt) for col, cnt in raw_df.isnull().sum().items()}
    raw_rows = int(len(raw_df))
    duplicate_titles_before = int(raw_df["title"].duplicated().sum())

    df = raw_df.dropna(subset=["title", "keywords"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["keywords"] = df["keywords"].astype(str).str.strip()
    df = df[(df["title"] != "") & (df["keywords"] != "")]
    df = df.drop_duplicates(subset="title").reset_index(drop=True)

    df["poster"] = df["poster"].where(df["poster"].apply(_is_valid_poster), "")
    df["tags"] = df["keywords"].str.lower() + " " + df["title"].str.lower()
    df["token_count"] = df["keywords"].str.split().str.len()
    df["genres"] = df["keywords"].apply(extract_genres)

    stats: dict[str, Any] = {
        "dataset_path": str(path.name),
        "raw_rows": raw_rows,
        "raw_columns": list(raw_df.columns),
        "missing_values_before": missing_before,
        "duplicate_titles_before": duplicate_titles_before,
        "cleaned_rows": int(len(df)),
        "dropped_rows": int(raw_rows - len(df)),
        "valid_posters": int((df["poster"] != "").sum()),
        "missing_posters": int((df["poster"] == "").sum()),
    }
    return df, stats
