"""TF-IDF and Cosine Similarity content-based recommendation engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """Content-based movie recommender using TF-IDF vectors and cosine similarity."""

    def __init__(self, max_features: int = 5000, stop_words: str = "english") -> None:
        self.max_features = max_features
        self.stop_words = stop_words
        self.vectorizer = TfidfVectorizer(stop_words=stop_words, max_features=max_features)
        self.df: pd.DataFrame | None = None
        self.tfidf_matrix = None
        self._title_to_idx: dict[str, int] = {}
        self._lower_title_to_idx: dict[str, int] = {}
        self._feature_names: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> "ContentBasedRecommender":
        """Fit the TF-IDF vectorizer on the cleaned movie dataframe."""
        self.df = df.reset_index(drop=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["tags"])
        self._feature_names = self.vectorizer.get_feature_names_out()
        self._title_to_idx = {title: idx for idx, title in enumerate(self.df["title"])}
        self._lower_title_to_idx = {title.lower(): idx for idx, title in enumerate(self.df["title"])}
        return self

    def resolve_index(self, movie_title: str) -> int:
        """Resolve a movie title (exact or case-insensitive) to its dataframe index."""
        if self.df is None:
            raise RuntimeError("Recommender must be fitted before querying.")
        cleaned = movie_title.strip()
        if cleaned in self._title_to_idx:
            return self._title_to_idx[cleaned]
        lowered = cleaned.lower()
        if lowered in self._lower_title_to_idx:
            return self._lower_title_to_idx[lowered]
        raise ValueError(f"Movie '{movie_title}' was not found in the dataset.")

    def _shared_top_terms(self, query_idx: int, cand_idx: int, limit: int = 6) -> list[str]:
        """Return the highest-contributing overlapping TF-IDF terms between two movies."""
        if self.tfidf_matrix is None or self._feature_names is None:
            return []
        overlap = self.tfidf_matrix[query_idx].multiply(self.tfidf_matrix[cand_idx])
        if overlap.nnz == 0:
            return []
        top_order = np.argsort(overlap.data)[::-1][:limit]
        return [str(self._feature_names[overlap.indices[i]]) for i in top_order]

    def recommend(self, movie_title: str, top_n: int = 5) -> pd.DataFrame:
        """Return the top_n most similar movies for a given movie title."""
        if self.df is None or self.tfidf_matrix is None:
            raise RuntimeError("Recommender must be fitted before calling recommend().")

        query_idx = self.resolve_index(movie_title)
        scores = cosine_similarity(self.tfidf_matrix[query_idx], self.tfidf_matrix).flatten()
        scores[query_idx] = -1.0

        top_indices = np.argpartition(scores, -top_n)[-top_n:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        rows = []
        for rank, idx in enumerate(top_indices, start=1):
            row = self.df.iloc[idx]
            rows.append(
                {
                    "rank": rank,
                    "movie_id": int(row["movie_id"]),
                    "title": row["title"],
                    "poster": row["poster"],
                    "genres": row["genres"],
                    "similarity_score": round(float(scores[idx]), 4),
                    "shared_terms": self._shared_top_terms(query_idx, int(idx)),
                }
            )
        return pd.DataFrame(rows)

    def get_top_tfidf_terms(self, top_n: int = 15) -> list[tuple[str, float]]:
        """Return the top_n terms by mean TF-IDF score across the corpus."""
        if self.tfidf_matrix is None or self._feature_names is None:
            raise RuntimeError("Recommender must be fitted before inspecting TF-IDF terms.")
        mean_weights = np.asarray(self.tfidf_matrix.mean(axis=0)).ravel()
        top_indices = np.argsort(mean_weights)[::-1][:top_n]
        return [(str(self._feature_names[i]), float(mean_weights[i])) for i in top_indices]
