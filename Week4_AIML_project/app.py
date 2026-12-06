"""Streamlit web interface for the Content-Based Movie Recommendation System."""

from __future__ import annotations

import streamlit as st

from src.data_pipeline import load_and_clean_data
from src.recommender import ContentBasedRecommender

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading dataset and building TF-IDF similarity model...")
def load_engine() -> tuple:
    df, stats = load_and_clean_data("processed_movies.csv")
    recommender = ContentBasedRecommender(max_features=5000, stop_words="english").fit(df)
    return df, stats, recommender


def render_poster(poster_url: str, title: str) -> None:
    """Display the movie poster or a clean fallback container if unavailable."""
    if poster_url:
        st.image(poster_url, use_container_width=True)
    else:
        st.markdown(
            f"""
            <div style="
                height: 300px;
                display: flex;
                align-items: center;
                justify-content: center;
                background-color: #1e293b;
                color: #cbd5e1;
                border-radius: 8px;
                padding: 12px;
                text-align: center;
                font-size: 14px;
            ">
                Poster Unavailable<br>{title}
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    df, stats, recommender = load_engine()

    st.title("Movie Recommendation System")
    st.caption("Content-Based Filtering powered by TF-IDF Vectorization and Cosine Similarity")

    with st.sidebar:
        st.header("System Configuration")
        top_n = st.slider("Number of Recommendations", min_value=3, max_value=12, value=5, step=1)
        st.divider()
        st.subheader("Dataset & Model Summary")
        st.metric("Total Movies Indexed", f"{stats['cleaned_rows']:,}")
        st.metric("TF-IDF Feature Dimensions", f"{recommender.tfidf_matrix.shape[1]:,}")
        st.write("**Vectorizer:** TF-IDF (`stop_words='english'`, `max_features=5000`)")
        st.write("**Similarity Metric:** Cosine Similarity")

    titles = df["title"].tolist()
    default_index = titles.index("The Dark Knight") if "The Dark Knight" in titles else 0
    selected_movie = st.selectbox("Select or type a movie title", options=titles, index=default_index)

    if st.button("Recommend Movies", type="primary"):
        idx = recommender.resolve_index(selected_movie)
        selected_row = df.iloc[idx]

        with st.expander("Selected Movie Metadata", expanded=True):
            col_img, col_info = st.columns([1, 4])
            with col_img:
                render_poster(selected_row["poster"], selected_row["title"])
            with col_info:
                st.subheader(selected_row["title"])
                genres_text = ", ".join(selected_row["genres"]) if selected_row["genres"] else "N/A"
                st.write(f"**Extracted Genres:** {genres_text}")
                st.write(f"**TMDB Movie ID:** {selected_row['movie_id']}")
                preview = " ".join(selected_row["keywords"].split()[:35])
                st.write(f"**Metadata Preview:** {preview}...")

        st.subheader(f"Top {top_n} Similar Movies")
        recommendations = recommender.recommend(selected_movie, top_n=top_n)

        cols_per_row = 5
        for start in range(0, len(recommendations), cols_per_row):
            chunk = recommendations.iloc[start : start + cols_per_row]
            cols = st.columns(len(chunk))
            for col, (_, rec) in zip(cols, chunk.iterrows()):
                with col:
                    render_poster(rec["poster"], rec["title"])
                    st.markdown(f"**#{rec['rank']}. {rec['title']}**")
                    st.write(f"Similarity: `{rec['similarity_score']:.4f}`")
                    if rec["genres"]:
                        st.caption("Genres: " + ", ".join(rec["genres"][:3]))
                    if rec["shared_terms"]:
                        st.caption("Shared terms: " + ", ".join(rec["shared_terms"][:4]))


if __name__ == "__main__":
    main()
