import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast
import re

# 1. Load Dataset

def load_data(filepath="movies.csv"):
    """
    Load movie dataset. Expects columns: title, overview, genres, keywords.
    You can download from: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
    """
    df = pd.read_csv(filepath)
    print(f"[✓] Loaded {len(df)} movies.")
    return df

# 2. Parse JSON-like columns (genres, keywords)

def parse_list_column(value):
    """Convert stringified list-of-dicts to space-separated names."""
    try:
        items = ast.literal_eval(value)
        return " ".join([item["name"] for item in items if "name" in item])
    except (ValueError, TypeError):
        return ""


# 3. Preprocess Text Features

def preprocess(df):
    """Clean and combine relevant text columns into one 'tags' column."""

    # Fill missing values
    df["overview"]  = df["overview"].fillna("")
    df["genres"]    = df["genres"].fillna("[]").apply(parse_list_column)
    df["keywords"]  = df["keywords"].fillna("[]").apply(parse_list_column)

    # Combine all text features
    df["tags"] = (
        df["overview"] + " " +
        df["genres"]   + " " +
        df["keywords"]
    )

    # Lowercase
    df["tags"] = df["tags"].str.lower()

    # Remove special characters
    df["tags"] = df["tags"].apply(lambda x: re.sub(r"[^a-z\s]", "", x))

    # Collapse extra whitespace
    df["tags"] = df["tags"].str.strip()

    print("[✓] Preprocessing complete.")
    return df[["title", "tags"]].reset_index(drop=True)

# 4. Vectorize with TF-IDF

def vectorize(df):
    """Convert text to TF-IDF vectors, removing English stop words."""
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )
    tfidf_matrix = tfidf.fit_transform(df["tags"])
    print(f"[✓] TF-IDF matrix shape: {tfidf_matrix.shape}")
    return tfidf_matrix


# 5. Compute Cosine Similarity

def compute_similarity(tfidf_matrix):
    """Compute pairwise cosine similarity between all movies."""
    similarity = cosine_similarity(tfidf_matrix)
    print(f"[✓] Similarity matrix shape: {similarity.shape}")
    return similarity

# 6. Recommend Function

def recommend(movie_title, df, similarity, top_n=5):
    """
    Given a movie title, return top N similar movies.

    Args:
        movie_title (str): Name of the movie.
        df (DataFrame): Processed movie dataframe.
        similarity (ndarray): Cosine similarity matrix.
        top_n (int): Number of recommendations.

    Returns:
        list: Titles of recommended movies.
    """
    # Find index of the movie
    movie_title_lower = movie_title.lower().strip()
    matches = df[df["title"].str.lower() == movie_title_lower]

    if matches.empty:
        print(f"[!] Movie '{movie_title}' not found in dataset.")
        print("    Tip: Check spelling, or browse titles with df['title'].head(20)")
        return []

    idx = matches.index[0]

    # Sort by similarity score, descending
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Skip the first result (it's the movie itself)
    top_movies = sim_scores[1 : top_n + 1]

    recommendations = [df.iloc[i]["title"] for i, _ in top_movies]
    return recommendations

# 7. Main

if __name__ == "__main__":
    # ── Step 1: Load
    df_raw = load_data("movies.csv")

    # ── Step 2: Preprocess
    df_clean = preprocess(df_raw)

    # ── Step 3: Vectorize
    tfidf_matrix = vectorize(df_clean)

    # ── Step 4: Compute similarity
    similarity = compute_similarity(tfidf_matrix)

    # ── Step 5: Recommend
    test_movies = ["The Dark Knight", "Avatar", "Inception"]

    for movie in test_movies:
        print(f"\n── Top 5 recommendations for '{movie}' ──")
        recs = recommend(movie, df_clean, similarity, top_n=5)
        for i, rec in enumerate(recs, 1):
            print(f"   {i}. {rec}")
