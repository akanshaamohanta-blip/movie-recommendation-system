# Movie Recommendation System

A content-based movie recommendation system built using **TF-IDF vectorization** and **cosine similarity**.  
Given a movie title, the system recommends the top 5 most similar movies based on their overview, genres, and keywords.

## How It Works

1. Load the TMDB movie dataset
2. Combine text features: `overview + genres + keywords`
3. Preprocess: lowercase, remove stopwords and special characters
4. Convert text to numerical vectors using **TF-IDF**
5. Compute **cosine similarity** between all movies
6. Return the top N most similar movies for any given title

## Project Structure

```
movie-recommendation-system/
│
├── movie_recommender.py   # Main Python script
├── movies.csv             # Dataset (download separately – see below)
├── requirements.txt       # Python dependencies
└── README.md
```

##  Dataset

Download the TMDB Movie Metadata dataset from Kaggle:  
🔗 https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Download `tmdb_5000_movies.csv` and rename it to `movies.csv`, then place it in this folder.

## Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/movie-recommendation-system.git
cd movie-recommendation-system

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add dataset (movies.csv) to this folder

# 4. Run the script
python movie_recommender.py
```
## Sample Output

```
── Top 5 recommendations for 'The Dark Knight' ──
   1. Batman Begins
   2. The Dark Knight Rises
   3. Batman
   4. Batman Returns
   5. Iron Man
```

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data loading and manipulation |
| Scikit-learn | TF-IDF vectorization, cosine similarity |
| NumPy | Numerical operations |

## Author

**Akanshaa Mohanta**  
[LinkedIn](https://linkedin.com/in/akanshaamohanta) • [GitHub](https://github.com/akanshaamohanta-blip)
