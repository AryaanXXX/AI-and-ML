import streamlit as st
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity

# --- Configuration ---
TMDB_API_KEY = "30ce50e5945ff552fad850a85bce7c7a"  # Your TMDB API key
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"


# --- Load Data ---
@st.cache_data
def load_data():
    ratings = pd.read_csv(
        "ml-100k/u.data",
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"]
    )
    movies = pd.read_csv(
        "ml-100k/u.item",
        sep="|",
        encoding="latin-1",
        usecols=[0, 1],
        names=["movie_id", "title"]
    )
    return ratings, movies


ratings, movies = load_data()

# --- Create Recommendation Engine ---
rating_matrix = ratings.pivot_table(index='user_id', columns='movie_id', values='rating').fillna(0)
user_sim = cosine_similarity(rating_matrix)
user_sim_df = pd.DataFrame(user_sim, index=rating_matrix.index, columns=rating_matrix.index)


def recommend_movies(user_id, n=5):
    if user_id not in rating_matrix.index:
        return ["User ID not found."]

    user_ratings = rating_matrix.loc[user_id]
    similar_users = user_sim_df[user_id].sort_values(ascending=False).index[1:]

    recommendations = pd.Series(dtype=float)

    for other_user in similar_users:
        other_ratings = rating_matrix.loc[other_user]
        unrated_movies = other_ratings[user_ratings == 0]
        weighted_ratings = unrated_movies * user_sim_df.at[user_id, other_user]
        recommendations = recommendations.add(weighted_ratings, fill_value=0)

    top_movies = recommendations.sort_values(ascending=False).head(n).index
    return movies[movies['movie_id'].isin(top_movies)]['title'].tolist()



# --- TMDB Poster Function ---
def fetch_poster(movie_title):
    try:
        # Remove year from title for better matching
        clean_title = movie_title.split(" (")[0]   #Removes the year from the title
        url = "https://api.themoviedb.org/3/search/movie"
        params = {
            "api_key": TMDB_API_KEY,
            "query": clean_title,
            "language": "en-US"
        }
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        data = response.json()

        if data['results']:
            poster_path = data['results'][0].get("poster_path")
            if poster_path:
                return f"{POSTER_BASE_URL}{poster_path}"
    except Exception as e:
        st.warning(f"Couldn't fetch poster for {movie_title}")
    return None



# --- Streamlit UI ---
st.title("🎬 Movie Recommender Pro")
user_id = st.number_input("Enter User ID (1-943):", min_value=1, max_value=943)

if st.button("Get Recommendations"):
    with st.spinner("🔍 Finding your perfect movies..."):
        recommendations = recommend_movies(user_id)

    if recommendations and recommendations[0] != "User ID not found.":
        st.success("Here are your personalized recommendations:")

        # Display in 2 columns for better layout
        cols = st.columns(2)
        for i, movie in enumerate(recommendations):
            with cols[i % 2]:
                st.subheader(movie)
                poster_url = fetch_poster(movie)
                if poster_url:
                    st.image(poster_url, width=250, caption=movie)
                else:
                    st.warning("Poster not available")
                st.write("")  # Spacer
    else:
        st.error("User ID not found. Please try another ID between 1-943.")




#HOW TO ACCESS AND RUN
#how to access this in terminal (cd "/Users/asadullahibnferdous/Documents/AI and ML")
#then copy paste this (streamlit run movie_recommender.py)



#SUMMARY
# user_id → movie_id → rating -> movie_id → movie title

# User 11 rated movie ID 50 → which is Star Wars (1977) → with rating 4
# User 20 also rated 50, but gave rating 5
# Because they both rated the same movie (50), their rating vectors become more similar.
# This is how the system connects users to movies,
# compares their rating behaviors, and recommends unseen movies that similar users liked.




