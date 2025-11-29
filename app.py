import streamlit as st
import pandas as pd
import ast
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fuzzywuzzy import process
import requests

st.title("🎬 Advanced Movie Recommendation System")
st.write("Search by movie title, actor name, or character name!")

# --------------------------------------------------------------
# LOAD CSV FILES
# --------------------------------------------------------------
movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

# --------------------------------------------------------------
# MERGE SAFELY
# --------------------------------------------------------------
movies = movies.merge(
    credits,
    left_on="id",
    right_on="movie_id",
    how="inner",
    suffixes=("", "_dup")
)

# Remove duplicate title if created
if "title_dup" in movies.columns:
    movies.drop(columns=["title_dup"], inplace=True)

# --------------------------------------------------------------
# CHARACTER → ACTOR MAP (since your dataset has no character names)
# --------------------------------------------------------------
character_map = {
    "jack sparrow": "johnny depp",
    "captain jack sparrow": "johnny depp",
    "iron man": "robert downey jr",
    "tony stark": "robert downey jr",
    "bruce wayne": "christian bale",
    "batman": "christian bale",
    "joker": "heath ledger",
    "spiderman": "tom holland",
    "peter parker": "tom holland",
    "harry potter": "daniel radcliffe",
    "hermione": "emma watson",
    "ron weasley": "rupert grint",
}

# --------------------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------------------

def convert(obj):
    """Convert JSON-like string to list of names."""
    L = []
    try:
        for i in ast.literal_eval(obj):
            L.append(i['name'])
    except:
        pass
    return L

def extract_cast(obj):
    """Extract top 3 actors."""
    L = []
    try:
        cast_data = ast.literal_eval(obj)
        count = 0
        for c in cast_data:
            if count < 3:
                L.append(c['name'])
                count += 1
    except:
        pass
    return L

def get_director(obj):
    """Extract director."""
    try:
        crew_data = ast.literal_eval(obj)
        for c in crew_data:
            if c['job'] == 'Director':
                return [c['name']]
    except:
        return []
    return []

def remove_spaces(L):
    return [i.replace(" ", "") for i in L]

# --------------------------------------------------------------
# APPLY CLEANING
# --------------------------------------------------------------
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
movies['cast'] = movies['cast'].apply(extract_cast)
movies['crew'] = movies['crew'].apply(get_director)

movies['overview'] = movies['overview'].fillna("").apply(lambda x: x.split())

movies['genres'] = movies['genres'].apply(remove_spaces)
movies['keywords'] = movies['keywords'].apply(remove_spaces)
movies['cast'] = movies['cast'].apply(remove_spaces)
movies['crew'] = movies['crew'].apply(remove_spaces)

# --------------------------------------------------------------
# CREATE TAGS
# --------------------------------------------------------------
movies['tags'] = (
    movies['overview']
    + movies['genres']
    + movies['keywords']
    + movies['cast']
    + movies['crew']
)

movies['tags'] = movies['tags'].apply(lambda x: " ".join(x))

# --------------------------------------------------------------
# FINAL DF FOR MODEL
# --------------------------------------------------------------
new_df = movies[['id', 'title', 'tags']]
new_df.rename(columns={'id': 'movie_id'}, inplace=True)

# --------------------------------------------------------------
# VECTOR + SIMILARITY
# --------------------------------------------------------------
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()
similarity = cosine_similarity(vectors)

API_KEY = "ca1a6ac95a585b979eee6c8589b9ecc5"

def fetch_poster(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}"
    data = requests.get(url).json()
    poster_path = data.get('poster_path')
    if poster_path:
        return "https://image.tmdb.org/t/p/w500" + poster_path
    return None


# --------------------------------------------------------------
# RECOMMEND FUNCTION
# --------------------------------------------------------------
def recommend(query):

    query = query.lower().strip()

    # Character redirect
    if query in character_map:
        query = character_map[query]

    titles = new_df['title'].str.lower()

    # 1. Exact movie match
    if query in titles.values:
        movie = query
    else:
        # 2. Fuzzy title match
        best_match = process.extractOne(query, titles.values)
        if best_match[1] > 70:
            movie = best_match[0]
        else:
            # 3. ACTOR SEARCH - FIXED (linked using movie_id)
            match_movie_id = None

            for idx, cast_list in enumerate(movies['cast']):
                for actor in cast_list:
                    if query.replace(" ", "") in actor.lower():
                        match_movie_id = movies.iloc[idx].id
                        break
                if match_movie_id:
                    break

            if match_movie_id:
                # get title from new_df using id
                movie = new_df[new_df['movie_id'] == match_movie_id].title.values[0].lower()
            else:
                return ["❌ Movie, actor, or character not found!"]

    # Now we get similarity index correctly
    index = titles[titles == movie].index[0]
    distances = similarity[index]

    movie_list = sorted(
        list(enumerate(distances)),
        key=lambda x: x[1],
        reverse=True
    )[1:11]

    return [new_df.iloc[i[0]].title for i in movie_list]

# --------------------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------------------
movie_name = st.text_input("🎬 Enter movie, actor, or character name:")

if st.button("Recommend"):
    if movie_name.strip() == "":
        st.warning("⚠ Please enter something.")
    else:
        st.subheader("Recommended Movies:")
        results = recommend(movie_name)
        for m in results:
            st.write("👉", m)
