import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("movies.csv")

vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(movies['genre'])

similarity = cosine_similarity(genre_matrix)

def recommend(movie_name):
    if movie_name not in movies['title'].values:
        print("Movie not found!")
        return

    index = movies[movies['title'] == movie_name].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\nMovies similar to '{movie_name}':\n")
    for i in scores[1:6]:
        print(movies.iloc[i[0]].title)

movie = input("Enter movie name: ")
recommend(movie)
