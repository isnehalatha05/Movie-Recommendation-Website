from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import os

app = Flask(__name__)
base_path = os.path.dirname(__file__)

hollywood_path = os.path.join(base_path, "movies_hollywood.csv")
indian_path = os.path.join(base_path, "movies_indian.csv")

movies_hollywood = pd.read_csv(hollywood_path)
movies_indian = pd.read_csv(indian_path)


for df in (movies_hollywood, movies_indian):
    df["genres"] = df["genres"].fillna("")
    df["features"] = df["title"] + " " + df["genres"]


movies = pd.concat([movies_hollywood, movies_indian], ignore_index=True)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["features"])

indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

def recommend(movie_title, n=5):
    if movie_title not in indices:
        return None

    idx = indices[movie_title]
    sim_scores = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()
    sim_indices = sim_scores.argsort()[-n - 1:-1][::-1]

    return movies["title"].iloc[sim_indices].tolist()

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        movie_name = request.form.get("movie")
        recs = recommend(movie_name)
        return render_template("result.html", movie=movie_name, recommendations=recs)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
