# MovieLens dataset loading and ID mapping. Owned by the API/data role.
# Comment-only plan: no downloads, imports, or functions are implemented yet.
# Start with ml-latest-small supplied in a local data/movielens directory.
# Keep downloaded datasets out of Git; record the dataset version in setup docs.
#
# Planned load_movies(dataset_dir):
# - Read movies.csv and preserve movieId, title, and MovieLens genre names.
# - Do not assume MovieLens genre names are identical to TMDB genre IDs.
#
# Planned load_ratings(dataset_dir):
# - Read ratings.csv, preserving userId, movieId, rating, and timestamp.
# - Preserve the MovieLens 0.5-5 rating scale; do not mix it with TMDB averages.
#
# Planned load_movie_links(dataset_dir):
# - Read links.csv and map MovieLens movieId to tmdbId and imdbId.
# - Preserve unmapped entries explicitly instead of guessing title matches.
#
# Planned build_movie_catalog(movies, links):
# - Join movie metadata and links without discarding the original movieId.
# - Return mapped movies plus a report of missing or invalid TMDB IDs.
# - MovieLens lacks runtime and original-language fields; keep them unknown.
# - TMDB enrichment and persistence use the separate client and local store.
#
# Handoff: the profile/ranking owner chooses train/validation/test splits and
# evaluation metrics. Never use held-out ratings to construct input profiles.
# The loader returns source data; it does not score recommendations or infer taste.

"""MovieLens dataset loading and ID mapping (stdlib only; no network).

Expects the ml-latest-small CSVs in data/movielens/ml-latest-small (ignored by Git).
Download ml-latest-small.zip from https://grouplens.org/datasets/movielens/latest/
and unzip it there. Record the dataset version in the setup docs.

The loader returns source data; it does not score recommendations or infer taste.
MovieLens ratings keep their 0.5-5 scale and are never mixed with TMDB averages.
MovieLens has no runtime, language, or exact release date, so those stay unknown
(the title's year is returned separately instead of being turned into a date).
"""

import csv
import re
from pathlib import Path

from models import Movie

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "movielens" / "ml-latest-small"

# MovieLens genre names are NOT the same set as TMDB's, so the mapping is explicit.
# Approximate matches are noted; genres with no TMDB equivalent are dropped.
MOVIELENS_TO_TMDB_GENRE = {
    "Action": 28, "Adventure": 12, "Animation": 16,
    "Children": 10751,      # TMDB calls this Family
    "Comedy": 35, "Crime": 80, "Documentary": 99, "Drama": 18, "Fantasy": 14,
    "Horror": 27,
    "Musical": 10402,       # closest TMDB genre is Music
    "Mystery": 9648, "Romance": 10749, "Sci-Fi": 878, "Thriller": 53,
    "War": 10752, "Western": 37,
    # Film-Noir and IMAX have no TMDB genre equivalent.
}
NO_GENRES_LISTED = "(no genres listed)"
_YEAR = re.compile(r"\s*\((\d{4})\)\s*$")


def _read_csv(dataset_dir, name, required):
    path = Path(dataset_dir) / name
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download ml-latest-small from "
            "https://grouplens.org/datasets/movielens/latest/ and unzip it into "
            f"{Path(dataset_dir)}"
        )
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
        rows = []
        for row in reader:
            for field in required:
                if row[field] is None:
                    raise ValueError(f"{name} line {reader.line_num} is missing field {field}")
                if not row[field].strip() and not (name == "links.csv" and field in ("tmdbId", "imdbId")):
                    raise ValueError(f"{name} line {reader.line_num} has an empty field {field}")
            rows.append(row)
        return rows


def _integer(value, filename, line, field, minimum=1):
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"{filename} line {line} has an invalid integer in {field}") from None
    if number < minimum:
        raise ValueError(f"{filename} line {line} requires {field} >= {minimum}")
    return number


def load_movies(dataset_dir=DEFAULT_DATASET_DIR):
    """Read movies.csv: movielens_id, title (year removed), raw_title, year, genres (MovieLens names)."""
    movies = []
    for line, row in enumerate(_read_csv(dataset_dir, "movies.csv", ("movieId", "title", "genres")), start=2):
        raw_title = row["title"].strip()
        match = _YEAR.search(raw_title)
        genres = [] if row["genres"] == NO_GENRES_LISTED else row["genres"].split("|")
        movies.append({
            "movielens_id": _integer(row["movieId"], "movies.csv", line, "movieId"),
            "title": _YEAR.sub("", raw_title) if match else raw_title,
            "raw_title": raw_title,
            "year": int(match.group(1)) if match else None,
            "genres": genres,
        })
    return movies


def load_ratings(dataset_dir=DEFAULT_DATASET_DIR):
    """Read ratings.csv with the original 0.5-5 scale and Unix timestamps."""
    ratings = []
    rows = _read_csv(dataset_dir, "ratings.csv", ("userId", "movieId", "rating", "timestamp"))
    for line, row in enumerate(rows, start=2):
        try:
            rating = float(row["rating"])
        except ValueError:
            raise ValueError(f"ratings.csv line {line} has a non-numeric rating") from None
        record = {"user_id": _integer(row["userId"], "ratings.csv", line, "userId"),
                  "movielens_id": _integer(row["movieId"], "ratings.csv", line, "movieId"),
                  "rating": rating, "timestamp": _integer(row["timestamp"], "ratings.csv", line, "timestamp", 0)}
        if not 0.5 <= rating <= 5.0:
            raise ValueError(f"ratings.csv line {line} has rating {rating} outside 0.5-5")
        ratings.append(record)
    return ratings


def load_movie_links(dataset_dir=DEFAULT_DATASET_DIR):
    """Read links.csv: movielens_id -> {tmdb_id, imdb_id}; unmapped entries keep None, never guessed."""
    links = {}
    for line, row in enumerate(_read_csv(dataset_dir, "links.csv", ("movieId", "imdbId", "tmdbId")), start=2):
        tmdb = row["tmdbId"].strip()
        links[_integer(row["movieId"], "links.csv", line, "movieId")] = {
            "tmdb_id": int(tmdb) if tmdb.isdigit() and int(tmdb) > 0 else None,
            "imdb_id": row["imdbId"].strip() or None,
        }
    return links


def build_movie_catalog(movies, links):
    """Join movie metadata with TMDB links without discarding the MovieLens ID.

    Returns {"movies": {movielens_id: Movie}, "years": {movielens_id: year}, "report": {...}}.
    The report lists unmapped IDs (no usable TMDB ID) and duplicates (a second
    MovieLens movie pointing at an already-used TMDB ID, which is skipped).
    """
    catalog, years = {}, {}
    report = {"unmapped_movielens_ids": [], "duplicate_tmdb_ids": {}, "total_movies": len(movies)}
    used_tmdb = {}
    for movie in sorted(movies, key=lambda m: m["movielens_id"]):
        movielens_id = movie["movielens_id"]
        tmdb_id = links.get(movielens_id, {}).get("tmdb_id")
        if tmdb_id is None:
            report["unmapped_movielens_ids"].append(movielens_id)
            continue
        if tmdb_id in used_tmdb:
            report["duplicate_tmdb_ids"].setdefault(tmdb_id, [used_tmdb[tmdb_id]]).append(movielens_id)
            continue
        used_tmdb[tmdb_id] = movielens_id
        genre_ids = sorted({MOVIELENS_TO_TMDB_GENRE[g] for g in movie["genres"] if g in MOVIELENS_TO_TMDB_GENRE})
        # Listed genres we cannot translate (or none listed) are unknown, not "no genres".
        catalog[movielens_id] = Movie(
            tmdb_id=tmdb_id, title=movie["title"],
            genre_ids=genre_ids or None, source="movielens",
        )
        years[movielens_id] = movie["year"]
    report["mapped_movies"] = len(catalog)
    return {"movies": catalog, "years": years, "report": report}
