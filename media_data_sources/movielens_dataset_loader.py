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
