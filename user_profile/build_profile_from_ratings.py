"""Build a profile from rated movies (the sample/seed data for a new user).

Input is a list of (movie, rating) pairs. A movie is a Movie or a dict with TMDB
metadata. Ratings use the MovieLens 0.5-5 scale by default; pass a different
scale with rating_min/rating_max. TMDB vote_average is a different thing and
must not be passed in as a user rating.

Weights are mean normalized ratings per genre/language/decade, shrunk toward 0
when a feature has few examples, so one rating cannot dominate the profile.
"""

from user_profile.profile_reader import (
    clamp, features_of, movie_field, new_profile, validate_profile,
)

LIKE_THRESHOLD = 0.5      # normalized rating at or above this counts as "liked"
DISLIKE_THRESHOLD = -0.5  # at or below this counts as "disliked"
SHRINKAGE = 2.0           # pseudo-count pulling small samples toward 0


def normalize_rating(rating, rating_min=0.5, rating_max=5.0):
    """Map a rating onto [-1, 1] around the middle of the scale."""
    if isinstance(rating, bool) or not isinstance(rating, (int, float)):
        raise ValueError(f"rating must be a number, got {rating!r}")
    if not rating_min <= rating <= rating_max:
        raise ValueError(f"rating {rating} is outside {rating_min}-{rating_max}")
    middle = (rating_min + rating_max) / 2
    return (rating - middle) / (rating_max - middle)


def _shrunk_means(totals, counts):
    return {key: round(clamp(totals[key] / (counts[key] + SHRINKAGE)), 4) for key in totals}


def build_profile(rated_movies, user_id="default", rating_min=0.5, rating_max=5.0):
    """Return a validated profile dict built from (movie, rating) pairs."""
    profile = new_profile(user_id)
    totals = {"genre_weights": {}, "language_weights": {}, "decade_weights": {}}
    counts = {name: {} for name in totals}
    liked, disliked = set(), set()
    runtimes = []

    for movie, rating in rated_movies:
        score = normalize_rating(rating, rating_min, rating_max)
        tmdb_id = movie_field(movie, "tmdb_id")
        if score >= LIKE_THRESHOLD:
            liked.add(tmdb_id)
            runtime = movie_field(movie, "runtime_minutes")
            if runtime:
                runtimes.append(runtime)
        elif score <= DISLIKE_THRESHOLD:
            disliked.add(tmdb_id)

        genres, language, decade = features_of(movie)
        keys = {
            "genre_weights": [str(genre) for genre in genres],
            "language_weights": [language] if language else [],
            "decade_weights": [decade] if decade else [],
        }
        for name, names in keys.items():
            for key in names:
                totals[name][key] = totals[name].get(key, 0.0) + score
                counts[name][key] = counts[name].get(key, 0) + 1
        profile["rating_count"] += 1

    for name in totals:
        profile[name] = _shrunk_means(totals[name], counts[name])
    profile["liked_ids"] = sorted(liked)
    profile["disliked_ids"] = sorted(disliked - liked)
    if runtimes:
        profile["preferred_runtime_minutes"] = round(sum(runtimes) / len(runtimes))
    return validate_profile(profile)