"""Rank movies with the learned profile (likes, dislikes, not-interested, genre weights).

Separate from rank_media_for_profile.py, which scores explicit saved preferences.
Score hard-filter-eligible movies against a user profile and sort them.

No network, model, or database. Hard constraints are applied before this
(filtering rules); this only orders what is left. Movies the user already
reacted to are dropped. Scores are 0-1; higher is a better fit.

For a brand-new user (empty profile) every personal signal is neutral, so the
order falls back to rating quality: well-rated, widely-voted movies first.
"""

from dataclasses import asdict

from user_profile.profile_reader import features_of, movie_field, seen_ids

PART_WEIGHTS = {"genre": 0.40, "quality": 0.25, "runtime": 0.15, "language": 0.10, "decade": 0.10}
PRIOR_RATING = 6.5   # TMDB-wide typical average, used to shrink low-vote ratings
PRIOR_VOTES = 100    # how many votes it takes to trust a movie's own average
RUNTIME_SPREAD = 60  # minutes off the preferred runtime that scores 0


def _weight_fit(weights, keys):
    """Mean weight for the keys the movie has, mapped from [-1, 1] to [0, 1]; neutral if unknown."""
    known = [weights.get(key, 0.0) for key in keys]
    return (sum(known) / len(known) + 1) / 2 if known else 0.5


def quality_fit(movie):
    """Vote average shrunk toward the prior when there are few votes, scaled to 0-1."""
    average = movie_field(movie, "vote_average")
    if average is None:
        return 0.5
    votes = movie_field(movie, "vote_count") or 0
    shrunk = (votes * average + PRIOR_VOTES * PRIOR_RATING) / (votes + PRIOR_VOTES)
    return max(0.0, min(1.0, shrunk / 10))


def runtime_fit(movie, preferred):
    runtime = movie_field(movie, "runtime_minutes")
    if not preferred or not runtime:
        return 0.5
    return max(0.0, 1 - abs(runtime - preferred) / RUNTIME_SPREAD)


def score_parts(movie, profile):
    genres, language, decade = features_of(movie)
    return {
        "genre": _weight_fit(profile["genre_weights"], [str(g) for g in genres]),
        "quality": quality_fit(movie),
        "runtime": runtime_fit(movie, profile["preferred_runtime_minutes"]),
        "language": _weight_fit(profile["language_weights"], [language] if language else []),
        "decade": _weight_fit(profile["decade_weights"], [decade] if decade else []),
    }


def score_movie(movie, profile):
    """Return (score, parts) for one movie; parts shows each component for explanations."""
    parts = score_parts(movie, profile)
    score = sum(PART_WEIGHTS[name] * value for name, value in parts.items())
    return round(score, 4), {name: round(value, 4) for name, value in parts.items()}


def rank_movies(movies, profile, top_n=None):
    """Return movies (as dicts) with 'score' and 'score_parts' added, best first.

    Already-reacted movies are removed. Ties break toward more votes, then lower ID,
    so the order is stable between runs.
    """
    skip = seen_ids(profile)
    ranked = []
    for movie in movies:
        record = dict(movie) if isinstance(movie, dict) else asdict(movie)
        if record["tmdb_id"] in skip:
            continue
        score, parts = score_movie(record, profile)
        ranked.append({**record, "score": score, "score_parts": parts})
    ranked.sort(key=lambda m: (-m["score"], -(m.get("vote_count") or 0), m["tmdb_id"]))
    return ranked[:top_n] if top_n is not None else ranked