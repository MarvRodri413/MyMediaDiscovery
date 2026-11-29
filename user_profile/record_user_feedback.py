"""The feedback loop: "liked", "disliked", and "not interested" update the profile.

Each reaction records the movie ID (only dislikes exclude it) and nudges
the genre/language/decade weights a small step. Reacting again to the same movie
replaces the old reaction instead of stacking. Needs no network: with --id the
movie metadata is read from the local SQLite cache.

    python -m user_profile.record_user_feedback --id 603 --action liked
"""

import argparse
import json
import sqlite3
import sys

from user_profile.profile_reader import (
    DEFAULT_PROFILE_PATH, clamp, features_of, load_profile, movie_field,
    save_profile, validate_profile,
)

STEP = 0.15
ACTIONS = {
    # action -> (id list, weight change per matching feature)
    "liked": ("liked_ids", STEP),
    "disliked": ("disliked_ids", -STEP),
    # Not interested is a weaker signal than an explicit dislike.
    "not_interested": ("not_interested_ids", -STEP / 3),
}


def _nudge(weights, key, delta):
    weights[key] = round(clamp(weights.get(key, 0.0) + delta), 4)


def apply_feedback(profile, movie, action):
    """Return a new profile with one reaction applied; the input is not modified."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
    tmdb_id = movie_field(movie, "tmdb_id")
    if type(tmdb_id) is not int or tmdb_id < 1:
        raise ValueError("movie needs a positive integer tmdb_id")

    updated = validate_profile(profile)
    list_name, delta = ACTIONS[action]
    previous = next((name for name, _ in ACTIONS.values() if tmdb_id in updated[name]), None)
    if previous == list_name:
        return updated  # same reaction twice changes nothing
    if previous is not None:
        # Undo the old reaction's nudge, then record the new one.
        updated[previous].remove(tmdb_id)
        old_delta = next(d for name, d in ACTIONS.values() if name == previous)
        _apply_delta(updated, movie, -old_delta)
    else:
        updated["rating_count"] += 1
    updated[list_name] = sorted(updated[list_name] + [tmdb_id])
    _apply_delta(updated, movie, delta)
    return validate_profile(updated)


def _apply_delta(profile, movie, delta):
    genres, language, decade = features_of(movie)
    for genre in genres:
        _nudge(profile["genre_weights"], str(genre), delta)
    if language:
        _nudge(profile["language_weights"], language, delta)
    if decade:
        _nudge(profile["decade_weights"], decade, delta)


def record_feedback(movie, action, path=DEFAULT_PROFILE_PATH):
    """Load the saved profile, apply one reaction, save it, and return it."""
    profile = apply_feedback(load_profile(path), movie, action)
    save_profile(profile, path)
    return profile


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--id", type=int, required=True, help="TMDB movie ID (must be in the local cache)")
    parser.add_argument("--action", choices=list(ACTIONS), required=True)
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH), help="profile JSON path")
    args = parser.parse_args(argv)
    try:
        # Imported here so the rest of the module works without the database layer.
        from media_data_sources.local_movie_store import DEFAULT_DB_PATH, get_local_movie
        movie = get_local_movie(DEFAULT_DB_PATH, args.id)
        if movie is None:
            raise ValueError(f"Movie {args.id} is not in the local cache; run the agent first so it gets saved")
        profile = record_feedback(movie, args.action, args.profile)
    except (ValueError, OSError, sqlite3.Error) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps({"ok": True, "data": profile}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
