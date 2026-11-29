"""Offline evaluation: does the ranker beat simple baselines on real MovieLens ratings?

Method (no held-out rating ever reaches a profile):
  1. Split ALL ratings by one global time cutoff: earlier ratings train, later test.
  2. Build each user's profile from their training ratings only.
  3. Candidates = the user's test movies plus random movies they never rated.
  4. Rank candidates with the real ranker, a popularity baseline, and a random baseline.
  5. A candidate is relevant if the user rated it >= 4.0 in the test period.
Reported per method, averaged over users: precision@k, recall@k, ndcg@k, hit_rate@k.

MovieLens has no TMDB votes, language or runtime, so item quality is the training-set
mean rating (x2, to the 0-10 scale) and count, release_date is the title year (decade
only), and language/runtime stay neutral. This tests mostly the personal genre/decade
signals. Candidate negatives may include movies the user would have liked, so absolute
numbers are pessimistic; compare methods, not against 1.0.

    python -m recommendation_ranking.score_recommendations_against_movielens --k 10
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import replace
from math import log2

from media_data_sources.movielens_dataset_loader import (
    DEFAULT_DATASET_DIR, build_movie_catalog, load_movie_links, load_movies, load_ratings,
)
from recommendation_ranking.learned_profile_ranking import rank_movies
from user_profile.build_profile_from_ratings import build_profile

LIKED_RATING = 4.0
METHODS = ("ranker", "popularity", "random")


def _validate_k(k):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")


def split_by_time(ratings, train_fraction=0.8):
    """Return (train, test): ratings at or before the global cutoff time vs after it."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not ratings:
        return [], []
    times = sorted(r["timestamp"] for r in ratings)
    cutoff = times[max(0, int(len(times) * train_fraction) - 1)]
    return ([r for r in ratings if r["timestamp"] <= cutoff],
            [r for r in ratings if r["timestamp"] > cutoff])


def metrics_at_k(ranked_ids, relevant_ids, k):
    """precision, recall, ndcg, and hit rate for the top k of a ranked ID list."""
    _validate_k(k)
    relevant = set(relevant_ids)
    top = ranked_ids[:k]
    hits = [1 if movie_id in relevant else 0 for movie_id in top]
    dcg = sum(hit / log2(position + 2) for position, hit in enumerate(hits))
    ideal = sum(1 / log2(position + 2) for position in range(min(len(relevant), k)))
    return {
        "precision": sum(hits) / k,
        "recall": sum(hits) / len(relevant) if relevant else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
        "hit_rate": 1.0 if any(hits) else 0.0,
    }


def _train_item_stats(train):
    ratings_by_movie = defaultdict(list)
    for row in train:
        ratings_by_movie[row["movielens_id"]].append(row["rating"])
    return {movie_id: (sum(values) / len(values) * 2, len(values))
            for movie_id, values in ratings_by_movie.items()}


def evaluate(dataset_dir=DEFAULT_DATASET_DIR, k=10, negatives=99, min_train=20,
             train_fraction=0.8, seed=0, max_users=None):
    """Run the evaluation and return averaged metrics for each method plus the settings used."""
    _validate_k(k)
    catalog = build_movie_catalog(load_movies(dataset_dir), load_movie_links(dataset_dir))
    mapped = catalog["movies"]
    ratings = [r for r in load_ratings(dataset_dir) if r["movielens_id"] in mapped]
    train, test = split_by_time(ratings, train_fraction)
    stats = _train_item_stats(train)

    movies = {}  # movielens_id -> Movie with evaluation-only metadata filled in
    for movielens_id, movie in mapped.items():
        average, count = stats.get(movielens_id, (None, 0))
        year = catalog["years"][movielens_id]
        movies[movielens_id] = replace(
            movie, vote_average=average, vote_count=count if average is not None else None,
            release_date=f"{year}-01-01" if year else None,  # decade signal only
        )
    by_tmdb = {movie.tmdb_id: movie for movie in movies.values()}
    popularity_order = sorted(by_tmdb, key=lambda t: (-(by_tmdb[t].vote_count or 0), t))

    train_by_user, test_by_user = defaultdict(list), defaultdict(list)
    for row in train:
        train_by_user[row["user_id"]].append(row)
    for row in test:
        test_by_user[row["user_id"]].append(row)

    totals = {method: defaultdict(float) for method in METHODS}
    users = 0
    for user_id in sorted(train_by_user):
        if max_users is not None and users >= max_users:
            break
        history, future = train_by_user[user_id], test_by_user.get(user_id, [])
        if len(history) < min_train:
            continue
        relevant = {movies[r["movielens_id"]].tmdb_id for r in future if r["rating"] >= LIKED_RATING}
        if not relevant:
            continue  # nothing to find for this user

        profile = build_profile([(movies[r["movielens_id"]], r["rating"]) for r in history],
                                user_id=str(user_id))
        test_ids = {movies[r["movielens_id"]].tmdb_id for r in future}
        rated = test_ids | {movies[r["movielens_id"]].tmdb_id for r in history}
        rng = random.Random(f"{seed}-{user_id}")
        pool = sorted(set(by_tmdb) - rated)
        candidate_ids = sorted(test_ids | set(rng.sample(pool, min(negatives, len(pool)))))

        candidate_set = set(candidate_ids)
        shuffled = candidate_ids[:]
        rng.shuffle(shuffled)
        rankings = {
            "ranker": [m["tmdb_id"] for m in rank_movies([by_tmdb[t] for t in candidate_ids], profile)],
            "popularity": [t for t in popularity_order if t in candidate_set],
            "random": shuffled,
        }
        for method, ranked in rankings.items():
            for name, value in metrics_at_k(ranked, relevant, k).items():
                totals[method][name] += value
        users += 1

    if users == 0:
        raise ValueError("No users had enough training ratings and a liked test movie; "
                         "lower min_train or check the dataset")
    return {
        "settings": {"k": k, "negatives": negatives, "min_train": min_train,
                     "train_fraction": train_fraction, "seed": seed, "users_evaluated": users,
                     "train_ratings": len(train), "test_ratings": len(test),
                     "catalog_report": {key: value for key, value in catalog["report"].items()
                                        if key in ("total_movies", "mapped_movies")}},
        **{method: {name: round(value / users, 4) for name, value in totals[method].items()}
           for method in METHODS},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--negatives", type=int, default=99, help="random unrated movies added per user")
    parser.add_argument("--min-train", type=int, default=20, help="minimum training ratings per user")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-users", type=int)
    args = parser.parse_args(argv)
    try:
        result = evaluate(args.dataset_dir, args.k, args.negatives, args.min_train,
                          args.train_fraction, args.seed, args.max_users)
    except (ValueError, OSError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps({"ok": True, "data": result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
