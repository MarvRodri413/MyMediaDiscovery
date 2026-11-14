"""Deterministic preference scoring after hard eligibility, with no network access.

See docs/scoring.md for fixed feature scales, weights, and missing-evidence policy.
This ranks a supplied pool and selects its leading records. Retrieval expansion
policy lives in agent.recommendation_policy.
"""

from copy import deepcopy
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from math import isfinite

from media_data_sources.media_filtering_rules import filter_movies
from models import Movie, MovieFilters, RejectedMovie
from user_profile.preferences import validate_preferences

FRESHNESS_YEARS = 30
SHORT_RUNTIME = 60
LONG_RUNTIME = 180
POPULARITY_MIDPOINT = 100
RATING_PRIOR = 6.0
RATING_PRIOR_VOTES = 100
DEFAULT_RESULT_COUNT = 5


@dataclass
class ScoredMovie:
    movie: Movie
    score: float | None
    components: dict
    coverage: float
    missing_fields: list[str]


@dataclass
class ScoringResult:
    scored_movies: list[ScoredMovie]
    rejected_movies: list[RejectedMovie]
    preferences: dict


def select_recommendations(result: ScoringResult, count: int = DEFAULT_RESULT_COUNT) -> list[ScoredMovie]:
    """Select up to count records in scored order, retaining their explanations.

    score_candidates already enforces hard filters and deduplication. Selection
    adds no score cutoff, variety reranking, or relaxation of constraints.
    """
    if type(count) is not int or count < 1:
        raise ValueError("Recommendation count must be a positive integer")
    return result.scored_movies[:count]


def _number(value, minimum=0, maximum=None):
    if type(value) not in (int, float) or value < minimum or (maximum is not None and value > maximum):
        return None
    try:
        return value if isfinite(value) else None
    except OverflowError:
        return None


def _target_score(feature, value):
    return None if feature is None else 1 - abs(feature - (value - 1) / 9)


def _components(movie, settings, today):
    components = {}

    def add(name, feature, evidence, valid_fields, *, weight=1, directional=True, preference=None):
        value = settings[name] if preference is None else preference
        components[name] = {
            "preference": deepcopy(value), "weight": weight,
            "score": _target_score(feature, value) if directional else feature,
            "evidence": evidence,
            "missing_fields": [field for field, valid in valid_fields.items() if not valid],
        }

    if settings["release_freshness"] is not None:
        try:
            released = date.fromisoformat(movie.release_date)
            valid = released.isoformat() == movie.release_date and released <= today
        except (TypeError, ValueError):
            valid = False
        feature = max(0, 1 - (today - released).days / (FRESHNESS_YEARS * 365.25)) if valid else None
        add("release_freshness", feature, {"release_date": movie.release_date}, {"release_date": valid})

    if settings["runtime_preference"] is not None:
        valid = type(movie.runtime_minutes) is int and movie.runtime_minutes > 0
        if valid:
            minutes = min(LONG_RUNTIME, max(SHORT_RUNTIME, movie.runtime_minutes))
            feature = (minutes - SHORT_RUNTIME) / (LONG_RUNTIME - SHORT_RUNTIME)
        else:
            feature = None
        add("runtime_preference", feature, {"runtime_minutes": movie.runtime_minutes}, {"runtime_minutes": valid})

    if settings["popularity_preference"] is not None:
        popularity = _number(movie.popularity)
        feature = popularity / (popularity + POPULARITY_MIDPOINT) if popularity is not None else None
        add("popularity_preference", feature, {"popularity": movie.popularity}, {"popularity": popularity is not None})

    if settings["rating_importance"] is not None:
        average = _number(movie.vote_average, maximum=10)
        # Zero votes is a known absence of public-rating evidence, not a 0/10 vote.
        valid_count = type(movie.vote_count) is int and movie.vote_count > 0
        confidence = movie.vote_count / (movie.vote_count + RATING_PRIOR_VOTES) if valid_count else 0
        feature = (confidence * average + (1 - confidence) * RATING_PRIOR) / 10 if average is not None and valid_count else None
        add("rating_importance", feature, {"vote_average": movie.vote_average, "vote_count": movie.vote_count},
            {"vote_average": average is not None, "vote_count": valid_count},
            weight=settings["rating_importance"] / 10, directional=False)

    for name, field in (("genre_affinities", "genre_ids"), ("theme_affinities", "keyword_ids")):
        values = {key: (entry["value"] if name == "theme_affinities" else entry)
                  for key, entry in settings[name].items()}
        active = {key: value for key, value in values.items() if value is not None}
        if not active:
            continue
        tags = getattr(movie, field)
        known = isinstance(tags, list) and all(type(tag) is int and tag > 0 for tag in tags)
        # Absence is neutral evidence, especially for incompletely tagged themes;
        # only actual tag matches add a like/dislike contribution.
        feature = (0.5 + 0.5 * sum((value - 5.5) / 4.5 for key, value in active.items()
                                  if int(key) in tags) / len(active)) if known else None
        add(name, feature, {field: tags}, {field: known}, directional=False, preference=active)
    return components


def score_candidates(movies: Iterable[Movie], constraints: MovieFilters, settings: dict, *, as_of: date | None = None) -> ScoringResult:
    """Filter/deduplicate first, then rank with explainable 0-100 component means.

    Missing components are not fabricated. Means use available component weights;
    evidence coverage sorts first so omission cannot improve rank. Exact ties
    preserve input order. With all preferences unset, no sorting is performed.
    """
    validate_preferences(settings)
    today = date.today() if as_of is None else as_of
    if type(today) is not date:
        raise ValueError("as_of must be a date")
    filtered = filter_movies(movies, constraints)
    scored = []
    for movie in filtered.eligible_movies:
        components = _components(movie, settings, today)
        total = sum(component["weight"] for component in components.values())
        observed = sum(component["weight"] for component in components.values() if component["score"] is not None)
        score = (100 * sum(component["score"] * component["weight"] for component in components.values()
                           if component["score"] is not None) / observed) if observed else None
        missing = sorted({field for component in components.values() for field in component["missing_fields"]})
        scored.append(ScoredMovie(movie, score, components, observed / total if total else 1.0, missing))
    if scored and scored[0].components:
        scored.sort(key=lambda item: (-item.coverage, -(item.score if item.score is not None else -1)))
    return ScoringResult(scored, filtered.rejected_movies, deepcopy(settings))
