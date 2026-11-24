"""Validate and apply hard constraints without API calls or preference scoring."""

from collections.abc import Iterable
from datetime import date

from models import FilterResult, Movie, MovieFilters, RejectedMovie, is_valid_runtime_minutes, validate_movie_keyword_ids


def _parse_date(value: str, name: str) -> date:
    """Require a real calendar date in the shared YYYY-MM-DD format."""
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a valid YYYY-MM-DD date") from None
    if parsed.isoformat() != value:
        raise ValueError(f"{name} must use YYYY-MM-DD format")
    return parsed


def filter_movies(
    movies: Iterable[Movie],
    constraints: MovieFilters,
    exclude_ids: Iterable[int] | None = None,
) -> FilterResult:
    """Apply inclusive hard limits and return stable rejection reason codes.

    Criteria are validated by MovieFilters at construction.
    Unknown fields fail only when needed by an active constraint. Adult status
    is required by default because include_adult defaults to False. The first
    eligible record for each TMDB ID wins; rejected records do not reserve IDs.
    Excluded IDs and duplicates are rejected immediately; other failures are
    collected together. Inputs are never modified or ranked.
    """
    excluded_ids = set(exclude_ids) if exclude_ids is not None else set()
    included_genres = set(constraints.include_genre_ids)
    excluded_genres = set(constraints.exclude_genre_ids)
    included_keywords = set(constraints.include_keyword_ids)
    excluded_keywords = set(constraints.exclude_keyword_ids)
    start = (
        date.fromisoformat(constraints.release_date_from)
        if constraints.release_date_from else None
    )
    end = (
        date.fromisoformat(constraints.release_date_to)
        if constraints.release_date_to else None
    )
    accepted_ids: set[int] = set()
    result = FilterResult()

    for movie in movies:
        # Movie records are mutable; recheck metadata before any eligibility or ID checks.
        validate_movie_keyword_ids(movie.keyword_ids)
        if movie.tmdb_id in excluded_ids:
            result.rejected_movies.append(RejectedMovie(movie, ["excluded_id"]))
            continue
        if movie.tmdb_id in accepted_ids:
            result.rejected_movies.append(RejectedMovie(movie, ["duplicate_id"]))
            continue

        reasons = []
        if not constraints.include_adult:
            if movie.adult is None:
                reasons.append("missing_adult")
            elif movie.adult:
                reasons.append("adult_excluded")

        if included_genres or excluded_genres:
            if movie.genre_ids is None:
                reasons.append("missing_genres")
            else:
                genres = set(movie.genre_ids)
                if included_genres:
                    matches = (
                        bool(genres & included_genres)
                        if constraints.genre_match == "any"
                        else included_genres <= genres
                    )
                    if not matches:
                        reasons.append("genre_mismatch")
                if genres & excluded_genres:
                    reasons.append("excluded_genre")

        if included_keywords or excluded_keywords:
            if movie.keyword_ids is None:
                reasons.append("missing_keywords")
            else:
                keywords = set(movie.keyword_ids)
                if included_keywords:
                    matches = (
                        bool(keywords & included_keywords)
                        if constraints.keyword_match == "any"
                        else included_keywords <= keywords
                    )
                    if not matches:
                        reasons.append("keyword_mismatch")
                if keywords & excluded_keywords:
                    reasons.append("excluded_keyword")

        if start is not None or end is not None:
            if movie.release_date is None:
                reasons.append("missing_release_date")
            else:
                try:
                    released = _parse_date(movie.release_date, "release_date")
                except ValueError:
                    reasons.append("invalid_release_date")
                else:
                    if start is not None and released < start:
                        reasons.append("released_before_minimum")
                    if end is not None and released > end:
                        reasons.append("released_after_maximum")

        if constraints.max_runtime_minutes is not None:
            if not is_valid_runtime_minutes(movie.runtime_minutes):
                reasons.append("missing_runtime")
            elif movie.runtime_minutes > constraints.max_runtime_minutes:
                reasons.append("runtime_exceeded")

        if constraints.original_language is not None:
            if movie.original_language is None:
                reasons.append("missing_original_language")
            elif movie.original_language != constraints.original_language:
                reasons.append("language_mismatch")

        if constraints.min_vote_average is not None:
            if movie.vote_average is None:
                reasons.append("missing_vote_average")
            elif not movie.vote_average >= constraints.min_vote_average:
                reasons.append("rating_below_minimum")

        if constraints.min_vote_count is not None:
            if movie.vote_count is None:
                reasons.append("missing_vote_count")
            elif movie.vote_count < constraints.min_vote_count:
                reasons.append("vote_count_below_minimum")

        if reasons:
            result.rejected_movies.append(RejectedMovie(movie, reasons))
        else:
            accepted_ids.add(movie.tmdb_id)
            result.eligible_movies.append(movie)

    return result
