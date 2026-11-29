"""Shared records for movie retrieval, local storage, filtering, and ranking.

Use dataclasses.asdict(record) to produce JSON-compatible dictionaries, including
nested records. Dates are ISO strings so they also work with JSON and SQLite:
YYYY-MM-DD for release dates and UTC ISO 8601 timestamps for fetched_at.
MovieFilters validates external criteria at construction, before any retrieval.
"""

from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from typing import Literal

from media_data_sources.movie_genres import validate_genre_ids


def is_valid_runtime_minutes(value) -> bool:
    """A known runtime is a positive integer; None represents missing metadata."""
    return type(value) is int and value > 0


def validate_movie_keyword_ids(keyword_ids: list[int] | None) -> None:
    """Validate movie metadata without rejecting duplicate IDs or known-empty tags."""
    if keyword_ids is not None and (
        not isinstance(keyword_ids, list)
        or any(type(keyword_id) is not int or keyword_id <= 0 for keyword_id in keyword_ids)
    ):
        raise ValueError("keyword_ids must be None or a list of positive integers")


def validate_movie_popularity(popularity: float | None) -> None:
    """TMDB popularity is an optional finite nonnegative score, not a rating."""
    if popularity is None:
        return
    try:
        valid = type(popularity) in (int, float) and popularity >= 0 and isfinite(popularity)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("popularity must be None or a finite nonnegative number")


@dataclass
class Keyword:
    """A TMDB keyword ID and display name; the catalog is open-ended."""

    id: int
    name: str


@dataclass
class KeywordPage:
    """One keyword search page, preserving all possible matches."""

    keywords: list[Keyword]
    page: int = 1
    has_more: bool = False


@dataclass
class MovieKeywords:
    """Fetched tags for one movie; an empty list is a known-empty result."""

    tmdb_id: int
    keywords: list[Keyword]
    fetched_at: str


@dataclass
class Movie:
    """Normalized metadata identified by TMDB ID; unknown fields stay None.

    Empty genre/keyword lists mean known to have no tags; None means unknown.
    vote_average uses TMDB's 0-10 scale, not MovieLens's user-rating scale.
    source identifies the metadata provider, even when read from a local cache.
    """

    tmdb_id: int
    title: str
    media_type: Literal["movie"] = field(default="movie", init=False)
    release_date: str | None = None
    genre_ids: list[int] | None = None
    original_language: str | None = None
    overview: str | None = None
    adult: bool | None = None
    runtime_minutes: int | None = None
    vote_average: float | None = None
    vote_count: int | None = None
    source: str | None = None
    fetched_at: str | None = None
    keyword_ids: list[int] | None = None
    popularity: float | None = None

    def __post_init__(self) -> None:
        validate_movie_keyword_ids(self.keyword_ids)
        validate_movie_popularity(self.popularity)


@dataclass
class MovieFilters:
    """Explicit hard constraints; omitted or None values use each field's default.

    Optional limits/language remain None (unrestricted); None genre lists become
    empty lists. None matching mode becomes "any" and None adult option becomes
    False, preserving the default exclusion of adult movies.
    Genre selections must contain unique IDs from the supported movie catalog.
    Exclusions must not make the included any/all genre requirement impossible.
    Keywords use unique positive IDs from an open-ended catalog and an independent
    any/all matching mode. Keyword exclusions must also leave inclusion possible.
    Date bounds and numeric limits are inclusive. Original language is an ISO
    language code, not the language used to display translated movie metadata.
    include_adult=False excludes adult movies; True permits either value.
    Soft preferences and watched/rejected IDs are supplied outside this record.
    """

    include_genre_ids: list[int] | None = field(default_factory=list)
    exclude_genre_ids: list[int] | None = field(default_factory=list)
    genre_match: Literal["any", "all"] | None = "any"
    release_date_from: str | None = None
    release_date_to: str | None = None
    max_runtime_minutes: int | None = None
    original_language: str | None = None
    min_vote_average: float | None = None
    min_vote_count: int | None = None
    include_adult: bool | None = False
    include_keyword_ids: list[int] | None = field(default_factory=list)
    exclude_keyword_ids: list[int] | None = field(default_factory=list)
    keyword_match: Literal["any", "all"] | None = "any"

    def __post_init__(self) -> None:
        """Validate new criteria once; use a new record when changing a request."""
        for name in ("include_genre_ids", "exclude_genre_ids"):
            ids = getattr(self, name)
            if ids is None:
                setattr(self, name, [])
            else:
                validate_genre_ids(ids, name)
        if self.genre_match is None:
            self.genre_match = "any"
        if self.genre_match not in ("any", "all"):
            raise ValueError("genre_match must be 'any' or 'all'")

        included = set(self.include_genre_ids)
        excluded = set(self.exclude_genre_ids)
        conflicts = included & excluded
        if conflicts and (self.genre_match == "all" or included <= excluded):
            raise ValueError(
                "Contradictory genre filters: exclude_genre_ids makes "
                f"include_genre_ids impossible with genre_match={self.genre_match!r} "
                f"(conflicting IDs: {sorted(conflicts)}). "
                "Recheck the request; exclude genres only when explicitly requested."
            )

        for name in ("include_keyword_ids", "exclude_keyword_ids"):
            ids = getattr(self, name)
            if ids is None:
                setattr(self, name, [])
                continue
            if not isinstance(ids, list) or any(
                type(keyword_id) is not int or keyword_id <= 0 for keyword_id in ids
            ):
                raise ValueError(f"{name} must be a list of positive integer keyword IDs")
            if len(ids) != len(set(ids)):
                raise ValueError(f"{name} must not contain duplicate keyword IDs")
        if self.keyword_match is None:
            self.keyword_match = "any"
        if self.keyword_match not in ("any", "all"):
            raise ValueError("keyword_match must be 'any' or 'all'")
        included_keywords = set(self.include_keyword_ids)
        excluded_keywords = set(self.exclude_keyword_ids)
        conflicts = included_keywords & excluded_keywords
        if conflicts and (self.keyword_match == "all" or included_keywords <= excluded_keywords):
            raise ValueError(
                "Contradictory keyword filters: exclude_keyword_ids makes "
                f"include_keyword_ids impossible with keyword_match={self.keyword_match!r} "
                f"(conflicting IDs: {sorted(conflicts)})."
            )

        for name in ("release_date_from", "release_date_to"):
            value = getattr(self, name)
            if value is not None:
                try:
                    parsed = date.fromisoformat(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{name} must be a valid YYYY-MM-DD date") from None
                if parsed.isoformat() != value:
                    raise ValueError(f"{name} must use YYYY-MM-DD format")
        if (
            self.release_date_from is not None and self.release_date_to is not None
            and self.release_date_from > self.release_date_to
        ):
            raise ValueError("release_date_from must not follow release_date_to")

        runtime = self.max_runtime_minutes
        if runtime is not None and (type(runtime) is not int or runtime <= 0):
            raise ValueError("max_runtime_minutes must be a positive integer")
        count = self.min_vote_count
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("min_vote_count must be a nonnegative integer")
        rating = self.min_vote_average
        if rating is not None and (
            type(rating) not in (int, float) or not 0 <= rating <= 10
        ):
            raise ValueError("min_vote_average must be a number from 0 to 10")

        language = self.original_language
        if language is not None and (
            not isinstance(language, str) or len(language) != 2
            or not language.isascii() or not language.isalpha() or not language.islower()
        ):
            raise ValueError("original_language must be a lowercase two-letter code")
        if self.include_adult is None:
            self.include_adult = False
        if type(self.include_adult) is not bool:
            raise ValueError("include_adult must be a boolean")


@dataclass
class MoviePage:
    """One successful retrieval page with the constraints actually applied.

    source identifies retrieval (e.g. "tmdb" or "local"). has_more applies only
    to this source/query. Empty movies mean no matches on this page, not an API
    failure. Warnings describe incomplete metadata or local catalog coverage.
    """

    movies: list[Movie]
    source: str
    applied_filters: MovieFilters
    page: int = 1
    has_more: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class RejectedMovie:
    """A rejected candidate with reason codes, e.g. missing_runtime or excluded_id."""

    movie: Movie
    reasons: list[str]


@dataclass
class FilterResult:
    """Eligible candidates in input order and rejected candidates with reasons.

    Filtering code supplies rejection reasons, including missing required data.
    This record performs no filtering, scoring, or preference inference itself.
    """

    eligible_movies: list[Movie] = field(default_factory=list)
    rejected_movies: list[RejectedMovie] = field(default_factory=list)
