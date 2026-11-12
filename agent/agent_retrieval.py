"""
the pipeline part: search our saved movies first and use TMDB when we can't
get enough results. no model in here.
"""

import sqlite3

from httpx import HTTPError

from agent.errors import AgentError
from agent_tools.native_tools import (
    discover_movies,
    get_movie_details,
    get_movie_keywords,
    query_local_movies,
)
from media_data_sources.tmdb_api_client import TMDBError
from models import MovieFilters

MAX_KEYWORD_REQUESTS = 30
ENRICHMENT_BATCH_SIZE = 10
MAX_CACHED_PAGES = 3


def _enrich_keywords(movies, attempted_ids, limit=MAX_KEYWORD_REQUESTS):
    """Fill unknown tags only; [] is a completed lookup, not a cache miss."""
    # Fresh candidates previously failed keyword checks because retrieval fetched only movie details.
    # Fetch and cache unknown tags before eligibility checks, reusing known snapshots within the budget.
    for movie in movies:
        if len(attempted_ids) >= min(limit, MAX_KEYWORD_REQUESTS):
            break
        movie_id = movie["tmdb_id"]
        if movie.get("keyword_ids") is None and movie_id not in attempted_ids:
            attempted_ids.add(movie_id)
            get_movie_keywords(movie_id, cache=True)


def _enrich_cached_keywords(filters, attempted_ids):
    """Inspect a bounded pool without keyword gates, then enrich before final checks."""
    if not (filters.get("include_keyword_ids") or filters.get("exclude_keyword_ids")):
        return
    base_filters = {key: value for key, value in filters.items()
                    if key not in ("include_keyword_ids", "exclude_keyword_ids", "keyword_match")}
    limit = min(len(attempted_ids) + ENRICHMENT_BATCH_SIZE, MAX_KEYWORD_REQUESTS)
    for page in range(1, MAX_CACHED_PAGES + 1):
        if len(attempted_ids) >= limit:
            break
        result = query_local_movies(page=page, **base_filters)
        _enrich_keywords(result["movies"], attempted_ids, limit)
        if not result["has_more"]:
            break


#check the movies we already have saved locally (20 per page, we only look at page 1)
def search_local(filters):
    try:
        result = query_local_movies(**filters)
    except (TypeError, ValueError) as error:
        #filters that MovieFilters doesn't accept
        raise AgentError(f"Local search rejected the filters {filters}: {error}") from error
    except sqlite3.Error as error:
        raise AgentError(f"Local movie database error: {error}") from error
    return result["movies"]


#pull more movies from TMDB and save them locally
def fetch_more(filters, page, attempted_keyword_ids=None):
    result = discover_movies(page=page, cache=True, **filters)
    if attempted_keyword_ids is None:
        attempted_keyword_ids = set()
    for movie in result["movies"][:ENRICHMENT_BATCH_SIZE]:
        cached = get_movie_details(movie["tmdb_id"], source="local")
        if cached["runtime_minutes"] is None:
            get_movie_details(movie["tmdb_id"], cache=True)
        if filters.get("include_keyword_ids") or filters.get("exclude_keyword_ids"):
            _enrich_keywords([cached], attempted_keyword_ids)
    return result["has_more"]


def _verified_partial_or_error(filters, error, operation, previous_movies):
    """A failed search may return verified matches, but never a successful empty fallback."""
    if isinstance(error, AgentError):
        if not isinstance(error.__cause__, sqlite3.Error):
            raise error
        error = error.__cause__
    try:
        movies = search_local(filters)
    except AgentError as cache_error:
        if not isinstance(cache_error.__cause__, sqlite3.Error):
            raise
        # A cache read failure does not invalidate an already verified snapshot.
        movies = previous_movies
    if movies:
        print(f"Warning: {operation} failed; returning {len(movies)} verified cached movies.")
        return movies
    raise AgentError(
        f"{operation} failed and no verified movie results are available. "
        "Check TMDB availability and credentials, close other cache writers, "
        "check that data/local is writable, then retry."
    ) from error


#local first, then top up from TMDB until we have enough
def find_movies(filters, want=10, max_attempts=3):
    try:
        MovieFilters(**filters)
    except (TypeError, ValueError) as error:
        raise AgentError(f"Local search rejected the filters {filters}: {error}") from error
    attempted_keyword_ids = set()
    verified_movies = []
    #try up to 3 times, grabbing a new page of TMDB each time
    for attempt in range(max_attempts):
        try:
            _enrich_cached_keywords(filters, attempted_keyword_ids)
            verified_movies = search_local(filters)
            print("Attempt", attempt, "found", len(verified_movies), "movies")
            if len(verified_movies) >= want:
                return verified_movies
            if not fetch_more(filters, page=attempt + 1, attempted_keyword_ids=attempted_keyword_ids):
                break
        except (HTTPError, OSError, sqlite3.Error, TMDBError, AgentError) as error:
            return _verified_partial_or_error(filters, error, "Movie retrieval", verified_movies)
    # Include candidates from the last fetch, subject to the same global budget.
    try:
        _enrich_cached_keywords(filters, attempted_keyword_ids)
        return search_local(filters)
    except (HTTPError, OSError, sqlite3.Error, TMDBError, AgentError) as error:
        return _verified_partial_or_error(filters, error, "Final keyword enrichment", verified_movies)
