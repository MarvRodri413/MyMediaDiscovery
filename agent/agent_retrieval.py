"""
the pipeline part: search our saved movies first and use TMDB when we can't
get enough results. no model in here.
"""

import sqlite3
from media_data_sources.movie_source import get_excluded_movie_ids
from httpx import HTTPError

from agent.errors import AgentError
from agent.recommendation_policy import score_retrieved_movies, should_expand_search
from agent_tools.native_tools import (
    discover_movies,
    get_movie_details,
    get_movie_keywords,
    query_local_movies,
    query_local_candidates,
    filter_movies as filter_candidate_movies,
)
from media_data_sources.tmdb_api_client import TMDBError, MalformedMovieError, MovieSkippedError
from models import MovieFilters
from user_profile.preferences import required_movie_fields, validate_preferences

MAX_KEYWORD_REQUESTS = 30
ENRICHMENT_BATCH_SIZE = 10
MAX_CACHED_PAGES = 3
MAX_DETAIL_REQUESTS = 30
MAX_POOL_SIZE = 60

def _warn_or_raise(movie_id, error):
    """Skip problems limited to one movie; re-raise other TMDB failures."""
    if not isinstance(error, (MalformedMovieError, MovieSkippedError)) and error.status_code != 404:
        raise error
    if error.status_code == 404:
        get_excluded_movie_ids().add(movie_id)
        #hide it for the rest of this request
    print(f"Warning: Skipping movie {movie_id}; it is unavailable, invalid, or excluded.")

def enrich_candidates(movies, filters, preferences, *, attempted_detail_ids=None, attempted_keyword_ids=None):
    """Fill needed metadata within shared per-request budgets; reuse known-empty tags.

    Inputs normally come from the local candidate query or cached discovery.
    Detail/keyword attempts are recorded before I/O, so failures cannot create
    unbounded retries. Service/storage failures propagate to retrieval policy.
    """
    validate_preferences(preferences)
    MovieFilters(**filters)
    details = set() if attempted_detail_ids is None else attempted_detail_ids
    keywords = set() if attempted_keyword_ids is None else attempted_keyword_ids
    fields = required_movie_fields(preferences)
    needs_keywords = bool(filters.get("include_keyword_ids") or filters.get("exclude_keyword_ids"))
    if not filters.get("include_adult"):
        fields.add("adult")
    for constraint, field in (
        ("include_genre_ids", "genre_ids"), ("exclude_genre_ids", "genre_ids"),
        ("release_date_from", "release_date"), ("release_date_to", "release_date"),
        ("max_runtime_minutes", "runtime_minutes"), ("original_language", "original_language"),
        ("min_vote_average", "vote_average"), ("min_vote_count", "vote_count"),
    ):
        if filters.get(constraint) is not None and filters[constraint] != []:
            fields.add(field)
    enriched = []
    for movie in movies:
        movie_id = movie["tmdb_id"]
        cached = get_movie_details(movie_id, source="local")
        if (cached is None or any(cached.get(field) is None for field in fields)) \
                and movie_id not in details and len(details) < MAX_DETAIL_REQUESTS:
            details.add(movie_id)
            try:
                get_movie_details(movie_id, cache=True)
            except TMDBError as error:
                _warn_or_raise(movie_id, error)
                print(f"Warning: Skipping movie {movie_id}; its metadata is invalid or it is excluded.")
                continue
            cached = get_movie_details(movie_id, source="local")
        if (needs_keywords and cached is not None and cached.get("keyword_ids") is None
                and movie_id not in keywords and len(keywords) < MAX_KEYWORD_REQUESTS):
            keywords.add(movie_id)
            try:
                get_movie_keywords(movie_id, cache=True)
            except TMDBError as error:
                _warn_or_raise(movie_id, error)
                print(f"Warning: Skipping movie {movie_id}; its metadata is invalid or it is excluded.")
                continue
            cached = get_movie_details(movie_id, source="local")
        enriched.append(cached if cached is not None else movie)
    return enriched


def _candidate_snapshot(filters, *, verified_only=False):
    """Read pages before enrichment so changing eligibility cannot shift offsets."""
    candidates = {}
    query = query_local_movies if verified_only else query_local_candidates
    for page in range(1, MAX_CACHED_PAGES + 1):
        result = query(page=page, **filters)
        for movie in result["movies"]:
            candidates.setdefault(movie["tmdb_id"], movie)
            if len(candidates) == MAX_POOL_SIZE:
                return list(candidates.values())
        if not result["has_more"]:
            break
    return list(candidates.values())


def _find_preference_candidates(filters, preferences, want, max_attempts):
    if type(want) is not int or want < 1 or type(max_attempts) is not int or max_attempts < 0:
        raise AgentError("want must be positive and max_attempts nonnegative integers")
    details, keywords, verified = set(), set(), []
    page_limit, has_more = min(max_attempts, 3), True

    def read_verified():
        # Eligible pagination prevents new incomplete low-ID rows from hiding
        # verified matches outside the bounded incomplete-candidate window.
        return _candidate_snapshot(filters, verified_only=True)

    def merge_verified(candidates):
        current = {movie["tmdb_id"]: movie for movie in candidates}
        pool = {}
        for movie in verified:
            movie_id = movie["tmdb_id"]
            # Refresh retained matches even when new rows displaced them from
            # the bounded scan. New metadata must still satisfy hard filters.
            latest = current.get(movie_id)
            if latest is None:
                latest = get_movie_details(movie_id, source="local")
            if latest is not None:
                pool[movie_id] = latest
        for movie in candidates:
            pool.setdefault(movie["tmdb_id"], movie)
        return filter_candidate_movies(list(pool.values()), **filters)["eligible_movies"][:MAX_POOL_SIZE]

    def finish(movies):
        if len(details) >= MAX_DETAIL_REQUESTS or len(keywords) >= MAX_KEYWORD_REQUESTS:
            print("Warning: Candidate enrichment reached its request budget; some scoring metadata may remain unavailable.")
        if len(movies) == MAX_POOL_SIZE and len(movies) < want:
            print("Warning: Candidate pool limit reached; returning available verified matches.")
        return movies

    for attempt in range(page_limit):
        try:
            candidates = enrich_candidates(_candidate_snapshot(filters), filters, preferences,
                                           attempted_detail_ids=details, attempted_keyword_ids=keywords)
            verified = merge_verified(candidates)
            scored = score_retrieved_movies(verified, filters, preferences)
            if not should_expand_search(scored, want, pages_remaining=page_limit - attempt,
                                        has_more=has_more, pool_limit=MAX_POOL_SIZE):
                return finish(verified)
            has_more = fetch_more(filters, attempt + 1, keywords, preferences=preferences, attempted_detail_ids=details)
        except (HTTPError, OSError, sqlite3.Error, TMDBError, AgentError) as error:
            return finish(_verified_partial_or_error(filters, error, "Candidate retrieval", verified, local_search=read_verified))
    try:
        candidates = enrich_candidates(_candidate_snapshot(filters), filters, preferences,
                                       attempted_detail_ids=details, attempted_keyword_ids=keywords)
        return finish(merge_verified(candidates))
    except (HTTPError, OSError, sqlite3.Error, TMDBError, AgentError) as error:
        return finish(_verified_partial_or_error(filters, error, "Candidate enrichment", verified, local_search=read_verified))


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
            try:
                get_movie_keywords(movie_id, cache=True)
            except TMDBError as error:
                _warn_or_raise(movie_id, error)
                print(f"Warning: Skipping movie {movie_id}; its metadata is invalid or it is excluded.")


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
def fetch_more(filters, page, attempted_keyword_ids=None, *, preferences=None, attempted_detail_ids=None):
    if preferences is not None:
        validate_preferences(preferences)
    result = discover_movies(page=page, cache=True, **filters)
    for warning in result.get("warnings", []):
        print("Warning:", warning)
    if attempted_keyword_ids is None:
        attempted_keyword_ids = set()
    if preferences is not None and required_movie_fields(preferences):
        enrich_candidates(result["movies"][:ENRICHMENT_BATCH_SIZE], filters, preferences,
                          attempted_detail_ids=attempted_detail_ids, attempted_keyword_ids=attempted_keyword_ids)
        return result["has_more"]
    for movie in result["movies"][:ENRICHMENT_BATCH_SIZE]:
        cached = get_movie_details(movie["tmdb_id"], source="local")
        if cached is None:
            continue
        if cached["runtime_minutes"] is None:
            try:
                get_movie_details(movie["tmdb_id"], cache=True)
            except TMDBError as error:
                _warn_or_raise(movie["tmdb_id"], error)
                print(f"Warning: Skipping movie {movie['tmdb_id']}; its metadata is invalid or it is excluded.")
                continue
            cached = get_movie_details(movie["tmdb_id"], source="local")
        if filters.get("include_keyword_ids") or filters.get("exclude_keyword_ids"):
            _enrich_keywords([cached], attempted_keyword_ids)
    return result["has_more"]


def _verified_partial_or_error(filters, error, operation, previous_movies, *, local_search=None):
    """A failed search may return verified matches, but never a successful empty fallback."""
    if isinstance(error, AgentError):
        if not isinstance(error.__cause__, sqlite3.Error):
            raise error
        error = error.__cause__
    try:
        movies = search_local(filters) if local_search is None else local_search()
    except (AgentError, sqlite3.Error) as cache_error:
        if isinstance(cache_error, AgentError) and not isinstance(cache_error.__cause__, sqlite3.Error):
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
def find_movies(filters, want=10, max_attempts=3, *, preferences=None):
    try:
        MovieFilters(**filters)
    except (TypeError, ValueError) as error:
        raise AgentError(f"Local search rejected the filters {filters}: {error}") from error
    if preferences is not None:
        validate_preferences(preferences)
        if required_movie_fields(preferences):
            return _find_preference_candidates(filters, preferences, want, max_attempts)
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
