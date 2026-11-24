"""Native Ollama tool schemas and callable handlers for the movie data layer.

Pass TOOLS to ollama.chat(tools=TOOLS), then execute requested calls through
execute_tool(name, arguments). Handlers return JSON-compatible data and
raise normal exceptions for the harness to handle. No model or agent loop runs
here, and importing this module does not load credentials or open a database.
"""

from dataclasses import asdict, is_dataclass

from jsonschema import Draft202012Validator, FormatChecker

from media_data_sources.local_movie_store import (
    DEFAULT_DB_PATH,
    get_local_movie as _get_local_movie,
    query_local_movies as _query_local_movies,
    query_local_candidates as _query_local_candidates,
    replace_movie_keywords,
    upsert_movies,
)
from media_data_sources.media_filtering_rules import filter_movies as _filter_movies
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from media_data_sources.movie_source import movie_client, exclude_skipped, get_excluded_movie_ids
from media_data_sources.tmdb_api_client import TMDBClient
from models import Movie, MovieFilters, MoviePage, is_valid_runtime_minutes


def _remote(method: str, *args, cache: bool = False, **kwargs):
    # Method names are supplied only by the fixed wrappers below, never by the model.
    with movie_client(TMDBClient) as client:
        result = getattr(client, method)(*args, **kwargs)
    result = exclude_skipped(result)
    if cache:
        upsert_movies(DEFAULT_DB_PATH, result.movies if isinstance(result, MoviePage) else [result])
    return asdict(result) if is_dataclass(result) else result


def search_movies(title: str, year: int | None = None, page: int = 1, cache: bool = False) -> dict:
    """Resolve a title into TMDB matches; cache them only when requested."""
    return _remote("search_movies", title, year=year, page=page, cache=cache)


def discover_movies(page: int = 1, cache: bool = False, **filters) -> dict:
    """Discover TMDB candidates using MovieFilters fields as named arguments.

    List results can lack runtime; use get_movie_details before final filtering.
    """
    return _remote("discover_movies", MovieFilters(**filters), page=page, cache=cache)


def search_keywords(query: str, page: int = 1) -> dict:
    """Resolve a topic to possible keyword IDs without choosing an ambiguous match."""
    return _remote("search_keywords", query, page=page)


def get_movie_keywords(tmdb_id: int, cache: bool = False) -> dict:
    """Fetch validated tags; optional caching preserves even known-empty snapshots."""
    parent = None
    with movie_client(TMDBClient) as client:
        result = client.get_movie_keywords(tmdb_id)
        if cache and _get_local_movie(DEFAULT_DB_PATH, tmdb_id) is None:
            parent = client.get_movie_details(tmdb_id)
    if cache:
        if parent is not None:
            upsert_movies(DEFAULT_DB_PATH, [parent])
        replace_movie_keywords(DEFAULT_DB_PATH, result)
    return asdict(result)


def get_movie_details(tmdb_id: int, source: str = "tmdb", cache: bool = False) -> dict | None:
    """Read one movie from TMDB or local storage; a local cache miss returns None."""
    if source == "local":
        if cache:
            raise ValueError("cache applies only to fetched TMDB results")
        movie = None if tmdb_id in get_excluded_movie_ids() else _get_local_movie(DEFAULT_DB_PATH, tmdb_id)
        return asdict(movie) if movie is not None else None
    if source != "tmdb":
        raise ValueError("source must be 'tmdb' or 'local'")
    return _remote("get_movie_details", tmdb_id, cache=cache)


def list_movie_genres() -> dict:
    """List supported movie genre IDs and names offline; JSON keys are strings."""
    return {str(key): value for key, value in SUPPORTED_MOVIE_GENRES.items()}


def get_seed_recommendations(tmdb_id: int, page: int = 1, cache: bool = False) -> dict:
    """Retrieve related TMDB candidates, which still require user hard filters."""
    return _remote("get_seed_recommendations", tmdb_id, page=page, cache=cache)


def query_local_movies(title: str | None = None, page: int = 1, **filters) -> dict:
    """Query cached movies; SQL/shared filtering returns 20 eligible records per page."""
    criteria = MovieFilters(**filters)
    return asdict(_query_local_movies(DEFAULT_DB_PATH, criteria, title=title, page=page,
                                    exclude_ids=get_excluded_movie_ids()))


def query_local_candidates(page: int = 1, **filters) -> dict:
    """Internal orchestration helper: incomplete rows need final eligibility checks.

    Deliberately absent from model tools; candidate enrichment is application policy.
    """
    return asdict(_query_local_candidates(DEFAULT_DB_PATH, MovieFilters(**filters), page=page,
                                        exclude_ids=get_excluded_movie_ids()))


def filter_movies(movies: list[dict], exclude_ids: list[int] | None = None, **filters) -> dict:
    """Filter normalized records from earlier tool results, preserving rejection reasons.

    Pass the movies array from a MoviePage, or a list containing a detail result.
    Supply actual retrieved metadata; this tool does not fetch or invent details.
    """
    criteria = MovieFilters(**filters)
    candidates = []
    for movie in movies:
        fields = dict(movie)
        if fields.pop("media_type", "movie") != "movie":
            raise ValueError("Only movies are supported")
        runtime = fields.get("runtime_minutes")
        if runtime is not None and not is_valid_runtime_minutes(runtime):
            raise ValueError("runtime_minutes must be a positive integer or null")
        candidates.append(Movie(**fields))
    return asdict(_filter_movies(candidates, criteria, set(exclude_ids or ()) | get_excluded_movie_ids()))


_GENRE_OPTIONS = ", ".join(f"{genre_id}={name}" for genre_id, name in SUPPORTED_MOVIE_GENRES.items())

FILTER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "include_genre_ids": {"type": ["array", "null"], "uniqueItems": True,
                              "items": {"type": "integer", "enum": list(SUPPORTED_MOVIE_GENRES)},
                              "description": "Optional unique included genre IDs; omitted or null means []. "
                                             "Including a genre does not exclude other genres. "
                                             f"Supported genres: {_GENRE_OPTIONS}."},
        "exclude_genre_ids": {"type": ["array", "null"], "uniqueItems": True,
                              "items": {"type": "integer", "enum": list(SUPPORTED_MOVIE_GENRES)},
                              "description": "Only genres the user explicitly requested to avoid. "
                                             "Exclude movies containing any listed genre; IDs must be unique. "
                                             "Do not infer exclusions from included genres. "
                                             f"Omitted or null means []. Supported genres: {_GENRE_OPTIONS}."},
        "genre_match": {"type": ["string", "null"], "enum": ["any", "all", None], "default": "any",
                        "description": "Included genres use any=OR or all=AND; omitted or null means any."},
        "include_keyword_ids": {"type": ["array", "null"], "uniqueItems": True,
                                "items": {"type": "integer", "minimum": 1},
                                "description": "Optional unique included TMDB keyword IDs. Final local checks require fetched keyword metadata."},
        "exclude_keyword_ids": {"type": ["array", "null"], "uniqueItems": True,
                                "items": {"type": "integer", "minimum": 1},
                                "description": "Optional unique excluded TMDB keyword IDs. Movies with unknown keywords cannot pass an active keyword constraint."},
        "keyword_match": {"type": ["string", "null"], "enum": ["any", "all", None], "default": "any",
                          "description": "Included keywords use any=OR or all=AND, independently of genre_match; omitted or null means any."},
        "release_date_from": {"type": ["string", "null"], "format": "date",
                              "description": "Optional inclusive primary release date, YYYY-MM-DD."},
        "release_date_to": {"type": ["string", "null"], "format": "date",
                            "description": "Optional inclusive primary release date, YYYY-MM-DD."},
        "max_runtime_minutes": {"type": ["integer", "null"], "minimum": 1,
                                "description": "Optional positive duration limit; unknown runtime fails final filtering."},
        "original_language": {"type": ["string", "null"], "pattern": "^[a-z]{2}$",
                              "description": "Optional lowercase two-letter original-language code, such as en."},
        "min_vote_average": {"type": ["number", "null"], "minimum": 0, "maximum": 10,
                             "description": "Optional minimum TMDB user rating, from 0 to 10."},
        "min_vote_count": {"type": ["integer", "null"], "minimum": 0,
                           "description": "Optional nonnegative minimum number of TMDB user ratings."},
        "include_adult": {"type": ["boolean", "null"], "default": False,
                          "description": "Omitted or null means false; unknown adult status is then ineligible."},
    },
    "description": (
        "Hard constraints; omitted or null fields use defaults. Optional limits are unrestricted; adult content is excluded by default. "
        "Genre matching uses any=OR or all=AND. Dates are inclusive primary release dates. "
        "original_language is the movie's language. vote_average is TMDB's 0-10 user score; "
        "vote_count is the number of ratings. Missing required metadata fails final filtering."
    ),
}

MOVIE_SCHEMA = {
    "type": "object", "required": ["tmdb_id", "title"], "additionalProperties": False,
    "properties": {
        "tmdb_id": {"type": "integer", "minimum": 1},
        "title": {"type": "string"},
        "media_type": {"type": "string", "enum": ["movie"]},
        "genre_ids": {"type": ["array", "null"], "items": {"type": "integer"}},
        "keyword_ids": {"type": ["array", "null"], "items": {"type": "integer", "minimum": 1}},
        "adult": {"type": ["boolean", "null"]},
        "runtime_minutes": {"type": ["integer", "null"], "minimum": 1},
        "vote_average": {"type": ["number", "null"]},
        "vote_count": {"type": ["integer", "null"]},
        "popularity": {"type": ["number", "null"], "minimum": 0},
        **{name: {"type": ["string", "null"]} for name in (
            "release_date", "original_language", "overview", "source", "fetched_at",
        )},
    },
}

_PAGE = {"type": "integer", "minimum": 1, "default": 1,
         "description": "Positive page number; default 1."}
_TMDB_PAGE = {**_PAGE, "maximum": 500, "description": "Page number from 1 to 500; default 1."}
_ID = {"type": "integer", "minimum": 1, "description": "Positive TMDB movie ID."}
_CACHE = {"type": "boolean", "default": False,
          "description": "Save fetched metadata in the device's local SQLite cache; false by default."}


def _tool(name, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(required), "additionalProperties": False},
        },
    }


TOOLS = [
    _tool("search_keywords", "Search topic names for possible TMDB keyword IDs. Review matches; do not invent IDs or silently choose an unrelated topic.", {
        "query": {"type": "string", "minLength": 1, "pattern": "\\S",
                  "description": "Nonempty topic name, such as feminism or religion."},
        "page": _PAGE,
    }, ["query"]),
    _tool("get_movie_keywords", "Fetch actual keyword ID/name tags for one movie. cache=true saves known-empty results too and fetches parent details if uncached.", {
        "tmdb_id": _ID, "cache": _CACHE,
    }, ["tmdb_id"]),
    _tool("search_movies", "Find possible movie matches by title; do not silently choose an ambiguous version.", {
        "title": {"type": "string", "minLength": 1, "description": "Nonempty movie title."},
        "year": {"type": ["integer", "null"], "minimum": 1, "maximum": 9999,
                 "description": "Optional primary release year, from 1 to 9999."},
        "page": _TMDB_PAGE, "cache": _CACHE,
    }, ["title"]),
    _tool("discover_movies", "Discover TMDB candidates with combined filters. Fetch missing details before final eligibility checks.", {
        **FILTER_SCHEMA["properties"], "page": _TMDB_PAGE, "cache": _CACHE,
    }),
    _tool("get_movie_details", "Fetch full movie metadata, including runtime, or read one cached record. Local misses return null without remote fallback.", {
        "tmdb_id": _ID,
        "source": {"type": "string", "enum": ["tmdb", "local"], "default": "tmdb",
                   "description": "Metadata source: tmdb (default) or local."},
        "cache": _CACHE,
    }, ["tmdb_id"]),
    _tool("list_movie_genres", "List supported TMDB movie genre IDs mapped to names from the offline catalog. Use these IDs for filters; no credentials are needed.", {}),
    _tool("get_seed_recommendations", "Get candidates related to a liked movie; requested hard filters must be applied separately.", {
        "tmdb_id": _ID, "page": _TMDB_PAGE, "cache": _CACHE,
    }, ["tmdb_id"]),
    _tool("query_local_movies", "Query cached movies with hard filters, 20 per page. Local misses do not establish that TMDB has no match.", {
        **FILTER_SCHEMA["properties"],
        "title": {"type": ["string", "null"], "minLength": 1,
                  "description": "Optional literal title substring; ASCII case-insensitive."},
        "page": _PAGE,
    }),
    _tool("filter_movies", "Check a retrieved candidate batch against hard constraints, exclusions, and duplicates. Returns eligible_movies and rejected_movies with reasons.", {
        "movies": {"type": "array", "items": MOVIE_SCHEMA},
        **FILTER_SCHEMA["properties"],
        "exclude_ids": {"type": ["array", "null"], "items": {"type": "integer", "minimum": 1}},
    }, ["movies"]),
]

AVAILABLE_TOOLS = {function.__name__: function for function in (
    search_movies, discover_movies, get_movie_details, list_movie_genres,
    get_seed_recommendations, query_local_movies, filter_movies, search_keywords, get_movie_keywords,
)}

_TOOL_VALIDATORS = {
    tool["function"]["name"]: Draft202012Validator(
        tool["function"]["parameters"], format_checker=FormatChecker(),
    )
    for tool in TOOLS
}


def execute_tool(name: str, arguments: dict):
    """Validate a model's requested call before running its registered handler.

    Unknown tools raise ValueError. Invalid arguments raise jsonschema's
    ValidationError, which exposes absolute_path, instance, and validator_value
    for harness error messages. Semantic constraints are also checked by the
    existing handlers/models. Service errors propagate unchanged to the harness.
    Successful results are returned without wrapping or changing the arguments.
    """
    if not isinstance(name, str) or name not in AVAILABLE_TOOLS:
        raise ValueError(f"Unknown tool {name!r}. Available tools: {', '.join(AVAILABLE_TOOLS)}")
    _TOOL_VALIDATORS[name].validate(arguments)
    return AVAILABLE_TOOLS[name](**arguments)
