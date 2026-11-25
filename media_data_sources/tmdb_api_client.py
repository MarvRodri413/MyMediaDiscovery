"""TMDB v3 movie retrieval using TMDB_API_KEY from the project's .env file.

Discovery sends supported hard constraints to TMDB. Methods return candidates,
not final recommendations: callers fetch missing details as needed, then apply
filter_movies before ranking. No database writes or Ollama calls happen here.
"""

import os
from copy import deepcopy
from datetime import date, datetime, timezone
from math import isfinite
from pathlib import Path

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from models import Keyword, KeywordPage, Movie, MovieFilters, MovieKeywords, MoviePage


class TMDBError(RuntimeError):
    """A TMDB configuration or request failure with a safe message."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class MalformedMovieError(TMDBError):
    """An invalid movie record; a usable ID allows persistent exclusion."""

    def __init__(self, tmdb_id=None):
        super().__init__("TMDB returned invalid movie metadata")
        self.tmdb_id = tmdb_id if type(tmdb_id) is int and tmdb_id > 0 else None


class MovieSkippedError(TMDBError):
    """A locally excluded movie must not trigger a remote lookup."""


def _validate_keywords(items) -> None:
    """Validate upstream tags without putting payload contents in exceptions."""
    # Malformed keyword records previously raised raw exceptions or passed through unchecked.
    # Validate them here so callers receive a safe TMDBError without exposing the payload.
    if not isinstance(items, list):
        raise TMDBError("TMDB returned malformed keyword records")
    for item in items:
        if (
            not isinstance(item, dict)
            or type(item.get("id")) is not int or item["id"] <= 0
            or not isinstance(item.get("name"), str) or not item["name"].strip()
        ):
            raise TMDBError("TMDB returned malformed keyword records")


def _normalize_movie(data: dict) -> Movie:
    try:
        if not isinstance(data, dict) or type(data.get("id")) is not int or data["id"] <= 0:
            raise ValueError
        if not isinstance(data.get("title"), str) or not data["title"].strip():
            raise ValueError
        genre_ids = data.get("genre_ids")
        if genre_ids is None and data.get("genres") is not None:
            genre_ids = [genre["id"] for genre in data["genres"]]
        if genre_ids is not None and (not isinstance(genre_ids, list) or any(
            type(value) is not int or value <= 0 for value in genre_ids
        )):
            raise ValueError
        runtime = data.get("runtime")
        if runtime is not None and (type(runtime) is not int or runtime < 0):
            raise ValueError
        if data.get("adult") is not None and type(data["adult"]) is not bool:
            raise ValueError
        for field in ("release_date", "original_language", "overview"):
            if data.get(field) is not None and not isinstance(data[field], str):
                raise ValueError
        if data.get("release_date"):
            if len(data["release_date"]) != 10:
                raise ValueError
            date.fromisoformat(data["release_date"])
        average, count = data.get("vote_average"), data.get("vote_count")
        if average is not None and (type(average) not in (int, float) or not isfinite(average) or not 0 <= average <= 10):
            raise ValueError
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError
        return Movie(
            tmdb_id=data["id"], title=data["title"],
            release_date=data.get("release_date") or None,
            genre_ids=genre_ids,
            original_language=data.get("original_language") or None,
            overview=data.get("overview") or None,
            adult=data.get("adult"),
            runtime_minutes=runtime if runtime is not None and runtime > 0 else None,
            vote_average=data.get("vote_average"), vote_count=data.get("vote_count"),
            popularity=data.get("popularity"),
            source="tmdb", fetched_at=datetime.now(timezone.utc).isoformat(),
        )
    except (KeyError, TypeError, ValueError):
        raise MalformedMovieError(data.get("id") if isinstance(data, dict) else None) from None


class TMDBClient:
    """Reuse one HTTP session; call close() when finished with the client."""

    def __init__(self, api_key: str | None = None):
        if api_key is None:
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            api_key = os.getenv("TMDB_API_KEY")
        if not api_key or not api_key.strip():
            raise TMDBError("Set TMDB_API_KEY in the environment or project .env file")
        self._api_key = api_key.strip()
        self.excluded_movie_ids = set()
        self.malformed_movie_ids = set()
        self._session = requests.Session()
        retries = Retry(
            total=2, backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True, raise_on_status=False,
        )
        self._session.mount("https://", HTTPAdapter(max_retries=retries))

    def close(self) -> None:
        self._session.close()

    def _request(self, path: str, params: dict | None = None) -> dict:
        query = {"api_key": self._api_key, "language": "en-US", **(params or {})}
        try:
            response = self._session.get(
                f"https://api.themoviedb.org/3/{path}", params=query, timeout=10,
            )
        except requests.RequestException:
            # Requests exception messages can contain a URL with the API key.
            raise TMDBError("TMDB network request failed after retries") from None
        if response.status_code >= 400:
            message = {
                401: "TMDB authentication failed; check TMDB_API_KEY",
                403: "TMDB access denied",
                404: "TMDB resource not found",
                429: "TMDB rate limit reached; try again later",
            }.get(response.status_code, f"TMDB request failed (HTTP {response.status_code})")
            raise TMDBError(message, response.status_code)
        try:
            data = response.json()
        except ValueError:
            raise TMDBError("TMDB returned invalid JSON") from None
        if not isinstance(data, dict):
            raise TMDBError("TMDB returned an unexpected response format")
        return data

    def _get_page(self, path: str, params: dict, filters: MovieFilters, page: int) -> MoviePage:
        if type(page) is not int or not 1 <= page <= 500:
            raise ValueError("page must be an integer from 1 to 500")
        data = self._request(path, {**params, "page": page})
        if (not isinstance(data.get("results"), list) or type(data.get("page")) is not int
                or data["page"] != page or type(data.get("total_pages")) is not int
                or data["total_pages"] < 0):
            raise TMDBError("TMDB returned malformed movie pagination")
        result = MoviePage(
            movies=[],
            source="tmdb", applied_filters=deepcopy(filters), page=data["page"],
            has_more=data["page"] < min(data["total_pages"], 500),
        )
        malformed_count = 0
        for item in data["results"]:
            if isinstance(item, dict) and type(item.get("id")) is int and item["id"] in self.excluded_movie_ids:
                continue
            try:
                result.movies.append(_normalize_movie(item))
            except MalformedMovieError as error:
                malformed_count += 1
                if error.tmdb_id is not None:
                    self.malformed_movie_ids.add(error.tmdb_id)
        if malformed_count:
            result.warnings.append(f"Skipped {malformed_count} malformed movie record(s).")
        if filters.max_runtime_minutes is not None and any(
            movie.runtime_minutes is None for movie in result.movies
        ):
            result.warnings.append(
                "List results omit runtime; fetch movie details before final runtime filtering."
            )
        if (filters.include_keyword_ids or filters.exclude_keyword_ids) and any(
            movie.keyword_ids is None for movie in result.movies
        ):
            result.warnings.append(
                "List results omit keywords; fetch movie keywords before final keyword filtering."
            )
        return result

    def search_keywords(self, query: str, page: int = 1) -> KeywordPage:
        """Return keyword ID/name matches without choosing a topic for the caller."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        if type(page) is not int or page < 1:
            raise ValueError("page must be a positive integer")
        data = self._request("search/keyword", {"query": query.strip(), "page": page})
        items = data.get("results")
        _validate_keywords(items)
        result_page, total_pages, total_results = (
            data.get("page"), data.get("total_pages"), data.get("total_results"),
        )
        # Invalid pagination is an upstream service failure, not a model argument error.
        if (
            type(result_page) is not int or result_page != page
            or type(total_pages) is not int or total_pages < 0
            or type(total_results) is not int or total_results < len(items)
            or (items and result_page > total_pages)
            or (total_pages == 0 and total_results != 0)
        ):
            raise TMDBError("TMDB returned malformed keyword pagination")
        return KeywordPage(
            keywords=[Keyword(id=item["id"], name=item["name"]) for item in items],
            page=result_page, has_more=result_page < total_pages,
        )

    def get_movie_keywords(self, tmdb_id: int) -> MovieKeywords:
        """Fetch actual tags for one movie without retrieving details or writing a cache."""
        if type(tmdb_id) is not int or tmdb_id <= 0:
            raise ValueError("tmdb_id must be a positive integer")
        if tmdb_id in self.excluded_movie_ids:
            raise MovieSkippedError("Movie is excluded locally; no keyword request was sent")
        data = self._request(f"movie/{tmdb_id}/keywords")
        # Reject mismatched IDs before another movie's tags can be associated with this request.
        if type(data.get("id")) is not int or data["id"] != tmdb_id:
            raise TMDBError("TMDB returned a mismatched or invalid movie ID for keywords")
        items = data.get("keywords")
        _validate_keywords(items)
        return MovieKeywords(
            tmdb_id=data["id"],
            keywords=[Keyword(id=item["id"], name=item["name"]) for item in items],
            fetched_at=datetime.now(timezone.utc).isoformat(),
        )

    def search_movies(self, title: str, year: int | None = None, page: int = 1) -> MoviePage:
        """Return title matches; an optional year selects the primary release year."""
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a nonempty string")
        if year is not None and (type(year) is not int or not 1 <= year <= 9999):
            raise ValueError("year must be an integer from 1 to 9999")
        params = {"query": title.strip(), "include_adult": "false"}
        filters = MovieFilters()
        if year is not None:
            params["primary_release_year"] = year
            filters = MovieFilters(
                release_date_from=f"{year:04d}-01-01", release_date_to=f"{year:04d}-12-31",
            )
        return self._get_page("search/movie", params, filters, page)

    def discover_movies(self, filters: MovieFilters, page: int = 1) -> MoviePage:
        """Push combined hard constraints to TMDB; do not fetch details implicitly."""
        params = {"include_adult": str(filters.include_adult).lower(), "include_video": "false"}
        if filters.include_genre_ids:
            separator = "|" if filters.genre_match == "any" else ","
            params["with_genres"] = separator.join(map(str, filters.include_genre_ids))
        if filters.exclude_genre_ids:
            params["without_genres"] = ",".join(map(str, filters.exclude_genre_ids))
        if filters.include_keyword_ids:
            separator = "|" if filters.keyword_match == "any" else ","
            params["with_keywords"] = separator.join(map(str, filters.include_keyword_ids))
        if filters.exclude_keyword_ids:
            params["without_keywords"] = ",".join(map(str, filters.exclude_keyword_ids))
        for field, parameter in (
            ("release_date_from", "primary_release_date.gte"),
            ("release_date_to", "primary_release_date.lte"),
            ("max_runtime_minutes", "with_runtime.lte"),
            ("original_language", "with_original_language"),
            ("min_vote_average", "vote_average.gte"),
            ("min_vote_count", "vote_count.gte"),
        ):
            value = getattr(filters, field)
            if value is not None:
                params[parameter] = value
        if filters.max_runtime_minutes is not None:
            params["with_runtime.gte"] = 1
        return self._get_page("discover/movie", params, filters, page)

    def get_movie_details(self, tmdb_id: int) -> Movie:
        """Fetch full metadata, including runtime, for one candidate."""
        if type(tmdb_id) is not int or tmdb_id <= 0:
            raise ValueError("tmdb_id must be a positive integer")
        if tmdb_id in self.excluded_movie_ids:
            raise MovieSkippedError("Movie is excluded locally; no detail request was sent")
        data = self._request(f"movie/{tmdb_id}")
        if type(data.get("id")) is not int or data["id"] != tmdb_id:
            raise MalformedMovieError(tmdb_id)
        return _normalize_movie(data)

    def list_movie_genres(self) -> dict[int, str]:
        """Return official TMDB movie genre IDs mapped to display names."""
        data = self._request("genre/movie/list")
        return {genre["id"]: genre["name"] for genre in data["genres"]}

    def get_seed_recommendations(self, tmdb_id: int, page: int = 1) -> MoviePage:
        """Retrieve related candidates; this endpoint does not apply user constraints."""
        if type(tmdb_id) is not int or tmdb_id <= 0:
            raise ValueError("tmdb_id must be a positive integer")
        result = self._get_page(
            f"movie/{tmdb_id}/recommendations", {}, MovieFilters(include_adult=True), page,
        )
        result.warnings.append("Seed candidates require the requested hard filters before ranking.")
        return result
