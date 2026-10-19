"""TMDB v3 movie retrieval using TMDB_API_KEY from the project's .env file.

Discovery sends supported hard constraints to TMDB. Methods return candidates,
not final recommendations: callers fetch missing details as needed, then apply
filter_movies before ranking. No database writes or Ollama calls happen here.
"""

import os
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from models import Movie, MovieFilters, MoviePage


class TMDBError(RuntimeError):
    """A failed TMDB request with a safe message and optional HTTP status."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _normalize_movie(data: dict) -> Movie:
    genre_ids = data.get("genre_ids")
    if genre_ids is None and data.get("genres") is not None:
        genre_ids = [genre["id"] for genre in data["genres"]]
    runtime = data.get("runtime")
    return Movie(
        tmdb_id=data["id"], title=data["title"],
        release_date=data.get("release_date") or None,
        genre_ids=genre_ids,
        original_language=data.get("original_language") or None,
        overview=data.get("overview") or None,
        adult=data.get("adult"),
        runtime_minutes=runtime if runtime is not None and runtime > 0 else None,
        vote_average=data.get("vote_average"), vote_count=data.get("vote_count"),
        source="tmdb", fetched_at=datetime.now(timezone.utc).isoformat(),
    )


class TMDBClient:
    """Reuse one HTTP session; call close() when finished with the client."""

    def __init__(self, api_key: str | None = None):
        if api_key is None:
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            api_key = os.getenv("TMDB_API_KEY")
        if not api_key or not api_key.strip():
            raise ValueError("Set TMDB_API_KEY in the environment or project .env file")
        self._api_key = api_key.strip()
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
        result = MoviePage(
            movies=[_normalize_movie(item) for item in data["results"]],
            source="tmdb", applied_filters=deepcopy(filters), page=data["page"],
            has_more=data["page"] < min(data["total_pages"], 500),
        )
        if filters.max_runtime_minutes is not None and any(
            movie.runtime_minutes is None for movie in result.movies
        ):
            result.warnings.append(
                "List results omit runtime; fetch movie details before final runtime filtering."
            )
        return result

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
        return _normalize_movie(self._request(f"movie/{tmdb_id}"))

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
