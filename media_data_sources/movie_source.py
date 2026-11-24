"""Keep profile dislikes and malformed IDs out of this request's candidates."""

from contextlib import closing, contextmanager
from contextvars import ContextVar

from media_data_sources.tmdb_api_client import MalformedMovieError, MovieSkippedError
from models import Movie, MoviePage

_excluded_ids = ContextVar("excluded_movie_ids", default=None)


def get_excluded_movie_ids():
    ids = _excluded_ids.get()
    return ids if ids is not None else set()


@contextmanager
def movie_exclusions(disliked_ids):
    """Start a request with dislikes from the profile; do not change the cache."""
    token = _excluded_ids.set(set(disliked_ids))
    try:
        yield
    finally:
        _excluded_ids.reset(token)


@contextmanager
def movie_client(client_factory):
    """Skip excluded IDs and retain malformed IDs only for the current request."""
    with closing(client_factory()) as client:
        client.excluded_movie_ids = set(get_excluded_movie_ids())
        client.malformed_movie_ids = set()
        try:
            yield client
        except MalformedMovieError as error:
            if error.tmdb_id is not None:
                get_excluded_movie_ids().add(error.tmdb_id)
            raise
        finally:
            get_excluded_movie_ids().update(client.malformed_movie_ids)


def exclude_skipped(result):
    """Filter list candidates before caching, counting matches, or enriching them."""
    if isinstance(result, (MoviePage, Movie)):
        excluded = get_excluded_movie_ids()
        if isinstance(result, MoviePage):
            result.movies = [movie for movie in result.movies if movie.tmdb_id not in excluded]
        elif result.tmdb_id in excluded:
            raise MovieSkippedError("Movie is excluded locally")
    return result
