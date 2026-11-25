"""One JSON command-line interface over the existing movie data functions.

Run from the project root: python -m agent_tools.media --help
Command descriptions and examples for the agent live in agent/tools.yaml.
"""

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

from media_data_sources.local_movie_store import (
    DEFAULT_DB_PATH, get_local_movie, query_local_movies, replace_movie_keywords, upsert_movies,
)
from media_data_sources.media_filtering_rules import filter_movies
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from media_data_sources.movie_source import movie_client, exclude_skipped
from media_data_sources.tmdb_api_client import TMDBClient, TMDBError
from models import Movie, MovieFilters, MoviePage, is_valid_runtime_minutes


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Keep argument failures machine-readable, just like operation failures.
        raise ValueError(message)


def _filters(value: str) -> MovieFilters:
    try:
        data = json.loads(value)
        if not isinstance(data, dict):
            raise ValueError("--filters must be a JSON object")
        return MovieFilters(**data)
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="Search TMDB by title")
    search.add_argument("--title", required=True)
    search.add_argument("--year", type=int)

    keyword_search = commands.add_parser("keyword-search", help="Resolve a topic to TMDB keyword IDs")
    keyword_search.add_argument("--query", required=True)
    keywords = commands.add_parser("keywords", help="Fetch a movie's keyword tags, optionally caching them")
    keywords.add_argument("--tmdb-id", required=True, type=int)

    discover = commands.add_parser("discover", help="Discover TMDB candidates with combined filters")
    local = commands.add_parser("local", help="Query the local movie cache")
    local.add_argument("--title", help="Optional literal title substring")

    details = commands.add_parser("details", help="Get full metadata by TMDB ID")
    details.add_argument("--tmdb-id", required=True, type=int)
    details.add_argument("--source", choices=("tmdb", "local"), default="tmdb")

    commands.add_parser("genres", help="List supported movie genre IDs and names offline")
    seed = commands.add_parser("seed", help="Get TMDB candidates related to one movie")
    seed.add_argument("--tmdb-id", required=True, type=int)

    filtering = commands.add_parser("filter", help="Apply hard filters to saved movie JSON")
    filtering.add_argument("--input", required=True, help="JSON file path, or - for stdin")
    filtering.add_argument("--exclude-ids", nargs="*", type=int, default=[])

    for command in (discover, local, filtering):
        command.add_argument(
            "--filters", type=_filters, default="{}",
            help="MovieFilters as JSON; genre IDs must be unique and supported (see genres); "
                 "resolve keyword IDs with keyword-search; genre_match and keyword_match use any=OR, all=AND",
        )
    for command in (search, discover, local, seed, keyword_search):
        command.add_argument("--page", type=int, default=1)
    for command in (search, discover, details, seed, keywords):
        command.add_argument("--cache", action="store_true", help="Save fetched movies in SQLite")
    for command in (search, discover, local, details, seed, keywords):
        command.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite file path")
    return parser


def _read_movies(input_path: str) -> list[Movie]:
    if input_path == "-":
        data = json.load(sys.stdin)
    else:
        with Path(input_path).open(encoding="utf-8") as source:
            data = json.load(source)
    if isinstance(data, dict) and "ok" in data:
        if data["ok"] is not True:
            raise ValueError("Input contains a failed tool result")
        data = data["data"]
    if isinstance(data, dict) and "movies" in data:
        data = data["movies"]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("Input must contain a Movie, a movie array, or a MoviePage")
    movies = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Each movie must be a JSON object")
        fields = dict(item)
        if fields.pop("media_type", "movie") != "movie":
            raise ValueError("Only movies are supported")
        runtime = fields.get("runtime_minutes")
        if runtime is not None and not is_valid_runtime_minutes(runtime):
            raise ValueError("runtime_minutes must be a positive integer or null")
        movies.append(Movie(**fields))
    return movies


def _execute(args):
    if args.command == "genres":
        return SUPPORTED_MOVIE_GENRES
    if args.command == "local":
        return query_local_movies(args.db, args.filters, title=args.title, page=args.page)
    if args.command == "filter":
        return filter_movies(_read_movies(args.input), args.filters, args.exclude_ids)
    if args.command == "details" and args.source == "local":
        if args.cache:
            raise ValueError("--cache applies only to fetched TMDB results")
        return get_local_movie(args.db, args.tmdb_id)

    parent = None
    with movie_client(TMDBClient) as client:
        if args.command == "keyword-search":
            result = client.search_keywords(args.query, page=args.page)
        elif args.command == "keywords":
            result = client.get_movie_keywords(args.tmdb_id)
            if args.cache and get_local_movie(args.db, args.tmdb_id) is None:
                parent = client.get_movie_details(args.tmdb_id)
        elif args.command == "search":
            result = client.search_movies(args.title, year=args.year, page=args.page)
        elif args.command == "discover":
            result = client.discover_movies(args.filters, page=args.page)
        elif args.command == "details":
            result = client.get_movie_details(args.tmdb_id)
        else:
            result = client.get_seed_recommendations(args.tmdb_id, page=args.page)
    result = exclude_skipped(result)
    if getattr(args, "cache", False):
        if args.command == "keywords":
            if parent is not None:
                upsert_movies(args.db, [parent])
            replace_movie_keywords(args.db, result)
        else:
            movies = result.movies if isinstance(result, MoviePage) else [result]
            upsert_movies(args.db, movies)
    return result


def main(argv: list[str] | None = None) -> int:
    try:
        result = _execute(build_parser().parse_args(argv))
    except (ValueError, TypeError, KeyError, OSError, sqlite3.Error, TMDBError) as error:
        details = {"type": type(error).__name__, "message": str(error)}
        if isinstance(error, TMDBError):
            details["status_code"] = error.status_code
        print(json.dumps({"ok": False, "error": details}))
        return 2 if isinstance(error, (ValueError, TypeError, KeyError)) else 1
    data = asdict(result) if is_dataclass(result) else result
    print(json.dumps({"ok": True, "data": data}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
