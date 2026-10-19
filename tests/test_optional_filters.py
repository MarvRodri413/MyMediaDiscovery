"""Omitted and explicit-null preferences behave alike across the data layer."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, fields
from pathlib import Path
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator

from agent_tools import native_tools
from agent_tools.media import main
from media_data_sources.local_movie_store import query_local_movies, upsert_movies
from media_data_sources.media_filtering_rules import filter_movies
from media_data_sources.tmdb_api_client import TMDBClient
from models import Movie, MovieFilters


NULL_FILTERS = {field.name: None for field in fields(MovieFilters)}


class OptionalFilterTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "media.sqlite3"
        self.movie = Movie(tmdb_id=1, title="Incomplete metadata", adult=False)

    def test_all_null_preferences_equal_omitted_preferences(self):
        self.assertEqual(MovieFilters(**json.loads(json.dumps(NULL_FILTERS))), MovieFilters())
        self.assertEqual(MovieFilters(include_genre_ids=None).include_genre_ids, [])
        self.assertEqual(MovieFilters(genre_match=None).genre_match, "any")
        self.assertFalse(MovieFilters(include_adult=None).include_adult)

    def test_null_preferences_do_not_require_optional_movie_metadata(self):
        result = filter_movies([self.movie], MovieFilters(**NULL_FILTERS))
        self.assertEqual(result.eligible_movies, [self.movie])
        result = filter_movies([self.movie], MovieFilters(max_runtime_minutes=100))
        self.assertEqual(result.rejected_movies[0].reasons, ["missing_runtime"])

    def test_tmdb_omits_null_parameters_and_preserves_explicit_zero_limits(self):
        with patch("media_data_sources.tmdb_api_client.requests.Session") as factory:
            session = factory.return_value
            session.get.return_value = Mock(status_code=200)
            session.get.return_value.json.return_value = {"results": [], "page": 1, "total_pages": 0}
            client = TMDBClient(api_key="fake-test-key")
            self.addCleanup(client.close)
            client.discover_movies(MovieFilters(**NULL_FILTERS))
            self.assertEqual(session.get.call_args.kwargs["params"], {
                "api_key": "fake-test-key", "language": "en-US", "page": 1,
                "include_adult": "false", "include_video": "false",
            })
            client.discover_movies(MovieFilters(min_vote_average=0, min_vote_count=0))
            params = session.get.call_args.kwargs["params"]
            self.assertEqual(params["vote_average.gte"], 0)
            self.assertEqual(params["vote_count.gte"], 0)
            client.search_movies("Example", year=None)
            self.assertNotIn("primary_release_year", session.get.call_args.kwargs["params"])

    def test_local_query_retains_movies_with_unknown_optional_metadata(self):
        upsert_movies(self.db, [self.movie])
        defaults = query_local_movies(self.db, MovieFilters())
        explicit_nulls = query_local_movies(self.db, MovieFilters(**NULL_FILTERS))
        self.assertEqual(explicit_nulls, defaults)
        self.assertEqual(explicit_nulls.movies, [self.movie])

    def test_native_schemas_accept_null_filters_and_handlers_use_defaults(self):
        upsert_movies(self.db, [self.movie])
        for tool in native_tools.TOOLS:
            name = tool["function"]["name"]
            if name in ("discover_movies", "query_local_movies", "filter_movies"):
                arguments = {**NULL_FILTERS}
                if name == "filter_movies":
                    arguments.update(movies=[asdict(self.movie)], exclude_ids=None)
                with self.subTest(tool=name):
                    Draft202012Validator(tool["function"]["parameters"]).validate(arguments)
        with patch.object(native_tools, "DEFAULT_DB_PATH", self.db), patch.object(native_tools, "TMDBClient") as factory:
            page = query_local_movies(self.db, MovieFilters())
            factory.return_value.discover_movies.return_value = page
            native_tools.execute_tool("discover_movies", NULL_FILTERS)
            factory.return_value.discover_movies.assert_called_once_with(MovieFilters(), page=1)
            self.assertEqual(native_tools.execute_tool("query_local_movies", NULL_FILTERS)["movies"], [asdict(self.movie)])
            result = native_tools.execute_tool("filter_movies", {
                **NULL_FILTERS, "movies": [asdict(self.movie)], "exclude_ids": None,
            })
            self.assertEqual(result["eligible_movies"], [asdict(self.movie)])
            self.assertEqual(factory.call_count, 1)

    def test_cli_accepts_json_null_fields(self):
        upsert_movies(self.db, [self.movie])
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["local", "--db", str(self.db), "--filters", json.dumps(NULL_FILTERS)])
        result = json.loads(output.getvalue())
        self.assertEqual(status, 0)
        self.assertEqual(result["data"]["movies"], [asdict(self.movie)])
        self.assertEqual(result["data"]["applied_filters"], asdict(MovieFilters()))

    def test_omitted_null_and_empty_genres_match_across_interfaces(self):
        upsert_movies(self.db, [self.movie])
        expected = None
        with patch.object(native_tools, "DEFAULT_DB_PATH", self.db):
            for filters in ({}, {"include_genre_ids": None, "exclude_genre_ids": None},
                            {"include_genre_ids": [], "exclude_genre_ids": []}):
                with self.subTest(filters=filters):
                    native = native_tools.execute_tool("query_local_movies", filters)
                    output = io.StringIO()
                    with redirect_stdout(output):
                        status = main([
                            "local", "--db", str(self.db), "--filters", json.dumps(filters),
                        ])
                    self.assertEqual(status, 0)
                    self.assertEqual(json.loads(output.getvalue())["data"], native)
                    self.assertEqual(native["movies"], [asdict(self.movie)])
                    if expected is None:
                        expected = native
                    self.assertEqual(native, expected)


if __name__ == "__main__":
    unittest.main()
