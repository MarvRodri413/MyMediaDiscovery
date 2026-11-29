"""Native tool schema contracts and dispatch into the existing movie data layer."""

import inspect
import json
import sqlite3
import tempfile
import unittest
from dataclasses import asdict, fields
from pathlib import Path
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator, ValidationError

from agent_tools import native_tools
from media_data_sources.local_movie_store import get_local_movie, upsert_movies
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from media_data_sources.tmdb_api_client import TMDBError
from models import Keyword, KeywordPage, Movie, MovieFilters, MovieKeywords, MoviePage

try:
    from ollama import ChatResponse, Tool
except ImportError:
    ChatResponse = Tool = None  # The registry itself also works with Ollama's HTTP API.


class NativeToolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "media.sqlite3"
        path_patch = patch.object(native_tools, "DEFAULT_DB_PATH", self.db)
        path_patch.start()
        self.addCleanup(path_patch.stop)
        self.movie = Movie(
            tmdb_id=603, title="Example", genre_ids=[35], adult=False,
            runtime_minutes=95, original_language="en",
        )
        self.page = MoviePage([self.movie], source="tmdb", applied_filters=MovieFilters())
        self.schemas = {tool["function"]["name"]: tool["function"]["parameters"]
                        for tool in native_tools.TOOLS}

    def test_schemas_match_handlers_and_shared_filter_fields(self):
        self.assertEqual(set(self.schemas), set(native_tools.AVAILABLE_TOOLS))
        filter_fields = {field.name for field in fields(MovieFilters)}
        self.assertEqual(filter_fields, set(native_tools.FILTER_SCHEMA["properties"]))
        self.assertEqual({field.name for field in fields(Movie)},
                         set(native_tools.MOVIE_SCHEMA["properties"]))
        for name, schema in self.schemas.items():
            with self.subTest(name=name):
                Draft202012Validator.check_schema(schema)
                signature = inspect.signature(native_tools.AVAILABLE_TOOLS[name])
                signature.bind(**{key: None for key in schema["properties"]})
        json.dumps(native_tools.TOOLS)

    @unittest.skipIf(Tool is None, "Ollama SDK is optional for HTTP API users")
    def test_installed_sdk_preserves_exposed_argument_names_and_descriptions(self):
        for schema in native_tools.TOOLS:
            with self.subTest(name=schema["function"]["name"]):
                outgoing = Tool.model_validate(schema).model_dump(exclude_none=True)
                expected = schema["function"]["parameters"]
                actual = outgoing["function"]["parameters"]
                self.assertEqual(set(actual["properties"]), set(expected["properties"]))
                for field in native_tools.FILTER_SCHEMA["properties"]:
                    if field in actual["properties"]:
                        self.assertEqual(actual["properties"][field]["description"],
                                         expected["properties"][field]["description"])
                        if field in ("include_genre_ids", "exclude_genre_ids"):
                            # The SDK preserves item enums and descriptions, but some
                            # versions omit uniqueItems. MovieFilters enforces uniqueness.
                            self.assertEqual(actual["properties"][field]["items"],
                                             expected["properties"][field]["items"])
                if schema["function"]["name"] == "filter_movies":
                    self.assertEqual(actual["properties"]["movies"]["items"], native_tools.MOVIE_SCHEMA)

    def test_discovery_constructs_filters_and_returns_json_ready_page(self):
        arguments = {
            "include_genre_ids": [35], "genre_match": "any",
            "max_runtime_minutes": 100, "original_language": "en", "page": 2,
        }
        Draft202012Validator(self.schemas["discover_movies"]).validate(arguments)
        with patch.object(native_tools, "TMDBClient") as factory:
            client = factory.return_value
            client.discover_movies.return_value = self.page
            result = native_tools.execute_tool("discover_movies", arguments)
            client.discover_movies.assert_called_once_with(MovieFilters(
                include_genre_ids=[35], max_runtime_minutes=100, original_language="en",
            ), page=2)
            client.close.assert_called_once()
        self.assertEqual(json.loads(json.dumps(result))["movies"][0]["tmdb_id"], 603)
        self.assertFalse(self.db.exists())

    @unittest.skipIf(ChatResponse is None, "Ollama SDK is optional for HTTP API users")
    def test_ollama_tool_call_dispatches_through_registry(self):
        response = ChatResponse.model_validate({
            "model": "qwen3:8b", "done": True,
            "message": {"role": "assistant", "content": "", "tool_calls": [{
                "function": {"name": "get_movie_details", "arguments": {"tmdb_id": 603}},
            }]},
        })
        call = response.message.tool_calls[0]
        with patch.object(native_tools, "TMDBClient") as factory:
            factory.return_value.get_movie_details.return_value = self.movie
            result = native_tools.execute_tool(call.function.name, call.function.arguments)
        message = {"role": "tool", "tool_name": call.function.name, "content": json.dumps(result)}
        self.assertEqual(json.loads(message["content"])["runtime_minutes"], 95)

    def test_remote_wrappers_preserve_arguments_and_cache_only_when_requested(self):
        with patch.object(native_tools, "TMDBClient") as factory:
            client = factory.return_value
            client.search_movies.return_value = self.page
            client.get_movie_details.return_value = self.movie
            client.get_seed_recommendations.return_value = self.page
            native_tools.search_movies("Example", year=2020, page=2)
            client.search_movies.assert_called_once_with("Example", year=2020, page=2)
            self.assertFalse(self.db.exists())
            native_tools.get_movie_details(603, cache=True)
            self.assertEqual(get_local_movie(self.db, 603), self.movie)
            native_tools.get_seed_recommendations(603, page=3)
            client.get_seed_recommendations.assert_called_once_with(603, page=3)
            self.assertEqual(client.close.call_count, 3)

    def test_keyword_tools_dispatch_and_cache_known_empty_snapshots(self):
        with patch.object(native_tools, "TMDBClient") as factory:
            client = factory.return_value
            client.search_keywords.return_value = KeywordPage([Keyword(2383, "feminism")])
            result = native_tools.execute_tool("search_keywords", {"query": "feminism", "page": 2})
            self.assertEqual(result["keywords"], [{"id": 2383, "name": "feminism"}])
            client.search_keywords.assert_called_once_with("feminism", page=2)
            self.assertFalse(self.db.exists())
            client.get_movie_keywords.return_value = MovieKeywords(603, [], "empty-time")
            native_tools.execute_tool("get_movie_keywords", {"tmdb_id": 603})
            self.assertFalse(self.db.exists())
            client.get_movie_details.return_value = self.movie
            native_tools.execute_tool("get_movie_keywords", {"tmdb_id": 603, "cache": True})
            self.assertEqual(get_local_movie(self.db, 603).keyword_ids, [])
            client.get_movie_details.assert_called_once_with(603)
            native_tools.execute_tool("get_movie_keywords", {"tmdb_id": 603, "cache": True})
            self.assertEqual(client.get_movie_details.call_count, 1)
            self.assertEqual(client.close.call_count, 4)

    def test_keyword_tool_arguments_are_validated_before_data_access(self):
        cases = [("search_keywords", {}), ("search_keywords", {"query": " "}),
                 ("search_keywords", {"query": "feminism", "page": True}),
                 ("search_keywords", {"query": "feminism", "cache": True}),
                 ("get_movie_keywords", {"tmdb_id": True}),
                 ("get_movie_keywords", {"tmdb_id": 0}),
                 ("get_movie_keywords", {"tmdb_id": 603, "cache": "yes"})]
        with patch.object(native_tools, "TMDBClient") as factory:
            for name, args in cases:
                with self.subTest(name=name, args=args), self.assertRaises(ValidationError):
                    native_tools.execute_tool(name, args)
            factory.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_keyword_failure_closes_client_without_writing_cache(self):
        with patch.object(native_tools, "TMDBClient") as factory:
            factory.return_value.get_movie_keywords.side_effect = TMDBError("Malformed keyword response")
            with self.assertRaises(TMDBError):
                native_tools.execute_tool("get_movie_keywords", {"tmdb_id": 603, "cache": True})
            factory.return_value.close.assert_called_once()
        self.assertFalse(self.db.exists())

    def test_keyword_cache_write_failure_closes_client_and_preserves_existing_tags(self):
        upsert_movies(self.db, [Movie(603, "Cached", adult=False, keyword_ids=[2383])])
        with patch.object(native_tools, "TMDBClient") as factory, patch.object(
            native_tools, "replace_movie_keywords", side_effect=sqlite3.OperationalError("database is locked")
        ):
            factory.return_value.get_movie_keywords.return_value = MovieKeywords(603, [], "time")
            with self.assertRaises(sqlite3.OperationalError):
                native_tools.execute_tool("get_movie_keywords", {"tmdb_id": 603, "cache": True})
            factory.return_value.close.assert_called_once()
            factory.return_value.get_movie_details.assert_not_called()
        self.assertEqual(get_local_movie(self.db, 603).keyword_ids, [2383])

    def test_genre_listing_uses_supported_catalog_without_credentials_or_services(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(
            native_tools, "TMDBClient", side_effect=AssertionError("Genre listing must work offline")
        ):
            genres = native_tools.list_movie_genres()
        self.assertEqual(genres, {str(key): value for key, value in SUPPORTED_MOVIE_GENRES.items()})
        self.assertFalse(self.db.exists())

    def test_genre_schemas_advertise_and_accept_supported_selections(self):
        for name in ("discover_movies", "query_local_movies", "filter_movies"):
            schema = self.schemas[name]
            validator = Draft202012Validator(schema)
            base = {"movies": []} if name == "filter_movies" else {}
            validator.validate(base)
            for field in ("include_genre_ids", "exclude_genre_ids"):
                selection = schema["properties"][field]
                self.assertEqual(set(selection["items"]["enum"]), set(SUPPORTED_MOVIE_GENRES))
                self.assertTrue(selection["uniqueItems"])
                for genre_id, genre_name in SUPPORTED_MOVIE_GENRES.items():
                    self.assertIn(f"{genre_id}={genre_name}", selection["description"])
                for ids in (None, [], [27, 80], list(SUPPORTED_MOVIE_GENRES)):
                    with self.subTest(tool=name, field=field, ids=ids):
                        validator.validate({**base, field: ids})
                        MovieFilters(**{field: ids})

    def test_genre_schemas_reject_unsupported_duplicate_or_mistyped_selections(self):
        for name in ("discover_movies", "query_local_movies", "filter_movies"):
            validator = Draft202012Validator(self.schemas[name])
            base = {"movies": []} if name == "filter_movies" else {}
            for field in ("include_genre_ids", "exclude_genre_ids"):
                for ids in ([999999], [27, 27], ["horror"], [True]):
                    with self.subTest(tool=name, field=field, ids=ids):
                        with self.assertRaises(ValidationError):
                            validator.validate({**base, field: ids})

    def test_filter_schema_preserves_unrecognized_retrieved_genre_metadata(self):
        movie = {**asdict(self.movie), "genre_ids": [35, 999999]}
        arguments = {"movies": [movie], "include_genre_ids": [35]}
        Draft202012Validator(self.schemas["filter_movies"]).validate(arguments)
        self.assertEqual(native_tools.filter_movies(**arguments)["eligible_movies"], [movie])

    def test_local_tools_need_no_tmdb_client_or_credentials(self):
        upsert_movies(self.db, [self.movie])
        with patch.object(native_tools, "TMDBClient") as factory:
            result = native_tools.execute_tool("query_local_movies", {
                "max_runtime_minutes": 100, "title": "exam",
            })
            self.assertEqual(result["movies"][0]["tmdb_id"], 603)
            self.assertEqual(result["source"], "local")
            self.assertEqual(native_tools.execute_tool("get_movie_details", {
                "tmdb_id": 603, "source": "local",
            }), asdict(self.movie))
            self.assertIsNone(native_tools.execute_tool("get_movie_details", {
                "tmdb_id": 999, "source": "local",
            }))
            factory.assert_not_called()

    def test_filter_accepts_previous_tool_records_without_mutating_them(self):
        movies = [asdict(self.movie), asdict(self.movie)]
        original = json.dumps(movies)
        result = native_tools.filter_movies(movies, max_runtime_minutes=100)
        self.assertEqual(result["eligible_movies"], [asdict(self.movie)])
        self.assertEqual(result["rejected_movies"][0]["reasons"], ["duplicate_id"])
        self.assertEqual(json.dumps(movies), original)
        result = native_tools.filter_movies(movies[:1], exclude_ids=[603])
        self.assertEqual(result["rejected_movies"][0]["reasons"], ["excluded_id"])
        with self.assertRaisesRegex(ValueError, "Only movies"):
            native_tools.filter_movies([{**movies[0], "media_type": "tv"}])

    def test_invalid_filters_fail_before_remote_requests(self):
        with patch.object(native_tools, "TMDBClient") as factory:
            with self.assertRaises(ValueError):
                native_tools.discover_movies(max_runtime_minutes=0)
            with self.assertRaises(TypeError):
                native_tools.discover_movies(unknown_filter=True)
            factory.assert_not_called()
        with self.assertRaises(ValueError):
            native_tools.get_movie_details(603, source="other")
        with self.assertRaises(ValueError):
            native_tools.get_movie_details(603, source="local", cache=True)

    def test_invalid_genres_fail_before_native_handlers_access_data(self):
        with patch.object(native_tools, "TMDBClient") as factory, patch.object(
            native_tools, "_query_local_movies"
        ) as local_query, patch.object(native_tools, "_filter_movies") as filtering:
            for handler in (native_tools.discover_movies, native_tools.query_local_movies,
                            native_tools.filter_movies):
                for field in ("include_genre_ids", "exclude_genre_ids"):
                    for ids in ([999999], [27, 27]):
                        arguments = {field: ids}
                        if handler is native_tools.filter_movies:
                            arguments["movies"] = []
                        with self.subTest(handler=handler.__name__, field=field, ids=ids):
                            with self.assertRaisesRegex(ValueError, field):
                                handler(**arguments)
            factory.assert_not_called()
            local_query.assert_not_called()
            filtering.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_executor_rejects_bad_model_arguments_before_handlers_run(self):
        examples = [
            ("search_movies", {}),
            ("search_movies", {"title": "Example", "year": True}),
            ("discover_movies", {"max_runtime_minutes": 0}),
            ("discover_movies", {"filters": {}}),
            ("discover_movies", {"original_language": "English"}),
            ("get_movie_details", {"tmdb_id": 603, "source": "other"}),
            ("get_seed_recommendations", {"tmdb_id": 603, "page": 501}),
            ("filter_movies", {"movies": [{"title": "Missing ID"}]}),
            ("discover_movies", {"include_genre_ids": [999999]}),
            ("discover_movies", {"exclude_genre_ids": [27, 27]}),
            ("discover_movies", {"release_date_from": "2026-02-30"}),
            ("search_movies", {"title": "Example", "cache": "yes"}),
            ("query_local_movies", {"page": 0}),
            ("list_movie_genres", {"unexpected": True}),
            ("list_movie_genres", None),
            ("list_movie_genres", []),
        ]
        handlers = {name: Mock() for name in native_tools.AVAILABLE_TOOLS}
        with patch.dict(native_tools.AVAILABLE_TOOLS, handlers):
            for name, arguments in examples:
                with self.subTest(name=name, arguments=arguments), self.assertRaises(ValidationError):
                    native_tools.execute_tool(name, arguments)
            for handler in handlers.values():
                handler.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_executor_rejects_unregistered_tool_names(self):
        handlers = {name: Mock() for name in native_tools.AVAILABLE_TOOLS}
        with patch.dict(native_tools.AVAILABLE_TOOLS, handlers):
            for name in ("delete_database", None, []):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unknown tool"):
                    native_tools.execute_tool(name, {})
            for handler in handlers.values():
                handler.assert_not_called()

    def test_filter_rejects_invalid_runtime_at_both_input_interfaces(self):
        for runtime in (float("nan"), float("inf"), True, "90", 90.5, 0, -1):
            movie = {"tmdb_id": 1, "title": "Example", "adult": False,
                     "runtime_minutes": runtime}
            with self.subTest(runtime=runtime):
                with self.assertRaises((ValidationError, ValueError)):
                    native_tools.execute_tool("filter_movies", {"movies": [movie]})
                with self.assertRaisesRegex(ValueError, "runtime_minutes"):
                    native_tools.filter_movies([movie])

    def test_executor_rejects_reversed_date_bounds_before_data_access(self):
        with patch.object(native_tools, "_remote") as remote, patch.object(
            native_tools, "_query_local_movies"
        ) as local_query, patch.object(native_tools, "_filter_movies") as filtering:
            for name in ("discover_movies", "query_local_movies", "filter_movies"):
                arguments = {"release_date_from": "2026-12-31", "release_date_to": "2026-01-01"}
                if name == "filter_movies":
                    arguments["movies"] = []
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "must not follow"):
                    native_tools.execute_tool(name, arguments)
            remote.assert_not_called()
            local_query.assert_not_called()
            filtering.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_executor_errors_expose_parameter_value_and_allowed_choices(self):
        with self.assertRaises(ValidationError) as caught:
            native_tools.execute_tool("discover_movies", {"include_genre_ids": [999999]})
        error = caught.exception
        self.assertEqual(list(error.absolute_path), ["include_genre_ids", 0])
        self.assertEqual(error.instance, 999999)
        self.assertEqual(error.validator, "enum")
        self.assertEqual(set(error.validator_value), set(SUPPORTED_MOVIE_GENRES))

    def test_executor_preserves_arguments_and_existing_result_format(self):
        arguments = {"title": "Example"}
        expected = asdict(self.page)
        handler = Mock(return_value=expected)
        with patch.dict(native_tools.AVAILABLE_TOOLS, {"search_movies": handler}):
            self.assertIs(native_tools.execute_tool("search_movies", arguments), expected)
        handler.assert_called_once_with(title="Example")
        self.assertEqual(arguments, {"title": "Example"})

    def test_executor_keeps_genre_listing_offline(self):
        with patch.dict("os.environ", {}, clear=True), patch.object(native_tools, "TMDBClient") as factory:
            result = native_tools.execute_tool("list_movie_genres", {})
            factory.assert_not_called()
        self.assertEqual(result, {str(key): value for key, value in SUPPORTED_MOVIE_GENRES.items()})
        self.assertFalse(self.db.exists())

    def test_service_errors_propagate_to_harness_and_close_session(self):
        with patch.object(native_tools, "TMDBClient") as factory:
            client = factory.return_value
            client.get_movie_details.side_effect = TMDBError("TMDB authentication failed", 401)
            with self.assertRaises(TMDBError) as caught:
                native_tools.execute_tool("get_movie_details", {"tmdb_id": 603})
            self.assertEqual(caught.exception.status_code, 401)
            client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
