"""CLI handoffs, catalog examples, and launcher wiring without a running LLM."""

import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import yaml

from agent_tools.media import build_parser, main
from agent_tools.native_tools import execute_tool
from media_data_sources.local_movie_store import get_local_movie, upsert_movies
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from media_data_sources.tmdb_api_client import TMDBError
from models import Keyword, KeywordPage, Movie, MovieFilters, MovieKeywords, MoviePage

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MediaCLITests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = self.root / "media.sqlite3"
        self.movie = Movie(tmdb_id=603, title="Example", adult=False, runtime_minutes=95)

    def invoke(self, args, stdin=""):
        output = io.StringIO()
        with redirect_stdout(output), patch("sys.stdin", io.StringIO(stdin)):
            status = main(args)
        return status, json.loads(output.getvalue())

    def test_invalid_runtime_input_returns_an_input_error(self):
        for runtime in (float("nan"), float("inf"), True, "90", 90.5, 0, -1):
            with self.subTest(runtime=runtime):
                movie = {"tmdb_id": 1, "title": "Example", "adult": False,
                         "runtime_minutes": runtime}
                status, result = self.invoke(["filter", "--input", "-"], json.dumps(movie))
                self.assertEqual(status, 2)
                self.assertFalse(result["ok"])
                self.assertIn("runtime_minutes", result["error"]["message"])

    def test_remote_search_caches_only_when_requested(self):
        page = MoviePage([self.movie], source="tmdb", applied_filters=MovieFilters())
        with patch("agent_tools.media.TMDBClient") as constructor:
            client = constructor.return_value
            client.search_movies.return_value = page
            args = ["search", "--title", "Example", "--year", "2020", "--db", str(self.db)]
            status, result = self.invoke(args)
            self.assertEqual(status, 0)
            self.assertTrue(result["ok"])
            self.assertFalse(self.db.exists())
            status, result = self.invoke([*args, "--cache"])
            self.assertEqual(status, 0)
            self.assertEqual(get_local_movie(self.db, 603), self.movie)
            client.search_movies.assert_called_with("Example", year=2020, page=1)
            self.assertEqual(client.close.call_count, 2)

    def test_other_remote_subcommands_delegate_to_existing_client(self):
        page = MoviePage([self.movie], source="tmdb", applied_filters=MovieFilters())
        with patch("agent_tools.media.TMDBClient") as constructor:
            client = constructor.return_value
            client.discover_movies.return_value = page
            client.get_movie_details.return_value = self.movie
            client.get_seed_recommendations.return_value = page
            status, _ = self.invoke(["discover", "--filters", '{"include_genre_ids":[35]}'])
            self.assertEqual(status, 0)
            client.discover_movies.assert_called_once_with(MovieFilters(include_genre_ids=[35]), page=1)
            status, details = self.invoke(["details", "--tmdb-id", "603"])
            self.assertEqual(status, 0)
            self.assertEqual(details["data"]["runtime_minutes"], 95)
            status, _ = self.invoke(["seed", "--tmdb-id", "603", "--page", "2"])
            self.assertEqual(status, 0)
            client.get_seed_recommendations.assert_called_once_with(603, page=2)
            self.assertEqual(client.close.call_count, 3)

    def test_genres_lists_supported_catalog_without_credentials_or_storage(self):
        with patch.dict("os.environ", {}, clear=True), patch(
            "agent_tools.media.TMDBClient", side_effect=AssertionError("Genres must work offline")
        ), patch("sqlite3.connect", side_effect=AssertionError("Genres must not open SQLite")):
            status, result = self.invoke(["genres"])
        self.assertEqual(status, 0)
        self.assertEqual(result, {"ok": True, "data": {
            str(genre_id): name for genre_id, name in SUPPORTED_MOVIE_GENRES.items()
        }})

    def test_keyword_commands_delegate_and_cache_only_when_requested(self):
        with patch("agent_tools.media.TMDBClient") as constructor:
            client = constructor.return_value
            client.search_keywords.return_value = KeywordPage([Keyword(2383, "feminism")])
            status, result = self.invoke(["keyword-search", "--query", "feminism", "--page", "2"])
            self.assertEqual(status, 0)
            self.assertEqual(result["data"]["keywords"], [{"id": 2383, "name": "feminism"}])
            client.search_keywords.assert_called_once_with("feminism", page=2)
            client.get_movie_keywords.return_value = MovieKeywords(603, [], "time")
            args = ["keywords", "--tmdb-id", "603", "--db", str(self.db)]
            status, _ = self.invoke(args)
            self.assertEqual(status, 0)
            self.assertFalse(self.db.exists())
            client.get_movie_details.return_value = self.movie
            status, result = self.invoke([*args, "--cache"])
            self.assertEqual(status, 0)
            self.assertEqual(result["data"]["keywords"], [])
            self.assertEqual(get_local_movie(self.db, 603).keyword_ids, [])
            client.get_movie_details.assert_called_once_with(603)
            self.assertEqual(client.close.call_count, 3)

    def test_keyword_service_failures_are_json_errors_and_close_client(self):
        with patch("agent_tools.media.TMDBClient") as constructor:
            constructor.return_value.get_movie_keywords.side_effect = TMDBError("Malformed keyword response")
            status, result = self.invoke(["keywords", "--tmdb-id", "603", "--cache", "--db", str(self.db)])
            self.assertEqual(status, 1)
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"]["type"], "TMDBError")
            constructor.return_value.close.assert_called_once()
            self.assertFalse(self.db.exists())

    def test_local_commands_do_not_construct_tmdb_client(self):
        upsert_movies(self.db, [self.movie])
        with patch("agent_tools.media.TMDBClient") as constructor:
            status, result = self.invoke([
                "local", "--db", str(self.db), "--filters", '{"max_runtime_minutes":100}',
            ])
            self.assertEqual(status, 0)
            self.assertEqual(result["data"]["movies"][0]["tmdb_id"], 603)
            status, details = self.invoke([
                "details", "--source", "local", "--tmdb-id", "999", "--db", str(self.db),
            ])
            self.assertEqual(status, 0)
            self.assertIsNone(details["data"])
            constructor.assert_not_called()

    def test_filter_accepts_saved_command_output(self):
        page = MoviePage(
            [self.movie, replace(self.movie, tmdb_id=2, runtime_minutes=None),
             self.movie, replace(self.movie, tmdb_id=3)],
            source="tmdb", applied_filters=MovieFilters(),
        )
        path = self.root / "candidates.json"
        path.write_text(json.dumps({"ok": True, "data": asdict(page)}))
        status, result = self.invoke([
            "filter", "--input", str(path), "--filters", '{"max_runtime_minutes":100}',
            "--exclude-ids", "3",
        ])
        self.assertEqual(status, 0)
        self.assertEqual([m["tmdb_id"] for m in result["data"]["eligible_movies"]], [603])
        self.assertEqual([r["reasons"] for r in result["data"]["rejected_movies"]], [
            ["missing_runtime"], ["duplicate_id"], ["excluded_id"],
        ])

    def test_filter_accepts_stdin_movie_arrays_and_single_details(self):
        for payload in ([asdict(self.movie)], asdict(self.movie),
                        {"ok": True, "data": asdict(self.movie)}):
            with self.subTest(payload=payload):
                status, result = self.invoke(["filter", "--input", "-"], json.dumps(payload))
                self.assertEqual(status, 0)
                self.assertEqual(result["data"]["eligible_movies"][0]["tmdb_id"], 603)

    def test_cli_and_native_filtering_agree_on_multiple_genres(self):
        movies = [asdict(movie) for movie in (
            replace(self.movie, genre_ids=[27]),
            replace(self.movie, tmdb_id=2, genre_ids=[80]),
            replace(self.movie, tmdb_id=3, genre_ids=[27, 80]),
            replace(self.movie, tmdb_id=4, genre_ids=[35]),
        )]
        for mode, excluded, expected in (
            ("any", [], [603, 2, 3]),
            ("all", [], [3]),
            ("any", [80], [603]),
        ):
            with self.subTest(mode=mode, excluded=excluded):
                filters = {
                    "include_genre_ids": [27, 80], "genre_match": mode,
                    "exclude_genre_ids": excluded,
                }
                native = execute_tool("filter_movies", {"movies": movies, **filters})
                status, result = self.invoke([
                    "filter", "--input", "-", "--filters", json.dumps(filters),
                ], json.dumps(movies))
                self.assertEqual(status, 0)
                self.assertEqual(result["data"], native)
                self.assertEqual([movie["tmdb_id"] for movie in native["eligible_movies"]], expected)

    def test_keyword_filters_agree_across_cli_local_native_and_saved_results(self):
        movies = [
            replace(self.movie, genre_ids=[27, 80], keyword_ids=[2383]),
            replace(self.movie, tmdb_id=2, genre_ids=[27], keyword_ids=[11001]),
            replace(self.movie, tmdb_id=3, genre_ids=[80], keyword_ids=[2383, 11001]),
            replace(self.movie, tmdb_id=4, genre_ids=[27, 80], keyword_ids=None),
            replace(self.movie, tmdb_id=5, genre_ids=[27, 80], keyword_ids=[]),
        ]
        upsert_movies(self.db, movies)
        status, saved_page = self.invoke(["local", "--db", str(self.db)])
        self.assertEqual(status, 0)
        cases = [
            ({"include_genre_ids": [27, 80], "genre_match": "all",
              "include_keyword_ids": [2383, 11001], "keyword_match": "any"}, [603]),
            ({"include_genre_ids": [27, 80], "genre_match": "any",
              "include_keyword_ids": [2383, 11001], "keyword_match": "all"}, [3]),
            ({"include_genre_ids": [27], "exclude_keyword_ids": [2383]}, [2, 5]),
        ]
        with patch("agent_tools.native_tools.DEFAULT_DB_PATH", self.db), \
                patch("agent_tools.native_tools.TMDBClient") as native_api, \
                patch("agent_tools.media.TMDBClient") as cli_api:
            for filters, expected in cases:
                with self.subTest(filters=filters):
                    encoded = json.dumps(filters)
                    status, local = self.invoke(["local", "--db", str(self.db), "--filters", encoded])
                    self.assertEqual(status, 0)
                    self.assertEqual(local["data"], execute_tool("query_local_movies", filters))
                    self.assertEqual([movie["tmdb_id"] for movie in local["data"]["movies"]], expected)
                    status, filtered = self.invoke(["filter", "--input", "-", "--filters", encoded],
                                                   json.dumps(saved_page))
                    self.assertEqual(status, 0)
                    self.assertEqual(filtered["data"], execute_tool("filter_movies", {
                        "movies": saved_page["data"]["movies"], **filters,
                    }))
                    self.assertEqual([movie["tmdb_id"] for movie in filtered["data"]["eligible_movies"]], expected)
            native_api.assert_not_called()
            cli_api.assert_not_called()

    def test_bad_arguments_and_failed_inputs_return_json_errors(self):
        calls = [
            (["search"], ""),
            (["unknown-command"], ""),
            (["discover", "--filters", "[]"], ""),
            (["discover", "--filters", '{"min_vote_average":11}'], ""),
            (["discover", "--filters", '{"unknown":true}'], ""),
            (["discover", "--filters", '{"include_genre_ids":[80],"exclude_genre_ids":[80]}'], ""),
            (["filter", "--input", "-"], '{"ok":false,"error":{}}'),
            (["filter", "--input", "-"], "not json"),
            (["details", "--tmdb-id", "603", "--source", "local", "--cache"], ""),
        ]
        with patch("agent_tools.media.TMDBClient") as constructor:
            for args, payload in calls:
                with self.subTest(args=args):
                    status, result = self.invoke(args, payload)
                    self.assertEqual(status, 2)
                    self.assertFalse(result["ok"])
                    self.assertIn("message", result["error"])
            constructor.assert_not_called()

    def test_invalid_genres_fail_before_remote_or_local_retrieval(self):
        with patch("agent_tools.media.TMDBClient") as constructor, patch(
            "agent_tools.media.query_local_movies"
        ) as local_query, patch("agent_tools.media._read_movies") as read_movies:
            for command in ("discover", "local", "filter"):
                for field in ("include_genre_ids", "exclude_genre_ids"):
                    for ids in ([999999], [27, 27]):
                        with self.subTest(command=command, field=field, ids=ids):
                            args = [command, "--filters", json.dumps({field: ids})]
                            args += ["--input", "-"] if command == "filter" else ["--db", str(self.db)]
                            status, result = self.invoke(args)
                            self.assertEqual(status, 2)
                            self.assertFalse(result["ok"])
                            self.assertIn(field, result["error"]["message"])
            constructor.assert_not_called()
            local_query.assert_not_called()
            read_movies.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_service_error_is_json_and_session_is_closed(self):
        with patch("agent_tools.media.TMDBClient") as constructor:
            client = constructor.return_value
            client.get_movie_details.side_effect = TMDBError("TMDB authentication failed", 401)
            status, result = self.invoke(["details", "--tmdb-id", "603"])
            self.assertEqual(status, 1)
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"]["status_code"], 401)
            client.close.assert_called_once()

    def test_catalog_examples_and_flags_match_cli(self):
        catalog = yaml.safe_load((PROJECT_ROOT / "agent" / "tools.yaml").read_text())
        parser = build_parser()
        commands = next(action for action in parser._actions if action.dest == "command").choices
        self.assertEqual(set(commands), {tool["name"] for tool in catalog["tools"]})
        for tool in catalog["tools"]:
            with self.subTest(tool=tool["name"]):
                words = shlex.split(tool["example"])
                self.assertEqual(words[:3], ["python", "-m", "agent_tools.media"])
                args = parser.parse_args(words[3:])
                self.assertEqual(args.command, tool["name"])
                for flag in tool["arguments"]:
                    self.assertIn(flag, commands[tool["name"]]._option_string_actions)

    def test_module_is_executable_with_no_tmdb_key_for_local_lookup(self):
        result = subprocess.run([
            sys.executable, "-m", "agent_tools.media", "details", "--source", "local",
            "--tmdb-id", "603", "--db", str(self.db),
        ], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), {"ok": True, "data": None})

    def test_cli_process_lists_genres_and_rejects_unknown_ids_without_credentials(self):
        environment = {**os.environ, "TMDB_API_KEY": "", "PYTHONDONTWRITEBYTECODE": "1"}
        for args, expected_status in (
            (["genres"], 0),
            (["local", "--filters", '{"include_genre_ids":[999999]}', "--db", str(self.db)], 2),
        ):
            with self.subTest(args=args):
                result = subprocess.run([
                    sys.executable, "-B", "-m", "agent_tools.media", *args,
                ], cwd=PROJECT_ROOT, env=environment, capture_output=True, text=True)
                self.assertEqual(result.returncode, expected_status, result.stderr)
                self.assertEqual(result.stderr, "")
                payload = json.loads(result.stdout)
                if expected_status == 0:
                    self.assertEqual(payload, {"ok": True, "data": {
                        str(genre_id): name for genre_id, name in SUPPORTED_MOVIE_GENRES.items()
                    }})
                else:
                    self.assertFalse(payload["ok"])
                    self.assertIn("include_genre_ids", payload["error"]["message"])
                    self.assertIn("999999", payload["error"]["message"])
                    self.assertIn("27=Horror", payload["error"]["message"])
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
