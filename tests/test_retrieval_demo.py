"""Ollama-to-tool handoffs using model/API doubles and a real temporary cache."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from ollama import ChatResponse

from agent_tools import native_tools, run_recommendation_agent as demo
from media_data_sources.local_movie_store import get_local_movie
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from media_data_sources.tmdb_api_client import TMDBError
from models import Movie, MovieFilters, MoviePage


def tool_response(name, arguments):
    return ChatResponse.model_validate({
        "model": "qwen3:8b", "done": True,
        "message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": name, "arguments": arguments}},
        ]},
    })


class RetrievalDemoTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "media.sqlite3"
        patcher = patch.object(native_tools, "DEFAULT_DB_PATH", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.movies = [Movie(tmdb_id=i, title=f"Movie {i}", adult=False, genre_ids=[80])
                       for i in (91, 5, 72, 4, 88, 2, 50, 8, 61, 3, 99, 1)]
        self.page = MoviePage(self.movies, source="tmdb", applied_filters=MovieFilters(include_genre_ids=[80]))

    def test_discovery_caches_entire_page_and_returns_first_ten_in_fetched_order(self):
        response = tool_response("discover_movies", {"include_genre_ids": [80], "cache": False, "page": 4})
        original = response.model_dump()
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.return_value = response
            api.return_value.discover_movies.return_value = self.page
            result = demo.run_retrieval_demo("Recommend crime movies", model="test-model")
            api.return_value.discover_movies.assert_called_once_with(MovieFilters(include_genre_ids=[80]), page=1)
            api.return_value.close.assert_called_once()
            model.return_value.chat.assert_called_once()
            self.assertEqual(model.return_value.chat.call_args.kwargs["model"], "test-model")
        self.assertEqual(result["movies"], [asdict(movie) for movie in self.movies[:10]])
        self.assertTrue(result["cached"])
        self.assertEqual(get_local_movie(self.db, 99), self.movies[10])
        self.assertEqual(response.model_dump(), original)

    def test_genre_lookup_result_is_sent_back_before_discovery(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.side_effect = [
                tool_response("list_movie_genres", {}),
                tool_response("discover_movies", {"include_genre_ids": [80]}),
            ]
            api.return_value.discover_movies.return_value = self.page
            demo.run_retrieval_demo("Recommend crime movies")
            sent = model.return_value.chat.call_args.kwargs
            genres = next(message for message in sent["messages"]
                          if isinstance(message, dict) and message.get("role") == "tool")
            self.assertEqual(json.loads(genres["content"])["80"], "Crime")
            self.assertEqual({tool["function"]["name"] for tool in sent["tools"]},
                             {"list_movie_genres", "discover_movies"})
            self.assertEqual(api.call_count, 1)

    def test_invalid_genre_can_be_corrected_without_an_extra_api_request(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.side_effect = [
                tool_response("discover_movies", {"include_genre_ids": [999999]}),
                tool_response("discover_movies", {"include_genre_ids": [80]}),
            ]
            api.return_value.discover_movies.return_value = self.page
            demo.run_retrieval_demo("Recommend crime movies")
            sent = model.return_value.chat.call_args.kwargs["messages"]
            feedback = next(message for message in sent if isinstance(message, dict)
                            and message.get("role") == "tool")
            error = json.loads(feedback["content"])["error"]
            self.assertEqual(error["parameter_path"], ["include_genre_ids", 0])
            self.assertIn(80, error["allowed_values"])
            self.assertEqual(api.call_count, 1)

    def test_repeated_invalid_calls_stop_after_three_model_turns(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.return_value = tool_response("discover_movies", {"include_genre_ids": [999999]})
            with self.assertRaisesRegex(RuntimeError, "after 3 model turns"):
                demo.run_retrieval_demo("Recommend crime movies")
            self.assertEqual(model.return_value.chat.call_count, 3)
            api.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_screenshot_contradiction_is_corrected_before_the_first_api_request(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.side_effect = [
                tool_response("discover_movies", {
                    "include_genre_ids": [80], "exclude_genre_ids": list(SUPPORTED_MOVIE_GENRES),
                    "genre_match": "all",
                }),
                tool_response("discover_movies", {"include_genre_ids": [80]}),
            ]
            api.return_value.discover_movies.return_value = self.page
            result = demo.run_retrieval_demo("Recommend some crime movies to me")
            feedback = next(message for message in model.return_value.chat.call_args.kwargs["messages"]
                            if isinstance(message, dict) and message.get("role") == "tool")
            self.assertIn("Contradictory genre filters", json.loads(feedback["content"])["error"]["message"])
            self.assertEqual(api.call_count, 1)
            api.return_value.discover_movies.assert_called_once_with(MovieFilters(include_genre_ids=[80]), page=1)
            self.assertEqual(result["movies"], [asdict(movie) for movie in self.movies[:10]])

    def test_repeated_contradictions_never_reach_tmdb_or_sqlite(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.return_value = tool_response("discover_movies", {
                "include_genre_ids": [80], "exclude_genre_ids": [80],
            })
            with self.assertRaisesRegex(RuntimeError, "Contradictory genre filters"):
                demo.run_retrieval_demo("Recommend crime movies")
            self.assertEqual(model.return_value.chat.call_count, 3)
            api.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_other_registered_tools_are_not_executed(self):
        with patch.object(demo, "Client") as model, patch.object(demo, "execute_tool") as execute:
            model.return_value.chat.return_value = tool_response("get_movie_details", {"tmdb_id": 603})
            with self.assertRaisesRegex(RuntimeError, "not available"):
                demo.run_retrieval_demo("Recommend crime movies")
            execute.assert_not_called()

    def test_model_text_without_discovery_never_becomes_recommendations(self):
        with patch.object(demo, "Client") as model, patch.object(demo, "execute_tool") as execute:
            model.return_value.chat.return_value = ChatResponse.model_validate({
                "model": "qwen3:8b", "done": True,
                "message": {"role": "assistant", "content": "Invented movie recommendations"},
            })
            with self.assertRaisesRegex(RuntimeError, "Ollama returned no tool calls"):
                demo.run_retrieval_demo("Recommend crime TV shows")
            execute.assert_not_called()

    def test_no_tool_reply_preserves_the_previous_argument_error(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.side_effect = [
                tool_response("discover_movies", {
                    "include_genre_ids": [80], "exclude_genre_ids": [80],
                }),
                ChatResponse.model_validate({
                    "message": {"role": "assistant", "content": "Unable to continue"},
                }),
            ]
            with self.assertRaisesRegex(RuntimeError, "Contradictory genre filters"):
                demo.run_retrieval_demo("Recommend crime movies")
            api.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_missing_tmdb_key_is_reported_directly_without_model_correction(self):
        with patch.object(demo, "Client") as model, \
                patch("media_data_sources.tmdb_api_client.load_dotenv"), \
                patch.dict(os.environ, {"TMDB_API_KEY": ""}), \
                patch("media_data_sources.tmdb_api_client.requests.Session") as session:
            model.return_value.chat.return_value = tool_response("discover_movies", {"include_genre_ids": [80]})
            output = io.StringIO()
            with redirect_stdout(output):
                status = demo.main(["Recommend some crime movies to me"])
            error = json.loads(output.getvalue())["error"]
            self.assertEqual(status, 1)
            self.assertEqual(error["type"], "TMDBError")
            self.assertIn("Set TMDB_API_KEY", error["message"])
            model.return_value.chat.assert_called_once()
            session.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_empty_results_are_returned_without_padding_or_another_search(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.return_value = tool_response("discover_movies", {})
            api.return_value.discover_movies.return_value = MoviePage([], "tmdb", MovieFilters())
            self.assertEqual(demo.run_retrieval_demo("Recommend movies")["movies"], [])
            model.return_value.chat.assert_called_once()

    def test_api_service_failure_is_not_retried_as_a_model_argument_error(self):
        with patch.object(demo, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.return_value = tool_response("discover_movies", {})
            api.return_value.discover_movies.side_effect = TMDBError("TMDB unavailable", 503)
            with self.assertRaises(TMDBError):
                demo.run_retrieval_demo("Recommend movies")
            model.return_value.chat.assert_called_once()
        self.assertFalse(self.db.exists())

    def test_empty_request_fails_before_contacting_ollama(self):
        with patch.object(demo, "Client") as model:
            with self.assertRaisesRegex(ValueError, "nonempty"):
                demo.run_retrieval_demo("   ")
            model.assert_not_called()

    def test_cli_reports_success_and_connection_errors_as_json(self):
        for result, error, expected_status in (({"movies": []}, None, 0), (None, ConnectionError("Ollama is not running"), 1)):
            with self.subTest(error=error), patch.object(demo, "run_retrieval_demo", return_value=result, side_effect=error) as run:
                output = io.StringIO()
                with redirect_stdout(output):
                    status = demo.main(["Recommend crime movies", "--model", "test-model"])
                self.assertEqual(status, expected_status)
                self.assertEqual(json.loads(output.getvalue())["ok"], error is None)
                run.assert_called_once_with("Recommend crime movies", "test-model")


if __name__ == "__main__":
    unittest.main()
