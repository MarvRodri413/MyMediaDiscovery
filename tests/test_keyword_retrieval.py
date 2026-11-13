"""Actual keyword tools/cache/retrieval with only HTTP and Ollama replaced."""

import io
import os
import runpy
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from ollama import ChatResponse

from agent import agent_filters, agent_loop, agent_retrieval
from agent.errors import AgentError
from agent_tools import native_tools
from media_data_sources.local_movie_store import get_local_movie, upsert_movies
from media_data_sources.tmdb_api_client import TMDBError
from models import Movie
from user_profile import preferences


def tool_response(name, arguments):
    return ChatResponse.model_validate({
        "message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": name, "arguments": arguments}},
        ]},
    })


class KeywordRetrievalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "media.sqlite3"
        for patcher in (
            patch.object(native_tools, "DEFAULT_DB_PATH", self.db),
            patch.dict(os.environ, {"TMDB_API_KEY": "test-key"}),
            patch.object(preferences, "DEFAULT_PREFERENCES_PATH", self.db.parent / "preferences.json"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        session_patch = patch("media_data_sources.tmdb_api_client.requests.Session")
        self.session_factory = session_patch.start()
        self.addCleanup(session_patch.stop)
        self.http = self.session_factory.return_value
        self.http.get.side_effect = self.respond
        self.calls = []
        self.pages = {1: [1, 2, 3]}
        self.keywords = {1: [2383], 2: [2383], 3: []}
        self.keyword_failures = {}

    def respond(self, url, *, params, timeout):
        path = url.removeprefix("https://api.themoviedb.org/3/")
        self.calls.append((path, dict(params)))
        status = 200
        if path == "search/keyword":
            payload = {"results": [{"id": 2383, "name": "feminism"}],
                       "page": params["page"], "total_pages": 1, "total_results": 1}
        elif path == "discover/movie":
            ids = self.pages.get(params["page"], [])
            payload = {"results": [self.summary(movie_id) for movie_id in ids],
                       "page": params["page"], "total_pages": len(self.pages)}
        elif path.startswith("movie/"):
            movie_id = int(path.split("/")[1])
            if path.endswith("/keywords"):
                failure = self.keyword_failures.get(movie_id)
                if isinstance(failure, int):
                    status, payload = failure, {}
                elif failure is not None:
                    payload = failure
                else:
                    payload = {"id": movie_id, "keywords": [
                        {"id": keyword_id, "name": "feminism"} for keyword_id in self.keywords[movie_id]
                    ]}
            else:
                payload = {**self.summary(movie_id), "runtime": 100}
        else:
            self.fail(f"Unexpected HTTP path {path}")
        response = Mock(status_code=status)
        response.json.return_value = payload
        return response

    def summary(self, movie_id):
        return {"id": movie_id, "title": f"Movie {movie_id}", "adult": False,
                "genre_ids": [27], "release_date": "2020-01-01"}

    def keyword_calls(self):
        return [path for path, _ in self.calls if path.endswith("/keywords")]

    def run_top_level(self):
        output, errors = io.StringIO(), io.StringIO()
        status = 0
        with patch("sys.argv", ["agent.agent_loop", "movies about feminism"]), \
                patch.object(agent_filters, "get_filters_from_model", return_value={"include_keyword_ids": [2383]}), \
                redirect_stdout(output), redirect_stderr(errors):
            try:
                runpy.run_path(agent_loop.__file__, run_name="__main__")
            except SystemExit as error:
                status = error.code
        return status, output.getvalue(), errors.getvalue()

    def test_agent_resolves_theme_enriches_empty_cache_and_returns_matches(self):
        self.assertFalse(self.db.exists())
        responses = [tool_response("search_keywords", {"query": "feminism"}),
                     tool_response("submit_movie_filters", {"include_genre_ids": [27], "include_keyword_ids": [2383]})]
        with patch.object(agent_filters, "Client") as model, redirect_stdout(io.StringIO()):
            model.return_value.chat.side_effect = responses
            movies = agent_loop.run("horror movies about feminism")
            self.assertEqual(model.return_value.chat.call_count, 2)
            exposed = {tool["function"]["name"] for tool in model.return_value.chat.call_args.kwargs["tools"]}
            self.assertIn("search_keywords", exposed)
            self.assertNotIn("discover_movies", exposed)
        self.assertEqual([movie["tmdb_id"] for movie in movies], [1, 2])
        self.assertTrue(all(movie["keyword_ids"] == [2383] for movie in movies))
        self.assertEqual(get_local_movie(self.db, 3).keyword_ids, [])
        self.assertEqual(self.keyword_calls(), ["movie/1/keywords", "movie/2/keywords", "movie/3/keywords"])
        self.assertEqual([path for path, _ in self.calls].count("discover/movie"), 1)
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_retrieval_enriches_candidates_fetched_after_empty_local_search(self):
        with redirect_stdout(io.StringIO()):
            movies = agent_retrieval.find_movies({"include_keyword_ids": [2383]}, want=2)
        self.assertEqual([movie["tmdb_id"] for movie in movies], [1, 2])
        self.assertEqual(len(self.keyword_calls()), 3)
        self.assertEqual(get_local_movie(self.db, 3).keyword_ids, [])
        self.assertEqual(get_local_movie(self.db, 1).runtime_minutes, 100)

    def test_cached_unknown_tags_are_enriched_before_local_keyword_checks(self):
        upsert_movies(self.db, [Movie(1, "Cached", adult=False, runtime_minutes=100)])
        with redirect_stdout(io.StringIO()):
            movies = agent_retrieval.find_movies({"include_keyword_ids": [2383]}, want=1)
        self.assertEqual([movie["tmdb_id"] for movie in movies], [1])
        self.assertEqual([path for path, _ in self.calls], ["movie/1/keywords"])

    def test_cached_populated_and_empty_tags_are_reused_without_http(self):
        movie = Movie(1, "Populated", adult=False, runtime_minutes=100, keyword_ids=[2383])
        upsert_movies(self.db, [movie, replace(movie, tmdb_id=2, keyword_ids=[])])
        with redirect_stdout(io.StringIO()):
            included = agent_retrieval.find_movies({"include_keyword_ids": [2383]}, want=1)
            excluded = agent_retrieval.find_movies({"exclude_keyword_ids": [2383]}, want=1)
        self.assertEqual([movie["tmdb_id"] for movie in included], [1])
        self.assertEqual([movie["tmdb_id"] for movie in excluded], [2])
        self.session_factory.assert_not_called()

    def test_full_agent_uses_ready_cache_without_validation_fetch_or_write(self):
        upsert_movies(self.db, [Movie(movie_id, f"Cached {movie_id}", adult=False,
                                     genre_ids=[27], runtime_minutes=100) for movie_id in range(1, 11)])
        with patch.object(agent_filters, "Client") as model, \
                patch.object(native_tools, "upsert_movies") as save, redirect_stdout(io.StringIO()):
            model.return_value.chat.return_value = tool_response("submit_movie_filters", {"include_genre_ids": [27]})
            result = agent_loop.run("horror movies")
        self.assertEqual([movie["tmdb_id"] for movie in result], [1, 2, 3, 4, 5])
        self.session_factory.assert_not_called()
        save.assert_not_called()

    def test_keyword_failures_return_only_verified_partial_matches(self):
        self.keyword_failures[2] = 503
        with redirect_stdout(io.StringIO()) as output:
            movies = agent_retrieval.find_movies({"include_keyword_ids": [2383]})
        self.assertEqual([movie["tmdb_id"] for movie in movies], [1])
        self.assertEqual(get_local_movie(self.db, 1).keyword_ids, [2383])
        self.assertIsNone(get_local_movie(self.db, 2).keyword_ids)
        self.assertIn("Warning:", output.getvalue())
        self.assertNotIn("test-key", output.getvalue())
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_malformed_keyword_response_is_not_cached_or_treated_as_a_match(self):
        self.keyword_failures[1] = {"id": 1, "keywords": [{"id": True, "name": "private-response"}]}
        with redirect_stdout(io.StringIO()) as output, self.assertRaises(AgentError) as caught:
            agent_retrieval.find_movies({"include_keyword_ids": [2383]})
        self.assertIsInstance(caught.exception.__cause__, TMDBError)
        self.assertIsNone(get_local_movie(self.db, 1).keyword_ids)
        self.assertNotIn("private-response", output.getvalue())
        self.assertNotIn("test-key", output.getvalue())

    def test_known_empty_results_do_not_match_or_get_fetched_again(self):
        self.pages = {1: [1]}
        self.keywords = {1: []}
        with redirect_stdout(io.StringIO()):
            self.assertEqual(agent_retrieval.find_movies({"include_keyword_ids": [2383]}), [])
            self.assertEqual(agent_retrieval.find_movies({"include_keyword_ids": [2383]}), [])
        self.assertEqual(self.keyword_calls(), ["movie/1/keywords"])
        self.assertEqual(get_local_movie(self.db, 1).keyword_ids, [])

    def test_keyword_enrichment_budget_bounds_requests_and_preserves_unknowns(self):
        self.pages = {1: list(range(1, 21))}
        self.keywords = {movie_id: [] for movie_id in range(1, 21)}
        with patch.object(agent_retrieval, "MAX_KEYWORD_REQUESTS", 2), \
                patch.object(agent_retrieval, "ENRICHMENT_BATCH_SIZE", 2), redirect_stdout(io.StringIO()):
            self.assertEqual(agent_retrieval.find_movies({"include_keyword_ids": [2383]}), [])
        self.assertEqual(len(self.keyword_calls()), 2)
        self.assertIsNone(get_local_movie(self.db, 3).keyword_ids)

    def test_repeated_candidate_pages_reuse_tags_and_runtime_details(self):
        self.pages = {1: [1], 2: [1], 3: [1]}
        with redirect_stdout(io.StringIO()):
            movies = agent_retrieval.find_movies({"include_keyword_ids": [2383]}, want=2)
        self.assertEqual([movie["tmdb_id"] for movie in movies], [1])
        paths = [path for path, _ in self.calls]
        self.assertEqual(paths.count("discover/movie"), 3)
        self.assertEqual(paths.count("movie/1"), 1)
        self.assertEqual(paths.count("movie/1/keywords"), 1)

    def test_empty_discovery_returns_no_matches_without_enrichment(self):
        self.pages = {1: []}
        status, output, errors = self.run_top_level()
        self.assertEqual(status, 0)
        self.assertIn("No movies found", output)
        self.assertNotIn("Warning:", output)
        self.assertEqual(errors, "")
        self.assertEqual([path for path, _ in self.calls], ["discover/movie"])

    def test_top_level_keyword_outage_with_unverified_cache_exits_nonzero(self):
        upsert_movies(self.db, [Movie(1, "Unknown keywords", adult=False, runtime_minutes=100)])
        self.keyword_failures[1] = 503
        status, output, errors = self.run_top_level()
        self.assertEqual(status, 1)
        self.assertIn("Error:", output)
        self.assertIn("retry", output)
        self.assertNotIn("No movies found", output)
        self.assertNotIn("Traceback", output + errors)
        self.assertNotIn("test-key", output + errors)
        self.assertIsNone(get_local_movie(self.db, 1).keyword_ids)
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_top_level_final_enrichment_outage_exits_nonzero_without_false_no_match(self):
        self.pages = {1: [1, 2]}
        self.keywords[1] = []
        self.keyword_failures[2] = 503
        with patch.object(agent_retrieval, "ENRICHMENT_BATCH_SIZE", 1):
            status, output, errors = self.run_top_level()
        self.assertEqual(status, 1)
        self.assertIn("Final keyword enrichment", output)
        self.assertIn("retry", output)
        self.assertNotIn("No movies found", output)
        self.assertNotIn("Traceback", output + errors)
        self.assertEqual(get_local_movie(self.db, 1).keyword_ids, [])
        self.assertIsNone(get_local_movie(self.db, 2).keyword_ids)
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_model_keyword_lookup_failure_is_a_service_error_without_argument_retry(self):
        with patch.object(agent_filters, "Client") as model, patch.object(native_tools, "TMDBClient") as api:
            model.return_value.chat.return_value = tool_response("search_keywords", {"query": "feminism"})
            api.return_value.search_keywords.side_effect = TMDBError("Keyword lookup unavailable")
            with self.assertRaises(AgentError):
                agent_filters.get_filters_from_model("movies about feminism")
            model.return_value.chat.assert_called_once()
            api.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
