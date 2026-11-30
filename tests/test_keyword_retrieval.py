"""Actual keyword tools/cache/retrieval with only HTTP and Ollama replaced."""

import io
import json
import os
import runpy
import sqlite3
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
from models import Movie, MovieFilters
from recommendation_ranking.rank_media_for_profile import score_candidates
from user_profile import preferences
from user_profile.profile_reader import new_profile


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
        self.detail_metadata = {}
        self.detail_failures = {}

    def test_changing_saved_freshness_from_eight_to_one_changes_crime_results(self):
        recent_ids, classic_ids = list(range(1, 6)), list(range(101, 106))
        movies = [Movie(movie_id, f"Crime {movie_id}", adult=False, genre_ids=[80],
                        release_date="2025-01-01" if movie_id in recent_ids else "1980-01-01",
                        runtime_minutes=100)
                  for movie_id in recent_ids + classic_ids]
        upsert_movies(self.db, movies)
        path = preferences.DEFAULT_PREFERENCES_PATH
        settings = {**preferences.default_preferences(), "release_freshness": 8}
        preferences.save_preferences(path, settings)
        with patch.object(agent_filters, "get_filters_from_model", return_value={"include_genre_ids": [80]}), \
                patch.object(agent_loop, "load_profile", return_value=new_profile()), \
                redirect_stdout(io.StringIO()):
            recent = agent_loop.run("Give me some criminal movies")
            settings, revision = preferences.load_preferences_with_revision(path)
            settings["release_freshness"] = 1
            preferences.save_preferences(path, settings, expected_revision=revision)
            saved = path.read_bytes()
            classics = agent_loop.run("Give me some criminal movies")
        self.assertEqual([movie["tmdb_id"] for movie in recent], recent_ids)
        self.assertEqual([movie["tmdb_id"] for movie in classics], classic_ids)
        self.assertEqual(path.read_bytes(), saved)
        self.http.get.assert_not_called()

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
                if movie_id in self.detail_failures:
                    status, payload = self.detail_failures[movie_id], {}
                else:
                    payload = {**self.summary(movie_id), "runtime": 100, **self.detail_metadata.get(movie_id, {})}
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

    def test_preference_pool_reads_beyond_first_page_without_network(self):
        upsert_movies(self.db, [Movie(movie_id, f"Cached {movie_id}", adult=False, runtime_minutes=100,
                                     popularity=10000 if movie_id == 45 else 0) for movie_id in range(1, 62)])
        settings = {**preferences.default_preferences(), "popularity_preference": 10}
        rows = agent_retrieval.find_movies({}, preferences=settings)
        self.assertEqual([row["tmdb_id"] for row in rows], list(range(1, 61)))
        records = [Movie(**{key: value for key, value in row.items() if key != "media_type"}) for row in rows]
        result = score_candidates(records, MovieFilters(), settings)
        self.assertEqual(result.scored_movies[0].movie.tmdb_id, 45)
        self.session_factory.assert_not_called()

    def test_preference_enrichment_fills_unknown_hard_metadata_before_checks(self):
        upsert_movies(self.db, [Movie(1, "Unknown")])
        settings = {**preferences.default_preferences(), "runtime_preference": 10}
        rows = agent_retrieval.find_movies({"include_genre_ids": [27], "max_runtime_minutes": 120,
                                            "include_keyword_ids": [2383]}, want=1, preferences=settings)
        self.assertEqual([row["tmdb_id"] for row in rows], [1])
        self.assertEqual([path for path, _ in self.calls], ["movie/1", "movie/1/keywords"])
        self.assertEqual(rows[0]["runtime_minutes"], 100)

    def test_scalar_preferences_do_not_fetch_unused_keyword_metadata(self):
        upsert_movies(self.db, [Movie(movie_id, "Cached", adult=False, runtime_minutes=100) for movie_id in (1, 2)])
        self.keywords = {1: [], 2: [2383]}
        settings = {**preferences.default_preferences(), "runtime_preference": 8}
        for _ in range(2):
            rows = agent_retrieval.find_movies({}, want=1, preferences=settings)
            self.assertEqual([row["keyword_ids"] for row in rows], [None, None])
        self.assertEqual(self.keyword_calls(), [])
        self.assertEqual(len(self.calls), 0)
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_pool_snapshots_pages_before_enrichment_changes_eligibility(self):
        upsert_movies(self.db, [Movie(movie_id, "Unknown runtime", adult=False) for movie_id in range(1, 41)])
        self.detail_metadata = {movie_id: {"runtime": 200} for movie_id in range(1, 21)}
        settings = {**preferences.default_preferences(), "runtime_preference": 10}
        with redirect_stdout(io.StringIO()):
            rows = agent_retrieval.find_movies({"max_runtime_minutes": 120}, want=1, preferences=settings)
        self.assertEqual([row["tmdb_id"] for row in rows], list(range(21, 31)))
        self.assertTrue(all(row["runtime_minutes"] <= 120 for row in rows))
        self.assertEqual(len(self.calls), 30)

    def test_detail_and_keyword_budgets_are_shared_across_fetch_and_final_pass(self):
        upsert_movies(self.db, [Movie(movie_id, "Incomplete", adult=False) for movie_id in range(1, 6)])
        self.pages = {1: []}
        settings = {**preferences.default_preferences(), "popularity_preference": 10}
        with patch.object(agent_retrieval, "MAX_DETAIL_REQUESTS", 2), \
                patch.object(agent_retrieval, "MAX_KEYWORD_REQUESTS", 1), redirect_stdout(io.StringIO()) as output:
            rows = agent_retrieval.find_movies({"exclude_keyword_ids": [999]}, preferences=settings)
        self.assertEqual(len(rows), 1)
        self.assertEqual([path for path, _ in self.calls if path.startswith("movie/") and not path.endswith("keywords")],
                         ["movie/1", "movie/2"])
        self.assertEqual(self.keyword_calls(), ["movie/1/keywords"])
        self.assertIn("request budget", output.getvalue())
        self.assertIsNone(get_local_movie(self.db, 2).keyword_ids)

    def test_active_preference_service_failure_returns_only_verified_partial_results(self):
        upsert_movies(self.db, [Movie(1, "Verified", adult=False, runtime_minutes=100),
                                Movie(2, "Unknown", adult=False)])
        self.detail_failures[2] = 503
        settings = {**preferences.default_preferences(), "runtime_preference": 10}
        with redirect_stdout(io.StringIO()) as output:
            rows = agent_retrieval.find_movies({"max_runtime_minutes": 120}, preferences=settings)
        self.assertEqual([row["tmdb_id"] for row in rows], [1])
        self.assertIn("Warning:", output.getvalue())
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_active_preference_failure_without_verified_results_raises(self):
        upsert_movies(self.db, [Movie(2, "Unknown", adult=False)])
        self.detail_failures[2] = 503
        settings = {**preferences.default_preferences(), "runtime_preference": 10}
        with self.assertRaisesRegex(AgentError, "no verified movie results"):
            agent_retrieval.find_movies({"max_runtime_minutes": 120}, preferences=settings)
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_successful_empty_active_preference_search_is_not_a_failure(self):
        self.pages = {1: []}
        settings = {**preferences.default_preferences(), "release_freshness": 10}
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(agent_retrieval.find_movies({}, preferences=settings), [])
        self.assertNotIn("Warning", output.getvalue())

    def test_unset_preference_argument_retains_legacy_first_page_behavior(self):
        upsert_movies(self.db, [Movie(movie_id, "Cached", adult=False) for movie_id in range(1, 41)])
        with redirect_stdout(io.StringIO()):
            result = agent_retrieval.find_movies({}, preferences=preferences.default_preferences())
        self.assertEqual([row["tmdb_id"] for row in result], list(range(1, 21)))
        self.session_factory.assert_not_called()

    def test_empty_cache_preference_pool_enriches_popularity_then_reuses_it(self):
        self.detail_metadata = {1: {"popularity": 0}, 2: {"popularity": 100}, 3: {"popularity": 1000}}
        settings = {**preferences.default_preferences(), "popularity_preference": 10, "runtime_preference": 1}
        rows = agent_retrieval.find_movies({}, want=1, preferences=settings)
        self.assertEqual([row["popularity"] for row in rows], [0, 100, 1000])
        self.assertEqual([path for path, _ in self.calls], ["discover/movie", "movie/1", "movie/2", "movie/3"])
        again = agent_retrieval.find_movies({}, want=1, preferences=settings)
        self.assertEqual(rows, again)
        self.assertEqual(len(self.calls), 4)
        records = [Movie(**{key: value for key, value in row.items() if key != "media_type"}) for row in rows]
        ranked = score_candidates(records, MovieFilters(), settings)
        self.assertEqual(ranked.scored_movies[0].movie.tmdb_id, 3)

    def test_preference_pool_uses_verified_snapshot_if_failure_fallback_cache_read_fails(self):
        upsert_movies(self.db, [Movie(1, "Verified", adult=False, runtime_minutes=100)])
        snapshot = agent_retrieval._candidate_snapshot({})
        settings = {**preferences.default_preferences(), "runtime_preference": 1}
        with patch.object(agent_retrieval, "_candidate_snapshot", side_effect=[snapshot, sqlite3.OperationalError("locked")]), \
                patch.object(agent_retrieval, "fetch_more", side_effect=TMDBError("unavailable")), \
                redirect_stdout(io.StringIO()) as output:
            rows = agent_retrieval.find_movies({}, preferences=settings)
        self.assertEqual([row["tmdb_id"] for row in rows], [1])
        self.assertIn("Warning", output.getvalue())

    def test_preference_pool_storage_failure_without_verified_results_is_actionable(self):
        settings = {**preferences.default_preferences(), "runtime_preference": 1}
        with patch.object(agent_retrieval, "query_local_candidates", side_effect=sqlite3.OperationalError("locked")):
            with self.assertRaisesRegex(AgentError, "no verified movie results.*retry"):
                agent_retrieval.find_movies({}, preferences=settings)

    def test_failure_fallback_does_not_hide_verified_matches_behind_new_unknown_rows(self):
        upsert_movies(self.db, [Movie(1000, "Verified", adult=False, release_date="2020-01-01")])
        settings = {**preferences.default_preferences(), "release_freshness": 10}

        def insert_unknowns_then_fail(*args, **kwargs):
            upsert_movies(self.db, [Movie(movie_id, "Unknown") for movie_id in range(1, 61)])
            raise TMDBError("unavailable")

        with patch.object(agent_retrieval, "fetch_more", side_effect=insert_unknowns_then_fail), \
                redirect_stdout(io.StringIO()) as output:
            rows = agent_retrieval.find_movies({}, preferences=settings)
        self.assertEqual([row["tmdb_id"] for row in rows], [1000])
        self.assertIn("Warning", output.getvalue())
        self.session_factory.assert_not_called()

    def test_successful_expansion_keeps_verified_match_outside_candidate_window(self):
        upsert_movies(self.db, [Movie(1000, "Verified", adult=False, runtime_minutes=100)])
        self.pages = {page: list(range(20 * (page - 1) + 1, 20 * page + 1)) for page in range(1, 4)}
        self.detail_metadata = {movie_id: {"runtime": None} for movie_id in range(1, 61)}
        settings = {**preferences.default_preferences(), "runtime_preference": 1}
        with redirect_stdout(io.StringIO()) as output:
            rows = agent_retrieval.find_movies({"max_runtime_minutes": 120}, preferences=settings)
        self.assertEqual([row["tmdb_id"] for row in rows], [1000])
        self.assertIn("Warning", output.getvalue())
        self.assertIn("request budget", output.getvalue())
        self.assertEqual([params["page"] for path, params in self.calls if path == "discover/movie"], [1, 2, 3])
        detail_paths = [path for path, _ in self.calls if path.startswith("movie/") and not path.endswith("/keywords")]
        self.assertEqual(len(detail_paths), agent_retrieval.MAX_DETAIL_REQUESTS)
        self.assertEqual(len(set(detail_paths)), len(detail_paths))
        self.assertEqual(self.keyword_calls(), [])
        self.assertTrue(all(get_local_movie(self.db, movie_id).runtime_minutes is None for movie_id in range(1, 61)))
        self.assertLessEqual(len(rows), agent_retrieval.MAX_POOL_SIZE)
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_retained_match_is_rechecked_if_expansion_changes_its_metadata(self):
        upsert_movies(self.db, [Movie(1000, "Verified", adult=False, runtime_minutes=100)])
        self.pages = {page: list(range(20 * (page - 1) + 1, 20 * page + 1)) for page in range(1, 4)}
        self.detail_metadata = {movie_id: {"runtime": None} for movie_id in range(1, 61)}
        fetch = agent_retrieval.fetch_more

        def fetch_then_change_runtime(filters, page, *args, **kwargs):
            more = fetch(filters, page, *args, **kwargs)
            if page == 3:
                upsert_movies(self.db, [Movie(1000, "Now too long", adult=False, runtime_minutes=200)])
            return more

        settings = {**preferences.default_preferences(), "runtime_preference": 1}
        with patch.object(agent_retrieval, "fetch_more", side_effect=fetch_then_change_runtime), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(agent_retrieval.find_movies({"max_runtime_minutes": 120}, preferences=settings), [])
        self.assertEqual(get_local_movie(self.db, 1000).runtime_minutes, 200)

    def test_retained_pool_is_deduplicated_and_capped_when_new_movies_are_eligible(self):
        old_ids = set(range(1000, 1059))
        upsert_movies(self.db, [Movie(movie_id, "Verified", adult=False, runtime_minutes=100) for movie_id in sorted(old_ids)])
        self.pages = {page: list(range(20 * (page - 1) + 1, 20 * page + 1)) for page in range(1, 4)}
        summary = self.summary
        settings = {**preferences.default_preferences(), "runtime_preference": 1}
        with patch.object(self, "summary", side_effect=lambda movie_id: {**summary(movie_id), "runtime": 100}), \
                redirect_stdout(io.StringIO()) as output:
            rows = agent_retrieval.find_movies({"max_runtime_minutes": 120}, want=80, preferences=settings)
        ids = [row["tmdb_id"] for row in rows]
        self.assertEqual(len(ids), agent_retrieval.MAX_POOL_SIZE)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(old_ids <= set(ids))
        self.assertTrue(all(row["runtime_minutes"] <= 120 for row in rows))
        self.assertIn("Warning", output.getvalue())
        # Step 13 stops expansion once the retained pool is full.
        self.assertEqual([path for path, _ in self.calls], ["discover/movie"])

    def test_agent_applies_saved_runtime_ranking_without_relaxing_hard_filters(self):
        upsert_movies(self.db, [Movie(movie_id, f"Cached {movie_id}", adult=False,
                                     runtime_minutes=60 + 5 * movie_id) for movie_id in range(1, 11)]
                       + [Movie(99, "Too long", adult=False, runtime_minutes=200)])
        path = self.db.parent / "preferences.json"
        preferences.save_preferences(path, {**preferences.default_preferences(), "runtime_preference": 10})
        before = path.read_bytes()
        hard = {"max_runtime_minutes": 120}
        with patch.object(agent_filters, "get_filters_from_model", return_value=hard), redirect_stdout(io.StringIO()):
            rows = agent_loop.run("movies under two hours")
        self.assertEqual([row["tmdb_id"] for row in rows], [10, 9, 8, 7, 6])
        self.assertTrue(all(row["runtime_minutes"] <= 120 for row in rows))
        self.assertEqual(len(native_tools.execute_tool("filter_movies", {"movies": rows, **hard})["eligible_movies"]), 5)
        self.assertEqual(path.read_bytes(), before)
        self.session_factory.assert_not_called()

    def test_agent_ignores_retired_preferences_in_legacy_settings(self):
        upsert_movies(self.db, [Movie(movie_id, f"Cached {movie_id}", adult=False,
                                     keyword_ids=[2383] if movie_id == 10 else []) for movie_id in range(1, 11)])
        path = self.db.parent / "preferences.json"
        path.write_text(json.dumps({
            **preferences.default_preferences(), "schema_version": 1,
            "genre_affinities": {"27": 10},
            "theme_affinities": {"2383": {"name": "feminism", "value": 10}},
        }))
        before = path.read_bytes()
        with patch.object(agent_filters, "get_filters_from_model", return_value={}) as interpret, \
                patch.object(agent_loop, "load_profile", return_value=new_profile()), redirect_stdout(io.StringIO()):
            rows = agent_loop.run("recommend movies")
        self.assertEqual([row["tmdb_id"] for row in rows], [1, 2, 3, 4, 5])
        self.assertEqual(path.read_bytes(), before)
        interpret.assert_called_once_with("recommend movies")
        self.session_factory.assert_not_called()

    def test_agent_expands_for_incomplete_selected_evidence_even_with_ten_eligible_movies(self):
        upsert_movies(self.db, [Movie(movie_id, f"Incomplete {movie_id}", adult=False) for movie_id in range(1, 11)])
        self.detail_metadata = {movie_id: {"runtime": None} for movie_id in range(1, 11)}
        self.pages = {1: list(range(11, 16))}
        preferences.save_preferences(self.db.parent / "preferences.json", {
            **preferences.default_preferences(), "runtime_preference": 1,
        })
        with patch.object(agent_filters, "get_filters_from_model", return_value={}), redirect_stdout(io.StringIO()) as output:
            rows = agent_loop.run("recommend movies")
        self.assertEqual([row["tmdb_id"] for row in rows], [11, 12, 13, 14, 15])
        self.assertEqual([path for path, _ in self.calls].count("discover/movie"), 1)
        self.assertEqual(len(self.calls), 16)
        self.assertNotIn("lack preference metadata", output.getvalue())
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_agent_expansion_keeps_shared_budgets_and_warns_about_partial_evidence(self):
        upsert_movies(self.db, [Movie(movie_id, "Incomplete", adult=False) for movie_id in range(1, 11)])
        self.pages = {1: list(range(11, 31)), 2: list(range(31, 51)), 3: list(range(51, 71))}
        self.detail_metadata = {movie_id: {"runtime": None} for movie_id in range(1, 71)}
        preferences.save_preferences(self.db.parent / "preferences.json", {
            **preferences.default_preferences(), "runtime_preference": 1,
        })
        with patch.object(agent_filters, "get_filters_from_model", return_value={}), redirect_stdout(io.StringIO()) as output:
            rows = agent_loop.run("recommend movies")
        self.assertEqual(len(rows), 5)
        self.assertEqual([params["page"] for path, params in self.calls if path == "discover/movie"], [1, 2, 3])
        details = [path for path, _ in self.calls if path.startswith("movie/")]
        self.assertEqual(len(details), 30)
        self.assertEqual(len(set(details)), 30)
        self.assertIn("request budget", output.getvalue())
        self.assertIn("lack preference metadata", output.getvalue())
        self.assertTrue(all(row["runtime_minutes"] is None for row in rows))

    def test_active_cli_returns_fewer_verified_results_with_warning_after_service_failure(self):
        upsert_movies(self.db, [Movie(movie_id, f"Cached {movie_id}", adult=False, runtime_minutes=100)
                                for movie_id in range(1, 4)])
        self.pages, self.detail_failures = {1: [4]}, {4: 503}
        preferences.save_preferences(self.db.parent / "preferences.json", {
            **preferences.default_preferences(), "runtime_preference": 1,
        })
        with patch.object(agent_filters, "get_filters_from_model", return_value={"max_runtime_minutes": 120}), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(agent_loop.main(["movies under two hours"]), 0)
        self.assertIn("Warning", output.getvalue())
        self.assertEqual(len([line for line in output.getvalue().splitlines() if line.startswith("Cached ")]), 3)
        self.assertNotIn("Traceback", output.getvalue())
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_active_cli_failure_without_verified_results_exits_nonzero(self):
        self.pages, self.detail_failures = {1: [1]}, {1: 503}
        preferences.save_preferences(self.db.parent / "preferences.json", {
            **preferences.default_preferences(), "runtime_preference": 1,
        })
        with patch.object(agent_filters, "get_filters_from_model", return_value={"max_runtime_minutes": 120}), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(agent_loop.main(["movies under two hours"]), 1)
        self.assertIn("Error:", output.getvalue())
        self.assertNotIn("No movies found", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())
        self.assertEqual(self.http.close.call_count, self.session_factory.call_count)

    def test_active_cli_successful_empty_search_exits_zero(self):
        self.pages = {1: []}
        preferences.save_preferences(self.db.parent / "preferences.json", {
            **preferences.default_preferences(), "runtime_preference": 1,
        })
        with patch.object(agent_filters, "get_filters_from_model", return_value={}), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(agent_loop.main(["recommend movies"]), 0)
        self.assertIn("No movies found", output.getvalue())
        self.assertNotIn("Warning", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())


if __name__ == "__main__":
    unittest.main()
