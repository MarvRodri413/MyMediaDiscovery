"""Reproductions and regressions for review findings EVAL-006 and EVAL-007."""

import io
import json
import runpy
import sqlite3
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from jsonschema import ValidationError

from agent import agent_loop, agent_retrieval
from agent.errors import AgentError
from agent_tools import media, native_tools
from media_data_sources.media_filtering_rules import filter_movies
from media_data_sources.tmdb_api_client import TMDBError
from models import Movie, MovieFilters
from user_profile import preferences


class KeywordMetadataValidationTests(unittest.TestCase):
    def test_invalid_metadata_is_rejected_across_cli_and_native_interfaces(self):
        for invalid in ("2383", 2383, True, False, {}, [True], [False], ["2383"],
                        [1.5], [1.0], [0], [-1], [None], [[2383]], [2383, False]):
            movie = {"tmdb_id": 1, "title": "Example", "adult": False, "keyword_ids": invalid}
            for filters in ({}, {"include_keyword_ids": [1]}):
                with self.subTest(invalid=invalid, filters=filters):
                    for payload in ([movie], movie, {"ok": True, "data": {"movies": [movie]}}):
                        output = io.StringIO()
                        with patch("sys.stdin", io.StringIO(json.dumps(payload))), redirect_stdout(output):
                            status = media.main(["filter", "--input", "-", "--filters", json.dumps(filters)])
                        self.assertEqual(status, 2)
                        result = json.loads(output.getvalue())
                        self.assertFalse(result["ok"])
                        self.assertIn("keyword_ids", result["error"]["message"])
                    with self.assertRaises((ValidationError, ValueError)):
                        native_tools.execute_tool("filter_movies", {"movies": [movie], **filters})
                    with self.assertRaises(ValueError):
                        native_tools.filter_movies([movie], **filters)

    def test_invalid_metadata_in_a_saved_file_is_an_input_error(self):
        payload = {"ok": True, "data": {"movies": [
            {"tmdb_id": 1, "title": "Example", "adult": False, "keyword_ids": [True]},
        ]}}
        output = io.StringIO()
        with patch.object(Path, "open") as open_file, redirect_stdout(output):
            open_file.return_value.__enter__.return_value = io.StringIO(json.dumps(payload))
            status = media.main(["filter", "--input", "saved.json", "--filters", '{"include_keyword_ids":[1]}'])
        self.assertEqual(status, 2)
        self.assertFalse(json.loads(output.getvalue())["ok"])

    def test_direct_filtering_revalidates_mutated_metadata_before_exclusions(self):
        for invalid in ([True], "2383", [1.5], [0], [-1]):
            movie = Movie(1, "Example", adult=False)
            movie.keyword_ids = invalid
            for exclusions in (None, [1]):
                with self.subTest(invalid=invalid, exclusions=exclusions), self.assertRaises(ValueError):
                    filter_movies([movie], MovieFilters(), exclude_ids=exclusions)

    def test_valid_metadata_and_deduplication_remain_unchanged(self):
        for keywords in (None, [], [2383], [2383, 2383]):
            movie = {"tmdb_id": 1, "title": "Example", "adult": False, "keyword_ids": keywords}
            payload = [movie, movie]
            original = json.dumps(payload)
            native = native_tools.execute_tool("filter_movies", {"movies": payload})
            self.assertEqual(len(native["eligible_movies"]), 1)
            self.assertEqual(native["eligible_movies"][0]["keyword_ids"], keywords)
            self.assertEqual(native["rejected_movies"][0]["reasons"], ["duplicate_id"])
            output = io.StringIO()
            with patch("sys.stdin", io.StringIO(original)), redirect_stdout(output):
                status = media.main(["filter", "--input", "-"])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(output.getvalue())["data"], native)
            self.assertEqual(json.dumps(payload), original)


class RetrievalFailureStatusTests(unittest.TestCase):
    def run_program(self):
        output, errors = io.StringIO(), io.StringIO()
        status = 0
        with patch("sys.argv", ["agent.agent_loop", "movies about feminism"]), \
                patch("agent.agent_filters.get_filters_from_model", return_value={"include_keyword_ids": [2383]}), \
                patch.object(preferences, "load_preferences", return_value=preferences.default_preferences()), \
                redirect_stdout(output), redirect_stderr(errors):
            try:
                runpy.run_path(str(Path(agent_loop.__file__)), run_name="__main__")
            except SystemExit as error:
                status = error.code
        return status, output.getvalue(), errors.getvalue()

    def test_initial_service_or_storage_failure_without_results_exits_nonzero(self):
        for error in (TMDBError("private-payload-api-key", 503),
                      sqlite3.OperationalError("database is locked")):
            with self.subTest(error=type(error).__name__), \
                    patch.object(agent_retrieval, "_enrich_cached_keywords", side_effect=error), \
                    patch.object(agent_retrieval, "search_local", return_value=[]):
                status, output, errors = self.run_program()
                self.assertEqual(status, 1)
                self.assertIn("Error:", output)
                self.assertIn("retry", output)
                self.assertNotIn("No movies found", output)
                self.assertNotIn("private-payload-api-key", output)
                self.assertNotIn("Traceback", output + errors)

    def test_final_enrichment_failure_without_results_exits_nonzero(self):
        failure = TMDBError("private-payload-api-key", 503)
        with patch.object(agent_retrieval, "_enrich_cached_keywords", side_effect=[None, failure]), \
                patch.object(agent_retrieval, "search_local", return_value=[]), \
                patch.object(agent_retrieval, "fetch_more", return_value=False):
            status, output, errors = self.run_program()
        self.assertEqual(status, 1)
        self.assertIn("Final keyword enrichment", output)
        self.assertIn("retry", output)
        self.assertNotIn("No movies found", output)
        self.assertNotIn("private-payload-api-key", output + errors)
        self.assertNotIn("Traceback", output + errors)

    def test_discovery_failure_preserves_the_original_cause(self):
        failure = TMDBError("TMDB unavailable", 503)
        with patch.object(agent_retrieval, "_enrich_cached_keywords"), \
                patch.object(agent_retrieval, "search_local", return_value=[]), \
                patch.object(agent_retrieval, "fetch_more", side_effect=failure), redirect_stdout(io.StringIO()):
            with self.assertRaises(AgentError) as caught:
                agent_retrieval.find_movies({"include_keyword_ids": [2383]})
        self.assertIs(caught.exception.__cause__, failure)

    def test_verified_snapshot_survives_fallback_cache_read_failure(self):
        movie = {"tmdb_id": 1, "title": "Verified", "keyword_ids": [2383]}
        for phase in ("initial", "final"):
            failure = sqlite3.OperationalError("database is locked")
            read_failure = AgentError("Cache read failed")
            read_failure.__cause__ = sqlite3.OperationalError("database is locked")
            enrichment = None if phase == "initial" else [None, failure]
            with self.subTest(phase=phase), \
                    patch.object(agent_retrieval, "_enrich_cached_keywords", side_effect=enrichment), \
                    patch.object(agent_retrieval, "search_local", side_effect=[[movie], read_failure]), \
                    patch.object(agent_retrieval, "fetch_more", side_effect=failure if phase == "initial" else None,
                                 return_value=False), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(agent_retrieval.find_movies({"include_keyword_ids": [2383]}), [movie])
                self.assertIn("Warning:", output.getvalue())

    def test_unreadable_fallback_cache_with_no_snapshot_raises_actionable_error(self):
        failure = sqlite3.OperationalError("database is locked")
        read_failure = AgentError("Cache read failed")
        read_failure.__cause__ = failure
        with patch.object(agent_retrieval, "_enrich_cached_keywords", side_effect=failure), \
                patch.object(agent_retrieval, "search_local", side_effect=read_failure):
            with self.assertRaisesRegex(AgentError, "retry") as caught:
                agent_retrieval.find_movies({"include_keyword_ids": [2383]})
        self.assertIs(caught.exception.__cause__, failure)

    def test_programming_errors_are_not_hidden_by_partial_fallback(self):
        with patch.object(agent_retrieval, "_enrich_cached_keywords"), \
                patch.object(agent_retrieval, "search_local", return_value=[]), \
                patch.object(agent_retrieval, "fetch_more", side_effect=RuntimeError("programming defect")), \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "programming defect"):
            agent_retrieval.find_movies({"include_keyword_ids": [2383]})

    def test_verified_partial_results_are_returned_with_warning_in_both_paths(self):
        movie = {"tmdb_id": 1, "title": "Verified", "release_date": "2020-01-01",
                 "runtime_minutes": 100, "keyword_ids": [2383]}
        for phase in ("initial", "final"):
            failure = TMDBError("private-payload-api-key", 503)
            enrichment = failure if phase == "initial" else [None, failure]
            with self.subTest(phase=phase), \
                    patch.object(agent_retrieval, "_enrich_cached_keywords", side_effect=enrichment), \
                    patch.object(agent_retrieval, "search_local", return_value=[movie]), \
                    patch.object(agent_retrieval, "fetch_more", return_value=False):
                status, output, errors = self.run_program()
                self.assertEqual(status, 0)
                self.assertIn("Warning:", output)
                self.assertIn("Verified", output)
                self.assertNotIn("private-payload-api-key", output + errors)
                self.assertNotIn("No movies found", output)
                self.assertNotIn("Traceback", output + errors)

    def test_successful_empty_discovery_remains_zero_exit_without_warning(self):
        with patch.object(agent_retrieval, "_enrich_cached_keywords"), \
                patch.object(agent_retrieval, "search_local", return_value=[]), \
                patch.object(agent_retrieval, "fetch_more", return_value=False):
            status, output, errors = self.run_program()
        self.assertEqual(status, 0)
        self.assertIn("No movies found", output)
        self.assertNotIn("Warning:", output)
        self.assertNotIn("Error:", output)
        self.assertEqual(errors, "")


if __name__ == "__main__":
    unittest.main()
