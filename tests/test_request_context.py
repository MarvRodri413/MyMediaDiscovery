"""Step 10 keeps request interpretation, saved settings, and retrieval separate."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from agent import agent_filters, agent_loop
from agent.request_context import build_request_context
from agent_tools import native_tools
from ollama import ChatResponse
from user_profile import preferences
from models import Movie


class RequestContextTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "settings/preferences.json"
        patcher = patch.object(preferences, "DEFAULT_PREFERENCES_PATH", self.path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_absent_settings_are_unset_and_create_no_files(self):
        with patch.object(agent_filters, "get_filters_from_model", return_value={}) as interpret:
            context = build_request_context("recommend a movie")
        self.assertEqual(context.user_request, "recommend a movie")
        self.assertEqual(context.hard_filters, {})
        self.assertEqual(context.saved_preferences, preferences.default_preferences())
        self.assertFalse(self.path.parent.exists())
        interpret.assert_called_once_with("recommend a movie")

    def test_hard_requirements_and_conflicting_soft_settings_stay_separate(self):
        saved = {**preferences.default_preferences(), "runtime_preference": 10,
                 "release_freshness": 1, "genre_affinities": {"27": 1},
                 "theme_affinities": {"2383": {"name": "feminism", "value": 10}}}
        preferences.save_preferences(self.path, saved)
        before = self.path.read_bytes()
        hard = {"include_genre_ids": [27], "max_runtime_minutes": 120,
                "release_date_from": "2026-01-01"}
        with patch.object(agent_filters, "get_filters_from_model", return_value=hard):
            context = build_request_context("horror under 120 minutes, released this year", self.path)
        self.assertEqual(context.hard_filters, hard)
        self.assertEqual(context.saved_preferences, saved)
        self.assertNotIn("include_keyword_ids", context.hard_filters)
        context.saved_preferences["genre_affinities"]["27"] = 10
        self.assertEqual(self.path.read_bytes(), before)

    def test_context_building_does_not_fetch_or_cache_candidates(self):
        response = ChatResponse.model_validate({"message": {"role": "assistant", "tool_calls": [
            {"function": {"name": "submit_movie_filters", "arguments": {"max_runtime_minutes": 120}}},
        ]}})
        with patch.object(agent_filters, "Client") as model, \
                patch.object(native_tools, "TMDBClient") as api, \
                patch.object(native_tools, "upsert_movies") as cache, \
                patch("agent.agent_retrieval.find_movies") as retrieve:
            model.return_value.chat.return_value = response
            context = build_request_context("movies under two hours")
        self.assertEqual(context.hard_filters, {"max_runtime_minutes": 120})
        api.assert_not_called()
        cache.assert_not_called()
        retrieve.assert_not_called()
        self.assertFalse(self.path.parent.exists())

    def test_invalid_requests_fail_before_loading_or_model_calls(self):
        for request in ("", " \n", None, 1):
            with self.subTest(request=request), patch.object(preferences, "load_preferences") as load, \
                    patch.object(agent_filters, "get_filters_from_model") as interpret:
                with self.assertRaisesRegex(ValueError, "nonempty movie request"):
                    build_request_context(request)
                load.assert_not_called()
                interpret.assert_not_called()

    def test_corrupt_settings_exit_cleanly_before_model_or_retrieval(self):
        self.path.parent.mkdir()
        malformed = b"{invalid json, private settings}"
        self.path.write_bytes(malformed)
        with patch.object(agent_filters, "get_filters_from_model") as interpret, \
                patch("agent.agent_retrieval.find_movies") as retrieve, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(agent_loop.main(["horror movies"]), 1)
        self.assertIn("Preferences contain invalid JSON", output.getvalue())
        self.assertNotIn("private settings", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())
        interpret.assert_not_called()
        retrieve.assert_not_called()
        self.assertEqual(self.path.read_bytes(), malformed)

    def test_run_keeps_hard_filters_separate_and_does_not_save_preferences(self):
        saved = {**preferences.default_preferences(), "genre_affinities": {"27": 1}}
        preferences.save_preferences(self.path, saved)
        before = self.path.read_bytes()
        hard = {"include_genre_ids": [27], "max_runtime_minutes": 120}
        candidates = [asdict(Movie(movie_id, "Example", adult=False, genre_ids=[27], runtime_minutes=100))
                      for movie_id in (6, 3, 2, 8, 4, 9)]
        with patch.object(agent_filters, "get_filters_from_model", return_value=hard), \
                patch("agent.agent_retrieval.find_movies", return_value=candidates) as retrieve, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(agent_loop.run("horror under two hours"), candidates[:5])
        retrieve.assert_called_once_with(hard, preferences=saved)
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
