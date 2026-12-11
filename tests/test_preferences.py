"""Explicit settings stay local, nullable, and independent of recommendation logic."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from user_profile.profile_reader import new_profile

from agent import agent_loop
from user_profile import preferences


class PreferenceModelTests(unittest.TestCase):
    def test_defaults_are_all_unset_and_independent(self):
        first, second = preferences.default_preferences(), preferences.default_preferences()
        self.assertTrue(all(first[field] is None for field in preferences.SLIDERS))
        self.assertEqual(set(first), {"schema_version", *preferences.SLIDERS})
        first["runtime_preference"] = 8
        self.assertIsNone(second["runtime_preference"])
        preferences.validate_preferences(second)

    def test_nullable_values_and_all_integer_slider_positions(self):
        settings = preferences.default_preferences()
        for value in [None, *range(1, 11)]:
            for field in preferences.SLIDERS:
                settings[field] = value
            preferences.validate_preferences(settings)

    def test_invalid_values_rejected_for_every_setting_kind(self):
        for value in [True, False, "5", 5.0, 1.5, 0, -1, 11, [], {}]:
            for field in preferences.SLIDERS:
                with self.subTest(value=value, field=field):
                    settings = preferences.default_preferences()
                    settings[field] = value
                    with self.assertRaises(preferences.PreferencesError):
                        preferences.validate_preferences(settings)

    def test_schema_validation_rejects_removed_fields(self):
        for update in ({"schema_version": True}, {"schema_version": 1}, {"schema_version": "2"},
                       {"unknown": None}, {"genre_affinities": {}}, {"theme_affinities": {}}):
            with self.subTest(update=update), self.assertRaises(preferences.PreferencesError):
                preferences.validate_preferences({**preferences.default_preferences(), **update})
        for settings in (None, [], {}, {"schema_version": 2}):
            with self.assertRaises(preferences.PreferencesError):
                preferences.validate_preferences(settings)


class PreferenceFileTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "local/preferences.json"

    def test_absent_file_returns_defaults_without_creating_anything(self):
        self.assertEqual(preferences.load_preferences(self.path), preferences.default_preferences())
        self.assertFalse(self.path.parent.exists())

    def test_round_trip_retains_sliders_and_no_preference(self):
        settings = preferences.default_preferences()
        settings.update(runtime_preference=2, rating_importance=10)
        preferences.save_preferences(self.path, settings)
        before = self.path.read_bytes()
        self.assertEqual(preferences.load_preferences(self.path), settings)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(set(self.path.parent.iterdir()), {self.path, self.path.with_name("preferences.json.lock")})

    def test_invalid_saved_files_are_preserved(self):
        self.path.parent.mkdir()
        for content in [b"not json", b"\xff", b"[]", b'{"schema_version": 99}',
                        json.dumps({**preferences.default_preferences(), "schema_version": 3}).encode()]:
            with self.subTest(content=content):
                self.path.write_bytes(content)
                with self.assertRaises(preferences.PreferencesError):
                    preferences.load_preferences(self.path)
                self.assertEqual(self.path.read_bytes(), content)

    def test_legacy_settings_drop_removed_preferences_without_writing_during_read(self):
        self.path.parent.mkdir()
        legacy = {**preferences.default_preferences(), "schema_version": 1, "release_freshness": 8,
                  "genre_affinities": {"27": 10},
                  "theme_affinities": {"2383": {"name": "feminism", "value": 10}}}
        self.path.write_text(json.dumps(legacy))
        before = self.path.read_bytes()
        settings, revision = preferences.load_preferences_with_revision(self.path)
        self.assertEqual(settings, {**preferences.default_preferences(), "release_freshness": 8})
        self.assertEqual(preferences.required_movie_fields(settings), {"release_date"})
        self.assertEqual(self.path.read_bytes(), before)
        preferences.save_preferences(self.path, settings, expected_revision=revision)
        self.assertEqual(json.loads(self.path.read_text()), settings)

    def test_validation_precedes_all_writes(self):
        with self.assertRaises(preferences.PreferencesError):
            preferences.save_preferences(self.path, {**preferences.default_preferences(), "runtime_preference": False})
        self.assertFalse(self.path.parent.exists())

    def test_failed_replace_or_write_preserves_previous_file_and_cleans_temp(self):
        original = preferences.default_preferences()
        preferences.save_preferences(self.path, original)
        before = self.path.read_bytes()
        _, revision = preferences.load_preferences_with_revision(self.path)
        for operation in ["os.replace", "json.dump", "os.fsync"]:
            with self.subTest(operation=operation), \
                    patch(f"user_profile.preferences.{operation}", side_effect=OSError("disk failure")):
                message = "may already have been saved" if operation == "os.replace" else "Previous settings were preserved"
                with self.assertRaisesRegex(preferences.PreferencesError, message):
                    preferences.save_preferences(self.path, {**original, "runtime_preference": 8}, expected_revision=revision)
            self.assertEqual(self.path.read_bytes(), before)
            self.assertEqual(set(self.path.parent.iterdir()), {self.path, self.path.with_name("preferences.json.lock")})
        # A subsequent save can replace the original (no lingering file handles).
        preferences.save_preferences(self.path, {**original, "runtime_preference": 8}, expected_revision=revision)
        self.assertEqual(preferences.load_preferences(self.path)["runtime_preference"], 8)

    def test_read_permission_failure_is_actionable(self):
        with patch.object(Path, "open", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(preferences.PreferencesError, "Cannot read preferences"):
                preferences.load_preferences(self.path)

    def test_failed_temp_cleanup_reports_settings_error_and_preserves_original(self):
        preferences.save_preferences(self.path, preferences.default_preferences())
        before = self.path.read_bytes()
        _, revision = preferences.load_preferences_with_revision(self.path)
        with patch("user_profile.preferences.os.replace", side_effect=OSError("write failure")), \
                patch.object(Path, "unlink", side_effect=PermissionError("cleanup denied")):
            with self.assertRaisesRegex(preferences.PreferencesError, "temporary preferences file"):
                preferences.save_preferences(self.path, preferences.default_preferences(), expected_revision=revision)
        self.assertEqual(self.path.read_bytes(), before)


class PreferenceMenuTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "preferences.json"

    def menu(self, answers):
        output = io.StringIO()
        with patch("builtins.input", side_effect=answers), redirect_stdout(output):
            preferences.run_preference_menu(self.path)
        return output.getvalue()

    def test_offline_edits_save_only_explicit_values(self):
        with patch("agent_tools.native_tools.search_keywords") as search, \
                patch("agent.agent_filters.Client") as model:
            output = self.menu(["1", "10", "2", "2", "3", "1", "4", "5", "s"])
        settings = preferences.load_preferences(self.path)
        self.assertEqual([settings[field] for field in preferences.SLIDERS], [10, 2, 1, 5])
        self.assertIn("No preference", output)
        self.assertIn("used to rank eligible movies", output)
        self.assertIn("5. Reset all", output)
        self.assertNotIn("Genre preferences", output)
        self.assertNotIn("Topic preferences", output)
        model.assert_not_called()
        search.assert_not_called()

    def test_invalid_input_retries_and_individual_clear(self):
        self.menu(["bad", "1", "0", "1.5", "true", "11", "8", "1", "clear",
                   "6", "s"])
        self.assertEqual(preferences.load_preferences(self.path), preferences.default_preferences())




    def test_reset_returns_everything_to_unset(self):
        settings = {**preferences.default_preferences(), "runtime_preference": 8}
        preferences.save_preferences(self.path, settings)
        self.menu(["5", "s"])
        self.assertEqual(preferences.load_preferences(self.path), preferences.default_preferences())

    def test_cancel_and_interruption_do_not_write(self):
        for final_answer in ["c", EOFError(), KeyboardInterrupt()]:
            with self.subTest(final_answer=final_answer):
                self.menu(["1", "8", final_answer])
                self.assertFalse(self.path.exists())
                preferences.save_preferences(self.path, preferences.default_preferences())
                before = self.path.read_bytes()
                self.menu(["5", final_answer])
                self.assertEqual(self.path.read_bytes(), before)
                self.path.unlink()


class PreferenceEntryPointTests(unittest.TestCase):
    def test_preferences_flags_never_start_recommendations(self):
        for option in ["-p", "--preferences"]:
            with self.subTest(option=option), patch.object(agent_loop, "run_preference_menu") as menu, \
                    patch.object(agent_loop, "run") as recommend:
                self.assertEqual(agent_loop.main([option]), 0)
                menu.assert_called_once_with()
                recommend.assert_not_called()

    def test_preferences_work_without_model_or_remote_dependencies(self):
        # A fresh interpreter blocks those imports, so the test cannot be fooled by
        # modules already imported by other tests. Cancel creates no local file.
        script = """
import sys
sys.modules['fcntl'] = None
sys.modules['ollama'] = None
sys.modules['agent.agent_filters'] = None
sys.modules['agent_tools.native_tools'] = None
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from user_profile.preferences import run_preference_menu
from agent import agent_loop
with TemporaryDirectory() as directory:
    path = Path(directory) / 'preferences.json'
    with patch('agent.agent_loop.run_preference_menu', side_effect=lambda: run_preference_menu(path)):
        assert agent_loop.main(['-p']) == 0
    assert not path.exists()
"""
        result = subprocess.run([sys.executable, "-c", script], input="c\n", text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No preference", result.stdout)

    def test_preference_errors_exit_nonzero_without_traceback(self):
        output = io.StringIO()
        with patch.object(agent_loop, "run_preference_menu", side_effect=preferences.PreferencesError("Cannot save preferences")), \
                patch.object(agent_loop, "run") as recommend, redirect_stdout(output):
            self.assertEqual(agent_loop.main(["-p"]), 1)
        self.assertIn("Error: Cannot save preferences", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())
        recommend.assert_not_called()

    def test_quoted_unquoted_and_default_requests_keep_existing_behavior(self):
        for arguments, request in [(["funny movies"], "funny movies"),
                                   (["funny", "movies"], "funny movies"),
                                   ([], "a funny movie under 100 minutes")]:
            with self.subTest(arguments=arguments), patch.object(agent_loop, "run", return_value=[]) as run, \
                    patch.object(agent_loop, "run_preference_menu") as menu, redirect_stdout(io.StringIO()):
                self.assertEqual(agent_loop.main(arguments), 0)
                run.assert_called_once_with(request)
                menu.assert_not_called()

    def test_movie_requests_read_settings_without_adding_preference_filters(self):
        filters = {"include_genre_ids": [27], "max_runtime_minutes": 120}
        candidates = [{"tmdb_id": movie_id} for movie_id in [6, 3, 2, 8, 4, 9]]
        with patch("agent.agent_filters.get_filters_from_model", return_value=filters), \
                patch("agent.agent_retrieval.find_movies", return_value=candidates) as retrieve, \
                patch.object(agent_loop, "load_profile", return_value=new_profile()), \
                patch.object(preferences, "load_preferences", return_value=preferences.default_preferences()) as load, redirect_stdout(io.StringIO()):
            self.assertEqual(agent_loop.run("horror under two hours"), candidates[:5])
        retrieve.assert_called_once_with(filters)
        load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
