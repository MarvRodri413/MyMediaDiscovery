"""Regressions for stale editors (EVAL-008) and save interrupts (EVAL-009)."""

import io
import multiprocessing
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent import agent_loop
from user_profile import preferences


def save_from_process(path, field, value, barrier, results):
    settings, revision = preferences.load_preferences_with_revision(path)
    settings[field] = value
    barrier.wait(timeout=5)
    try:
        preferences.save_preferences(path, settings, expected_revision=revision)
    except preferences.PreferenceConflictError:
        results.put("conflict")
    else:
        results.put("saved")


def hold_save_before_replace(path, entered, release):
    settings, revision = preferences.load_preferences_with_revision(path)
    settings["runtime_preference"] = 4
    real_replace = preferences.os.replace

    def paused_replace(source, target):
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError("Test did not release the save")
        real_replace(source, target)

    with patch.object(preferences.os, "replace", side_effect=paused_replace):
        preferences.save_preferences(path, settings, expected_revision=revision)


class PreferenceSaveRegressions(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "preferences.json"

    def assert_resources_released(self):
        # The stable lock file stays in place to avoid races between lock inodes.
        self.assertEqual({item.name for item in self.path.parent.iterdir()},
                         {"preferences.json", "preferences.json.lock"})
        # A subsequent save must acquire a new lock and succeed.
        settings, revision = preferences.load_preferences_with_revision(self.path)
        preferences.save_preferences(self.path, settings, expected_revision=revision)

    def test_stale_disjoint_and_conflicting_edits_are_rejected(self):
        for second_field in ("runtime_preference", "release_freshness"):
            with self.subTest(second_field=second_field):
                if self.path.exists():
                    self.path.unlink()
                first, first_revision = preferences.load_preferences_with_revision(self.path)
                second, second_revision = preferences.load_preferences_with_revision(self.path)
                first["release_freshness"] = 10
                second[second_field] = 2
                preferences.save_preferences(self.path, first, expected_revision=first_revision)
                before = self.path.read_bytes()
                with self.assertRaisesRegex(preferences.PreferenceConflictError, "Reload"):
                    preferences.save_preferences(self.path, second, expected_revision=second_revision)
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(preferences.load_preferences(self.path), first)
                self.assert_resources_released()

    def test_two_processes_saving_same_revision_preserve_one_complete_edit(self):
        context = multiprocessing.get_context("spawn")
        for existing_file in (False, True):
            for second_field in ("runtime_preference", "release_freshness"):
                with self.subTest(existing_file=existing_file, second_field=second_field):
                    if self.path.exists():
                        self.path.unlink()
                    if existing_file:
                        preferences.save_preferences(self.path, preferences.default_preferences())
                    barrier, results = context.Barrier(3), context.Queue()
                    workers = [context.Process(target=save_from_process,
                                               args=(self.path, field, value, barrier, results))
                               for field, value in [("release_freshness", 10), (second_field, 2)]]
                    try:
                        for worker in workers:
                            worker.start()
                        barrier.wait(timeout=5)
                        for worker in workers:
                            worker.join(timeout=5)
                            self.assertEqual(worker.exitcode, 0)
                        self.assertEqual(sorted(results.get(timeout=2) for _ in workers), ["conflict", "saved"])
                    finally:
                        for worker in workers:
                            if worker.is_alive():
                                worker.terminate()
                            worker.join(timeout=5)
                            worker.close()
                        results.close()
                        results.join_thread()
                    first, second = preferences.default_preferences(), preferences.default_preferences()
                    first["release_freshness"], second[second_field] = 10, 2
                    self.assertIn(preferences.load_preferences(self.path), [first, second])
                    self.assert_resources_released()

    def test_save_without_revision_cannot_overwrite_existing_file(self):
        preferences.save_preferences(self.path, preferences.default_preferences())
        before = self.path.read_bytes()
        with self.assertRaises(preferences.PreferenceConflictError):
            preferences.save_preferences(self.path, {**preferences.default_preferences(), "runtime_preference": 10})
        self.assertEqual(self.path.read_bytes(), before)
        self.assert_resources_released()

    def test_active_cross_process_save_is_rejected_without_waiting_for_input(self):
        context = multiprocessing.get_context("spawn")
        entered, release = context.Event(), context.Event()
        worker = context.Process(target=hold_save_before_replace, args=(self.path, entered, release))
        worker.start()
        try:
            self.assertTrue(entered.wait(timeout=5))
            settings, revision = preferences.load_preferences_with_revision(self.path)
            settings["release_freshness"] = 10
            with self.assertRaisesRegex(preferences.PreferenceConflictError, "in progress"):
                preferences.save_preferences(self.path, settings, expected_revision=revision)
            self.assertFalse(self.path.exists())
            release.set()
            worker.join(timeout=5)
            self.assertEqual(worker.exitcode, 0)
        finally:
            release.set()
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=5)
            worker.close()
        settings = preferences.load_preferences(self.path)
        self.assertEqual(settings["runtime_preference"], 4)
        self.assertIsNone(settings["release_freshness"])
        self.assert_resources_released()

    def run_menu(self, answers):
        output = io.StringIO()
        with patch("builtins.input", side_effect=answers), \
                patch.object(agent_loop, "run_preference_menu", side_effect=lambda: preferences.run_preference_menu(self.path)), \
                patch.object(agent_loop, "run") as recommend, redirect_stdout(output):
            status = agent_loop.main(["-p"])
        recommend.assert_not_called()
        self.assertNotIn("Traceback", output.getvalue())
        return status, output.getvalue()

    def test_overlapping_menus_report_conflict_and_keep_first_save(self):
        for second_field in ("runtime_preference", "release_freshness"):
            with self.subTest(second_field=second_field):
                if self.path.exists():
                    self.path.unlink()
                responses = iter(["1", "10", "s"])

                def edit_while_other_menu_saves(prompt):
                    answer = next(responses)
                    if answer == "s":
                        with patch("builtins.input", side_effect=["2" if second_field == "runtime_preference" else "1", "2", "s"]):
                            preferences.run_preference_menu(self.path)
                    return answer

                with patch("builtins.input", side_effect=edit_while_other_menu_saves), \
                        patch.object(agent_loop, "run_preference_menu", side_effect=lambda: preferences.run_preference_menu(self.path)), \
                        redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(agent_loop.main(["-p"]), 1)
                self.assertIn("Reload", output.getvalue())
                expected = preferences.default_preferences()
                expected[second_field] = 2
                self.assertEqual(preferences.load_preferences(self.path), expected)
                self.assert_resources_released()

    def test_interrupt_before_replacement_preserves_file_and_reports_no_save(self):
        preferences.save_preferences(self.path, preferences.default_preferences())
        before = self.path.read_bytes()
        with patch("user_profile.preferences.os.fsync", side_effect=KeyboardInterrupt()):
            status, output = self.run_menu(["1", "10", "s"])
        self.assertEqual(status, 1)
        self.assertIn("Save interrupted", output)
        self.assertIn("Previous settings were preserved", output)
        self.assertNotIn("Cancelled", output)
        self.assertEqual(self.path.read_bytes(), before)
        self.assert_resources_released()

    def test_interrupt_at_replacement_boundary_reports_uncertainty_honestly(self):
        real_replace = preferences.os.replace
        for commit in (False, True):
            with self.subTest(commit=commit):
                if self.path.exists():
                    self.path.unlink()
                preferences.save_preferences(self.path, preferences.default_preferences())

                def interrupted_replace(source, target):
                    if commit:
                        real_replace(source, target)
                    raise KeyboardInterrupt()

                with patch("user_profile.preferences.os.replace", side_effect=interrupted_replace):
                    status, output = self.run_menu(["1", "10", "s"])
                self.assertEqual(status, 1)
                self.assertIn("Save interrupted", output)
                self.assertIn("may already have been saved", output)
                self.assertIn("Reload", output)
                self.assertNotIn("Cancelled", output)
                self.assertNotIn("were not changed", output)
                self.assertEqual(preferences.load_preferences(self.path)["release_freshness"], 10 if commit else None)
                self.assert_resources_released()

    def test_interrupt_after_commit_before_caller_confirmation_reports_uncertainty(self):
        real_save = preferences.save_preferences

        def save_then_interrupt(*args, **kwargs):
            real_save(*args, **kwargs)
            raise KeyboardInterrupt()

        with patch.object(preferences, "save_preferences", side_effect=save_then_interrupt):
            status, output = self.run_menu(["1", "10", "s"])
        self.assertEqual(status, 1)
        self.assertIn("may already have been saved", output)
        self.assertIn("Reload", output)
        self.assertNotIn("were not changed", output)
        self.assertEqual(preferences.load_preferences(self.path)["release_freshness"], 10)
        self.assert_resources_released()

    def test_interrupt_during_success_message_reports_known_commit(self):
        real_print = print

        def interrupted_confirmation(*args, **kwargs):
            if args and str(args[0]).startswith("Preferences saved locally"):
                raise KeyboardInterrupt()
            real_print(*args, **kwargs)

        with patch("builtins.print", side_effect=interrupted_confirmation):
            status, output = self.run_menu(["1", "10", "s"])
        self.assertEqual(status, 1)
        self.assertIn("Preferences were saved.", output)
        self.assertNotIn("may already", output)
        self.assertNotIn("Cancelled", output)
        self.assertEqual(preferences.load_preferences(self.path)["release_freshness"], 10)
        self.assert_resources_released()

    def test_editing_cancellation_still_reports_unchanged_file(self):
        for cancellation in ("c", KeyboardInterrupt(), EOFError()):
            with self.subTest(cancellation=cancellation):
                if self.path.exists():
                    self.path.unlink()
                preferences.save_preferences(self.path, preferences.default_preferences())
                before = self.path.read_bytes()
                status, output = self.run_menu(["1", "10", cancellation])
                self.assertEqual(status, 0)
                self.assertIn("Cancelled. Saved preferences were not changed", output)
                self.assertEqual(self.path.read_bytes(), before)
                self.assert_resources_released()


if __name__ == "__main__":
    unittest.main()
