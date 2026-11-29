"""Startup without Unix modules and the Windows save-lock integration."""

import errno
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from user_profile import preferences


class StartupPortabilityTests(unittest.TestCase):
    def run_without_fcntl(self, script):
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import sys\nsys.modules['fcntl'] = None\n" + script],
            text=True, capture_output=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stdout + result.stderr)
        return result.stdout

    def test_agent_import_does_not_require_fcntl(self):
        self.run_without_fcntl("from agent import agent_loop\n")

    def test_help_starts_without_fcntl(self):
        output = self.run_without_fcntl("""
import runpy
sys.argv = ['agent.agent_loop', '--help']
runpy.run_module('agent.agent_loop', run_name='__main__')
""")
        self.assertIn("--preferences", output)

    def test_ordinary_movie_request_without_fcntl(self):
        output = self.run_without_fcntl("""
from unittest.mock import patch
from agent import agent_loop
from user_profile import preferences
movie = {'title': 'Example', 'release_date': '2020-01-01', 'runtime_minutes': 90}
with patch('agent.agent_filters.get_filters_from_model', return_value={'include_genre_ids': [80]}), \
     patch.object(preferences, 'load_preferences', return_value=preferences.default_preferences()), \
     patch('agent.agent_retrieval.find_movies', return_value=[movie]) as retrieve:
    assert agent_loop.main(['crime movies']) == 0
    retrieve.assert_called_once_with({'include_genre_ids': [80]})
""")
        self.assertIn("Example - 2020-01-01 - 90 min", output)

    @unittest.skipUnless(sys.platform == "win32", "Native Windows is unavailable on this host")
    def test_native_windows_preference_saves_without_fcntl(self):
        self.run_without_fcntl("""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from user_profile import preferences
with TemporaryDirectory() as directory:
    path = Path(directory) / 'preferences.json'
    with patch('builtins.input', side_effect=['2', '2', 's']):
        preferences.run_preference_menu(path)
    settings, revision = preferences.load_preferences_with_revision(path)
    assert settings['runtime_preference'] == 2
    settings['runtime_preference'] = 8
    preferences.save_preferences(path, settings, expected_revision=revision)
    assert preferences.load_preferences(path)['runtime_preference'] == 8
    try:
        preferences.save_preferences(path, settings, expected_revision=revision)
    except preferences.PreferenceConflictError:
        pass
    else:
        raise AssertionError('A stale Windows save was accepted')
    assert {p.name for p in path.parent.iterdir()} == {'preferences.json', 'preferences.json.lock'}
""")


class WindowsBackendTests(unittest.TestCase):
    """Exercise Windows dispatch/error handling with a mocked CRT, not a Windows OS."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "preferences.json"
        self.crt = SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=Mock())
        for backend_patch in (patch.object(preferences.sys, "platform", "win32"),
                              patch.dict(sys.modules, {"fcntl": None, "msvcrt": self.crt})):
            backend_patch.start()
            self.addCleanup(backend_patch.stop)

    def assert_closed(self):
        descriptor = self.crt.locking.call_args_list[0].args[0]
        with self.assertRaises(OSError):
            os.fstat(descriptor)

    def test_windows_save_and_revision_check_without_fcntl(self):
        sidecar = self.path.with_name("preferences.json.lock")
        sidecar.write_bytes(b"existing coordination file")
        positions = []
        self.crt.locking.side_effect = lambda fd, mode, count: positions.append(os.lseek(fd, 0, os.SEEK_CUR))
        preferences.save_preferences(self.path, preferences.default_preferences())
        settings, revision = preferences.load_preferences_with_revision(self.path)
        settings["runtime_preference"] = 8
        preferences.save_preferences(self.path, settings, expected_revision=revision)
        before = self.path.read_bytes()
        with self.assertRaises(preferences.PreferenceConflictError):
            preferences.save_preferences(self.path, settings, expected_revision=revision)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(preferences.load_preferences(self.path)["runtime_preference"], 8)
        self.assertEqual(positions, [0] * 6)
        self.assertEqual([(call.args[1], call.args[2]) for call in self.crt.locking.call_args_list],
                         [(self.crt.LK_NBLCK, 1), (self.crt.LK_UNLCK, 1)] * 3)
        self.assertEqual(sidecar.read_bytes(), b"existing coordination file")
        self.assert_closed()

    def test_windows_contention_is_distinct_from_other_lock_errors(self):
        for code in (errno.EACCES, errno.EAGAIN, errno.EBADF):
            with self.subTest(code=code):
                self.crt.locking.reset_mock()
                self.crt.locking.side_effect = OSError(code, "lock failure")
                with self.assertRaises(preferences.PreferencesError) as caught:
                    preferences.save_preferences(self.path, preferences.default_preferences())
                self.assertEqual(isinstance(caught.exception, preferences.PreferenceConflictError),
                                 code in (errno.EACCES, errno.EAGAIN))
                self.crt.locking.assert_called_once()
                self.assertFalse(self.path.exists())
                self.assert_closed()

    def test_windows_unlock_and_close_on_interrupted_replacement(self):
        real_replace = preferences.os.replace

        def replace_then_interrupt(source, target):
            real_replace(source, target)
            raise KeyboardInterrupt()

        settings = {**preferences.default_preferences(), "runtime_preference": 8}
        with patch.object(preferences.os, "replace", side_effect=replace_then_interrupt):
            with self.assertRaisesRegex(preferences.PreferencesError, "may already have been saved"):
                preferences.save_preferences(self.path, settings)
        self.assertEqual(preferences.load_preferences(self.path), settings)
        self.assertEqual([call.args[1] for call in self.crt.locking.call_args_list],
                         [self.crt.LK_NBLCK, self.crt.LK_UNLCK])
        self.assertEqual({p.name for p in self.path.parent.iterdir()},
                         {"preferences.json", "preferences.json.lock"})
        self.assert_closed()

    def test_windows_unlock_failure_closes_descriptor_and_reports_committed_save(self):
        self.crt.locking.side_effect = [None, OSError(errno.EIO, "unlock failure")]
        with self.assertRaisesRegex(preferences.PreferencesError, "Preferences were saved"):
            preferences.save_preferences(self.path, preferences.default_preferences())
        self.assertEqual(preferences.load_preferences(self.path), preferences.default_preferences())
        self.assert_closed()


if __name__ == "__main__":
    unittest.main()
