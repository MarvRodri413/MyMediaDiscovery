"""The local web page's API: profile picking, saved-profile vs blank-user results, and safe handling of bad input."""

import io
import json
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from user_profile.profile_reader import load_profile
from web import server

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = PROJECT_ROOT / "sample_profiles"

# Horror comes first in retrieval order, so a profile that dislikes horror/likes comedy must reorder it.
CANDIDATES = [
    {"tmdb_id": 1004, "title": "Scary Night", "genre_ids": [27], "vote_average": 7.0, "vote_count": 900,
     "runtime_minutes": 100, "original_language": "en", "release_date": "2010-01-01"},
    {"tmdb_id": 1003, "title": "Family Laughs", "genre_ids": [35, 10751], "vote_average": 7.0, "vote_count": 900,
     "runtime_minutes": 92, "original_language": "en", "release_date": "2010-01-01"},
    {"tmdb_id": 1001, "title": "Mob Story", "genre_ids": [80, 18], "vote_average": 7.0, "vote_count": 900,
     "runtime_minutes": 158, "original_language": "en", "release_date": "2010-01-01"},
]


class WebServerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.samples = self.root / "samples"
        shutil.copytree(SAMPLES, self.samples)
        self.app = server.App(self.samples, self.root / "sessions")
        self.httpd = server.make_server("127.0.0.1", 0, self.app)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        for patcher in (
            patch("agent.agent_filters.get_filters_from_model", return_value={}),
            patch("user_display.user_display.find_movies", side_effect=lambda *a, **k: [dict(m) for m in CANDIDATES]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def call(self, path, body=None, raw=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        request = urllib.request.Request(self.base + path, data=data,
                                         headers={"Content-Type": "application/json"} if data is not None else {})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def titles(self, profile, request="any movie"):
        status, result = self.call("/api/recommend", {"profile": profile, "request": request})
        self.assertEqual(status, 200, result)
        return [item["title"] for item in result["items"]], result

    def test_page_and_profile_list_include_new_and_every_sample(self):
        with urllib.request.urlopen(self.base + "/") as response:
            self.assertIn(b"MyMediaDiscovery", response.read())
        status, result = self.call("/api/profiles")
        self.assertEqual(status, 200)
        self.assertEqual([p["id"] for p in result["profiles"]],
                         ["new", "comedy_family", "crime_drama", "scifi_action"])
        new = result["profiles"][0]
        self.assertEqual((new["likes"], new["dislikes"], new["reactions"]), (0, 0, 0))

    def test_new_user_keeps_retrieval_order_and_saved_profiles_reorder_it(self):
        titles, result = self.titles("new")
        self.assertEqual(titles, ["Scary Night", "Family Laughs", "Mob Story"])
        self.assertIn("retrieval order", result["ranking_mode"].lower())
        self.assertTrue(all(item["fit_percent"] is None for item in result["items"]))
        titles, result = self.titles("comedy_family")
        self.assertEqual(titles[0], "Family Laughs")
        self.assertNotEqual(titles, ["Scary Night", "Family Laughs", "Mob Story"])
        self.assertTrue(all(isinstance(item["fit_percent"], int) for item in result["items"]))
        self.assertEqual(self.titles("crime_drama")[0][0], "Mob Story")

    def test_sample_files_never_change_and_reactions_reset_with_the_session(self):
        before = (self.samples / "comedy_family.json").read_bytes()
        self.titles("comedy_family")
        status, _ = self.call("/api/feedback", {"profile": "comedy_family", "movie_id": 1004, "action": "disliked"})
        self.assertEqual(status, 200)
        session = load_profile(self.app.session_profile_path("comedy_family"))
        self.assertIn(1004, session["disliked_ids"])
        self.assertEqual((self.samples / "comedy_family.json").read_bytes(), before)
        self.call("/api/session", {"profile": "comedy_family"})
        self.assertNotIn(1004, load_profile(self.app.session_profile_path("comedy_family"))["disliked_ids"])

    def test_bad_profile_ids_and_paths_are_rejected(self):
        for profile in ("../secret", "comedy_family.json", "", None, 5, "NEW"):
            with self.subTest(profile=profile):
                status, result = self.call("/api/session", {"profile": profile})
                self.assertEqual(status, 400)
                self.assertIn("error", result)
        self.assertFalse((self.root / "secret.json").exists())

    def test_bad_requests_get_clear_errors_not_crashes(self):
        cases = [
            ("/api/recommend", {"profile": "new", "request": "   "}),
            ("/api/recommend", {"profile": "new", "request": "x" * 501}),
            ("/api/recommend", {"profile": "new", "request": 5}),
            ("/api/feedback", {"profile": "new", "movie_id": "1004", "action": "liked"}),
            ("/api/feedback", {"profile": "new", "movie_id": 1004, "action": "loved"}),
            ("/api/feedback", {"profile": "new", "movie_id": 1004, "action": "liked"}),  # never searched
        ]
        for path, body in cases:
            with self.subTest(body=body):
                status, result = self.call(path, body)
                self.assertEqual(status, 400)
                self.assertIn("error", result)
        for raw in (b"not json", b"[]", b""):
            with self.subTest(raw=raw):
                self.assertEqual(self.call("/api/session", raw=raw)[0], 400)
        self.assertEqual(self.call("/api/nothing", {"a": 1})[0], 404)
        self.assertEqual(self.call("/api/nothing")[0], 404)

    def test_blocked_request_is_a_400_with_the_guardrail_message(self):
        status, result = self.call("/api/recommend", {"profile": "new", "request": "show me porn"})
        self.assertEqual(status, 400)
        self.assertIn("safety guardrail", result["error"])

    def test_unexpected_failures_do_not_leak_details(self):
        with patch("user_display.user_display.find_movies", side_effect=RuntimeError("secret-api-key")), \
                patch.object(self.httpd, "handle_error"), redirect_stderr(io.StringIO()):
            status, result = self.call("/api/recommend", {"profile": "new", "request": "movies"})
        self.assertEqual(status, 500)
        self.assertNotIn("secret-api-key", json.dumps(result))

    def test_ollama_or_tmdb_failure_message_reaches_the_page(self):
        from agent.errors import AgentError
        with patch("user_display.user_display.find_movies", side_effect=AgentError("TMDB request failed; retry")):
            status, result = self.call("/api/recommend", {"profile": "new", "request": "movies"})
        self.assertEqual(status, 400)
        self.assertIn("retry", result["error"])


if __name__ == "__main__":
    unittest.main()