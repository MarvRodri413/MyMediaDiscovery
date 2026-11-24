"""Request exclusions, unreadable profiles, and malformed records with isolated local storage."""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from agent import agent_loop
from agent.request_context import RequestContext
from agent_tools import media, native_tools
from media_data_sources import local_movie_store as store
from media_data_sources.movie_source import movie_exclusions, get_excluded_movie_ids
from media_data_sources.movielens_dataset_loader import load_movie_links, load_movies, load_ratings
from media_data_sources.tmdb_api_client import MalformedMovieError, MovieSkippedError, TMDBClient, TMDBError
from models import Movie, MovieFilters
from user_profile import preferences
from user_profile.profile_reader import ProfileReadError, load_profile, new_profile, save_profile
from user_profile.record_user_feedback import record_feedback


class MovieExclusionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = self.root / "media.sqlite3"
        self.profile_path = self.root / "profile.json"
        patcher = patch.object(native_tools, "DEFAULT_DB_PATH", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.http = Mock()
        patcher = patch("media_data_sources.tmdb_api_client.requests.Session", return_value=self.http)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.dict("os.environ", {"TMDB_API_KEY": "test-key"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def payload(self, movie_id):
        return {"id": movie_id, "title": f"Movie {movie_id}", "adult": False,
                "runtime": 100, "genre_ids": [27], "release_date": "2020-01-01"}

    def respond(self, payload):
        self.http.get.return_value = Mock(status_code=200)
        self.http.get.return_value.json.return_value = payload

    def test_dislikes_are_excluded_before_local_pagination_without_hiding_cache_metadata(self):
        store.upsert_movies(self.db, [Movie(i, f"Movie {i}", adult=False) for i in range(1, 46)])
        for query in (native_tools.query_local_movies, native_tools.query_local_candidates):
            with movie_exclusions(range(1, 26)):
                result = query()
            self.assertEqual([m["tmdb_id"] for m in result["movies"]], list(range(26, 46)))
            self.assertFalse(result["has_more"])
        self.assertEqual(store.get_local_movie(self.db, 1).tmdb_id, 1)
        self.assertEqual(get_excluded_movie_ids(), set())
        self.http.get.assert_not_called()

    def test_feedback_dislike_then_like_changes_profile_without_database_writes(self):
        movie = Movie(1, "Example", adult=False)
        record_feedback(movie, "disliked", self.profile_path)
        self.assertEqual(load_profile(self.profile_path)["disliked_ids"], [1])
        record_feedback(movie, "liked", self.profile_path)
        self.assertEqual(load_profile(self.profile_path)["disliked_ids"], [])
        self.assertFalse(self.db.exists())

    def test_exclusions_do_not_leak_to_later_requests_after_an_error(self):
        with self.assertRaises(ValueError):
            with movie_exclusions([1]):
                self.assertEqual(get_excluded_movie_ids(), {1})
                raise ValueError("request failed")
        self.assertEqual(get_excluded_movie_ids(), set())
        with movie_exclusions([2]):
            self.assertEqual(get_excluded_movie_ids(), {2})

    def test_old_skip_column_and_reason_table_are_removed_without_losing_metadata(self):
        store.upsert_movies(self.db, [Movie(1, "Existing", adult=False, genre_ids=[27])])
        with closing(sqlite3.connect(self.db)) as connection, connection:
            connection.execute("ALTER TABLE movies ADD COLUMN skip INTEGER NOT NULL DEFAULT 0")
            connection.execute("UPDATE movies SET skip = 1")
            connection.execute("CREATE TABLE movie_skip_reasons (tmdb_id INTEGER, reason TEXT)")
            connection.execute("INSERT INTO movie_skip_reasons VALUES (1, 'disliked')")
            connection.execute("PRAGMA user_version = 2")
        movie = store.get_local_movie(self.db, 1)
        self.assertEqual((movie.title, movie.genre_ids), ("Existing", [27]))
        with closing(sqlite3.connect(self.db)) as connection:
            self.assertNotIn("skip", {row[1] for row in connection.execute("PRAGMA table_info(movies)")})
            self.assertIsNone(connection.execute("SELECT name FROM sqlite_master WHERE name = 'movie_skip_reasons'").fetchone())

    def test_missing_profile_is_normal_but_empty_corrupt_or_unreadable_profile_raises(self):
        self.assertEqual(load_profile(self.profile_path), new_profile())
        for content in ("", "{", "[]", '{"liked_ids": [0]}'):
            self.profile_path.write_text(content)
            with self.subTest(content=content), self.assertRaises(ProfileReadError):
                load_profile(self.profile_path)
            self.assertEqual(self.profile_path.read_text(), content)
        with patch.object(Path, "read_text", side_effect=PermissionError("access denied")):
            with self.assertRaises(ProfileReadError):
                load_profile(self.profile_path)
        self.profile_path.write_bytes(b"\xff")
        with self.assertRaises(ProfileReadError):
            load_profile(self.profile_path)

    def test_unreadable_profile_warns_and_continues_without_overwriting(self):
        store.upsert_movies(self.db, [Movie(i, f"Movie {i}", adult=False) for i in range(1, 12)])
        self.profile_path.write_text("{")
        context = RequestContext("horror movies", {}, preferences.default_preferences())
        output = io.StringIO()
        with patch.object(agent_loop, "load_profile", side_effect=lambda: load_profile(self.profile_path)), \
                patch("agent.request_context.build_request_context", return_value=context), redirect_stdout(output):
            result = agent_loop.run(context.user_request)
        self.assertIn("Warning: Cannot read profile", output.getvalue())
        self.assertEqual(len(result), 5)
        self.assertIn("without learned preferences or saved dislike exclusions", output.getvalue())
        self.assertEqual(self.profile_path.read_text(), "{")
        self.http.get.assert_not_called()

    def test_first_request_excludes_only_dislikes_before_any_enrichment(self):
        profile = {**new_profile(), "liked_ids": [1], "disliked_ids": [2], "not_interested_ids": [3]}
        save_profile(profile, self.profile_path)
        for settings in (preferences.default_preferences(), {**preferences.default_preferences(), "runtime_preference": 8}):
            # Existing exclusions work with either ranking route and a new cache.
            if self.db.exists():
                self.db.unlink()
            calls = []

            def respond(url, **kwargs):
                path = url.split("/3/")[1]
                calls.append(path)
                if path == "discover/movie":
                    data = {"results": [{k: v for k, v in self.payload(i).items() if k != "runtime"}
                                        for i in range(1, 14)], "page": 1, "total_pages": 1}
                else:
                    data = self.payload(int(path.split("/")[1]))
                return Mock(status_code=200, json=Mock(return_value=data))

            self.http.get.side_effect = respond
            context = RequestContext("horror movies under 120 minutes", {"include_genre_ids": [27], "max_runtime_minutes": 120}, settings)
            with patch.object(agent_loop, "load_profile", side_effect=lambda: load_profile(self.profile_path)), \
                    patch("agent.request_context.build_request_context", return_value=context), redirect_stdout(io.StringIO()):
                result = agent_loop.run(context.user_request)
            ids = [m["tmdb_id"] for m in result]
            self.assertEqual(len(ids), 5)
            self.assertIn(1, ids)
            self.assertIn(3, ids)
            self.assertNotIn(2, ids)
            self.assertNotIn("movie/2", calls)
            self.assertNotIn("movie/2/keywords", calls)
            self.assertIsNone(store.get_local_movie(self.db, 2))

    def test_bad_list_records_warn_and_are_excluded_only_for_the_current_request(self):
        store.upsert_movies(self.db, [Movie(2, "Old", adult=False)])
        self.respond({"results": [self.payload(1), {"id": 2}, {"title": "No ID"}, None,
                                   {**self.payload(3), "runtime": "bad"}], "page": 1, "total_pages": 1})
        with movie_exclusions([]):
            result = native_tools.discover_movies(cache=True)
            self.assertEqual([m["tmdb_id"] for m in result["movies"]], [1])
            self.assertTrue(any("4 malformed" in message for message in result["warnings"]))
            self.assertEqual(get_excluded_movie_ids(), {2, 3})
            self.http.get.reset_mock()
            for lookup in (native_tools.get_movie_details, native_tools.get_movie_keywords):
                with self.assertRaises(MovieSkippedError):
                    lookup(2, cache=True)
            self.http.get.assert_not_called()
            self.assertIsNone(native_tools.get_movie_details(2, source="local"))
        self.assertEqual(get_excluded_movie_ids(), set())
        self.assertEqual(store.get_local_movie(self.db, 2).title, "Old")
        self.respond(self.payload(2))
        with movie_exclusions([]):
            self.assertEqual(native_tools.get_movie_details(2, cache=True)["title"], "Movie 2")

    def test_bad_details_exclude_requested_id_only_for_this_request(self):
        for payload in ({**self.payload(1), "id": 99}, {"id": 1}, {**self.payload(1), "runtime": -1}):
            with self.subTest(payload=payload), movie_exclusions([]):
                self.respond(payload)
                with self.assertRaises(MalformedMovieError):
                    native_tools.get_movie_details(1, cache=True)
                self.assertEqual(get_excluded_movie_ids(), {1})
                self.assertFalse(self.db.exists())
        self.assertEqual(get_excluded_movie_ids(), set())

    def test_malformed_pagination_is_still_a_service_error(self):
        client = TMDBClient(api_key="test")
        self.addCleanup(client.close)
        for payload in ({}, {"results": {}, "page": 1, "total_pages": 1},
                        {"results": [], "page": 2, "total_pages": 2}):
            self.respond(payload)
            with self.assertRaises(TMDBError):
                client.discover_movies(MovieFilters())

    def test_one_bad_detail_does_not_stop_other_candidates(self):
        from agent.agent_retrieval import find_movies

        def respond(url, **kwargs):
            path = url.split("/3/")[1]
            if path == "discover/movie":
                data = {"results": [{k: v for k, v in self.payload(i).items() if k != "runtime"}
                                    for i in (1, 2, 3)], "page": 1, "total_pages": 1}
            elif path == "movie/2":
                data = {**self.payload(2), "runtime": "bad"}
            else:
                data = self.payload(int(path.split("/")[1]))
            return Mock(status_code=200, json=Mock(return_value=data))

        self.http.get.side_effect = respond
        for settings in (None, {**preferences.default_preferences(), "runtime_preference": 8}):
            if self.db.exists():
                self.db.unlink()
            with movie_exclusions([]), redirect_stdout(io.StringIO()):
                results = find_movies({"max_runtime_minutes": 120}, preferences=settings)
            self.assertEqual({m["tmdb_id"] for m in results}, {1, 3})
            self.assertEqual(get_excluded_movie_ids(), set())

    def test_invalid_optional_metadata_is_skipped_instead_of_crashing_the_batch(self):
        client = TMDBClient(api_key="test")
        self.addCleanup(client.close)
        for fields in ({"genre_ids": "bad"}, {"genres": [None], "genre_ids": None},
                       {"runtime": float("nan")}, {"runtime": True}, {"adult": 1},
                       {"release_date": "bad"}, {"vote_average": float("inf")},
                       {"vote_count": -1}, {"popularity": -1}):
            self.respond({"results": [{**self.payload(2), **fields}, self.payload(1)], "page": 1, "total_pages": 1})
            with self.subTest(fields=fields):
                result = client.discover_movies(MovieFilters())
                self.assertEqual([m.tmdb_id for m in result.movies], [1])
                self.assertIn(2, client.malformed_movie_ids)

    def test_cli_uses_same_skip_policy(self):
        self.respond({"results": [self.payload(1), self.payload(2), {"id": 3}], "page": 1, "total_pages": 1})
        output = io.StringIO()
        with movie_exclusions([1]), redirect_stdout(output):
            status = media.main(["discover", "--db", str(self.db), "--cache"])
        self.assertEqual(status, 0)
        self.assertEqual([m["tmdb_id"] for m in json.loads(output.getvalue())["data"]["movies"]], [2])
        self.assertEqual(get_excluded_movie_ids(), set())

    def test_csv_truncated_rows_report_file_line_and_field_and_other_loads_can_continue(self):
        cases = [("movies.csv", "movieId,title,genres\n1,Title\n", load_movies, "genres"),
                 ("ratings.csv", "userId,movieId,rating,timestamp\n1,2,4\n", load_ratings, "timestamp"),
                 ("links.csv", "movieId,imdbId,tmdbId\n1,0000001\n", load_movie_links, "tmdbId")]
        errors = []
        for name, content, loader, field in cases:
            (self.root / name).write_text(content)
            try:
                loader(self.root)
            except ValueError as error:
                errors.append(str(error))
                self.assertIn(f"{name} line 2", str(error))
                self.assertIn(field, str(error))
        self.assertEqual(len(errors), 3)
        (self.root / "links.csv").write_text("movieId,imdbId,tmdbId\n1,,\n")
        self.assertEqual(load_movie_links(self.root), {1: {"tmdb_id": None, "imdb_id": None}})

    def test_invalid_csv_numbers_have_context_without_dumping_rows(self):
        for row, field in (("0,1,4,100", "userId"), ("1,-1,4,100", "movieId"),
                           ("1,1,4,-1", "timestamp"), ("1,1,bad,100", "rating")):
            (self.root / "ratings.csv").write_text("userId,movieId,rating,timestamp\n" + row + "\n")
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, f"ratings.csv line 2.*{field}"):
                load_ratings(self.root)


if __name__ == "__main__":
    unittest.main()
