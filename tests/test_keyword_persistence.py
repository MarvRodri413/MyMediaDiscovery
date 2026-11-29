"""Keyword migration, atomic persistence, and offline filter behavior."""

import sqlite3
import threading
import tempfile
import unittest
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from agent_tools import native_tools
from media_data_sources import local_movie_store as store
from media_data_sources.media_filtering_rules import filter_movies
from models import Keyword, Movie, MovieFilters, MovieKeywords


class KeywordPersistenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "movies.sqlite3"
        self.movie = Movie(tmdb_id=1, title="Example", genre_ids=[18, 35], adult=False)

    def make_legacy_database(self):
        with closing(sqlite3.connect(self.path)) as connection:
            connection.executescript("""
                CREATE TABLE movies (
                    tmdb_id INTEGER PRIMARY KEY, title TEXT NOT NULL, release_date TEXT,
                    genres_known INTEGER NOT NULL, original_language TEXT, overview TEXT,
                    adult INTEGER, runtime_minutes INTEGER, vote_average REAL,
                    vote_count INTEGER, source TEXT, fetched_at TEXT
                );
                CREATE TABLE movie_genres (
                    tmdb_id INTEGER NOT NULL REFERENCES movies(tmdb_id), genre_id INTEGER NOT NULL,
                    PRIMARY KEY (tmdb_id, genre_id)
                );
                INSERT INTO movies (tmdb_id, title, genres_known, adult) VALUES (1, 'Example', 1, 0);
                INSERT INTO movie_genres VALUES (1, 18), (1, 35);
            """)

    def test_legacy_cache_migrates_without_losing_movies_or_genres(self):
        self.make_legacy_database()
        store.initialize_database(self.path)
        self.assertEqual(store.get_local_movie(self.path, 1), self.movie)
        store.replace_movie_keywords(self.path, MovieKeywords(1, [Keyword(2383, "feminism")], "snapshot"))
        store.initialize_database(self.path)
        self.assertEqual(store.get_local_movie(self.path, 1).keyword_ids, [2383])
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(connection.execute("SELECT keywords_fetched_at FROM movies").fetchone()[0], "snapshot")

    def test_failed_migration_rolls_back_schema_changes(self):
        self.make_legacy_database()
        migrate = store._migrate

        def fail_after_migration(connection):
            migrate(connection)
            raise sqlite3.OperationalError("migration write failure")

        with patch.object(store, "_migrate", side_effect=fail_after_migration):
            with self.assertRaises(sqlite3.OperationalError):
                store.initialize_database(self.path)
        with closing(sqlite3.connect(self.path)) as connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(movies)")}
            self.assertNotIn("keywords_known", columns)
            self.assertNotIn("popularity", columns)
            self.assertEqual(connection.execute("SELECT title FROM movies").fetchone()[0], "Example")
            self.assertIsNone(connection.execute("SELECT name FROM sqlite_master WHERE name = 'keywords'").fetchone())
        store.initialize_database(self.path)
        self.assertEqual(store.get_local_movie(self.path, 1), self.movie)

    def test_unfetched_empty_and_populated_keywords_round_trip(self):
        movies = [self.movie, replace(self.movie, tmdb_id=2, keyword_ids=[]),
                  replace(self.movie, tmdb_id=3, keyword_ids=[11001, 2383, 2383])]
        store.upsert_movies(self.path, movies)
        self.assertIsNone(store.get_local_movie_keywords(self.path, 1))
        self.assertEqual(store.get_local_movie_keywords(self.path, 2), [])
        self.assertEqual(store.get_local_movie_keywords(self.path, 3), [2383, 11001])
        self.assertIsNone(store.get_local_movie_keywords(self.path, 999))
        self.assertEqual(store.get_local_movie(self.path, 3).keyword_ids, [2383, 11001])

    def test_fetched_keyword_names_replace_ids_and_empty_snapshot_clears_tags(self):
        store.upsert_movies(self.path, [replace(self.movie, keyword_ids=[11001])])
        store.upsert_keywords(self.path, [Keyword(11001, "religion")])
        snapshot = MovieKeywords(1, [Keyword(2383, "feminism")], "keyword-time")
        store.replace_movie_keywords(self.path, snapshot)
        store.upsert_movies(self.path, [Movie(1, "Refreshed summary")])
        self.assertEqual(store.get_local_movie_keywords(self.path, 1), [2383])
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertEqual(connection.execute("SELECT name FROM keywords WHERE keyword_id = 2383").fetchone()[0], "feminism")
            self.assertEqual(connection.execute("SELECT keywords_fetched_at FROM movies").fetchone()[0], "keyword-time")
        store.replace_movie_keywords(self.path, MovieKeywords(1, [], "empty-time"))
        store.upsert_movies(self.path, [Movie(1, "Another summary")])
        self.assertEqual(store.get_local_movie_keywords(self.path, 1), [])

    def test_missing_parent_movie_is_not_fabricated(self):
        with self.assertRaisesRegex(ValueError, "Cache the movie details"):
            store.replace_movie_keywords(self.path, MovieKeywords(1, [Keyword(2383, "feminism")], "time"))
        self.assertIsNone(store.get_local_movie(self.path, 1))

    def test_batch_rollback_restores_keyword_associations_and_catalog(self):
        original = replace(self.movie, keyword_ids=[2383])
        store.upsert_movies(self.path, [original])
        with self.assertRaises(sqlite3.IntegrityError):
            store.upsert_movies(self.path, [replace(original, keyword_ids=[99999]), Movie(2, None)])
        self.assertEqual(store.get_local_movie(self.path, 1), original)
        with closing(sqlite3.connect(self.path)) as connection:
            self.assertIsNone(connection.execute("SELECT keyword_id FROM keywords WHERE keyword_id = 99999").fetchone())

    def test_keyword_write_failure_restores_old_snapshot_and_closes_connection(self):
        store.upsert_movies(self.path, [self.movie])
        original = MovieKeywords(1, [Keyword(2383, "feminism")], "original")
        store.replace_movie_keywords(self.path, original)
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("""CREATE TRIGGER reject_keyword BEFORE INSERT ON movie_keywords
                WHEN NEW.keyword_id = 99999 BEGIN SELECT RAISE(ABORT, 'write failure'); END""")
        connections = []
        connect = sqlite3.connect

        def track_connection(path, **kwargs):
            connection = connect(path, **kwargs)
            connections.append(connection)
            return connection

        with patch.object(store.sqlite3, "connect", side_effect=track_connection):
            with self.assertRaises(sqlite3.IntegrityError):
                store.replace_movie_keywords(self.path, MovieKeywords(1, [Keyword(99999, "new")], "new"))
        with self.assertRaises(sqlite3.ProgrammingError):
            connections[0].execute("SELECT 1")
        self.assertEqual(store.get_local_movie_keywords(self.path, 1), [2383])
        with closing(connect(self.path)) as connection:
            self.assertEqual(connection.execute("SELECT keywords_fetched_at FROM movies").fetchone()[0], "original")
            self.assertIsNone(connection.execute("SELECT name FROM keywords WHERE keyword_id = 99999").fetchone())

    def test_locked_database_releases_connection_and_preserves_cache(self):
        store.upsert_movies(self.path, [replace(self.movie, keyword_ids=[2383])])
        connect = sqlite3.connect
        connections = []

        def connect_without_wait(path, **kwargs):
            connection = connect(path, timeout=0)
            connections.append(connection)
            return connection

        with closing(connect(self.path)) as locker:
            locker.execute("BEGIN IMMEDIATE")
            with patch.object(store.sqlite3, "connect", side_effect=connect_without_wait):
                with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                    store.replace_movie_keywords(self.path, MovieKeywords(1, [Keyword(11001, "religion")], "new"))
            locker.rollback()
        for connection in connections:
            with self.assertRaises(sqlite3.ProgrammingError):
                connection.execute("SELECT 1")
        self.assertEqual(store.get_local_movie_keywords(self.path, 1), [2383])

    def test_initialized_cache_reads_do_not_require_a_write_lock(self):
        store.upsert_movies(self.path, [self.movie])
        with closing(sqlite3.connect(self.path)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("UPDATE movies SET title = 'Uncommitted' WHERE tmdb_id = 1")
            with patch.object(store, "SQLITE_TIMEOUT_SECONDS", 0), \
                    patch.object(store, "_migrate", side_effect=AssertionError("read must not migrate")):
                self.assertEqual(store.get_local_movie(self.path, 1), self.movie)
                self.assertEqual(store.query_local_movies(self.path, MovieFilters()).movies, [self.movie])
            writer.rollback()
        self.assertEqual(store.get_local_movie(self.path, 1), self.movie)

    def test_two_connections_serialize_migration_of_the_same_legacy_database(self):
        self.make_legacy_database()
        connect, migrate = sqlite3.connect, store._migrate
        opened = threading.Barrier(2)
        both_reserving = threading.Event()
        lock = threading.Lock()
        begins = []

        def simultaneous_connection(path, **kwargs):
            connection = connect(path, **kwargs)

            def trace(statement):
                if statement == "BEGIN IMMEDIATE":
                    with lock:
                        begins.append(statement)
                        if len(begins) == 2:
                            both_reserving.set()

            connection.set_trace_callback(trace)
            opened.wait(timeout=2)
            return connection

        def overlapping_migration(connection):
            # Hold the first writer until the second connection attempts its
            # reservation. The second must wait, then inspect the migrated schema.
            self.assertTrue(both_reserving.wait(timeout=2))
            migrate(connection)

        with patch.object(store.sqlite3, "connect", side_effect=simultaneous_connection), \
                patch.object(store, "_migrate", side_effect=overlapping_migration), \
                ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(store.get_local_movie, self.path, 1) for _ in range(2)]
            self.assertEqual([future.result(timeout=5) for future in futures], [self.movie, self.movie])
        with closing(connect(self.path)) as connection:
            columns = [row[1] for row in connection.execute("PRAGMA table_info(movies)")]
            self.assertEqual(columns.count("keywords_known"), 1)
            self.assertEqual(columns.count("keywords_fetched_at"), 1)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM movies").fetchone()[0], 1)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM movie_genres").fetchone()[0], 2)
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_local_keyword_filters_match_shared_checks_without_tmdb(self):
        movies = [self.movie, replace(self.movie, tmdb_id=2, keyword_ids=[]),
                  replace(self.movie, tmdb_id=3, keyword_ids=[2383]),
                  replace(self.movie, tmdb_id=4, keyword_ids=[11001]),
                  replace(self.movie, tmdb_id=5, keyword_ids=[2383, 11001]),
                  replace(self.movie, tmdb_id=6, genre_ids=[28], keyword_ids=[2383])]
        store.upsert_movies(self.path, movies)
        criteria = [{}, {"include_keyword_ids": [2383, 11001]},
                    {"include_keyword_ids": [2383, 11001], "keyword_match": "all"},
                    {"exclude_keyword_ids": [2383]},
                    {"include_keyword_ids": [2383, 11001], "exclude_keyword_ids": [2383]},
                    {"include_genre_ids": [18, 35], "genre_match": "all",
                     "include_keyword_ids": [2383, 11001], "keyword_match": "any"},
                    {"include_genre_ids": [18, 28], "genre_match": "any",
                     "include_keyword_ids": [2383, 11001], "keyword_match": "all"}]
        with patch.object(native_tools, "DEFAULT_DB_PATH", self.path), patch.object(native_tools, "TMDBClient") as api:
            for values in criteria:
                with self.subTest(values=values):
                    expected = filter_movies(movies, MovieFilters(**values)).eligible_movies
                    actual = native_tools.execute_tool("query_local_movies", values)
                    self.assertEqual([movie["tmdb_id"] for movie in actual["movies"]], [movie.tmdb_id for movie in expected])
            api.assert_not_called()
        result = native_tools.execute_tool("filter_movies", {
            "movies": [{"tmdb_id": 1, "title": "Unknown", "adult": False},
                       {"tmdb_id": 2, "title": "Empty", "adult": False, "keyword_ids": []}],
            "exclude_keyword_ids": [2383],
        })
        self.assertEqual([movie["tmdb_id"] for movie in result["eligible_movies"]], [2])
        self.assertEqual(result["rejected_movies"][0]["reasons"], ["missing_keywords"])

    def test_local_keyword_pagination_counts_eligible_movies(self):
        store.upsert_movies(self.path, [replace(self.movie, tmdb_id=value, keyword_ids=[2383])
                                       for value in range(1, 26)])
        filters = MovieFilters(include_keyword_ids=[2383])
        self.assertTrue(store.query_local_movies(self.path, filters).has_more)
        page = store.query_local_movies(self.path, filters, page=2)
        self.assertEqual([movie.tmdb_id for movie in page.movies], list(range(21, 26)))
        self.assertFalse(page.has_more)


if __name__ == "__main__":
    unittest.main()
