"""SQLite persistence and equivalence with shared candidate-filtering behavior."""

import os
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from media_data_sources.local_movie_store import (
    get_local_movie, initialize_database, query_local_movies, upsert_movies,
)
from media_data_sources.media_filtering_rules import filter_movies
from models import Movie, MovieFilters


class LocalMovieStoreTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "nested" / "media.sqlite3"
        self.movie = Movie(
            tmdb_id=1, title="Example", genre_ids=[18, 35], adult=False,
            release_date="2020-02-29", original_language="en", overview="A story.",
            runtime_minutes=100, vote_average=7, vote_count=100,
            source="tmdb", fetched_at="2026-10-15T00:00:00+00:00",
        )

    def test_keyword_query_on_empty_cache_returns_no_matches(self):
        for field in ("include_keyword_ids", "exclude_keyword_ids"):
            with self.subTest(field=field):
                self.assertEqual(query_local_movies(self.path, MovieFilters(**{field: [2383]})).movies, [])

    def test_initialization_is_repeatable_and_preserves_saved_records(self):
        initialize_database(self.path)
        upsert_movies(self.path, [self.movie])
        initialize_database(self.path)
        self.assertEqual(get_local_movie(self.path, 1), self.movie)

    def test_first_read_creates_storage_and_returns_cache_miss(self):
        self.assertIsNone(get_local_movie(self.path, 123))
        self.assertTrue(self.path.is_file())
        page = query_local_movies(self.path, MovieFilters())
        self.assertEqual(page.movies, [])
        self.assertFalse(page.has_more)
        self.assertEqual(page.source, "local")
        self.assertTrue(page.warnings)

    def test_unknown_and_empty_genres_are_preserved_separately(self):
        unknown = Movie(tmdb_id=2, title="Unknown")
        empty = Movie(tmdb_id=3, title="No genres", genre_ids=[])
        upsert_movies(self.path, [unknown, empty])
        self.assertEqual(get_local_movie(self.path, 2), unknown)
        self.assertEqual(get_local_movie(self.path, 3), empty)

    def test_search_summaries_do_not_erase_existing_details(self):
        upsert_movies(self.path, [self.movie])
        summary = Movie(tmdb_id=1, title="Updated title", vote_average=8)
        upsert_movies(self.path, [summary])
        cached = get_local_movie(self.path, 1)
        self.assertEqual(cached.title, "Updated title")
        self.assertEqual(cached.vote_average, 8)
        self.assertEqual(cached.runtime_minutes, 100)
        self.assertEqual(cached.genre_ids, [18, 35])
        self.assertFalse(cached.adult)
        self.assertEqual(cached.fetched_at, self.movie.fetched_at)

    def test_refresh_replaces_genres_and_preserves_zero_values(self):
        upsert_movies(self.path, [self.movie])
        updated = replace(self.movie, genre_ids=[28, 28], vote_average=0, vote_count=0, adult=True)
        upsert_movies(self.path, [updated])
        cached = get_local_movie(self.path, 1)
        self.assertEqual(cached.genre_ids, [28])
        self.assertEqual(cached.vote_average, 0)
        self.assertEqual(cached.vote_count, 0)
        self.assertTrue(cached.adult)
        upsert_movies(self.path, [replace(updated, genre_ids=[], adult=False)])
        self.assertEqual(get_local_movie(self.path, 1).genre_ids, [])
        self.assertFalse(get_local_movie(self.path, 1).adult)

    def test_batch_updates_roll_back_on_failure(self):
        upsert_movies(self.path, [self.movie])
        invalid = Movie(tmdb_id=2, title=None)
        with self.assertRaises(sqlite3.IntegrityError):
            upsert_movies(self.path, [replace(self.movie, title="Changed", genre_ids=[]), invalid])
        self.assertEqual(get_local_movie(self.path, 1), self.movie)
        self.assertIsNone(get_local_movie(self.path, 2))

    def test_sql_queries_match_shared_filter_semantics(self):
        movies = [
            self.movie,
            replace(self.movie, tmdb_id=2, genre_ids=[28], runtime_minutes=110, vote_count=50),
            Movie(tmdb_id=3, title="Incomplete"),
            replace(self.movie, tmdb_id=4, genre_ids=[], adult=True,
                    original_language="fr", vote_average=0, vote_count=0),
            replace(self.movie, tmdb_id=5, release_date="2020-02-30"),
            replace(self.movie, tmdb_id=6, runtime_minutes=0, genre_ids=None),
        ]
        upsert_movies(self.path, movies)
        criteria = [
            {}, {"include_adult": True},
            {"include_genre_ids": [18, 28]},
            {"include_genre_ids": [18, 35], "genre_match": "all"},
            {"exclude_genre_ids": [35]},
            {"include_genre_ids": [18], "exclude_genre_ids": [35]},
            {"release_date_from": "2020-01-01", "release_date_to": "2020-12-31"},
            {"release_date_from": "2021-01-01"},
            {"max_runtime_minutes": 100},
            {"original_language": "fr", "include_adult": True},
            {"min_vote_average": 0, "min_vote_count": 0, "include_adult": True},
            {"min_vote_average": 7, "min_vote_count": 100},
            {"include_genre_ids": [18, 35], "genre_match": "all",
             "max_runtime_minutes": 100, "original_language": "en",
             "release_date_from": "2020-02-29", "release_date_to": "2020-02-29",
             "min_vote_average": 7, "min_vote_count": 100},
        ]
        for values in criteria:
            with self.subTest(values=values):
                filters = MovieFilters(**values)
                expected = filter_movies(movies, filters).eligible_movies
                actual = query_local_movies(self.path, filters)
                self.assertEqual([m.tmdb_id for m in actual.movies], [m.tmdb_id for m in expected])
                self.assertEqual(actual.applied_filters, filters)
                self.assertFalse(actual.has_more)

    def test_title_search_uses_literal_substrings_and_parameters(self):
        movies = [self.movie, replace(self.movie, tmdb_id=2, title="100%_Movie")]
        upsert_movies(self.path, movies)
        self.assertEqual(query_local_movies(self.path, MovieFilters(), title="EXAMP").movies,
                         [self.movie])
        result = query_local_movies(self.path, MovieFilters(), title="%_")
        self.assertEqual([m.tmdb_id for m in result.movies], [2])
        self.assertEqual(query_local_movies(self.path, MovieFilters(), title="' OR 1=1 --").movies, [])
        self.assertEqual(get_local_movie(self.path, 1), self.movie)

    def test_pagination_counts_eligible_records_and_orders_by_id(self):
        movies = [replace(self.movie, tmdb_id=i) for i in range(1, 26)]
        movies.insert(0, replace(self.movie, tmdb_id=0, release_date="2020-02-30"))
        upsert_movies(self.path, reversed(movies))
        filters = MovieFilters(release_date_from="2020-01-01", release_date_to="2020-12-31")
        first = query_local_movies(self.path, filters)
        second = query_local_movies(self.path, filters, page=2)
        third = query_local_movies(self.path, filters, page=3)
        self.assertEqual([m.tmdb_id for m in first.movies], list(range(1, 21)))
        self.assertTrue(first.has_more)
        self.assertEqual([m.tmdb_id for m in second.movies], list(range(21, 26)))
        self.assertFalse(second.has_more)
        self.assertEqual(third.movies, [])
        self.assertFalse(third.has_more)
        self.assertEqual(first.movies[0].source, "tmdb")

    def test_relative_paths_are_independent_of_working_directory(self):
        other = self.root / "elsewhere"
        other.mkdir()
        previous = Path.cwd()
        try:
            os.chdir(other)
            with patch("media_data_sources.local_movie_store.PROJECT_ROOT", self.root):
                upsert_movies("cache/movies.sqlite3", [self.movie])
                self.assertEqual(get_local_movie("cache/movies.sqlite3", 1), self.movie)
        finally:
            os.chdir(previous)
        self.assertTrue((self.root / "cache" / "movies.sqlite3").is_file())
        self.assertFalse((other / "cache").exists())

    def test_invalid_pagination_and_title_fail_before_creating_database(self):
        for page in (0, -1, True, 1.5):
            with self.subTest(page=page), self.assertRaises(ValueError):
                query_local_movies(self.path, MovieFilters(), page=page)
        with self.assertRaises(ValueError):
            query_local_movies(self.path, MovieFilters(), title=" ")
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
