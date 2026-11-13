"""Popularity serialization and incomplete candidate queries preserve cache contracts."""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

from jsonschema import ValidationError

from agent_tools import media, native_tools
from media_data_sources import local_movie_store as store
from media_data_sources.media_filtering_rules import filter_movies
from media_data_sources.tmdb_api_client import TMDBClient, TMDBError
from models import Movie, MovieFilters


class PopularityAndCandidateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "media.sqlite3"
        self.movie = Movie(1, "Example", adult=False, genre_ids=[18], keyword_ids=[2383],
                           runtime_minutes=100, release_date="2020-01-01", original_language="en",
                           vote_average=7, vote_count=100, popularity=12.5)

    def test_popularity_round_trip_none_refresh_zero_and_rollback(self):
        store.upsert_movies(self.db, [self.movie])
        store.upsert_movies(self.db, [Movie(1, "Summary")])
        self.assertEqual(store.get_local_movie(self.db, 1).popularity, 12.5)
        self.assertEqual(store.get_local_movie(self.db, 1).keyword_ids, [2383])
        store.upsert_movies(self.db, [replace(self.movie, popularity=0)])
        self.assertEqual(store.get_local_movie(self.db, 1).popularity, 0)
        with self.assertRaises(sqlite3.IntegrityError):
            store.upsert_movies(self.db, [replace(self.movie, popularity=100), Movie(2, None)])
        self.assertEqual(store.get_local_movie(self.db, 1).popularity, 0)
        store.initialize_database(self.db)
        with closing(sqlite3.connect(self.db)) as connection:
            self.assertEqual([row[1] for row in connection.execute("PRAGMA table_info(movies)")].count("popularity"), 1)

    def test_large_finite_integer_popularity_binds_as_real(self):
        store.upsert_movies(self.db, [replace(self.movie, popularity=2 ** 65)])
        self.assertEqual(store.get_local_movie(self.db, 1).popularity, float(2 ** 65))

    def test_mutated_popularity_is_rejected_without_replacing_known_data(self):
        store.upsert_movies(self.db, [self.movie])
        self.movie.popularity = "12.5"
        with self.assertRaises(ValueError):
            store.upsert_movies(self.db, [self.movie])
        self.assertEqual(store.get_local_movie(self.db, 1).popularity, 12.5)

    def test_popularity_round_trips_through_cli_and_native_filtering(self):
        payload = [asdict(self.movie)]
        expected = native_tools.execute_tool("filter_movies", {"movies": payload})
        output = io.StringIO()
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), redirect_stdout(output):
            self.assertEqual(media.main(["filter", "--input", "-"]), 0)
        self.assertEqual(json.loads(output.getvalue())["data"], expected)
        self.assertEqual(expected["eligible_movies"][0]["popularity"], 12.5)

    def test_invalid_popularity_rejected_across_interfaces(self):
        for value in (True, "private-invalid-score", -1, float("nan"), float("inf"), {}, 2 ** 2000):
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaises(ValueError):
                    replace(self.movie, popularity=value)
                payload = {**asdict(self.movie), "popularity": value}
                with self.assertRaises((ValidationError, ValueError)):
                    native_tools.execute_tool("filter_movies", {"movies": [payload]})
                output = io.StringIO()
                with patch("sys.stdin", io.StringIO(json.dumps([payload]))), redirect_stdout(output):
                    self.assertEqual(media.main(["filter", "--input", "-"]), 2)
                self.assertFalse(json.loads(output.getvalue())["ok"])

    def test_tmdb_normalizes_popularity_or_reports_safe_service_error(self):
        with patch("media_data_sources.tmdb_api_client.requests.Session") as session:
            response = Mock(status_code=200)
            session.return_value.get.return_value = response
            with closing(TMDBClient(api_key="private-key")) as client:
                for value in (None, 0, 12.5):
                    response.json.return_value = {"id": 1, "title": "Example", "popularity": value}
                    self.assertEqual(client.get_movie_details(1).popularity, value)
                for value in (True, -1, "private-payload", float("inf"), 2 ** 2000):
                    response.json.return_value = {"id": 1, "title": "Example", "popularity": value}
                    with self.assertRaises(TMDBError) as caught:
                        client.get_movie_details(1)
                    self.assertNotIn("private", str(caught.exception))
            session.return_value.close.assert_called_once()

    def test_candidate_query_keeps_unknowns_but_rejects_known_mismatches(self):
        cases = [
            ({}, {"adult": True}),
            ({"include_genre_ids": [18]}, {"genre_ids": []}),
            ({"exclude_genre_ids": [27]}, {"genre_ids": [27]}),
            ({"include_keyword_ids": [2383]}, {"keyword_ids": []}),
            ({"exclude_keyword_ids": [11001]}, {"keyword_ids": [11001]}),
            ({"max_runtime_minutes": 120}, {"runtime_minutes": 200}),
            ({"release_date_from": "2020-01-01"}, {"release_date": "2010-01-01"}),
            ({"original_language": "en"}, {"original_language": "fr"}),
            ({"min_vote_average": 7}, {"vote_average": 6}),
            ({"min_vote_count": 50}, {"vote_count": 10}),
            ({"include_genre_ids": [18, 35], "genre_match": "any"}, {"genre_ids": [27]}),
            ({"include_keyword_ids": [2383, 11001], "keyword_match": "any"}, {"keyword_ids": [7]}),
        ]
        for index, (values, mismatch) in enumerate(cases):
            with self.subTest(filters=values):
                db = self.db.with_name(f"case-{index}.sqlite3")
                store.upsert_movies(db, [self.movie, Movie(2, "Unknown"), replace(self.movie, tmdb_id=3, **mismatch)])
                filters = MovieFilters(**values)
                candidates = store.query_local_candidates(db, filters).movies
                self.assertEqual([movie.tmdb_id for movie in candidates], [1, 2])
                self.assertEqual([movie.tmdb_id for movie in filter_movies(candidates, filters).eligible_movies], [1])
                self.assertEqual([movie.tmdb_id for movie in store.query_local_movies(db, filters).movies], [1])

    def test_candidate_genre_and_keyword_modes_remain_independent(self):
        good = replace(self.movie, genre_ids=[18, 35])
        store.upsert_movies(self.db, [good, replace(good, tmdb_id=2, genre_ids=[18]),
                                     replace(good, tmdb_id=3, keyword_ids=[11001]), Movie(4, "Unknown")])
        filters = MovieFilters(include_genre_ids=[18, 35], genre_match="all",
                               include_keyword_ids=[2383, 11001], keyword_match="any", exclude_keyword_ids=[11001])
        candidates = store.query_local_candidates(self.db, filters).movies
        self.assertEqual([movie.tmdb_id for movie in candidates], [1, 4])
        self.assertEqual([movie.tmdb_id for movie in filter_movies(candidates, filters).eligible_movies], [1])


if __name__ == "__main__":
    unittest.main()
