"""TMDB contract and integration checks using mocked HTTP responses."""

import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from media_data_sources.media_filtering_rules import filter_movies
from media_data_sources.tmdb_api_client import TMDBClient, TMDBError
from models import MovieFilters


class TMDBClientTests(unittest.TestCase):
    def setUp(self):
        session_patch = patch("media_data_sources.tmdb_api_client.requests.Session")
        self.http = session_patch.start().return_value
        self.addCleanup(session_patch.stop)
        self.client = TMDBClient(api_key="fake-test-key")
        self.addCleanup(self.client.close)
        self.summary = {
            "id": 1, "title": "Example", "genre_ids": [18], "adult": False,
            "release_date": "2020-01-01", "original_language": "en",
            "vote_average": 7.5, "vote_count": 100,
        }

    def respond(self, payload):
        self.http.get.return_value = Mock(status_code=200)
        self.http.get.return_value.json.return_value = payload

    def page(self, movies=None, page=1, total_pages=1):
        self.respond({
            "results": [self.summary] if movies is None else movies,
            "page": page, "total_pages": total_pages,
        })

    def test_discovery_pushes_combined_constraints_to_tmdb(self):
        self.page()
        filters = MovieFilters(
            include_genre_ids=[18, 35], exclude_genre_ids=[27, 28], genre_match="all",
            release_date_from="2010-01-01", release_date_to="2024-12-31",
            max_runtime_minutes=100, original_language="en",
            min_vote_average=7, min_vote_count=100,
        )
        result = self.client.discover_movies(filters)
        request = self.http.get.call_args
        self.assertEqual(request.args[0], "https://api.themoviedb.org/3/discover/movie")
        self.assertEqual(request.kwargs["params"], {
            "api_key": "fake-test-key", "language": "en-US", "page": 1,
            "include_adult": "false", "include_video": "false",
            "with_genres": "18,35", "without_genres": "27,28",
            "primary_release_date.gte": "2010-01-01",
            "primary_release_date.lte": "2024-12-31",
            "with_runtime.lte": 100, "with_runtime.gte": 1,
            "with_original_language": "en", "vote_average.gte": 7, "vote_count.gte": 100,
        })
        self.assertEqual(result.applied_filters, filters)
        filters.include_genre_ids.append(99)
        self.assertEqual(result.applied_filters.include_genre_ids, [18, 35])
        self.assertTrue(result.warnings)
        self.http.get.assert_called_once()

    def test_any_genres_and_zero_thresholds_are_preserved(self):
        self.page()
        self.client.discover_movies(MovieFilters(
            include_genre_ids=[18, 35], include_adult=True,
            min_vote_average=0, min_vote_count=0,
        ))
        params = self.http.get.call_args.kwargs["params"]
        self.assertEqual(params["with_genres"], "18|35")
        self.assertEqual(params["include_adult"], "true")
        self.assertEqual(params["vote_average.gte"], 0)
        self.assertEqual(params["vote_count.gte"], 0)
        self.assertNotIn("with_runtime.gte", params)
        self.assertNotIn("with_original_language", params)

    def test_search_preserves_multiple_matches_and_pagination(self):
        self.page([self.summary, {**self.summary, "id": 2}], page=2, total_pages=3)
        result = self.client.search_movies(" Example ", year=2020, page=2)
        self.assertEqual([movie.tmdb_id for movie in result.movies], [1, 2])
        self.assertEqual(result.page, 2)
        self.assertTrue(result.has_more)
        params = self.http.get.call_args.kwargs["params"]
        self.assertEqual(params["query"], "Example")
        self.assertEqual(params["primary_release_year"], 2020)
        self.assertEqual(result.applied_filters.release_date_from, "2020-01-01")
        self.assertIsNone(result.movies[0].runtime_minutes)

    def test_details_normalize_genres_runtime_and_provenance(self):
        details = {**self.summary, "runtime": 95, "genres": [{"id": 18, "name": "Drama"}]}
        del details["genre_ids"]
        self.respond(details)
        movie = self.client.get_movie_details(1)
        self.assertEqual(movie.genre_ids, [18])
        self.assertEqual(movie.runtime_minutes, 95)
        self.assertEqual(movie.source, "tmdb")
        self.assertEqual(datetime.fromisoformat(movie.fetched_at).utcoffset(), timedelta(0))

    def test_unknown_metadata_is_not_fabricated(self):
        self.respond({"id": 1, "title": "Incomplete", "release_date": "", "runtime": 0})
        movie = self.client.get_movie_details(1)
        self.assertIsNone(movie.release_date)
        self.assertIsNone(movie.runtime_minutes)
        self.assertIsNone(movie.genre_ids)
        self.assertIsNone(movie.adult)
        self.assertIsNone(movie.vote_average)

    def test_runtime_enrichment_is_an_explicit_step_before_filtering(self):
        self.page()
        constraints = MovieFilters(max_runtime_minutes=100)
        page = self.client.discover_movies(constraints)
        result = filter_movies(page.movies, constraints)
        self.assertEqual(result.rejected_movies[0].reasons, ["missing_runtime"])
        self.http.get.assert_called_once()
        self.respond({**self.summary, "runtime": 95})
        detailed = self.client.get_movie_details(page.movies[0].tmdb_id)
        self.assertEqual(filter_movies([detailed], constraints).eligible_movies, [detailed])
        self.assertEqual(self.http.get.call_count, 2)

    def test_empty_results_and_last_accessible_page(self):
        self.page([], total_pages=0)
        result = self.client.discover_movies(MovieFilters())
        self.assertEqual(result.movies, [])
        self.assertFalse(result.has_more)
        self.page(page=500, total_pages=1000)
        self.assertFalse(self.client.search_movies("Example", page=500).has_more)

    def test_genre_mapping_and_unfiltered_seed_candidates(self):
        self.respond({"genres": [{"id": 18, "name": "Drama"}]})
        self.assertEqual(self.client.list_movie_genres(), {18: "Drama"})
        self.page()
        result = self.client.get_seed_recommendations(1)
        self.assertTrue(result.applied_filters.include_adult)
        self.assertTrue(result.warnings)
        self.assertEqual(self.http.get.call_args.args[0],
                         "https://api.themoviedb.org/3/movie/1/recommendations")

    def test_http_errors_are_distinct_from_empty_results_and_do_not_leak_keys(self):
        for status in (401, 403, 404, 429, 503):
            with self.subTest(status=status):
                self.http.get.return_value = Mock(status_code=status)
                with self.assertRaises(TMDBError) as caught:
                    self.client.get_movie_details(1)
                self.assertEqual(caught.exception.status_code, status)
                self.assertNotIn("fake-test-key", str(caught.exception))

    def test_network_and_json_failures_have_safe_messages(self):
        self.http.get.side_effect = requests.Timeout("url?api_key=fake-test-key")
        with self.assertRaises(TMDBError) as caught:
            self.client.get_movie_details(1)
        self.assertNotIn("fake-test-key", str(caught.exception))
        self.http.get.side_effect = None
        self.respond({})
        self.http.get.return_value.json.side_effect = ValueError("invalid response")
        with self.assertRaisesRegex(TMDBError, "invalid JSON"):
            self.client.get_movie_details(1)

    def test_environment_key_and_missing_key(self):
        with patch("media_data_sources.tmdb_api_client.load_dotenv") as load_env:
            with patch.dict(os.environ, {"TMDB_API_KEY": "env-test-key"}):
                client = TMDBClient()
                self.assertEqual(client._api_key, "env-test-key")
                client.close()
            self.assertEqual(load_env.call_args.args[0], Path(__file__).resolve().parents[1] / ".env")
            with patch.dict(os.environ, {"TMDB_API_KEY": ""}):
                with self.assertRaisesRegex(ValueError, "TMDB_API_KEY"):
                    TMDBClient()

    def test_invalid_arguments_fail_before_http_calls(self):
        calls = [
            lambda: self.client.search_movies(" "),
            lambda: self.client.search_movies("Example", year=True),
            lambda: self.client.search_movies("Example", page=501),
            lambda: self.client.discover_movies(MovieFilters(), page=0),
            lambda: self.client.get_movie_details(-1),
            lambda: self.client.get_seed_recommendations("1/recommendations"),
            lambda: self.client.discover_movies(MovieFilters(min_vote_average=11)),
        ]
        for call in calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()
        self.http.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
