"""TMDB contract and integration checks using mocked HTTP responses."""

import os
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from media_data_sources.media_filtering_rules import filter_movies
from media_data_sources.tmdb_api_client import TMDBClient, TMDBError
from models import Keyword, KeywordPage, MovieFilters, MovieKeywords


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
                with self.assertRaisesRegex(TMDBError, "TMDB_API_KEY"):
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

    def test_keyword_search_preserves_matches_and_pagination(self):
        self.respond({"results": [{"id": 2383, "name": "feminism"},
                                  {"id": 11718, "name": "feminist"}],
                      "page": 2, "total_pages": 3, "total_results": 6})
        result = self.client.search_keywords(" feminism ", page=2)
        self.assertIsInstance(result, KeywordPage)
        self.assertEqual(result.keywords, [Keyword(2383, "feminism"), Keyword(11718, "feminist")])
        self.assertEqual(result.page, 2)
        self.assertTrue(result.has_more)
        request = self.http.get.call_args
        self.assertEqual(request.args[0], "https://api.themoviedb.org/3/search/keyword")
        self.assertEqual(request.kwargs["params"]["query"], "feminism")
        self.assertEqual(request.kwargs["params"]["page"], 2)
        self.http.get.assert_called_once()

    def test_keyword_search_empty_and_last_pages_are_successful(self):
        for keywords, page, total in (([], 1, 0), ([{"id": 11001, "name": "religion"}], 2, 2)):
            with self.subTest(page=page, total=total):
                self.respond({"results": keywords, "page": page, "total_pages": total,
                              "total_results": len(keywords)})
                result = self.client.search_keywords("religion", page=page)
                self.assertFalse(result.has_more)
                self.assertEqual(len(result.keywords), len(keywords))

    def test_movie_keyword_lookup_preserves_identity_and_fetch_timestamp(self):
        self.respond({"id": 603, "keywords": [{"id": 11001, "name": "religion"}]})
        result = self.client.get_movie_keywords(603)
        self.assertIsInstance(result, MovieKeywords)
        self.assertEqual(result.tmdb_id, 603)
        self.assertEqual(result.keywords, [Keyword(11001, "religion")])
        self.assertEqual(datetime.fromisoformat(result.fetched_at).utcoffset(), timedelta(0))
        self.assertEqual(self.http.get.call_args.args[0], "https://api.themoviedb.org/3/movie/603/keywords")
        self.http.get.assert_called_once()

    def test_movie_with_no_keywords_returns_known_empty_result(self):
        self.respond({"id": 603, "keywords": []})
        self.assertEqual(self.client.get_movie_keywords(603).keywords, [])

    def test_malformed_keyword_records_are_safe_service_errors(self):
        secret = "private-payload-api-key"
        malformed = [None, {}, secret, [None], [[]], [secret], [{}],
                     [{"id": 2383}], [{"name": secret}]]
        malformed += [[{"id": value, "name": secret}]
                      for value in (None, True, False, 0, -1, "2383", 1.5)]
        malformed += [[{"id": 2383, "name": value}]
                      for value in (None, True, 1, [], {}, "", " \t\n")]
        for items in malformed:
            for kind in ("search", "movie"):
                with self.subTest(kind=kind, items=items):
                    payload = ({"results": items, "page": 1, "total_pages": 1, "total_results": 1}
                               if kind == "search" else {"id": 603, "keywords": items})
                    self.respond(payload)
                    with self.assertRaises(TMDBError) as caught:
                        if kind == "search":
                            self.client.search_keywords("feminism")
                        else:
                            self.client.get_movie_keywords(603)
                    self.assertNotIn(secret, str(caught.exception))
                    self.assertNotIn("fake-test-key", str(caught.exception))

    def test_keyword_responses_require_object_fields(self):
        for payload in (None, [], "private-payload", {}, {"id": 603}):
            for kind in ("search", "movie"):
                with self.subTest(payload=payload, kind=kind):
                    self.respond(payload)
                    with self.assertRaises(TMDBError):
                        if kind == "search":
                            self.client.search_keywords("feminism")
                        else:
                            self.client.get_movie_keywords(603)

    def test_keyword_pagination_is_validated_before_returning_a_page(self):
        valid = {"results": [{"id": 2383, "name": "feminism"}],
                 "page": 1, "total_pages": 1, "total_results": 1}
        invalid = [{key: value for key, value in valid.items() if key != field}
                   for field in valid]
        for field in ("page", "total_pages", "total_results"):
            invalid.extend({**valid, field: value} for value in (None, True, False, "1", 1.5, -1))
        invalid.extend(({**valid, "page": 2}, {**valid, "page": 0},
                        {**valid, "total_pages": 0}, {**valid, "total_results": 0}))
        for payload in invalid:
            with self.subTest(payload=payload):
                self.respond(payload)
                with self.assertRaises(TMDBError):
                    self.client.search_keywords("feminism")
        self.respond({"results": [], "page": 3, "total_pages": 2, "total_results": 2})
        self.assertFalse(self.client.search_keywords("feminism", page=3).has_more)

    def test_movie_keyword_response_id_must_match_and_cannot_be_boolean(self):
        for value in (None, True, False, 0, -1, 604, "603", 603.0):
            with self.subTest(value=value):
                self.respond({"id": value, "keywords": []})
                with self.assertRaises(TMDBError):
                    self.client.get_movie_keywords(603)
        self.respond({"id": True, "keywords": []})
        with self.assertRaises(TMDBError):
            self.client.get_movie_keywords(1)

    def test_keyword_methods_validate_before_http(self):
        for query in ("", "  ", None, 2383):
            with self.subTest(query=query), self.assertRaises(ValueError):
                self.client.search_keywords(query)
        for page in (0, -1, True, 1.5, "1"):
            with self.subTest(page=page), self.assertRaises(ValueError):
                self.client.search_keywords("feminism", page=page)
        for movie_id in (0, -1, True, 1.5, "603", None):
            with self.subTest(movie_id=movie_id), self.assertRaises(ValueError):
                self.client.get_movie_keywords(movie_id)
        self.http.get.assert_not_called()

    def test_keyword_methods_preserve_safe_service_errors(self):
        for call in (lambda: self.client.search_keywords("feminism"),
                     lambda: self.client.get_movie_keywords(603)):
            with self.subTest(call=call):
                self.http.get.return_value = Mock(status_code=401)
                with self.assertRaises(TMDBError) as caught:
                    call()
                self.assertEqual(caught.exception.status_code, 401)
                self.assertNotIn("fake-test-key", str(caught.exception))

    def test_discovery_keyword_matching_is_independent_of_genres(self):
        for mode, expected in (("any", "2383|11001"), ("all", "2383,11001")):
            with self.subTest(mode=mode):
                self.page()
                filters = MovieFilters(include_keyword_ids=[2383, 11001], keyword_match=mode,
                                       exclude_keyword_ids=[11718, 9999998],
                                       include_genre_ids=[18, 35], genre_match="all")
                result = self.client.discover_movies(filters)
                params = self.http.get.call_args.kwargs["params"]
                self.assertEqual(params["with_keywords"], expected)
                self.assertEqual(params["without_keywords"], "11718,9999998")
                self.assertEqual(params["with_genres"], "18,35")
                self.assertEqual(result.applied_filters, filters)
                self.assertIsNone(result.movies[0].keyword_ids)
                self.assertTrue(any("keyword" in warning for warning in result.warnings))
                filters.include_keyword_ids.append(9999999)
                self.assertEqual(result.applied_filters.include_keyword_ids, [2383, 11001])

    def test_unrestricted_discovery_omits_keyword_parameters(self):
        self.page()
        result = self.client.discover_movies(MovieFilters(include_keyword_ids=None, exclude_keyword_ids=None))
        params = self.http.get.call_args.kwargs["params"]
        self.assertNotIn("with_keywords", params)
        self.assertNotIn("without_keywords", params)
        self.assertEqual(result.warnings, [])


if __name__ == "__main__":
    unittest.main()
