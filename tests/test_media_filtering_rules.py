"""Behavior checks for shared hard constraints on local and TMDB candidates."""

import unittest
from copy import deepcopy
from dataclasses import replace

from media_data_sources.media_filtering_rules import filter_movies
from models import Movie, MovieFilters


class MediaFilteringTests(unittest.TestCase):
    def setUp(self):
        self.movie = Movie(
            tmdb_id=1, title="Example", adult=False, genre_ids=[18, 35],
            release_date="2020-02-29", runtime_minutes=100,
            original_language="en", vote_average=7.0, vote_count=100,
        )

    def test_keyword_constraints_require_known_metadata(self):
        movie = Movie(tmdb_id=1, title="Unknown keywords", adult=False)
        for field in ("include_keyword_ids", "exclude_keyword_ids"):
            with self.subTest(field=field):
                result = filter_movies([movie], MovieFilters(**{field: [2383]}))
                self.assertEqual(result.eligible_movies, [])
                self.assertEqual(result.rejected_movies[0].reasons, ["missing_keywords"])

    def test_combined_constraints_allow_exact_boundaries(self):
        constraints = MovieFilters(
            include_genre_ids=[18, 35], genre_match="all",
            release_date_from="2020-02-29", release_date_to="2020-02-29",
            max_runtime_minutes=100, original_language="en",
            min_vote_average=7.0, min_vote_count=100,
        )
        before = deepcopy((self.movie, constraints))
        result = filter_movies([self.movie], constraints)
        self.assertEqual(result.eligible_movies, [self.movie])
        self.assertEqual(result.rejected_movies, [])
        self.assertEqual((self.movie, constraints), before)

    def test_high_score_with_too_few_votes_is_rejected(self):
        movie = replace(self.movie, vote_average=9.9, vote_count=2)
        constraints = MovieFilters(min_vote_average=7, min_vote_count=100)
        result = filter_movies([movie], constraints)
        self.assertEqual(result.rejected_movies[0].reasons, ["vote_count_below_minimum"])

    def test_genre_any_all_and_exclusions(self):
        for mode, excluded, expected in (
            ("any", [], []),
            ("all", [], ["genre_mismatch"]),
            ("any", [35], ["excluded_genre"]),
        ):
            with self.subTest(mode=mode, excluded=excluded):
                constraints = MovieFilters(
                    include_genre_ids=[18, 28], genre_match=mode,
                    exclude_genre_ids=excluded,
                )
                result = filter_movies([self.movie], constraints)
                reasons = result.rejected_movies[0].reasons if result.rejected_movies else []
                self.assertEqual(reasons, expected)

    def test_missing_metadata_only_fails_active_constraints(self):
        movie = Movie(tmdb_id=1, title="Incomplete", adult=False)
        self.assertEqual(filter_movies([movie], MovieFilters()).eligible_movies, [movie])
        result = filter_movies([movie], MovieFilters(
            include_genre_ids=[18], release_date_from="2020-01-01",
            max_runtime_minutes=100, original_language="en",
            min_vote_average=0, min_vote_count=0,
        ))
        self.assertEqual(result.rejected_movies[0].reasons, [
            "missing_genres", "missing_release_date", "missing_runtime",
            "missing_original_language", "missing_vote_average", "missing_vote_count",
        ])

    def test_contradictory_genre_filters_are_rejected(self):
        for mode, included, excluded in (
            ("any", [80], [80]),
            ("all", [80], [80]),
            ("all", [18, 80], [18]),
            ("any", [18, 80], [18, 80]),
        ):
            with self.subTest(mode=mode, included=included, excluded=excluded):
                with self.assertRaisesRegex(ValueError, "Contradictory genre filters"):
                    MovieFilters(include_genre_ids=included, exclude_genre_ids=excluded, genre_match=mode)

    def test_any_genre_matching_allows_partial_overlap_with_exclusions(self):
        constraints = MovieFilters(include_genre_ids=[18, 80], exclude_genre_ids=[80], genre_match="any")
        crime = replace(self.movie, tmdb_id=2, genre_ids=[80])
        result = filter_movies([self.movie, crime], constraints)
        self.assertEqual(result.eligible_movies, [self.movie])
        self.assertEqual(result.rejected_movies[0].reasons, ["excluded_genre"])

    def test_unknown_genres_differ_from_known_empty_genres(self):
        constraints = MovieFilters(exclude_genre_ids=[27])
        unknown = replace(self.movie, genre_ids=None)
        empty = replace(self.movie, tmdb_id=2, genre_ids=[])
        result = filter_movies([unknown, empty], constraints)
        self.assertEqual(result.eligible_movies, [empty])
        self.assertEqual(result.rejected_movies[0].reasons, ["missing_genres"])

    def test_unrecognized_genre_metadata_does_not_invalidate_a_movie(self):
        movie = replace(self.movie, genre_ids=[18, 999999])
        result = filter_movies([movie], MovieFilters(include_genre_ids=[18]))
        self.assertEqual(result.eligible_movies, [movie])

    def test_adult_constraint_requires_known_status_unless_included(self):
        movies = [replace(self.movie, adult=None), replace(self.movie, tmdb_id=2, adult=True)]
        result = filter_movies(movies, MovieFilters())
        self.assertEqual([r.reasons for r in result.rejected_movies], [
            ["missing_adult"], ["adult_excluded"],
        ])
        result = filter_movies(movies, MovieFilters(include_adult=True))
        self.assertEqual(result.eligible_movies, movies)

    def test_first_eligible_duplicate_wins_and_order_is_preserved(self):
        incomplete = replace(self.movie, runtime_minutes=None)
        second = replace(self.movie, tmdb_id=2)
        excluded = replace(self.movie, tmdb_id=3)
        result = filter_movies(
            iter([incomplete, second, self.movie, self.movie, excluded]),
            MovieFilters(max_runtime_minutes=100), exclude_ids={3},
        )
        self.assertEqual([m.tmdb_id for m in result.eligible_movies], [2, 1])
        self.assertEqual([r.reasons for r in result.rejected_movies], [
            ["missing_runtime"], ["duplicate_id"], ["excluded_id"],
        ])

    def test_all_constraint_failures_are_reported(self):
        movie = replace(
            self.movie, release_date="2019-01-01", runtime_minutes=101,
            original_language="fr", vote_average=6.9, vote_count=99,
        )
        result = filter_movies([movie], MovieFilters(
            release_date_from="2020-01-01", max_runtime_minutes=100,
            original_language="en", min_vote_average=7, min_vote_count=100,
        ))
        self.assertEqual(result.rejected_movies[0].reasons, [
            "released_before_minimum", "runtime_exceeded", "language_mismatch",
            "rating_below_minimum", "vote_count_below_minimum",
        ])

    def test_invalid_movie_date_is_reported_without_crashing(self):
        for value in ("2021-02-29", "20200229", ""):
            with self.subTest(value=value):
                movie = replace(self.movie, release_date=value)
                result = filter_movies([movie], MovieFilters(release_date_to="2020-02-29"))
                self.assertEqual(result.rejected_movies[0].reasons, ["invalid_release_date"])
        result = filter_movies([self.movie], MovieFilters(release_date_to="2020-02-28"))
        self.assertEqual(result.rejected_movies[0].reasons, ["released_after_maximum"])

    def test_zero_runtime_does_not_pass_a_time_limit(self):
        result = filter_movies(
            [replace(self.movie, runtime_minutes=0)], MovieFilters(max_runtime_minutes=100),
        )
        self.assertEqual(result.rejected_movies[0].reasons, ["missing_runtime"])

    def test_invalid_runtime_cannot_bypass_a_hard_limit(self):
        for runtime in (float("nan"), float("inf"), True, "90", 90.5):
            with self.subTest(runtime=runtime):
                result = filter_movies(
                    [replace(self.movie, runtime_minutes=runtime)],
                    MovieFilters(max_runtime_minutes=100),
                )
                self.assertEqual(result.eligible_movies, [])
                self.assertEqual(result.rejected_movies[0].reasons, ["missing_runtime"])

    def test_invalid_constraints_are_rejected_at_construction(self):
        invalid = [
            {"genre_match": "both"}, {"include_genre_ids": [True]},
            {"exclude_genre_ids": [-1]}, {"include_genre_ids": "18"},
            {"include_genre_ids": [999999]}, {"exclude_genre_ids": [999999]},
            {"include_genre_ids": [27, 27]}, {"exclude_genre_ids": [80, 80]},
            {"release_date_from": "2021-02-29"}, {"release_date_to": "20200229"},
            {"release_date_from": "2021-01-01", "release_date_to": "2020-01-01"},
            {"max_runtime_minutes": 0}, {"max_runtime_minutes": True},
            {"min_vote_count": -1}, {"min_vote_count": 1.5},
            {"min_vote_average": 11}, {"min_vote_average": float("nan")},
            {"min_vote_average": float("inf")}, {"min_vote_average": "7"},
            {"min_vote_average": True}, {"original_language": "English"},
            {"original_language": "EN"}, {"include_adult": "false"},
        ]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                MovieFilters(**values)

    def test_unknown_fields_are_not_ignored(self):
        with self.assertRaises(TypeError):
            MovieFilters(unknown_filter=True)


if __name__ == "__main__":
    unittest.main()
