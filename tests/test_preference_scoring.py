"""Preference scores use fixed scales, real evidence, and strict eligibility."""

import json
import unittest
from dataclasses import asdict, replace
from datetime import date

from media_data_sources.media_filtering_rules import filter_movies
from models import Movie, MovieFilters
from recommendation_ranking.rank_media_for_profile import score_candidates
from user_profile.preferences import default_preferences

TODAY = date(2026, 11, 12)


class PreferenceScoringTests(unittest.TestCase):
    def setUp(self):
        self.movie = Movie(1, "Example", adult=False, runtime_minutes=100,
                           release_date="2026-11-12", genre_ids=[18], keyword_ids=[],
                           vote_average=8, vote_count=1000, popularity=100)

    def score(self, movies, **settings):
        return score_candidates(movies, MovieFilters(), {**default_preferences(), **settings}, as_of=TODAY)

    def ids(self, result):
        return [record.movie.tmdb_id for record in result.scored_movies]

    def test_all_unset_preserves_eligible_order_without_hidden_scores(self):
        movies = [replace(self.movie, tmdb_id=8), self.movie, replace(self.movie, adult=True, tmdb_id=3)]
        settings = {**default_preferences(), "genre_affinities": {"28": None},
                    "theme_affinities": {"2383": {"name": "feminism", "value": None}}}
        result = score_candidates(movies, MovieFilters(), settings, as_of=TODAY)
        self.assertEqual(self.ids(result), [8, 1])
        self.assertTrue(all(record.score is None and record.components == {} for record in result.scored_movies))
        self.assertEqual(result.rejected_movies[0].reasons, ["adult_excluded"])

    def test_freshness_direction_uses_release_date_and_fixed_as_of(self):
        old = replace(self.movie, tmdb_id=2, release_date="1980-01-01", fetched_at="2099-01-01")
        self.assertEqual(self.ids(self.score([old, self.movie], release_freshness=10)), [1, 2])
        self.assertEqual(self.ids(self.score([self.movie, old], release_freshness=1)), [2, 1])

    def test_runtime_direction_and_intermediate_target(self):
        short = replace(self.movie, runtime_minutes=60)
        long = replace(self.movie, tmdb_id=2, runtime_minutes=180)
        middle = replace(self.movie, tmdb_id=3, runtime_minutes=113)
        self.assertEqual(self.ids(self.score([long, short], runtime_preference=1)), [1, 2])
        self.assertEqual(self.ids(self.score([short, long], runtime_preference=10)), [2, 1])
        self.assertEqual(self.ids(self.score([short, long, middle], runtime_preference=5))[0], 3)

    def test_runtime_clamps_boundaries_and_extreme_integer_before_division(self):
        for minutes, expected in ((1, 0), (59, 0), (60, 0), (120, 0.5),
                                  (180, 1), (181, 1), (10 ** 400, 1)):
            for preference in (1, 5, 10):
                with self.subTest(minutes=minutes, preference=preference):
                    record = self.score([replace(self.movie, runtime_minutes=minutes)], runtime_preference=preference).scored_movies[0]
                    self.assertAlmostEqual(record.score, 100 * (1 - abs(expected - (preference - 1) / 9)))
                    self.assertEqual(record.coverage, 1)
                    self.assertEqual(record.missing_fields, [])
                    self.assertEqual(record.components["runtime_preference"]["evidence"], {"runtime_minutes": minutes})

    def test_runtime_invalid_or_missing_values_remain_unavailable(self):
        for minutes in (None, 0, -1, True, False, 60.0, "90", [], {}, float("inf"), float("nan")):
            with self.subTest(minutes=minutes):
                record = self.score([replace(self.movie, runtime_minutes=minutes)], runtime_preference=1).scored_movies[0]
                self.assertIsNone(record.score)
                self.assertEqual(record.coverage, 0)
                self.assertEqual(record.missing_fields, ["runtime_minutes"])

    def test_popularity_direction_keeps_zero_as_known_evidence(self):
        obscure = replace(self.movie, popularity=0)
        mainstream = replace(self.movie, tmdb_id=2, popularity=10000)
        self.assertEqual(self.ids(self.score([mainstream, obscure], popularity_preference=1)), [1, 2])
        self.assertEqual(self.ids(self.score([obscure, mainstream], popularity_preference=10)), [2, 1])
        self.assertEqual(self.score([obscure], popularity_preference=1).scored_movies[0].score, 100)

    def test_rating_uses_vote_confidence_and_never_prefers_bad_ratings(self):
        unreliable = replace(self.movie, tmdb_id=2, vote_average=10, vote_count=1)
        bad = replace(self.movie, tmdb_id=3, vote_average=1, vote_count=1000)
        for importance in (1, 10):
            result = self.score([unreliable, bad, self.movie], rating_importance=importance)
            self.assertEqual(self.ids(result), [1, 2, 3])
            self.assertEqual(result.scored_movies[0].components["rating_importance"]["weight"], importance / 10)
        zero_votes = self.score([replace(self.movie, vote_average=0, vote_count=0)], rating_importance=10)
        self.assertIsNone(zero_votes.scored_movies[0].score)
        self.assertEqual(zero_votes.scored_movies[0].coverage, 0)

    def test_rating_importance_changes_tradeoff_not_direction(self):
        short_low = replace(self.movie, runtime_minutes=60, vote_average=5, vote_count=10000)
        slightly_longer_high = replace(self.movie, tmdb_id=2, runtime_minutes=90, vote_average=9, vote_count=10000)
        movies = [short_low, slightly_longer_high]
        self.assertEqual(self.ids(self.score(movies, runtime_preference=1, rating_importance=1)), [1, 2])
        self.assertEqual(self.ids(self.score(movies, runtime_preference=1, rating_importance=10)), [2, 1])

    def test_affinity_uses_matches_without_excluding_disliked_genres(self):
        matched = self.movie
        absent = replace(self.movie, tmdb_id=2, genre_ids=[])
        result = self.score([matched, absent], genre_affinities={"18": 1})
        self.assertEqual(self.ids(result), [2, 1])
        self.assertEqual(result.rejected_movies, [])
        self.assertEqual(result.scored_movies[0].score, 50)
        self.assertEqual(result.scored_movies[1].score, 0)

    def test_theme_unknown_empty_and_populated_evidence_remain_distinct(self):
        unknown = replace(self.movie, tmdb_id=2, keyword_ids=None)
        matched = replace(self.movie, tmdb_id=3, keyword_ids=[2383])
        result = self.score([unknown, self.movie, matched],
                            theme_affinities={"2383": {"name": "feminism", "value": 10}})
        self.assertEqual(self.ids(result), [3, 1, 2])
        self.assertEqual([record.score for record in result.scored_movies], [100, 50, None])
        self.assertEqual(result.scored_movies[-1].missing_fields, ["keyword_ids"])
        self.assertIsNone(result.scored_movies[-1].components["theme_affinities"]["score"])

    def test_missing_unfavorable_component_cannot_improve_rank(self):
        complete = replace(self.movie, runtime_minutes=180, vote_average=9)
        incomplete = replace(complete, tmdb_id=2, runtime_minutes=None)
        result = self.score([incomplete, complete], runtime_preference=1, rating_importance=10)
        self.assertEqual(self.ids(result), [1, 2])
        self.assertGreater(result.scored_movies[1].score, result.scored_movies[0].score)
        self.assertEqual(result.scored_movies[1].coverage, 0.5)
        self.assertEqual(result.scored_movies[1].missing_fields, ["runtime_minutes"])

    def test_invalid_and_future_soft_evidence_is_reported_without_nan_scores(self):
        for release in (None, "invalid", "2026-02-30", "2099-01-01"):
            with self.subTest(release=release):
                result = self.score([replace(self.movie, release_date=release, runtime_minutes=0,
                                             vote_average=float("nan"), vote_count=True)],
                                    release_freshness=10, runtime_preference=1, rating_importance=10)
                record = result.scored_movies[0]
                self.assertIsNone(record.score)
                self.assertEqual(record.coverage, 0)
                self.assertEqual(record.missing_fields, ["release_date", "runtime_minutes", "vote_average", "vote_count"])

    def test_hard_filters_duplicates_and_exclusions_are_applied_before_scoring(self):
        movies = [replace(self.movie, runtime_minutes=200), self.movie,
                  replace(self.movie, tmdb_id=2, genre_ids=[27]),
                  replace(self.movie, tmdb_id=3, keyword_ids=None),
                  replace(self.movie, tmdb_id=4, keyword_ids=[2383])]
        constraints = MovieFilters(max_runtime_minutes=120, exclude_genre_ids=[27], exclude_keyword_ids=[2383])
        result = score_candidates(movies, constraints, {**default_preferences(), "runtime_preference": 10})
        self.assertEqual(self.ids(result), [1])
        self.assertEqual([item.movie.tmdb_id for item in result.scored_movies],
                         [item.tmdb_id for item in filter_movies(movies, constraints).eligible_movies])
        duplicate = self.score([self.movie, self.movie], runtime_preference=10)
        self.assertEqual(duplicate.rejected_movies[0].reasons, ["duplicate_id"])

    def test_pool_composition_does_not_rescale_existing_scores_and_ties_are_stable(self):
        first = replace(self.movie, tmdb_id=8)
        original = self.score([first, self.movie], popularity_preference=10)
        extended = self.score([first, self.movie, replace(self.movie, tmdb_id=9, popularity=1e9)], popularity_preference=10)
        self.assertEqual(self.ids(original), [8, 1])
        scores = {item.movie.tmdb_id: item.score for item in extended.scored_movies}
        self.assertEqual(scores[8], original.scored_movies[0].score)

    def test_results_are_explainable_serializable_and_inputs_are_not_mutated(self):
        settings = {**default_preferences(), "runtime_preference": 1}
        before = asdict(self.movie)
        result = score_candidates([self.movie], MovieFilters(), settings, as_of=TODAY)
        self.assertEqual(asdict(self.movie), before)
        self.assertEqual(json.loads(json.dumps(asdict(result)))["scored_movies"][0]["components"]["runtime_preference"]["evidence"],
                         {"runtime_minutes": 100})
        result.preferences["runtime_preference"] = 10
        self.assertEqual(settings["runtime_preference"], 1)

    def test_invalid_settings_and_clock_fail_before_scoring(self):
        with self.assertRaises(ValueError):
            self.score([self.movie], runtime_preference=True)
        with self.assertRaises(ValueError):
            score_candidates([self.movie], MovieFilters(), default_preferences(), as_of="2026-11-12")


if __name__ == "__main__":
    unittest.main()
