"""Final selection and expansion respect evidence, counts, and request bounds."""

import unittest
from dataclasses import asdict

from agent.recommendation_policy import score_retrieved_movies, should_expand_search
from models import Movie, MovieFilters
from recommendation_ranking.rank_media_for_profile import score_candidates, select_recommendations
from user_profile.preferences import default_preferences


class RecommendationSelectionTests(unittest.TestCase):
    def result(self, count, complete=None, *, settings=None):
        complete = count if complete is None else complete
        movies = [Movie(movie_id, f"Movie {movie_id}", adult=False,
                        runtime_minutes=180 if movie_id <= complete else None)
                  for movie_id in range(1, count + 1)]
        settings = {**default_preferences(), "runtime_preference": 1} if settings is None else settings
        return score_candidates(movies, MovieFilters(), settings)

    def expand(self, result, want=10, **state):
        return should_expand_search(result, want, **{"pages_remaining": 3, "has_more": True, "pool_limit": 60, **state})

    def test_select_up_to_five_preserves_scores_explanations_and_order(self):
        result = self.result(10)
        selected = select_recommendations(result)
        self.assertEqual([item.movie.tmdb_id for item in selected], [1, 2, 3, 4, 5])
        self.assertEqual(selected, result.scored_movies[:5])
        self.assertIn("runtime_preference", selected[0].components)
        self.assertEqual(len(result.scored_movies), 10)

    def test_selection_returns_fewer_without_padding(self):
        self.assertEqual(len(select_recommendations(self.result(2))), 2)
        self.assertEqual(select_recommendations(self.result(0)), [])
        self.assertEqual(len(select_recommendations(self.result(10), count=3)), 3)

    def test_selection_count_rejects_invalid_values(self):
        for count in (True, False, 0, -1, 5.0, "5", None):
            with self.subTest(count=count), self.assertRaises(ValueError):
                select_recommendations(self.result(1), count=count)

    def test_expand_for_fewer_than_ten_eligible_candidates(self):
        self.assertTrue(self.expand(self.result(0)))
        self.assertTrue(self.expand(self.result(9)))

    def test_expand_when_selected_five_lack_evidence_despite_enough_candidates(self):
        self.assertTrue(self.expand(self.result(10, complete=4)))
        self.assertFalse(self.expand(self.result(10, complete=5)))

    def test_complete_low_scores_do_not_introduce_an_arbitrary_cutoff(self):
        result = self.result(10)
        self.assertTrue(all(item.score == 0 for item in result.scored_movies))
        self.assertFalse(self.expand(result))

    def test_exhausted_source_page_budget_and_full_pool_stop_expansion(self):
        self.assertFalse(self.expand(self.result(0), has_more=False))
        self.assertFalse(self.expand(self.result(0), pages_remaining=0))
        self.assertFalse(self.expand(self.result(60, complete=0), want=80))

    def test_unset_scores_keep_input_order_and_require_no_evidence_top_up(self):
        result = self.result(10, complete=0, settings=default_preferences())
        self.assertFalse(self.expand(result))
        self.assertEqual([item.movie.tmdb_id for item in select_recommendations(result)], [1, 2, 3, 4, 5])

    def test_record_bridge_applies_hard_filters_and_preserves_input(self):
        rows = [asdict(Movie(1, "Short", adult=False, runtime_minutes=90)),
                asdict(Movie(2, "Long", adult=False, runtime_minutes=200))]
        original = [dict(row) for row in rows]
        result = score_retrieved_movies(rows, {"max_runtime_minutes": 120},
                                        {**default_preferences(), "runtime_preference": 10})
        self.assertEqual([item.movie.tmdb_id for item in select_recommendations(result)], [1])
        self.assertEqual(result.rejected_movies[0].reasons, ["runtime_exceeded"])
        self.assertEqual(rows, original)


if __name__ == "__main__":
    unittest.main()
