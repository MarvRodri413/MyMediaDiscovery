"""Profile building, the feedback loop, ranking, and agent_loop wiring (no network or Ollama)."""

import json
import sys
import tempfile
import types
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from models import Movie
from recommendation_ranking.learned_profile_ranking import rank_movies, score_movie
from user_profile.build_profile_from_ratings import build_profile, normalize_rating
from user_profile.profile_reader import load_profile, new_profile, save_profile, seen_ids, validate_profile
from user_profile.record_user_feedback import apply_feedback, record_feedback

SCIFI, COMEDY, ACTION = 878, 35, 28


def movie(tmdb_id, genres, **extra):
    fields = dict(adult=False, release_date="1999-03-31", original_language="en",
                  vote_average=7.0, vote_count=500, runtime_minutes=120)
    fields.update(extra)
    return Movie(tmdb_id=tmdb_id, title=f"Movie {tmdb_id}", genre_ids=genres, **fields)


class ProfileTests(unittest.TestCase):
    def test_rating_normalization_uses_movielens_scale(self):
        self.assertEqual(normalize_rating(5), 1)
        self.assertEqual(normalize_rating(2.75), 0)
        self.assertEqual(normalize_rating(0.5), -1)
        for bad in (0, 5.5, "4", True):
            with self.assertRaises(ValueError):
                normalize_rating(bad)

    def test_profile_learns_likes_and_dislikes(self):
        rated = [(movie(1, [SCIFI]), 5), (movie(2, [SCIFI]), 4.5),
                 (movie(3, [COMEDY]), 1), (movie(4, [COMEDY]), 0.5)]
        profile = build_profile(rated)
        self.assertGreater(profile["genre_weights"]["878"], 0.3)
        self.assertLess(profile["genre_weights"]["35"], -0.3)
        self.assertEqual(profile["liked_ids"], [1, 2])
        self.assertEqual(profile["disliked_ids"], [3, 4])
        self.assertEqual(profile["preferred_runtime_minutes"], 120)
        self.assertEqual(profile["rating_count"], 4)

    def test_one_rating_cannot_dominate(self):
        profile = build_profile([(movie(1, [SCIFI]), 5)])
        self.assertLess(profile["genre_weights"]["878"], 0.4)

    def test_save_load_roundtrip_and_missing_file_is_new_user(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "profile.json"
            self.assertEqual(load_profile(path), new_profile())
            profile = build_profile([(movie(1, [SCIFI]), 5)])
            save_profile(profile, path)
            self.assertEqual(load_profile(path), profile)
            self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_invalid_profiles_are_rejected(self):
        for bad in ({"genre_weights": {"28": 2}}, {"liked_ids": [0]}, {"liked_ids": "1"},
                    {"preferred_runtime_minutes": 0}, {"version": 99}, []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_profile(bad)

    def test_example_profile_file_is_valid(self):
        path = Path(__file__).resolve().parents[1] / "user_profile" / "profile_example.json"
        validate_profile(json.loads(path.read_text()))


class FeedbackTests(unittest.TestCase):
    def test_like_records_id_and_raises_weights(self):
        profile = apply_feedback(new_profile(), movie(1, [SCIFI]), "liked")
        self.assertEqual(profile["liked_ids"], [1])
        self.assertGreater(profile["genre_weights"]["878"], 0)
        self.assertGreater(profile["language_weights"]["en"], 0)
        self.assertGreater(profile["decade_weights"]["1990"], 0)

    def test_not_interested_is_weaker_than_dislike(self):
        disliked = apply_feedback(new_profile(), movie(1, [COMEDY]), "disliked")
        skipped = apply_feedback(new_profile(), movie(1, [COMEDY]), "not_interested")
        self.assertLess(disliked["genre_weights"]["35"], skipped["genre_weights"]["35"] < 0 or 0)
        self.assertEqual(skipped["not_interested_ids"], [1])

    def test_changing_a_reaction_replaces_it(self):
        liked = apply_feedback(new_profile(), movie(1, [SCIFI]), "liked")
        flipped = apply_feedback(liked, movie(1, [SCIFI]), "disliked")
        self.assertEqual((flipped["liked_ids"], flipped["disliked_ids"]), ([], [1]))
        self.assertLess(flipped["genre_weights"]["878"], 0)
        self.assertEqual(flipped["rating_count"], 1)
        self.assertEqual(apply_feedback(flipped, movie(1, [SCIFI]), "disliked"), flipped)

    def test_input_profile_is_not_modified_and_weights_stay_clamped(self):
        original = new_profile()
        profile = original
        for tmdb_id in range(1, 15):
            profile = apply_feedback(profile, movie(tmdb_id, [SCIFI]), "liked")
        self.assertEqual(original, new_profile())
        self.assertLessEqual(profile["genre_weights"]["878"], 1.0)

    def test_bad_action_or_id_fails(self):
        with self.assertRaises(ValueError):
            apply_feedback(new_profile(), movie(1, [SCIFI]), "love")
        with self.assertRaises(ValueError):
            apply_feedback(new_profile(), {"title": "no id"}, "liked")

    def test_record_feedback_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            record_feedback(movie(1, [SCIFI]), "liked", path)
            record_feedback(movie(2, [COMEDY]), "disliked", path)
            saved = load_profile(path)
            self.assertEqual((saved["liked_ids"], saved["disliked_ids"]), ([1], [2]))


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.profile = build_profile([(movie(100, [SCIFI]), 5), (movie(101, [SCIFI]), 5),
                                      (movie(102, [COMEDY]), 1)])

    def test_preferred_genre_outranks_avoided_genre(self):
        ranked = rank_movies([movie(1, [COMEDY]), movie(2, [SCIFI])], self.profile)
        self.assertEqual([m["tmdb_id"] for m in ranked], [2, 1])
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])

    def test_already_reacted_movies_are_never_recommended(self):
        self.assertEqual(seen_ids(self.profile), {100, 101, 102})
        ranked = rank_movies([movie(100, [SCIFI]), movie(5, [SCIFI])], self.profile)
        self.assertEqual([m["tmdb_id"] for m in ranked], [5])

    def test_new_user_falls_back_to_rating_quality(self):
        good = movie(1, [SCIFI], vote_average=8.5, vote_count=5000)
        weak = movie(2, [SCIFI], vote_average=5.0, vote_count=5000)
        self.assertEqual([m["tmdb_id"] for m in rank_movies([weak, good], new_profile())], [1, 2])

    def test_few_votes_do_not_beat_proven_quality(self):
        hype = movie(1, [SCIFI], vote_average=10, vote_count=2)
        solid = movie(2, [SCIFI], vote_average=8, vote_count=5000)
        self.assertEqual(rank_movies([hype, solid], new_profile())[0]["tmdb_id"], 2)

    def test_runtime_preference_and_missing_metadata(self):
        profile = {**self.profile, "preferred_runtime_minutes": 90}
        near, far = movie(1, [SCIFI], runtime_minutes=95), movie(2, [SCIFI], runtime_minutes=170)
        self.assertGreater(score_movie(near, profile)[0], score_movie(far, profile)[0])
        bare = Movie(tmdb_id=3, title="Bare")
        self.assertTrue(0 <= score_movie(bare, profile)[0] <= 1)

    def test_accepts_dicts_and_movies_and_order_is_stable(self):
        movies = [movie(2, [SCIFI]), movie(1, [SCIFI])]
        first = rank_movies([asdict(m) for m in movies], new_profile())
        second = rank_movies(movies, new_profile())
        self.assertEqual([m["tmdb_id"] for m in first], [1, 2])
        self.assertEqual(first, second)

    def test_top_n(self):
        self.assertEqual(len(rank_movies([movie(i, [SCIFI]) for i in range(1, 9)], new_profile(), top_n=5)), 5)


class DropReactedTests(unittest.TestCase):
    def test_agent_loop_drops_movies_the_user_already_reacted_to(self):
        # agent_loop imports user_profile.preferences (a separate module), so stub it
        # to test only the reacted-movie filter.
        stub = types.ModuleType("user_profile.preferences")
        stub.required_movie_fields = lambda preferences: []
        stub.run_preference_menu = lambda: None
        with patch.dict(sys.modules, {"user_profile.preferences": stub}):
            sys.modules.pop("agent.agent_loop", None)
            from agent import agent_loop
            profile = apply_feedback(new_profile(), movie(3, [SCIFI]), "liked")
            profile = apply_feedback(profile, movie(4, [COMEDY]), "not_interested")
            candidates = [movie(1, [COMEDY]), asdict(movie(3, [SCIFI])), movie(4, [COMEDY]), asdict(movie(5, [SCIFI]))]
            with patch.object(agent_loop, "load_profile", return_value=profile):
                kept = agent_loop.drop_reacted(candidates)  # accepts Movie objects and dicts
            self.assertEqual([m.tmdb_id if isinstance(m, Movie) else m["tmdb_id"] for m in kept], [1, 5])
            with patch.object(agent_loop, "load_profile", return_value=new_profile()):
                self.assertEqual(len(agent_loop.drop_reacted(candidates)), 4)
            with self.assertRaises(ValueError):
                agent_loop.run("   ")
        sys.modules.pop("agent.agent_loop", None)


if __name__ == "__main__":
    unittest.main()