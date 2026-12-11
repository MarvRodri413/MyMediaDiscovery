"""Saved sample profiles versus a new user through agent_loop (no network or Ollama)."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from agent import agent_loop
from media_data_sources.movie_source import get_excluded_movie_ids
from models import Movie
from user_profile import preferences
from user_profile.profile_reader import load_profile, new_profile, seen_ids
from user_profile.record_user_feedback import record_feedback

SAMPLES = Path(__file__).resolve().parents[1] / "sample_profiles"
TOP_PICK = {"comedy_family": 1003, "scifi_action": 1002, "crime_drama": 1001}


def movie(tmdb_id, year, runtime, genres):
    return asdict(Movie(tmdb_id, f"Movie {tmdb_id}", adult=False, genre_ids=genres,
                        release_date=f"{year}-01-01", runtime_minutes=runtime,
                        original_language="en", vote_average=7.0, vote_count=1000))


# Horror is first so that retrieval order differs from every profile's top pick.
CANDIDATES = [movie(1004, 1985, 110, [27]),                   # horror
              movie(1001, 1995, 150, [80, 18]),               # crime drama
              movie(1002, 2015, 140, [878, 28]),              # sci-fi action
              movie(1003, 2005, 92, [16, 35, 10751])]         # family comedy


class SampleProfileTests(unittest.TestCase):
    def recommend(self, profile):
        excluded = set()

        def find(filters):
            excluded.update(get_excluded_movie_ids())
            return [dict(row) for row in CANDIDATES]

        with patch.object(agent_loop, "load_profile", return_value=profile), \
                patch.object(preferences, "load_preferences", return_value=preferences.default_preferences()), \
                patch("agent.agent_filters.get_filters_from_model", return_value={}), \
                patch("agent.agent_retrieval.find_movies", side_effect=find), \
                redirect_stdout(io.StringIO()):
            ids = [row["tmdb_id"] for row in agent_loop.run("recommend some movies")]
        return ids, excluded

    def sample(self, name):
        path = SAMPLES / f"{name}.json"
        self.assertTrue(path.is_file(), f"missing sample profile: {path}")
        return load_profile(path)

    def test_new_user_keeps_retrieval_order_and_excludes_nothing(self):
        ids, excluded = self.recommend(new_profile())
        self.assertEqual(ids, [row["tmdb_id"] for row in CANDIDATES])
        self.assertEqual(excluded, set())

    def test_each_saved_profile_changes_the_top_pick(self):
        for name, expected in TOP_PICK.items():
            with self.subTest(profile=name):
                ids, _ = self.recommend(self.sample(name))
                self.assertEqual(ids[0], expected)

    def test_saved_dislikes_are_excluded_during_the_request(self):
        for name in TOP_PICK:
            with self.subTest(profile=name):
                profile = self.sample(name)
                self.assertTrue(seen_ids(profile))
                self.assertTrue(profile["disliked_ids"])
                _, excluded = self.recommend(profile)
                self.assertEqual(excluded, set(profile["disliked_ids"]))

    def test_feedback_on_a_copy_leaves_the_sample_unchanged(self):
        source = SAMPLES / "comedy_family.json"
        before = source.read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / "active_profile.json"
            copy.write_bytes(before)
            record_feedback(CANDIDATES[0], "liked", copy)
            self.assertIn(1004, load_profile(copy)["liked_ids"])
        self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()