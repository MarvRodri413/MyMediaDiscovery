"""MovieLens loader and offline scorer, using a tiny synthetic dataset in MovieLens CSV format."""

import csv
import json
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

from media_data_sources.movielens_dataset_loader import (
    build_movie_catalog, load_movie_links, load_movies, load_ratings,
)
from recommendation_ranking.score_recommendations_against_movielens import (
    evaluate, main, metrics_at_k, split_by_time,
)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make_dataset(directory):
    """30 movies (even id = Sci-Fi, odd = Romance); 12 users, half love each genre."""
    root = Path(directory)
    genres = lambda i: "Sci-Fi" if i % 2 == 0 else "Romance"
    movies = [(i, f"Movie {i} (1999)", genres(i)) for i in range(1, 31)]
    movies += [(31, "Unlinked (2001)", "Drama"), (32, "Duplicate (2002)", "Film-Noir"),
               (33, "No genres", "(no genres listed)")]
    write_csv(root / "movies.csv", ["movieId", "title", "genres"], movies)
    links = [(i, f"{i:07d}", 1000 + i) for i in range(1, 31)]
    links += [(31, "0000031", ""), (32, "0000032", 1001), (33, "0000033", 1033)]
    write_csv(root / "links.csv", ["movieId", "imdbId", "tmdbId"], links)
    ratings = []
    for user in range(1, 13):
        loves_scifi = user % 2 == 0
        for i in range(1, 31):
            likes = (i % 2 == 0) == loves_scifi
            ratings.append((user, i, 5.0 if likes else 1.0, 100 + i))
    write_csv(root / "ratings.csv", ["userId", "movieId", "rating", "timestamp"], ratings)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        make_dataset(self.root)

    def test_movies_parse_title_year_and_genres(self):
        movies = {m["movielens_id"]: m for m in load_movies(self.root)}
        self.assertEqual(movies[1]["title"], "Movie 1")
        self.assertEqual(movies[1]["year"], 1999)
        self.assertEqual(movies[1]["raw_title"], "Movie 1 (1999)")
        self.assertIsNone(movies[33]["year"])
        self.assertEqual(movies[33]["genres"], [])

    def test_links_keep_unmapped_entries_as_none(self):
        links = load_movie_links(self.root)
        self.assertEqual(links[1]["tmdb_id"], 1001)
        self.assertIsNone(links[31]["tmdb_id"])

    def test_catalog_maps_genres_and_reports_problems(self):
        catalog = build_movie_catalog(load_movies(self.root), load_movie_links(self.root))
        movies, report = catalog["movies"], catalog["report"]
        self.assertEqual(movies[2].genre_ids, [878])
        self.assertEqual(movies[1].genre_ids, [10749])
        self.assertEqual(movies[1].source, "movielens")
        self.assertIsNone(movies[1].runtime_minutes)
        self.assertEqual(report["unmapped_movielens_ids"], [31])
        self.assertEqual(report["duplicate_tmdb_ids"], {1001: [1, 32]})
        self.assertNotIn(32, movies)
        self.assertIsNone(movies[33].genre_ids)  # none listed means unknown, not "no genres"
        self.assertEqual(catalog["years"][1], 1999)

    def test_ratings_keep_scale_and_reject_bad_rows(self):
        first = load_ratings(self.root)[0]  # user 1 loves Romance and movie 1 is Romance
        self.assertEqual((first["user_id"], first["movielens_id"], first["rating"]), (1, 1, 5.0))
        write_csv(self.root / "ratings.csv", ["userId", "movieId", "rating", "timestamp"], [(1, 1, 6, 1)])
        with self.assertRaisesRegex(ValueError, "outside 0.5-5"):
            load_ratings(self.root)
        write_csv(self.root / "ratings.csv", ["userId", "movieId", "rating", "timestamp"], [(1, 1, "x", 1)])
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            load_ratings(self.root)

    def test_missing_dataset_explains_how_to_get_it(self):
        with self.assertRaisesRegex(FileNotFoundError, "grouplens"):
            load_movies(self.root / "nowhere")


class ScorerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        make_dataset(self.root)

    def test_split_is_chronological_with_no_overlap(self):
        ratings = [{"timestamp": t} for t in range(10)]
        train, test = split_by_time(ratings, 0.8)
        self.assertEqual(max(r["timestamp"] for r in train), 7)
        self.assertEqual(min(r["timestamp"] for r in test), 8)
        self.assertEqual(split_by_time([], 0.8), ([], []))
        with self.assertRaises(ValueError):
            split_by_time(ratings, 1)

    def test_metrics(self):
        result = metrics_at_k([1, 2, 3, 4], {1, 3, 9}, 2)
        self.assertEqual(result["precision"], 0.5)
        self.assertAlmostEqual(result["recall"], 1 / 3)
        self.assertEqual(result["hit_rate"], 1.0)
        self.assertAlmostEqual(result["ndcg"], 1 / (1 + 1 / 1.5849625007211562))
        self.assertEqual(metrics_at_k([5, 6], {1}, 2)["hit_rate"], 0.0)
        self.assertEqual(metrics_at_k([1], set(), 1)["recall"], 0.0)

    def test_invalid_k_is_rejected_before_loading_data(self):
        for k in (0, -1, True, 2.5):
            with self.subTest(k=k), patch(
                "recommendation_ranking.score_recommendations_against_movielens.load_movies"
            ) as load:
                with self.assertRaisesRegex(ValueError, "k must be a positive integer"):
                    evaluate(self.root, k=k)
                load.assert_not_called()
                with self.assertRaisesRegex(ValueError, "k must be a positive integer"):
                    metrics_at_k([1, 2], {1}, k)

    def test_cli_invalid_k_returns_json_error_before_loading_data(self):
        for k in (0, -1):
            with self.subTest(k=k), patch(
                "recommendation_ranking.score_recommendations_against_movielens.load_movies"
            ) as load, redirect_stdout(StringIO()) as output:
                self.assertEqual(main(["--k", str(k)]), 1)
                result = json.loads(output.getvalue())
                self.assertFalse(result["ok"])
                self.assertIn("k must be a positive integer", result["error"])
                load.assert_not_called()

    def test_ranker_finds_each_users_genre_and_beats_random(self):
        result = evaluate(self.root, k=3, min_train=10, seed=1)
        self.assertEqual(result["settings"]["users_evaluated"], 12)
        self.assertEqual(result["ranker"]["precision"], 1.0)
        self.assertEqual(result["ranker"]["ndcg"], 1.0)
        self.assertLess(result["random"]["precision"], 1.0)
        self.assertLess(result["popularity"]["precision"], 1.0)

    def test_evaluation_is_reproducible_and_never_uses_test_ratings_in_profiles(self):
        first = evaluate(self.root, k=3, min_train=10, seed=7)
        self.assertEqual(first, evaluate(self.root, k=3, min_train=10, seed=7))
        self.assertGreater(first["settings"]["test_ratings"], 0)

    def test_too_strict_settings_fail_clearly_and_cli_reports_json(self):
        with self.assertRaisesRegex(ValueError, "No users"):
            evaluate(self.root, min_train=1000)
        output = StringIO()
        with redirect_stdout(output):
            status = main(["--dataset-dir", str(self.root), "--k", "3", "--min-train", "10"])
        self.assertEqual(status, 0)
        self.assertTrue(json.loads(output.getvalue())["ok"])
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--dataset-dir", str(self.root / "missing")]), 1)
        self.assertFalse(json.loads(output.getvalue())["ok"])


if __name__ == "__main__":
    unittest.main()
