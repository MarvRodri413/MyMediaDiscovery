"""Offline checks for supported genre selections before retrieval."""

import unittest

from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES, validate_genre_ids


class MovieGenreTests(unittest.TestCase):
    def test_multiple_supported_genres_preserve_input(self):
        ids = [27, 80]
        self.assertIsNone(validate_genre_ids(ids, "include_genre_ids"))
        self.assertEqual(ids, [27, 80])
        self.assertEqual(SUPPORTED_MOVIE_GENRES[27], "Horror")
        self.assertEqual(SUPPORTED_MOVIE_GENRES[80], "Crime")

    def test_empty_selection_is_valid(self):
        self.assertIsNone(validate_genre_ids([], "include_genre_ids"))

    def test_full_supported_selection_is_valid(self):
        self.assertIsNone(validate_genre_ids(list(SUPPORTED_MOVIE_GENRES), "exclude_genre_ids"))

    def test_unknown_ids_report_field_invalid_values_and_supported_options(self):
        with self.assertRaises(ValueError) as caught:
            validate_genre_ids([27, 999999], "exclude_genre_ids")
        message = str(caught.exception)
        for detail in ("exclude_genre_ids", "999999", "27=Horror", "80=Crime"):
            self.assertIn(detail, message)

    def test_nonpositive_and_tv_only_ids_are_unsupported(self):
        for genre_id in (0, -1, 10759):
            with self.subTest(genre_id=genre_id), self.assertRaises(ValueError):
                validate_genre_ids([genre_id], "include_genre_ids")

    def test_incorrect_containers_and_item_types_are_rejected(self):
        for ids in (None, "horror", 27, (27, 80), {27}, ["27"], [27.0], [True], [None], [[]]):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "include_genre_ids"):
                validate_genre_ids(ids, "include_genre_ids")

    def test_duplicates_are_rejected_without_modifying_input(self):
        ids = [27, 80, 27]
        with self.assertRaisesRegex(ValueError, "include_genre_ids.*duplicate"):
            validate_genre_ids(ids, "include_genre_ids")
        self.assertEqual(ids, [27, 80, 27])


if __name__ == "__main__":
    unittest.main()
