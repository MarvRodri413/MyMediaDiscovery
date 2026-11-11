"""Keyword data contracts and validation before retrieval."""

import json
import unittest
from dataclasses import asdict

from models import Keyword, KeywordPage, Movie, MovieFilters, MovieKeywords


class KeywordModelTests(unittest.TestCase):
    def test_keyword_results_are_json_compatible_and_preserve_identity(self):
        keyword = Keyword(id=2383, name="feminism")
        page = KeywordPage(keywords=[keyword], page=2, has_more=True)
        result = MovieKeywords(tmdb_id=603, keywords=[keyword], fetched_at="2026-11-11T00:00:00+00:00")
        self.assertEqual(json.loads(json.dumps(asdict(page))), {
            "keywords": [{"id": 2383, "name": "feminism"}], "page": 2, "has_more": True,
        })
        self.assertEqual(asdict(result)["tmdb_id"], 603)
        self.assertEqual(asdict(result)["keywords"], asdict(page)["keywords"])

    def test_unknown_and_known_empty_movie_keywords_remain_distinct(self):
        unknown = Movie(tmdb_id=1, title="Unknown")
        known_empty = Movie(tmdb_id=2, title="No tags", keyword_ids=[])
        self.assertIsNone(asdict(unknown)["keyword_ids"])
        self.assertEqual(asdict(known_empty)["keyword_ids"], [])

    def test_null_keyword_filters_equal_unrestricted_defaults(self):
        filters = MovieFilters(include_keyword_ids=None, exclude_keyword_ids=None, keyword_match=None)
        self.assertEqual(filters, MovieFilters())
        self.assertEqual(filters.include_keyword_ids, [])
        self.assertEqual(filters.exclude_keyword_ids, [])
        self.assertEqual(filters.keyword_match, "any")

    def test_keyword_ids_are_open_ended_positive_unique_integers(self):
        for field in ("include_keyword_ids", "exclude_keyword_ids"):
            with self.subTest(field=field):
                values = [2383, 9999999]
                filters = MovieFilters(**{field: values})
                self.assertEqual(getattr(filters, field), values)
            for invalid in ([0], [-1], [True], [1.5], ["2383"], [2383, 2383], "2383", (2383,)):
                with self.subTest(field=field, invalid=invalid), self.assertRaises(ValueError):
                    MovieFilters(**{field: invalid})

    def test_keyword_conflicts_respect_any_and_all_matching(self):
        for mode, included, excluded in (
            ("any", [2383], [2383]),
            ("any", [2383, 11001], [2383, 11001]),
            ("all", [2383, 11001], [2383]),
        ):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "Contradictory keyword"):
                MovieFilters(include_keyword_ids=included, exclude_keyword_ids=excluded, keyword_match=mode)
        filters = MovieFilters(include_keyword_ids=[2383, 11001], exclude_keyword_ids=[2383])
        self.assertEqual(filters.include_keyword_ids, [2383, 11001])

    def test_keyword_and_genre_modes_are_independent(self):
        filters = MovieFilters(include_genre_ids=[18, 35], genre_match="all",
                               include_keyword_ids=[2383, 11001], keyword_match="any")
        self.assertEqual(filters.genre_match, "all")
        self.assertEqual(filters.keyword_match, "any")
        for invalid in ("either", "ALL", 1, True, []):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                MovieFilters(keyword_match=invalid)


if __name__ == "__main__":
    unittest.main()
