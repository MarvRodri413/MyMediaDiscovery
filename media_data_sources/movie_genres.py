"""Supported TMDB movie genres and offline validation of requested selections.

Source: TMDB's staff-published movie genre list, reviewed 2026-10-19:
https://www.themoviedb.org/talk/5daf6eb0ae36680011d7e6ee
Endpoint documentation: https://developer.themoviedb.org/reference/genre-movie-list

This is a checked-in supported catalog, not a live API response. To update it,
compare TMDBClient.list_movie_genres() with this mapping and review the changes.
Importing or validating here requires no credentials, network, or database.
"""

SUPPORTED_MOVIE_GENRES: dict[int, str] = {
    28: "Action",
    12: "Adventure",
    16: "Animation",
    35: "Comedy",
    80: "Crime",
    99: "Documentary",
    18: "Drama",
    10751: "Family",
    14: "Fantasy",
    36: "History",
    27: "Horror",
    10402: "Music",
    9648: "Mystery",
    10749: "Romance",
    878: "Science Fiction",
    10770: "TV Movie",
    53: "Thriller",
    10752: "War",
    37: "Western",
}


def validate_genre_ids(ids: list[int], field_name: str) -> None:
    """Reject unsupported, repeated, or incorrectly typed filter selections.

    An empty list means no restriction. The caller normalizes omitted/None
    selections to [] before validation. Valid input is left unchanged.
    This validates request filters, not genre metadata on retrieved movies.
    """
    if not isinstance(ids, list) or any(type(genre_id) is not int for genre_id in ids):
        raise ValueError(f"{field_name} must be a list of integer genre IDs")

    unsupported = sorted(set(ids) - SUPPORTED_MOVIE_GENRES.keys())
    if unsupported:
        options = ", ".join(f"{genre_id}={name}" for genre_id, name in SUPPORTED_MOVIE_GENRES.items())
        raise ValueError(
            f"{field_name} contains unsupported genre IDs {unsupported}. Supported genres: {options}"
        )
    if len(ids) != len(set(ids)):
        raise ValueError(f"{field_name} must not contain duplicate genre IDs: {ids}")
