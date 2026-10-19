"""Per-device SQLite movie cache; retrieval policy and user profiles live elsewhere.

Every operation initializes missing storage without resetting existing records.
Relative database paths resolve from the project root, not the working directory.
This module never calls TMDB. The caller decides what to fetch and cache.
"""

import sqlite3
from collections.abc import Iterable
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from media_data_sources.media_filtering_rules import filter_movies
from models import Movie, MovieFilters, MoviePage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "local" / "media.sqlite3"
PAGE_SIZE = 20


@contextmanager
def _connect(db_path: str | Path):
    path = Path(db_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS movies (
                tmdb_id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                release_date TEXT,
                genres_known INTEGER NOT NULL,
                original_language TEXT,
                overview TEXT,
                adult INTEGER CHECK (adult IN (0, 1)),
                runtime_minutes INTEGER,
                vote_average REAL,
                vote_count INTEGER,
                source TEXT,
                fetched_at TEXT
            );
            CREATE TABLE IF NOT EXISTS movie_genres (
                tmdb_id INTEGER NOT NULL REFERENCES movies(tmdb_id) ON DELETE CASCADE,
                genre_id INTEGER NOT NULL,
                PRIMARY KEY (tmdb_id, genre_id)
            );
            CREATE INDEX IF NOT EXISTS movie_genres_by_genre
                ON movie_genres (genre_id, tmdb_id);
        """)
        with connection:
            yield connection


def initialize_database(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create a local database and tables if absent; preserve existing data."""
    with _connect(db_path):
        pass


def upsert_movies(db_path: str | Path, movies: Iterable[Movie]) -> None:
    """Save a batch atomically, retaining known fields when incoming values are None.

    Known genre lists replace existing relationships; an empty list clears them.
    An unknown list (None) preserves prior knowledge. fetched_at records the most
    recently supplied non-null timestamp, not freshness of each individual field.
    """
    with _connect(db_path) as connection:
        for movie in movies:
            values = asdict(movie)
            values["genres_known"] = int(movie.genre_ids is not None)
            connection.execute("""
                INSERT INTO movies (
                    tmdb_id, title, release_date, genres_known, original_language,
                    overview, adult, runtime_minutes, vote_average, vote_count,
                    source, fetched_at
                ) VALUES (
                    :tmdb_id, :title, :release_date, :genres_known, :original_language,
                    :overview, :adult, :runtime_minutes, :vote_average, :vote_count,
                    :source, :fetched_at
                ) ON CONFLICT (tmdb_id) DO UPDATE SET
                    title = excluded.title,
                    release_date = COALESCE(excluded.release_date, movies.release_date),
                    genres_known = MAX(excluded.genres_known, movies.genres_known),
                    original_language = COALESCE(excluded.original_language, movies.original_language),
                    overview = COALESCE(excluded.overview, movies.overview),
                    adult = COALESCE(excluded.adult, movies.adult),
                    runtime_minutes = COALESCE(excluded.runtime_minutes, movies.runtime_minutes),
                    vote_average = COALESCE(excluded.vote_average, movies.vote_average),
                    vote_count = COALESCE(excluded.vote_count, movies.vote_count),
                    source = COALESCE(excluded.source, movies.source),
                    fetched_at = COALESCE(excluded.fetched_at, movies.fetched_at)
            """, values)
            if movie.genre_ids is not None:
                connection.execute("DELETE FROM movie_genres WHERE tmdb_id = ?", (movie.tmdb_id,))
                connection.executemany(
                    "INSERT OR IGNORE INTO movie_genres (tmdb_id, genre_id) VALUES (?, ?)",
                    ((movie.tmdb_id, genre_id) for genre_id in movie.genre_ids),
                )


def _read_movie(connection: sqlite3.Connection, row: sqlite3.Row) -> Movie:
    fields = dict(row)
    known = fields.pop("genres_known")
    fields["adult"] = bool(fields["adult"]) if fields["adult"] is not None else None
    # Genres are a set; return them in a stable ID order.
    fields["genre_ids"] = [genre[0] for genre in connection.execute(
        "SELECT genre_id FROM movie_genres WHERE tmdb_id = ? ORDER BY genre_id",
        (fields["tmdb_id"],),
    )] if known else None
    return Movie(**fields)


def get_local_movie(db_path: str | Path, tmdb_id: int) -> Movie | None:
    """Return cached metadata with its original provider, or None on a cache miss."""
    with _connect(db_path) as connection:
        row = connection.execute("SELECT * FROM movies WHERE tmdb_id = ?", (tmdb_id,)).fetchone()
        return _read_movie(connection, row) if row is not None else None


def query_local_movies(
    db_path: str | Path, filters: MovieFilters, title: str | None = None, page: int = 1,
) -> MoviePage:
    """Retrieve 20 eligible movies per page, ordered by TMDB ID.

    Title matching uses literal substring search and SQLite's ASCII case folding.
    SQL narrows candidates first. Shared checks run before eligible pagination,
    so malformed or incomplete metadata cannot leave gaps between result pages.
    """
    if type(page) is not int or page < 1:
        raise ValueError("page must be a positive integer")
    conditions, params = [], []
    if title is not None:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a nonempty string")
        conditions.append("instr(lower(m.title), lower(?)) > 0")
        params.append(title.strip())
    if not filters.include_adult:
        conditions.append("m.adult = 0")
    for field, column, operator in (
        ("release_date_from", "release_date", ">="),
        ("release_date_to", "release_date", "<="),
        ("max_runtime_minutes", "runtime_minutes", "<="),
        ("original_language", "original_language", "="),
        ("min_vote_average", "vote_average", ">="),
        ("min_vote_count", "vote_count", ">="),
    ):
        value = getattr(filters, field)
        if value is not None:
            conditions.append(f"m.{column} {operator} ?")
            params.append(value)
    if filters.max_runtime_minutes is not None:
        conditions.append("m.runtime_minutes > 0")
    if filters.include_genre_ids or filters.exclude_genre_ids:
        conditions.append("m.genres_known = 1")
    if filters.include_genre_ids:
        ids = sorted(set(filters.include_genre_ids))
        placeholders = ",".join("?" for _ in ids)
        selection = f"SELECT 1 FROM movie_genres g WHERE g.tmdb_id = m.tmdb_id AND g.genre_id IN ({placeholders})"
        if filters.genre_match == "any":
            conditions.append(f"EXISTS ({selection})")
        else:
            conditions.append(f"(SELECT COUNT(*) FROM ({selection})) = ?")
        params.extend(ids)
        if filters.genre_match == "all":
            params.append(len(ids))
    if filters.exclude_genre_ids:
        placeholders = ",".join("?" for _ in filters.exclude_genre_ids)
        conditions.append(
            f"NOT EXISTS (SELECT 1 FROM movie_genres g WHERE g.tmdb_id = m.tmdb_id AND g.genre_id IN ({placeholders}))"
        )
        params.extend(filters.exclude_genre_ids)

    where = " AND ".join(conditions) if conditions else "1 = 1"
    offset, eligible_count, movies = (page - 1) * PAGE_SIZE, 0, []
    with _connect(db_path) as connection:
        rows = connection.execute(f"SELECT m.* FROM movies m WHERE {where} ORDER BY m.tmdb_id", params)
        for row in rows:
            movie = _read_movie(connection, row)
            if not filter_movies([movie], filters).eligible_movies:
                continue
            eligible_count += 1
            if eligible_count <= offset:
                continue
            movies.append(movie)
            if len(movies) > PAGE_SIZE:
                break
    return MoviePage(
        movies=movies[:PAGE_SIZE], source="local", page=page,
        has_more=len(movies) > PAGE_SIZE, applied_filters=deepcopy(filters),
        warnings=[
            "Local results cover only cached movies, not the full TMDB catalog.",
            "Movies missing required metadata are omitted and may need enrichment.",
        ],
    )
