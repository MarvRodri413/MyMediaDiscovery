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
from models import Keyword, Movie, MovieFilters, MovieKeywords, MoviePage, validate_movie_popularity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "local" / "media.sqlite3"
PAGE_SIZE = 20
SQLITE_TIMEOUT_SECONDS = 5.0
SCHEMA_VERSION = 3


@contextmanager
def _connect(db_path: str | Path):
    path = Path(db_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=SQLITE_TIMEOUT_SECONDS)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
            with connection:
                # Migration writes need a reservation; ordinary upgraded-cache reads do not.
                connection.execute("BEGIN IMMEDIATE")
                # Another opener may have completed the migration while this one waited.
                if connection.execute("PRAGMA user_version").fetchone()[0] < SCHEMA_VERSION:
                    _migrate(connection)
                    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        with connection:
            yield connection


def _migrate(connection: sqlite3.Connection) -> None:
    """Create missing tables and extend older caches in one transaction."""
    connection.execute("""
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
            )
    """)
    connection.execute("""
            CREATE TABLE IF NOT EXISTS movie_genres (
                tmdb_id INTEGER NOT NULL REFERENCES movies(tmdb_id) ON DELETE CASCADE,
                genre_id INTEGER NOT NULL,
                PRIMARY KEY (tmdb_id, genre_id)
            )
    """)
    connection.execute("""
            CREATE INDEX IF NOT EXISTS movie_genres_by_genre
                ON movie_genres (genre_id, tmdb_id)
    """)
    # Each ALTER runs only if its column is missing, preserving existing databases.
    # Versionless caches can already contain some columns from earlier releases.
    columns = {row[1] for row in connection.execute("PRAGMA table_info(movies)")}
    # Remove the abandoned skip flag from caches opened by the earlier design.
    if "skip" in columns:
        connection.execute("ALTER TABLE movies DROP COLUMN skip")
    connection.execute("DROP TABLE IF EXISTS movie_skip_reasons")
    if "popularity" not in columns:
        connection.execute("ALTER TABLE movies ADD COLUMN popularity REAL")
    if "keywords_known" not in columns:
        connection.execute("ALTER TABLE movies ADD COLUMN keywords_known INTEGER NOT NULL DEFAULT 0 CHECK (keywords_known IN (0, 1))")
    if "keywords_fetched_at" not in columns:
        connection.execute("ALTER TABLE movies ADD COLUMN keywords_fetched_at TEXT")
    connection.execute("""
        CREATE TABLE IF NOT EXISTS keywords (
            keyword_id INTEGER PRIMARY KEY CHECK (keyword_id > 0),
            name TEXT CHECK (name IS NULL OR length(trim(name)) > 0)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS movie_keywords (
            tmdb_id INTEGER NOT NULL REFERENCES movies(tmdb_id) ON DELETE CASCADE,
            keyword_id INTEGER NOT NULL REFERENCES keywords(keyword_id),
            PRIMARY KEY (tmdb_id, keyword_id)
        )
    """)
    connection.execute("CREATE INDEX IF NOT EXISTS movie_keywords_by_keyword ON movie_keywords (keyword_id, tmdb_id)")


def initialize_database(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create a local database and tables if absent; preserve existing data."""
    with _connect(db_path):
        pass


def upsert_movies(db_path: str | Path, movies: Iterable[Movie]) -> None:
    """Save a batch atomically, retaining known fields when incoming values are None.

    Known genre/keyword lists replace existing relationships; empty lists clear them.
    Unknown lists (None) preserve prior knowledge. fetched_at records the most
    recently supplied non-null timestamp, not freshness of each individual field.
    """
    with _connect(db_path) as connection:
        for movie in movies:
            # Records are mutable; validate again at the persistence boundary.
            validate_movie_popularity(movie.popularity)
            values = asdict(movie)
            # REAL scores can exceed SQLite's signed-integer range even when a
            # caller supplied a finite Python integer; bind them as floats.
            values["popularity"] = float(movie.popularity) if movie.popularity is not None else None
            values["genres_known"] = int(movie.genre_ids is not None)
            connection.execute("""
                INSERT INTO movies (
                    tmdb_id, title, release_date, genres_known, original_language,
                    overview, adult, runtime_minutes, vote_average, vote_count,
                    source, fetched_at, popularity
                ) VALUES (
                    :tmdb_id, :title, :release_date, :genres_known, :original_language,
                    :overview, :adult, :runtime_minutes, :vote_average, :vote_count,
                    :source, :fetched_at, :popularity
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
                    fetched_at = COALESCE(excluded.fetched_at, movies.fetched_at),
                    popularity = COALESCE(excluded.popularity, movies.popularity)
            """, values)
            if movie.genre_ids is not None:
                connection.execute("DELETE FROM movie_genres WHERE tmdb_id = ?", (movie.tmdb_id,))
                connection.executemany(
                    "INSERT OR IGNORE INTO movie_genres (tmdb_id, genre_id) VALUES (?, ?)",
                    ((movie.tmdb_id, genre_id) for genre_id in movie.genre_ids),
                )
            # Keywords previously disappeared during cache round trips.
            # Save known snapshots, including [], while an unknown value preserves existing tags.
            if movie.keyword_ids is not None:
                _replace_keyword_ids(connection, movie.tmdb_id, movie.keyword_ids)


def _upsert_keywords(connection: sqlite3.Connection, keywords: Iterable[Keyword]) -> None:
    for keyword in keywords:
        if (type(keyword.id) is not int or keyword.id <= 0
                or not isinstance(keyword.name, str) or not keyword.name.strip()):
            raise ValueError("Keywords require positive integer IDs and nonempty names")
        connection.execute("""
            INSERT INTO keywords (keyword_id, name) VALUES (?, ?)
            ON CONFLICT (keyword_id) DO UPDATE SET name = excluded.name
        """, (keyword.id, keyword.name))


def upsert_keywords(db_path: str | Path, keywords: Iterable[Keyword]) -> None:
    """Save keyword names atomically, without fetching metadata or tagging movies."""
    with _connect(db_path) as connection:
        _upsert_keywords(connection, keywords)


def _replace_keyword_ids(connection: sqlite3.Connection, tmdb_id: int,
                         keyword_ids: list[int], fetched_at: str | None = None) -> None:
    if not isinstance(keyword_ids, list) or any(type(value) is not int or value <= 0 for value in keyword_ids):
        raise ValueError("keyword_ids must be a list of positive integers")
    connection.execute("DELETE FROM movie_keywords WHERE tmdb_id = ?", (tmdb_id,))
    for keyword_id in set(keyword_ids):
        # Movie records may have IDs before their display names have been fetched.
        connection.execute("INSERT OR IGNORE INTO keywords (keyword_id) VALUES (?)", (keyword_id,))
        connection.execute("INSERT INTO movie_keywords (tmdb_id, keyword_id) VALUES (?, ?)",
                           (tmdb_id, keyword_id))
    connection.execute("UPDATE movies SET keywords_known = 1, keywords_fetched_at = ? WHERE tmdb_id = ?",
                       (fetched_at, tmdb_id))


def replace_movie_keywords(db_path: str | Path, result: MovieKeywords) -> None:
    """Save a fetched keyword snapshot for an already cached movie, atomically."""
    with _connect(db_path) as connection:
        if connection.execute("SELECT 1 FROM movies WHERE tmdb_id = ?", (result.tmdb_id,)).fetchone() is None:
            raise ValueError("Cache the movie details before saving its keywords")
        _upsert_keywords(connection, result.keywords)
        _replace_keyword_ids(connection, result.tmdb_id,
                             [keyword.id for keyword in result.keywords], result.fetched_at)


def get_local_movie_keywords(db_path: str | Path, tmdb_id: int) -> list[int] | None:
    """Return cached IDs, [] for known-empty, or None for unknown/a cache miss."""
    movie = get_local_movie(db_path, tmdb_id)
    return movie.keyword_ids if movie is not None else None


def _read_movie(connection: sqlite3.Connection, row: sqlite3.Row) -> Movie:
    fields = dict(row)
    known = fields.pop("genres_known")
    keywords_known = fields.pop("keywords_known")
    fields.pop("keywords_fetched_at")
    fields["adult"] = bool(fields["adult"]) if fields["adult"] is not None else None
    # Genres are a set; return them in a stable ID order.
    fields["genre_ids"] = [genre[0] for genre in connection.execute(
        "SELECT genre_id FROM movie_genres WHERE tmdb_id = ? ORDER BY genre_id",
        (fields["tmdb_id"],),
    )] if known else None
    fields["keyword_ids"] = [keyword[0] for keyword in connection.execute(
        "SELECT keyword_id FROM movie_keywords WHERE tmdb_id = ? ORDER BY keyword_id",
        (fields["tmdb_id"],),
    )] if keywords_known else None
    return Movie(**fields)


def get_local_movie(db_path: str | Path, tmdb_id: int) -> Movie | None:
    """Return cached metadata with its original provider, or None on a cache miss."""
    with _connect(db_path) as connection:
        row = connection.execute("SELECT * FROM movies WHERE tmdb_id = ?", (tmdb_id,)).fetchone()
        return _read_movie(connection, row) if row is not None else None


def query_local_movies(
    db_path: str | Path, filters: MovieFilters, title: str | None = None, page: int = 1,
    *, exclude_ids: Iterable[int] = (),
) -> MoviePage:
    """Retrieve 20 eligible movies per page, ordered by TMDB ID.

    Title matching uses literal substring search and SQLite's ASCII case folding.
    SQL narrows candidates first. Shared checks run before eligible pagination,
    so malformed or incomplete metadata cannot leave gaps between result pages.
    """
    return _query_movies(db_path, filters, title, page, allow_missing=False, exclude_ids=exclude_ids)


def query_local_candidates(db_path: str | Path, filters: MovieFilters, page: int = 1,
                           *, exclude_ids: Iterable[int] = ()) -> MoviePage:
    """Include unknown required metadata for enrichment, rejecting known mismatches.

    These are candidates, not verified results. Always apply filter_movies after
    enrichment. Capture pages before refreshing metadata to keep offsets stable.
    """
    return _query_movies(db_path, filters, None, page, allow_missing=True, exclude_ids=exclude_ids)


def _query_movies(db_path, filters, title, page, *, allow_missing, exclude_ids):
    if type(page) is not int or page < 1:
        raise ValueError("page must be a positive integer")
    conditions, params = [], []
    excluded = sorted(set(exclude_ids))
    if excluded:
        conditions.append(f"m.tmdb_id NOT IN ({','.join('?' for _ in excluded)})")
        params.extend(excluded)
    if title is not None:
        if not isinstance(title, str) or not title.strip():
            raise ValueError("title must be a nonempty string")
        conditions.append("instr(lower(m.title), lower(?)) > 0")
        params.append(title.strip())
    if not filters.include_adult:
        conditions.append("(m.adult = 0 OR m.adult IS NULL)" if allow_missing else "m.adult = 0")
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
            condition = f"m.{column} {operator} ?"
            conditions.append(f"({condition} OR m.{column} IS NULL)" if allow_missing else condition)
            params.append(value)
    if filters.max_runtime_minutes is not None:
        conditions.append("(m.runtime_minutes > 0 OR m.runtime_minutes IS NULL)" if allow_missing else "m.runtime_minutes > 0")
    genre_conditions = []
    if filters.include_genre_ids or filters.exclude_genre_ids:
        genre_conditions.append("m.genres_known = 1")
    if filters.include_genre_ids:
        ids = sorted(set(filters.include_genre_ids))
        placeholders = ",".join("?" for _ in ids)
        selection = f"SELECT 1 FROM movie_genres g WHERE g.tmdb_id = m.tmdb_id AND g.genre_id IN ({placeholders})"
        if filters.genre_match == "any":
            genre_conditions.append(f"EXISTS ({selection})")
        else:
            genre_conditions.append(f"(SELECT COUNT(*) FROM ({selection})) = ?")
        params.extend(ids)
        if filters.genre_match == "all":
            params.append(len(ids))
    if filters.exclude_genre_ids:
        placeholders = ",".join("?" for _ in filters.exclude_genre_ids)
        genre_conditions.append(
            f"NOT EXISTS (SELECT 1 FROM movie_genres g WHERE g.tmdb_id = m.tmdb_id AND g.genre_id IN ({placeholders}))"
        )
        params.extend(filters.exclude_genre_ids)

    if genre_conditions:
        condition = " AND ".join(genre_conditions)
        conditions.append(f"(m.genres_known = 0 OR ({condition}))" if allow_missing else condition)

    keyword_conditions = []
    if filters.include_keyword_ids or filters.exclude_keyword_ids:
        keyword_conditions.append("m.keywords_known = 1")
    if filters.include_keyword_ids:
        ids = sorted(set(filters.include_keyword_ids))
        placeholders = ",".join("?" for _ in ids)
        selection = f"SELECT 1 FROM movie_keywords k WHERE k.tmdb_id = m.tmdb_id AND k.keyword_id IN ({placeholders})"
        if filters.keyword_match == "any":
            keyword_conditions.append(f"EXISTS ({selection})")
        else:
            keyword_conditions.append(f"(SELECT COUNT(*) FROM ({selection})) = ?")
        params.extend(ids)
        if filters.keyword_match == "all":
            params.append(len(ids))
    if filters.exclude_keyword_ids:
        placeholders = ",".join("?" for _ in filters.exclude_keyword_ids)
        keyword_conditions.append(
            f"NOT EXISTS (SELECT 1 FROM movie_keywords k WHERE k.tmdb_id = m.tmdb_id AND k.keyword_id IN ({placeholders}))"
        )
        params.extend(filters.exclude_keyword_ids)

    if keyword_conditions:
        condition = " AND ".join(keyword_conditions)
        conditions.append(f"(m.keywords_known = 0 OR ({condition}))" if allow_missing else condition)

    where = " AND ".join(conditions) if conditions else "1 = 1"
    offset, eligible_count, movies = (page - 1) * PAGE_SIZE, 0, []
    with _connect(db_path) as connection:
        rows = connection.execute(f"SELECT m.* FROM movies m WHERE {where} ORDER BY m.tmdb_id", params)
        for row in rows:
            movie = _read_movie(connection, row)
            if not allow_missing and not filter_movies([movie], filters).eligible_movies:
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
            ("Candidates with unknown metadata require enrichment and final hard checks."
             if allow_missing else "Movies missing required metadata are omitted and may need enrichment."),
        ],
    )
