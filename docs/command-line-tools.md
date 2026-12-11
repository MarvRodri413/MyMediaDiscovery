# Optional command-line interface

The current tools support movies. Activate the project virtual environment and
run commands from the project root. Copy `.env.example` to `.env` and supply your
`TMDB_API_KEY` for remote requests; keep the real `.env` out of Git.

`agent_tools/media.py` consolidates the former `find_media.py`,
`get_media_details.py`, and `media_filter.py` entry points. It parses inputs,
calls the existing data-layer functions, and prints JSON. Retrieval, storage,
and filtering logic remain in `media_data_sources/`.

```bash
python -m agent_tools.media --help
python -m agent_tools.media genres
python -m agent_tools.media keyword-search --query feminism
python -m agent_tools.media keywords --tmdb-id 603 --cache
python -m agent_tools.media search --title "The Matrix" --year 1999 --cache
python -m agent_tools.media details --tmdb-id 603 --cache
python -m agent_tools.media local --filters '{"max_runtime_minutes":140}'
```

The `genres` command works offline and returns the same supported catalog as
the native tool. Keep using `--filters` JSON for combined criteria; unknown or
duplicate genre IDs return a JSON error with exit code 2 before data access.

The optional shell-command catalog in `agent/tools.yaml` documents the CLI
commands and JSON filter fields. Native function calling uses the schemas in
`agent_tools/native_tools.py` directly; it does not load the shell catalog.

Remote results are cached only with `--cache`. SQLite storage is created on first
use at `data/local/media.sqlite3` and is ignored by Git. Use `--db` to select another
local database. The tools do not automatically switch sources or relax filters;
the agent chooses its next action based on results and warnings.

SQLite migrations acquire a write reservation before inspecting the schema,
waiting up to five seconds for another writer. Concurrent initializers recheck
the schema after acquiring the reservation. Failed migrations/writes roll back
and connections close; an exhausted wait is reported as a cache failure.

Successful commands return `{"ok": true, "data": ...}`. Failures return
`{"ok": false, "error": ...}` with a nonzero exit code. `--help` prints ordinary
help text. To pass candidates between separate shell invocations:

```bash
python -m agent_tools.media discover --filters '{"include_genre_ids":[35]}' > /tmp/candidates.json
python -m agent_tools.media filter --input /tmp/candidates.json --filters '{"include_genre_ids":[35]}'
```

List results can omit runtime. Fetch details for relevant candidates before
applying runtime constraints; `details --cache` saves that additional metadata.
MovieLens ingestion remains separate work. Backend preference scoring is described
above and is integrated into the main movie-request entry point.