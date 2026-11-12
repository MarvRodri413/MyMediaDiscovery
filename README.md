# MyMediaDiscovery
Our application uses the users media preferences to recommend new shows, movies, books, etc. The recommendations are based on ratings, genre, language, year production, and time commitment.

## Movie retrieval demo

The current application entry point is `python -m agent.agent_loop "your request"`.
It exposes keyword search while interpreting themes, retrieves local candidates,
and tops up from TMDB when needed. With keyword constraints, it fetches and caches
unknown tags before final local checks. Known-empty tags are reused. Each run is
limited to 30 movie-keyword lookups, with 10 candidates enriched per fetched page
and at most three TMDB pages. Cached enrichment also inspects at most three local
pages per pass. A retrieval/enrichment failure returns verified nonempty partial
results with a warning; if no verified results remain, it reports an actionable
error and exits nonzero. Successful empty searches still exit zero. Runtime
details are reused when already cached.
There are no saved preferences or scoring yet; the application displays five
results in local database order.

The separate smoke-test runner below retains its original first-page behavior.

The small runner uses Ollama's native tool calls directly, independently of
mini-swe-agent. It currently supports movies only. For a local test:

1. Activate your virtual environment and install `requirements.txt`.
2. Start Ollama (the desktop app or `ollama serve`) and download `qwen3:8b` with
   `ollama pull qwen3:8b`, or use another installed model with tool support.
3. Set `TMDB_API_KEY` in the project `.env` file as described in `.env.example`.

```bash
python -m agent_tools.run_recommendation_agent "Recommend some crime movies to me"
python -m agent_tools.run_recommendation_agent "Find horror or crime movies released before 2000" --model qwen3:8b
```

Ollama extracts supported filters into a `discover_movies` call. The runner
validates it with `execute_tool`, forces page 1 and caching, and returns up to
10 movies in the original TMDB response order. JSON output includes the applied
filters, source, and warnings. The entire fetched page is saved automatically to
`data/local/media.sqlite3`, even though only its first 10 movies are displayed.
The database can start empty and is created on first cache write.

Only `list_movie_genres` and `discover_movies` are exposed to this demo. It allows
up to three model turns for genre lookup or argument correction, then stops after
the first successful discovery. Empty results stay empty; the model cannot supply
titles from memory. There is no local-first lookup, ranking, evaluation, profile
update, or search expansion. Returned records are upstream candidates; this demo
does not fetch missing details or perform the final local eligibility checks.
The prompt requests exclusions only when explicitly stated by the user. Shared
validation rejects contradictory genre filters before retrieval and returns an
error to the model for correction. Including Crime does not exclude other genres.
Missing TMDB credentials and service failures stop the run and report directly;
they are not sent back to the model as argument errors.

## Native function tools

`agent_tools/native_tools.py` exposes the movie data functions for Ollama function
calling. `TOOLS` contains JSON schemas with descriptions and argument definitions;
`AVAILABLE_TOOLS` maps the same names to callable Python wrappers. The wrappers
convert dictionaries into the shared models and return JSON-compatible results.
Use `execute_tool(name, arguments)` for model-generated calls so the tool name
and arguments are validated against the complete schemas before a handler runs.
No shell commands, temporary files, model requests, or agent loop are required
inside these wrappers.

The available names are `search_movies`, `discover_movies`, `get_movie_details`,
`list_movie_genres`, `get_seed_recommendations`, `query_local_movies`, and
`filter_movies`, `search_keywords`, and `get_movie_keywords`.
Discovery/local/filter tools accept the `MovieFilters` fields
directly as named arguments, such as `max_runtime_minutes=100`. The wrappers
construct `MovieFilters` internally. Filtering takes the `movies` array from a
previous result, or a list containing detail results. Preserve retrieved metadata
rather than asking the model to reconstruct it.

`search_keywords(query, page=1)` returns possible keyword ID/name matches.
`get_movie_keywords(tmdb_id, cache=False)` returns a validated keyword snapshot.
With caching enabled it obtains real parent movie details if needed and persists
even an empty tag list. Movies returned from local storage expose `keyword_ids`:
null means unfetched; [] means fetched-empty. Local keyword matching supports
include/exclude IDs and independent `keyword_match` any/all semantics. It needs
no TMDB request. Missing tags never pass active keyword constraints.

Unspecified filter fields may be omitted or set to JSON `null` (Python `None`).
Date, runtime, language, and rating limits are then unrestricted. Null genre and
keyword lists become empty lists; matching modes default to `any` and `include_adult`
defaults to `false`. A missing preference does not require that movie metadata
field to be present. Actual limits, when supplied, are still validated/enforced.

Genre filters accept unique IDs from the checked-in supported movie catalog.
The native `list_movie_genres` tool returns that catalog without credentials or
network access; `TMDBClient.list_movie_genres()` remains the live upstream lookup.
Tool schemas enumerate the supported IDs and include `uniqueItems`. Some Ollama
Python SDK versions omit `uniqueItems` during serialization, so the descriptions
also request unique selections and `MovieFilters` enforces them during execution.

The harness owner can pass `TOOLS` to the Ollama SDK or HTTP API. For example,
with the Python `ollama` SDK installed and local Ollama running:

```python
import json
from ollama import chat
from agent_tools.native_tools import TOOLS, execute_tool

messages = [{"role": "user", "content": "Find English-language comedy candidates."}]
response = chat(model="qwen3:8b", messages=messages, tools=TOOLS, think=False)
messages.append(response.message)
for call in response.message.tool_calls or []:
    result = execute_tool(call.function.name, call.function.arguments)
    messages.append({
        "role": "tool",
        "tool_name": call.function.name,
        "content": json.dumps(result),
    })
```

This illustrates one tool-call turn. The harness owner handles tool errors,
repeats model requests with the accumulated messages, and decides when to stop.
Invalid arguments raise `jsonschema.ValidationError`; its `absolute_path`,
`instance`, and `validator_value` identify the parameter, invalid value, and
constraint (including allowed options for enum errors). Unknown tool names raise
`ValueError`. Existing model checks handle semantic constraints, and service
errors propagate unchanged. The harness should report errors as tool messages
and bound correction attempts. Successful results retain their existing format.
The registry does not automatically modify mini-swe-agent's default bash tool.
Remote tools load `TMDB_API_KEY` only when called. Local query/filter tools need
no API credentials. Optional `cache=True` saves remote metadata in the local
SQLite cache; local cache misses do not automatically trigger TMDB requests.

## Optional command-line interface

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
MovieLens ingestion and preference-based ranking remain separate work.
