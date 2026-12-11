# Native function tools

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