# Test Running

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