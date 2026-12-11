# Agent design and choices

This explains how the language model is used in MyMediaDiscovery and why it was set
up this way. The model understands the request, and ordinary
code does everything that must be correct.

## What the model does, and what it does not

The model (Ollama, `qwen3:8b`) has to turn a request such as "a funny movie
under two hours" into filters. It never names movies and never ranks them.

Movies come only from the local database and TMDB, and ranking is plain code in
`recommendation_ranking/`. This means the app cannot recommend a movie that does not
exist, and results can be checked and tested without a model.

## The tool-calling loop (`agent/agent_filters.py`)

- The model can call three tools: `list_movie_genres`, `search_keywords` and
  `submit_movie_filters`. It cannot search for or fetch movies while parsing.
- It gets at most **3 turns**. If it has not submitted valid filters by then, the
  request stops with a clear error.
- Settings are `temperature` 0.2 (more consistent answers), thinking off, and a
  120-second timeout.
- The system prompt includes today's date (for "recent" or "last year") and the list
  of supported genres, so the model does not have to look them up or guess IDs.
- The prompt maps everyday words to genres (for example funny, silly and goofy all
  mean Comedy).

## Checking the model's output

The model's answer is never trusted as-is. Submitted filters are checked in two steps:

1. A JSON schema checks the structure and allowed values.
2. `MovieFilters` checks the rules that need logic, such as contradictory genres or
   dates in the wrong order.

If a check fails, the error message goes back to the model so it can fix its
arguments. If Ollama or TMDB is down, retrying with new arguments would not help, so
the request stops and shows the problem.

## Hard filters and soft preferences

Filters from the request are hard: a movie that breaks one is never shown. Saved
preferences (sliders and the learned profile) are soft: they only change the order of
movies that already passed the filters. A saved preference never becomes a filter.

Movies the user disliked are the one exception. They are excluded before ranking.

## Topics and keywords

A theme such as "feminism" or "time travel" is matched to TMDB keywords through
`search_keywords`. The model must use real keyword IDs and must not invent them.

**Current policy:** if no keyword matches the topic, the request stops and the model
explains the limitation, instead of quietly dropping the topic or substituting a
genre. This avoids showing results that do not match what was asked. The cost is that
unusual topics (for example "romance on a boat") can end in a message and no
recommendations. Mood and genre words (silly, spooky, romantic) are treated as genres,
not keywords, so they are not affected.

## Limits that keep a request bounded

- At most three TMDB pages, 30 detail lookups and 30 keyword lookups per request,
  and a pool of 60 movies.
- If TMDB fails partway, the app returns movies it already verified with a warning.
  If there are none, it reports an error instead of saying "no movies found".

## Safety

`check_request_safety` in `user_display/user_display.py` blocks explicit or
filter-bypass requests before anything else runs. It is a simple word list, so it can
block harmless requests and miss rephrased ones. Adult titles are excluded separately.

## Privacy and the web page

Profiles store movie IDs and derived weights, never raw ratings. The web page works on
a copy of the chosen profile in `data/local/web_sessions/`, so sample profiles never
change. API keys stay in `.env`, which is not committed.

## Known limitations

- Quality depends on the model. A small local model can misread an unusual request.
- Topic matching depends on TMDB keywords existing for the theme.
- The first request after starting Ollama can be slow while the model loads.