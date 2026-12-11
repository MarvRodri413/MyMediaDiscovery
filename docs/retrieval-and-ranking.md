# Movie retrieval and ranking

The current application entry point is `python -m agent.agent_loop "your request"`.
Before retrieval, `build_request_context()` loads validated local settings (all
unset when missing) alongside the original request and its hard filters. These
remain separate: a saved soft preference never becomes an eligibility constraint.
Invalid saved settings produce a clear error without changing the file.

The parser submits constraints through the agent-only `submit_movie_filters`
tool, reusing the shared filter schema and `MovieFilters` validation locally.
It does not discover or cache movie candidates during parsing. Genre lookup is
offline; resolving an explicitly requested theme can still call TMDB keyword
search. The native data tool `discover_movies` retains its actual retrieval behavior.

The application retrieves local candidates
and tops up from TMDB when needed. With keyword constraints, it fetches and caches
unknown tags before final local checks. Known-empty tags are reused. Each run is
limited to 30 movie-keyword lookups, with 10 candidates enriched per fetched page
and at most three TMDB pages. Cached enrichment also inspects at most three local
pages per pass. A retrieval/enrichment failure returns verified nonempty partial
results with a warning; if no verified results remain, it reports an actionable
error and exits nonzero. Successful empty searches still exit zero. Runtime
details are reused when already cached.
The application displays up to five results while seeking ten eligible candidates.
With active saved settings it enriches, scores, and selects movies using those
preferences; current hard constraints always determine eligibility. With everything
unset it retains the existing retrieval path and local database order. Settings are
never rewritten by a movie request. Missing preference evidence is reported with
a warning when it affects the selected recommendations.

## Candidate pool and scoring APIs

`find_movies(filters, preferences=settings)` gathers a bounded pool when settings
are active, paginates cached candidates, and fills needed metadata with shared
detail/keyword request limits. `score_candidates(movies, constraints, settings)`
enforces hard constraints first, then returns scores, component evidence, coverage,
and rejection reasons. All-unset settings preserve eligible order without hidden
weights. Popularity is now retained in movie records and existing caches migrate
automatically without losing data.

See [the scoring contract](docs/scoring.md) for API usage, fixed slider mappings,
rating confidence and the conservative missing-evidence policy.
`select_recommendations(result, count=5)` returns scored records with their explanations.
The main loop returns ordinary movie dictionaries, preserving compatibility with
the data tools. Expansion seeks ten eligible candidates or complete scoring evidence
for the leading five, stopping at source exhaustion, three discovery pages, or the
60-movie pool cap. Detail and keyword requests retain their separate 30-attempt
budgets across the entire request. Low scores alone do not impose an extra search
threshold or exclusion rule.