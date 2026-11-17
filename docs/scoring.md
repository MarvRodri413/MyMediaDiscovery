# Candidate enrichment and scoring contract

The main CLI now uses the bounded pool, scorer, final selection, and expansion
policy when saved settings are active. It displays up to five movies while seeking
ten eligible candidates. All-unset settings retain the original retrieval and
ordering. No conversation memory or automatic settings writes occur.

These initial scales are explicit prototype choices, not learned/calibrated user
weights or claims about recommendation quality. They remain fixed across pools.

## Candidate retrieval and enrichment

`find_movies(filters, preferences=settings)` enables the preference-aware pool
when any setting is active. It snapshots up to three local pages / 60 candidates
per pass, including unknown required metadata while rejecting known mismatches.
Snapshots are captured before enrichment so changes cannot shift page offsets.
Verified matches carry forward across successful expansion passes, even when new
incomplete rows displace them from the scan window. Retained rows use current
cached metadata and pass hard checks again; duplicates are removed and the verified
pool remains capped at 60, retaining earlier matches before filling remaining slots.
`query_local_candidates` is an internal helper, deliberately absent from model
tools; its rows must never be treated as verified recommendations directly.

`enrich_candidates` retrieves needed unknown fields and persists them, reusing
complete metadata and both populated and fetched-empty keyword snapshots. Detail
and keyword attempts each share a 30-request limit across cache passes, at most
three TMDB discovery pages, and the final pass. Each discovery page starts with
at most ten candidates for enrichment; later bounded cache passes may fill more
within the same global limits. Attempts are recorded before I/O; unavailable
metadata is not repeatedly fetched within a request. No hard constraint is relaxed.

Only candidates passing final shared hard checks are returned. Budget exhaustion
prints a warning; unknown soft fields remain visible in the scorer. Service/storage
failure returns verified nonempty partial results with a warning, or raises AgentError
when no verified result remains. Failure fallback uses eligible pagination so
incomplete low-ID rows cannot hide already verified matches. Successful empty
searches remain ordinary empty results. Repeated cache passes remain bounded;
the pool does not promise coverage of the whole local or TMDB catalog.
The pool cap also warns when it prevents reaching the requested candidate count.

Omitting settings, or supplying all-unset settings, preserves the original
retrieval path and order. The CLI uses the same all-unset fallback.
Popularity now round-trips through TMDB, Movie, SQLite, native tools, and CLI JSON.
Legacy caches migrate under the existing write reservation; unknown refresh values
retain known popularity, and a known zero replaces the previous value. Malformed
upstream popularity is a safe TMDBError; invalid local metadata is rejected.

```python
from agent.agent_retrieval import find_movies
from models import Movie, MovieFilters
from recommendation_ranking.rank_media_for_profile import score_candidates, select_recommendations
from user_profile.preferences import load_preferences

settings = load_preferences()
hard_filters = {"max_runtime_minutes": 120}
rows = find_movies(hard_filters, preferences=settings)
movies = [Movie(**{k: v for k, v in row.items() if k != "media_type"}) for row in rows]
result = score_candidates(movies, MovieFilters(**hard_filters), settings)
selected = select_recommendations(result)  # Up to five ScoredMovie records.
```

The score result retains the full ranked pool and rejections; selection returns
its leading scored records without padding. Settings are never automatically updated.

## Selection and search expansion

`select_recommendations(result, count=5)` preserves scored order and explanations.
It accepts a positive integer count and returns fewer records when fewer qualify.
It adds no score cutoff, diversity reranking, or relaxation of hard constraints.

`should_expand_search(result, want, pages_remaining=..., has_more=..., pool_limit=...)`
checks current retrieval state. It expands when fewer than the target ten eligible
candidates exist, or when any of the leading five lacks active scoring evidence.
It stops when the source is exhausted, the page budget is spent, or the 60-movie
pool is full. Complete low scores alone do not trigger more requests; no new
quality threshold changes the established scoring policy.

The decision runs inside the existing retrieval loop, so detail and keyword
attempt sets, cached snapshots, and retained verified matches survive expansion.
Another discovery page may supply complete summary data even after a metadata
lookup budget is exhausted; it never resets those budgets or exceeds three pages.
The final fetched page is enriched and checked before selection.

`agent_loop.run()` loads one request context. With active settings it calls
preference-aware retrieval once, scores the returned records with shared hard
checks, selects up to five, and returns the normal movie-dictionary shape. The
scored API retains explanations; the CLI prints movies in the resulting order
and warns if selected records lack preference evidence. No score/component keys
are added to movie records that callers may feed back to native/CLI data tools.

Verified partial results retain success with a warning; a service/storage failure
leaving no verified results exits nonzero. Successful empty searches exit zero.
Ordinary requests never edit saved settings. The -p menu still saves/cancels and
exits without starting recommendations. Inferred memory and current-request
conversational-to-slider mapping remain deferred.

## Scoring

`score_candidates(movies, constraints, settings, as_of=None)` accepts Movie records,
applies the shared hard filter and deduplication first, and returns ScoringResult.
Rejected records retain reason codes. Each ScoredMovie includes the Movie, a 0–100
score (None with no observed active evidence), components, coverage, and missing
or unusable fields. The full settings snapshot is retained as result.preferences
for explanation, including null values that identify inactive settings.

Only non-null settings participate. All-unset settings, including null affinity
entries, preserve eligible input order with no hidden default score. A low genre
or theme affinity never excludes a movie. Hard constraints always take precedence.

| Component | Feature in 0–1 | Slider and weight |
| --- | --- | --- |
| Freshness | `max(0, 1 - age_days / (30 * 365.25))` | 1 targets 30+ years old, 10 targets newly released; weight 1 |
| Runtime | `(clamp(minutes, 60, 180) - 60) / 120` | 1 targets <=60 minutes, 10 targets >=180; weight 1 |
| Popularity | `p / (p + 100)` | 1 targets lesser-known, 10 targets mainstream; weight 1 |
| Rating | `(votes * average + 100 * 6) / (votes + 100) / 10` | Higher quality always better; weight `rating_importance / 10` |
| Genre | 0.5 plus half the mean signed affinity of matched configured genres | `signed = (value - 5.5) / 4.5`; weight 1 for the whole genre group |
| Theme | Same tag-match calculation using actual keyword IDs | Weight 1 for the whole theme group |

Directional utility is `1 - abs(feature - (slider - 1) / 9)`; intermediate slider
values target intermediate feature values.
Runtime clamps the positive integer length before division, so even very large
integers use the long-runtime endpoint without overflow. Missing/invalid lengths
retain their existing unavailable-component behavior.

Rating importance controls influence, not a target rating: 1 never means preferring
bad movies. With rating as the only
active component, changing its weight changes neither the normalized mean nor order;
importance affects tradeoffs with other components. The rating prior is a fixed
quality-estimation policy (6/10 with 100 pseudo-votes), not fabricated public votes.
At least one real vote is required; zero votes is a known absence of rating
evidence, so that component stays unavailable instead of scoring an unrated film
at the prior or treating its upstream 0 average as an actual bad rating.

Known-empty/unmatched genre/theme tags are neutral (0.5), not an opposite preference.
Unknown tags are missing evidence, never an automatic negative thematic judgment.
Absent themes are weak evidence; keyword matching does not infer a film's stance.
Future release dates, malformed dates, invalid/nonfinite numbers, and missing
required scoring metadata yield unavailable components rather than invented values.
Freshness uses release date only, never cache age or previously-seen status.

Means renormalize over observed active weights. Coverage is observed active weight
divided by total active weight. Ranking sorts by coverage descending, then score
descending, then original input order for ties. This intentionally prioritizes
evidence completeness: a partial record cannot outrank a complete record simply
by omitting an unfavorable component. Missing fields remain visible; no feature
value is imputed. This conservative rule can place a less appealing but complete
record before a partially described one; evaluation may motivate a later policy.

TMDB popularity is its own composite score, not a user rating or view count. See
[TMDB's popularity documentation](https://developer.themoviedb.org/docs/popularity-and-trending).
The pivot 100 is a prototype scale, not a catalog percentile. Familiarity, variety,
subjective LLM scores, and MovieLens-based evaluation are deferred.
