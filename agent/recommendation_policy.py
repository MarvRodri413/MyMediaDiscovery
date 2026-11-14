"""Score normalized retrieval rows and decide whether bounded expansion helps."""

from models import Movie, MovieFilters
from recommendation_ranking.rank_media_for_profile import ScoringResult, score_candidates, select_recommendations


def score_retrieved_movies(movies, filters, preferences) -> ScoringResult:
    """Bridge normalized movie dictionaries to the shared, side-effect-free scorer."""
    records = (Movie(**{key: value for key, value in movie.items() if key != "media_type"}) for movie in movies)
    return score_candidates(records, MovieFilters(**filters), preferences)


def should_expand_search(result: ScoringResult, want: int, *, pages_remaining: int,
                         has_more: bool, pool_limit: int) -> bool:
    """Seek enough eligible choices and complete evidence for the leading five.

    No score threshold is introduced. Discovery can supply complete metadata even
    when a detail/keyword budget is exhausted; those existing budgets still apply.
    All inputs come from the validated request and current retrieval state.
    """
    if not has_more or pages_remaining <= 0 or len(result.scored_movies) >= pool_limit:
        return False
    return (len(result.scored_movies) < want
            or any(movie.coverage < 1 for movie in select_recommendations(result)))
