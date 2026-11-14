"""
using a movie request the agent loop gets filters from the ollama LLM (tool calls),
searches local movies first, and uses TMDB when we can't get enough results.
"""

import argparse
from dataclasses import asdict

from agent.errors import AgentError
from user_profile.preferences import required_movie_fields, run_preference_menu


#get filters from the model, then find movies with them
def run(user_request):
    # Settings can be edited without importing or contacting the model.
    from agent.request_context import build_request_context
    from agent.agent_retrieval import find_movies
    from recommendation_ranking.rank_media_for_profile import DEFAULT_RESULT_COUNT, select_recommendations

    context = build_request_context(user_request)
    filters = context.hard_filters
    print("Filters:", filters)
    if not required_movie_fields(context.saved_preferences):
        return find_movies(filters)[:DEFAULT_RESULT_COUNT]

    from agent.recommendation_policy import score_retrieved_movies

    movies = find_movies(filters, preferences=context.saved_preferences)
    scored = score_retrieved_movies(movies, filters, context.saved_preferences)
    selected = select_recommendations(scored)
    print("Using saved preferences to rank eligible movies.")
    if any(movie.coverage < 1 for movie in selected):
        print("Warning: Some recommendations lack preference metadata; ranking uses the available evidence.")
    return [asdict(movie.movie) for movie in selected]


def build_parser():
    parser = argparse.ArgumentParser(description="Find movies or edit explicit local preferences.")
    parser.add_argument("-p", "--preferences", action="store_true", help="edit settings without starting recommendations")
    parser.add_argument("request", nargs="*", help="movie request (quoted or unquoted)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.preferences and args.request:
        parser.error("Use --preferences on its own, without a movie request")
    try:
        if args.preferences:
            run_preference_menu()
            return 0
        request = " ".join(args.request) or "a funny movie under 100 minutes"
        result = run(request)
    except (ValueError, AgentError) as error:
        print("Error:", error)
        return 1
    if not result:
        print("No movies found for that request")
    for movie in result:
        print(movie["title"], "-", movie["release_date"], "-", movie["runtime_minutes"], "min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
