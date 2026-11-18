"""
using a movie request the agent loop gets filters from the ollama LLM (tool calls),
searches local movies first, and uses TMDB when we can't get enough results.
"""

import argparse
from dataclasses import asdict

from agent.errors import AgentError
from user_profile.preferences import required_movie_fields, run_preference_menu
from recommendation_ranking.learned_profile_ranking import rank_movies
from user_profile.profile_reader import load_profile, movie_field, seen_ids


#drop movies the user already liked, disliked, or marked not interested
def drop_reacted(movies):
    reacted = seen_ids(load_profile())
    return [movie for movie in movies if movie_field(movie, "tmdb_id") not in reacted]


#get filters from the model, then find movies with them
def run(user_request):
    if not user_request.strip():
        raise ValueError("Supply a nonempty movie request")
    # Settings can be edited without importing or contacting the model.
    from agent.request_context import build_request_context
    from agent.agent_retrieval import find_movies
    from recommendation_ranking.rank_media_for_profile import DEFAULT_RESULT_COUNT, select_recommendations

    context = build_request_context(user_request)
    filters = context.hard_filters
    print("Filters:", filters)
    if not required_movie_fields(context.saved_preferences):
        # No explicit settings: rank by rating quality plus any like/dislike history,
        # and skip movies already reacted to, instead of showing local database order.
        movies = find_movies(filters)
        profile = load_profile()
        if not seen_ids(profile):  
            #no reactions yet: keep retrieval order, as scoring.md documents
            return movies[:DEFAULT_RESULT_COUNT]
        return rank_movies(movies, profile, top_n=DEFAULT_RESULT_COUNT, include_scores=False)

    from agent.recommendation_policy import score_retrieved_movies

    movies = drop_reacted(find_movies(filters, preferences=context.saved_preferences))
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
        #the id is shown so it can be used with: python -m user_profile.record_user_feedback --id <id> --action liked
        runtime = f'{movie["runtime_minutes"]} min' if movie.get("runtime_minutes") else "runtime unknown"
        suffix = f' (id {movie["tmdb_id"]})' if movie.get("tmdb_id") else ""
        print(movie["title"], "-", movie["release_date"], "-", runtime + suffix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())