"""
using a movie request the agent loop gets filters from the ollama LLM (tool calls),
searches local movies first, and uses TMDB when we can't get enough results.
"""

import argparse

from agent.errors import AgentError
from user_profile.preferences import run_preference_menu


#get filters from the model, then find movies with them
def run(user_request):
    if not user_request.strip():
        raise ValueError("Supply a nonempty movie request")

    # Settings can be edited without importing or contacting the model.
    from agent.agent_filters import get_filters_from_model
    from agent.agent_retrieval import find_movies

    filters = get_filters_from_model(user_request)
    print("Filters:", filters)
    #only show the top 5
    return find_movies(filters)[:5]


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
