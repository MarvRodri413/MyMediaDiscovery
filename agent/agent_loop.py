"""
using a movie request the agent loop gets filters from the ollama LLM (tool calls),
searches local movies first, and uses TMDB when we can't get enough results.
"""

import sys

from agent.errors import AgentError
from agent.agent_filters import get_filters_from_model
from agent.agent_retrieval import find_movies
from recommendation_ranking.rank_media_for_profile import rank_movies
from user_profile.profile_reader import DEFAULT_PROFILE_PATH, load_profile


#get filters from the model, find movies with them, then rank them for this user
def run(user_request, profile_path=DEFAULT_PROFILE_PATH):
    if not user_request.strip():
        raise ValueError("Supply a nonempty movie request")

    filters = get_filters_from_model(user_request)
    print("Filters:", filters)
    candidates = find_movies(filters)
    #a missing profile file is a new user, so ranking falls back to rating quality
    profile = load_profile(profile_path)
    #only show the top 5, best fit first, skipping movies the user already reacted to
    return rank_movies(candidates, profile, top_n=5)


#run it from the command line, or use the test request if none is given
if __name__ == "__main__":
    request = " ".join(sys.argv[1:]) or "a funny movie under 100 minutes"
    try:
        result = run(request)
    except (ValueError, AgentError) as error:
        print("Error:", error)
        sys.exit(1)
    if not result:
        print("No movies found for that request")
    for movie in result:
        print(f'{movie["title"]} - {movie["release_date"]} - {movie["runtime_minutes"]} min'
              f' (id {movie["tmdb_id"]}, score {movie["score"]})')