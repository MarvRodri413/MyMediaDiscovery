"""
using a movie request the agent loop gets filters from the ollama LLM (tool calls),
searches local movies first, and uses TMDB when we can't get enough results.
"""

import sys

from agent.errors import AgentError
from agent.agent_filters import get_filters_from_model
from agent.agent_retrieval import find_movies


#get filters from the model, then find movies with them
def run(user_request):
    if not user_request.strip():
        raise ValueError("Supply a nonempty movie request")

    filters = get_filters_from_model(user_request)
    print("Filters:", filters)
    #only show the top 5
    return find_movies(filters)[:5]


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
        print(movie["title"], "-", movie["release_date"], "-", movie["runtime_minutes"], "min")