#Parts of Recommendation agent included 
"""
using a movie request the agent loop gets filters from the ollama LLM (tool calls),
searches local movies first, and uses TMDB when we can't get enough results.
"""

import json
from datetime import date

from jsonschema import ValidationError
from ollama import Client

from agent_tools.native_tools import (
    TOOLS,
    execute_tool,
    discover_movies,
    get_movie_details,
    query_local_movies,
)

MODEL = "qwen3:8b"

#only give the model the two tools it needs to build filters
FILTER_TOOLS = [tool for tool in TOOLS if tool["function"]["name"] in (
    "list_movie_genres", "discover_movies",
)]

#TODAY gets swapped for the real date in get_filters_from_model
SYSTEM_PROMPT = """You turn a movie request into filters by calling tools.

Today's date is TODAY. Use it to work out relative dates like "recent",
"this year", "last year", or "in the last 5 years", and write dates as YYYY-MM-DD.

Your job is to call discover_movies once with the filters the user
explicitly asked for. The application handles searching, paging, caching, and
choosing which movies to show. Never write movie titles or recommendations.

Rules:
- Movies only. For TV series, books, or anything else, say that is not
  supported and do not call discover_movies.
- Only include a filter if the user asked for it. Leave everything else out.
  Do not invent preferences, ratings, genres, or parameters.
- Do not guess genre IDs. If you are not sure of an ID, call list_movie_genres
  first, then use the IDs it returns.
- Movies can have several genres. Asking for Crime does not exclude Drama,
  Thriller, or anything else.
- Use exclude_genre_ids only when the user explicitly says to avoid a genre
  ("no comedy", "not horror"). Otherwise omit it. Never copy the genre list
  into it, and never exclude a genre you are also including.
- genre_match: "any" means OR ("crime or thriller"), "all" means AND
  ("a funny crime movie"). Only set it when more than one genre is included.
- "under 100 minutes" means max_runtime_minutes 100. "after 2010" means
  release_date_from 2011-01-01. "from the 90s" means release_date_from
  1990-01-01 and release_date_to 1999-12-31. "well rated" or "highly rated"
  means min_vote_average 7.
- "recent" or "new" means release_date_from about 2 years before today.
  "this year" means release_date_from January 1 of the current year.
  "last year" means the full previous calendar year.
- If a tool returns an error, read the message, fix the arguments, and call
  the tool again. Do not repeat the same call.

Examples:
"recommend crime movies" -> discover_movies {"include_genre_ids": [80]}
"crime movies but no comedy" -> discover_movies {"include_genre_ids": [80], "exclude_genre_ids": [35]}
"a funny movie under 100 minutes" -> discover_movies {"include_genre_ids": [35], "max_runtime_minutes": 100}
"a TV show about space" -> reply that only movies are supported, no tool call
"""


#model picks tools, errors go back to it so it can fix its arguments
def get_filters_from_model(user_request, model=MODEL):
    #fill in today's date so the model can handle "recent", "this year", etc.
    system_prompt = SYSTEM_PROMPT.replace("TODAY", date.today().isoformat())
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_request},
    ]
    client = Client(timeout=120)
    last_error = "No discovery call was made"

    for _ in range(3):
        response = client.chat(
            model=model, messages=messages, tools=FILTER_TOOLS,
            think=False, options={"temperature": 0.2},
        )
        messages.append(response.message)
        if not response.message.tool_calls:
            raise RuntimeError(f"No tool calls from model. Last error: {last_error}")

        for call in response.message.tool_calls:
            name = call.function.name
            arguments = dict(call.function.arguments)
            try:
                if name not in ("list_movie_genres", "discover_movies"):
                    raise ValueError(f"Tool {name!r} is not available here")
                if name == "discover_movies":
                    #running page 1 is how we check the filters are valid
                    arguments.update(page=1, cache=True)
                result = execute_tool(name, arguments)
            except (ValidationError, ValueError, TypeError) as error:
                last_error = error.message if isinstance(error, ValidationError) else str(error)
                result = {"ok": False, "error": {"message": last_error}}
            else:
                if name == "discover_movies":
                    #valid, so these are our filters (drop the args we added)
                    arguments.pop("page")
                    arguments.pop("cache")
                    return arguments
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})

    raise RuntimeError(f"No valid filters after 3 model turns. Last error: {last_error}")


#check the movies we already have saved locally
def search_local(filters):
    result = query_local_movies(**filters)
    return result["movies"]


#pull more movies from TMDB and save them locally
def fetch_more(filters, page):
    result = discover_movies(page=page, cache=True, **filters)
    #discover results have no runtime, so we look up details for the first 10
    for movie in result["movies"][:10]:
        get_movie_details(movie["tmdb_id"], cache=True)


#main loop: get filters, search local, fetch more from TMDB if we're short
def run(user_request):
    filters = get_filters_from_model(user_request)
    print("Filters:", filters)
    movies = []
    for attempt in range(3):
        movies = search_local(filters)
        print("Attempt", attempt, "found", len(movies), "movies")
        if len(movies) >= 10:
            break
        fetch_more(filters, page=attempt + 1)
    return movies[:5]