#the ollama LLM picks tools until it gets valid filters for a movie request.
import json
import sqlite3
from datetime import date

from httpx import HTTPError
from jsonschema import ValidationError
from ollama import Client, ResponseError
from media_data_sources.tmdb_api_client import TMDBError
from agent.errors import AgentError
from agent_tools.native_tools import TOOLS, execute_tool

MODEL = "qwen3:8b"

# Only expose tools needed to resolve genres/topics and construct filters.
FILTER_TOOLS = [tool for tool in TOOLS if tool["function"]["name"] in (
    "list_movie_genres", "search_keywords", "discover_movies",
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
- For a requested topic or theme, call search_keywords to resolve its name to
  real keyword IDs. Review the returned names; do not invent IDs, silently drop
  the theme, or substitute a genre. If no suitable match exists, explain that
  limitation rather than making an unconstrained discovery call.
- Use include_keyword_ids/exclude_keyword_ids only for explicitly requested
  topics/avoidances. keyword_match any/all is independent of genre_match.
- The application fetches and caches unknown candidate tags before final local
  keyword checks. You do not need to fetch movie metadata while building filters.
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


#turns a tool error into details the model can use to fix its arguments
def error_details(error):
    if isinstance(error, ValidationError):
        details = {
            "message": error.message,
            "parameter_path": list(error.absolute_path),
        }
        #if it picked a bad value, tell it what the allowed ones are
        if error.validator == "enum":
            details["allowed_values"] = error.validator_value
        return details
    return {"message": str(error)}


#model picks tools, errors go back to it so it can fix its arguments
def get_filters_from_model(user_request, model=MODEL):
    #put in today's date so "recent", "this year", etc. work
    system_prompt = SYSTEM_PROMPT.replace("TODAY", date.today().isoformat())
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_request},
    ]
    client = Client(timeout=120)
    last_error = None

    #model gets 3 turns to get valid filters
    for _ in range(3):
        try:
            response = client.chat(
                model=model, messages=messages, tools=FILTER_TOOLS,
                think=False, options={"temperature": 0.2},
            )
        except (HTTPError, ResponseError, OSError) as error:
            #ollama not running, model not installed, timeout, etc.
            raise AgentError(f"Could not reach Ollama model {model!r}: {error}") from error

        messages.append(response.message)
        if not response.message.tool_calls:
            #no error yet means the model just answered in text, like "movies only"
            if last_error is None:
                raise AgentError(response.message.content or "Model gave no filters")
            raise AgentError(f"Model stopped calling tools. Last error: {last_error}")

        for call in response.message.tool_calls:
            name = call.function.name
            arguments = dict(call.function.arguments)
            try:
                if name not in ("list_movie_genres", "search_keywords", "discover_movies"):
                    raise ValueError(f"Tool {name!r} is not available here")
                #make a copy so we don't have to undo our own changes later
                #running page 1 is how we check the filters are valid
                call_args = {**arguments, "page": 1, "cache": True} if name == "discover_movies" else arguments
                result = execute_tool(name, call_args)
            except (ValidationError, ValueError, TypeError) as error:
                #bad arguments, send the error back so the model can fix it
                details = error_details(error)
                last_error = details["message"]
                result = {"ok": False, "error": details}
            except sqlite3.Error as error:
                # Cache lock/write failures previously escaped the program's top-level handler.
                # Wrap them as AgentError so the CLI exits cleanly without model argument retries.
                raise AgentError(
                    "Local movie cache failed. Close other processes using the database, "
                    "check that data/local is writable and has free disk space, then retry."
                ) from error
            except (HTTPError, OSError, TMDBError) as error:
                #TMDB is down, new arguments won't fix that so stop
                raise AgentError(f"TMDB request failed while checking filters: {error}") from error
            else:
                if name == "discover_movies":
                    #worked, so these are our filters (page and cache aren't filters)
                    return {k: v for k, v in arguments.items() if k not in ("page", "cache")}
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    raise AgentError(f"No valid movie filters after 3 model turns. Last error: {last_error or 'No discovery call'}")
