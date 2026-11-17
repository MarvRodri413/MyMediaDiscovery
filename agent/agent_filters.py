#the ollama LLM picks tools until it gets valid filters for a movie request.
import json
from datetime import date

from httpx import HTTPError
from jsonschema import Draft202012Validator, FormatChecker, ValidationError
from ollama import Client, ResponseError
from media_data_sources.tmdb_api_client import TMDBError
from agent.errors import AgentError
from agent_tools.native_tools import FILTER_SCHEMA, TOOLS, execute_tool
from models import MovieFilters

MODEL = "qwen3:8b"

# Only expose tools needed to resolve genres/topics and construct filters.
FILTER_TOOLS = [tool for tool in TOOLS if tool["function"]["name"] in (
    "list_movie_genres", "search_keywords",
)] + [{
    "type": "function",
    "function": {
        "name": "submit_movie_filters",
        "description": "Submit only the user's explicit hard movie constraints. Validates locally; does not retrieve or cache movies.",
        "parameters": FILTER_SCHEMA,
    },
}]
_FILTER_VALIDATOR = Draft202012Validator(FILTER_SCHEMA, format_checker=FormatChecker())

#TODAY gets swapped for the real date in get_filters_from_model
SYSTEM_PROMPT = """You turn a movie request into filters by calling tools.

Today's date is TODAY. Use it to work out relative dates like "recent",
"this year", "last year", or "in the last 5 years", and write dates as YYYY-MM-DD.

Your job is to call submit_movie_filters once with the filters the user
explicitly asked for. The application handles searching, paging, caching, and
choosing which movies to show. Never write movie titles or recommendations.
Submitting filters only validates them locally; it does not search for movies.

Rules:
- Movies only. For TV series, books, or anything else, say that is not
  supported and do not call submit_movie_filters.
- Only include a filter if the user asked for it. Leave everything else out.
  Do not invent preferences, ratings, genres, or parameters.
- Filters are hard requirements for this request. Do not turn a soft "prefer"
  statement into an eligibility constraint. Saved settings are handled separately.
- Do not guess genre IDs. If you are not sure of an ID, call list_movie_genres
  first, then use the IDs it returns.
- For a requested topic or theme, call search_keywords to resolve its name to
  real keyword IDs. Review the returned names; do not invent IDs, silently drop
  the theme, or substitute a genre. If no suitable match exists, explain that
  limitation rather than submitting unconstrained filters.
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
"recommend crime movies" -> submit_movie_filters {"include_genre_ids": [80]}
"crime movies but no comedy" -> submit_movie_filters {"include_genre_ids": [80], "exclude_genre_ids": [35]}
"a funny movie under 100 minutes" -> submit_movie_filters {"include_genre_ids": [35], "max_runtime_minutes": 100}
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
                if name == "submit_movie_filters":
                    _FILTER_VALIDATOR.validate(arguments)
                    # Schema checks structure; MovieFilters checks contradictions
                    # and the shared semantic rules, without data access.
                    MovieFilters(**arguments)
                    return arguments
                if name not in ("list_movie_genres", "search_keywords"):
                    raise ValueError(f"Tool {name!r} is not available here")
                result = execute_tool(name, arguments)
            except (ValidationError, ValueError, TypeError) as error:
                #bad arguments, send the error back so the model can fix it
                details = error_details(error)
                last_error = details["message"]
                result = {"ok": False, "error": details}
            except (HTTPError, OSError, TMDBError) as error:
                #TMDB is down, new arguments won't fix that so stop
                raise AgentError(f"TMDB request failed while resolving filters: {error}") from error
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    raise AgentError(f"No valid movie filters after 3 model turns. Last error: {last_error or 'No filter submission'}")
