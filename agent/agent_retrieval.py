"""
the pipeline part: search our saved movies first and use TMDB when we can't
get enough results. no model in here.
"""

import sqlite3

from httpx import HTTPError

from agent.errors import AgentError
from agent_tools.native_tools import (
    discover_movies,
    get_movie_details,
    query_local_movies,
)
from media_data_sources.tmdb_api_client import TMDBError


#check the movies we already have saved locally (20 per page, we only look at page 1)
def search_local(filters):
    try:
        result = query_local_movies(**filters)
    except (TypeError, ValueError) as error:
        #filters that MovieFilters doesn't accept
        raise AgentError(f"Local search rejected the filters {filters}: {error}") from error
    except sqlite3.Error as error:
        raise AgentError(f"Local movie database error: {error}") from error
    return result["movies"]


#pull more movies from TMDB and save them locally
def fetch_more(filters, page):
    result = discover_movies(page=page, cache=True, **filters)
    #discover results have no runtime, so we look up details for the first 10
    for movie in result["movies"][:10]:
        get_movie_details(movie["tmdb_id"], cache=True)


#local first, then top up from TMDB until we have enough
def find_movies(filters, want=10, max_attempts=3):
    movies = []
    #try up to 3 times, grabbing a new page of TMDB each time
    for attempt in range(max_attempts):
        movies = search_local(filters)
        print("Attempt", attempt, "found", len(movies), "movies")
        #10 is enough to pick from
        if len(movies) >= want:
            return movies
        try:
            fetch_more(filters, page=attempt + 1)
        except (HTTPError, OSError, sqlite3.Error, TMDBError) as error:
            #TMDB or the cache failed so just use what we already have
            print("Fetch failed, using what we have:", error)
            return movies
    #the last fetch never got searched so search one more time
    return search_local(filters)