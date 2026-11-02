#Refer to agent loop now in agent folder 
"""Movie retrieval smoke test using Ollama's native tool calls, without ranking."""

import argparse
import json
import sqlite3

from httpx import HTTPError
from jsonschema import ValidationError
from ollama import Client, ResponseError

from agent_tools.native_tools import TOOLS, execute_tool


DEMO_TOOLS = [tool for tool in TOOLS if tool["function"]["name"] in (
    "list_movie_genres", "discover_movies",
)]
SYSTEM_PROMPT = """You extract explicitly requested movie filters and call tools.
This demo supports movies only, not TV series or books. For an unsupported
request, explain that limitation without calling movie discovery.
For a movie request, call discover_movies with the supported filters. Use
list_movie_genres if you need the supported genre mapping. Do not invent IDs,
additional parameters, preferences, ratings, or recommendation titles. Leave
unspecified filters omitted or null. Use genre_match any for OR and all for AND.
Movies can have multiple genres. Requesting Crime does not exclude Drama,
Thriller, or any other genre. Populate exclude_genre_ids only when the user
explicitly asks to avoid those genres; otherwise omit it or use [].
For "recommend crime movies", call discover_movies with {"include_genre_ids":[80]}.
For "crime movies but no comedy", use {"include_genre_ids":[80],"exclude_genre_ids":[35]}.
Do not copy the supported genre catalog into the exclusion list. Never exclude
a genre that is required to satisfy the requested any/all inclusion rule.
The application always fetches page 1 and caches it. It displays the first 10
fetched candidates itself, without ranking, evaluation, or search expansion.
If a tool reports an input error, correct the arguments and try again.
"""


def run_retrieval_demo(request: str, model: str = "qwen3:8b") -> dict:
    """Fetch one page, cache it, and return up to ten candidates in fetched order.

    Allow up to three model turns for genre lookup or correcting arguments.
    Stop after the first successful discovery; model prose never supplies movies.
    """
    if not request.strip():
        raise ValueError("Supply a nonempty movie request")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request},
    ]
    client = Client(timeout=120)
    last_error = "No discovery call was made"
    for _ in range(3):
        response = client.chat(
            model=model, messages=messages, tools=DEMO_TOOLS,
            think=False, options={"temperature": 0.2},
        )
        messages.append(response.message)
        if not response.message.tool_calls:
            raise RuntimeError(
                f"Ollama returned no tool calls. Last tool error: {last_error}. "
                "No movie results were retrieved."
            )
        for call in response.message.tool_calls:
            name = call.function.name
            try:
                if name not in ("list_movie_genres", "discover_movies"):
                    raise ValueError(f"Tool {name!r} is not available in this movie retrieval demo")
                arguments = dict(call.function.arguments)
                if name == "discover_movies":
                    arguments.update(page=1, cache=True)
                result = execute_tool(name, arguments)
            except (ValidationError, ValueError, TypeError) as error:
                last_error = error.message if isinstance(error, ValidationError) else str(error)
                details = {"message": last_error}
                if isinstance(error, ValidationError):
                    details["parameter_path"] = list(error.absolute_path)
                    if error.validator == "enum":
                        details["allowed_values"] = error.validator_value
                result = {"ok": False, "error": details}
            else:
                if name == "discover_movies":
                    return {**result, "movies": result["movies"][:10], "cached": True}
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})
    raise RuntimeError(f"No successful discovery after 3 model turns. Last tool error: {last_error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="Movie request in natural language")
    parser.add_argument("--model", default="qwen3:8b", help="Installed Ollama model with tool support")
    args = parser.parse_args(argv)
    try:
        result = run_retrieval_demo(args.request, args.model)
    except (ValueError, ValidationError, RuntimeError, OSError,
            HTTPError, ResponseError, sqlite3.Error) as error:
        print(json.dumps({"ok": False, "error": {"type": type(error).__name__, "message": str(error)}}))
        return 2 if isinstance(error, (ValueError, ValidationError)) else 1
    print(json.dumps({"ok": True, "data": result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
