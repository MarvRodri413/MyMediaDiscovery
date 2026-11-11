"""Service/cache failures must stop the agent rather than trigger argument repair."""

import io
import runpy
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ollama import ChatResponse

from agent import agent_filters
from agent.errors import AgentError
from agent_tools import native_tools
from media_data_sources.tmdb_api_client import TMDBClient, TMDBError
from models import Movie, MovieFilters, MoviePage


def discovery_response():
    return ChatResponse.model_validate({
        "message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "discover_movies", "arguments": {"include_genre_ids": [27]}}},
        ]},
    })


class AgentFilterFailureTests(unittest.TestCase):
    def test_keyword_lookup_turns_are_bounded_without_returning_missing_filters(self):
        response = ChatResponse.model_validate({
            "message": {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "search_keywords", "arguments": {"query": "feminism"}}},
            ]},
        })
        with patch.object(agent_filters, "Client") as model, patch.object(agent_filters, "execute_tool") as execute:
            model.return_value.chat.return_value = response
            execute.return_value = {"keywords": [], "page": 1, "has_more": False}
            with self.assertRaisesRegex(AgentError, "after 3 model turns"):
                agent_filters.get_filters_from_model("movies about feminism")
            self.assertEqual(model.return_value.chat.call_count, 3)

    def test_database_errors_are_actionable_and_not_sent_to_model_for_repair(self):
        page = MoviePage([Movie(1, "Example", adult=False)], "tmdb", MovieFilters())
        for error in (sqlite3.OperationalError("database is locked"),
                      sqlite3.OperationalError("attempt to write a readonly database"),
                      sqlite3.IntegrityError("write failure")):
            with self.subTest(error=error), patch.object(agent_filters, "Client") as model, \
                    patch.object(native_tools, "TMDBClient") as api, \
                    patch.object(native_tools, "upsert_movies", side_effect=error):
                model.return_value.chat.return_value = discovery_response()
                api.return_value.discover_movies.return_value = page
                with self.assertRaises(AgentError) as caught:
                    agent_filters.get_filters_from_model("horror movies")
                self.assertIn("cache failed", str(caught.exception))
                self.assertIn("writable", str(caught.exception))
                self.assertIn("retry", str(caught.exception))
                self.assertIs(caught.exception.__cause__, error)
                model.return_value.chat.assert_called_once()
                api.return_value.close.assert_called_once()
                messages = model.return_value.chat.call_args.kwargs["messages"]
                self.assertFalse(any(isinstance(message, dict) and message.get("role") == "tool"
                                     for message in messages))

    def test_malformed_keyword_response_is_a_service_failure_with_cleanup(self):
        secret = "private-response-content"
        with patch("media_data_sources.tmdb_api_client.requests.Session") as session:
            session.return_value.get.return_value.status_code = 200
            session.return_value.get.return_value.json.return_value = {
                "id": 1, "keywords": [{"id": True, "name": secret}],
            }
            with closing(TMDBClient(api_key="fake-secret-key")) as client:
                with self.assertRaises(TMDBError) as invalid:
                    client.get_movie_keywords(1)
            session.return_value.close.assert_called_once()
        with patch.object(agent_filters, "Client") as model, \
                patch.object(agent_filters, "execute_tool", side_effect=invalid.exception) as execute:
            model.return_value.chat.return_value = discovery_response()
            with self.assertRaises(AgentError) as caught:
                agent_filters.get_filters_from_model("horror movies")
            self.assertIn("TMDB request failed", str(caught.exception))
            self.assertNotIn(secret, str(caught.exception))
            self.assertNotIn("fake-secret-key", str(caught.exception))
            model.return_value.chat.assert_called_once()
            execute.assert_called_once()

    def test_top_level_handler_reports_cache_failure_and_exits_cleanly(self):
        page = MoviePage([Movie(1, "Example", adult=False)], "tmdb", MovieFilters())
        with patch.object(agent_filters, "Client") as model, \
                patch.object(native_tools, "TMDBClient") as api, \
                patch.object(native_tools, "upsert_movies", side_effect=sqlite3.OperationalError("database is locked")), \
                patch("agent.agent_retrieval.find_movies") as retrieve, \
                patch("sys.argv", ["agent.agent_loop", "horror movies"]):
            model.return_value.chat.return_value = discovery_response()
            api.return_value.discover_movies.return_value = page
            output = io.StringIO()
            with redirect_stdout(output), self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(Path(agent_filters.__file__).with_name("agent_loop.py")), run_name="__main__")
            self.assertEqual(caught.exception.code, 1)
            self.assertIn("Error: Local movie cache failed", output.getvalue())
            self.assertNotIn("Traceback", output.getvalue())
            retrieve.assert_not_called()
            model.return_value.chat.assert_called_once()
            api.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
