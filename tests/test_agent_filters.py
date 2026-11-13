"""Filter interpretation validates locally; only explicit topic lookups use TMDB."""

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
from user_profile import preferences


def filter_response(name="submit_movie_filters", arguments=None):
    return ChatResponse.model_validate({
        "message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": name, "arguments": {} if arguments is None else arguments}},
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

    def test_filter_submission_needs_no_tmdb_or_movie_cache(self):
        with patch.object(agent_filters, "Client") as model, \
                patch.object(native_tools, "TMDBClient") as api, \
                patch.object(native_tools, "upsert_movies") as save, \
                patch.object(agent_filters, "execute_tool") as execute:
            model.return_value.chat.return_value = filter_response(arguments={"include_genre_ids": [27]})
            self.assertEqual(agent_filters.get_filters_from_model("horror movies"), {"include_genre_ids": [27]})
            exposed = {tool["function"]["name"] for tool in model.return_value.chat.call_args.kwargs["tools"]}
            self.assertEqual(exposed, {"submit_movie_filters", "list_movie_genres", "search_keywords"})
            api.assert_not_called()
            save.assert_not_called()
            execute.assert_not_called()

    def test_invalid_submissions_are_repaired_locally_before_return(self):
        for invalid in ({"include_genre_ids": [999]}, {"include_genre_ids": [27, 27]},
                        {"include_genre_ids": [27], "exclude_genre_ids": [27]},
                        {"include_keyword_ids": [True]}, {"max_runtime_minutes": 100.0},
                        {"max_runtime_minutes": -1}, {"release_date_from": "not-a-date"},
                        {"release_date_from": "2021-01-01", "release_date_to": "2020-01-01"},
                        {"page": 1}, {"cache": True}, {"unknown": 1}):
            with self.subTest(invalid=invalid), patch.object(agent_filters, "Client") as model, \
                    patch.object(agent_filters, "execute_tool") as execute:
                model.return_value.chat.side_effect = [filter_response(arguments=invalid), filter_response()]
                self.assertEqual(agent_filters.get_filters_from_model("movies"), {})
                self.assertEqual(model.return_value.chat.call_count, 2)
                messages = model.return_value.chat.call_args.kwargs["messages"]
                self.assertTrue(any(isinstance(message, dict) and message.get("role") == "tool"
                                    and '"ok": false' in message["content"] for message in messages))
                execute.assert_not_called()

    def test_model_cannot_dispatch_movie_retrieval_during_parsing(self):
        for name in ("discover_movies", "get_movie_details", "query_local_movies"):
            with self.subTest(name=name), patch.object(agent_filters, "Client") as model, \
                    patch.object(agent_filters, "execute_tool") as execute:
                model.return_value.chat.return_value = filter_response(name)
                with self.assertRaisesRegex(AgentError, "not available here"):
                    agent_filters.get_filters_from_model("movies")
                self.assertEqual(model.return_value.chat.call_count, 3)
                execute.assert_not_called()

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
            model.return_value.chat.return_value = filter_response("search_keywords", {"query": "feminism"})
            with self.assertRaises(AgentError) as caught:
                agent_filters.get_filters_from_model("horror movies")
            self.assertIn("TMDB request failed", str(caught.exception))
            self.assertNotIn(secret, str(caught.exception))
            self.assertNotIn("fake-secret-key", str(caught.exception))
            model.return_value.chat.assert_called_once()
            execute.assert_called_once()

    def test_top_level_cache_failure_is_reported_from_retrieval_after_parsing(self):
        with patch.object(agent_filters, "Client") as model, \
                patch.object(native_tools, "TMDBClient") as api, \
                patch("agent.agent_retrieval.query_local_movies", side_effect=sqlite3.OperationalError("database is locked")), \
                patch.object(preferences, "load_preferences", return_value=preferences.default_preferences()), \
                patch("sys.argv", ["agent.agent_loop", "horror movies"]):
            model.return_value.chat.return_value = filter_response(arguments={"include_genre_ids": [27]})
            output = io.StringIO()
            with redirect_stdout(output), self.assertRaises(SystemExit) as caught:
                runpy.run_path(str(Path(agent_filters.__file__).with_name("agent_loop.py")), run_name="__main__")
            self.assertEqual(caught.exception.code, 1)
            self.assertIn("Error: Movie retrieval failed", output.getvalue())
            self.assertIn("retry", output.getvalue())
            self.assertNotIn("Traceback", output.getvalue())
            model.return_value.chat.assert_called_once()
            api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
