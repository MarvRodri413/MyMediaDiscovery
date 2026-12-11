"""Small local web server: pick a sample profile (or a blank NEW user), then chat for movies.

Run from the project root:   python -m web.server
Then open http://127.0.0.1:8000

It only uses the Python standard library. The browser page (web/index.html) talks to
this server with fetch() and JSON. Each browser session works on a COPY of the chosen
sample profile under data/local/web_sessions/, so the files in sample_profiles/ are
never changed and likes/dislikes made while testing are thrown away on "Start over".
"""

import argparse
import json
import re
import threading
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent.errors import AgentError
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from user_display.user_display import (
    _summarize_learned_reasons,
    _summarize_slider_reasons,
    fetch_recommendations_for_display,
    format_filters_summary,
    resolve_genre_names,
)
from recommendation_ranking.rank_media_for_profile import ScoredMovie
from user_profile.preferences import PreferencesError
from user_profile.profile_reader import (
    ProfileReadError, load_profile, new_profile, save_profile,
)
from user_profile.record_user_feedback import ACTIONS, record_feedback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = PROJECT_ROOT / "sample_profiles"
SESSION_DIR = PROJECT_ROOT / "data" / "local" / "web_sessions"
NEW_USER = "new"
MAX_BODY_BYTES = 10_000
MAX_REQUEST_CHARS = 500
PROFILE_ID = re.compile(r"^[a-z0-9_]{1,40}$")


class WebError(Exception):
    """An error whose message is safe to show to the person using the page."""

    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


class App:
    """Holds paths and per-session state so tests can point it at temporary folders."""

    def __init__(self, sample_dir=SAMPLE_DIR, session_dir=SESSION_DIR, top_n=5):
        self.sample_dir = Path(sample_dir)
        self.session_dir = Path(session_dir)
        self.top_n = top_n
        self.lock = threading.Lock()
        self.last_results = {}  # profile id -> {tmdb_id: movie dict} from the latest search

    # ---- profiles -------------------------------------------------------
    def profile_ids(self):
        """Only these ids are accepted, so a request can never choose an arbitrary file path."""
        samples = sorted(path.stem for path in self.sample_dir.glob("*.json") if PROFILE_ID.match(path.stem))
        return [NEW_USER] + samples

    def check_profile_id(self, value):
        if not isinstance(value, str) or value not in self.profile_ids():
            raise WebError("Unknown profile. Pick one from the list.")
        return value

    def session_profile_path(self, profile_id):
        return self.session_dir / f"{profile_id}.json"

    def session_preferences_path(self, profile_id):
        # Never created: a missing file means "no sliders set", so only the learned profile ranks.
        return self.session_dir / f"{profile_id}.preferences.json"

    def start_session(self, profile_id):
        """Copy the sample (or write a blank profile) so reactions never touch the original."""
        self.check_profile_id(profile_id)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        target = self.session_profile_path(profile_id)
        with self.lock:
            if profile_id == NEW_USER:
                save_profile(new_profile(NEW_USER), target)
            else:
                save_profile(load_profile(self.sample_dir / f"{profile_id}.json"), target)
            self.last_results.pop(profile_id, None)
        return self.describe_profile(profile_id)

    def describe_profile(self, profile_id):
        path = self.session_profile_path(profile_id)
        if not path.exists():
            path = self.sample_dir / f"{profile_id}.json"
        profile = load_profile(path) if path.exists() else new_profile(profile_id)
        weights = sorted((profile.get("genre_weights") or {}).items(), key=lambda kv: kv[1], reverse=True)
        names = lambda pairs: [SUPPORTED_MOVIE_GENRES.get(int(g), f"Genre #{g}") for g, w in pairs]
        return {
            "id": profile_id,
            "label": "New user (blank)" if profile_id == NEW_USER else profile_id.replace("_", " ").title(),
            "likes": len(profile["liked_ids"]),
            "dislikes": len(profile["disliked_ids"]),
            "skipped": len(profile["not_interested_ids"]),
            "reactions": profile["rating_count"],
            "preferred_runtime_minutes": profile["preferred_runtime_minutes"],
            "favorite_genres": names([p for p in weights if p[1] > 0][:3]),
            "avoided_genres": names([p for p in reversed(weights) if p[1] < 0][:3]),
        }

    # ---- recommendations ------------------------------------------------
    def recommend(self, profile_id, request_text):
        self.check_profile_id(profile_id)
        if not isinstance(request_text, str) or not request_text.strip():
            raise WebError("Type what kind of movie you want.")
        if len(request_text) > MAX_REQUEST_CHARS:
            raise WebError(f"Keep the request under {MAX_REQUEST_CHARS} characters.")
        if not self.session_profile_path(profile_id).exists():
            self.start_session(profile_id)
        state = fetch_recommendations_for_display(
            request_text.strip(),
            profile_path=self.session_profile_path(profile_id),
            preferences_path=self.session_preferences_path(profile_id),
            top_n=self.top_n,
        )
        items = [serialize_item(item) for item in state["items"]]
        with self.lock:
            self.last_results[profile_id] = {item["tmdb_id"]: raw for item, raw in zip(items, map(_raw_movie, state["items"]))}
        return {
            "items": items,
            "ranking_mode": state["ranking_mode"],
            "filters": format_filters_summary(state["filters"]),
            "warnings": state["warnings"],
            "profile": self.describe_profile(profile_id),
        }

    def feedback(self, profile_id, movie_id, action):
        self.check_profile_id(profile_id)
        if action not in ACTIONS:
            raise WebError("Reaction must be liked, disliked or not_interested.")
        movie = self.last_results.get(profile_id, {}).get(movie_id)
        if movie is None:
            raise WebError("That movie is not in the current results. Search again first.")
        with self.lock:
            record_feedback(movie, action, self.session_profile_path(profile_id))
        return {"profile": self.describe_profile(profile_id)}


def _raw_movie(item):
    return asdict(item.movie) if isinstance(item, ScoredMovie) else item


def serialize_item(item):
    """Turn a ranked movie (slider ScoredMovie or learned/plain dict) into plain JSON for the page."""
    movie = _raw_movie(item)
    if isinstance(item, ScoredMovie):
        percent = None if item.score is None else round(item.score)
        reasons = _summarize_slider_reasons(item)
    else:
        score = movie.get("score")
        percent = round(score * 100) if isinstance(score, (int, float)) else None
        parts = movie.get("score_parts")
        reasons = _summarize_learned_reasons(parts) if parts else []
    date = movie.get("release_date") or ""
    return {
        "tmdb_id": movie.get("tmdb_id"),
        "title": movie.get("title") or "Untitled",
        "year": date[:4] if len(date) >= 4 else None,
        "genres": resolve_genre_names(movie.get("genre_ids")),
        "runtime_minutes": movie.get("runtime_minutes"),
        "language": (movie.get("original_language") or "").upper() or None,
        "tmdb_rating": movie.get("vote_average"),
        "tmdb_votes": movie.get("vote_count"),
        "overview": (movie.get("overview") or "").strip(),
        "fit_percent": percent,
        "reasons": reasons,
    }


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MyMediaDiscovery"

        def log_message(self, fmt, *args):  # keep the terminal quiet; no request text is logged
            pass

        def send_json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise WebError("Bad Content-Length.")
            if not 0 < length <= MAX_BODY_BYTES:
                raise WebError("Request body is empty or too large.")
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                raise WebError("Body must be valid JSON.")
            if not isinstance(data, dict):
                raise WebError("Body must be a JSON object.")
            return data

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = (WEB_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/profiles":
                self.send_json({"profiles": [app.describe_profile(p) for p in app.profile_ids()]})
            else:
                self.send_json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            try:
                data = self.read_json()
                if self.path == "/api/session":
                    result = app.start_session(data.get("profile"))
                elif self.path == "/api/recommend":
                    result = app.recommend(data.get("profile"), data.get("request"))
                elif self.path == "/api/feedback":
                    movie_id = data.get("movie_id")
                    if type(movie_id) is not int:
                        raise WebError("movie_id must be a number.")
                    result = app.feedback(data.get("profile"), movie_id, data.get("action"))
                else:
                    raise WebError("Not found.", HTTPStatus.NOT_FOUND)
                self.send_json(result)
            except WebError as error:
                self.send_json({"error": str(error)}, error.status)
            except (ValueError, AgentError, PreferencesError, ProfileReadError) as error:
                # These carry messages written for people (blocked request, Ollama/TMDB down, ...).
                self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except Exception:  # noqa: BLE001 - never show a stack trace or secrets in the browser
                self.send_json({"error": "Something went wrong on the server. Check the terminal and retry."},
                               HTTPStatus.INTERNAL_SERVER_ERROR)
                raise

    return Handler


def make_server(host="127.0.0.1", port=8000, app=None):
    return ThreadingHTTPServer((host, port), make_handler(app or App()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    server = make_server("127.0.0.1", args.port)  # localhost only: not reachable from other computers
    print(f"MyMediaDiscovery is running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())