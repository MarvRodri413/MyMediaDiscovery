# Web interface

The web page lets someone pick a profile and chat for movie recommendations in a
browser. It does not have its own recommendation logic. It reuses the terminal
interface in `user_display/user_display.py` and adds a thin browser layer on top.

## Run it

```bash
python -m web.server
```

Open http://127.0.0.1:8000 The server only accepts connections from your own computer.

## Files

- `web/index.html`: the page. It shows the profile picker, then the chat, the movie cards
  and the Like / Dislike / Not interested buttons. It talks to the server with `fetch()`.
- `web/server.py`: a small server built on Python's standard library. It receives the
  browser's requests, calls the existing recommendation code, and sends JSON back.
- `web/__init__.py`: an empty file that lets Python run `python -m web.server`.
- `tests/test_web_server.py`: starts the server with fake movie data and checks it.

## What is reused from the terminal version

- `fetch_recommendations_for_display` does the real work: safety check, loading the
  profile, excluding disliked movies, getting filters from the model, finding movies and
  ranking them.
- `record_feedback` saves a reaction. The three buttons use the same actions as the
  terminal commands `like`, `dislike` and `skip`.
- The "Why" explanations, genre names and filter summary use the terminal's helper functions.

## The three requests the page makes

- `POST /api/session` starts a session. It copies the chosen sample profile (or creates a
  blank one for "New user") into `data/local/web_sessions/`.
- `POST /api/recommend` runs a search for that profile and returns the ranked movies.
- `POST /api/feedback` records a like, dislike or not interested for one of those movies.

`GET /api/profiles` lists the profiles for the first page.

## Following one click

1. You click Like. `index.html` calls its `api()` function.
2. `api()` sends the request to `/api/feedback`.
3. `do_POST` in `server.py` checks the input and calls `feedback()`.
4. `feedback()` calls `record_feedback`, which updates the session copy of the profile.
5. The server returns the updated profile summary and the page refreshes the taste line.

## Differences from the terminal version

- The web page works on a copy of the profile, so `sample_profiles/` never changes.
  "Start over" resets the copy. The terminal edits `data/local/profile.json`.
- The web page ignores `data/local/preferences.json`, so the picked profile is the only
  thing that affects ranking. The terminal also uses the sliders.
- Only profile names from `sample_profiles/` (plus "new") are accepted, so a request
  cannot ask for an arbitrary file.
- Errors shown in the browser are plain messages. Unexpected errors show a generic
  message and the details appear only in the terminal running the server.