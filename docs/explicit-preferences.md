# Explicit preference settings

```bash
python -m agent.agent_loop -p
python -m agent.agent_loop --preferences
```

The menu edits release freshness, runtime, rating importance, and popularity
on a 1–10 scale. Every value starts at **No preference** (`null`). The menu shows each scale's
direction: freshness 1 favors older releases and 10 favors newer releases; this
changes the preferred direction, not just its importance. Intermediate values
near the middle give a weaker old/new bias; use `clear` for no preference.
Low rating importance means ratings
have little influence. It does not mean preferring poorly rated movies.

Enter `clear` to unset an individual value, `5` to reset all, `s` to save and exit,
or `c` to cancel. Changes are saved only on `s`; cancelling or interrupting during
editing leaves the saved file untouched. If a save is interrupted, the message
reports whether it completed or may have completed; reload before editing again.
Neither save nor cancel starts a recommendation request.
Settings live in the Git-ignored per-device `data/local/preferences.json`.
Malformed settings produce an error without overwriting the file. Saving validates
the complete version-2 schema and atomically replaces the previous file.
Version-1 files are read without rewriting them: the four sliders are retained
and the removed genre/topic preferences are discarded. The next save writes version 2.
Multiple menus may remain open, but a stale save is rejected even for edits to
different fields. Reload and reapply the edits; settings are not merged automatically.
The revision check and replacement share a short, nonblocking cross-process lock.
It uses standard-library `msvcrt` byte locking on Windows and `fcntl` on Unix;
the native backend is imported only during saves. No additional dependency is needed.
A simultaneous save reports a conflict immediately. The small `preferences.json.lock`
sidecar stays in place for coordination; its lock is released when the save ends.

Python callers editing an existing file must use the revision from
`load_preferences_with_revision(path)` and pass it as
`save_preferences(path, settings, expected_revision=revision)`.
Omitting the revision permits creation only, and cannot overwrite an existing file.

All preference edits work offline without Ollama or TMDB.

These are manual settings, separate from the teammate's sample `user_prefs.json`
and future conversation-based memory. Movie requests do not rewrite them. The
[preferences module](user_profile/preferences.py) defines the saved schema;
the scorer is also available separately. Saved values affect the next movie request.
Design handoff and review notes are kept locally.