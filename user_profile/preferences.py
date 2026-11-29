"""Explicit local settings, separate from request filters and inferred memory.

These settings guide candidate enrichment and ranking, never hard eligibility.
The four optional sliders can be edited offline.
"""

import errno
import hashlib
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

DEFAULT_PREFERENCES_PATH = Path(__file__).resolve().parents[1] / "data/local/preferences.json"
SCHEMA_VERSION = 2
SLIDERS = {
    "release_freshness": ("Freshness importance", "freshness has little influence", "prioritize recent releases"),
    "runtime_preference": ("Runtime", "shorter movies", "longer movies"),
    "rating_importance": ("Rating importance", "ratings have little influence", "prioritize reliable high ratings"),
    "popularity_preference": ("Popularity", "lesser-known movies", "mainstream movies"),
}


class PreferencesError(ValueError):
    """Invalid settings or a local settings file that cannot be read/written."""


class PreferenceConflictError(PreferencesError):
    """Another save is in progress or the editor's snapshot is stale."""


def default_preferences() -> dict:
    """Return independent all-unset settings; never import a sample profile."""
    return {"schema_version": SCHEMA_VERSION, **dict.fromkeys(SLIDERS)}


def required_movie_fields(settings: dict) -> set[str]:
    """Metadata needed by validated active settings; an empty set means all unset."""
    fields = set()
    for preference, metadata in (
        ("release_freshness", {"release_date"}),
        ("runtime_preference", {"runtime_minutes"}),
        ("rating_importance", {"vote_average", "vote_count"}),
        ("popularity_preference", {"popularity"}),
    ):
        if settings[preference] is not None:
            fields.update(metadata)
    return fields


def _validate_value(value) -> None:
    if value is not None and (type(value) is not int or not 1 <= value <= 10):
        raise PreferencesError("Preference values must be null or integers from 1 to 10")


def validate_preferences(settings: dict) -> None:
    """Validate the complete version-2 file without changing its contents."""
    if not isinstance(settings, dict) or settings.keys() != default_preferences().keys():
        raise PreferencesError("Settings must contain exactly the version-2 preference fields")
    if type(settings["schema_version"]) is not int or settings["schema_version"] != SCHEMA_VERSION:
        raise PreferencesError("Unsupported preference schema_version; expected 2")
    for field in SLIDERS:
        _validate_value(settings[field])


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as error:
        raise PreferencesError("Cannot read preferences; check the file permissions and retry.") from error


def _revision(payload: bytes | None) -> str | None:
    return None if payload is None else hashlib.sha256(payload).hexdigest()


def load_preferences_with_revision(path=DEFAULT_PREFERENCES_PATH) -> tuple[dict, str | None]:
    """Read one snapshot and its revision; pass that revision when saving edits."""
    payload = _read_bytes(Path(path))
    if payload is None:
        return default_preferences(), None
    try:
        settings = json.loads(payload)
    except (json.JSONDecodeError, UnicodeError) as error:
        raise PreferencesError("Preferences contain invalid JSON; repair the file before editing. It was not changed.") from error
    if isinstance(settings, dict) and type(settings.get("schema_version")) is int and settings["schema_version"] == 1:
        # Retire the two removed settings without rewriting files during reads.
        settings = {key: value for key, value in settings.items()
                    if key not in ("genre_affinities", "theme_affinities")}
        settings["schema_version"] = SCHEMA_VERSION
    validate_preferences(settings)
    return settings, _revision(payload)


def load_preferences(path=DEFAULT_PREFERENCES_PATH) -> dict:
    """Load settings without writing; only an absent file produces defaults."""
    return load_preferences_with_revision(path)[0]


@contextmanager
def _save_lock(path: Path):
    """Lock a stable sidecar without waiting; load only the native backend."""
    with path.open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                # Every writer locks byte zero, including on an empty sidecar.
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise PreferenceConflictError("Another preferences save is in progress. Reload settings and retry.") from error
        try:
            yield
        finally:
            if sys.platform == "win32":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            # Closing the file releases the Unix lock and is also a fallback if
            # Windows unlocking raises. Keep the sidecar for subsequent writers.


def save_preferences(path, settings: dict, *, expected_revision: str | None = None) -> None:
    """Check the loaded revision under a nonblocking cross-process save lock.

    None means the editor loaded an absent file, not permission to overwrite.
    The stable lock sidecar is deliberately retained: deleting it could let two
    processes lock different inodes. The lock is held only during this save.
    """
    validate_preferences(settings)
    path = Path(path).resolve()
    temporary = None
    outcome = "Previous settings were preserved."
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _save_lock(path.with_name(path.name + ".lock")):
            if _revision(_read_bytes(path)) != expected_revision:
                raise PreferenceConflictError("Preferences changed in another editor. Reload settings and reapply your edits; this save did not overwrite them.")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                             prefix=f".{path.name}.", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(settings, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            # An interrupt can arrive after replacement but before the call returns.
            outcome = "Preferences may already have been saved. Reload settings before editing again."
            os.replace(temporary, path)
            outcome = "Preferences were saved. Reload settings before editing again."
        # Closing the sidecar releases the lock on success and all exception paths.
    except (EOFError, KeyboardInterrupt) as error:
        raise PreferencesError("Save interrupted. " + outcome) from error
    except (OSError, UnicodeError) as error:
        raise PreferencesError("Cannot save preferences; check directory permissions and free disk space, then retry. " + outcome) from error
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError as error:
                raise PreferencesError("Cannot remove the temporary preferences file; check directory permissions and retry. " + outcome) from error


def _display(value) -> str:
    return "No preference" if value is None else str(value)


def _read_value(label: str, low: str, high: str, current):
    print(f"{label}: 1 = {low}; 10 = {high}. Current: {_display(current)}")
    while True:
        answer = input("Value 1-10, clear, or Enter to keep: ").strip().lower()
        if not answer:
            return current
        if answer == "clear":
            return None
        if answer in {str(value) for value in range(1, 11)}:
            return int(answer)
        print("Enter an integer from 1 to 10, clear, or Enter.")


def run_preference_menu(path=DEFAULT_PREFERENCES_PATH) -> None:
    """Edit a private working copy; save/cancel exits without recommending movies."""
    settings, revision = load_preferences_with_revision(path)
    print("Explicit preferences are used to rank eligible movies. Current requirements still apply.")
    try:
        while True:
            for index, (field, (label, low, high)) in enumerate(SLIDERS.items(), 1):
                print(f"{index}. {label}: {_display(settings[field])} (1 = {low}; 10 = {high})")
            print("5. Reset all | s. Save and exit | c. Cancel")
            choice = input("Setting: ").strip().lower()
            if choice in ("1", "2", "3", "4"):
                field = list(SLIDERS)[int(choice) - 1]
                settings[field] = _read_value(*SLIDERS[field], settings[field])
            elif choice == "5":
                settings = default_preferences()
            elif choice == "s":
                break
            elif choice == "c":
                print("Cancelled. Saved preferences were not changed.")
                return
            else:
                print("Choose 1-5, s, or c.")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled. Saved preferences were not changed.")
        return

    saved = False
    try:
        save_preferences(path, settings, expected_revision=revision)
        saved = True
        print("Preferences saved locally for your next movie request.")
    except (EOFError, KeyboardInterrupt) as error:
        # Also cover the small interval after save returns, before confirmation.
        outcome = "Preferences were saved." if saved else "Preferences may already have been saved."
        raise PreferencesError("Save interrupted. " + outcome + " Reload settings before editing again.") from error
