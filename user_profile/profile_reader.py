"""Load, validate, and save the user profile (plain JSON, stdlib only).

The profile stores only derived preferences and movie IDs, never raw ratings,
so a leaked file reveals little. It lives under data/local/, which is ignored
by Git. Genre/language/decade weights are in [-1, 1]: positive means the user
tends to like it, negative means they tend to avoid it, 0 means no signal.
"""

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE_PATH = PROJECT_ROOT / "data" / "local" / "profile.json"
PROFILE_VERSION = 1
ID_LISTS = ("liked_ids", "disliked_ids", "not_interested_ids")
WEIGHT_MAPS = ("genre_weights", "language_weights", "decade_weights")


class ProfileReadError(ValueError):
    """An existing learned profile could not be read or validated."""


def clamp(value, low=-1.0, high=1.0):
    return max(low, min(high, value))


def movie_field(movie, name):
    """Read a field from a Movie dataclass or from a dict (native tools return dicts)."""
    if isinstance(movie, dict):
        return movie.get(name)
    return getattr(movie, name, None)


def features_of(movie):
    """Return (genre_ids, original_language, decade) for a movie; unknowns are empty/None."""
    genres = list(movie_field(movie, "genre_ids") or [])
    date = movie_field(movie, "release_date")
    decade = None
    if isinstance(date, str) and len(date) >= 4 and date[:4].isdigit():
        decade = str(int(date[:4]) // 10 * 10)
    return genres, movie_field(movie, "original_language"), decade


def new_profile(user_id="default"):
    return {
        "version": PROFILE_VERSION, "user_id": user_id,
        "liked_ids": [], "disliked_ids": [], "not_interested_ids": [],
        "genre_weights": {}, "language_weights": {}, "decade_weights": {},
        "preferred_runtime_minutes": None, "rating_count": 0,
    }


def validate_profile(profile):
    """Return a normalized copy of the profile or raise ValueError."""
    if not isinstance(profile, dict):
        raise ValueError("profile must be a JSON object")
    result = new_profile(profile.get("user_id", "default"))
    if profile.get("version", PROFILE_VERSION) != PROFILE_VERSION:
        raise ValueError(f"unsupported profile version {profile.get('version')!r}")
    for name in ID_LISTS:
        ids = profile.get(name, [])
        if not isinstance(ids, list) or any(type(i) is not int or i < 1 for i in ids):
            raise ValueError(f"{name} must be a list of positive integer TMDB IDs")
        result[name] = sorted(set(ids))
    for name in WEIGHT_MAPS:
        weights = profile.get(name, {})
        if not isinstance(weights, dict):
            raise ValueError(f"{name} must be an object")
        for key, weight in weights.items():
            if (not isinstance(key, str) or isinstance(weight, bool)
                    or not isinstance(weight, (int, float)) or not -1 <= weight <= 1):
                raise ValueError(f"{name}[{key!r}] must be a number from -1 to 1")
        result[name] = dict(weights)
    runtime = profile.get("preferred_runtime_minutes")
    if runtime is not None and (type(runtime) is not int or runtime <= 0):
        raise ValueError("preferred_runtime_minutes must be a positive integer or null")
    result["preferred_runtime_minutes"] = runtime
    count = profile.get("rating_count", 0)
    if type(count) is not int or count < 0:
        raise ValueError("rating_count must be a nonnegative integer")
    result["rating_count"] = count
    return result


def seen_ids(profile):
    """IDs with feedback, including likes that can still be recommended."""
    return set().union(*(profile[name] for name in ID_LISTS))


def load_profile(path=DEFAULT_PROFILE_PATH):
    """Read a profile; a missing file gives an empty profile (a brand-new user)."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return validate_profile(data)
    except FileNotFoundError:
        return new_profile()
    except (OSError, ValueError) as error:
        raise ProfileReadError(f"Cannot read profile {path}: {error}") from None


def save_profile(profile, path=DEFAULT_PROFILE_PATH):
    """Validate then write atomically, so a crash never leaves a half-written profile."""
    profile = validate_profile(deepcopy(profile))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as temp:
            json.dump(profile, temp, indent=2)
        os.replace(temp_name, path)
    except BaseException:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise
