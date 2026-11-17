"""Build a request snapshot without retrieving candidates or changing settings."""

from dataclasses import dataclass
from pathlib import Path

from user_profile import preferences


@dataclass
class RequestContext:
    """Hard filters determine eligibility; saved settings remain separate and soft.

    Keep the original request for later interpretation of transient preferences.
    This step does not infer memory, apply scores, or rewrite saved settings.
    """

    user_request: str
    hard_filters: dict
    saved_preferences: dict


def build_request_context(user_request: str, preferences_path: str | Path | None = None) -> RequestContext:
    """Load validated settings and interpret hard requirements before retrieval.

    A malformed settings file stops the request without overwriting it. A missing
    file yields all-unset defaults. Genre/topic resolution may use lookup tools,
    but submitting filters never discovers movies or touches the movie cache.
    """
    if not isinstance(user_request, str) or not user_request.strip():
        raise ValueError("Supply a nonempty movie request")
    path = preferences.DEFAULT_PREFERENCES_PATH if preferences_path is None else preferences_path
    saved_preferences = preferences.load_preferences(path)

    # Import the model only for an actual request, keeping the settings menu offline.
    from agent.agent_filters import get_filters_from_model

    hard_filters = get_filters_from_model(user_request)
    return RequestContext(user_request, hard_filters, saved_preferences)
