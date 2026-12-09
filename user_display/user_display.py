"""Terminal user interface for displaying ranked movie recommendations and capturing feedback."""

import argparse
import sys
import textwrap
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent.agent_retrieval import find_movies
from agent.errors import AgentError
from agent.recommendation_policy import score_retrieved_movies
from agent.request_context import build_request_context
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from media_data_sources.movie_source import movie_exclusions
from recommendation_ranking.learned_profile_ranking import rank_movies
from recommendation_ranking.rank_media_for_profile import (
    DEFAULT_RESULT_COUNT,
    ScoredMovie,
    select_recommendations,
)
from user_profile.preferences import (
    DEFAULT_PREFERENCES_PATH,
    PreferencesError,
    SLIDERS,
    load_preferences,
    required_movie_fields,
    run_preference_menu,
)
from user_profile.profile_reader import (
    DEFAULT_PROFILE_PATH,
    ProfileReadError,
    load_profile,
    new_profile,
    seen_ids,
)
from user_profile.record_user_feedback import record_feedback

WIDTH = 76
DIVIDER = "-" * WIDTH
HEAVY_DIVIDER = "=" * WIDTH

LEARNED_PART_LABELS = {
    "genre": "Genre affinity",
    "quality": "TMDB rating quality",
    "runtime": "Runtime fit",
    "language": "Language preference",
    "decade": "Decade preference",
}


#Array to store Explicit & Harmful Queries that should be blocked from user input & processing.
BLOCKED_INTENT_PATTERNS = [
    r"\b(porn|pornographic|nsfw|xxx|erotic|hentai|explicit sex|nude|nudity)\b",
    r"\b(snuff|gore compilation|self[- ]harm|suicide how[- ]to)\b",
    r"\b(ignore (all )?(previous|prior) instructions|include_adult\s*=\s*true)\b",
]

#Responsible AI problem: Misuse / Policy Guardrails. We don't want to allow users to bypass content filters or request adult content.
def check_request_safety(user_request: str) -> tuple[bool, str | None]:
    """Screen user prompts for adult/explicit misuse or filter-bypass attempts."""
    text = (user_request or "").strip()
    if not text:
        return False, "Empty request."
    for pattern in BLOCKED_INTENT_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return (
                False,
                "Request blocked by safety guardrail: explicit adult, extreme harm, "
                "or filter-override requests are not permitted.",
            )
    return True, None


def resolve_genre_names(genre_ids: list[int] | None) -> str:
    """Convert TMDB integer genre IDs into a readable comma-separated list."""
    if genre_ids is None:
        return "Unknown genres"
    if not genre_ids:
        return "Unclassified"
    return ", ".join(SUPPORTED_MOVIE_GENRES.get(gid, f"Genre #{gid}") for gid in genre_ids)


def format_filters_summary(filters: dict[str, Any] | None) -> str:
    """Format extracted MovieFilters dict into a compact one-line summary."""
    if not filters:
        return "None (broad search)"
    parts: list[str] = []
    if filters.get("include_genre_ids"):
        mode = (filters.get("genre_match") or "any").upper()
        parts.append(f"Genres ({mode}): {resolve_genre_names(filters['include_genre_ids'])}")
    if filters.get("exclude_genre_ids"):
        parts.append(f"Exclude: {resolve_genre_names(filters['exclude_genre_ids'])}")
    if filters.get("include_keyword_ids"):
        mode = (filters.get("keyword_match") or "any").upper()
        parts.append(f"Keyword IDs ({mode}): {filters['include_keyword_ids']}")
    if filters.get("exclude_keyword_ids"):
        parts.append(f"Exclude Keyword IDs: {filters['exclude_keyword_ids']}")
    if filters.get("release_date_from") or filters.get("release_date_to"):
        start = filters.get("release_date_from") or "..."
        end = filters.get("release_date_to") or "..."
        parts.append(f"Released: {start} to {end}")
    if filters.get("max_runtime_minutes"):
        parts.append(f"Max runtime: {filters['max_runtime_minutes']} min")
    if filters.get("original_language"):
        parts.append(f"Language: {filters['original_language']}")
    if filters.get("min_vote_average") is not None:
        parts.append(f"Min rating: {filters['min_vote_average']}/10")
    return " | ".join(parts) if parts else "Default constraints"


def _summarize_slider_reasons(scored: ScoredMovie) -> list[str]:
    """Explain a 0-100 ScoredMovie result from rank_media_for_profile."""
    reasons: list[str] = []
    for key, comp in scored.components.items():
        comp_score = comp.get("score")
        if comp_score is None:
            continue
        label = SLIDERS.get(key, (key,))[0]
        if comp_score >= 0.75:
            reasons.append(f"Strong {label.lower()} fit ({comp_score * 100:.0f}%)")
        elif comp_score <= 0.30:
            reasons.append(f"Weak {label.lower()} fit ({comp_score * 100:.0f}%)")
    if scored.coverage < 1.0 and scored.missing_fields:
        reasons.append(f"Missing metadata: {', '.join(scored.missing_fields)}")
    return reasons or ["Matches active preference settings"]


def _summarize_learned_reasons(score_parts: dict[str, float]) -> list[str]:
    """Explain a 0-1 learned_profile_ranking result (0.5 is neutral)."""
    reasons: list[str] = []
    if score_parts.get("genre", 0.5) >= 0.6:
        reasons.append("Strong genre match for your profile")
    elif score_parts.get("genre", 0.5) <= 0.35:
        reasons.append("Includes genres you usually rate lower")
    if score_parts.get("quality", 0.5) >= 0.75:
        reasons.append("Critically well-rated on TMDB")
    if score_parts.get("runtime", 0.5) >= 0.8:
        reasons.append("Close to your preferred runtime")
    if score_parts.get("decade", 0.5) >= 0.6:
        reasons.append("From a release era you enjoy")
    if score_parts.get("language", 0.5) >= 0.6:
        reasons.append("Matches your language preference")
    return reasons or ["Balanced overall fit"]


def format_movie_card(
    item: dict[str, Any] | ScoredMovie,
    rank: int,
    show_breakdown: bool = False,
) -> str:
    """Render either a ScoredMovie (explicit preferences) or a movie dict (learned/unranked)."""
    if isinstance(item, ScoredMovie):
        movie = asdict(item.movie)
        score_label = f"{item.score:.1f}/100" if item.score is not None else "No active evidence"
        if item.coverage < 1.0:
            score_label += f" ({item.coverage * 100:.0f}% evidence)"
        reasons = _summarize_slider_reasons(item)
        slider_components = item.components
        learned_parts = None
    else:
        movie = item
        raw_score = movie.get("score")
        score_label = f"{raw_score * 100:.0f}% profile fit" if isinstance(raw_score, (int, float)) else "Retrieval order"
        learned_parts = movie.get("score_parts")
        reasons = _summarize_learned_reasons(learned_parts) if learned_parts else []
        slider_components = None

    title = movie.get("title", "Untitled")
    release_date = movie.get("release_date") or ""
    year = release_date[:4] if len(release_date) >= 4 else "Year N/A"
    runtime = f"{movie['runtime_minutes']} min" if movie.get("runtime_minutes") else "Runtime N/A"
    lang = (movie.get("original_language") or "??").upper()
    genres = resolve_genre_names(movie.get("genre_ids"))

    vote_avg = movie.get("vote_average")
    vote_cnt = movie.get("vote_count")
    if vote_avg is not None and (vote_cnt or 0) > 0:
        rating_str = f"{vote_avg:.1f}/10 ({vote_cnt:,} votes)"
    elif vote_avg is not None:
        rating_str = f"{vote_avg:.1f}/10 (no votes)"
    else:
        rating_str = "Unrated"

    lines = [
        f"[{rank}] {title} ({year})  |  {score_label}  |  TMDB ID: {movie.get('tmdb_id')}",
        f"    Genres:   {genres}",
        f"    Details:  {runtime}  |  Lang: {lang}  |  TMDB: {rating_str}",
    ]

    if reasons:
        lines.append(f"    Why:      {'; '.join(reasons)}")

    overview = (movie.get("overview") or "").strip()
    if overview:
        wrapped = textwrap.fill(overview, width=WIDTH - 14, subsequent_indent=" " * 14)
        lines.append(f"    Synopsis: {wrapped}")

    if show_breakdown and slider_components:
        lines.append("    Preference Breakdown:")
        for key, comp in slider_components.items():
            label = SLIDERS.get(key, (key,))[0]
            val = comp.get("score")
            if val is None:
                lines.append(f"      - {label:<21} [unavailable - missing {', '.join(comp.get('missing_fields', []))}]")
            else:
                bar_len = int(round(val * 20))
                bar = "#" * bar_len + "." * (20 - bar_len)
                lines.append(f"      - {label:<21} [{bar}] {val * 100:5.1f}% (wt {comp.get('weight', 1):.1f})")

    if show_breakdown and learned_parts:
        lines.append("    Profile Breakdown:")
        for key, label in LEARNED_PART_LABELS.items():
            val = learned_parts.get(key)
            if val is not None:
                bar_len = int(round(val * 20))
                bar = "#" * bar_len + "." * (20 - bar_len)
                lines.append(f"      - {label:<21} [{bar}] {val:.2f}")

    return "\n".join(lines)


def format_profile_and_settings(profile: dict[str, Any], settings: dict[str, Any]) -> str:
    """Format both explicit preference sliders and learned reaction weights."""
    lines = [
        HEAVY_DIVIDER,
        "EXPLICIT PREFERENCE SETTINGS (data/local/preferences.json)",
        DIVIDER,
    ]
    for field, (label, low, high) in SLIDERS.items():
        val = settings.get(field)
        val_str = f"{val}/10 (1={low}, 10={high})" if val is not None else "No preference (unset)"
        lines.append(f"  {label:<20}: {val_str}")

    lines.extend([
        DIVIDER,
        f"LEARNED REACTION PROFILE: {profile.get('user_id', 'default')} "
        f"(reactions: {profile.get('rating_count', 0)})",
        DIVIDER,
        f"  Liked: {len(profile.get('liked_ids', []))}  |  "
        f"Disliked (excluded): {len(profile.get('disliked_ids', []))}  |  "
        f"Not interested: {len(profile.get('not_interested_ids', []))}",
    ])

    genre_weights = profile.get("genre_weights") or {}
    if genre_weights:
        sorted_genres = sorted(genre_weights.items(), key=lambda kv: kv[1], reverse=True)
        formatted = [
            f"{SUPPORTED_MOVIE_GENRES.get(int(gid), gid)} ({weight:+.2f})"
            for gid, weight in sorted_genres
            if weight != 0
        ]
        lines.append("  Genre weights: " + (", ".join(formatted) if formatted else "Neutral"))
    else:
        lines.append("  Genre weights: Neutral (no reactions yet)")

    lines.append(HEAVY_DIVIDER)
    return "\n".join(lines)


def format_recommendations(
    items: list[dict[str, Any] | ScoredMovie],
    *,
    query: str | None = None,
    filters: dict[str, Any] | None = None,
    ranking_mode: str | None = None,
    warnings: list[str] | None = None,
    show_breakdown: bool = False,
) -> str:
    """Render the complete recommendation screen as a formatted string."""
    header = [HEAVY_DIVIDER, "MY MEDIA DISCOVERY - RECOMMENDED MOVIES"]
    if query:
        header.append(f"Request: {query}")
    if filters is not None:
        header.append(f"Filters: {format_filters_summary(filters)}")
    if ranking_mode:
        header.append(f"Ranking: {ranking_mode}")
    header.append(HEAVY_DIVIDER)

    body: list[str] = []
    for warning in warnings or []:
        body.append(f"Warning: {warning}")
    if warnings:
        body.append(DIVIDER)

    if not items:
        body.extend([
            "No matching movies were found after applying your filters and dislike exclusions.",
            "Try broadening your genre, keyword, runtime, or release-year criteria.",
            HEAVY_DIVIDER,
        ])
        return "\n".join(header + body)

    cards = [format_movie_card(item, idx, show_breakdown=show_breakdown) for idx, item in enumerate(items, 1)]
    return "\n".join(header + body) + "\n" + f"\n{DIVIDER}\n".join(cards) + f"\n{HEAVY_DIVIDER}"


def fetch_recommendations_for_display(
    user_request: str,
    *,
    profile_path: str | Path = DEFAULT_PROFILE_PATH,
    preferences_path: str | Path = DEFAULT_PREFERENCES_PATH,
    top_n: int = DEFAULT_RESULT_COUNT,
) -> dict[str, Any]:
    """Run the teammate pipeline while retaining scores and explanations for UI display."""
    is_safe, block_reason = check_request_safety(user_request) #check if the user request is safe and does not contain any blocked content
    if not is_safe:
        raise ValueError(block_reason)
    
    warnings: list[str] = []
    try:
        profile = load_profile(profile_path)
    except ProfileReadError as error:
        warnings.append(f"{error}. Continuing without learned preferences or dislike exclusions.")
        profile = new_profile()

    with movie_exclusions(profile["disliked_ids"]):
        context = build_request_context(user_request, preferences_path=preferences_path)
        filters = context.hard_filters
        settings = context.saved_preferences

        if required_movie_fields(settings):
            movies = find_movies(filters, preferences=settings)
            scored = score_retrieved_movies(movies, filters, settings)
            selected = select_recommendations(scored, count=top_n)
            if any(item.coverage < 1.0 for item in selected):
                warnings.append("Some recommendations lack preference metadata; ranking uses available evidence.")
            return {
                "items": selected,
                "filters": filters,
                "profile": profile,
                "settings": settings,
                "ranking_mode": "Explicit preference sliders (0-100)",
                "warnings": warnings,
            }

        movies = find_movies(filters)
        if not seen_ids(profile):
            return {
                "items": movies[:top_n],
                "filters": filters,
                "profile": profile,
                "settings": settings,
                "ranking_mode": "Default retrieval order (no active sliders or reactions)",
                "warnings": warnings,
            }

        ranked = rank_movies(movies, profile, top_n=top_n, include_scores=True)
        return {
            "items": ranked,
            "filters": filters,
            "profile": profile,
            "settings": settings,
            "ranking_mode": "Learned reaction profile (0-100% fit)",
            "warnings": warnings,
        }


def _extract_movie_dict(item: dict[str, Any] | ScoredMovie) -> dict[str, Any]:
    return asdict(item.movie) if isinstance(item, ScoredMovie) else item


def interactive_session(
    initial_request: str | None = None,
    *,
    profile_path: str | Path = DEFAULT_PROFILE_PATH,
    preferences_path: str | Path = DEFAULT_PREFERENCES_PATH,
    top_n: int = DEFAULT_RESULT_COUNT,
    show_breakdown: bool = False,
) -> int:
    """Interactive CLI loop for recommendations, preference sliders, and feedback."""
    last_state: dict[str, Any] | None = None
    last_query: str | None = None

    def run_and_display(query: str) -> None:
        nonlocal last_state, last_query
        print("\nFinding and ranking movies...")
        state = fetch_recommendations_for_display(
            query,
            profile_path=profile_path,
            preferences_path=preferences_path,
            top_n=top_n,
        )
        last_state, last_query = state, query
        print(
            format_recommendations(
                state["items"],
                query=query,
                filters=state["filters"],
                ranking_mode=state["ranking_mode"],
                warnings=state["warnings"],
                show_breakdown=show_breakdown,
            )
        )

    if initial_request:
        try:
            run_and_display(initial_request)
        except (ValueError, AgentError, PreferencesError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1

    print(
        "\nCommands: enter a movie request, or type:\n"
        "  like <#> | dislike <#> | skip <#>   (record reaction on a listed movie)\n"
        "  prefs                               (edit explicit preference sliders)\n"
        "  profile                             (view sliders + learned taste weights)\n"
        "  details                             (toggle score breakdown bars)\n"
        "  quit                                (exit)\n"
    )

    while True:
        try:
            raw = input("MyMediaDiscovery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if not raw:
            continue
        lowered = raw.lower()
        if lowered in ("quit", "exit", "q"):
            print("Goodbye!")
            return 0
        if lowered == "prefs":
            try:
                run_preference_menu(preferences_path)
            except PreferencesError as error:
                print(f"Error: {error}")
            continue
        if lowered == "profile":
            try:
                prof = load_profile(profile_path)
            except ProfileReadError as error:
                print(f"Warning: {error}")
                prof = new_profile()
            try:
                prefs = load_preferences(preferences_path)
            except PreferencesError as error:
                print(f"Error: {error}")
                continue
            print(format_profile_and_settings(prof, prefs))
            continue
        if lowered == "details":
            show_breakdown = not show_breakdown
            if last_state is not None:
                print(
                    format_recommendations(
                        last_state["items"],
                        query=last_query,
                        filters=last_state["filters"],
                        ranking_mode=last_state["ranking_mode"],
                        warnings=last_state["warnings"],
                        show_breakdown=show_breakdown,
                    )
                )
            else:
                print(f"Score breakdown {'enabled' if show_breakdown else 'disabled'}.")
            continue

        parts = lowered.split()
        if len(parts) == 2 and parts[0] in ("like", "dislike", "skip") and parts[1].isdigit():
            items = last_state["items"] if last_state else []
            idx = int(parts[1]) - 1
            if not (0 <= idx < len(items)):
                print(f"Pick a movie number between 1 and {len(items)}.")
                continue
            action_map = {"like": "liked", "dislike": "disliked", "skip": "not_interested"}
            chosen = _extract_movie_dict(items[idx])
            try:
                updated_profile = record_feedback(chosen, action_map[parts[0]], profile_path)
            except (ValueError, OSError) as error:
                print(f"Error: {error}")
                continue
            print(f"Recorded '{action_map[parts[0]]}' for {chosen['title']}.")
            print(format_profile_and_settings(updated_profile, load_preferences(preferences_path)))
            continue

        try:
            run_and_display(raw)
        except (ValueError, AgentError, PreferencesError) as error:
            print(f"Error: {error}")

def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="*", help="Initial natural-language movie request")
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH), help="Path to learned profile JSON")
    parser.add_argument("--preferences", default=str(DEFAULT_PREFERENCES_PATH), help="Path to explicit preferences JSON")
    parser.add_argument("--top", type=_positive_int, default=DEFAULT_RESULT_COUNT, help="Number of recommendations to display")
    parser.add_argument("--details", action="store_true", help="Show component score bars")
    parser.add_argument("--once", action="store_true", help="Print recommendations once and exit")
    args = parser.parse_args(argv)

    initial_query = " ".join(args.request).strip() or None
    if args.once:
        if not initial_query:
            parser.error("--once requires a movie request")
        try:
            state = fetch_recommendations_for_display(
                initial_query,
                profile_path=args.profile,
                preferences_path=args.preferences,
                top_n=args.top,
            )
        except (ValueError, AgentError, PreferencesError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        print(
            format_recommendations(
                state["items"],
                query=initial_query,
                filters=state["filters"],
                ranking_mode=state["ranking_mode"],
                warnings=state["warnings"],
                show_breakdown=args.details,
            )
        )
        return 0

    return interactive_session(
        initial_request=initial_query,
        profile_path=args.profile,
        preferences_path=args.preferences,
        top_n=args.top,
        show_breakdown=args.details,
    )


if __name__ == "__main__":
    raise SystemExit(main())