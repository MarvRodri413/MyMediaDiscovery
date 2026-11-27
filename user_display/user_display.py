"""Terminal user interface for displaying ranked movie recommendations and capturing feedback."""

import argparse
import importlib.machinery
import importlib.util
import sys
import textwrap
from pathlib import Path
from typing import Any

from agent.agent_filters import get_filters_from_model
from agent.agent_retrieval import find_movies
from agent.errors import AgentError
from media_data_sources.movie_genres import SUPPORTED_MOVIE_GENRES
from recommendation_ranking.rank_media_for_profile import rank_movies
from user_profile.profile_reader import DEFAULT_PROFILE_PATH, load_profile

WIDTH = 76
DIVIDER = "-" * WIDTH
HEAVY_DIVIDER = "=" * WIDTH

PART_LABELS = {
    "genre": "Genre affinity",
    "quality": "TMDB rating quality",
    "runtime": "Runtime fit",
    "language": "Language preference",
    "decade": "Decade preference",
}


def _load_feedback_module():
    """Load user_profile/record_user_feedback whether or not it has a .py extension."""
    profile_dir = Path(__file__).resolve().parents[1] / "user_profile"
    for candidate in (profile_dir / "record_user_feedback.py", profile_dir / "record_user_feedback"):
        if candidate.exists():
            loader = importlib.machinery.SourceFileLoader("user_profile.record_user_feedback", str(candidate))
            spec = importlib.util.spec_from_loader(loader.name, loader)
            if spec is not None:
                module = importlib.util.module_from_spec(spec)
                loader.exec_module(module)
                return module
    raise ImportError("Could not locate user_profile/record_user_feedback")


def resolve_genre_names(genre_ids: list[int] | None) -> str:
    """Convert TMDB integer genre IDs into a readable comma-separated list."""
    if genre_ids is None:
        return "Unknown genres"
    if not genre_ids:
        return "Unclassified"
    return ", ".join(SUPPORTED_MOVIE_GENRES.get(gid, f"Genre #{gid}") for gid in genre_ids)


def summarize_match_reasons(score_parts: dict[str, float] | None) -> list[str]:
    """Turn 0-1 score_parts into concise human-readable explanations (0.5 is neutral)."""
    if not score_parts:
        return []
    reasons: list[str] = []
    if score_parts.get("genre", 0.5) >= 0.6:
        reasons.append("Strong genre match for your profile")
    elif score_parts.get("genre", 0.5) <= 0.35:
        reasons.append("Includes genres you usually rate lower")

    if score_parts.get("quality", 0.5) >= 0.75:
        reasons.append("Critically well-rated on TMDB")

    if score_parts.get("runtime", 0.5) >= 0.8:
        reasons.append("Close to your preferred runtime")
    elif score_parts.get("runtime", 0.5) <= 0.3:
        reasons.append("Outside your usual runtime window")

    if score_parts.get("decade", 0.5) >= 0.6:
        reasons.append("From a release era you enjoy")

    if score_parts.get("language", 0.5) >= 0.6:
        reasons.append("Matches your language preference")

    return reasons or ["Balanced overall fit"]


def format_filters_summary(filters: dict[str, Any] | None) -> str:
    """Format extracted MovieFilters dict into a compact one-line summary."""
    if not filters:
        return "None (broad search)"
    parts: list[str] = []
    if filters.get("include_genre_ids"):
        mode = filters.get("genre_match", "any").upper()
        names = resolve_genre_names(filters["include_genre_ids"])
        parts.append(f"Genres ({mode}): {names}")
    if filters.get("exclude_genre_ids"):
        parts.append(f"Exclude: {resolve_genre_names(filters['exclude_genre_ids'])}")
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


def format_movie_card(movie: dict[str, Any], rank: int, show_breakdown: bool = False) -> str:
    """Format a single ranked movie dictionary into a terminal display card."""
    title = movie.get("title", "Untitled")
    release_date = movie.get("release_date") or ""
    year = release_date[:4] if len(release_date) >= 4 else "Year N/A"
    runtime = f"{movie['runtime_minutes']} min" if movie.get("runtime_minutes") else "Runtime N/A"
    lang = (movie.get("original_language") or "??").upper()
    genres = resolve_genre_names(movie.get("genre_ids"))

    vote_avg = movie.get("vote_average")
    vote_cnt = movie.get("vote_count")
    if vote_avg is not None:
        rating_str = f"{vote_avg:.1f}/10 ({vote_cnt:,} votes)" if vote_cnt else f"{vote_avg:.1f}/10"
    else:
        rating_str = "Unrated"

    score = movie.get("score")
    match_str = f"{score * 100:.0f}% match" if isinstance(score, (int, float)) else "Unscored"

    lines = [
        f"[{rank}] {title} ({year})  |  {match_str}  |  TMDB ID: {movie.get('tmdb_id')}",
        f"    Genres:   {genres}",
        f"    Details:  {runtime}  |  Lang: {lang}  |  TMDB: {rating_str}",
    ]

    reasons = summarize_match_reasons(movie.get("score_parts"))
    if reasons:
        lines.append(f"    Why:      {'; '.join(reasons)}")

    overview = (movie.get("overview") or "").strip()
    if overview:
        wrapped = textwrap.fill(overview, width=WIDTH - 14, subsequent_indent=" " * 14)
        lines.append(f"    Synopsis: {wrapped}")

    if show_breakdown and movie.get("score_parts"):
        lines.append("    Score Breakdown:")
        for key, label in PART_LABELS.items():
            val = movie["score_parts"].get(key)
            if val is not None:
                bar_len = int(round(val * 20))
                bar = "#" * bar_len + "." * (20 - bar_len)
                lines.append(f"      - {label:<21} [{bar}] {val:.2f}")

    return "\n".join(lines)


def format_profile_summary(profile: dict[str, Any]) -> str:
    """Format the user's learned preference weights for display."""
    lines = [
        HEAVY_DIVIDER,
        f"USER PROFILE: {profile.get('user_id', 'default')} "
        f"(reactions recorded: {profile.get('rating_count', 0)})",
        DIVIDER,
        f"Liked movies: {len(profile.get('liked_ids', []))}  |  "
        f"Disliked: {len(profile.get('disliked_ids', []))}  |  "
        f"Not interested: {len(profile.get('not_interested_ids', []))}",
    ]

    pref_runtime = profile.get("preferred_runtime_minutes")
    lines.append(f"Preferred runtime: {f'{pref_runtime} min' if pref_runtime else 'Not set'}")

    genre_weights = profile.get("genre_weights") or {}
    if genre_weights:
        sorted_genres = sorted(genre_weights.items(), key=lambda kv: kv[1], reverse=True)
        formatted = [
            f"{SUPPORTED_MOVIE_GENRES.get(int(gid), gid)} ({weight:+.2f})"
            for gid, weight in sorted_genres
            if weight != 0
        ]
        lines.append("Genre weights: " + (", ".join(formatted) if formatted else "Neutral"))
    else:
        lines.append("Genre weights: Neutral (no ratings yet)")

    decade_weights = profile.get("decade_weights") or {}
    if decade_weights:
        decades = [f"{dec}s ({w:+.2f})" for dec, w in sorted(decade_weights.items()) if w != 0]
        if decades:
            lines.append("Decade weights: " + ", ".join(decades))

    lines.append(HEAVY_DIVIDER)
    return "\n".join(lines)


def format_recommendations(
    movies: list[dict[str, Any]],
    query: str | None = None,
    filters: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    show_breakdown: bool = False,
) -> str:
    """Render the complete recommendation screen as a formatted string."""
    header = [HEAVY_DIVIDER, "MY MEDIA DISCOVERY - RECOMMENDED MOVIES"]
    if query:
        header.append(f"Request: {query}")
    if filters is not None:
        header.append(f"Filters: {format_filters_summary(filters)}")
    if profile is not None:
        header.append(
            f"Profile: {profile.get('user_id', 'default')} "
            f"({profile.get('rating_count', 0)} past reactions)"
        )
    header.append(HEAVY_DIVIDER)

    if not movies:
        header.extend([
            "No matching movies were found after applying your filters and seen-movie history.",
            "Try broadening your genre, runtime, or release-year criteria.",
            HEAVY_DIVIDER,
        ])
        return "\n".join(header)

    cards = [format_movie_card(movie, idx, show_breakdown=show_breakdown) for idx, movie in enumerate(movies, 1)]
    return "\n".join(header) + "\n" + f"\n{DIVIDER}\n".join(cards) + f"\n{HEAVY_DIVIDER}"


def get_recommendations_with_context(
    user_request: str,
    profile_path: str | Path = DEFAULT_PROFILE_PATH,
    top_n: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Run filter extraction, candidate retrieval, and profile ranking, returning all context."""
    if not user_request.strip():
        raise ValueError("Supply a nonempty movie request")
    filters = get_filters_from_model(user_request)
    candidates = find_movies(filters)
    profile = load_profile(profile_path)
    ranked = rank_movies(candidates, profile, top_n=top_n)
    return ranked, filters, profile


def interactive_session(
    initial_request: str | None = None,
    profile_path: str | Path = DEFAULT_PROFILE_PATH,
    top_n: int = 5,
    show_breakdown: bool = False,
) -> int:
    """Interactive CLI loop for requesting recommendations and recording user feedback."""
    feedback_mod = _load_feedback_module()
    last_movies: list[dict[str, Any]] = []
    last_query: str | None = None
    last_filters: dict[str, Any] | None = None

    def run_and_display(query: str) -> None:
        nonlocal last_movies, last_query, last_filters
        print("\nFinding and ranking movies...")
        ranked, filters, profile = get_recommendations_with_context(
            query, profile_path=profile_path, top_n=top_n
        )
        last_movies, last_query, last_filters = ranked, query, filters
        print(format_recommendations(ranked, query=query, filters=filters, profile=profile, show_breakdown=show_breakdown))

    if initial_request:
        try:
            run_and_display(initial_request)
        except (ValueError, AgentError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1

    print(
        "\nCommands: enter a new movie request, or type:\n"
        "  like <#> | dislike <#> | skip <#>   (record feedback on a listed movie)\n"
        "  details                             (toggle score breakdown view)\n"
        "  profile                             (view your learned taste profile)\n"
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
        if lowered == "profile":
            print(format_profile_summary(load_profile(profile_path)))
            continue
        if lowered == "details":
            show_breakdown = not show_breakdown
            if last_movies:
                print(
                    format_recommendations(
                        last_movies,
                        query=last_query,
                        filters=last_filters,
                        profile=load_profile(profile_path),
                        show_breakdown=show_breakdown,
                    )
                )
            else:
                print(f"Score breakdown {'enabled' if show_breakdown else 'disabled'}.")
            continue

        parts = lowered.split()
        if len(parts) == 2 and parts[0] in ("like", "dislike", "skip") and parts[1].isdigit():
            idx = int(parts[1]) - 1
            if not (0 <= idx < len(last_movies)):
                print(f"Pick a movie number between 1 and {len(last_movies)}.")
                continue
            action_map = {"like": "liked", "dislike": "disliked", "skip": "not_interested"}
            chosen = last_movies[idx]
            updated_profile = feedback_mod.record_feedback(chosen, action_map[parts[0]], profile_path)
            print(f"Recorded '{action_map[parts[0]]}' for {chosen['title']}.")
            print(format_profile_summary(updated_profile))
            continue

        try:
            run_and_display(raw)
        except (ValueError, AgentError) as error:
            print(f"Error: {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", nargs="*", help="Initial natural-language movie request")
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE_PATH), help="Path to user profile JSON")
    parser.add_argument("--top", type=int, default=5, help="Number of recommendations to display")
    parser.add_argument("--details", action="store_true", help="Show component score bars")
    parser.add_argument("--once", action="store_true", help="Print recommendations once and exit")
    args = parser.parse_args(argv)

    initial_query = " ".join(args.request).strip() or None
    if args.once:
        if not initial_query:
            parser.error("--once requires a movie request")
        try:
            ranked, filters, profile = get_recommendations_with_context(
                initial_query, profile_path=args.profile, top_n=args.top
            )
        except (ValueError, AgentError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        print(format_recommendations(ranked, query=initial_query, filters=filters, profile=profile, show_breakdown=args.details))
        return 0

    return interactive_session(
        initial_request=initial_query,
        profile_path=args.profile,
        top_n=args.top,
        show_breakdown=args.details,
    )


if __name__ == "__main__":
    raise SystemExit(main())