"""Match the Odds API events to MLB game_pk, using the MLB schedule as the reference.

An Odds API event carries no game id, so it is matched on its teams and start time. The
reference is the MLB Stats API schedule, which lists every game with its status and game type,
including postponed and postseason games. silver.games holds only played regular-season games,
so it cannot be the reference: a postponed game would be matched to the other half of its
doubleheader, and postseason games would have nowhere to go.

The unit of matching is a scheduled instance: one game_pk on one date. A game_pk can be listed
twice, for a postponed game and its makeup, or a suspended game finished on a later date.

Each event gets one role:

    primary     the event for a played game (status Final or Completed Early), one per instance
    secondary   a further event for an instance already taken by a primary: a time change or a
                duplicate listing; it keeps the game_pk
    unplayed    the event's nearest instance was postponed, cancelled or not yet played; it keeps
                that game_pk, so its prices are not a close
    unmatched   no game with these teams within a day; the reason says why

Teams are compared as an unordered pair, because a feed sometimes lists home and away the other
way round. Such a match is flagged home_away_swapped. Matching uses the events' park-local (New
York) date first. If an event has no game on that date, it may match an unclaimed game with the
same teams one day either side; that match is labelled match_tier = 'adjacent_day', because the
event's commence_time is then unreliable.

    python -m src.odds.odds_api.match              fetch the schedule, then match
    python -m src.odds.odds_api.match --no-fetch   match against the schedule already in bronze
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any, Final, cast

import duckdb
import pandas as pd
import requests

from src.core.config import get_logger
from src.core.http_client import JsonGetter
from src.core.teams import fullname_to_retro
from src.mlb.mlb_api import OFFICIAL_GAME_STATES, SCHEDULE_URL
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import TableBuild, materialize_table

logger = get_logger(__name__, timestamped=True)

SCHEDULE_FIRST_YEAR: Final[int] = 2024
SCHEDULE_LAST_YEAR: Final[int] = 2026
SCHEDULE_GAME_TYPES: Final[frozenset[str]] = frozenset({"R", "F", "D", "L", "W", "A"})
"""Regular season, postseason and the All-Star game. Spring training (S) is left out."""
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
PARK_TIME_ZONE: Final[str] = "America/New_York"
PLAYED_STATUSES: Final[frozenset[str]] = OFFICIAL_GAME_STATES
"""Game statuses that mean the game was played. A shortened game is still played."""

SOURCES: Final[tuple[str, ...]] = (
    "src/odds/odds_api/match.py",
    "src/core/teams.py",
    "src/mlb/mlb_api.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.odds.odds_api.match"
SCHEDULE_BUILD: Final[TableBuild] = TableBuild(
    table="bronze.mlb_schedule_games", layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND
)
MATCH_BUILD: Final[TableBuild] = TableBuild(
    table="silver.odds_api_event_games",
    layer="silver",
    sources=SOURCES,
    depends_on=("silver.odds_api_events", "bronze.mlb_schedule_games"),
    builder=BUILDER_COMMAND,
)

ROLE_PRIMARY: Final[str] = "primary"
ROLE_SECONDARY: Final[str] = "secondary"
ROLE_UNPLAYED: Final[str] = "unplayed"
ROLE_UNMATCHED: Final[str] = "unmatched"
TIER_SAME_DAY: Final[str] = "same_day"
TIER_ADJACENT_DAY: Final[str] = "adjacent_day"
REASON_LEAGUE_NAME: Final[str] = "league name, not a club (All-Star game)"
REASON_UNMAPPED: Final[str] = "team name not in src/core/teams.py"
REASON_NO_GAME: Final[str] = "no MLB game with these teams within one day"

EVENT_QUERY: Final[str] = """
    SELECT event_id,
           min(commence_ts) AS commence_ts,
           any_value(home_team) AS home_team,
           any_value(away_team) AS away_team,
           count(DISTINCT requested_ts) AS n_instants
    FROM silver.odds_api_events
    GROUP BY event_id
"""
SCHEDULE_QUERY: Final[str] = """
    SELECT game_pk, game_date, local_date, home_team, away_team, game_type, status
    FROM bronze.mlb_schedule_games
"""


def parse_schedule(payload: dict[str, Any]) -> list[dict[str, object]]:
    """The games of the wanted types in one schedule response, as schedule rows."""
    rows: list[dict[str, object]] = []
    for day in payload.get("dates", []):
        for game in day.get("games", []):
            game_type = game.get("gameType")
            if game_type not in SCHEDULE_GAME_TYPES:
                continue
            game_et = pd.Timestamp(game["gameDate"]).tz_convert(PARK_TIME_ZONE).tz_localize(None)
            rows.append(
                {
                    "game_pk": int(game["gamePk"]),
                    "game_date": game_et,
                    "local_date": game_et.date(),
                    "home_team": game["teams"]["home"]["team"]["name"],
                    "away_team": game["teams"]["away"]["team"]["name"],
                    "game_type": game_type,
                    "status": game["status"]["detailedState"],
                }
            )
    return rows


def fetch_schedule(get: JsonGetter = requests.get) -> pd.DataFrame:
    """The MLB schedule for the seasons this project covers, one request per year."""
    rows: list[dict[str, object]] = []
    for year in range(SCHEDULE_FIRST_YEAR, SCHEDULE_LAST_YEAR + 1):
        response = get(
            SCHEDULE_URL,
            params={"sportId": 1, "startDate": f"{year}-01-01", "endDate": f"{year}-12-31"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        rows.extend(parse_schedule(response.json()))
    frame = pd.DataFrame(rows)
    logger.info("schedule: %d games of types %s", len(frame), sorted(SCHEDULE_GAME_TYPES))
    return frame


def _codes(names: pd.Series[str]) -> pd.Series[Any]:
    """Each team name's Retrosheet franchise code (missing when the name is not a franchise)."""
    return names.map(fullname_to_retro)


ALL_STAR_NAMES: Final[dict[str, str]] = {
    "National League": "National League All-Stars",
    "American League": "American League All-Stars",
}
"""The feed names the All-Star teams by league; the schedule names them with 'All-Stars'."""


def _team_key(name: str, code: object) -> str:
    """The franchise code when the name maps to one, otherwise the name as the schedule spells it."""
    if isinstance(code, str):
        return code
    return ALL_STAR_NAMES.get(name, name)


def _team_pair(home_key: str, away_key: str) -> str:
    """The two team keys as an unordered pair."""
    return "|".join(sorted([home_key, away_key]))


def _team_keys(names: pd.Series[str], codes: pd.Series[Any]) -> list[str]:
    """Each team's key: its franchise code, or its name when it has none (:func:`_team_key`)."""
    return [_team_key(name, code) for name, code in zip(names, codes, strict=True)]


def _team_pairs(home_keys: Sequence[str], away_keys: Sequence[str]) -> list[str]:
    """Each game's two team keys as an unordered pair (:func:`_team_pair`)."""
    return [_team_pair(home, away) for home, away in zip(home_keys, away_keys, strict=True)]


def _is_league_name(name: str) -> bool:
    """Whether the feed names an All-Star team by its league rather than as All-Stars."""
    return name in {"National League", "American League"}


def match_events(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per event with its game, role, match tier and start-time gap.

    Args:
        events: event_id, commence_ts (UTC), home_team, away_team, n_instants.
        games: game_pk, game_date (park-local, naive), local_date, home_team, away_team,
            game_type, status.

    Returns:
        One row per event: event_id, game_pk, game_local_date, game_type, status, role,
        match_tier, home_away_swapped, start_gap_min, n_candidates, n_instants, commence_ts,
        local_date, home_team, away_team, reason.
    """
    events = events.copy()
    events["commence_ts"] = pd.to_datetime(events["commence_ts"], utc=True)
    events["start_et"] = events["commence_ts"].dt.tz_convert(PARK_TIME_ZONE).dt.tz_localize(None)
    events["local_date"] = events["start_et"].dt.date
    events["home_code"] = _codes(events["home_team"])
    events["home_key"] = _team_keys(events["home_team"], events["home_code"])
    events["away_code"] = _codes(events["away_team"])
    event_away_keys = _team_keys(events["away_team"], events["away_code"])
    events["team_pair"] = _team_pairs(events["home_key"].tolist(), event_away_keys)

    games = games.copy()
    games["local_date"] = pd.to_datetime(games["local_date"]).dt.date
    games["game_home_code"] = _codes(games["home_team"])
    games["game_home_key"] = _team_keys(games["home_team"], games["game_home_code"])
    games["game_away_code"] = _codes(games["away_team"])
    game_away_keys = _team_keys(games["away_team"], games["game_away_code"])
    games["team_pair"] = _team_pairs(games["game_home_key"].tolist(), game_away_keys)
    # a game_pk can be listed twice (a postponed game and its makeup), so the scheduled instance
    # (game_pk and date) is the unit of matching; game_pk is only the output
    games["instance"] = games["game_pk"].astype(str) + "@" + games["local_date"].astype(str)
    game_cols = [
        "game_pk",
        "instance",
        "game_date",
        "local_date",
        "team_pair",
        "game_home_key",
        "game_type",
        "status",
    ]

    # events or games with an unmapped team are left out of the joins, so two Nones never meet
    mapped_events = events[events["team_pair"].notna()]
    mapped_games = games[games["team_pair"].notna()][game_cols]

    same_day = mapped_events.merge(mapped_games, on=["local_date", "team_pair"])
    same_day["tier"] = TIER_SAME_DAY
    same_day["tier_rank"] = 0

    # adjacent-day candidates only for events with no game on their own date
    without_same_day = set(events["event_id"]) - set(same_day["event_id"])
    loose = mapped_events[mapped_events["event_id"].isin(without_same_day)].merge(
        mapped_games, on=["team_pair"], suffixes=("", "_game")
    )
    day_apart = (
        (pd.to_datetime(loose["local_date"]) - pd.to_datetime(loose["local_date_game"]))
        .abs()
        .dt.days
    )
    adjacent = loose[day_apart <= 1].copy()
    adjacent["tier"] = TIER_ADJACENT_DAY
    adjacent["tier_rank"] = 1

    pairs = pd.concat([same_day, adjacent], ignore_index=True)
    pairs["home_away_swapped"] = pairs["home_key"] != pairs["game_home_key"]
    pairs["gap_min"] = (pairs["start_et"] - pairs["game_date"]).abs().dt.total_seconds() / 60

    # one instance per event and one event per instance: same-day pairs first, then the closest
    # start, then the orientation the feed and the schedule agree on, then the listings count
    ordered = pairs.sort_values(
        ["tier_rank", "gap_min", "home_away_swapped", "n_instants", "event_id", "instance"],
        ascending=[True, True, True, False, True, True],
    )
    taken_instances: set[str] = set()
    assigned: dict[str, dict[str, object]] = {}
    for pair in ordered.itertuples(index=False):
        event_id, instance = str(pair.event_id), str(pair.instance)
        if event_id in assigned or instance in taken_instances:
            continue
        assigned[event_id] = _pair_info(pair)
        taken_instances.add(instance)

    nearest = pairs.sort_values(
        ["tier_rank", "gap_min", "home_away_swapped", "instance"]
    ).drop_duplicates("event_id")
    nearest_map = {str(pair.event_id): _pair_info(pair) for pair in nearest.itertuples(index=False)}
    candidate_count = pairs.groupby("event_id").size()

    rows: list[dict[str, object]] = []
    for event in events.itertuples(index=False):
        event_id = str(event.event_id)
        base: dict[str, object] = {
            "event_id": event.event_id,
            "n_candidates": int(candidate_count.get(event_id, 0)),
            "n_instants": int(cast(int, event.n_instants)),
            "commence_ts": event.commence_ts,
            "local_date": event.local_date,
            "home_team": event.home_team,
            "away_team": event.away_team,
        }
        if event_id in assigned:
            info = assigned[event_id]
            role = ROLE_PRIMARY if info["status"] in PLAYED_STATUSES else ROLE_UNPLAYED
            rows.append({**base, **info, "role": role, "reason": None})
        elif event_id in nearest_map:
            info = nearest_map[event_id]
            rows.append({**base, **info, "role": ROLE_SECONDARY, "reason": None})
        else:
            if _is_league_name(str(event.home_team)) or _is_league_name(str(event.away_team)):
                reason = REASON_LEAGUE_NAME
            elif pd.isna(event.home_code) or pd.isna(event.away_code):
                reason = REASON_UNMAPPED
            else:
                reason = REASON_NO_GAME
            rows.append(
                {
                    **base,
                    "game_pk": None,
                    "game_local_date": None,
                    "game_type": None,
                    "status": None,
                    "match_tier": None,
                    "home_away_swapped": None,
                    "start_gap_min": None,
                    "role": ROLE_UNMATCHED,
                    "reason": reason,
                }
            )

    frame = pd.DataFrame(rows)
    frame["game_pk"] = frame["game_pk"].astype("Int64")
    return frame.sort_values("event_id").reset_index(drop=True)


def _pair_info(row: Any) -> dict[str, object]:
    """The game fields an event takes from the instance it was paired with."""
    return {
        "game_pk": int(row.game_pk),
        "game_local_date": row.game_date.date(),
        "game_type": row.game_type,
        "status": row.status,
        "match_tier": row.tier,
        "home_away_swapped": bool(row.home_away_swapped),
        "start_gap_min": float(row.gap_min),
    }


def write_schedule(connection: duckdb.DuckDBPyConnection, schedule: pd.DataFrame) -> None:
    """Store the schedule reference in bronze."""
    connection.register("schedule_frame", schedule)
    try:
        materialize_table(connection, SCHEDULE_BUILD, "SELECT * FROM schedule_frame")
    finally:
        connection.unregister("schedule_frame")


def run(
    connection: duckdb.DuckDBPyConnection, schedule: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Match the warehouse events to the schedule and write silver.odds_api_event_games.

    With ``schedule`` None, the schedule already in bronze is used.
    """
    if schedule is not None:
        write_schedule(connection, schedule)
    events = connection.execute(EVENT_QUERY).df()
    games = connection.execute(SCHEDULE_QUERY).df()
    matched = match_events(events, games)
    connection.register("matched", matched)
    try:
        materialize_table(connection, MATCH_BUILD, "SELECT * FROM matched")
    finally:
        connection.unregister("matched")
    return matched


def summary(matched: pd.DataFrame) -> dict[str, object]:
    """Counts a reviewer needs: roles, tiers, reasons and the start-gap spread of primaries."""
    primaries = matched[matched["role"] == ROLE_PRIMARY]
    gaps = primaries["start_gap_min"].astype(float)
    unmatched = matched[matched["role"] == ROLE_UNMATCHED]
    return {
        "events": len(matched),
        "primary": len(primaries),
        "secondary": int((matched["role"] == ROLE_SECONDARY).sum()),
        "unplayed": int((matched["role"] == ROLE_UNPLAYED).sum()),
        "unmatched": len(unmatched),
        "primary_games_distinct": int(primaries["game_pk"].nunique()),
        "adjacent_day_matches": int((matched["match_tier"] == TIER_ADJACENT_DAY).sum()),
        "home_away_swapped": int((matched["home_away_swapped"] == True).sum()),  # noqa: E712
        "primary_gap_within_5_min": int((gaps <= 5).sum()),
        "primary_gap_over_120_min": int((gaps > 120).sum()),
        "unmatched_reasons": unmatched["reason"].value_counts().to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Match each Odds API event to its MLB ``game_pk``.

    ``--no-fetch`` reuses the MLB schedule already stored.
    """
    parser = argparse.ArgumentParser(description="Match Odds API events to MLB game_pk")
    parser.add_argument(
        "--no-fetch", action="store_true", help="use the schedule already in bronze"
    )
    args = parser.parse_args(argv)
    with connect() as connection:
        schedule = None if args.no_fetch else fetch_schedule()
        matched = run(connection, schedule)
    for key, value in summary(matched).items():
        logger.info("%s: %s", key, value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
