"""Play-level aggregates from the play-by-play that the player lines do not carry.

In plain words: adds up individual plays into the totals the tested ideas need.
"""

from __future__ import annotations

from typing import Final, Literal

import duckdb
import pandas as pd

from src.modeling.bundles import base
from src.modeling.player_lines import RUNNER_EVENTS

OUT_EVENTS: Final[tuple[str, ...]] = (
    "field_out",
    "grounded_into_double_play",
    "force_out",
    "double_play",
    "sac_fly",
    "sac_fly_double_play",
    "fielders_choice_out",
    "triple_play",
)


def _plate_appearance() -> str:
    runners = ", ".join(f"'{event}'" for event in RUNNER_EVENTS)
    return (
        f"is_complete AND event_type NOT IN ({runners}) "
        "AND NOT regexp_matches(event_type, '^(stolen_base|caught_stealing|pickoff)')"
    )


def batted_outs_sql(role: Literal["pitcher", "batter"]) -> str:
    """Ground and air outs on batted balls per game and player, read from the play text."""
    events = ", ".join(f"'{event}'" for event in OUT_EVENTS)
    return f"""
        SELECT game_pk, {role}_id AS player_id,
               count(*) FILTER (WHERE regexp_matches(description, 'ground')) AS ground,
               count(*) FILTER (
                   WHERE NOT regexp_matches(description, 'ground')
                     AND regexp_matches(description, 'flies|fly|pops|pop |popped|lines|line |lined')
               ) AS air
        FROM bronze.mlb_pbp_plays
        WHERE is_complete AND event_type IN ({events})
        GROUP BY game_pk, {role}_id
    """


def sacrifice_flies_sql() -> str:
    """Sacrifice flies per game and batter: not an at-bat, and not on the player lines."""
    return f"""
        SELECT game_pk, batter_id AS player_id, count(*) AS sac_fly
        FROM bronze.mlb_pbp_plays
        WHERE {_plate_appearance()} AND event_type LIKE 'sac_fly%'
        GROUP BY ALL
    """


def matchup_lines_sql() -> str:
    """Plate appearances per game, batter and pitcher with outcomes and the pitcher's hand."""
    return f"""
        SELECT game_pk, batter_id AS player_id, pitcher_id, min(pitch_hand) AS pitch_hand,
               count(*) AS pa,
               count(*) FILTER (WHERE event_type = 'walk') AS bb,
               count(*) FILTER (WHERE event_type = 'intent_walk') AS ibb,
               count(*) FILTER (WHERE event_type = 'hit_by_pitch') AS hbp,
               count(*) FILTER (WHERE event_type = 'single') AS singles,
               count(*) FILTER (WHERE event_type = 'double') AS doubles,
               count(*) FILTER (WHERE event_type = 'triple') AS triples,
               count(*) FILTER (WHERE event_type = 'home_run') AS hr,
               count(*) FILTER (
                   WHERE event_type LIKE 'sac_bunt%' OR event_type = 'catcher_interf'
               ) AS no_woba
        FROM bronze.mlb_pbp_plays
        WHERE {_plate_appearance()}
        GROUP BY game_pk, batter_id, pitcher_id
    """


def pitcher_order_sql() -> str:
    """The wOBA parts per game and pitcher by time through the order (1, 2, 3 or later)."""
    weights = " + ".join(
        f"{weight} * (event_type = '{event}')::int"
        for event, weight in (
            ("walk", 0.69),
            ("hit_by_pitch", 0.72),
            ("single", 0.89),
            ("double", 1.27),
            ("triple", 1.62),
            ("home_run", 2.10),
        )
    )
    return f"""
        WITH faced AS (
            SELECT game_pk, pitcher_id, event_type,
                   row_number() OVER (PARTITION BY game_pk, pitcher_id ORDER BY at_bat_index)
                       AS batter_number
            FROM bronze.mlb_pbp_plays WHERE {_plate_appearance()}
        )
        SELECT game_pk, pitcher_id AS player_id,
               least((batter_number - 1) // 9 + 1, 3) AS time_through,
               sum({weights}) AS woba_num,
               count(*) FILTER (
                   WHERE event_type NOT IN ('intent_walk', 'catcher_interf')
                     AND event_type NOT LIKE 'sac_bunt%'
               ) AS woba_den
        FROM faced GROUP BY ALL
    """


def team_game_sql() -> str:
    """Per game and batting side: runs after the sixth inning and sacrifice bunts."""
    return """
        WITH scored AS (
            SELECT game_pk, NOT is_top_inning AS is_home, inning, event_type,
                   home_score + away_score
                   - coalesce(lag(home_score + away_score) OVER game, 0) AS runs
            FROM bronze.mlb_pbp_plays
            WINDOW game AS (PARTITION BY game_pk ORDER BY at_bat_index)
        )
        SELECT game_pk, is_home,
               coalesce(sum(runs) FILTER (WHERE inning >= 7), 0) AS late_runs,
               count(*) FILTER (WHERE event_type LIKE 'sac_bunt%') AS bunts
        FROM scored GROUP BY game_pk, is_home
    """


def entries_sql() -> str:
    """Each pitcher's entry inning and the score margin when he entered."""
    return """
        WITH ordered AS (
            SELECT game_pk, pitcher_id, is_top_inning, inning, at_bat_index,
                   coalesce(lag(home_score - away_score) OVER game, 0) AS margin_before
            FROM bronze.mlb_pbp_plays
            WINDOW game AS (PARTITION BY game_pk ORDER BY at_bat_index)
        )
        SELECT game_pk, pitcher_id AS player_id,
               arg_min(inning, at_bat_index) AS entry_inning,
               arg_min(abs(margin_before), at_bat_index) AS entry_margin
        FROM ordered GROUP BY game_pk, pitcher_id
    """


def substitutions_sql() -> str:
    """Offensive substitutions per game and batting side."""
    return """
        SELECT e.game_pk, NOT p.is_top_inning AS is_home, count(*) AS pinch
        FROM bronze.mlb_pbp_events e
        JOIN bronze.mlb_pbp_plays p USING (game_pk, at_bat_index)
        WHERE e.event_type = 'offensive_substitution'
        GROUP BY ALL
    """


def substitute_entries_sql() -> str:
    """Every player who came into a game as a substitute, with the side he joined."""
    return """
        SELECT DISTINCT e.game_pk, e.player_id,
               CASE WHEN e.event_type = 'offensive_substitution' THEN NOT p.is_top_inning
                    ELSE p.is_top_inning END AS is_home
        FROM bronze.mlb_pbp_events e
        JOIN bronze.mlb_pbp_plays p USING (game_pk, at_bat_index)
        WHERE e.player_id IS NOT NULL
          AND e.event_type IN ('offensive_substitution', 'defensive_substitution',
                               'defensive_switch', 'pitching_substitution')
    """


def fastball_history(connection: duckdb.DuckDBPyConnection, context: base.Context) -> pd.DataFrame:
    """Four- and two-seam speed sums per game and pitcher, one row per appearance in Statcast."""
    sql = """
        SELECT game_pk, pitcher AS player_id,
               sum(release_speed) FILTER (WHERE pitch_type IN ('FF', 'SI')) AS speed,
               count(release_speed) FILTER (WHERE pitch_type IN ('FF', 'SI')) AS fastballs
        FROM silver.pitches GROUP BY game_pk, pitcher
    """
    return with_games(connection, sql, context)


def with_games(
    connection: duckdb.DuckDBPyConnection, sql: str, context: base.Context
) -> pd.DataFrame:
    """``sql``'s rows joined to the context's games (season, day, start, counted)."""
    rows = connection.execute(sql).df()
    games = context.games[["game_pk", "season", "day", "start_time", "counted"]]
    return rows.merge(games, on="game_pk", validate="many_to_one")
