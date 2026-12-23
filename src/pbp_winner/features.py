"""Pre-game features of the play-by-play-only winner model, one row per game.

In plain words: describes each upcoming game using only the play-by-play of earlier games.

Every history comes from ``bronze.mlb_pbp_*``. ``silver.games`` supplies only the schedule
(teams, first-pitch time, season) and ``silver.finished_later`` the games that count in no
history. Labels are the play-by-play's final scores.

Leakage rules:

* Every window ends at ``1 PRECEDING``, ordered by ``silver.games.game_date`` (first pitch,
  Eastern wall clock), then ``game_pk``. The play-by-play's own timestamps are never used.
* The only thing read from the game being predicted is who starts on the mound, which is
  announced before first pitch (:func:`starters_sql`).
* A game finished on a later day gets its pre-game values and adds to no history.

Counts are summed as integers (:data:`WOBA_POINTS` is in hundredths), so the values do not
depend on how many threads DuckDB uses.
"""

from __future__ import annotations

from datetime import datetime
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText
from src.features.team_strength import (
    blended_strength,
    elo_ratings,
    game_score_v2,
    marcel_prior,
    season_totals,
    team_game_rows,
)

UPCOMING_GAME_PK: Final[int] = -1

PLATE_APPEARANCE_EVENTS: Final[tuple[str, ...]] = (
    "single", "double", "triple", "home_run", "walk", "intent_walk", "hit_by_pitch",
    "strikeout", "strikeout_double_play", "field_out", "force_out",
    "grounded_into_double_play", "double_play", "triple_play", "fielders_choice",
    "fielders_choice_out", "field_error", "sac_fly", "sac_fly_double_play", "sac_bunt",
    "sac_bunt_double_play", "catcher_interf",
)  # fmt: skip
"""Event types that end a batter's turn; caught stealing and the like are not among them."""

WOBA_POINTS: Final[dict[str, int]] = {
    "walk": 69,
    "hit_by_pitch": 72,
    "single": 89,
    "double": 127,
    "triple": 162,
    "home_run": 210,
}
"""Fixed linear weights of wOBA in hundredths; not fitted on any season here."""

FEATURES: Final[tuple[str, ...]] = (
    "elo_logit",
    "run_diff_strength_diff",
    "bat_woba_diff",
    "bat_k_rate_diff",
    "bat_bb_rate_diff",
    "bat_woba_recent_diff",
    "sp_woba_diff",
    "sp_k_minus_bb_diff",
    "sp_batters_per_start_diff",
    "sp_rest_days_diff",
    "bp_woba_diff",
    "bp_k_minus_bb_diff",
    "bp_recent_load_diff",
)
"""The model's inputs, each home minus away except ``elo_logit`` (already the home side's)."""


class FeatureSettings(BaseModel):
    """Window lengths and the fixed priors that thin samples are shrunk toward."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    team_games: int = 162
    recent_games: int = 15
    starter_starts: int = 10
    load_days: int = 3
    rest_cap_days: int = 10
    """Rest is capped here; a debut counts as fully rested."""
    prior_batters: int = 300
    prior_starts: int = 3
    league_woba: float = 0.320
    league_k_rate: float = 0.22
    league_bb_rate: float = 0.08
    league_batters_per_start: float = 22.0


SETTINGS: Final[FeatureSettings] = FeatureSettings()


class UpcomingGame(BaseModel):
    """A game that has not been played: what is known before first pitch."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_start: datetime
    """First pitch as Eastern wall-clock time, without a time zone, like ``silver.games``."""
    home_team_id: int
    away_team_id: int
    home_starter_id: int
    away_starter_id: int


def _sql_strings(values: tuple[str, ...]) -> SqlText:
    return ", ".join(f"'{value}'" for value in values)


def games_sql() -> SqlText:
    """The schedule, with each game's final score taken from its last play."""
    return """
        CREATE OR REPLACE TEMP TABLE pbp_games AS
        WITH finals AS (
            SELECT game_pk, arg_max(home_score, at_bat_index) AS home_score,
                   arg_max(away_score, at_bat_index) AS away_score
            FROM bronze.mlb_pbp_plays GROUP BY game_pk
        )
        SELECT g.game_pk::BIGINT AS game_pk, g.season::INTEGER AS season,
               g.game_date AS game_start, g.local_date, g.home_team_id, g.away_team_id,
               f.home_score, f.away_score,
               g.game_pk NOT IN (SELECT game_pk FROM silver.finished_later) AS counted
        FROM silver.games g JOIN finals f USING (game_pk)
    """


def starters_sql() -> SqlText:
    """Each side's starting pitcher: the one fact read from the game being predicted.

    The starter is whoever threw the first pitch. A play names the pitcher who *finished* it,
    so a starter pulled after throwing to the first batter is recovered from that
    substitution's ``replaced_player_id``; one replaced before any pitch never started.
    ``home_pitching`` is True for the home side, which pitches the top of an inning.
    """
    return """
        CREATE OR REPLACE TEMP TABLE pbp_starters AS
        WITH first_batter AS (
            SELECT game_pk, is_top_inning AS home_pitching, min(at_bat_index) AS at_bat_index,
                   arg_min(pitcher_id, at_bat_index) AS finished_by
            FROM bronze.mlb_pbp_plays GROUP BY ALL
        ),
        pulled AS (
            SELECT f.game_pk, f.home_pitching,
                   arg_min(e.replaced_player_id, e.event_index) AS starter_id
            FROM first_batter f
            JOIN bronze.mlb_pbp_events e USING (game_pk, at_bat_index)
            WHERE e.event_type = 'pitching_substitution' AND e.replaced_player_id IS NOT NULL
              AND EXISTS (
                  SELECT 1 FROM bronze.mlb_pbp_events t
                  WHERE t.game_pk = e.game_pk AND t.at_bat_index = e.at_bat_index
                    AND t.is_pitch AND t.event_index < e.event_index
              )
            GROUP BY ALL
        )
        SELECT game_pk, home_pitching, coalesce(p.starter_id, f.finished_by) AS pitcher_id
        FROM first_batter f LEFT JOIN pulled p USING (game_pk, home_pitching)
    """


def plate_appearances_sql() -> SqlText:
    """One row per completed batter's turn, with integer outcome counts."""
    points = " ".join(f"WHEN '{event}' THEN {value}" for event, value in WOBA_POINTS.items())
    return f"""
        CREATE OR REPLACE TEMP TABLE pbp_pa AS
        SELECT game_pk, at_bat_index, is_top_inning AS home_pitching, pitcher_id,
               CASE event_type {points} ELSE 0 END AS woba_points,
               (event_type IN ('strikeout', 'strikeout_double_play'))::INTEGER AS strikeout,
               (event_type = 'walk')::INTEGER AS walk,
               (event_type IN ('walk', 'intent_walk'))::INTEGER AS any_walk,
               (event_type IN ('single', 'double', 'triple', 'home_run'))::INTEGER AS hit,
               (event_type = 'home_run')::INTEGER AS home_run
        FROM bronze.mlb_pbp_plays
        WHERE event_type IN ({_sql_strings(PLATE_APPEARANCE_EVENTS)})
    """


def pitcher_games_sql() -> SqlText:
    """One row per pitcher per game: batters faced and what they did; starters always listed."""
    return """
        CREATE OR REPLACE TEMP TABLE pbp_pitcher_games AS
        WITH faced AS (
            SELECT game_pk, home_pitching, pitcher_id, count(*) AS batters,
                   sum(woba_points) AS woba_points, sum(strikeout) AS strikeouts,
                   sum(walk) AS walks
            FROM pbp_pa GROUP BY ALL
        ),
        listed AS (
            SELECT game_pk, home_pitching, pitcher_id, s.pitcher_id IS NOT NULL AS is_starter,
                   coalesce(f.batters, 0) AS batters, coalesce(f.woba_points, 0) AS woba_points,
                   coalesce(f.strikeouts, 0) AS strikeouts, coalesce(f.walks, 0) AS walks
            FROM faced f
            FULL JOIN (SELECT *, pitcher_id AS starter_key FROM pbp_starters) s
                USING (game_pk, home_pitching, pitcher_id)
        )
        SELECT l.*, g.game_start, g.local_date, g.counted
        FROM listed l JOIN pbp_games g USING (game_pk)
    """


def starter_features_sql(settings: FeatureSettings = SETTINGS) -> SqlText:
    """Each starter's record before this game: career rates, length of start and rest."""
    prior = settings.prior_batters
    woba = f"{settings.league_woba * 100 * prior}"
    k_minus_bb = f"{(settings.league_k_rate - settings.league_bb_rate) * prior}"
    return f"""
        CREATE OR REPLACE TEMP TABLE pbp_starter_features AS
        WITH career AS (
            SELECT game_pk, home_pitching, is_starter, local_date,
                   coalesce(sum(batters) FILTER (WHERE counted) OVER earlier, 0) AS batters,
                   coalesce(sum(woba_points) FILTER (WHERE counted) OVER earlier, 0) AS points,
                   coalesce(sum(strikeouts - walks) FILTER (WHERE counted) OVER earlier, 0)
                       AS k_minus_bb,
                   max(local_date) FILTER (WHERE counted) OVER earlier AS last_date
            FROM pbp_pitcher_games
            WINDOW earlier AS (PARTITION BY pitcher_id ORDER BY game_start, game_pk
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        ),
        length AS (
            SELECT game_pk, home_pitching,
                   coalesce(sum(batters) FILTER (WHERE counted) OVER recent, 0) AS batters,
                   count(*) FILTER (WHERE counted) OVER recent AS starts
            FROM pbp_pitcher_games WHERE is_starter
            WINDOW recent AS (PARTITION BY pitcher_id ORDER BY game_start, game_pk
                              ROWS BETWEEN {settings.starter_starts} PRECEDING AND 1 PRECEDING)
        )
        SELECT c.game_pk, c.home_pitching,
               (c.points + {woba}) / (c.batters + {prior}) / 100.0 AS sp_woba,
               (c.k_minus_bb + {k_minus_bb}) / (c.batters + {prior}) AS sp_k_minus_bb,
               (l.batters + {settings.league_batters_per_start * settings.prior_starts})
                   / (l.starts + {settings.prior_starts}) AS sp_batters_per_start,
               coalesce(least(c.local_date - c.last_date, {settings.rest_cap_days}),
                        {settings.rest_cap_days}) AS sp_rest_days
        FROM career c JOIN length l USING (game_pk, home_pitching)
        WHERE c.is_starter
    """


def team_games_sql() -> SqlText:
    """One row per team per game: its batting and its relievers' work."""
    return """
        CREATE OR REPLACE TEMP TABLE pbp_team_games AS
        WITH sides AS (
            SELECT game_pk, TRUE AS is_home, home_team_id AS team_id FROM pbp_games
            UNION ALL
            SELECT game_pk, FALSE, away_team_id FROM pbp_games
        ),
        batting AS (
            SELECT game_pk, NOT home_pitching AS is_home, count(*) AS pa,
                   sum(woba_points) AS woba_points, sum(strikeout) AS strikeouts,
                   sum(walk) AS walks
            FROM pbp_pa GROUP BY ALL
        ),
        bullpen AS (
            SELECT game_pk, home_pitching AS is_home, sum(batters) AS batters,
                   sum(woba_points) AS woba_points, sum(strikeouts - walks) AS k_minus_bb
            FROM pbp_pitcher_games WHERE NOT is_starter GROUP BY ALL
        )
        SELECT s.*, g.game_start, g.local_date, g.counted,
               coalesce(b.pa, 0) AS pa, coalesce(b.woba_points, 0) AS bat_points,
               coalesce(b.strikeouts, 0) AS bat_strikeouts, coalesce(b.walks, 0) AS bat_walks,
               coalesce(r.batters, 0) AS bp_batters, coalesce(r.woba_points, 0) AS bp_points,
               coalesce(r.k_minus_bb, 0) AS bp_k_minus_bb
        FROM sides s
        JOIN pbp_games g USING (game_pk)
        LEFT JOIN batting b USING (game_pk, is_home)
        LEFT JOIN bullpen r USING (game_pk, is_home)
    """


def team_features_sql(settings: FeatureSettings = SETTINGS) -> SqlText:
    """Each team's record before this game, and its relievers' work in the last days."""
    prior = settings.prior_batters
    woba = f"{settings.league_woba * 100 * prior}"

    def total(column: str, window: str) -> SqlText:
        return f"coalesce(sum({column}) FILTER (WHERE counted) OVER {window}, 0)"

    def rate(numerator: str, denominator: str, window: str, league: float) -> SqlText:
        return (
            f"({total(numerator, window)} + {league * prior}) "
            f"/ ({total(denominator, window)} + {prior})"
        )

    def woba_rate(numerator: str, denominator: str, window: str) -> SqlText:
        return (
            f"({total(numerator, window)} + {woba}) "
            f"/ ({total(denominator, window)} + {prior}) / 100.0"
        )

    frame = (
        "PARTITION BY team_id ORDER BY game_start, game_pk ROWS BETWEEN {} PRECEDING "
        "AND 1 PRECEDING"
    )
    k_minus_bb = settings.league_k_rate - settings.league_bb_rate
    return f"""
        CREATE OR REPLACE TEMP TABLE pbp_team_features AS
        WITH load AS (
            SELECT a.game_pk, a.is_home, coalesce(sum(b.bp_batters), 0) AS bp_recent_load
            FROM pbp_team_games a
            LEFT JOIN pbp_team_games b
              ON b.team_id = a.team_id AND b.counted
             AND b.local_date >= a.local_date - {settings.load_days}
             AND (b.game_start, b.game_pk) < (a.game_start, a.game_pk)
            GROUP BY ALL
        ),
        rates AS (
            SELECT game_pk, is_home,
                   {woba_rate("bat_points", "pa", "season_long")} AS bat_woba,
                   {rate("bat_strikeouts", "pa", "season_long", settings.league_k_rate)}
                       AS bat_k_rate,
                   {rate("bat_walks", "pa", "season_long", settings.league_bb_rate)}
                       AS bat_bb_rate,
                   {woba_rate("bat_points", "pa", "recent")} AS bat_woba_recent,
                   {woba_rate("bp_points", "bp_batters", "season_long")} AS bp_woba,
                   {rate("bp_k_minus_bb", "bp_batters", "season_long", k_minus_bb)}
                       AS bp_k_minus_bb
            FROM pbp_team_games
            WINDOW season_long AS ({frame.format(settings.team_games)}),
                   recent AS ({frame.format(settings.recent_games)})
        )
        SELECT * FROM rates JOIN load USING (game_pk, is_home)
    """


def differences_sql() -> SqlText:
    """Home minus away for every starter and team feature, in game order."""
    starter = ("sp_woba", "sp_k_minus_bb", "sp_batters_per_start", "sp_rest_days")
    team = (
        "bat_woba", "bat_k_rate", "bat_bb_rate", "bat_woba_recent", "bp_woba",
        "bp_k_minus_bb", "bp_recent_load",
    )  # fmt: skip
    columns = ",\n               ".join(
        [f"hs.{name} - aws.{name} AS {name}_diff" for name in starter]
        + [f"ht.{name} - awt.{name} AS {name}_diff" for name in team]
    )
    return f"""
        SELECT g.*, {columns}
        FROM pbp_games g
        LEFT JOIN pbp_starter_features hs ON hs.game_pk = g.game_pk AND hs.home_pitching
        LEFT JOIN pbp_starter_features aws
               ON aws.game_pk = g.game_pk AND NOT aws.home_pitching
        LEFT JOIN pbp_team_features ht ON ht.game_pk = g.game_pk AND ht.is_home
        LEFT JOIN pbp_team_features awt ON awt.game_pk = g.game_pk AND NOT awt.is_home
        ORDER BY g.game_start, g.game_pk
    """


def starter_lines_sql() -> SqlText:
    """Each start's pitching line, from which Elo's Game Score is computed."""
    return """
        WITH outs AS (
            SELECT r.game_pk, p.pitcher_id, count(DISTINCT (r.at_bat_index, r.out_number)) AS outs
            FROM bronze.mlb_pbp_runners r
            JOIN bronze.mlb_pbp_plays p USING (game_pk, at_bat_index)
            WHERE r.is_out GROUP BY ALL
        ),
        runs AS (
            SELECT game_pk, responsible_pitcher_id AS pitcher_id, count(*) AS runs
            FROM bronze.mlb_pbp_runners WHERE is_scoring_event GROUP BY ALL
        ),
        batters AS (
            SELECT game_pk, pitcher_id, sum(strikeout) AS strikeouts, sum(any_walk) AS walks,
                   sum(hit) AS hits, sum(home_run) AS home_runs
            FROM pbp_pa GROUP BY ALL
        )
        SELECT game_pk, s.home_pitching, s.pitcher_id,
               coalesce(o.outs, 0) AS outs, coalesce(b.strikeouts, 0) AS strikeouts,
               coalesce(b.walks, 0) AS walks, coalesce(b.hits, 0) AS hits,
               coalesce(r.runs, 0) AS runs, coalesce(b.home_runs, 0) AS home_runs
        FROM pbp_starters s
        LEFT JOIN outs o USING (game_pk, pitcher_id)
        LEFT JOIN runs r USING (game_pk, pitcher_id)
        LEFT JOIN batters b USING (game_pk, pitcher_id)
    """


def _add_upcoming(connection: duckdb.DuckDBPyConnection, game: UpcomingGame) -> None:
    """List an unplayed game: no score, and it counts in no history."""
    connection.execute(
        "INSERT INTO pbp_games VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, FALSE)",
        [
            UPCOMING_GAME_PK,
            game.game_start.year,
            game.game_start,
            game.game_start.date(),
            game.home_team_id,
            game.away_team_id,
        ],
    )
    connection.execute(
        "INSERT INTO pbp_starters VALUES (?, TRUE, ?), (?, FALSE, ?)",
        [UPCOMING_GAME_PK, game.home_starter_id, UPCOMING_GAME_PK, game.away_starter_id],
    )


def _elo_and_strength(games: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """The project's Elo and run-differential prior, fed with play-by-play results only."""
    frame = games[
        ["game_pk", "season", "home_team_id", "away_team_id", "home_score", "away_score", "counted"]
    ].copy()
    # Plain floats: an unplayed game's missing score would otherwise give a nullable integer
    # column, whose values Elo's logarithm would take at single precision.
    scores = ["home_score", "away_score"]
    frame[scores] = frame[scores].astype("float64")
    lines = lines.assign(
        game_score=game_score_v2(
            lines["outs"],
            lines["strikeouts"],
            lines["walks"],
            lines["hits"],
            lines["runs"],
            lines["home_runs"],
        )
    )
    for side, home_pitching in (("home", True), ("away", False)):
        starts = lines[lines["home_pitching"] == home_pitching].set_index("game_pk")
        frame[f"{side}_sp_id"] = frame["game_pk"].map(starts["pitcher_id"])
        frame[f"{side}_sp_game_score"] = frame["game_pk"].map(starts["game_score"])
    team_games = team_game_rows(frame)
    # Every (season, team) gets a prior, including one whose season has not started yet.
    pairs = team_games[["season", "team_id"]].drop_duplicates()
    totals = pairs.merge(season_totals(team_games), how="left").fillna(0)
    strength = blended_strength(team_games, marcel_prior(totals))
    by_side = strength.set_index(["game_index", "is_home"])["strength_rd_pg"].unstack()
    probability = elo_ratings(frame)["elo_prob_home"]
    return pd.DataFrame(
        {
            "elo_prob_home": probability,
            "elo_logit": np.log(probability / (1 - probability)),
            "run_diff_strength_diff": by_side[True] - by_side[False],
        },
        index=frame.index,
    )


def build_features(
    connection: duckdb.DuckDBPyConnection,
    upcoming: UpcomingGame | None = None,
    settings: FeatureSettings = SETTINGS,
) -> pd.DataFrame:
    """One row per game in first-pitch order, with :data:`FEATURES` and ``home_win``.

    Only temporary tables are written, so a read-only connection will do.

    Args:
        connection: A warehouse connection with the play-by-play and schedule tables.
        upcoming: An unplayed game to add, listed under :data:`UPCOMING_GAME_PK`.
        settings: Windows and priors.

    Returns:
        ``home_win`` is NaN for a tie or an unplayed game.

    Raises:
        ValueError: If a join repeated or lost a game.
    """
    connection.execute(games_sql())
    connection.execute(starters_sql())
    if upcoming is not None:
        _add_upcoming(connection, upcoming)
    for statement in (
        plate_appearances_sql(),
        pitcher_games_sql(),
        starter_features_sql(settings),
        team_games_sql(),
        team_features_sql(settings),
    ):
        connection.execute(statement)
    frame = connection.execute(differences_sql()).df()
    expected = connection.execute("SELECT count(*) FROM pbp_games").fetchone()
    if expected is None or len(frame) != expected[0] or frame["game_pk"].duplicated().any():
        raise ValueError("the feature joins repeated or lost games")
    frame = frame.join(_elo_and_strength(frame, connection.execute(starter_lines_sql()).df()))
    margin = frame["home_score"] - frame["away_score"]
    frame["home_win"] = (margin > 0).astype(float).where(margin.notna() & (margin != 0))
    return frame
