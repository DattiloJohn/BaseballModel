"""``gold.starter_extras``: what the starter's history says about tonight's hitters, catcher and spring.

Research-list items 35, 56 and 100, one row per game (``home_<c>``, ``away_<c>``, ``<c>_diff``;
:mod:`src.features.datapoint_common`). A team column describes **that team's starting pitcher**
(``silver.game_boxscore``) against the opposing lineup (``silver.lineup_actual``).

==============================  ===================================================================
item 35                         ``hvp_k_edge``: over the opposing hitters, the strikeout rate each
                                has had against this pitcher (shrunk toward his own pre-game rate,
                                ``gold.batter_game_stats.k_pct_eb``, by
                                :attr:`ExtrasSettings.matchup_prior_pa` plate appearances) minus
                                that pre-game rate, averaged over the lineup; ``hvp_pa_total``:
                                the plate appearances they have had against him in all
item 56                         ``battery_k_edge``: the pitcher's strikeout rate with tonight's
                                catcher (shrunk toward his rate with everyone by
                                :attr:`ExtrasSettings.battery_prior_pa`) minus his rate with
                                everyone; ``battery_pa``: plate appearances with this catcher
item 100                        ``spring_velo_delta``: the pitcher's mean fastball speed in the
                                season's spring-training games minus his mean fastball speed in
                                the previous regular season; ``spring_k_pct``: his strikeouts per
                                plate appearance in spring; ``spring_pitches``: the fastballs
                                behind the first. All empty after
                                :attr:`ExtrasSettings.spring_window_days` days of the season
==============================  ===================================================================

**Leakage (README §4).** Matchup, battery and overall histories hold earlier games only (first-pitch
order, ``game_start`` then ``game_pk``); a game finished on a later day
(``silver.finished_later``) adds nothing. A spring row counts only if it precedes the pitcher's
first game of the season, so none is dated on or after a game that uses it; the previous completed
season's speed is used (2021 reads 2019: 2020 lives in the ``isolated`` schema). **Coverage:** spring
Statcast is held for 2019 and 2021-2026 only (about ten late-March days a year, and about half the
pitches carry a speed), so 2017-2018 are empty (2016 holds 252 rows of one day, 3 April, filed as
spring, which give 14 team-sides a spring strikeout rate and no speed) and spring values need at least
:attr:`ExtrasSettings.min_spring_fastballs` fastballs.

CLI
---
    python -m src.features.starter_extras           # build and enforce the gates
    python -m src.features.starter_extras --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.features.datapoint_common import FamilySpec, pivot_sides
from src.features.lineup_context import PRIOR_SEASON
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.warehouse.finished_later import TABLE as FINISHED_LATER_TABLE
from src.warehouse.finished_later import counted_condition
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "gold.starter_extras"
BUILDER_COMMAND: Final[str] = "python -m src.features.starter_extras"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/starter_extras.py",
    "src/features/datapoint_common.py",
    "src/features/lineup_context.py",
    "src/strikeouts/strikeout_windows.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.team_game",
    "silver.pitches",
    "silver.game_boxscore",
    "silver.lineup_actual",
    "bronze.statcast_pitches",
    "gold.batter_game_stats",
    FINISHED_LATER_TABLE,
)
PA_END: Final[SqlText] = "events IS NOT NULL AND events NOT IN ('truncated_pa', 'game_advisory')"
STRIKEOUT: Final[SqlText] = "events IN ('strikeout', 'strikeout_double_play')"
THROWN: Final[SqlText] = "description NOT IN ('automatic_ball', 'automatic_strike')"
FASTBALLS: Final[SqlText] = "pitch_type IN ('FF', 'SI')"

SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "hvp_k_edge", "hvp_pa_total", "battery_k_edge", "battery_pa", "spring_velo_delta",
    "spring_k_pct", "spring_pitches",
)  # fmt: skip
SPEC: Final[FamilySpec] = FamilySpec(
    name="starter_extras",
    table=TABLE,
    builder_command=BUILDER_COMMAND,
    items={
        35: ("hvp_k_edge", "hvp_pa_total"),
        56: ("battery_k_edge", "battery_pa"),
        100: ("spring_velo_delta", "spring_k_pct", "spring_pitches"),
    },
    side_columns=SIDE_COLUMNS,
    # plate appearances together keep growing with the history, so a model trained on 2016 alone
    # meets 2017's totals as an extrapolation. Added AFTER the first test matrix (2026-10-30) blew
    # up on this (strikeouts, squared error +102); the limits are round numbers near the columns'
    # typical range, not tuned on any model result, and both runs are reported (README §9).
    caps={"hvp_pa_total": 150.0, "battery_pa": 400.0},
)


class ExtrasSettings(BaseModel):
    """Priors and thresholds (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    matchup_prior_pa: float = 50.0
    battery_prior_pa: float = 100.0
    min_pitcher_pa: float = 100.0
    """Plate appearances of his own a pitcher needs before his battery edge exists."""
    min_hitters: int = 6
    min_spring_fastballs: int = 30
    spring_window_days: int = 45
    catcher_position: int = 2


SETTINGS: Final[ExtrasSettings] = ExtrasSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def matchup_lines_sql() -> SqlText:
    """Plate appearances and strikeouts per (game, pitcher, batter)."""
    return f"""
        SELECT game_pk, pitcher AS pitcher_id, batter AS batter_id,
               count(*) FILTER (WHERE {PA_END}) AS pa,
               count(*) FILTER (WHERE {STRIKEOUT}) AS k
        FROM silver.pitches WHERE {THROWN}
        GROUP BY game_pk, pitcher, batter HAVING count(*) FILTER (WHERE {PA_END}) > 0
    """


def battery_lines_sql() -> SqlText:
    """Plate appearances and strikeouts per (game, pitcher, catcher behind the plate)."""
    return f"""
        SELECT game_pk, pitcher AS pitcher_id, fielder_2 AS catcher_id,
               count(*) FILTER (WHERE {PA_END}) AS pa,
               count(*) FILTER (WHERE {STRIKEOUT}) AS k
        FROM silver.pitches WHERE {THROWN} AND fielder_2 IS NOT NULL
        GROUP BY game_pk, pitcher, fielder_2 HAVING count(*) FILTER (WHERE {PA_END}) > 0
    """


def starts_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """Each team's starter and catcher, the opposing hitters, and the clock, per team-game.

    One row per (game, team, opposing hitter); ``catcher_id`` is the team's own starting catcher.
    ``counted`` is on ``g.game_pk``.
    """
    return f"""
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id FROM silver.game_boxscore
            WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore WHERE "awaySP_ID" IS NOT NULL
        ), catchers AS (
            SELECT game_pk, is_home, min(mlbam_id) AS catcher_id FROM silver.lineup_actual
            WHERE fielding_pos = 2 GROUP BY game_pk, is_home
        )
        SELECT s.game_pk, s.is_home, s.pitcher_id, c.catcher_id, l.mlbam_id AS batter_id,
               CAST(g.season AS INTEGER) AS season, g.game_date AS game_start, g.local_date,
               {counted} AS counted
        FROM starters s
        JOIN silver.games g USING (game_pk)
        LEFT JOIN catchers c ON c.game_pk = s.game_pk AND c.is_home = s.is_home
        JOIN silver.lineup_actual l ON l.game_pk = s.game_pk AND l.is_home = NOT s.is_home
    """


def hitter_rates_sql() -> SqlText:
    """Each hitter's pre-game empirical-Bayes strikeout rate in each game."""
    return "SELECT game_pk, mlbam_id AS batter_id, k_pct_eb FROM gold.batter_game_stats"


def spring_sql() -> SqlText:
    """Per (pitcher, year): spring fastballs, their mean speed, plate appearances and strikeouts.

    Only spring rows dated *before the pitcher's first regular-season game* of the year count: a
    row filed as spring on or after that day (the 252 rows of 2016-04-03 are opening day) is not
    history for his games.
    """
    return f"""
        WITH first_game AS (
            SELECT p.pitcher AS pitcher_id, CAST(g.season AS INTEGER) AS season,
                   min(g.local_date) AS first_date
            FROM silver.pitches p JOIN silver.games g USING (game_pk) GROUP BY 1, 2
        )
        SELECT s.pitcher AS pitcher_id, f.season,
               count(*) FILTER (WHERE s.pitch_type IN ('FF', 'SI')
                                AND s.release_speed IS NOT NULL) AS fastballs,
               avg(s.release_speed) FILTER (WHERE s.pitch_type IN ('FF', 'SI')) AS fastball_speed,
               count(*) FILTER (WHERE {PA_END.replace("events", "s.events")}) AS spring_pa,
               count(*) FILTER (WHERE {STRIKEOUT.replace("events", "s.events")}) AS spring_k
        FROM bronze.statcast_pitches s
        JOIN first_game f ON f.pitcher_id = s.pitcher AND f.season = year(s.game_date)
        WHERE s.game_type = 'S' AND s.game_date < f.first_date
          AND s.description NOT IN ('automatic_ball', 'automatic_strike')
        GROUP BY s.pitcher, f.season
    """


def regular_speed_sql() -> SqlText:
    """Per (pitcher, season): mean fastball speed of the regular season."""
    return f"""
        SELECT pitcher AS pitcher_id, CAST(g.season AS INTEGER) AS season,
               avg(release_speed) AS regular_speed
        FROM silver.pitches p JOIN silver.games g USING (game_pk)
        WHERE {FASTBALLS} AND release_speed IS NOT NULL AND p.{THROWN} GROUP BY 1, 2
    """


# ---------------------------------------------------------------------------
# Cumulative histories
# ---------------------------------------------------------------------------
class Timeline(NamedTuple):
    """One key's counted games oldest first, with running totals *through* each game."""

    starts: NDArray[np.datetime64]
    pa: NDArray[np.float64]
    k: NDArray[np.float64]


History = dict[tuple[int, ...], Timeline]


def build_history(lines: pd.DataFrame, keys: list[str], games: pd.DataFrame) -> History:
    """Running ``pa`` and ``k`` per key (tuple of ``keys``) over its counted games.

    ``lines`` holds the ``keys``, ``game_pk``, ``pa`` and ``k``; ``games`` holds ``game_pk``,
    ``game_start`` and ``counted``. A game that is not counted adds nothing.
    """
    rows = lines.merge(games[["game_pk", "game_start", "counted"]], on="game_pk")
    rows = rows[rows["counted"].astype(bool)].copy()
    rows["game_start"] = pd.to_datetime(rows["game_start"])
    rows = rows.sort_values([*keys, "game_start", "game_pk"], kind="stable")
    rows["cum_pa"] = rows.groupby(keys, sort=False)["pa"].cumsum()
    rows["cum_k"] = rows.groupby(keys, sort=False)["k"].cumsum()
    out: History = {}
    for key, group in rows.groupby(keys, sort=False):
        label = (int(key),) if not isinstance(key, tuple) else tuple(int(part) for part in key)
        out[label] = Timeline(
            group["game_start"].to_numpy("datetime64[ns]"),
            group["cum_pa"].to_numpy(dtype=np.float64),
            group["cum_k"].to_numpy(dtype=np.float64),
        )
    return out


def before(history: History, key: tuple[int, ...], start: pd.Timestamp) -> tuple[float, float]:
    """``(plate appearances, strikeouts)`` of ``key`` in counted games that began before ``start``."""
    timeline = history.get(key)
    if timeline is None:
        return 0.0, 0.0
    position = int(np.searchsorted(timeline.starts, np.datetime64(start, "ns"), side="left"))
    if position == 0:
        return 0.0, 0.0
    return float(timeline.pa[position - 1]), float(timeline.k[position - 1])


def matchup_edges(
    starts: pd.DataFrame,
    rates: pd.DataFrame,
    history: History,
    settings: ExtrasSettings = SETTINGS,
) -> pd.DataFrame:
    """``hvp_k_edge`` and ``hvp_pa_total`` per (game, is_home).

    ``starts`` is :func:`starts_sql` (one row per opposing hitter); ``rates`` holds ``game_pk``,
    ``batter_id`` and the hitter's pre-game ``k_pct_eb``.
    """
    rows = starts.merge(rates, on=["game_pk", "batter_id"], how="left")
    rows["game_start"] = pd.to_datetime(rows["game_start"])
    pa_hp, edges = [], []
    for pitcher, batter, started, base in zip(
        rows["pitcher_id"], rows["batter_id"], rows["game_start"], rows["k_pct_eb"], strict=True
    ):
        pa, k = before(history, (int(pitcher), int(batter)), started)
        pa_hp.append(pa)
        edges.append((k - pa * base) / (pa + settings.matchup_prior_pa) if base == base else np.nan)
    rows["pa_hp"], rows["edge"] = pa_hp, edges
    grouped = rows.groupby(["game_pk", "is_home"], sort=False)
    out = pd.DataFrame(
        {
            "hvp_k_edge": grouped["edge"]
            .mean()
            .where(grouped["edge"].count() >= settings.min_hitters),
            "hvp_pa_total": grouped["pa_hp"].sum(),
        }
    )
    return out.reset_index()


def battery_edges(
    starts: pd.DataFrame,
    overall: History,
    battery: History,
    settings: ExtrasSettings = SETTINGS,
) -> pd.DataFrame:
    """``battery_k_edge`` and ``battery_pa`` per (game, is_home); one row per team-game in ``starts``."""
    teams = starts.drop_duplicates(["game_pk", "is_home"])
    edge, together = [], []
    for pitcher, catcher, started in zip(
        teams["pitcher_id"], teams["catcher_id"], pd.to_datetime(teams["game_start"]), strict=True
    ):
        pa_all, k_all = before(overall, (int(pitcher),), started)
        if catcher != catcher or pa_all < settings.min_pitcher_pa:
            edge.append(np.nan)
            together.append(
                np.nan
                if catcher != catcher
                else before(battery, (int(pitcher), int(catcher)), started)[0]
            )
            continue
        pa_c, k_c = before(battery, (int(pitcher), int(catcher)), started)
        rate = k_all / pa_all
        edge.append(
            (k_c + settings.battery_prior_pa * rate) / (pa_c + settings.battery_prior_pa) - rate
        )
        together.append(pa_c)
    return pd.DataFrame(
        {"game_pk": teams["game_pk"].to_numpy(), "is_home": teams["is_home"].to_numpy(),
         "battery_k_edge": edge, "battery_pa": together}
    )  # fmt: skip


def spring_features(
    starts: pd.DataFrame,
    spring: pd.DataFrame,
    regular: pd.DataFrame,
    first_day: pd.DataFrame,
    settings: ExtrasSettings = SETTINGS,
) -> pd.DataFrame:
    """The spring columns per (game, is_home).

    ``spring`` is :func:`spring_sql`, ``regular`` is :func:`regular_speed_sql` and ``first_day``
    holds ``season`` and the date of the season's first game.
    """
    teams = starts.drop_duplicates(["game_pk", "is_home"])[
        ["game_pk", "is_home", "pitcher_id", "season", "local_date"]
    ]
    merged = teams.merge(spring, on=["pitcher_id", "season"], how="left")
    speeds = regular.rename(columns={"season": "prior_season", "regular_speed": "prior_speed"})
    merged["prior_season"] = merged["season"].map(PRIOR_SEASON)  # 2021 reads 2019: 2020 is isolated
    merged = merged.merge(speeds, on=["pitcher_id", "prior_season"], how="left")
    merged = merged.merge(first_day, on="season", how="left")
    days = (pd.to_datetime(merged["local_date"]) - pd.to_datetime(merged["first_day"])).dt.days
    live = (days <= settings.spring_window_days) & (
        merged["fastballs"] >= settings.min_spring_fastballs
    )
    return pd.DataFrame(
        {
            "game_pk": merged["game_pk"],
            "is_home": merged["is_home"],
            "spring_velo_delta": (merged["fastball_speed"] - merged["prior_speed"]).where(live),
            "spring_k_pct": (merged["spring_k"] / merged["spring_pa"]).where(live & (merged["spring_pa"] > 0)),
            "spring_pitches": merged["fastballs"].where(live),
        }
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build_frame(
    starts: pd.DataFrame,
    matchup_lines: pd.DataFrame,
    battery_lines: pd.DataFrame,
    rates: pd.DataFrame,
    spring: pd.DataFrame,
    regular: pd.DataFrame,
    settings: ExtrasSettings = SETTINGS,
) -> pd.DataFrame:
    """The table: one row per game, ``game_pk`` then :attr:`FamilySpec.model_columns`."""
    games = starts.drop_duplicates("game_pk")[["game_pk", "game_start", "counted"]]
    pitcher_lines = matchup_lines.groupby(["game_pk", "pitcher_id"], as_index=False)[
        ["pa", "k"]
    ].sum()
    matchup = build_history(matchup_lines, ["pitcher_id", "batter_id"], games)
    overall = build_history(pitcher_lines, ["pitcher_id"], games)
    battery = build_history(battery_lines, ["pitcher_id", "catcher_id"], games)
    first_day = starts.groupby("season")["local_date"].min().rename("first_day").reset_index()
    frame = (
        matchup_edges(starts, rates, matchup, settings)
        .merge(battery_edges(starts, overall, battery, settings), on=["game_pk", "is_home"], how="outer")
        .merge(spring_features(starts, spring, regular, first_day, settings), on=["game_pk", "is_home"], how="outer")
    )  # fmt: skip
    sides = pivot_sides(frame, list(SIDE_COLUMNS))
    return sides[["game_pk", *SPEC.model_columns]]


def load_inputs(connection: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Every raw frame :func:`build_frame` needs, read on one DuckDB thread."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "g.game_pk")
        return {
            "starts": connection.execute(starts_sql(counted)).df(),
            "matchup_lines": connection.execute(matchup_lines_sql()).df(),
            "battery_lines": connection.execute(battery_lines_sql()).df(),
            "rates": connection.execute(hitter_rates_sql()).df(),
            "spring": connection.execute(spring_sql()).df(),
            "regular": connection.execute(regular_speed_sql()).df(),
        }
    finally:
        connection.execute(f"SET threads = {threads}")


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_starter_extras_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT f.* FROM _starter_extras_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_starter_extras_frame")


class ExtrasReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    mean_hvp_edge: float
    hvp_filled_share: float
    mean_battery_edge: float
    battery_filled_share: float
    spring_filled_share: float
    mean_spring_delta: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> ExtrasReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT game_pk),
               avg((home_hvp_k_edge + away_hvp_k_edge) / 2),
               avg((home_hvp_k_edge IS NOT NULL)::INT) FILTER (WHERE g.season >= {PITCHES_FIRST_SEASON}),
               avg((home_battery_k_edge + away_battery_k_edge) / 2),
               avg((home_battery_k_edge IS NOT NULL)::INT) FILTER (WHERE g.season >= {PITCHES_FIRST_SEASON}),
               avg((home_spring_velo_delta IS NOT NULL)::INT),
               avg((home_spring_velo_delta + away_spring_velo_delta) / 2)
        FROM {TABLE} JOIN silver.games g USING (game_pk)
        """
    ).fetchone()
    games = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None and games is not None
    return ExtrasReport(
        rows=int(row[0]), games=int(games[0]), duplicate_games=int(row[0]) - int(row[1]),
        mean_hvp_edge=float(row[2]), hvp_filled_share=float(row[3]), mean_battery_edge=float(row[4]),
        battery_filled_share=float(row[5]), spring_filled_share=float(row[6]),
        mean_spring_delta=float(row[7]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: ExtrasReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("mean_hvp_edge", report.mean_hvp_edge, -0.01, 0.01),
        range_rule("hvp_filled_share", report.hvp_filled_share, 0.9, 1.0),
        range_rule("mean_battery_edge", report.mean_battery_edge, -0.01, 0.01),
        range_rule("battery_filled_share", report.battery_filled_share, 0.7, 1.0),
        range_rule("spring_filled_share", report.spring_filled_share, 0.001, 0.2),
        range_rule("mean_spring_delta", report.mean_spring_delta, -2.0, 2.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Starter extras")
        inputs = load_inputs(connection)
        materialize(connection, build_frame(**inputs))  # type: ignore[arg-type]
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Starter extras")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build()
        return 0
    with connect(read_only=True) as connection:
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
