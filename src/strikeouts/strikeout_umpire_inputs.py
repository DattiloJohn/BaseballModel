"""``gold.strikeout_umpire_inputs``: the plate umpire's strikeout and walk rates above expected.

Item 89 of the research list (``data/research/reports/100 potential datapoints 2026-10-25.md``),
one row per game, lag-1. The strikeout model reads ``umpire_k_above_exp`` and
``umpire_bb_above_exp`` as the ``umpire`` group (both starters of a game share the umpire).

**Expected.** In each game, every plate appearance's expected strikeout and walk chance is the
batter's pre-game empirical-Bayes rate (``gold.batter_game_stats.k_pct_eb`` and ``bb_pct_eb``,
lag-1), so a game's expected count accounts for the hitters the umpire happened to see; a
plate appearance without a rate takes the previous season's league rate. The definitions are the
batter table's: a plate appearance is an event with a wOBA denominator, or any strikeout,
unintentional walk or hit batter (intentional walks and bunts out are not), a strikeout includes
the strikeout double play, a walk is unintentional.

**Above expected.** Over the plate umpire's previous :attr:`UmpireSettings.umpire_games` plate
games, (strikeouts - expected strikeouts) / (plate appearances + :attr:`UmpireSettings.prior_pa`):
a rate per plate appearance shrunk toward 0 (no effect); the same for walks. Pitchers are not
controlled for: umpires are assigned by rotation, so the pitchers they see even out.

The plate umpire comes from ``gold.umpire_game`` (Retrosheet), which has no 2026 umpires until
Retrosheet publishes 2026; those games have no value.

Leakage (README §4). The window ends before the game (first-pitch order, ``game_start`` then
``game_pk``); a game finished on a later day keeps its slot and adds nothing. The game's own
counts are stored (``game_*``) to show the calculation and are never model inputs.

CLI
---
    python -m src.strikeouts.strikeout_umpire_inputs           # build and enforce the gates
    python -m src.strikeouts.strikeout_umpire_inputs --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.players.batter_rates import COUNTED_PA
from src.strikeouts.strikeout_windows import lagged_window_sums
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

TABLE: Final[str] = "gold.strikeout_umpire_inputs"
BUILDER_COMMAND: Final[str] = "python -m src.strikeouts.strikeout_umpire_inputs"
SOURCES: Final[tuple[str, ...]] = (
    "src/strikeouts/strikeout_umpire_inputs.py",
    "src/strikeouts/strikeout_windows.py",
    "src/players/batter_rates.py",  # which plays count as a plate appearance
    "src/core/functions.py",
    "src/statcast/statcast_sql.py",  # both imported by batter_rates
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.pitches",
    "silver.games",
    "gold.batter_game_stats",
    "gold.umpire_game",
    FINISHED_LATER_TABLE,
)
KEY_COLUMNS: Final[tuple[str, ...]] = ("game_pk", "season", "game_start", "umpire_id")
GAME_COLUMNS: Final[tuple[str, ...]] = (
    "game_pa", "game_k", "game_bb", "game_expected_k", "game_expected_bb", "umpire_prior_games",
)  # fmt: skip
"""The game's own counts and the umpire's earlier games: shown, never model inputs."""
METRIC_COLUMNS: Final[tuple[str, ...]] = ("umpire_k_above_exp", "umpire_bb_above_exp")
STRIKEOUT_EVENTS: Final[SqlText] = "events IN ('strikeout', 'strikeout_double_play')"
WALK_EVENT: Final[SqlText] = "events = 'walk'"


class UmpireSettings(BaseModel):
    """Window and shrinkage (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    umpire_games: int = 100
    """The umpire's previous plate games in the window (about a season and a third)."""
    prior_pa: float = 2000.0
    """Plate appearances of zero effect mixed in (about 27 games)."""
    first_season_k_rate: float = 0.21
    first_season_bb_rate: float = 0.08
    """League rates assumed before the first season (for plate appearances without a batter rate)."""


SETTINGS: Final[UmpireSettings] = UmpireSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def game_lines_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per game: plate appearances, strikeouts, walks and the batters' expected counts.

    ``counted`` is a condition on ``g.game_pk``. ``rated_pa`` are the plate appearances whose
    batter has a pre-game rate; ``rated_k`` and ``rated_bb`` sum those rates.
    """
    return f"""
        WITH plate AS (
            SELECT p.game_pk, p.batter,
                   CAST({STRIKEOUT_EVENTS} AS INTEGER) AS k,
                   CAST({WALK_EVENT} AS INTEGER) AS bb
            FROM silver.pitches p
            WHERE p.events IS NOT NULL AND {COUNTED_PA}
        )
        SELECT g.game_pk, CAST(g.season AS INTEGER) AS season, g.game_date AS game_start,
               u.umpire_id,
               count(*) AS game_pa, sum(pl.k) AS game_k, sum(pl.bb) AS game_bb,
               count(b.k_pct_eb) AS rated_pa,
               coalesce(sum(b.k_pct_eb), 0) AS rated_k,
               coalesce(sum(b.bb_pct_eb), 0) AS rated_bb,
               {counted} AS counted
        FROM plate pl
        JOIN silver.games g ON g.game_pk = pl.game_pk
        LEFT JOIN gold.umpire_game u ON u.game_pk = g.game_pk
        LEFT JOIN gold.batter_game_stats b ON b.game_pk = pl.game_pk AND b.mlbam_id = pl.batter
        GROUP BY g.game_pk, g.season, g.game_date, u.umpire_id
        ORDER BY g.game_date, g.game_pk
    """


# ---------------------------------------------------------------------------
# Rates above expected
# ---------------------------------------------------------------------------
def league_rates(lines: pd.DataFrame, settings: UmpireSettings = SETTINGS) -> pd.DataFrame:
    """``k``, ``bb``: the previous season's league rates per plate appearance, per row (2020 skipped)."""
    counted = lines[lines["counted"].fillna(True).astype(bool)]
    totals = counted.groupby("season")[["game_k", "game_bb", "game_pa"]].sum()
    seasons = sorted(int(season) for season in totals.index)
    k_rate, bb_rate = {}, {}
    for position, season in enumerate(seasons):
        if position == 0:
            k_rate[season], bb_rate[season] = (
                settings.first_season_k_rate,
                settings.first_season_bb_rate,
            )
            continue
        previous = totals.loc[seasons[position - 1]]
        k_rate[season] = float(previous["game_k"] / previous["game_pa"])
        bb_rate[season] = float(previous["game_bb"] / previous["game_pa"])
    return pd.DataFrame(
        {"k": lines["season"].map(k_rate), "bb": lines["season"].map(bb_rate)}, index=lines.index
    )


def expected_counts(lines: pd.DataFrame, settings: UmpireSettings = SETTINGS) -> pd.DataFrame:
    """Each game's expected strikeouts and walks: the batters' rates, the league's for the rest."""
    league = league_rates(lines, settings)
    unrated = lines["game_pa"] - lines["rated_pa"]
    return pd.DataFrame(
        {
            "game_expected_k": lines["rated_k"] + unrated * league["k"],
            "game_expected_bb": lines["rated_bb"] + unrated * league["bb"],
        },
        index=lines.index,
    )


def umpire_rates(lines: pd.DataFrame, settings: UmpireSettings = SETTINGS) -> pd.DataFrame:
    """Each game's umpire values from his earlier plate games (missing without an umpire)."""
    rows = lines.copy()
    rows["game_start"] = pd.to_datetime(rows["game_start"], utc=True)
    rows["counted"] = rows["counted"].fillna(True).astype(bool)
    rows = rows.sort_values(["game_start", "game_pk"]).reset_index(drop=True)
    rows = pd.concat([rows, expected_counts(rows, settings)], axis=1)
    out = rows[[*KEY_COLUMNS, "game_pa", "game_k", "game_bb", "game_expected_k",
                "game_expected_bb"]].copy()  # fmt: skip
    umpired = rows[rows["umpire_id"].notna()]
    values = pd.DataFrame(
        {
            "k_excess": umpired["game_k"] - umpired["game_expected_k"],
            "bb_excess": umpired["game_bb"] - umpired["game_expected_bb"],
            "pa": umpired["game_pa"].astype(float),
            "games": 1.0,
        },
        index=umpired.index,
    )
    values.loc[~umpired["counted"].to_numpy()] = 0.0
    window = lagged_window_sums(values, umpired["umpire_id"], settings.umpire_games)
    shrink = window["pa"].fillna(0.0) + settings.prior_pa
    out["umpire_prior_games"] = np.nan
    out["umpire_k_above_exp"] = np.nan
    out["umpire_bb_above_exp"] = np.nan
    out.loc[umpired.index, "umpire_prior_games"] = window["games"].fillna(0.0)
    out.loc[umpired.index, "umpire_k_above_exp"] = window["k_excess"].fillna(0.0) / shrink
    out.loc[umpired.index, "umpire_bb_above_exp"] = window["bb_excess"].fillna(0.0) / shrink
    return out


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def wall_clock(times: pd.Series[pd.Timestamp]) -> pd.Series[pd.Timestamp]:
    """First-pitch times as ``silver.games`` stores them: Eastern wall-clock time, no time zone.

    The windows sort on these times as if they were UTC (only the order matters); the stored
    column drops that label so it reads as the same clock time as ``silver.games.game_date``.
    """
    stamped = pd.to_datetime(times)
    naive: pd.Series[pd.Timestamp] = (
        stamped.dt.tz_localize(None) if stamped.dt.tz is not None else stamped
    )
    return naive


def load_lines(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Read the game lines on one DuckDB thread (float sums are then bit-identical every build)."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        lines: pd.DataFrame = connection.execute(
            game_lines_sql(counted_condition(connection, "g.game_pk"))
        ).df()
        return lines
    finally:
        connection.execute(f"SET threads = {threads}")


def build_frame(lines: pd.DataFrame, settings: UmpireSettings = SETTINGS) -> pd.DataFrame:
    """The table: :data:`KEY_COLUMNS`, :data:`GAME_COLUMNS` and :data:`METRIC_COLUMNS`."""
    frame = umpire_rates(lines, settings)
    frame["game_start"] = wall_clock(frame["game_start"])
    return frame[[*KEY_COLUMNS, *GAME_COLUMNS, *METRIC_COLUMNS]]


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_umpire_inputs_frame", frame)
    try:
        return materialize_table(
            connection, build, "SELECT * FROM _umpire_inputs_frame ORDER BY game_start, game_pk"
        )
    finally:
        connection.unregister("_umpire_inputs_frame")


class UmpireInputsReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    valued_share: float
    mean_k_above: float
    mean_bb_above: float
    expected_k_ratio: float
    """All strikeouts over all expected strikeouts (near 1 if the batter rates are calibrated)."""


def quality_report(connection: duckdb.DuckDBPyConnection) -> UmpireInputsReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT game_pk), avg((umpire_k_above_exp IS NOT NULL)::INT),
               avg(umpire_k_above_exp), avg(umpire_bb_above_exp),
               sum(game_k) / sum(game_expected_k)
        FROM {TABLE}
        """
    ).fetchone()
    games = connection.execute(
        "SELECT count(DISTINCT game_pk) FROM silver.pitches "
        f"WHERE events IS NOT NULL AND {COUNTED_PA}"
    ).fetchone()
    assert row is not None and games is not None
    return UmpireInputsReport(
        rows=int(row[0]),
        games=int(games[0]),
        duplicate_games=int(row[0]) - int(row[1]),
        valued_share=float(row[2]),
        mean_k_above=float(row[3]),
        mean_bb_above=float(row[4]),
        expected_k_ratio=float(row[5]),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: UmpireInputsReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("valued_share", report.valued_share, 0.85, 1.0),
        range_rule("mean_k_above", report.mean_k_above, -0.01, 0.01),
        range_rule("mean_bb_above", report.mean_bb_above, -0.01, 0.01),
        range_rule("expected_k_ratio", report.expected_k_ratio, 0.95, 1.05),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Strikeout umpire inputs")
        materialize(connection, build_frame(load_lines(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Strikeout umpire inputs")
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
