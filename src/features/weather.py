"""Game-time weather grouped into temperature and wind categories.

Retrosheet records the conditions at first pitch for every game: temperature, wind speed,
wind direction *relative to the field* (``tocf`` = blowing out to center, ``fromlf`` =
blowing in from left, ``ltor`` = left to right, ...) and sky, where ``dome`` marks a
dome or a closed roof. Because the direction is already field-relative, "blowing out"
and "blowing in" need no ballpark orientation.

Every game gets one temperature category and one wind category:

* **Temperature** — ``dome`` (roof closed, conditions controlled), otherwise
  ``cold`` < 55 °F ≤ ``cool`` < 70 ≤ ``mild`` < 80 ≤ ``warm`` < 90 ≤ ``hot``.
* **Wind** — ``dome``; ``unknown`` (Retrosheet's ``unknown`` direction, which MLB's own
  game record shows as a wind that "Varies" or is "Calm"; also a missing speed);
  otherwise the direction group (``out``: to left/center/right, ``in``: from
  left/center/right, ``across``: left-to-right or right-to-left) and the speed
  (``light`` < 10 mph ≤ ``strong``), e.g. ``out_strong``.

The record is taken at first pitch, so the categories are pre-game for a model that
predicts at first pitch (as this project's models do, with posted lineups). They are not
leak-free for a prediction made hours earlier, at the opening line: that needs a weather
*forecast*.

``gold.game_weather``  one row per MLB game (``silver.games``): the raw conditions and
both categories. The five games the Retrosheet crosswalk does not match keep ``NULL``
categories.

Model features (added to ``platinum.game_features`` by ``data_pipeline.add_weather``):
a 0/1 indicator per category (:data:`INDICATOR_COLUMNS`); the matchup power gap
(:data:`POWER_GAP_COLUMN`) and each indicator × it; and each indicator × the Elo home-win
log-odds. Weather affects both teams, so on its own an indicator can only move every
game's home-win odds alike; the interactions are where a home-versus-away effect can
show (heat helping the more powerful side, a high-scoring environment helping or hurting
the favourite). ``feature_sets.WEATHER_GROUP_COLUMNS`` groups them for the experiments.

CLI
---
    python -m src.features.weather          # build gold.game_weather
    python -m src.features.weather --check  # data-quality report, no writes
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Literal, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from src.core.config import get_logger
from src.core.sql_helpers import fetch_count, fetch_optional_float
from src.retrosheet.config import FIRST_SEASON as RETROSHEET_FIRST_SEASON
from src.retrosheet.config import LAST_SEASON as RETROSHEET_LAST_SEASON
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/weather.py",
    "src/retrosheet/config.py",
    "src/core/sql_helpers.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.weather"
TABLE: Final[str] = "gold.game_weather"

TemperatureCategory: TypeAlias = Literal["dome", "cold", "cool", "mild", "warm", "hot"]
WindCategory: TypeAlias = Literal[
    "dome",
    "unknown",
    "out_light",
    "out_strong",
    "in_light",
    "in_strong",
    "across_light",
    "across_strong",
]
TEMPERATURE_CATEGORIES: Final[tuple[TemperatureCategory, ...]] = (
    "dome", "cold", "cool", "mild", "warm", "hot",
)  # fmt: skip
WIND_CATEGORIES: Final[tuple[WindCategory, ...]] = (
    "dome", "unknown", "out_light", "out_strong", "in_light", "in_strong", "across_light",
    "across_strong",
)  # fmt: skip

WIND_DIRECTION_GROUPS: Final[dict[str, str]] = {
    "tolf": "out",
    "tocf": "out",
    "torf": "out",
    "fromlf": "in",
    "fromcf": "in",
    "fromrf": "in",
    "ltor": "across",
    "rtol": "across",
}
"""Retrosheet ``winddir`` codes (field-relative) and their group; anything else is ``unknown``."""


class WeatherBins(BaseModel):
    """Category boundaries: each lower edge belongs to the warmer or stronger category."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    cool_from_f: float = 55.0
    mild_from_f: float = 70.0
    warm_from_f: float = 80.0
    hot_from_f: float = 90.0
    strong_wind_from_mph: float = 10.0

    @model_validator(mode="after")
    def _increasing(self) -> WeatherBins:
        edges = (self.cool_from_f, self.mild_from_f, self.warm_from_f, self.hot_from_f)
        if list(edges) != sorted(set(edges)):
            raise ValueError(f"temperature edges must strictly increase: {edges}")
        return self


BINS: Final[WeatherBins] = WeatherBins()


# ---------------------------------------------------------------------------
# Model features (added to platinum.game_features by data_pipeline.add_weather)
# ---------------------------------------------------------------------------
def temperature_column(category: TemperatureCategory) -> str:
    """Indicator column of a temperature category, e.g. ``weather_temp_hot``."""
    return f"weather_temp_{category}"


def wind_column(category: WindCategory) -> str:
    """Indicator column of a wind category, e.g. ``weather_wind_out_strong``."""
    return f"weather_wind_{category}"


TEMPERATURE_COLUMNS: Final[tuple[str, ...]] = tuple(
    temperature_column(category) for category in TEMPERATURE_CATEGORIES
)
WIND_FEATURE_CATEGORIES: Final[tuple[WindCategory, ...]] = tuple(
    category for category in WIND_CATEGORIES if category != "dome"
)
"""Wind categories with their own indicator. ``dome`` is left out: it would duplicate
``weather_temp_dome`` exactly, so under a dome every wind indicator is 0."""
WIND_COLUMNS: Final[tuple[str, ...]] = tuple(
    wind_column(category) for category in WIND_FEATURE_CATEGORIES
)
INDICATOR_COLUMNS: Final[tuple[str, ...]] = (*TEMPERATURE_COLUMNS, *WIND_COLUMNS)
"""One 0/1 column per category; every column is 0 for a game without weather."""

BATTING_POWER_DIFF: Final[str] = "teamBarrel_rolling_avg_diff"
PITCHING_POWER_DIFF: Final[str] = "teamPitchBarrel_rolling_avg_diff"
FAVORITE_PROBABILITY: Final[str] = "elo_prob_home"
POWER_GAP_COLUMN: Final[str] = "weather_power_gap"
"""Home minus away power in this matchup: (home barrel rate − away barrel rate) −
(home pitchers' barrel rate allowed − away pitchers'), both rolling and pre-game. Heat or
wind blowing out should help the side with the larger value."""
POWER_INTERACTION_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"{column}_x_power" for column in INDICATOR_COLUMNS
)
FAVORITE_INTERACTION_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"{column}_x_elo" for column in INDICATOR_COLUMNS
)
"""Each indicator × the Elo home-win log-odds: does the favourite gain or lose ground in
this weather?"""


def weather_indicators(categories: pd.DataFrame) -> pd.DataFrame:
    """0/1 :data:`INDICATOR_COLUMNS` from ``temperature_category`` and ``wind_category``.

    A ``NULL`` category (no weather record) sets every indicator of that kind to 0, and a
    dome sets ``weather_temp_dome`` only (see :data:`WIND_FEATURE_CATEGORIES`).
    """
    indicators = pd.DataFrame(index=categories.index)
    for category, column in zip(TEMPERATURE_CATEGORIES, TEMPERATURE_COLUMNS, strict=True):
        indicators[column] = (categories["temperature_category"] == category).astype("int8")
    for wind_category, column in zip(WIND_FEATURE_CATEGORIES, WIND_COLUMNS, strict=True):
        indicators[column] = (categories["wind_category"] == wind_category).astype("int8")
    return indicators


def weather_interactions(game_features: pd.DataFrame) -> pd.DataFrame:
    """:data:`POWER_GAP_COLUMN` and the power and favourite interactions.

    Needs :data:`INDICATOR_COLUMNS`, the two rolling barrel differences and
    :data:`FAVORITE_PROBABILITY`. An interaction is ``NaN`` where its input is (early in a
    season, before a rolling window has games), and the model's median fill handles it.
    """
    power_gap = game_features[BATTING_POWER_DIFF] - game_features[PITCHING_POWER_DIFF]
    favorite = game_features[FAVORITE_PROBABILITY]
    favorite_log_odds = np.log(favorite / (1 - favorite))
    columns: dict[str, pd.Series[float]] = {POWER_GAP_COLUMN: power_gap}
    for indicator, power, elo in zip(
        INDICATOR_COLUMNS, POWER_INTERACTION_COLUMNS, FAVORITE_INTERACTION_COLUMNS, strict=True
    ):
        columns[power] = game_features[indicator] * power_gap
        columns[elo] = game_features[indicator] * favorite_log_odds
    return pd.DataFrame(columns, index=game_features.index)


def _direction_group_sql(column: str) -> str:
    """SQL ``CASE`` mapping a Retrosheet wind-direction code to its group."""
    branches = " ".join(
        f"WHEN '{code}' THEN '{group}'" for code, group in WIND_DIRECTION_GROUPS.items()
    )
    return f"CASE {column} {branches} ELSE 'unknown' END"


def game_weather_sql(bins: WeatherBins = BINS) -> str:
    """One row per ``silver.games`` game: raw conditions plus both categories."""
    return f"""
        WITH conditions AS (
            SELECT x.mlb_gamepk AS game_pk, w.retrosheet_game_id, w.temperature_f,
                   w.wind_speed_mph, w.wind_direction, w.sky,
                   w.sky = 'dome' AS is_dome,
                   {_direction_group_sql("w.wind_direction")} AS wind_group
            FROM bronze.retro_weather w
            JOIN silver.game_crosswalk x
              ON x.retrosheet_game_id = w.retrosheet_game_id AND x.mlb_gamepk IS NOT NULL
        )
        SELECT g.game_pk, g.season, g.local_date, c.retrosheet_game_id,
               c.temperature_f, c.wind_speed_mph, c.wind_direction, c.sky, c.is_dome,
               CASE
                   WHEN c.game_pk IS NULL THEN NULL
                   WHEN c.is_dome THEN 'dome'
                   WHEN c.temperature_f IS NULL THEN NULL
                   WHEN c.temperature_f < {bins.cool_from_f} THEN 'cold'
                   WHEN c.temperature_f < {bins.mild_from_f} THEN 'cool'
                   WHEN c.temperature_f < {bins.warm_from_f} THEN 'mild'
                   WHEN c.temperature_f < {bins.hot_from_f} THEN 'warm'
                   ELSE 'hot'
               END AS temperature_category,
               CASE
                   WHEN c.game_pk IS NULL THEN NULL
                   WHEN c.is_dome THEN 'dome'
                   WHEN c.wind_group = 'unknown' OR c.wind_speed_mph IS NULL THEN 'unknown'
                   ELSE c.wind_group || CASE WHEN c.wind_speed_mph < {bins.strong_wind_from_mph}
                                             THEN '_light' ELSE '_strong' END
               END AS wind_category
        FROM silver.games g
        LEFT JOIN conditions c USING (game_pk)
    """


def build_game_weather(connection: duckdb.DuckDBPyConnection, bins: WeatherBins = BINS) -> int:
    """Materialise ``gold.game_weather`` and return its row count."""
    build = TableBuild(
        table=TABLE,
        layer="gold",
        sources=SOURCES,
        depends_on=("bronze.retro_weather", "silver.game_crosswalk", "silver.games"),
        builder=BUILDER_COMMAND,
    )
    return materialize_table(
        connection,
        build,
        f"SELECT * FROM ({game_weather_sql(bins)}) ORDER BY local_date, game_pk",
    )


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class WeatherQualityReport(BaseModel):
    """Coverage and validity checks on ``gold.game_weather``."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    mlb_games: int
    missing_games: int
    duplicate_games: int
    invalid_temperature_category: int
    invalid_wind_category: int
    dome_mismatch: int
    """Exactly the dome games must be ``dome`` in both categories."""
    games_without_categories: int
    """Unmatched games plus open-air games without a temperature, in seasons Retrosheet has
    published (through ``retrosheet.config.LAST_SEASON``)."""
    games_awaiting_retrosheet: int
    """Games in later seasons, which have no weather until Retrosheet publishes them."""
    temperature_out_of_range: int
    """Recorded temperatures outside 25–115 °F."""
    wind_out_of_range: int
    """Recorded wind speeds outside 0–60 mph."""
    dome_share: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "missing_games",
    "duplicate_games",
    "invalid_temperature_category",
    "invalid_wind_category",
    "dome_mismatch",
    "temperature_out_of_range",
    "wind_out_of_range",
)
MAX_GAMES_WITHOUT_CATEGORIES: Final[int] = 25
"""Five unmatched games and two missing temperatures exist today; this allows a little slack."""


def _sql_list(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def quality_report(connection: duckdb.DuckDBPyConnection) -> WeatherQualityReport:
    """Compute :class:`WeatherQualityReport` (read-only)."""
    return WeatherQualityReport(
        rows=fetch_count(connection, f"SELECT count(*) FROM {TABLE}"),
        mlb_games=fetch_count(connection, "SELECT count(*) FROM silver.games"),
        missing_games=fetch_count(
            connection, f"SELECT count(*) FROM silver.games ANTI JOIN {TABLE} USING (game_pk)"
        ),
        duplicate_games=fetch_count(
            connection,
            f"SELECT count(*) FROM (SELECT game_pk FROM {TABLE} GROUP BY 1 HAVING count(*) > 1)",
        ),
        invalid_temperature_category=fetch_count(
            connection,
            f"SELECT count(*) FROM {TABLE} WHERE temperature_category NOT IN "
            f"({_sql_list(TEMPERATURE_CATEGORIES)})",
        ),
        invalid_wind_category=fetch_count(
            connection,
            f"SELECT count(*) FROM {TABLE} WHERE wind_category NOT IN ({_sql_list(WIND_CATEGORIES)})",
        ),
        dome_mismatch=fetch_count(
            connection,
            f"""SELECT count(*) FROM {TABLE}
                WHERE coalesce(is_dome, false) <> (temperature_category = 'dome')
                   OR coalesce(is_dome, false) <> (wind_category = 'dome')""",
        ),
        games_without_categories=fetch_count(
            connection,
            f"SELECT count(*) FROM {TABLE} "
            f"WHERE season BETWEEN {RETROSHEET_FIRST_SEASON} AND {RETROSHEET_LAST_SEASON} "
            "AND (temperature_category IS NULL OR wind_category IS NULL)",
        ),
        games_awaiting_retrosheet=fetch_count(
            connection, f"SELECT count(*) FROM {TABLE} WHERE season > {RETROSHEET_LAST_SEASON}"
        ),
        temperature_out_of_range=fetch_count(
            connection, f"SELECT count(*) FROM {TABLE} WHERE NOT temperature_f BETWEEN 25 AND 115"
        ),
        wind_out_of_range=fetch_count(
            connection, f"SELECT count(*) FROM {TABLE} WHERE NOT wind_speed_mph BETWEEN 0 AND 60"
        ),
        dome_share=fetch_optional_float(
            connection, f"SELECT avg(CAST(is_dome AS DOUBLE)) FROM {TABLE}"
        ),
    )


def build() -> None:
    """Build ``gold.game_weather`` and enforce its data-quality gates."""
    with connect() as connection:
        logger.info("Game weather categories")
        rows = build_game_weather(connection)
        logger.info("  %s  %s rows", TABLE, f"{rows:,}")
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        rules = [
            *zero_rules(report, QUALITY_ZERO_CHECKS),
            range_rule(
                "games_without_categories",
                report.games_without_categories,
                0,
                MAX_GAMES_WITHOUT_CATEGORIES,
            ),
            range_rule("dome_share", report.dome_share, 0.05, 0.30),
        ]
        enforce_quality_rules(connection, TABLE, rules)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build game-time weather categories")
    parser.add_argument("--check", action="store_true", help="data-quality report, no writes")
    arguments = parser.parse_args(argv)
    if arguments.check:
        with connect(read_only=True) as connection:
            print("dq:", quality_report(connection).model_dump())
        return 0
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
