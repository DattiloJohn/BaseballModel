"""``gold.air_weather``: the air around the park an hour before the game.

Research-list items 69 and 70, one row per game (game-level columns; no team sides). From the
nearest airport weather station (:data:`~src.weather.iem_asos.VENUE_STATIONS`,
``bronze.asos_observations``): the **latest report that is complete** (temperature, dew point and
altimeter setting) and was filed at least :attr:`AirSettings.lead_minutes` before the scheduled
start and at most :attr:`AirSettings.max_age_minutes` earlier than that cutoff.

==============================  ===================================================================
item 69                         ``air_temp_f_pre`` (air temperature, F), ``station_pressure_hpa``
                                (pressure at the *ballpark's* elevation) and ``air_density_kgm3``
                                (moist air at that temperature, pressure and humidity)
item 70                         ``dew_point_f``, ``humidity_pct`` (relative humidity) and
                                ``vapor_pressure_hpa``
==============================  ===================================================================

**Formulas.** Vapour pressure from the dew point ``Td`` (C): ``e = 6.1121 exp(17.502 Td / (240.97
+ Td))`` hPa (Buck); relative humidity = ``100 e / e_sat(T)``; station pressure from the altimeter
setting ``A`` (inHg) and the venue's elevation ``h`` (m): ``p = 33.8639 A (1 - 2.25577e-5 h)^5.25588``
hPa (standard atmosphere); air density ``rho = (p - e) 100 / (287.058 T) + e 100 / (461.495 T)``
kg/m^3 with ``T`` in kelvin.

**Leakage (README §4).** The report is filed before the cutoff, an hour before the scheduled
start, so it is known when the lineups are. The existing weather inputs read Retrosheet's reading
at first pitch; these use the earlier, always-available station reading. A venue with no station
(overseas and one-off sites) or no recent report has empty values; the roof is not considered
(``gold.game_weather.is_dome`` holds it).

CLI
---
    python -m src.features.air_weather           # build and enforce the gates
    python -m src.features.air_weather --report  # the gates only (read-only)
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
from src.features.datapoint_common import FamilySpec
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)
from src.weather.iem_asos import FIRST_YEAR as ASOS_FIRST_YEAR
from src.weather.iem_asos import VENUE_STATIONS

logger = get_logger(__name__)

TABLE: Final[str] = "gold.air_weather"
BUILDER_COMMAND: Final[str] = "python -m src.features.air_weather"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/air_weather.py",
    "src/features/datapoint_common.py",
    "src/weather/iem_asos.py",
    "src/core/sql_helpers.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "bronze.mlb_schedule_info",
    "bronze.asos_observations",
    "gold.game_weather",
)
GAME_COLUMNS: Final[tuple[str, ...]] = (
    "air_temp_f_pre", "station_pressure_hpa", "air_density_kgm3", "dew_point_f", "humidity_pct",
    "vapor_pressure_hpa",
)  # fmt: skip
INFO_COLUMNS: Final[tuple[str, ...]] = ("station", "obs_age_min")
"""Kept in the table to show which report was read; not model inputs."""
SPEC: Final[FamilySpec] = FamilySpec(
    name="air_weather",
    table=TABLE,
    builder_command=BUILDER_COMMAND,
    items={
        69: ("air_temp_f_pre", "station_pressure_hpa", "air_density_kgm3"),
        70: ("dew_point_f", "humidity_pct", "vapor_pressure_hpa"),
    },
    side_columns=(),
    game_columns=GAME_COLUMNS,
)

R_DRY: Final[float] = 287.058
R_VAPOR: Final[float] = 461.495
HPA_PER_INHG: Final[float] = 33.8639
FEET_TO_METERS: Final[float] = 0.3048


class AirSettings(BaseModel):
    """The reading window (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    lead_minutes: int = 60
    """The report must be filed at least this long before the scheduled start."""
    max_age_minutes: int = 180
    """...and no more than this long before that cutoff."""


SETTINGS: Final[AirSettings] = AirSettings()


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
def fahrenheit_to_celsius(degrees: pd.Series[float]) -> pd.Series[float]:
    """Degrees Celsius from degrees Fahrenheit."""
    celsius: pd.Series[float] = (degrees - 32.0) * 5.0 / 9.0
    return celsius


def vapor_pressure_hpa(celsius: pd.Series[float]) -> pd.Series[float]:
    """Saturation vapour pressure (hPa) at ``celsius`` (Buck 1981).

    Used with the dew point it is the actual vapour pressure.
    """
    exponent = 17.502 * celsius / (240.97 + celsius)
    pressure: pd.Series[float] = 6.1121 * exponent.apply(np.exp)
    return pressure


def station_pressure_hpa(
    altimeter_inhg: pd.Series[float], elevation_ft: pd.Series[float]
) -> pd.Series[float]:
    """Pressure at the elevation (hPa) from an altimeter setting (inHg), by the standard atmosphere."""
    meters = elevation_ft * FEET_TO_METERS
    factor = pd.Series(
        np.power(1.0 - 2.25577e-5 * meters.to_numpy(float), 5.25588), index=meters.index
    )
    pressure: pd.Series[float] = altimeter_inhg * HPA_PER_INHG * factor
    return pressure


def air_density_kgm3(
    pressure_hpa: pd.Series[float], vapor_hpa: pd.Series[float], celsius: pd.Series[float]
) -> pd.Series[float]:
    """Density (kg/m^3) of moist air: dry air and water vapour as separate ideal gases."""
    kelvin = celsius + 273.15
    density: pd.Series[float] = (pressure_hpa - vapor_hpa) * 100.0 / (R_DRY * kelvin) + (
        vapor_hpa * 100.0 / (R_VAPOR * kelvin)
    )
    return density


def derived_columns(readings: pd.DataFrame) -> pd.DataFrame:
    """The :data:`GAME_COLUMNS` from ``tmpf``, ``dwpf``, ``alti_inhg`` and ``elevation_ft``."""
    temperature = fahrenheit_to_celsius(readings["tmpf"])
    dew_point = fahrenheit_to_celsius(readings["dwpf"])
    vapor = vapor_pressure_hpa(dew_point)
    pressure = station_pressure_hpa(readings["alti_inhg"], readings["elevation_ft"])
    return pd.DataFrame(
        {
            "air_temp_f_pre": readings["tmpf"],
            "station_pressure_hpa": pressure,
            "air_density_kgm3": air_density_kgm3(pressure, vapor, temperature),
            "dew_point_f": readings["dwpf"],
            "humidity_pct": 100.0 * vapor / vapor_pressure_hpa(temperature),
            "vapor_pressure_hpa": vapor,
        },
        index=readings.index,
    )


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def games_sql() -> str:
    """One row per game: its scheduled start (Eastern wall clock), venue and elevation."""
    return """
        SELECT g.game_pk, g.game_date AS game_start, v.venue_id,
               v.venue_elevation_ft AS elevation_ft
        FROM silver.games g LEFT JOIN bronze.mlb_schedule_info v USING (game_pk)
        ORDER BY g.game_date, g.game_pk
    """


def observations_sql() -> str:
    """Complete reports only: temperature, dew point and altimeter setting all present."""
    return """
        SELECT station, valid_utc, tmpf, dwpf, alti_inhg FROM bronze.asos_observations
        WHERE tmpf IS NOT NULL AND dwpf IS NOT NULL AND alti_inhg IS NOT NULL
        ORDER BY valid_utc
    """


def cutoffs_utc(games: pd.DataFrame, settings: AirSettings = SETTINGS) -> pd.Series[pd.Timestamp]:
    """The latest instant (UTC, no zone) a report may be filed: scheduled start minus the lead."""
    eastern = pd.to_datetime(games["game_start"]).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    )
    utc = eastern.dt.tz_convert("UTC").dt.tz_localize(None)
    cutoff: pd.Series[pd.Timestamp] = utc - pd.Timedelta(minutes=settings.lead_minutes)
    return cutoff


def build_frame(
    games: pd.DataFrame, observations: pd.DataFrame, settings: AirSettings = SETTINGS
) -> pd.DataFrame:
    """The table: one row per game, ``game_pk``, :data:`GAME_COLUMNS`, :data:`INFO_COLUMNS`."""
    asked = games[["game_pk", "venue_id", "elevation_ft"]].copy()
    asked["station"] = asked["venue_id"].map(VENUE_STATIONS)
    asked["cutoff"] = cutoffs_utc(games, settings).astype("datetime64[ns]")
    known = asked[asked["station"].notna() & asked["cutoff"].notna()].sort_values("cutoff")
    reports = observations.assign(
        report_time=pd.to_datetime(observations["valid_utc"]).astype("datetime64[ns]")
    )
    reports = reports.sort_values("report_time")
    merged = pd.merge_asof(
        known,
        reports[["station", "report_time", "tmpf", "dwpf", "alti_inhg"]],
        left_on="cutoff",
        right_on="report_time",
        by="station",
        direction="backward",
        tolerance=pd.Timedelta(minutes=settings.max_age_minutes),
    )
    merged["obs_age_min"] = (merged["cutoff"] - merged["report_time"]).dt.total_seconds() / 60.0
    derived = derived_columns(merged)
    out = pd.concat([merged[["game_pk", "station", "obs_age_min"]], derived], axis=1)
    full = asked[["game_pk"]].merge(out, on="game_pk", how="left")
    return full[["game_pk", *GAME_COLUMNS, *INFO_COLUMNS]]


def load_inputs(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(games, observations)``."""
    return (
        connection.execute(games_sql()).df(),
        connection.execute(observations_sql()).df(),
    )


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_air_weather_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT f.* FROM _air_weather_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_air_weather_frame")


class AirReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    filled_share: float
    mean_air_density: float
    mean_humidity: float
    temperature_correlation: float
    mean_abs_temperature_gap_f: float
    max_obs_age_min: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> AirReport:
    """The gates' inputs, including agreement with Retrosheet's temperature at first pitch."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT a.game_pk),
               avg((a.air_density_kgm3 IS NOT NULL)::INT) FILTER (WHERE g.season >= {ASOS_FIRST_YEAR}),
               avg(a.air_density_kgm3), avg(a.humidity_pct), max(a.obs_age_min),
               corr(a.air_temp_f_pre, w.temperature_f) FILTER (WHERE NOT w.is_dome),
               avg(abs(a.air_temp_f_pre - w.temperature_f)) FILTER (WHERE NOT w.is_dome)
        FROM {TABLE} a JOIN silver.games g USING (game_pk)
        LEFT JOIN gold.game_weather w USING (game_pk)
        """
    ).fetchone()
    games = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None and games is not None
    return AirReport(
        rows=int(row[0]), games=int(games[0]), duplicate_games=int(row[0]) - int(row[1]),
        filled_share=float(row[2]), mean_air_density=float(row[3]), mean_humidity=float(row[4]),
        max_obs_age_min=float(row[5]), temperature_correlation=float(row[6]),
        mean_abs_temperature_gap_f=float(row[7]),
    )  # fmt: skip


def enforce(connection: duckdb.DuckDBPyConnection, report: AirReport, persist: bool = True) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("filled_share", report.filled_share, 0.9, 1.0),
        range_rule("mean_air_density", report.mean_air_density, 1.0, 1.25),
        range_rule("mean_humidity", report.mean_humidity, 40.0, 85.0),
        range_rule("temperature_correlation", report.temperature_correlation, 0.95, 1.0),
        range_rule("mean_abs_temperature_gap_f", report.mean_abs_temperature_gap_f, 0.0, 5.0),
        range_rule("max_obs_age_min", report.max_obs_age_min, 0.0, 180.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Air weather")
        materialize(connection, build_frame(*load_inputs(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Air weather")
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
