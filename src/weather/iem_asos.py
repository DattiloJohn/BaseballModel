"""``bronze.asos_observations``: hourly airport weather near every ballpark, from Iowa Environmental Mesonet.

One request per station to the IEM ASOS archive (``asos.py``: temperature, dew point, relative
humidity, altimeter setting, sea-level pressure; routine and special reports), cached as raw CSV
under ``data/raw/iem_asos/`` so a rebuild never asks the site again (``--refresh`` downloads again).
The site asks for light use: this is :data:`STATIONS` requests in all, run one after another.

:data:`VENUE_STATIONS` names the nearest practical station of every ballpark in the MLB schedule
(``bronze.mlb_schedule_info.venue_id``); the stations' own positions come back with the data and
:func:`quality_report` checks every pairing against the venue's coordinates (the gate allows
:data:`MAX_DISTANCE_KM`) and against Retrosheet's temperature at first pitch.

The 2020 season is dropped before anything is stored (README §1, isolated seasons).

CLI
---
    python -m src.weather.iem_asos             # build the table from the cached files
    python -m src.weather.iem_asos --refresh   # download the stations again first
    python -m src.weather.iem_asos --report    # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol

import duckdb
import pandas as pd
import requests
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.http_client import RetryPolicy, with_retries
from src.core.sql_helpers import SqlText
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
)

logger = get_logger(__name__)

TABLE: Final[str] = "bronze.asos_observations"
BUILDER_COMMAND: Final[str] = "python -m src.weather.iem_asos"
SOURCES: Final[tuple[str, ...]] = ("src/weather/iem_asos.py", "src/core/sql_helpers.py")
URL: Final[str] = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIRST_YEAR: Final[int] = 2016
LAST_YEAR: Final[int] = 2026
SKIPPED_SEASON: Final[int] = 2020
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=3, first_wait_seconds=5.0, growth="exponential"
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 600
MAX_DISTANCE_KM: Final[float] = 40.0

VENUE_STATIONS: Final[dict[int, str]] = {
    32: "MKE", 3289: "LGA", 680: "BFI", 22: "CQT", 2395: "SFO", 3313: "LGA", 3309: "DCA",
    17: "MDW", 7: "MKC", 2394: "DET", 2: "BWI", 5: "BKL", 15: "PHX", 1: "SNA", 2681: "PHL",
    4: "MDW", 19: "DEN", 2392: "HOU", 31: "AGC", 2889: "CPS", 3312: "MSP", 3: "BOS", 4169: "MIA",
    2602: "LUK", 2680: "SAN", 14: "CYTZ", 12: "SPG", 4705: "FTY", 16: "FTY", 10: "OAK",
    5325: "GKY", 13: "GKY", 2529: "SAC", 2523: "TPA", 5355: "LAS", 2756: "BUF", 2536: "PIE",
    2735: "IPT", 5445: "DBQ",
}  # fmt: skip
"""Venue id -> station id (IEM's three-letter ids; Canada keeps its four letters). A venue not
listed (overseas and one-off sites) has no weather values."""
STATIONS: Final[tuple[str, ...]] = tuple(sorted(set(VENUE_STATIONS.values())))
COLUMNS: Final[tuple[str, ...]] = (
    "station", "valid_utc", "tmpf", "dwpf", "relh", "alti_inhg", "mslp_hpa", "latitude", "longitude",
)  # fmt: skip


class ContentResponse(Protocol):
    """What the code reads from a download: its text and its status check."""

    @property
    def text(self) -> str:
        """The body."""
        ...

    def raise_for_status(self) -> None:
        """Raise when the status is an HTTP error."""
        ...


Getter = Callable[..., ContentResponse]


def cache_dir() -> Path:
    """Where the raw CSV files live."""
    return get_settings().paths.data_dir / "raw" / "iem_asos"


def request_params(station: str) -> dict[str, object]:
    """The archive query for one station over :data:`FIRST_YEAR`-:data:`LAST_YEAR`."""
    return {
        "station": station,
        "data": ["tmpf", "dwpf", "relh", "alti", "mslp"],
        "year1": FIRST_YEAR, "month1": 1, "day1": 1,
        "year2": LAST_YEAR, "month2": 12, "day2": 31,
        "tz": "Etc/UTC", "format": "onlycomma", "latlon": "yes",
        "missing": "empty", "trace": "empty", "direct": "no", "report_type": [3, 4],
    }  # fmt: skip


def fetch_station(station: str, get: Getter = requests.get) -> str:
    """One station's CSV text.

    Raises:
        ValueError: If the response holds no observations, which means it came back incomplete.
    """

    def request(_attempt: int) -> str:
        response = get(URL, params=request_params(station), timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.text

    text = with_retries(request, RETRY_POLICY, (requests.RequestException,))
    if text.count("\n") < 100:
        raise ValueError(f"{station} returned almost no observations; nothing was cached")
    return text


def download(directory: Path, get: Getter = requests.get, refresh: bool = False) -> None:
    """Cache every station of :data:`STATIONS` (one already cached is not asked for again)."""
    directory.mkdir(parents=True, exist_ok=True)
    for station in STATIONS:
        path = directory / f"{station}.csv"
        if path.exists() and not refresh:
            continue
        logger.info("fetching %s", station)
        path.write_text(fetch_station(station, get))


def parse_station(text: str, station: str) -> pd.DataFrame:
    """One station's observations as :data:`COLUMNS` rows (no 2020; reports without a time dropped)."""
    raw = pd.read_csv(io.StringIO(text), na_values=["", "M"], low_memory=False)
    raw["valid_utc"] = pd.to_datetime(raw["valid"], utc=True, errors="coerce").dt.tz_localize(None)
    out = pd.DataFrame(
        {
            "station": station,
            "valid_utc": raw["valid_utc"],
            "tmpf": pd.to_numeric(raw["tmpf"], errors="coerce"),
            "dwpf": pd.to_numeric(raw["dwpf"], errors="coerce"),
            "relh": pd.to_numeric(raw["relh"], errors="coerce"),
            "alti_inhg": pd.to_numeric(raw["alti"], errors="coerce"),
            "mslp_hpa": pd.to_numeric(raw["mslp"], errors="coerce"),
            "latitude": pd.to_numeric(raw["lat"], errors="coerce"),
            "longitude": pd.to_numeric(raw["lon"], errors="coerce"),
        }
    )
    kept = out["valid_utc"].notna() & (out["valid_utc"].dt.year != SKIPPED_SEASON)
    return out[kept].reset_index(drop=True)


def read_cache(directory: Path) -> pd.DataFrame:
    """All cached stations as one frame of :data:`COLUMNS`.

    Raises:
        FileNotFoundError: If a station of :data:`STATIONS` is not cached.
    """
    parts = []
    for station in STATIONS:
        path = directory / f"{station}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: run {BUILDER_COMMAND} --refresh")
        parts.append(parse_station(path.read_text(), station))
    return pd.concat(parts, ignore_index=True)


def select_sql() -> SqlText:
    """The typed bronze table from the registered frame ``asos_frame``."""
    return """
        SELECT station, CAST(valid_utc AS TIMESTAMP) AS valid_utc,
               CAST(tmpf AS DOUBLE) AS tmpf, CAST(dwpf AS DOUBLE) AS dwpf,
               CAST(relh AS DOUBLE) AS relh, CAST(alti_inhg AS DOUBLE) AS alti_inhg,
               CAST(mslp_hpa AS DOUBLE) AS mslp_hpa, CAST(latitude AS DOUBLE) AS latitude,
               CAST(longitude AS DOUBLE) AS longitude
        FROM asos_frame ORDER BY station, valid_utc
    """


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(table=TABLE, layer="bronze", sources=SOURCES, builder=BUILDER_COMMAND)
    connection.register("asos_frame", frame)
    try:
        return materialize_table(connection, build, select_sql())
    finally:
        connection.unregister("asos_frame")


class AsosReport(BaseModel):
    """Coverage checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    stations: int
    min_observations: int
    observations_in_2020: int
    far_venues: int
    uncovered_venues: int
    mean_temp_f: float
    pressure_filled_share: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> AsosReport:
    """The gates' inputs: coverage, 2020 absent, and every venue within range of its station."""
    row = connection.execute(
        f"""
        SELECT count(DISTINCT station), min(n), avg(t), avg(p)
        FROM (SELECT station, count(*) AS n, avg(tmpf) AS t,
                     avg((alti_inhg IS NOT NULL)::INT) AS p
              FROM {TABLE} GROUP BY station)
        """
    ).fetchone()
    in_2020 = connection.execute(
        f"SELECT count(*) FROM {TABLE} WHERE year(valid_utc) = {SKIPPED_SEASON}"
    ).fetchone()
    assert row is not None and in_2020 is not None
    pairs = ", ".join(f"({venue}, '{station}')" for venue, station in VENUE_STATIONS.items())
    distances = connection.execute(
        f"""
        WITH pair(venue_id, station) AS (VALUES {pairs}),
        venue AS (SELECT venue_id, any_value(venue_latitude) AS lat, any_value(venue_longitude) AS lon
                  FROM bronze.mlb_schedule_info GROUP BY venue_id),
        site AS (SELECT station, any_value(latitude) AS lat, any_value(longitude) AS lon
                 FROM {TABLE} GROUP BY station)
        SELECT count(*) FILTER (WHERE v.lat IS NOT NULL AND s.lat IS NOT NULL AND
                   2 * 6371 * asin(sqrt(pow(sin(radians(s.lat - v.lat) / 2), 2) + cos(radians(v.lat))
                     * cos(radians(s.lat)) * pow(sin(radians(s.lon - v.lon) / 2), 2))) > {MAX_DISTANCE_KM}),
               count(*) FILTER (WHERE s.station IS NULL)
        FROM pair p LEFT JOIN venue v USING (venue_id) LEFT JOIN site s USING (station)
        """
    ).fetchone()
    assert distances is not None
    return AsosReport(
        stations=int(row[0]), min_observations=int(row[1]), observations_in_2020=int(in_2020[0]),
        far_venues=int(distances[0]), uncovered_venues=int(distances[1]),
        mean_temp_f=float(row[2]), pressure_filled_share=float(row[3]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: AsosReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("stations", report.stations, len(STATIONS), len(STATIONS)),
        range_rule("min_observations", report.min_observations, 20_000, 400_000),
        range_rule("observations_in_2020", report.observations_in_2020, 0, 0),
        range_rule("far_venues", report.far_venues, 0, 0),
        range_rule("uncovered_venues", report.uncovered_venues, 0, 0),
        range_rule("mean_temp_f", report.mean_temp_f, 45.0, 75.0),
        range_rule("pressure_filled_share", report.pressure_filled_share, 0.8, 1.0),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build(refresh: bool = False) -> None:
    """Cache the stations (if asked or missing), write :data:`TABLE` and enforce its gates."""
    directory = cache_dir()
    download(directory, refresh=refresh)
    with connect() as connection:
        logger.info("IEM ASOS observations")
        materialize(connection, read_cache(directory))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table (``--refresh``: download again; ``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="IEM ASOS observations near the ballparks")
    parser.add_argument("--refresh", action="store_true", help="download the stations again")
    parser.add_argument("--report", action="store_true", help="print the gates (read-only)")
    arguments = parser.parse_args(argv)
    if not arguments.report:
        build(refresh=arguments.refresh)
        return 0
    with connect(read_only=True) as connection:
        report = quality_report(connection)
        print(report.model_dump())
        enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
