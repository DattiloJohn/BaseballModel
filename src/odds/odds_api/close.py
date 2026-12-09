"""Closing lines from The Odds API, matched to MLB games, in the current odds tables.

A closing line is the last price a book showed before the game started. The start is MLB's
actual first pitch (``gameInfo.firstPitch`` on the Stats API schedule), not the listed start:
the feed's listed start moves, and a delayed game keeps trading until it begins.

Rule, per game and market (moneyline ``h2h``, run line ``spreads``, ``totals``):

1. Cutoff. The game's first pitch. If MLB's value is missing, or more than
   :data:`FIRST_PITCH_EARLY_MINUTES` before the scheduled time (one game has a first pitch three
   hours early), the scheduled time is used and ``first_pitch_suspect`` is set.
2. Candidates. Every price row of the game's events taken strictly before the cutoff. One
   snapshot can come back from several requests and can list an event twice, so rows are reduced
   to one per (event, snapshot, book, outcome).
3. Event. The primary event with the latest snapshot. If that is more than
   :data:`MAX_CLOSE_LEAD_MINUTES` before the cutoff, any other event of the game with a later
   snapshot is used (one postseason game has its prices under a secondary event).
4. Book close. A book's latest row, if it is a valid price. Books switch to their live product
   around the scheduled time, sometimes a few minutes before it (Bet Rivers then shows a +-1.0
   run line), so when the latest row is not valid the
   book's last valid row within the lead limit is used and flagged ``fallback``.
5. Usable. Valid, taken at the game's close snapshot, within the lead limit, and not an outlier
   against the other books. Only usable rows enter the consensus, so it is priced at one moment.

Home and away are assigned by team identity, not by the feed's own home/away label.

Validity follows ``src.odds.odds_join``, with two changes that timestamps make possible. A total has no
upper bound: 14 to 16.5 are real totals at altitude, and the old cap existed to catch in-game
lines. A run line must be a half-run, because whole-number lines are a different product.

The consensus is the median across usable books for the moneyline. For run lines and totals it is
taken at the line most books quote; a tie goes to the line priced closest to even, then the lower.
Two lines equally far from even to within :data:`BALANCE_TOLERANCE` count as equally far.

Tables written:

    bronze.mlb_first_pitch           scheduled time and first pitch of every scheduled instance
    silver.odds_api_close_h2h        one row per (game, book): closing moneyline
    silver.odds_api_close_spreads    one row per (game, book): closing run line
    silver.odds_api_close_totals     one row per (game, book): closing total
    gold.odds_api_close_by_game      one row per game: the consensus of all three markets
    platinum.game_odds               every MLB game with its closing moneyline consensus
    platinum.game_spread_total       every MLB game with its closing run line and total

The two platinum tables used to be built from the SBR feed by ``src.odds.odds_join``. They keep their
old columns and types, with every opening-line column empty: this source has no opening line.
Before the first replacement the eight SBR odds tables are copied unchanged into the ``archive``
schema (see :func:`archive_sbr_odds`).

    python -m src.odds.odds_api.close              fetch first-pitch times, then build
    python -m src.odds.odds_api.close --no-fetch   build from the first-pitch times already in bronze
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
import requests

from src.core.config import get_logger, get_settings
from src.core.duckdb_queries import qualified_table_exists, query_row
from src.core.functions import american_to_decimal, american_to_probability
from src.core.http_client import JsonGetter
from src.core.sql_helpers import fetch_count
from src.core.teams import fullname_to_retro
from src.mlb.mlb_api import SCHEDULE_URL
from src.odds.odds_api.match import (
    ALL_STAR_NAMES,
    PARK_TIME_ZONE,
    PLAYED_STATUSES,
    REQUEST_TIMEOUT_SECONDS,
    ROLE_PRIMARY,
    SCHEDULE_GAME_TYPES,
    SCHEDULE_LAST_YEAR,
)
from src.odds.odds_join import (
    MATCH_UNMATCHED,
    MAX_RUN_LINE,
    MIN_AMERICAN_ODDS,
    MIN_RUN_LINE,
    MIRROR_TOLERANCE,
    VALID_OVERROUND,
    load_mlb_games,
)
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    QualityRule,
    TableBuild,
    enforce_quality_rules,
    materialize_table,
)

logger = get_logger(__name__, timestamped=True)

MAX_CLOSE_LEAD_MINUTES: Final[float] = 30.0
"""Longest gap between a snapshot and the cutoff for the snapshot to count as a close.

The pull samples every 15 minutes, so a real close is at most about 15 minutes early. Games the
pull did not cover (the All-Star game, late postseason) have a last snapshot a day or more early.
"""

FIRST_PITCH_EARLY_MINUTES: Final[float] = 5.0
FIRST_PITCH_YEARS: Final[tuple[int, ...]] = tuple(
    year for year in range(2000, SCHEDULE_LAST_YEAR + 1) if year != 2020
)
"""Years ``bronze.mlb_first_pitch`` covers: every modelled season, because
``silver.finished_later`` reads it. Odds exist from 2024. 2020 is isolated."""
"""A first pitch this much before the scheduled time is not believed; the scheduled time is used."""

MONEYLINE_OUTLIER: Final[float] = 0.05
"""A book's no-vig home probability this far from the other books' median is not a real price."""

TOTAL_OUTLIER_RUNS: Final[float] = 2.0
"""A book's total this far from the other books' median total is not a real line."""

MIN_TOTAL: Final[float] = 5.0
"""Smallest total accepted. There is no largest: see the module docstring."""

OVERROUND_TOLERANCE: Final[float] = 1e-9
"""Float slack on the overround bounds, so a pair summing to exactly 1.00 is inside them."""

BALANCE_TOLERANCE: Final[float] = 1e-9
"""Two tied lines whose prices are this close to equally far from even are equally far.

Medians such as 41/77 and 36/77 are the same distance from 0.5, but not as floats; without the
slack, rounding noise would choose between them instead of the lower line."""

MATCH_SCHEDULE: Final[str] = "schedule"
"""``odds_match_conf`` of a game whose close came from an event matched to the MLB schedule."""

CLOSE_SOURCE: Final[str] = "odds_api"

SOURCES: Final[tuple[str, ...]] = (
    "src/odds/odds_api/close.py",
    "src/odds/odds_api/match.py",
    "src/odds/odds_join.py",
    "src/core/functions.py",
    "src/core/teams.py",
    "src/core/sql_helpers.py",
    "src/mlb/mlb_api.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.odds.odds_api.close --no-fetch"
SBR_BUILDER: Final[str] = "python -m src.odds.odds_join"

FIRST_PITCH_TABLE: Final[str] = "bronze.mlb_first_pitch"
EVENT_GAMES_TABLE: Final[str] = "silver.odds_api_event_games"
GOLD_TABLE: Final[str] = "gold.odds_api_close_by_game"
GAME_ODDS_TABLE: Final[str] = "platinum.game_odds"
GAME_SPREAD_TOTAL_TABLE: Final[str] = "platinum.game_spread_total"

PLAYED_SQL: Final[str] = ", ".join(f"'{status}'" for status in sorted(PLAYED_STATUSES))
"""The played statuses as a SQL list."""

ROW_KEYS: Final[list[str]] = ["game_pk", "event_id", "snapshot_ts", "bookmaker_key"]
"""One book row: a book's two-sided price for an event in one snapshot."""
BOOK_KEYS: Final[list[str]] = ["game_pk", "bookmaker_key"]


class ArchiveError(RuntimeError):
    """The SBR odds tables could not be archived safely, so nothing was replaced."""


@dataclass(frozen=True)
class Market:
    """How one market is read from the price tables and named in the close tables."""

    key: str
    prices_table: str
    market_filter: str
    """SQL condition selecting this market's rows of ``prices_table``."""
    sides: tuple[str, str]
    """The two outcomes, first then second: home and away, or over and under."""
    line: str | None
    """Column holding the line: the home run line, the total, or None for the moneyline."""
    prob: str
    """Column holding the first side's no-vig probability."""
    close_table: str

    @property
    def price_columns(self) -> tuple[str, str]:
        """The two price columns, such as ``home_price`` and ``away_price``."""
        return (f"{self.sides[0]}_price", f"{self.sides[1]}_price")

    @property
    def decimal_columns(self) -> tuple[str, str]:
        """The two decimal-odds columns, such as ``home_dec`` and ``away_dec``."""
        return (f"{self.sides[0]}_dec", f"{self.sides[1]}_dec")


MONEYLINE: Final[Market] = Market(
    key="h2h",
    prices_table="silver.odds_api_h2h_prices",
    market_filter="TRUE",
    sides=("home", "away"),
    line=None,
    prob="home_prob_novig",
    close_table="silver.odds_api_close_h2h",
)
SPREADS: Final[Market] = Market(
    key="spreads",
    prices_table="silver.odds_api_spread_total_prices",
    market_filter="p.market_key = 'spreads'",
    sides=("home", "away"),
    line="home_spread",
    prob="home_cover_prob_novig",
    close_table="silver.odds_api_close_spreads",
)
TOTALS: Final[Market] = Market(
    key="totals",
    prices_table="silver.odds_api_spread_total_prices",
    market_filter="p.market_key = 'totals'",
    sides=("over", "under"),
    line="total",
    prob="over_prob_novig",
    close_table="silver.odds_api_close_totals",
)
MARKETS: Final[tuple[Market, ...]] = (MONEYLINE, SPREADS, TOTALS)

FIRST_PITCH_BUILD: Final[TableBuild] = TableBuild(
    table=FIRST_PITCH_TABLE,
    layer="bronze",
    sources=SOURCES,
    builder="python -m src.odds.odds_api.close",
)
GOLD_BUILD: Final[TableBuild] = TableBuild(
    table=GOLD_TABLE,
    layer="gold",
    sources=SOURCES,
    depends_on=tuple(market.close_table for market in MARKETS),
    builder=BUILDER_COMMAND,
)
GAME_ODDS_BUILD: Final[TableBuild] = TableBuild(
    table=GAME_ODDS_TABLE,
    layer="platinum",
    sources=SOURCES,
    depends_on=(GOLD_TABLE, "silver.games"),
    builder=BUILDER_COMMAND,
)
GAME_SPREAD_TOTAL_BUILD: Final[TableBuild] = TableBuild(
    table=GAME_SPREAD_TOTAL_TABLE,
    layer="platinum",
    sources=SOURCES,
    depends_on=(GOLD_TABLE, "silver.games"),
    builder=BUILDER_COMMAND,
)


def close_build(market: Market) -> TableBuild:
    """The build record of one market's per-book close table."""
    return TableBuild(
        table=market.close_table,
        layer="silver",
        sources=SOURCES,
        depends_on=(market.prices_table, EVENT_GAMES_TABLE, FIRST_PITCH_TABLE),
        builder=BUILDER_COMMAND,
    )


# ---------------------------------------------------------------------------
# First pitch
# ---------------------------------------------------------------------------
def parse_first_pitch(payload: dict[str, Any]) -> list[dict[str, object]]:
    """The scheduled instances in one hydrated schedule response, with their first pitch.

    The park-local date is derived as ``src.odds.odds_api.match.parse_schedule`` derives it, so an
    instance here is the same instance the matcher used.
    """
    rows: list[dict[str, object]] = []
    for day in payload.get("dates", []):
        for game in day.get("games", []):
            if game.get("gameType") not in SCHEDULE_GAME_TYPES:
                continue
            scheduled = pd.Timestamp(game["gameDate"])
            info = game.get("gameInfo") or {}
            first_pitch = info.get("firstPitch")
            rows.append(
                {
                    "game_pk": int(game["gamePk"]),
                    "local_date": scheduled.tz_convert(PARK_TIME_ZONE).date(),
                    "scheduled_ts": scheduled,
                    "first_pitch_ts": pd.Timestamp(first_pitch) if first_pitch else pd.NaT,
                    "delay_minutes": info.get("delayDurationMinutes"),
                    "status": game["status"]["detailedState"],
                    "game_type": game["gameType"],
                    "home_team": game["teams"]["home"]["team"]["name"],
                    "away_team": game["teams"]["away"]["team"]["name"],
                }
            )
    return rows


def fetch_first_pitch(get: JsonGetter = requests.get) -> pd.DataFrame:
    """Scheduled time and first pitch of every game the project covers, one request per year.

    Raises:
        ValueError: If a year comes back with no games, which means the response was incomplete.
    """
    rows: list[dict[str, object]] = []
    for year in FIRST_PITCH_YEARS:
        response = get(
            SCHEDULE_URL,
            params={
                "sportId": 1,
                "startDate": f"{year}-01-01",
                "endDate": f"{year}-12-31",
                "hydrate": "gameInfo",
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        year_rows = parse_first_pitch(response.json())
        if not year_rows:
            raise ValueError(f"the MLB schedule returned no games for {year}; nothing was written")
        rows.extend(year_rows)
    frame = pd.DataFrame(rows).drop_duplicates()  # MLB lists the 2014 Sydney opener twice
    for column in ("scheduled_ts", "first_pitch_ts"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["delay_minutes"] = frame["delay_minutes"].astype("Int64")
    logger.info("first pitch: %d scheduled instances", len(frame))
    return frame


def write_first_pitch(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> None:
    """Store the first-pitch reference in bronze.

    Raises:
        ValueError: If ``frame`` has fewer played games than the stored table. A played game
            stays played, so fewer means the fetch came back incomplete.
    """
    played = int(frame["status"].isin(PLAYED_STATUSES).sum())
    if qualified_table_exists(connection, FIRST_PITCH_TABLE):
        stored = fetch_count(
            connection,
            f"SELECT count(*) FROM (SELECT DISTINCT * FROM {FIRST_PITCH_TABLE} "
            f"WHERE status IN ({PLAYED_SQL}))",
        )
        if played < stored:
            raise ValueError(
                f"the new schedule has {played} played games but {FIRST_PITCH_TABLE} has {stored}; "
                "it was not replaced"
            )
    connection.register("first_pitch_frame", frame)
    try:
        materialize_table(
            connection,
            FIRST_PITCH_BUILD,
            """SELECT CAST(game_pk AS BIGINT) AS game_pk, CAST(local_date AS DATE) AS local_date,
                      CAST(scheduled_ts AS TIMESTAMPTZ) AS scheduled_ts,
                      CAST(first_pitch_ts AS TIMESTAMPTZ) AS first_pitch_ts,
                      CAST(delay_minutes AS INTEGER) AS delay_minutes,
                      status, game_type, home_team, away_team
               FROM first_pitch_frame""",
        )
    finally:
        connection.unregister("first_pitch_frame")


def team_key(name: object) -> str | None:
    """The franchise code of a team name, or the name the schedule uses for an All-Star side."""
    code = fullname_to_retro(name)
    if code is not None:
        return code
    if not isinstance(name, str):
        return None
    return ALL_STAR_NAMES.get(name, name)


def _utc(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """``frame`` with the named timestamp columns in UTC; DuckDB returns them in the local zone."""
    for column in columns:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def game_cutoffs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per played game: its cutoff, and the MLB home and away teams.

    A game listed on two dates (a suspended game finished later) carries its original first
    pitch on both, so the earliest scheduled time and first pitch are the game's own.
    """
    cutoffs = connection.execute(f"""
        SELECT game_pk,
               min(scheduled_ts) AS scheduled_ts,
               min(first_pitch_ts) AS first_pitch_ts,
               arg_min(home_team, scheduled_ts) AS home_team,
               arg_min(away_team, scheduled_ts) AS away_team,
               arg_min(game_type, scheduled_ts) AS game_type
        FROM {FIRST_PITCH_TABLE}
        WHERE status IN ({PLAYED_SQL})
        GROUP BY game_pk
        ORDER BY game_pk
    """).df()
    cutoffs = _utc(cutoffs, ["scheduled_ts", "first_pitch_ts"])
    early = cutoffs["first_pitch_ts"] < cutoffs["scheduled_ts"] - pd.Timedelta(
        minutes=FIRST_PITCH_EARLY_MINUTES
    )
    cutoffs["first_pitch_suspect"] = cutoffs["first_pitch_ts"].isna() | early
    cutoffs["cutoff_ts"] = cutoffs["first_pitch_ts"].where(
        ~cutoffs["first_pitch_suspect"], cutoffs["scheduled_ts"]
    )
    cutoffs["home_key"] = cutoffs["home_team"].map(team_key)
    cutoffs["away_key"] = cutoffs["away_team"].map(team_key)
    return cutoffs


# ---------------------------------------------------------------------------
# Candidate rows: one book row per (event, snapshot, book)
# ---------------------------------------------------------------------------
def candidate_outcomes(
    connection: duckdb.DuckDBPyConnection, market: Market, cutoffs: pd.DataFrame
) -> pd.DataFrame:
    """Outcome rows taken before each game's cutoff, one per (event, snapshot, book, outcome).

    Only the rows a close can come from are returned: each book's latest row, and every row
    within the lead limit (where a fallback is looked for).
    """
    point = "CAST(NULL AS DOUBLE)" if market.line is None else "p.point"
    connection.register("close_cutoffs", cutoffs[["game_pk", "cutoff_ts"]])
    try:
        rows = connection.execute(f"""
            WITH events AS (
                SELECT event_id, game_pk, role FROM {EVENT_GAMES_TABLE} WHERE game_pk IS NOT NULL
            ), candidates AS (
                SELECT p.event_id, e.game_pk, e.role, p.snapshot_ts, p.requested_ts, p.copy_no,
                       p.commence_ts, p.bookmaker_key, p.market_last_update, p.outcome_name,
                       p.outcome_side, p.price, {point} AS point, c.cutoff_ts
                FROM {market.prices_table} p
                JOIN events e USING (event_id)
                JOIN close_cutoffs c ON c.game_pk = e.game_pk
                WHERE p.snapshot_ts < c.cutoff_ts AND {market.market_filter}
            ), last_by_book AS (
                SELECT event_id, bookmaker_key, max(snapshot_ts) AS last_ts
                FROM candidates GROUP BY event_id, bookmaker_key
            ), kept AS (
                SELECT k.* FROM candidates k
                JOIN last_by_book b USING (event_id, bookmaker_key)
                WHERE k.snapshot_ts = b.last_ts
                   OR k.snapshot_ts >= k.cutoff_ts - INTERVAL {int(MAX_CLOSE_LEAD_MINUTES)} MINUTE
            )
            SELECT * FROM kept
            QUALIFY row_number() OVER (
                PARTITION BY event_id, snapshot_ts, bookmaker_key, outcome_name
                ORDER BY market_last_update DESC NULLS LAST, copy_no, requested_ts
            ) = 1
        """).df()
    finally:
        connection.unregister("close_cutoffs")
    rows["game_pk"] = rows["game_pk"].astype("int64")
    return _utc(
        rows, ["snapshot_ts", "requested_ts", "commence_ts", "market_last_update", "cutoff_ts"]
    )


def pair_outcomes(
    outcomes: pd.DataFrame, cutoffs: pd.DataFrame, market: Market
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One book row per (event, snapshot, book) holding both sides; and the pairing problems.

    Moneyline and run-line outcomes are assigned to home and away by comparing the outcome's
    team with the MLB home team, so a feed that lists the teams the other way round still comes
    out right. The problems are counted separately, so one cannot hide another: outcomes that
    are neither side, book rows with only one side, and book rows listed more than once. Each
    must be zero for the build to go on.
    """
    outcomes = outcomes.copy()
    if market.sides == ("over", "under"):
        outcomes["side"] = outcomes["outcome_side"]
    else:
        outcomes = outcomes.merge(cutoffs[["game_pk", "home_key", "away_key"]], on="game_pk")
        team = outcomes["outcome_name"].map(team_key)
        side = pd.Series(None, index=outcomes.index, dtype=object)
        # the home match is assigned last so it wins if a team were both (as np.select did)
        side[team == outcomes["away_key"]] = "away"
        side[team == outcomes["home_key"]] = "home"
        outcomes["side"] = side.to_numpy()
    first, second = market.sides
    carried = ["role", "requested_ts", "commence_ts", "cutoff_ts", "market_last_update"]
    left = outcomes.loc[outcomes["side"] == first, [*ROW_KEYS, *carried, "price", "point"]]
    right = outcomes.loc[
        outcomes["side"] == second, [*ROW_KEYS, "market_last_update", "price", "point"]
    ]
    paired = left.merge(right, on=ROW_KEYS, suffixes=("", "_second"))
    paired["market_last_update"] = paired[["market_last_update", "market_last_update_second"]].max(
        axis=1
    )
    paired = paired.rename(
        columns={
            "price": market.price_columns[0],
            "price_second": market.price_columns[1],
            "point": "first_point",
            "point_second": "second_point",
        }
    ).drop(columns="market_last_update_second")
    keys = left[ROW_KEYS].merge(right[ROW_KEYS], on=ROW_KEYS, how="outer", indicator=True)
    problems = {
        "outcomes_on_neither_side": int((~outcomes["side"].isin([first, second])).sum()),
        "book_rows_missing_a_side": int((keys["_merge"] != "both").sum()),
        "duplicate_book_rows": int(
            left.duplicated(ROW_KEYS).sum() + right.duplicated(ROW_KEYS).sum()
        ),
    }
    return paired, problems


def _implied(prices: pd.Series[float]) -> pd.Series[float]:
    return prices.map(american_to_probability).astype(float)


def add_prices_and_validity(book_rows: pd.DataFrame, market: Market) -> pd.DataFrame:
    """Add the derived price columns, the line columns and ``invalid`` to the book rows."""
    rows = book_rows.copy()
    first_price, second_price = (rows[column].astype(float) for column in market.price_columns)
    first_prob, second_prob = _implied(first_price), _implied(second_price)
    rows["overround"] = first_prob + second_prob
    if market.key == MONEYLINE.key:
        rows["home_prob"] = first_prob
    rows[market.prob] = first_prob / (first_prob + second_prob)
    for column, price in zip(market.decimal_columns, (first_price, second_price), strict=True):
        rows[column] = price.map(american_to_decimal).astype(float)
    low, high = VALID_OVERROUND
    invalid = (
        (first_price.abs() < MIN_AMERICAN_ODDS)
        | (second_price.abs() < MIN_AMERICAN_ODDS)
        | (rows["overround"] < low - OVERROUND_TOLERANCE)
        | (rows["overround"] > high + OVERROUND_TOLERANCE)
        | first_prob.isna()
        | second_prob.isna()
    )
    if market.key == SPREADS.key:
        rows["home_spread"] = rows["first_point"]
        size = rows["home_spread"].abs()
        mirrored = (rows["first_point"] + rows["second_point"]).abs() < MIRROR_TOLERANCE
        half_run = (size % 1) == 0.5
        invalid |= ~(mirrored & size.between(MIN_RUN_LINE, MAX_RUN_LINE) & half_run)
    if market.key == TOTALS.key:
        rows["total"] = rows["first_point"]
        rows["line_disagrees"] = rows["first_point"] != rows["second_point"]
        invalid |= rows["line_disagrees"] | ~(rows["total"] >= MIN_TOTAL)
    rows["invalid"] = invalid
    return rows.drop(columns=["first_point", "second_point"])


# ---------------------------------------------------------------------------
# Closing rule
# ---------------------------------------------------------------------------
def choose_events(book_rows: pd.DataFrame) -> pd.DataFrame:
    """The event that supplies each game's close: game_pk, event_id, role, game_close_ts.

    The primary event with the latest snapshot wins when that snapshot is within the lead limit.
    Otherwise the game's event with the latest snapshot wins, whatever its role.
    """
    events = book_rows.groupby(
        ["game_pk", "event_id", "role", "cutoff_ts"], as_index=False, dropna=False
    ).agg(game_close_ts=("snapshot_ts", "max"))
    events["lead"] = (events["cutoff_ts"] - events["game_close_ts"]).dt.total_seconds() / 60
    events["is_primary"] = events["role"] == ROLE_PRIMARY
    primaries = (
        events[events["is_primary"]]
        .sort_values(["game_pk", "game_close_ts", "event_id"], ascending=[True, False, True])
        .drop_duplicates("game_pk")
    )
    in_time = primaries[primaries["lead"] <= MAX_CLOSE_LEAD_MINUTES]
    others = (
        events[~events["game_pk"].isin(in_time["game_pk"])]
        .sort_values(
            ["game_pk", "game_close_ts", "is_primary", "event_id"],
            ascending=[True, False, False, True],
        )
        .drop_duplicates("game_pk")
    )
    chosen = pd.concat([in_time, others], ignore_index=True)
    return chosen[["game_pk", "event_id", "role", "game_close_ts"]].sort_values("game_pk")


def book_closes(book_rows: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """Each book's close within the chosen event: its latest row, or a valid fallback.

    The fallback is the book's last valid row within the lead limit, used when its latest row is
    not a valid price.
    """
    rows = book_rows.merge(
        chosen[["game_pk", "event_id", "game_close_ts"]], on=["game_pk", "event_id"]
    )
    rows["lead_minutes"] = (rows["cutoff_ts"] - rows["snapshot_ts"]).dt.total_seconds() / 60
    rows = rows.sort_values([*BOOK_KEYS, "snapshot_ts"], ascending=[True, True, False])
    latest = rows.drop_duplicates(BOOK_KEYS)
    recent_valid = rows[~rows["invalid"] & (rows["lead_minutes"] <= MAX_CLOSE_LEAD_MINUTES)]
    fallback = recent_valid.drop_duplicates(BOOK_KEYS).merge(
        latest.loc[latest["invalid"], BOOK_KEYS], on=BOOK_KEYS
    )
    replaced = latest.merge(fallback[BOOK_KEYS], on=BOOK_KEYS, how="left", indicator=True)
    kept = replaced[replaced["_merge"] == "left_only"].drop(columns="_merge")
    closes = pd.concat(
        [kept.assign(fallback=False), fallback.assign(fallback=True)], ignore_index=True
    )
    closes = closes.rename(columns={"snapshot_ts": "close_ts", "role": "event_role"})
    closes["at_game_close"] = closes["close_ts"] == closes["game_close_ts"]
    return closes.sort_values(BOOK_KEYS).reset_index(drop=True)


def _gap_from_others(values: pd.Series[float]) -> pd.Series[float]:
    """Each value's distance from the median of the group's other values; NaN when alone."""
    group_values = values.to_numpy(dtype=float)
    if len(group_values) < 2:
        return pd.Series(np.nan, index=values.index, dtype=float)
    gaps = [
        abs(value - float(np.median(np.delete(group_values, position))))
        for position, value in enumerate(group_values)
    ]
    return pd.Series(gaps, index=values.index, dtype=float)


def flag_usable(closes: pd.DataFrame, cutoffs: pd.DataFrame, market: Market) -> pd.DataFrame:
    """Add ``after_scheduled``, ``outlier`` and ``usable`` to the per-book closes."""
    closes = closes.merge(cutoffs[["game_pk", "scheduled_ts"]], on="game_pk")
    closes["after_scheduled"] = closes["close_ts"] >= closes["scheduled_ts"]
    eligible = (
        closes["at_game_close"]
        & ~closes["invalid"]
        & (closes["lead_minutes"] <= MAX_CLOSE_LEAD_MINUTES)
    )
    closes["outlier"] = False
    checks = {
        MONEYLINE.key: (MONEYLINE.prob, MONEYLINE_OUTLIER),
        TOTALS.key: ("total", TOTAL_OUTLIER_RUNS),
    }
    if market.key in checks and eligible.any():
        column, limit = checks[market.key]
        gaps = closes.loc[eligible].groupby("game_pk")[column].transform(_gap_from_others)
        closes.loc[eligible, "outlier"] = (gaps > limit).to_numpy()
    closes["usable"] = eligible & ~closes["outlier"]
    return closes


def market_closes(
    connection: duckdb.DuckDBPyConnection, market: Market, cutoffs: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """One market's per-book closes, and the pairing problems (see :func:`pair_outcomes`)."""
    outcomes = candidate_outcomes(connection, market, cutoffs)
    paired, problems = pair_outcomes(outcomes, cutoffs, market)
    book_rows = add_prices_and_validity(paired, market)
    closes = book_closes(book_rows, choose_events(book_rows))
    return flag_usable(closes, cutoffs, market), problems


# ---------------------------------------------------------------------------
# Consensus: one row per game
# ---------------------------------------------------------------------------
def moneyline_consensus(closes: pd.DataFrame) -> pd.DataFrame:
    """Median consensus over the usable moneyline closes, one row per game with a usable book."""
    usable = closes[closes["usable"]]
    return usable.groupby("game_pk", as_index=False).agg(
        h2h_n_books=("bookmaker_key", "count"),
        close_home_prob=("home_prob", "median"),
        close_home_prob_novig=(MONEYLINE.prob, "median"),
        close_home_dec=("home_dec", "median"),
        close_away_dec=("away_dec", "median"),
    )


def _line_row(group: pd.DataFrame, market: Market, line_column: str) -> dict[str, object]:
    """One game's consensus line: the most quoted, a tie going to the line priced nearest even."""
    counts = group[line_column].value_counts()
    top_lines = counts[counts == counts.max()].index
    distance = {
        float(value): abs(float(group.loc[group[line_column] == value, market.prob].median()) - 0.5)
        for value in top_lines
    }
    nearest = min(distance.values())
    line = min(value for value, gap in distance.items() if gap <= nearest + BALANCE_TOLERANCE)
    at_line = group[group[line_column] == line]
    return {
        "n_books": len(group),
        "line": line,
        "n_books_at_line": len(at_line),
        "line_tied": len(top_lines) > 1,
        "prob": float(at_line[market.prob].median()),
        "first_dec": float(at_line[market.decimal_columns[0]].median()),
        "second_dec": float(at_line[market.decimal_columns[1]].median()),
    }


def line_consensus(closes: pd.DataFrame, market: Market, names: dict[str, str]) -> pd.DataFrame:
    """Consensus line and price over the usable closes, one row per game with a usable book.

    ``names`` maps the keys of :func:`_line_row` to the output columns.
    """
    if market.line is None:
        raise ValueError(f"{market.key} has no line to take a consensus at")
    rows = [
        {"game_pk": game_pk, **_line_row(group, market, market.line)}
        for game_pk, group in closes[closes["usable"]].groupby("game_pk")
    ]
    frame = pd.DataFrame(rows, columns=["game_pk", *names])
    return frame.rename(columns=names)


SPREAD_NAMES: Final[dict[str, str]] = {
    "n_books": "spread_n_books",
    "line": "spread_close_home_spread",
    "n_books_at_line": "spread_n_books_at_line",
    "line_tied": "spread_line_tied",
    "prob": "spread_close_home_cover_prob_novig",
    "first_dec": "spread_close_home_dec",
    "second_dec": "spread_close_away_dec",
}
TOTAL_NAMES: Final[dict[str, str]] = {
    "n_books": "total_n_books",
    "line": "total_close_total",
    "n_books_at_line": "total_n_books_at_line",
    "line_tied": "total_line_tied",
    "prob": "total_close_over_prob_novig",
    "first_dec": "total_close_over_dec",
    "second_dec": "total_close_under_dec",
}
MARKET_PREFIX: Final[dict[str, str]] = {"h2h": "h2h", "spreads": "spread", "totals": "total"}


def _game_close_facts(closes: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Per game: the chosen event, its role and the close snapshot, taken from the closes."""
    at_close = closes[closes["at_game_close"]].drop_duplicates("game_pk")
    facts = closes.drop_duplicates("game_pk")[
        ["game_pk", "event_id", "event_role", "game_close_ts"]
    ]
    facts = facts.merge(at_close[["game_pk", "commence_ts"]], on="game_pk", how="left")
    return facts.rename(
        columns={
            "event_id": f"{prefix}_event_id",
            "event_role": f"{prefix}_event_role",
            "game_close_ts": f"{prefix}_close_ts",
            "commence_ts": f"{prefix}_commence_ts",
        }
    )


def close_by_game(closes: dict[str, pd.DataFrame], cutoffs: pd.DataFrame) -> pd.DataFrame:
    """One row per game with a candidate row in any market: its cutoff and all three consensuses."""
    games = pd.concat([frame[["game_pk"]] for frame in closes.values()]).drop_duplicates()
    game_columns = [
        "game_pk", "game_type", "home_team", "away_team", "scheduled_ts", "first_pitch_ts",
        "cutoff_ts", "first_pitch_suspect",
    ]  # fmt: skip
    by_game = games.merge(cutoffs[game_columns], on="game_pk")
    consensus = {
        MONEYLINE.key: moneyline_consensus(closes[MONEYLINE.key]),
        SPREADS.key: line_consensus(closes[SPREADS.key], SPREADS, SPREAD_NAMES),
        TOTALS.key: line_consensus(closes[TOTALS.key], TOTALS, TOTAL_NAMES),
    }
    for market in MARKETS:
        prefix = MARKET_PREFIX[market.key]
        by_game = by_game.merge(
            _game_close_facts(closes[market.key], prefix), on="game_pk", how="left"
        )
        by_game = by_game.merge(consensus[market.key], on="game_pk", how="left")
        lead = (by_game["cutoff_ts"] - by_game[f"{prefix}_close_ts"]).dt.total_seconds() / 60
        by_game[f"{prefix}_lead_minutes"] = lead
        by_game[f"{prefix}_after_scheduled"] = (
            by_game[f"{prefix}_close_ts"] >= by_game["scheduled_ts"]
        )
        by_game[f"{prefix}_n_books"] = by_game[f"{prefix}_n_books"].fillna(0).astype(int)
    for column in ("spread_line_tied", "total_line_tied"):
        by_game[column] = by_game[column].astype("boolean")
    return by_game.sort_values("game_pk").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Platinum: every MLB game, with the old columns first
# ---------------------------------------------------------------------------
GAME_COLUMNS_SQL: Final[str] = """
    CAST(g.gamePk AS INTEGER) AS gamePk, CAST(g.game_date AS TIMESTAMP) AS game_date,
    CAST(g.local_date AS DATE) AS local_date, CAST(g.home_name AS VARCHAR) AS home_name,
    CAST(g.away_name AS VARCHAR) AS away_name, CAST(g.home_score AS SMALLINT) AS home_score,
    CAST(g.away_score AS SMALLINT) AS away_score, CAST(g.home_code AS VARCHAR) AS home_code,
    CAST(g.away_code AS VARCHAR) AS away_code"""
PLATINUM_FROM_SQL: Final[str] = """
    FROM mlb_games_frame g
    LEFT JOIN close_by_game_frame c ON c.game_pk = g.gamePk
    ORDER BY g.gamePk"""
HAS_MONEYLINE: Final[str] = "c.h2h_n_books > 0"
HAS_SPREAD: Final[str] = "c.spread_n_books > 0"
HAS_TOTAL: Final[str] = "c.total_n_books > 0"


def _when(has: str, expression: str, kind: str, name: str) -> str:
    """A column that holds ``expression`` for games with a close and NULL for the rest."""
    return f"CAST(CASE WHEN {has} THEN {expression} END AS {kind}) AS {name}"


def _label(has: str, name: str) -> str:
    return f"CASE WHEN {has} THEN '{MATCH_SCHEDULE}' ELSE '{MATCH_UNMATCHED}' END AS {name}"


def _empty(name: str) -> str:
    """An opening-line column: this source has none, so it is NULL for every game."""
    return f"CAST(NULL AS DOUBLE) AS {name}"


GAME_ODDS_COLUMNS: Final[tuple[str, ...]] = (
    _when(HAS_MONEYLINE, "c.h2h_commence_ts", "TIMESTAMPTZ", "start_utc"),
    _when(HAS_MONEYLINE, "c.game_type", "VARCHAR", "game_type"),
    _when(HAS_MONEYLINE, "c.h2h_n_books", "DOUBLE", "n_books"),
    _empty("open_home_prob"),
    _empty("open_home_prob_novig"),
    _when(HAS_MONEYLINE, "c.close_home_prob", "DOUBLE", "close_home_prob"),
    _when(HAS_MONEYLINE, "c.close_home_prob_novig", "DOUBLE", "close_home_prob_novig"),
    _when(HAS_MONEYLINE, "c.close_home_dec", "DOUBLE", "close_home_dec"),
    _when(HAS_MONEYLINE, "c.close_away_dec", "DOUBLE", "close_away_dec"),
    _label(HAS_MONEYLINE, "odds_match_conf"),
    _when(HAS_MONEYLINE, "c.h2h_close_ts", "TIMESTAMPTZ", "close_ts"),
    _when(HAS_MONEYLINE, "c.first_pitch_ts", "TIMESTAMPTZ", "first_pitch_utc"),
    _when(HAS_MONEYLINE, "c.cutoff_ts", "TIMESTAMPTZ", "close_cutoff_utc"),
    _when(HAS_MONEYLINE, "c.h2h_lead_minutes", "DOUBLE", "close_lead_minutes"),
    _when(HAS_MONEYLINE, f"'{CLOSE_SOURCE}'", "VARCHAR", "close_source"),
    _when(HAS_MONEYLINE, "c.first_pitch_suspect", "BOOLEAN", "first_pitch_suspect"),
)
"""The old 10 odds columns of ``platinum.game_odds`` in their old order, then the new ones."""


def _line_market_columns(
    has: str, prefix: str, line: str, prob: str, decimals: tuple[str, str]
) -> tuple[str, ...]:
    """The old 10 columns of one line market in ``platinum.game_spread_total``, in order."""
    return (
        _label(has, f"{prefix}_match_conf"),
        _when(has, f"c.{prefix}_n_books", "DOUBLE", f"{prefix}_n_books"),
        _empty(f"{prefix}_open_{line}"),
        _empty(f"{prefix}_n_open_books_at_line"),
        _empty(f"{prefix}_open_{prob}"),
        _when(has, f"c.{prefix}_close_{line}", "DOUBLE", f"{prefix}_close_{line}"),
        _when(has, f"c.{prefix}_n_books_at_line", "DOUBLE", f"{prefix}_n_books_at_line"),
        _when(has, f"c.{prefix}_close_{prob}", "DOUBLE", f"{prefix}_close_{prob}"),
        _when(has, f"c.{prefix}_close_{decimals[0]}", "DOUBLE", f"{prefix}_close_{decimals[0]}"),
        _when(has, f"c.{prefix}_close_{decimals[1]}", "DOUBLE", f"{prefix}_close_{decimals[1]}"),
    )


HAS_EITHER: Final[str] = f"({HAS_SPREAD} OR {HAS_TOTAL})"
GAME_SPREAD_TOTAL_COLUMNS: Final[tuple[str, ...]] = (
    *_line_market_columns(
        HAS_SPREAD, "spread", "home_spread", "home_cover_prob_novig", ("home_dec", "away_dec")
    ),
    *_line_market_columns(
        HAS_TOTAL, "total", "total", "over_prob_novig", ("over_dec", "under_dec")
    ),
    _when(HAS_SPREAD, "c.spread_line_tied", "BOOLEAN", "spread_line_tied"),
    _when(HAS_TOTAL, "c.total_line_tied", "BOOLEAN", "total_line_tied"),
    _when(HAS_SPREAD, "c.spread_close_ts", "TIMESTAMPTZ", "spread_close_ts"),
    _when(HAS_TOTAL, "c.total_close_ts", "TIMESTAMPTZ", "total_close_ts"),
    _when(HAS_EITHER, "c.first_pitch_ts", "TIMESTAMPTZ", "first_pitch_utc"),
    _when(HAS_EITHER, "c.cutoff_ts", "TIMESTAMPTZ", "close_cutoff_utc"),
    _when(HAS_SPREAD, "c.spread_lead_minutes", "DOUBLE", "spread_close_lead_minutes"),
    _when(HAS_TOTAL, "c.total_lead_minutes", "DOUBLE", "total_close_lead_minutes"),
    _when(HAS_EITHER, f"'{CLOSE_SOURCE}'", "VARCHAR", "close_source"),
    _when(HAS_EITHER, "c.first_pitch_suspect", "BOOLEAN", "first_pitch_suspect"),
)
"""The old 20 market columns of ``platinum.game_spread_total`` in their old order, then new ones."""


def _platinum_sql(columns: Sequence[str]) -> str:
    return f"SELECT {GAME_COLUMNS_SQL},\n       " + ",\n       ".join(columns) + PLATINUM_FROM_SQL


GAME_ODDS_SQL: Final[str] = _platinum_sql(GAME_ODDS_COLUMNS)
GAME_SPREAD_TOTAL_SQL: Final[str] = _platinum_sql(GAME_SPREAD_TOTAL_COLUMNS)


def _has_column(connection: duckdb.DuckDBPyConnection, table: str, column: str) -> bool:
    """Whether the schema-qualified ``table`` has a column named ``column``."""
    schema, name = table.split(".")
    matching_columns = fetch_count(
        connection,
        """SELECT count(*) FROM information_schema.columns
           WHERE table_schema = ? AND table_name = ? AND column_name = ?""",
        [schema, name, column],
    )
    return matching_columns > 0


# ---------------------------------------------------------------------------
# Quality gates: every staged table is checked before any table is replaced
# ---------------------------------------------------------------------------
MIN_CLOSE_COVERAGE: Final[float] = 0.99
"""Share of the MLB games with a matched event that must end with a close, for each market.

Every such game has one today. A build that lost a season (an incomplete schedule fetch, a price
table loaded from part of a file) falls far below this, and then nothing is replaced."""


def _fails(condition: str) -> str:
    """SQL that is true when ``condition`` is false or NULL, so a missing value fails its gate."""
    return f"({condition}) IS NOT TRUE"


def _present(columns: Sequence[str]) -> str:
    return "(" + " OR ".join(f"{column} IS NOT NULL" for column in columns) + ")"


def _rule(name: str, count: int) -> QualityRule:
    return QualityRule(check_name=name, passed=count == 0, detail=f"{name} = {count}")


def _zero_rules(
    connection: duckdb.DuckDBPyConnection, stage: str, checks: dict[str, str]
) -> list[QualityRule]:
    """One rule per named condition: no row of ``stage`` may satisfy it."""
    return [
        _rule(name, fetch_count(connection, f"SELECT count(*) FROM {stage} WHERE {where}"))
        for name, where in checks.items()
    ]


def _grain_rules(connection: duckdb.DuckDBPyConnection, stage: str) -> list[QualityRule]:
    """A platinum table has one row for each ``silver.games`` game and no other row."""
    counts = {
        "rows_differ_from_silver_games": f"""
            SELECT abs((SELECT count(*) FROM {stage}) - (SELECT count(*) FROM silver.games))""",
        "duplicate_game_pk": f"SELECT count(*) - count(DISTINCT gamePk) FROM {stage}",
        "game_pk_not_in_silver_games": f"""
            SELECT count(*) FROM {stage}
            WHERE gamePk IS NULL OR gamePk NOT IN (SELECT game_pk FROM silver.games)""",
    }
    return [_rule(name, fetch_count(connection, sql)) for name, sql in counts.items()]


def coverage_rule(
    connection: duckdb.DuckDBPyConnection, stage: str, label: str, name: str
) -> QualityRule:
    """Of the MLB games with a primary event, :data:`MIN_CLOSE_COVERAGE` must have a close."""
    with_close, expected = query_row(
        connection,
        f"""
        SELECT count(*) FILTER (WHERE {label} = '{MATCH_SCHEDULE}'), count(*)
        FROM {stage}
        WHERE gamePk IN (SELECT game_pk FROM {EVENT_GAMES_TABLE} WHERE role = '{ROLE_PRIMARY}')
    """,
    )
    passed = bool(expected > 0 and with_close >= MIN_CLOSE_COVERAGE * expected)
    detail = f"{name}: {with_close} of {expected} games with a matched event have a close"
    return QualityRule(check_name=name, passed=passed, detail=detail)


def not_fewer_rule(
    connection: duckdb.DuckDBPyConnection,
    stage: str,
    table: str,
    label: str,
    name: str,
    allow_fewer: bool,
) -> QualityRule:
    """A rebuild must not lose closes the table already has, unless that is allowed.

    Only an Odds API table (one with ``close_source``) is compared; the first replacement of an
    SBR table is not, because the two sources cover different seasons.
    """
    closes = f"SELECT count(*) FROM {{}} WHERE {label} = '{MATCH_SCHEDULE}'"
    new = fetch_count(connection, closes.format(stage))
    current = 0
    if qualified_table_exists(connection, table) and _has_column(connection, table, "close_source"):
        current = fetch_count(connection, closes.format(table))
    detail = f"{name}: {new} closes; the table being replaced has {current}"
    return QualityRule(check_name=name, passed=bool(allow_fewer or new >= current), detail=detail)


def game_odds_rules(
    connection: duckdb.DuckDBPyConnection, stage: str, max_books: int, allow_fewer: bool = False
) -> list[QualityRule]:
    """The gates the staged ``platinum.game_odds`` must pass before it replaces the table."""
    has = f"odds_match_conf = '{MATCH_SCHEDULE}'"
    labels = f"odds_match_conf IN ('{MATCH_SCHEDULE}', '{MATCH_UNMATCHED}')"
    lead = f"close_lead_minutes BETWEEN 0 AND {MAX_CLOSE_LEAD_MINUTES}"
    probability = (
        "close_home_prob_novig > 0 AND close_home_prob_novig < 1 "
        "AND close_home_prob > 0 AND close_home_prob < 1"
    )
    values = (
        "n_books", "close_home_prob", "close_home_prob_novig", "close_home_dec", "close_away_dec",
        "close_ts", "close_cutoff_utc", "close_lead_minutes", "close_source", "start_utc",
    )  # fmt: skip
    checks = {
        "opening_line_present": _present(["open_home_prob", "open_home_prob_novig"]),
        "label_not_recognised": _fails(labels),
        "label_disagrees_with_close": f"({has}) IS DISTINCT FROM (close_home_prob_novig IS NOT NULL)",
        "close_not_before_cutoff": f"{has} AND {_fails('close_ts < close_cutoff_utc')}",
        "close_lead_out_of_range": f"{has} AND {_fails(lead)}",
        "probability_out_of_range": f"{has} AND {_fails(probability)}",
        "decimal_odds_not_above_one": f"{has} AND {_fails('close_home_dec > 1 AND close_away_dec > 1')}",
        "book_count_out_of_range": f"{has} AND {_fails(f'n_books BETWEEN 1 AND {max_books}')}",
        "close_source_wrong": f"{has} AND {_fails(f'close_source = {CLOSE_SOURCE!r}')}",
        "suspect_flag_missing": f"{has} AND first_pitch_suspect IS NULL",
        "value_without_a_close": f"{_fails(has)} AND {_present(values)}",
    }
    return [
        *_grain_rules(connection, stage),
        *_zero_rules(connection, stage, checks),
        coverage_rule(connection, stage, "odds_match_conf", "moneyline_coverage"),
        not_fewer_rule(
            connection, stage, GAME_ODDS_TABLE, "odds_match_conf", "moneyline_closes_not_fewer",
            allow_fewer,
        ),
    ]  # fmt: skip


def _line_market_checks(
    prefix: str, line: str, prob: str, decimals: tuple[str, str], max_books: int, line_ok: str
) -> dict[str, str]:
    """The conditions no row may satisfy, for one line market of ``platinum.game_spread_total``."""
    has = f"{prefix}_match_conf = '{MATCH_SCHEDULE}'"
    labels = f"{prefix}_match_conf IN ('{MATCH_SCHEDULE}', '{MATCH_UNMATCHED}')"
    close_line, close_prob = f"{prefix}_close_{line}", f"{prefix}_close_{prob}"
    first_dec, second_dec = (f"{prefix}_close_{decimal}" for decimal in decimals)
    lead = f"{prefix}_close_lead_minutes BETWEEN 0 AND {MAX_CLOSE_LEAD_MINUTES}"
    at_line = f"{prefix}_n_books_at_line BETWEEN 1 AND {prefix}_n_books"
    values = (
        f"{prefix}_n_books", close_line, f"{prefix}_n_books_at_line", close_prob, first_dec,
        second_dec, f"{prefix}_close_ts", f"{prefix}_close_lead_minutes", f"{prefix}_line_tied",
    )  # fmt: skip
    return {
        f"{prefix}_label_not_recognised": _fails(labels),
        f"{prefix}_label_disagrees_with_close": f"({has}) IS DISTINCT FROM ({close_line} IS NOT NULL)",
        f"{prefix}_close_not_before_cutoff": (
            f"{has} AND {_fails(f'{prefix}_close_ts < close_cutoff_utc')}"
        ),
        f"{prefix}_close_lead_out_of_range": f"{has} AND {_fails(lead)}",
        f"{prefix}_probability_out_of_range": (
            f"{has} AND {_fails(f'{close_prob} > 0 AND {close_prob} < 1')}"
        ),
        f"{prefix}_decimal_odds_not_above_one": (
            f"{has} AND {_fails(f'{first_dec} > 1 AND {second_dec} > 1')}"
        ),
        f"{prefix}_book_count_out_of_range": (
            f"{has} AND {_fails(f'{prefix}_n_books BETWEEN 1 AND {max_books}')}"
        ),
        f"{prefix}_books_at_line_out_of_range": f"{has} AND {_fails(at_line)}",
        f"{prefix}_line_out_of_range": f"{has} AND {_fails(line_ok)}",
        f"{prefix}_tie_flag_missing": f"{has} AND {prefix}_line_tied IS NULL",
        f"{prefix}_value_without_a_close": f"{_fails(has)} AND {_present(values)}",
    }


def game_spread_total_rules(
    connection: duckdb.DuckDBPyConnection,
    stage: str,
    max_books: dict[str, int],
    allow_fewer: bool = False,
) -> list[QualityRule]:
    """The gates the staged ``platinum.game_spread_total`` must pass before it replaces the table."""
    opens = [
        "spread_open_home_spread", "spread_n_open_books_at_line",
        "spread_open_home_cover_prob_novig", "total_open_total", "total_n_open_books_at_line",
        "total_open_over_prob_novig",
    ]  # fmt: skip
    run_line = "abs(spread_close_home_spread)"
    either = f"(spread_match_conf = '{MATCH_SCHEDULE}' OR total_match_conf = '{MATCH_SCHEDULE}')"
    shared = ["close_cutoff_utc", "close_source", "first_pitch_suspect"]
    checks = {
        "opening_line_present": _present(opens),
        "shared_column_missing": (
            f"{either} AND (" + " OR ".join(f"{column} IS NULL" for column in shared) + ")"
        ),
        **_line_market_checks(
            "spread", "home_spread", "home_cover_prob_novig", ("home_dec", "away_dec"),
            max_books[SPREADS.key],
            f"{run_line} BETWEEN {MIN_RUN_LINE} AND {MAX_RUN_LINE} AND {run_line} % 1 = 0.5",
        ),
        **_line_market_checks(
            "total", "total", "over_prob_novig", ("over_dec", "under_dec"),
            max_books[TOTALS.key], f"total_close_total >= {MIN_TOTAL}",
        ),
    }  # fmt: skip
    rules = [*_grain_rules(connection, stage), *_zero_rules(connection, stage, checks)]
    for prefix, name in (("spread", "run_line"), ("total", "total")):
        label = f"{prefix}_match_conf"
        rules.append(coverage_rule(connection, stage, label, f"{name}_coverage"))
        rules.append(
            not_fewer_rule(
                connection, stage, GAME_SPREAD_TOTAL_TABLE, label, f"{name}_closes_not_fewer",
                allow_fewer,
            )
        )  # fmt: skip
    return rules


def close_table_rules(
    connection: duckdb.DuckDBPyConnection, stage: str, market: Market, problems: dict[str, int]
) -> list[QualityRule]:
    """The gates a staged per-book close table must pass.

    ``problems`` are the pairing counts from :func:`pair_outcomes`; each must be zero.
    """
    flags = ("invalid", "outlier", "usable", "at_game_close", "fallback", "after_scheduled")
    needed = [*market.price_columns, market.prob, "overround", *market.decimal_columns]
    if market.line is not None:
        needed.append(market.line)
    good = f"NOT invalid AND NOT outlier AND at_game_close AND lead_minutes <= {MAX_CLOSE_LEAD_MINUTES}"
    checks = {
        "close_not_before_cutoff": _fails("close_ts < cutoff_ts"),
        "flag_or_lead_missing": " OR ".join(
            f"{column} IS NULL" for column in (*flags, "lead_minutes")
        ),
        "usable_but_flagged": f"usable AND {_fails(good)}",
        "usable_without_a_price": "usable AND ("
        + " OR ".join(f"{column} IS NULL" for column in needed)
        + ")",
    }
    duplicates = fetch_count(
        connection, f"SELECT count(*) - count(DISTINCT (game_pk, bookmaker_key)) FROM {stage}"
    )
    return [
        _rule("duplicate_game_and_book", duplicates),
        *_zero_rules(connection, stage, checks),
        *(_rule(name, count) for name, count in problems.items()),
    ]


CLOSE_HEAD: Final[tuple[str, ...]] = (
    "game_pk", "event_id", "event_role", "bookmaker_key", "close_ts", "game_close_ts",
    "requested_ts", "commence_ts", "market_last_update", "scheduled_ts", "cutoff_ts",
    "lead_minutes", "after_scheduled", "at_game_close", "fallback",
)  # fmt: skip
"""Columns every per-book close table starts with."""
CLOSE_MARKET_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "h2h": (
        "home_price", "away_price", "home_prob", "home_prob_novig", "overround", "home_dec",
        "away_dec",
    ),
    "spreads": (
        "home_spread", "home_price", "away_price", "home_cover_prob_novig", "overround",
        "home_dec", "away_dec",
    ),
    "totals": (
        "total", "over_price", "under_price", "over_prob_novig", "overround", "over_dec",
        "under_dec", "line_disagrees",
    ),
}  # fmt: skip
CLOSE_TAIL: Final[tuple[str, ...]] = ("invalid", "outlier", "usable")


def close_table_frame(closes: pd.DataFrame, market: Market) -> pd.DataFrame:
    """The per-book closes of one market in the column order its table uses."""
    return closes[[*CLOSE_HEAD, *CLOSE_MARKET_COLUMNS[market.key], *CLOSE_TAIL]]


def _stage(connection: duckdb.DuckDBPyConnection, name: str, sql: str) -> str:
    connection.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS {sql}")
    return name


def _stage_and_check(
    connection: duckdb.DuckDBPyConnection,
    closes: dict[str, pd.DataFrame],
    problems: dict[str, dict[str, int]],
    by_game: pd.DataFrame,
    allow_fewer_closes: bool,
) -> list[tuple[TableBuild, str]]:
    """Stage every table and run its gates. Raises on the first table that fails one."""
    staged: list[tuple[TableBuild, str]] = []
    max_books = {key: int(frame["bookmaker_key"].nunique()) for key, frame in closes.items()}
    for market in MARKETS:
        connection.register("closes_frame", close_table_frame(closes[market.key], market))
        try:
            stage = _stage(connection, f"_stage_close_{market.key}", "SELECT * FROM closes_frame")
        finally:
            connection.unregister("closes_frame")
        rules = close_table_rules(connection, stage, market, problems[market.key])
        enforce_quality_rules(connection, market.close_table, rules)
        staged.append((close_build(market), stage))
    connection.register("close_by_game_frame", by_game)
    connection.register("mlb_games_frame", load_mlb_games(connection))
    try:
        gold = _stage(connection, "_stage_close_by_game", "SELECT * FROM close_by_game_frame")
        game_odds = _stage(connection, "_stage_game_odds", GAME_ODDS_SQL)
        spread_total = _stage(connection, "_stage_game_spread_total", GAME_SPREAD_TOTAL_SQL)
    finally:
        connection.unregister("close_by_game_frame")
        connection.unregister("mlb_games_frame")
    enforce_quality_rules(
        connection,
        GAME_ODDS_TABLE,
        game_odds_rules(connection, game_odds, max_books[MONEYLINE.key], allow_fewer_closes),
    )
    enforce_quality_rules(
        connection,
        GAME_SPREAD_TOTAL_TABLE,
        game_spread_total_rules(connection, spread_total, max_books, allow_fewer_closes),
    )
    return [
        *staged,
        (GOLD_BUILD, gold),
        (GAME_ODDS_BUILD, game_odds),
        (GAME_SPREAD_TOTAL_BUILD, spread_total),
    ]


def write_close_tables(
    connection: duckdb.DuckDBPyConnection,
    closes: dict[str, pd.DataFrame],
    problems: dict[str, dict[str, int]],
    by_game: pd.DataFrame,
    allow_fewer_closes: bool = False,
) -> None:
    """Stage every table, run every gate, then replace all six tables in one transaction.

    A failed gate replaces nothing. A failure during the replacement rolls every table back, so
    the two platinum tables can never come from different sources.
    """
    staged = _stage_and_check(connection, closes, problems, by_game, allow_fewer_closes)
    connection.execute("BEGIN TRANSACTION")
    try:
        for build, stage in staged:
            materialize_table(connection, build, f"SELECT * FROM {stage}")
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    for _, stage in staged:
        connection.execute(f"DROP TABLE {stage}")


# ---------------------------------------------------------------------------
# Archive of the SBR odds tables
# ---------------------------------------------------------------------------
ARCHIVE_SCHEMA: Final[str] = "archive"
ARCHIVE_MANIFEST: Final[str] = "archive.manifest"
ARCHIVE_TABLES: Final[dict[str, str]] = {
    "silver.odds_book_lines": "archive.silver_odds_book_lines",
    "gold.odds_by_game": "archive.gold_odds_by_game",
    "platinum.game_odds": "archive.platinum_game_odds",
    "silver.odds_spread_lines": "archive.silver_odds_spread_lines",
    "gold.odds_spread_by_game": "archive.gold_odds_spread_by_game",
    "silver.odds_total_lines": "archive.silver_odds_total_lines",
    "gold.odds_total_by_game": "archive.gold_odds_total_by_game",
    "platinum.game_spread_total": "archive.platinum_game_spread_total",
}
"""Each SBR odds table and the frozen copy of it. The copies are never rebuilt."""

SBR_ONLY_COLUMN: Final[dict[str, str]] = {
    "platinum.game_odds": "open_home_prob_novig",
    "platinum.game_spread_total": "total_open_total",
}
"""A column only SBR data fills (an opening line), checked before a platinum table is archived."""

MANIFEST_COLUMNS: Final[tuple[str, ...]] = (
    "archive_table", "source_table", "rows", "row_hash", "columns", "source_builder",
    "source_built_at", "archived_at", "duckdb_version",
)  # fmt: skip
MANIFEST_FILE: Final[str] = "manifest.json"


def default_archive_dir() -> Path:
    """Where the archive is also kept as files, so it survives a rebuilt warehouse."""
    return get_settings().paths.data_dir / "archive" / "sbr_odds"


def table_fingerprint(connection: duckdb.DuckDBPyConnection, table: str) -> tuple[int, str, str]:
    """Row count, an order-independent hash of every row, and the column names with their types."""
    schema, name = table.split(".")
    columns = connection.execute(
        """SELECT column_name, data_type FROM information_schema.columns
           WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position""",
        [schema, name],
    ).fetchall()
    names = ", ".join(f'"{column}"' for column, _ in columns)
    rows, row_hash = query_row(
        connection, f"SELECT count(*), coalesce(sum(hash({names})), 0)::VARCHAR FROM {table}"
    )
    return int(rows), str(row_hash), "; ".join(f"{column} {kind}" for column, kind in columns)


def _ensure_manifest(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(f"CREATE SCHEMA IF NOT EXISTS {ARCHIVE_SCHEMA}")
    connection.execute(f"""
        CREATE TABLE IF NOT EXISTS {ARCHIVE_MANIFEST} (
            archive_table VARCHAR, source_table VARCHAR, rows BIGINT, row_hash VARCHAR,
            columns VARCHAR, source_builder VARCHAR, source_built_at VARCHAR,
            archived_at TIMESTAMPTZ, duckdb_version VARCHAR)""")


def _manifest_rows(connection: duckdb.DuckDBPyConnection, target: str) -> list[tuple[Any, ...]]:
    return connection.execute(
        f"SELECT rows, row_hash, columns, duckdb_version FROM {ARCHIVE_MANIFEST} WHERE archive_table = ?",
        [target],
    ).fetchall()


def _check_against(
    actual: tuple[int, str, str], recorded: tuple[Any, ...], target: str, recorded_in: str
) -> None:
    """Raise unless a table still is what was recorded: same rows, same columns, same row hash.

    The hash is only comparable within one DuckDB version, so it is skipped across versions.
    """
    rows, row_hash, columns, version = recorded
    same = actual[0] == rows and actual[2] == columns
    if version == duckdb.__version__:
        same = same and actual[1] == row_hash
    if not same:
        raise ArchiveError(
            f"{target} no longer matches {recorded_in}: it has {actual[0]} rows with hash "
            f"{actual[1]}, recorded {rows} rows with hash {row_hash}"
        )


def _verify_archive_table(connection: duckdb.DuckDBPyConnection, target: str) -> None:
    """Raise unless an existing archive table still matches its one manifest row."""
    recorded = _manifest_rows(connection, target)
    if len(recorded) != 1:
        raise ArchiveError(f"{target} exists but has {len(recorded)} manifest rows")
    _check_against(table_fingerprint(connection, target), recorded[0], target, "its manifest row")


def _require_sbr_source(connection: duckdb.DuckDBPyConnection, source: str) -> tuple[str, str]:
    """The source's builder and build time, after checking it still holds SBR data.

    Raises:
        ArchiveError: If the table was not built by ``src.odds.odds_join``, or (for the platinum
            tables) no longer holds any opening line.
    """
    record = connection.execute(
        "SELECT builder, built_at::VARCHAR FROM meta.build_state WHERE table_name = ?", [source]
    ).fetchone()
    if record is None or record[0] != SBR_BUILDER:
        builder = None if record is None else record[0]
        raise ArchiveError(f"{source} was last built by {builder!r}, not by {SBR_BUILDER!r}")
    column = SBR_ONLY_COLUMN.get(source)
    if column and fetch_count(connection, f"SELECT count({column}) FROM {source}") == 0:
        raise ArchiveError(f"{source} holds no {column}, so it is not the SBR table")
    return str(record[0]), str(record[1])


def _in_transaction(connection: duckdb.DuckDBPyConnection, work: Callable[[], None]) -> None:
    """Run ``work`` in one transaction, so a failure leaves none of it behind."""
    connection.execute("BEGIN TRANSACTION")
    try:
        work()
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise


def _copy_into_archive(
    connection: duckdb.DuckDBPyConnection, source: str, target: str, builder: str, built_at: str
) -> int:
    """Copy one table into the archive with its manifest row, or leave nothing. Returns the rows."""
    original = table_fingerprint(connection, source)

    def work() -> None:
        connection.execute(f"CREATE TABLE {target} AS SELECT * FROM {source}")
        copy = table_fingerprint(connection, target)
        if copy != original:
            raise ArchiveError(f"the copy of {source} differs from it: {original} vs {copy}")
        connection.execute(
            f"INSERT INTO {ARCHIVE_MANIFEST} VALUES (?, ?, ?, ?, ?, ?, ?, now(), ?)",
            [target, source, *copy, builder, built_at, duckdb.__version__],
        )

    _in_transaction(connection, work)
    return original[0]


def _file_of(directory: Path, target: str) -> Path:
    return directory / f"{target.split('.')[1]}.parquet"


def _sql_path(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def export_archive(connection: duckdb.DuckDBPyConnection, directory: Path) -> list[str]:
    """Write each archive table that has no file yet to ``directory``, and the manifest beside it.

    The archive otherwise exists only inside the warehouse file. Existing files are left alone.
    Returns the files written now.
    """
    directory.mkdir(parents=True, exist_ok=True)
    manifest = connection.execute(
        f"""SELECT archive_table, source_table, rows, row_hash, columns, source_builder,
                   source_built_at, archived_at::VARCHAR, duckdb_version
            FROM {ARCHIVE_MANIFEST} ORDER BY archive_table"""
    ).fetchall()
    written: list[str] = []
    for row in manifest:
        file = _file_of(directory, row[0])
        if file.exists():
            continue
        connection.execute(f"COPY (SELECT * FROM {row[0]}) TO {_sql_path(file)} (FORMAT PARQUET)")
        written.append(file.name)
    entries = [dict(zip(MANIFEST_COLUMNS, row, strict=True)) for row in manifest]
    (directory / MANIFEST_FILE).write_text(json.dumps(entries, indent=2) + "\n")
    return written


def _restore_table(
    connection: duckdb.DuckDBPyConnection, entry: dict[str, Any], file: Path, manifest_file: Path
) -> None:
    """Rebuild one archive table from its file with its manifest row, or leave nothing."""
    target = entry["archive_table"]
    recorded = (entry["rows"], entry["row_hash"], entry["columns"], entry["duckdb_version"])

    def work() -> None:
        connection.execute(
            f"CREATE TABLE {target} AS SELECT * FROM read_parquet({_sql_path(file)})"
        )
        actual = table_fingerprint(connection, target)
        _check_against(actual, recorded, target, f"the record in {manifest_file}")
        connection.execute(f"DELETE FROM {ARCHIVE_MANIFEST} WHERE archive_table = ?", [target])
        connection.execute(
            f"INSERT INTO {ARCHIVE_MANIFEST} VALUES (?, ?, ?, ?, ?, ?, ?, ?::TIMESTAMPTZ, ?)",
            [entry[column] for column in MANIFEST_COLUMNS],
        )

    _in_transaction(connection, work)


def restore_archive(connection: duckdb.DuckDBPyConnection, directory: Path) -> list[str]:
    """Rebuild archive tables missing from the warehouse from the files in ``directory``.

    Used after the warehouse file was rebuilt. Each restored table must match what the file
    manifest recorded. Returns the tables restored now.

    Raises:
        ArchiveError: If a listed file is missing or a restored table differs from its record.
    """
    manifest_file = directory / MANIFEST_FILE
    if not manifest_file.exists():
        return []
    _ensure_manifest(connection)
    restored: list[str] = []
    for entry in json.loads(manifest_file.read_text()):
        target = entry["archive_table"]
        if qualified_table_exists(connection, target):
            continue
        file = _file_of(directory, target)
        if not file.exists():
            raise ArchiveError(f"{file} is listed in {manifest_file} but is missing")
        _restore_table(connection, entry, file, manifest_file)
        restored.append(target)
        logger.info("restored %s from %s", target, file)
    return restored


def archive_sbr_odds(
    connection: duckdb.DuckDBPyConnection, directory: Path | None = None
) -> list[str]:
    """Copy each SBR odds table into ``archive`` unchanged, once. Returns the tables copied now.

    An archive table that already exists is never rewritten; on every run it is checked against
    its manifest row, so a changed archive stops the build. A table is copied only while it
    still holds SBR data, so the Odds API tables can never be archived as SBR. Each copy and its
    manifest row are written in one transaction and the copy is checked against its source by
    row count, row hash and column types. The archive tables carry no build record: they are
    not rebuilt and do not appear in the freshness report.

    With ``directory``, archive tables missing from the warehouse are first restored from the
    files there, and afterwards every archive table is also kept there as a file.

    A source table that does not exist and was never archived is skipped: on a rebuilt warehouse
    ``src.odds.odds_join`` no longer creates the platinum tables, so there is nothing to protect.

    Raises:
        ArchiveError: If a table cannot be archived safely, or an archive table no longer
            matches its manifest row. Nothing is replaced in that case.
    """
    _ensure_manifest(connection)
    if directory is not None:
        restore_archive(connection, directory)
    copied: list[str] = []
    for source, target in ARCHIVE_TABLES.items():
        if qualified_table_exists(connection, target):
            _verify_archive_table(connection, target)
            continue
        if _manifest_rows(connection, target):
            raise ArchiveError(f"{target} is in the manifest but the table is missing")
        if not qualified_table_exists(connection, source):
            logger.warning("%s does not exist and was never archived: nothing to archive", source)
            continue
        builder, built_at = _require_sbr_source(connection, source)
        rows = _copy_into_archive(connection, source, target, builder, built_at)
        copied.append(target)
        logger.info("archived %s as %s (%s rows)", source, target, f"{rows:,}")
    if directory is not None:
        written = export_archive(connection, directory)
        if written:
            logger.info("archive files written to %s: %s", directory, ", ".join(written))
    return copied


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CloseSummary:
    """Counts a reader needs after a build."""

    games: int
    games_with_close: dict[str, int]
    book_rows: dict[str, int]
    usable_rows: dict[str, int]
    fallback_rows: dict[str, int]
    outlier_rows: dict[str, int]
    suspect_first_pitch_games: list[int]
    non_primary_closes: list[int]
    mlb_games_with_close: dict[str, int]
    archived_now: list[str]


def run(
    connection: duckdb.DuckDBPyConnection,
    first_pitch: pd.DataFrame | None = None,
    *,
    archive_dir: Path | None = None,
    allow_fewer_closes: bool = False,
) -> CloseSummary:
    """Archive the SBR tables if needed, then build every closing-line table.

    With ``first_pitch`` None, the first-pitch times already in bronze are used. With
    ``archive_dir``, the archive is also restored from and kept in that folder. A build that
    would leave fewer games with a close than the tables have now stops at a gate unless
    ``allow_fewer_closes`` is set.

    Raises:
        ValueError: If ``first_pitch`` is None and bronze has no first-pitch table yet.
        ArchiveError: If the SBR tables cannot be archived safely.
        DataQualityError: If a staged table fails a gate. Nothing is replaced then.
    """
    if first_pitch is None and not qualified_table_exists(connection, FIRST_PITCH_TABLE):
        raise ValueError(f"{FIRST_PITCH_TABLE} does not exist yet: build once without --no-fetch")
    if first_pitch is not None:
        write_first_pitch(connection, first_pitch)
    archived = archive_sbr_odds(connection, archive_dir)
    cutoffs = game_cutoffs(connection)
    closes: dict[str, pd.DataFrame] = {}
    problems: dict[str, dict[str, int]] = {}
    for market in MARKETS:
        closes[market.key], problems[market.key] = market_closes(connection, market, cutoffs)
    by_game = close_by_game(closes, cutoffs)
    write_close_tables(connection, closes, problems, by_game, allow_fewer_closes)
    used = by_game[by_game["h2h_n_books"] > 0]
    mlb = {
        "moneyline": "SELECT count(close_home_prob_novig) FROM platinum.game_odds",
        "run_line": "SELECT count(spread_close_home_spread) FROM platinum.game_spread_total",
        "total": "SELECT count(total_close_total) FROM platinum.game_spread_total",
    }
    return CloseSummary(
        games=len(by_game),
        games_with_close={
            market.key: int((by_game[f"{MARKET_PREFIX[market.key]}_n_books"] > 0).sum())
            for market in MARKETS
        },
        book_rows={key: len(frame) for key, frame in closes.items()},
        usable_rows={key: int(frame["usable"].sum()) for key, frame in closes.items()},
        fallback_rows={key: int(frame["fallback"].sum()) for key, frame in closes.items()},
        outlier_rows={key: int(frame["outlier"].sum()) for key, frame in closes.items()},
        suspect_first_pitch_games=sorted(
            int(game_pk) for game_pk in by_game.loc[by_game["first_pitch_suspect"], "game_pk"]
        ),
        non_primary_closes=sorted(
            int(game_pk) for game_pk in used.loc[used["h2h_event_role"] != ROLE_PRIMARY, "game_pk"]
        ),
        mlb_games_with_close={name: fetch_count(connection, sql) for name, sql in mlb.items()},
        archived_now=archived,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Build the Odds API closing-line tables and the two platinum odds tables.

    ``--no-fetch`` reuses the first-pitch times already stored instead of asking the MLB
    Stats API again.
    """
    parser = argparse.ArgumentParser(description="Build the Odds API closing-line tables")
    parser.add_argument(
        "--no-fetch", action="store_true", help="use the first-pitch times already in bronze"
    )
    parser.add_argument(
        "--allow-fewer-closes",
        action="store_true",
        help="replace the tables even if fewer games get a close than they have now",
    )
    args = parser.parse_args(argv)
    with connect() as connection:
        first_pitch = None if args.no_fetch else fetch_first_pitch()
        summary = run(
            connection,
            first_pitch,
            archive_dir=default_archive_dir(),
            allow_fewer_closes=args.allow_fewer_closes,
        )
    for name, value in summary.__dict__.items():
        logger.info("%s: %s", name, value)
    return 0


if __name__ == "__main__":
    sys.exit(main())
