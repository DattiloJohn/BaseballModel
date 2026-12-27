"""``gold.schedule_travel``: where the team has been, what it has been through, what is at stake.

Research-list items 50, 52, 53, 54, 58, 59, 60, 61, 62, 63 and 67, one row per game
(:mod:`src.features.datapoint_common`: ``home_<c>``, ``away_<c>`` and ``<c>_diff`` for a team
column, a single column for the game).

==============================  ===================================================================
item 50                         ``one_run_pct_r81``: the team's one-run win rate over its previous
                                :attr:`TravelSettings.record_games` games, shrunk toward .500 by
                                :attr:`TravelSettings.one_run_prior` games; ``pyth_resid_r81``: its
                                win rate minus the Pythagorean rate of the same games' runs
item 52                         ``trip_game_number``: this game's place in the team's current run of
                                home (or road) games, 1 for the first
item 53                         ``win_pct_before``, ``games_back_division``, ``playoff_margin``
                                (games ahead of the first team out if in the field; games behind
                                the last team in if out) and ``games_left``, from the standings at
                                the end of the previous day, by the season's own length and
                                playoff format (:func:`season_format`)
item 54                         ``deadline_seller`` / ``deadline_buyer``: from 1 August on, a team
                                that stood :attr:`TravelSettings.seller_games` or more games out
                                of the field (or within :attr:`TravelSettings.buyer_games` or in
                                it) when August began. 1 August stands in for the deadline
                                (the real date moves between 30 July and 2 August)
item 58                         ``tz_shift_hours``: this venue's UTC offset minus the previous
                                game's (eastward travel positive), wrapped to -12..12 so a trip
                                across the date line counts the short way round, and
                                ``tz_shift_abs``
item 59                         ``travel_km``: great-circle distance from the previous game's venue
item 60                         ``getaway_day``: 1 when the team's next game is at another venue
item 61                         game columns ``series_game_number``, ``games_in_series``,
                                ``series_opener``, ``series_finale`` (MLB's series fields)
item 62                         game column ``dh_game_number``: 1 or 2 in a doubleheader, else 0
item 63                         game columns ``interleague`` and ``division_game``
item 67                         ``prev_win`` and ``prev_margin``: the team's previous game
==============================  ===================================================================

**Order and leakage (README §4).** Games are ordered by ``game_start``, then ``game_pk``. Every
result-based value (50, 53, 54, 67) uses earlier games only and a game finished on a later day
(``silver.finished_later``) adds nothing; a tied game has no winner and adds no result. The
standings are those at the end of the *previous calendar day*, so a game never sees its own day.
The schedule-based values (52, 58, 59, 60, 61, 62, 63) are known before the game: the venue
sequence is the played schedule, and a postponement could have changed ``getaway_day`` only in
the rare case where the next game was rescheduled after the fact.

**Venue.** Coordinates, zone and series fields come from ``bronze.mlb_schedule_info`` (the MLB
schedule, every game, neutral sites included). A venue without coordinates (49 games at unusual
sites) gets an empty distance. The first game of a team's season has no previous game, so its
shift, distance and previous result are empty.

CLI
---
    python -m src.features.schedule_travel           # build and enforce the gates
    python -m src.features.schedule_travel --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.features.datapoint_common import FamilySpec, pivot_sides
from src.statcast.coverage import VENUE_COORDINATES_FIRST_SEASON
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

TABLE: Final[str] = "gold.schedule_travel"
BUILDER_COMMAND: Final[str] = "python -m src.features.schedule_travel"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/schedule_travel.py",
    "src/features/datapoint_common.py",
    "src/strikeouts/strikeout_windows.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.team_game",
    "bronze.mlb_schedule_info",
    FINISHED_LATER_TABLE,
)

DIVISIONS: Final[dict[int, str]] = {
    110: "AL East", 111: "AL East", 147: "AL East", 139: "AL East", 141: "AL East",
    145: "AL Central", 114: "AL Central", 116: "AL Central", 118: "AL Central", 142: "AL Central",
    117: "AL West", 108: "AL West", 133: "AL West", 136: "AL West", 140: "AL West",
    144: "NL East", 146: "NL East", 121: "NL East", 143: "NL East", 120: "NL East",
    112: "NL Central", 113: "NL Central", 158: "NL Central", 134: "NL Central", 138: "NL Central",
    109: "NL West", 115: "NL West", 119: "NL West", 135: "NL West", 137: "NL West",
}  # fmt: skip
"""MLB team id -> division since 2013 (Oakland/Athletics keep id 133); :func:`divisions` gives
earlier seasons' too."""
HOUSTON: Final[int] = 117
HOUSTON_LAST_NL_SEASON: Final[int] = 2012
EARTH_RADIUS_KM: Final[float] = 6371.0088

SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "one_run_pct_r81", "pyth_resid_r81", "trip_game_number", "win_pct_before",
    "games_back_division", "playoff_margin", "games_left", "deadline_seller", "deadline_buyer",
    "tz_shift_hours", "tz_shift_abs", "travel_km", "getaway_day", "prev_win", "prev_margin",
)  # fmt: skip
GAME_COLUMNS: Final[tuple[str, ...]] = (
    "series_game_number", "games_in_series", "series_opener", "series_finale", "dh_game_number",
    "interleague", "division_game",
)  # fmt: skip
SPEC: Final[FamilySpec] = FamilySpec(
    name="schedule_travel",
    table=TABLE,
    builder_command=BUILDER_COMMAND,
    items={
        50: ("one_run_pct_r81", "pyth_resid_r81"),
        52: ("trip_game_number",),
        53: ("win_pct_before", "games_back_division", "playoff_margin", "games_left"),
        54: ("deadline_seller", "deadline_buyer"),
        58: ("tz_shift_hours", "tz_shift_abs"),
        59: ("travel_km",),
        60: ("getaway_day",),
        61: ("series_game_number", "games_in_series", "series_opener", "series_finale"),
        62: ("dh_game_number",),
        63: ("interleague", "division_game"),
        67: ("prev_win", "prev_margin"),
    },
    side_columns=SIDE_COLUMNS,
    game_columns=GAME_COLUMNS,
)


class SeasonFormat(NamedTuple):
    """A season's length and the places in its playoffs."""

    games: int
    division_places: int
    """Teams of each division that qualify outright."""
    wild_cards: int
    """Further teams per league."""


class TravelSettings(BaseModel):
    """Windows, priors and thresholds (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    record_games: int = 81
    min_record_games: int = 20
    one_run_prior: float = 10.0
    """Games of .500 mixed into the one-run win rate."""
    pythagorean_exponent: float = 1.83
    deadline_month: int = 8
    deadline_day: int = 1
    seller_games: float = 7.0
    buyer_games: float = 3.0


SETTINGS: Final[TravelSettings] = TravelSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def team_games_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, team) with its venue and series fields. ``counted`` is on ``g.game_pk``."""
    return f"""
        SELECT t.game_pk, CAST(g.season AS INTEGER) AS season, g.local_date,
               g.game_date AS game_start, t.team_id, t.opponent_id, t.is_home,
               t.runs_scored, t.runs_allowed, g.is_tie,
               v.venue_id, v.venue_latitude AS latitude, v.venue_longitude AS longitude,
               v.venue_time_zone AS time_zone, v.series_game_number, v.games_in_series,
               {counted} AS counted
        FROM silver.team_game t
        JOIN silver.games g USING (game_pk)
        LEFT JOIN bronze.mlb_schedule_info v USING (game_pk)
        ORDER BY g.game_date, t.game_pk, t.is_home
    """


# ---------------------------------------------------------------------------
# Pieces (pandas, each one testable on its own)
# ---------------------------------------------------------------------------
def season_format(season: int) -> SeasonFormat:
    """The format of ``season`` (2000 on): 60 games and eight playoff teams a league in 2020."""
    if season == 2020:
        return SeasonFormat(games=60, division_places=2, wild_cards=2)
    wild_cards = 1 if season <= 2011 else 2 if season <= 2021 else 3
    return SeasonFormat(games=162, division_places=1, wild_cards=wild_cards)


def divisions(team_ids: pd.Series[int], seasons: pd.Series[int]) -> pd.Series[str]:
    """Each team's division in that season: Houston was in the NL Central through 2012."""
    moved = (team_ids == HOUSTON) & (seasons <= HOUSTON_LAST_NL_SEASON)
    return team_ids.map(DIVISIONS).mask(moved, "NL Central")


def ordered(rows: pd.DataFrame) -> pd.DataFrame:
    """Team-games sorted by team, season, ``game_start``, ``game_pk`` (a fresh index)."""
    out = rows.copy()
    out["game_start"] = pd.to_datetime(out["game_start"])
    return out.sort_values(
        ["team_id", "season", "game_start", "game_pk"], kind="stable"
    ).reset_index(drop=True)


def trip_game_numbers(rows: pd.DataFrame) -> pd.Series[float]:
    """Place in the current home (or road) run: 1 for its first game. ``rows`` must be ordered."""
    keys = [rows["team_id"], rows["season"]]
    previous = rows.groupby(keys, sort=False)["is_home"].shift(1)
    new_run = previous.isna() | (previous.astype(bool) != rows["is_home"].astype(bool))
    run_id = new_run.groupby(keys, sort=False).cumsum()
    numbers = rows.groupby([rows["team_id"], rows["season"], run_id], sort=False).cumcount() + 1
    return numbers.astype(float)


def utc_offset_hours(
    game_start: pd.Series[pd.Timestamp], zones: pd.Series[str]
) -> pd.Series[float]:
    """The venue zone's UTC offset (hours) at each game's instant; Eastern wall time in, NaN if no zone."""
    eastern = pd.to_datetime(game_start).dt.tz_localize(
        "America/New_York", ambiguous="NaT", nonexistent="NaT"
    )
    utc_naive = eastern.dt.tz_convert("UTC").dt.tz_localize(None)
    offsets = pd.Series(np.nan, index=game_start.index, dtype=float)
    for zone in zones.dropna().unique():
        rows = zones.index[zones == zone]
        local_naive = eastern.loc[rows].dt.tz_convert(zone).dt.tz_localize(None)
        offsets.loc[rows] = (local_naive - utc_naive.loc[rows]).dt.total_seconds() / 3600.0
    return offsets


def wrap_hours(hours: pd.Series[float]) -> pd.Series[float]:
    """``hours`` wrapped into (-12, 12]: 16 hours west is the same rotation as 8 hours east."""
    wrapped: pd.Series[float] = hours - 24 * np.ceil((hours - 12) / 24)
    return wrapped


def great_circle_km(
    lat1: pd.Series[float], lon1: pd.Series[float], lat2: pd.Series[float], lon2: pd.Series[float]
) -> pd.Series[float]:
    """Haversine distance in kilometres between two sets of coordinates (degrees)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    d_lat, d_lon = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(d_lat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(d_lon / 2) ** 2
    distance: pd.Series[float] = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    return distance


def travel_features(rows: pd.DataFrame) -> pd.DataFrame:
    """``tz_shift_hours``, ``tz_shift_abs``, ``travel_km`` and ``getaway_day`` (rows ordered).

    The previous game is the team's previous game of the same season, whoever hosted it.
    """
    keys = [rows["team_id"], rows["season"]]
    offset = utc_offset_hours(rows["game_start"], rows["time_zone"])
    by_team = pd.DataFrame(
        {"offset": offset, "lat": rows["latitude"], "lon": rows["longitude"],
         "venue": rows["venue_id"]}
    )  # fmt: skip
    previous = by_team.groupby(keys, sort=False).shift(1)
    following = by_team.groupby(keys, sort=False).shift(-1)
    shift = wrap_hours(offset - previous["offset"])
    distance = great_circle_km(
        previous["lat"], previous["lon"], rows["latitude"], rows["longitude"]
    )
    same_venue = previous["venue"] == rows["venue_id"]
    distance = distance.where(~same_venue, 0.0).where(previous["venue"].notna())
    getaway = (following["venue"].notna() & (following["venue"] != rows["venue_id"])).astype(float)
    return pd.DataFrame(
        {
            "tz_shift_hours": shift,
            "tz_shift_abs": shift.abs(),
            "travel_km": distance,
            "getaway_day": getaway,
        }
    )


def previous_result(rows: pd.DataFrame) -> pd.DataFrame:
    """``prev_win`` and ``prev_margin`` of the team's previous counted, decided game this season."""
    decided = rows["counted"].astype(bool) & ~rows["is_tie"].astype(bool)
    margin = (rows["runs_scored"] - rows["runs_allowed"]).astype(float).where(decided)
    keys = [rows["team_id"], rows["season"]]
    last_margin = margin.groupby(keys, sort=False).shift(1).groupby(keys, sort=False).ffill()
    return pd.DataFrame(
        {"prev_win": (last_margin > 0).astype(float).where(last_margin.notna()),
         "prev_margin": last_margin}
    )  # fmt: skip


def record_features(rows: pd.DataFrame, settings: TravelSettings = SETTINGS) -> pd.DataFrame:
    """``one_run_pct_r81`` and ``pyth_resid_r81`` over the previous ``record_games`` games."""
    decided = (rows["counted"].astype(bool) & ~rows["is_tie"].astype(bool)).astype(float)
    scored = rows["runs_scored"].astype(float)
    allowed = rows["runs_allowed"].astype(float)
    one_run = ((scored - allowed).abs() == 1).astype(float) * decided
    won = (scored > allowed).astype(float) * decided
    values = pd.DataFrame(
        {
            "games": decided,
            "wins": won,
            "scored": scored * decided,
            "allowed": allowed * decided,
            "one_run": one_run,
            "one_run_wins": one_run * won,
        }
    )
    sums = lagged_window_sums(values, rows["team_id"], settings.record_games)
    enough = sums["games"] >= settings.min_record_games
    exponent = settings.pythagorean_exponent
    expected = sums["scored"] ** exponent / (
        sums["scored"] ** exponent + sums["allowed"] ** exponent
    )
    prior = settings.one_run_prior
    return pd.DataFrame(
        {
            "one_run_pct_r81": ((sums["one_run_wins"] + prior / 2) / (sums["one_run"] + prior)).where(enough),
            "pyth_resid_r81": (sums["wins"] / sums["games"] - expected).where(enough),
        }
    )  # fmt: skip


def standings(rows: pd.DataFrame, settings: TravelSettings = SETTINGS) -> pd.DataFrame:
    """Per (season, date, team): the standings at the end of the previous calendar day.

    ``win_pct_before``, ``games_back_division``, ``playoff_margin``, ``games_left``, and the
    team's ``playoff_margin`` on the first date of August (``margin_at_deadline``).
    """
    decided = rows["counted"].astype(bool) & ~rows["is_tie"].astype(bool)
    daily = pd.DataFrame(
        {
            "season": rows["season"], "team_id": rows["team_id"],
            "date": pd.to_datetime(rows["local_date"]),
            "win": ((rows["runs_scored"] > rows["runs_allowed"]) & decided).astype(float),
            "loss": ((rows["runs_scored"] < rows["runs_allowed"]) & decided).astype(float),
            "played": 1.0,
        }
    ).groupby(["season", "team_id", "date"], as_index=False).sum()  # fmt: skip
    dates = daily[["season", "date"]].drop_duplicates()
    teams = daily[["season", "team_id"]].drop_duplicates()
    grid = dates.merge(teams, on="season").merge(
        daily, on=["season", "team_id", "date"], how="left"
    ).fillna({"win": 0.0, "loss": 0.0, "played": 0.0})  # fmt: skip
    grid = grid.sort_values(["season", "team_id", "date"], kind="stable").reset_index(drop=True)
    keys = [grid["season"], grid["team_id"]]
    for column in ("win", "loss", "played"):
        grid[column] = grid.groupby(keys, sort=False)[column].cumsum()
        grid[column] = grid.groupby(keys, sort=False)[column].shift(1, fill_value=0.0)
    formats = {season: season_format(season) for season in grid["season"].unique()}
    grid = grid.join(
        pd.DataFrame.from_dict(formats, orient="index", columns=SeasonFormat._fields), on="season"
    )
    grid["division"] = divisions(grid["team_id"], grid["season"])
    grid["league"] = grid["division"].str[:2]
    grid["diff"] = grid["win"] - grid["loss"]
    grid["win_pct_before"] = (grid["win"] / (grid["win"] + grid["loss"])).where(
        (grid["win"] + grid["loss"]) > 0
    )
    grid["games_left"] = grid["games"] - grid["played"]
    order = ["season", "date", "diff", "win", "team_id"]
    grid = grid.sort_values(order, ascending=[True, True, False, False, True], kind="stable")
    in_division = grid.groupby(["season", "date", "division"], sort=False)
    place = in_division.cumcount()
    grid["qualifies"] = place < grid["division_places"]
    leader_diff = grid["diff"].where(place == 0)
    grid["games_back_division"] = (
        leader_diff.groupby([grid["season"], grid["date"], grid["division"]]).transform("max")
        - grid["diff"]
    ) / 2
    others = grid[~grid["qualifies"]].copy()
    others["rank"] = others.groupby(["season", "date", "league"], sort=False).cumcount() + 1
    last_in = others["diff"].where(others["rank"] == others["wild_cards"])
    first_out = others["diff"].where(others["rank"] == others["wild_cards"] + 1)
    line = pd.DataFrame(
        {
            "season": others["season"], "date": others["date"], "league": others["league"],
            "last_in": last_in, "first_out": first_out,
        }
    ).groupby(["season", "date", "league"], as_index=False).max()  # fmt: skip
    grid = grid.merge(line, on=["season", "date", "league"], how="left")
    grid = grid.merge(
        others[["season", "date", "team_id", "rank"]], on=["season", "date", "team_id"], how="left"
    )
    in_field = grid["qualifies"] | (grid["rank"] <= grid["wild_cards"])
    grid["playoff_margin"] = np.where(
        in_field, (grid["diff"] - grid["first_out"]) / 2, (grid["diff"] - grid["last_in"]) / 2
    )
    deadline = pd.to_datetime(
        grid["season"].astype(str) + f"-{settings.deadline_month:02d}-{settings.deadline_day:02d}"
    )
    after = grid["date"] >= deadline
    first_after = (
        grid["date"].where(after).groupby([grid["season"], grid["team_id"]]).transform("min")
    )
    anchor = grid.loc[
        after & (grid["date"] == first_after), ["season", "team_id", "playoff_margin"]
    ]
    anchor = anchor.rename(columns={"playoff_margin": "margin_at_deadline"})
    grid = grid.merge(anchor, on=["season", "team_id"], how="left")
    grid["after_deadline"] = after.to_numpy()
    return grid[
        ["season", "date", "team_id", "win_pct_before", "games_back_division", "playoff_margin",
         "games_left", "margin_at_deadline", "after_deadline"]
    ]  # fmt: skip


def deadline_flags(table: pd.DataFrame, settings: TravelSettings = SETTINGS) -> pd.DataFrame:
    """``deadline_seller`` and ``deadline_buyer`` from :func:`standings` rows (0 before August)."""
    margin = table["margin_at_deadline"]
    after = table["after_deadline"].astype(bool) & margin.notna()
    return pd.DataFrame(
        {
            "deadline_seller": (after & (margin < -settings.seller_games)).astype(float),
            "deadline_buyer": (after & (margin >= -settings.buyer_games)).astype(float),
        },
        index=table.index,
    )


def game_columns(games: pd.DataFrame) -> pd.DataFrame:
    """Per game: series, doubleheader, interleague and division flags.

    ``games`` holds one row per game: ``game_pk``, ``local_date``, ``game_start``,
    ``home_team_id``, ``away_team_id``, ``series_game_number`` and ``games_in_series``.
    """
    day = pd.to_datetime(games["local_date"])
    home_division = divisions(games["home_team_id"], day.dt.year)
    away_division = divisions(games["away_team_id"], day.dt.year)
    pair = (
        np.minimum(games["home_team_id"], games["away_team_id"]).astype(str)
        + "-"
        + np.maximum(games["home_team_id"], games["away_team_id"]).astype(str)
    )
    ranked = games.assign(_pair=pair, _day=day).sort_values(
        ["_day", "_pair", "game_start", "game_pk"], kind="stable"
    )
    size = ranked.groupby(["_day", "_pair"])["game_pk"].transform("size")
    number = ranked.groupby(["_day", "_pair"]).cumcount() + 1
    dh = pd.Series(np.where(size > 1, number, 0), index=ranked.index).reindex(games.index)
    return pd.DataFrame(
        {
            "game_pk": games["game_pk"],
            "series_game_number": games["series_game_number"].astype(float),
            "games_in_series": games["games_in_series"].astype(float),
            "series_opener": (games["series_game_number"] == 1).astype(float),
            "series_finale": (games["series_game_number"] == games["games_in_series"]).astype(float),
            "dh_game_number": dh.astype(float),
            "interleague": (home_division.str[:2] != away_division.str[:2]).astype(float),
            "division_game": (home_division == away_division).astype(float),
        }
    )  # fmt: skip


def build_frame(team_games: pd.DataFrame, settings: TravelSettings = SETTINGS) -> pd.DataFrame:
    """The table: one row per game, :data:`SPEC` columns (``game_pk`` first)."""
    rows = ordered(team_games)
    rows["trip_game_number"] = trip_game_numbers(rows)
    features = pd.concat(
        [rows, travel_features(rows), previous_result(rows), record_features(rows, settings)],
        axis=1,
    )
    table = standings(rows, settings)
    features["date"] = pd.to_datetime(features["local_date"])
    features = features.merge(
        table, on=["season", "date", "team_id"], how="left", validate="many_to_one"
    )
    features = pd.concat([features, deadline_flags(features, settings)], axis=1)
    sides = pivot_sides(features, list(SIDE_COLUMNS))
    games = (
        rows[rows["is_home"].astype(bool)]
        .merge(
            rows[~rows["is_home"].astype(bool)][["game_pk", "team_id"]].rename(
                columns={"team_id": "away_team_id"}
            ),
            on="game_pk",
        )
        .rename(columns={"team_id": "home_team_id"})
    )
    out = sides.merge(game_columns(games), on="game_pk", how="inner", validate="one_to_one")
    return out[["game_pk", *SPEC.model_columns]]


# ---------------------------------------------------------------------------
# Build and gates
# ---------------------------------------------------------------------------
def load_inputs(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The team-game rows, read on one DuckDB thread (the sums are then identical every build)."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "g.game_pk")
        return connection.execute(team_games_sql(counted)).df()
    finally:
        connection.execute(f"SET threads = {threads}")


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_schedule_travel_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT f.* FROM _schedule_travel_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_schedule_travel_frame")


class TravelReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    mean_travel_km: float
    max_tz_shift_abs: float
    divisional_share: float
    interleague_share: float
    doubleheader_game_share: float
    mean_playoff_margin_abs: float
    series_opener_share: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> TravelReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT game_pk), avg((home_travel_km + away_travel_km) / 2)
                   FILTER (WHERE g.season >= {VENUE_COORDINATES_FIRST_SEASON}),
               max(greatest(home_tz_shift_abs, away_tz_shift_abs)),
               avg(division_game), avg(interleague), avg((dh_game_number > 0)::INT),
               avg(abs(home_playoff_margin)), avg(series_opener)
        FROM {TABLE} JOIN silver.games g USING (game_pk)
        """
    ).fetchone()
    games = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None and games is not None
    return TravelReport(
        rows=int(row[0]), games=int(games[0]), duplicate_games=int(row[0]) - int(row[1]),
        mean_travel_km=float(row[2]), max_tz_shift_abs=float(row[3]), divisional_share=float(row[4]),
        interleague_share=float(row[5]), doubleheader_game_share=float(row[6]),
        mean_playoff_margin_abs=float(row[7]), series_opener_share=float(row[8]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: TravelReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("mean_travel_km", report.mean_travel_km, 300.0, 1200.0),
        range_rule("max_tz_shift_abs", report.max_tz_shift_abs, 0.0, 14.0),
        range_rule("divisional_share", report.divisional_share, 0.2, 0.5),
        range_rule("interleague_share", report.interleague_share, 0.08, 0.2),
        range_rule("doubleheader_game_share", report.doubleheader_game_share, 0.0, 0.1),
        range_rule("mean_playoff_margin_abs", report.mean_playoff_margin_abs, 0.0, 12.0),
        range_rule("series_opener_share", report.series_opener_share, 0.25, 0.45),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Schedule and travel")
        materialize(connection, build_frame(load_inputs(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Schedule and travel")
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
