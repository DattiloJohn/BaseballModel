"""``gold.strikeout_matchup_inputs``: how tonight's hitters strike out against pitchers like the starter.

Items 33 and 34 of the research list (``data/research/reports/100 potential datapoints
2026-10-25.md``), one row per start, each lag-1. The strikeout model reads them as the ``matchup``
group.

==============================  ===================================================================
item 33                         ``lineup_k_vs_velo_band``: tonight's hitters' strikeout rate against
                                pitchers in the starter's fastball-speed band, and
                                ``lineup_velo_band_k_gap`` (that minus their overall rate)
item 34                         ``lineup_k_vs_similar``: their strikeout rate against pitchers in the
                                starter's arsenal group, and ``lineup_similar_k_gap``
==============================  ===================================================================

**Velocity band.** The starter's band is his mean four-seam and sinker speed over his last
:attr:`MatchupSettings.velo_games` games before tonight (any role), cut at
:attr:`MatchupSettings.velo_edges` (under 92, 92-94, 94-96, 96 and up). In a hitter's history,
each pitcher he faced is put in the band of that pitcher's mean fastball speed in that game (a
pitcher who threw no fastball that game has no band).

**Arsenal group.** A pitcher's profile is his share of four-seamers, sinkers, cutters, sliders
(``SL``, ``ST``, ``SV``), curves (``CU``, ``KC``, ``CS``) and off-speed pitches (``CH``, ``FS``,
``FO``, ``SC``) with his mean fastball speed, over this season and the previous one, and needs at
least :attr:`MatchupSettings.min_profile_pitches` pitches. Profiles are put in
:attr:`MatchupSettings.groups_per_hand` k-means groups for each throwing hand, fitted once on the
pitcher-seasons up to :data:`FIT_LAST_SEASON` with at least :attr:`MatchupSettings.min_fit_pitches`
pitches and frozen (the graders' rule: README §4). In a hitter's history, a pitcher's group in a
game uses his pitches up to and including that game; tonight's starter's uses his pitches before
tonight only.

**Hitter rates.** Strikeouts per plate appearance over the hitter's previous
:attr:`MatchupSettings.batter_games` games: his overall rate is shrunk toward the previous season's
league rate, and his rate against a band or group toward his own overall rate, each by
:attr:`MatchupSettings.rate_prior` plate appearances. The lineup values are the slot-weighted means
over tonight's batting order (:data:`~src.strikeouts.strikeout_windows.SLOT_WEIGHTS`).

Leakage (README §4). Every hitter window ends before the game; a game finished on a later day
keeps its slot and adds nothing; the profiles and speeds labelling past opponents use games
already played. The k-means groups are fitted on full seasons up to 2021, as the Stuff+ and
tunneling scales are.

CLI
---
    python -m src.strikeouts.strikeout_matchup_inputs           # build and enforce the gates
    python -m src.strikeouts.strikeout_matchup_inputs --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.cluster import KMeans

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText, sql_in_list
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.strikeouts.strikeout_arsenal import PA_END, STRIKEOUT_EVENT
from src.strikeouts.strikeout_windows import SLOT_WEIGHTS, lagged_window_sums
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

TABLE: Final[str] = "gold.strikeout_matchup_inputs"
BUILDER_COMMAND: Final[str] = "python -m src.strikeouts.strikeout_matchup_inputs"
SOURCES: Final[tuple[str, ...]] = (
    "src/strikeouts/strikeout_matchup_inputs.py",
    "src/strikeouts/strikeout_arsenal.py",
    "src/strikeouts/strikeout_windows.py",
    "src/statcast/statcast_sql.py",
    "src/core/functions.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.pitches",
    "silver.games",
    "silver.game_boxscore",
    "silver.lineup_actual",
    FINISHED_LATER_TABLE,
)
KEY_COLUMNS: Final[tuple[str, ...]] = ("game_pk", "pitcher_id", "is_home", "season", "game_start")
INFO_COLUMNS: Final[tuple[str, ...]] = (
    "starter_fastball_speed",
    "starter_velo_band",
    "starter_group",
)
"""Kept in the table to show how each start was matched; not model inputs."""
METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "lineup_k_vs_velo_band", "lineup_velo_band_k_gap", "lineup_k_vs_similar", "lineup_similar_k_gap",
)  # fmt: skip
ITEMS: Final[dict[int, tuple[str, ...]]] = {
    33: ("lineup_k_vs_velo_band", "lineup_velo_band_k_gap"),
    34: ("lineup_k_vs_similar", "lineup_similar_k_gap"),
}
FIT_LAST_SEASON: Final[int] = 2021
"""The arsenal groups are fitted on seasons up to here (the graders' frozen seasons)."""
THROWN: Final[SqlText] = "description NOT IN ('automatic_ball', 'automatic_strike')"
PITCH_CLASSES: Final[dict[str, tuple[str, ...]]] = {
    "four_seam": ("FF",),
    "sinker": ("SI",),
    "cutter": ("FC",),
    "slider": ("SL", "ST", "SV"),
    "curve": ("CU", "KC", "CS"),
    "offspeed": ("CH", "FS", "FO", "SC"),
}
"""The profile's pitch classes; other codes (knuckleballs, eephus, unknown) count in none."""
FASTBALL: Final[tuple[str, ...]] = ("FF", "SI")
PROFILE_COLUMNS: Final[tuple[str, ...]] = (*(f"share_{name}" for name in PITCH_CLASSES), "speed")
HANDS: Final[tuple[str, ...]] = ("L", "R")


class MatchupSettings(BaseModel):
    """Bands, groups, windows and shrinkage (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    velo_edges: tuple[float, float, float] = (92.0, 94.0, 96.0)
    """Fastball-speed band edges (mph): bands 0 (under 92) to 3 (96 and up)."""
    velo_games: int = 5
    """The starter's games (any role) behind his band."""
    groups_per_hand: int = 6
    min_profile_pitches: int = 100
    """Pitches a profile needs to be put in a group."""
    min_fit_pitches: int = 500
    """Pitches a pitcher-season needs to enter the k-means fit."""
    batter_games: int = 120
    rate_prior: float = 60.0
    """Plate appearances of the prior rate mixed into a shrunk rate."""
    first_season_k_rate: float = 0.21
    """League strikeouts per plate appearance assumed before the first season (2016)."""
    random_state: int = 20261025


SETTINGS: Final[MatchupSettings] = MatchupSettings()
VELO_BANDS: Final[int] = len(SETTINGS.velo_edges) + 1


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def pitcher_games_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, pitcher): pitches by class and fastball speed. ``counted`` on ``g.game_pk``."""
    classes = ",\n               ".join(
        f"count(*) FILTER (WHERE pitch_type IN {sql_in_list(codes)} AND {THROWN}) AS n_{name}"
        for name, codes in PITCH_CLASSES.items()
    )
    fastball = sql_in_list(FASTBALL)
    return f"""
        SELECT p.game_pk, p.pitcher AS pitcher_id, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start,
               {classes},
               count(release_speed) FILTER (WHERE pitch_type IN {fastball} AND {THROWN}) AS fastballs,
               coalesce(sum(release_speed) FILTER (WHERE pitch_type IN {fastball} AND {THROWN}), 0)
                   AS fastball_speed_sum,
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        GROUP BY p.game_pk, p.pitcher, g.season, g.game_date, g.game_pk
        ORDER BY g.game_date, p.game_pk, p.pitcher
    """


def plate_appearances_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """One row per (game, hitter, pitcher): plate appearances and strikeouts."""
    return f"""
        SELECT p.game_pk, p.batter AS batter_id, p.pitcher AS pitcher_id,
               CAST(g.season AS INTEGER) AS season, g.game_date AS game_start,
               count(*) AS pa, count(*) FILTER (WHERE {STRIKEOUT_EVENT}) AS k,
               {counted} AS counted
        FROM silver.pitches p JOIN silver.games g ON g.game_pk = p.game_pk
        WHERE {PA_END}
        GROUP BY p.game_pk, p.batter, p.pitcher, g.season, g.game_date, g.game_pk
        ORDER BY g.game_date, p.game_pk, p.batter, p.pitcher
    """


def pitcher_hands_sql() -> SqlText:
    """Each pitcher's throwing hand: the one he threw with most (a tie goes to ``L``)."""
    return """
        SELECT pitcher AS pitcher_id, first(p_throws ORDER BY pitches DESC, p_throws) AS hand
        FROM (SELECT pitcher, p_throws, count(*) AS pitches FROM silver.pitches
              WHERE p_throws IS NOT NULL GROUP BY pitcher, p_throws)
        GROUP BY pitcher
    """


def starts_sql() -> SqlText:
    """Every start (box-score starters): the table's rows."""
    return """
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        )
        SELECT s.game_pk, s.pitcher_id, s.is_home, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start
        FROM starters s JOIN silver.games g USING (game_pk)
        ORDER BY g.game_date, s.game_pk, s.is_home
    """


def lineup_sql() -> SqlText:
    """The hitters each starter faces (the other side's starting lineup)."""
    return """
        WITH starters AS (
            SELECT game_pk, TRUE AS is_home, "homeSP_ID" AS pitcher_id
            FROM silver.game_boxscore WHERE "homeSP_ID" IS NOT NULL
            UNION ALL
            SELECT game_pk, FALSE, "awaySP_ID" FROM silver.game_boxscore
            WHERE "awaySP_ID" IS NOT NULL
        )
        SELECT s.game_pk, s.pitcher_id, l.batting_order, l.mlbam_id AS batter_id
        FROM starters s
        JOIN silver.lineup_actual l ON l.game_pk = s.game_pk AND l.is_home = NOT s.is_home
        ORDER BY s.game_pk, s.pitcher_id, l.batting_order
    """


# ---------------------------------------------------------------------------
# Pitcher profiles, bands and groups
# ---------------------------------------------------------------------------
def _ordered(rows: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    ordered = rows.copy()
    ordered["game_start"] = pd.to_datetime(ordered["game_start"], utc=True)
    ordered["counted"] = ordered["counted"].fillna(True).astype(bool)
    return ordered.sort_values(["game_start", "game_pk", *keys]).reset_index(drop=True)


def _ratio(numerator: pd.Series[float], denominator: pd.Series[float]) -> pd.Series[float]:
    result: pd.Series[float] = numerator / denominator.where(denominator > 0)
    return result


COUNT_COLUMNS: Final[list[str]] = [
    *(f"n_{name}" for name in PITCH_CLASSES),
    "fastballs",
    "fastball_speed_sum",
]


def profile_counts(games: pd.DataFrame, include_game: bool) -> pd.DataFrame:
    """Each pitcher-game's counts over this season and the previous one.

    ``include_game``: whether the game's own pitches are in (True when the game labels a past
    opponent; False for tonight's starter). A game finished on a later day adds nothing.
    """
    counts = games[COUNT_COLUMNS].astype(float)
    counts.loc[~games["counted"].to_numpy()] = 0.0
    pitcher, season = games["pitcher_id"], games["season"]
    if include_game:
        this_season = counts.groupby([pitcher, season], sort=False).cumsum()
    else:
        this_season = lagged_window_sums(counts, [pitcher, season], None)
    totals = counts.groupby([pitcher, season]).sum()
    previous_index = pd.MultiIndex.from_arrays([pitcher, season - 1])
    previous = totals.reindex(previous_index).fillna(0.0).to_numpy()
    return pd.DataFrame(this_season.to_numpy() + previous, columns=COUNT_COLUMNS, index=games.index)


def profiles(counts: pd.DataFrame, settings: MatchupSettings = SETTINGS) -> pd.DataFrame:
    """Class shares and fastball speed from counts; missing under the minimum pitches."""
    classed = counts[[f"n_{name}" for name in PITCH_CLASSES]].sum(axis=1)
    out = pd.DataFrame(index=counts.index)
    for name in PITCH_CLASSES:
        out[f"share_{name}"] = _ratio(counts[f"n_{name}"], classed)
    out["speed"] = _ratio(counts["fastball_speed_sum"], counts["fastballs"])
    enough = classed >= settings.min_profile_pitches
    return out.where(enough & out["speed"].notna())


class ArsenalGroups(BaseModel):
    """The frozen k-means groups: per hand, the scaling and the centres."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    means: dict[str, NDArray[np.float64]]
    scales: dict[str, NDArray[np.float64]]
    centres: dict[str, NDArray[np.float64]]


def fit_groups(
    games: pd.DataFrame, hands: pd.DataFrame, settings: MatchupSettings = SETTINGS
) -> ArsenalGroups:
    """K-means groups per hand on the pitcher-seasons up to :data:`FIT_LAST_SEASON`."""
    counted = games[games["counted"] & (games["season"] <= FIT_LAST_SEASON)]
    seasons = counted.groupby(["pitcher_id", "season"])[COUNT_COLUMNS].sum().reset_index()
    seasons = seasons.merge(hands, on="pitcher_id", how="left", validate="many_to_one")
    shaped = profiles(
        seasons, settings.model_copy(update={"min_profile_pitches": settings.min_fit_pitches})
    )
    shaped["hand"] = seasons["hand"]
    means, scales, centres = {}, {}, {}
    for hand in HANDS:
        rows = shaped[(shaped["hand"] == hand)].dropna(subset=list(PROFILE_COLUMNS))
        values = rows[list(PROFILE_COLUMNS)].to_numpy(dtype=np.float64)
        mean, scale = values.mean(axis=0), values.std(axis=0)
        model = KMeans(
            n_clusters=settings.groups_per_hand, n_init=10, random_state=settings.random_state
        ).fit((values - mean) / scale)
        # order the groups by fastball speed so the labels are stable and readable
        order = np.argsort(model.cluster_centers_[:, -1])
        means[hand], scales[hand], centres[hand] = mean, scale, model.cluster_centers_[order]
    return ArsenalGroups(means=means, scales=scales, centres=centres)


def assign_groups(
    shaped: pd.DataFrame, hand: pd.Series[str], groups: ArsenalGroups
) -> pd.Series[float]:
    """Each profile's group: 0 to k-1 for left-handers, k to 2k-1 for right-handers; NaN if none."""
    result = pd.Series(np.nan, index=shaped.index)
    for offset, name in enumerate(HANDS):
        rows = shaped[(hand == name).to_numpy()].dropna(subset=list(PROFILE_COLUMNS))
        if rows.empty:
            continue
        scaled = (rows[list(PROFILE_COLUMNS)].to_numpy(dtype=np.float64) - groups.means[name]) / (
            groups.scales[name]
        )
        distance = ((scaled[:, None, :] - groups.centres[name][None, :, :]) ** 2).sum(axis=2)
        result.loc[rows.index] = distance.argmin(axis=1) + offset * len(groups.centres[name])
    return result


def velo_band(speed: pd.Series[float], settings: MatchupSettings = SETTINGS) -> pd.Series[float]:
    """Band 0 (slowest) to 3 of each speed; NaN without one."""
    edges = np.asarray(settings.velo_edges)
    bands: pd.Series[float] = pd.Series(
        # rounded first: a mean of exactly 94.0 can come out as 93.99999999999999
        np.searchsorted(edges, speed.fillna(0.0).round(6), side="right").astype(float),
        index=speed.index,
    )
    return bands.where(speed.notna())


def label_games(
    games: pd.DataFrame, hands: pd.DataFrame, groups: ArsenalGroups, settings: MatchupSettings
) -> pd.DataFrame:
    """Each pitcher-game's band (that game's fastball speed) and group (profile through it)."""
    hand = games[["pitcher_id"]].merge(hands, on="pitcher_id", how="left")["hand"]
    speed = _ratio(games["fastball_speed_sum"].astype(float), games["fastballs"].astype(float))
    shaped = profiles(profile_counts(games, include_game=True), settings)
    return games[["game_pk", "pitcher_id"]].assign(
        band=velo_band(speed, settings).to_numpy(),
        group=assign_groups(shaped, hand, groups).to_numpy(),
    )


def starter_matching(
    games: pd.DataFrame,
    starts: pd.DataFrame,
    hands: pd.DataFrame,
    groups: ArsenalGroups,
    settings: MatchupSettings = SETTINGS,
) -> pd.DataFrame:
    """Each start's pre-game fastball speed, band and group (his games before tonight only)."""
    counts = games[["fastballs", "fastball_speed_sum"]].astype(float)
    counts.loc[~games["counted"].to_numpy()] = 0.0
    recent = lagged_window_sums(counts, games["pitcher_id"], settings.velo_games)
    speed = _ratio(recent["fastball_speed_sum"], recent["fastballs"])
    hand = games[["pitcher_id"]].merge(hands, on="pitcher_id", how="left")["hand"]
    shaped = profiles(profile_counts(games, include_game=False), settings)
    before = games[["game_pk", "pitcher_id"]].assign(
        starter_fastball_speed=speed.to_numpy(),
        starter_velo_band=velo_band(speed, settings).to_numpy(),
        starter_group=assign_groups(shaped, hand, groups).to_numpy(),
    )
    return starts.merge(before, on=["game_pk", "pitcher_id"], how="left", validate="one_to_one")


# ---------------------------------------------------------------------------
# Hitters
# ---------------------------------------------------------------------------
def batter_rates(
    plate_appearances: pd.DataFrame,
    labels: pd.DataFrame,
    settings: MatchupSettings = SETTINGS,
) -> pd.DataFrame:
    """Each hitter's shrunk strikeout rate overall, per band and per group, before each game."""
    rows = plate_appearances.merge(labels, on=["game_pk", "pitcher_id"], how="left")
    group_count = 2 * settings.groups_per_hand
    columns: dict[str, pd.Series[float]] = {
        "pa": rows["pa"].astype(float),
        "k": rows["k"].astype(float),
    }
    for band in range(VELO_BANDS):
        hit = (rows["band"] == band).astype(float)
        columns[f"pa_b{band}"], columns[f"k_b{band}"] = rows["pa"] * hit, rows["k"] * hit
    for group in range(group_count):
        hit = (rows["group"] == group).astype(float)
        columns[f"pa_g{group}"], columns[f"k_g{group}"] = rows["pa"] * hit, rows["k"] * hit
    per_pa = pd.DataFrame(columns)
    keys = ["game_pk", "batter_id", "season", "game_start", "counted"]
    per_game = pd.concat([rows[keys], per_pa], axis=1).groupby(
        ["game_pk", "batter_id"], as_index=False
    ).agg({**{c: "first" for c in ("season", "game_start", "counted")},
           **{c: "sum" for c in per_pa.columns}})  # fmt: skip
    per_game = _ordered(per_game, ["batter_id"])
    counts = per_game[list(per_pa.columns)].astype(float)
    counts.loc[~per_game["counted"].to_numpy()] = 0.0
    window = lagged_window_sums(counts, per_game["batter_id"], settings.batter_games)
    league = league_k_rate(per_game, counts, settings)
    prior = settings.rate_prior
    overall = (window["k"].fillna(0) + prior * league) / (window["pa"].fillna(0) + prior)
    rates = per_game[["game_pk", "batter_id"]].assign(overall=overall.to_numpy())
    for band in range(VELO_BANDS):
        rates[f"band_{band}"] = (
            (window[f"k_b{band}"].fillna(0) + prior * overall)
            / (window[f"pa_b{band}"].fillna(0) + prior)
        ).to_numpy()
    for group in range(group_count):
        rates[f"group_{group}"] = (
            (window[f"k_g{group}"].fillna(0) + prior * overall)
            / (window[f"pa_g{group}"].fillna(0) + prior)
        ).to_numpy()
    return rates


def league_k_rate(
    per_game: pd.DataFrame, counts: pd.DataFrame, settings: MatchupSettings
) -> pd.Series[float]:
    """The previous season's league strikeouts per plate appearance, per row (2020 skipped)."""
    totals = counts.groupby(per_game["season"])[["k", "pa"]].sum()
    seasons = sorted(totals.index)
    rate = {
        season: (
            float(totals.loc[seasons[i - 1], "k"] / totals.loc[seasons[i - 1], "pa"])
            if i
            else settings.first_season_k_rate
        )
        for i, season in enumerate(seasons)
    }
    return per_game["season"].map(rate).astype(float)


def _weighted(hitters: pd.DataFrame, values: pd.Series[float], rows: int) -> pd.Series[float]:
    """Slot-weighted mean of ``values`` over each start's hitters with a value (NaN if none)."""
    known = values.notna()
    frame = pd.DataFrame(
        {"row": hitters["row"][known], "value": (values * hitters["weight"])[known],
         "weight": hitters["weight"][known]}
    )  # fmt: skip
    summed = frame.groupby("row")[["value", "weight"]].sum()
    return _ratio(summed["value"], summed["weight"]).reindex(range(rows))


def lineup_matchups(
    starters: pd.DataFrame, lineups: pd.DataFrame, rates: pd.DataFrame
) -> pd.DataFrame:
    """The four metrics of every start (``starters`` from :func:`starter_matching`)."""
    keyed = starters[["game_pk", "pitcher_id", "starter_velo_band", "starter_group"]].assign(
        row=np.arange(len(starters))
    )
    hitters = lineups.merge(keyed, on=["game_pk", "pitcher_id"], how="inner")
    hitters = hitters.merge(rates, on=["game_pk", "batter_id"], how="left", validate="many_to_one")
    hitters["weight"] = hitters["batting_order"].map(dict(enumerate(SLOT_WEIGHTS, start=1)))
    hitters["weight"] = hitters["weight"].fillna(0.0)
    hitters = hitters.reset_index(drop=True)

    def pick(prefix: str, column: str) -> pd.Series[float]:
        picked = pd.Series(np.nan, index=hitters.index)
        for value in hitters[column].dropna().unique():
            mask = hitters[column] == value
            picked[mask] = hitters.loc[mask, f"{prefix}_{int(value)}"]
        return picked

    count = len(starters)
    overall = _weighted(hitters, hitters["overall"], count)
    out = pd.DataFrame(index=range(count))
    band = _weighted(hitters, pick("band", "starter_velo_band"), count)
    similar = _weighted(hitters, pick("group", "starter_group"), count)
    out["lineup_k_vs_velo_band"] = band
    out["lineup_velo_band_k_gap"] = band - overall
    out["lineup_k_vs_similar"] = similar
    out["lineup_similar_k_gap"] = similar - overall
    out.index = starters.index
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


class MatchupInputs(BaseModel):
    """The raw rows the table is built from, read once."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    pitcher_games: pd.DataFrame
    plate_appearances: pd.DataFrame
    hands: pd.DataFrame
    starts: pd.DataFrame
    lineups: pd.DataFrame


def load_inputs(connection: duckdb.DuckDBPyConnection) -> MatchupInputs:
    """Read the raw rows on one DuckDB thread (float sums are then bit-identical every build)."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "g.game_pk")
        return MatchupInputs(
            pitcher_games=connection.execute(pitcher_games_sql(counted)).df(),
            plate_appearances=connection.execute(plate_appearances_sql(counted)).df(),
            hands=connection.execute(pitcher_hands_sql()).df(),
            starts=connection.execute(starts_sql()).df(),
            lineups=connection.execute(lineup_sql()).df(),
        )
    finally:
        connection.execute(f"SET threads = {threads}")


def build_frame(inputs: MatchupInputs, settings: MatchupSettings = SETTINGS) -> pd.DataFrame:
    """The table: one row per start, :data:`KEY_COLUMNS`, :data:`INFO_COLUMNS`, :data:`METRIC_COLUMNS`."""
    games = _ordered(inputs.pitcher_games, ["pitcher_id"])
    groups = fit_groups(games, inputs.hands, settings)
    labels = label_games(games, inputs.hands, groups, settings)
    rates = batter_rates(inputs.plate_appearances, labels, settings)
    starters = starter_matching(games, inputs.starts, inputs.hands, groups, settings)
    frame = pd.concat([starters, lineup_matchups(starters, inputs.lineups, rates)], axis=1)
    frame["game_start"] = wall_clock(frame["game_start"])
    return frame[[*KEY_COLUMNS, *INFO_COLUMNS, *METRIC_COLUMNS]]


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_matchup_inputs_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT * FROM _matchup_inputs_frame ORDER BY game_start, game_pk, is_home",
        )
    finally:
        connection.unregister("_matchup_inputs_frame")


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class MatchupInputsReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    starts: int
    duplicate_starts: int
    banded_share: float
    grouped_share: float
    mean_k_vs_band: float
    mean_k_vs_similar: float
    mean_band_gap: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> MatchupInputsReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT (game_pk, pitcher_id)),
               avg((starter_velo_band IS NOT NULL)::INT) FILTER (WHERE g.season >= {PITCHES_FIRST_SEASON}),
               avg((starter_group IS NOT NULL)::INT) FILTER (WHERE g.season >= {PITCHES_FIRST_SEASON}),
               avg(lineup_k_vs_velo_band), avg(lineup_k_vs_similar), avg(lineup_velo_band_k_gap)
        FROM {TABLE} JOIN silver.games g USING (game_pk)
        """
    ).fetchone()
    starts = connection.execute(
        'SELECT count("homeSP_ID") + count("awaySP_ID") FROM silver.game_boxscore'
    ).fetchone()
    assert row is not None and starts is not None
    return MatchupInputsReport(
        rows=int(row[0]),
        starts=int(starts[0]),
        duplicate_starts=int(row[0]) - int(row[1]),
        banded_share=float(row[2]),
        grouped_share=float(row[3]),
        mean_k_vs_band=float(row[4]),
        mean_k_vs_similar=float(row[5]),
        mean_band_gap=float(row[6]),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: MatchupInputsReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_starts", report.rows - report.starts, 0, 0),
        range_rule("duplicate_starts", report.duplicate_starts, 0, 0),
        range_rule("banded_share", report.banded_share, 0.9, 1.0),
        range_rule("grouped_share", report.grouped_share, 0.85, 1.0),
        range_rule("mean_k_vs_band", report.mean_k_vs_band, 0.15, 0.30),
        range_rule("mean_k_vs_similar", report.mean_k_vs_similar, 0.15, 0.30),
        range_rule("mean_band_gap", report.mean_band_gap, -0.03, 0.03),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Strikeout matchup inputs")
        materialize(connection, build_frame(load_inputs(connection)))
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Strikeout matchup inputs")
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
