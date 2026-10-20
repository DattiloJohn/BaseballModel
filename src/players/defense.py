"""Catcher framing and team defence, from earlier games only.

==============================  ====================================================
Table                           Grain and content
==============================  ====================================================
``gold.catcher_framing_game``   one row per (game, fielding side, catcher): taken
                                pitches he caught, called and expected strikes and
                                the league-adjusted residual (the game's own facts),
                                and his pre-game framing score
``gold.fielding_responsibility`` one row per (batted-ball type, spray-angle bin,
                                position): the share of outs that position made
                                (seasons ≤ 2021, frozen)
``gold.fielder_defense_game``   one row per (game, fielding side, fielder): chances
                                and outs above expected he was responsible for (the
                                game's own facts), and his pre-game rating
``gold.defense_game``           one row per (game, side): the starting catcher's and
                                the eight starting fielders' pre-game values, and
                                the team's own pre-game defence
==============================  ====================================================

Framing
-------
Every taken pitch (called strike, ball or blocked ball) gets the frozen expected-strike
probability of :mod:`src.features.umpire` (location, zone height, hands and count; LightGBM
fit on seasons ≤ 2021). Its residual, called strike minus that probability, minus the league's
mean residual on earlier dates of the season (the umpire module's league adjustment, which
removes the league-wide drift), is credited to the catcher (``fielder_2``). A catcher's
*framing score* before a game is his recency-weighted residual per 100 taken pitches over
earlier games, shrunk toward 0 (:attr:`DefenseSettings.catcher`). Positive = more strikes than
expected. The umpire and the pitcher are not separated out: over many games each catcher sees
many of both.

Defence
-------
A *ball in play* is a batted ball other than a home run with a Statcast expected batting
average (xBA) and a spray direction (sacrifices have no xBA). It is *converted* when it is
neither a hit nor an error. Its *outs above expected* is ``converted - (1 - xBA)``, minus the
frozen offset of its batted-ball type and spray bin (the bin's mean on seasons ≤ 2021 minus its
type's: xBA misjudges hard grounders down the third-base line more than balls up the middle, which
would otherwise be charged to the third basemen), and minus two adjustments from earlier games only:

* the league's mean for its batted-ball type on earlier dates of the season, shrunk toward the
  previous season's (fly balls are converted more often than xBA says, ground balls less);
* its park's mean residual over every earlier game there, shrunk toward 0 by a pseudo-count
  fitted on seasons ≤ 2021 (Coors Field and Fenway Park cost fielders about 3 and 2 outs per
  100 balls in play). The home team's own fielders are in that mean too.

*Responsibility.* Statcast's ``hit_location`` names the fielder who first touched the ball, so
a ground-ball single through the hole is charged to an outfielder. Responsibility instead comes
from where the outs are made: for each batted-ball type and 5° spray-angle bin, each position's
share of the outs (seasons ≤ 2021). Every ball in play splits its chance and its outs above
expected among positions 3–9 by those shares, credited to the fielders at those positions on
that pitch (``fielder_3`` … ``fielder_9``). The pitcher's and catcher's shares are not credited.
Before 2023 infield shifts moved fielders away from their usual angles, which this ignores.

A fielder's *rating* before a game is his recency-weighted outs above expected per 100 chances
over earlier games (all positions together), shrunk toward 0 (:attr:`DefenseSettings.fielder`).
A team's *own defence* is the same over every ball in play it fielded, whoever fielded it
(:attr:`DefenseSettings.team`).

Game columns
------------
For each side (the team in the field when the other side bats):

``def_framing_strikes``   the starting catcher's framing score × the league's taken pitches per
                          team-game / 100: extra strikes per game.
``def_lineup_outs``       the sum over positions 3–9 of the starting fielder's rating × the
                          league's chances per team-game at that position / 100: outs above
                          expected per game from tonight's fielders.
``def_team_outs``         the team's own defence × the league's balls in play per team-game / 100.

The league rates are from seasons ≤ 2021. Home minus away is ``<column>_diff``; positive
favours the home team.

Leakage: every value for a game comes from games that started earlier (ordered by first pitch,
then ``game_pk``); league adjustments use earlier dates. A game finished on a later day (suspended
and resumed: :func:`finished_later_sql`, the totals model's rule) adds nothing to any history or
adjustment, because Statcast files its resumed innings under the day it started; it still gets
its own pre-game values. The expected-strike model, the
responsibility shares, the park pseudo-count and the league rates are fitted on seasons ≤ 2021
and frozen, like the graders.

CLI
---
    python -m src.players.defense            # build the four tables and run the gates
    python -m src.players.defense --report   # print the gates (read-only)
    python -m src.players.defense --tune     # recency sweep on seasons 2017-2021 (read-only)
"""

from __future__ import annotations

import argparse
import sys
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.core.sql_helpers import SqlText, fetch_count, fetch_optional_float, table_exists
from src.features.umpire import (
    TAKEN_DESCRIPTIONS,
    expected_strikes,
    game_call_totals,
    league_adjustment,
    shrinkage_from_groups,
)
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
    "src/players/defense.py",
    "src/features/umpire.py",
    "src/core/lightgbm_params.py",
    "src/core/sql_helpers.py",
    "src/retrosheet/config.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.players.defense"
FRAMING_TABLE: Final[str] = "gold.catcher_framing_game"
RESPONSIBILITY_TABLE: Final[str] = "gold.fielding_responsibility"
FIELDER_TABLE: Final[str] = "gold.fielder_defense_game"
GAME_TABLE: Final[str] = "gold.defense_game"

FIELD_POSITIONS: Final[tuple[int, ...]] = (3, 4, 5, 6, 7, 8, 9)
"""Positions credited with balls in play: first base through right field."""
BATTED_BALL_TYPES: Final[tuple[str, ...]] = ("ground_ball", "line_drive", "fly_ball", "popup")
HIT_EVENTS: Final[tuple[str, ...]] = ("single", "double", "triple")
ERROR_EVENTS: Final[tuple[str, ...]] = ("field_error",)

GAME_PARK_OVERRIDES: Final[dict[int, str]] = {
    492302: "MIL06",
    492317: "MIL06",
    492332: "MIL06",
    632208: "ANA01",
    662412: "DET05",
}
"""Games away from the listed home park that the crosswalk cannot match. The same facts as
:data:`src.totals.total_features.GAME_PARK_OVERRIDES` (a test keeps them equal); not imported,
so this table does not depend on the totals model's modules."""
SEASON_PARK_OVERRIDES: Final[dict[tuple[int, int], str]] = {(139, 2026): "STP01"}
"""Home parks for seasons without a Retrosheet file that differ from the team's last park (the
Rays back at Tropicana Field in 2026); equal to the totals model's copy (tested)."""


PLAYED_STATUSES_SQL: Final[str] = "'Completed Early', 'Final'"
"""``bronze.mlb_first_pitch`` statuses of a played game; equal to
:data:`src.odds.odds_api.close.PLAYED_SQL` (tested), not imported for the same reason as the parks."""
COUNTED: Final[str] = "counted"
"""Boolean column: False for a game finished on a later day, which adds nothing to histories."""


class Recency(BaseModel):
    """Recency weighting and shrinkage of a pre-game score."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    half_life_days: float | None
    """Age (days) at which an earlier game counts half; ``None`` weights all equally."""
    prior: float
    """Pseudo-observations (taken pitches or chances) at 0 mixed into the weighted history."""


class DefenseSettings(BaseModel):
    """The recency choices (tuned on 2017-2021 with ``--tune``) and the binning."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    catcher: Recency = Recency(half_life_days=60.0, prior=500.0)
    """``--tune`` (taken-pitch-weighted squared error of each catcher-game's residual per 100
    against the pre-game score, seasons 2017-2021; slope 1 = calibrated): 60 days / 500 pitches
    11.344 (slope 1.00), 45 / 500 11.346 (1.01), 90 / 500 11.354 (0.98), 180 / 500 11.402
    (0.94), 730 / 2,000 11.547 (1.01), career-equal / 1,000 11.614 (0.81). The short half-life
    says the residual follows what changes within a season (the pitching staff, the park's
    tracking), not only a stable skill."""
    fielder: Recency = Recency(half_life_days=365.0, prior=400.0)
    """``--tune`` (chance-weighted, per 100 chances): 365 days / 400 chances 287.773 (slope 1.03),
    730 / 400 287.781 (0.92), 1,095 / 400 287.802 (0.87), 365 / 800 287.857 (1.56),
    career-equal / 800 287.846 (1.02), career-equal / 100 288.388 (0.51)."""
    team: Recency = Recency(half_life_days=180.0, prior=2_000.0)
    """``--tune`` (per 100 balls in play): 180 days / 2,000 balls 59.088 (slope 0.97), 90 / 2,000
    59.098 (1.02), 180 / 4,000 59.101 (1.41), career-equal / 1,000 59.255 (0.53)."""
    league_prior_pitches: float = 20_000.0
    """As the umpire module's: the previous season's mean mixed into the season to date."""
    league_prior_balls: float = 2_000.0
    """Balls in play of a type at the previous season's mean mixed into the season to date."""
    angle_bin_degrees: float = 5.0
    max_angle_degrees: float = 45.0
    """Spray angles are clipped to ±this before binning (foul-line balls join the last bin)."""


SETTINGS: Final[DefenseSettings] = DefenseSettings()

SIDE_COLUMNS: Final[tuple[str, ...]] = ("def_framing_strikes", "def_lineup_outs", "def_team_outs")


def difference_columns(columns: tuple[str, ...]) -> tuple[str, ...]:
    """Home-minus-away names of ``columns``."""
    return tuple(f"{column}_diff" for column in columns)


MODEL_COLUMNS: Final[tuple[str, ...]] = difference_columns(SIDE_COLUMNS)
"""The only columns an experiment may read from :data:`GAME_TABLE` (via :func:`load_game_features`)."""
DefenseGroup: TypeAlias = Literal["framing", "lineup", "team"]
GROUP_COLUMNS: Final[dict[DefenseGroup, tuple[str, ...]]] = {
    "framing": ("def_framing_strikes_diff",),
    "lineup": ("def_lineup_outs_diff",),
    "team": ("def_team_outs_diff",),
}


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------
def recency_scores(
    rows: pd.DataFrame, key: str, value: str, weight: str, recency: Recency
) -> pd.DataFrame:
    """Each row's pre-game score from the same ``key``'s earlier rows only.

    Rows are ordered by ``start_time`` then ``game_pk`` within ``key``. An earlier row counts
    ``0.5 ** (days since it / half_life_days)``; the score is ``100 × weighted value /
    (weighted weight + prior)``. A row whose :data:`COUNTED` column is False (when present) is
    scored but adds nothing. Returns ``prior_rows``, ``prior_weight`` (unweighted sum) and
    ``score``, indexed like ``rows``; rows without a key get ``NaN``.
    """
    keyed = rows[rows[key].notna()].sort_values([key, "start_time", "game_pk"], kind="stable")
    counted = counted_mask(keyed)
    values = keyed[value].fillna(0.0).to_numpy(dtype=float) * counted
    weights = keyed[weight].fillna(0.0).to_numpy(dtype=float) * counted
    days = (
        (keyed["start_time"] - pd.Timestamp("2000-01-01")).dt.total_seconds() / 86_400
    ).to_numpy()
    keys = keyed[key].to_numpy()
    count = len(keyed)
    prior_rows, prior_weight, scores = np.zeros(count), np.zeros(count), np.zeros(count)
    weighted_value = weighted_weight = raw_weight = 0.0
    rows_seen = 0
    for row in range(count):
        if row == 0 or keys[row] != keys[row - 1]:  # a new key: no history yet
            weighted_value = weighted_weight = raw_weight = 0.0
            rows_seen = 0
        elif recency.half_life_days is not None:
            decay = 0.5 ** ((days[row] - days[row - 1]) / recency.half_life_days)
            weighted_value *= decay
            weighted_weight *= decay
        # the score before this row uses only the key's earlier rows
        prior_rows[row], prior_weight[row] = rows_seen, raw_weight
        scores[row] = 100 * weighted_value / (weighted_weight + recency.prior)
        weighted_value += values[row]
        weighted_weight += weights[row]
        raw_weight += weights[row]
        rows_seen += 1
    result = pd.DataFrame(
        {"prior_rows": prior_rows, "prior_weight": prior_weight, "score": scores},
        index=keyed.index,
    )
    return result.reindex(rows.index)


def counted_mask(rows: pd.DataFrame) -> NDArray[np.float64]:
    """1.0 for rows that count toward histories, 0.0 for games finished on a later day."""
    if COUNTED not in rows:
        return np.ones(len(rows))
    return rows[COUNTED].to_numpy(dtype=float)


def earlier_dates_mean(
    rows: pd.DataFrame, group: str, value: str, weight: str, prior_weight: float
) -> pd.Series[float]:
    """Each row's ``group`` mean of ``value`` per ``weight`` on earlier dates of its season.

    The season-to-date sums over dates before the row's date, with ``prior_weight`` of the
    previous season's mean for the group (0 for its first season) mixed in. Rows whose
    :data:`COUNTED` column is False add nothing.
    """
    counted = counted_mask(rows)
    sums = pd.DataFrame(
        {value: rows[value] * counted, weight: rows[weight] * counted},
        index=rows.index,
    )
    keys = [rows[group], rows["season"], rows["local_date"]]
    by_date = sums.groupby(keys, sort=True)[[value, weight]].sum()
    season_level = [group, "season"]
    earlier = by_date.groupby(level=season_level).shift(1, fill_value=0)
    earlier = earlier.groupby(level=season_level).cumsum()
    season_totals = by_date.groupby(level=season_level).sum()
    season_means = season_totals[value] / season_totals[weight]
    previous_mean = season_means.groupby(level=group).shift(1).fillna(0.0)
    previous = previous_mean.reindex(earlier.index.droplevel("local_date")).to_numpy()
    means = (earlier[value] + prior_weight * previous) / (earlier[weight] + prior_weight)
    lookup = pd.MultiIndex.from_frame(rows[[group, "season", "local_date"]])
    return pd.Series(means.reindex(lookup).to_numpy(), index=rows.index)


def finished_later_sql() -> SqlText:
    """Games finished on a later day (the totals model's rule).

    Retrosheet's ``suspended`` games, and games ``bronze.mlb_first_pitch`` lists as played on
    more than one date (2024 on; it covers 2026, which has no Retrosheet file yet).
    """
    return f"""
        SELECT x.mlb_gamepk AS game_pk
        FROM bronze.retro_games r
        JOIN silver.game_crosswalk x USING (retrosheet_game_id)
        WHERE r.game_status = 'suspended' AND x.mlb_gamepk IS NOT NULL
        UNION
        SELECT game_pk FROM bronze.mlb_first_pitch
        WHERE status IN ({PLAYED_STATUSES_SQL})
        GROUP BY game_pk HAVING count(DISTINCT local_date) > 1
    """


def with_counted(rows: pd.DataFrame, finished_later: set[int]) -> pd.DataFrame:
    """``rows`` with :data:`COUNTED` (False for games in ``finished_later``)."""
    return rows.assign(**{COUNTED: ~rows["game_pk"].isin(finished_later)})


def lineup_sql() -> SqlText:
    """The starting fielders (positions 2-9) of both lineups, with each game's time."""
    return """
        SELECT l.game_pk, l.is_home, l.mlbam_id AS player_id, l.fielding_pos,
               CAST(g.season AS INTEGER) AS season, g.local_date, g.game_date AS start_time
        FROM silver.lineup_actual l
        JOIN silver.games g USING (game_pk)
        WHERE l.fielding_pos BETWEEN 2 AND 9
    """


def with_starters(
    rows: pd.DataFrame, starters: pd.DataFrame, player: str, columns: tuple[str, ...]
) -> pd.DataFrame:
    """``rows`` plus a zero row for every starter who has none in his game, and ``is_starter``."""
    keyed = starters.rename(columns={"player_id": player})
    keys = ["game_pk", "is_home", player]
    merged = rows.merge(keyed[[*keys, "fielding_pos"]], on=keys, how="outer", indicator=True)
    missing = merged["_merge"] == "right_only"
    times = keyed.drop_duplicates("game_pk").set_index("game_pk")[
        ["season", "local_date", "start_time"]
    ]
    for column in ("season", "local_date", "start_time"):
        merged.loc[missing, column] = merged.loc[missing, "game_pk"].map(times[column])
    merged[list(columns)] = merged[list(columns)].fillna(0.0)
    merged["is_starter"] = merged["_merge"] != "left_only"
    merged["season"] = merged["season"].astype(int)
    return merged.drop(columns="_merge")


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------
def taken_pitches_sql() -> SqlText:
    """Every judged pitch with a location, the catcher and the fielding side.

    The rows and their order are the umpire module's, so the expected-strike model is the same fit.
    """
    descriptions = ", ".join(f"'{description}'" for description in TAKEN_DESCRIPTIONS)
    return f"""
        SELECT p.game_pk, g.season, g.local_date, g.game_date AS start_time,
               p.inning_topbot = 'Top' AS is_home, p.fielder_2 AS catcher_id,
               CAST(p.description = 'called_strike' AS INTEGER) AS called_strike,
               p.plate_x,
               (p.plate_z - p.sz_bot) / (p.sz_top - p.sz_bot) AS zone_height,
               CAST(p.stand = 'R' AS INTEGER) AS right_handed_batter,
               CAST(p.p_throws = 'R' AS INTEGER) AS right_handed_pitcher,
               p.balls, p.strikes
        FROM silver.pitches p
        JOIN silver.games g USING (game_pk)
        WHERE p.description IN ({descriptions})
          AND p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL AND p.sz_top > p.sz_bot
        ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number
    """


FRAMING_SUMS: Final[tuple[str, ...]] = (
    "taken_pitches", "called_strikes", "expected_strikes", "adjusted_residual",
)  # fmt: skip


def framing_rows(
    pitches: pd.DataFrame,
    starters: pd.DataFrame,
    finished_later: set[int],
    settings: DefenseSettings = SETTINGS,
) -> pd.DataFrame:
    """Catcher-game rows with their post-game residual (``pitches`` from :func:`taken_pitches_sql`).

    The league adjustment leaves out games in ``finished_later``.
    """
    pitches = pitches.assign(expected_strike=expected_strikes(pitches))
    games = game_call_totals(pitches, pitches["expected_strike"]).merge(
        pitches.drop_duplicates("game_pk")[["game_pk", "season", "local_date"]], on="game_pk"
    )
    late = games["game_pk"].isin(finished_later)
    counted_games = games.copy()
    counted_games.loc[late, ["taken_pitches", "called_strikes", "expected_strikes"]] = 0
    games["league_adjustment"] = league_adjustment(counted_games, settings.league_prior_pitches)
    pitches = pitches.merge(games[["game_pk", "league_adjustment"]], on="game_pk")
    pitches["adjusted_residual"] = (
        pitches["called_strike"] - pitches["expected_strike"] - pitches["league_adjustment"]
    )
    rows = (
        pitches.groupby(["game_pk", "is_home", "catcher_id"], sort=False)
        .agg(
            season=("season", "first"),
            local_date=("local_date", "first"),
            start_time=("start_time", "first"),
            taken_pitches=("called_strike", "size"),
            called_strikes=("called_strike", "sum"),
            expected_strikes=("expected_strike", "sum"),
            league_adjustment=("league_adjustment", "first"),
            adjusted_residual=("adjusted_residual", "sum"),
        )
        .reset_index()
    )
    rows["taken_pitches"] = rows["taken_pitches"].astype(float)
    rows["called_strikes"] = rows["called_strikes"].astype(float)
    catchers = starters[starters["fielding_pos"] == 2]
    return with_counted(with_starters(rows, catchers, "catcher_id", FRAMING_SUMS), finished_later)


# ---------------------------------------------------------------------------
# Defence
# ---------------------------------------------------------------------------
def park_sql() -> SqlText:
    """Every game with its Retrosheet park (``NULL`` where unmatched or not yet published)."""
    return """
        SELECT g.game_pk, CAST(g.season AS INTEGER) AS season, g.home_team_id, r.park_id
        FROM silver.games g
        LEFT JOIN silver.game_crosswalk x ON x.mlb_gamepk = g.game_pk
        LEFT JOIN bronze.retro_games r ON r.retrosheet_game_id = x.retrosheet_game_id
    """


def park_keys(games: pd.DataFrame) -> pd.Series[str]:
    """Each game's park: Retrosheet's, else the override, else the home team's latest park.

    The latest park is the one the home team played most home games in during its latest
    earlier season with parks (``team-<id>`` when it has none).
    """
    parks = games["park_id"].where(
        games["park_id"].notna(), games["game_pk"].map(GAME_PARK_OVERRIDES)
    )
    known = games.assign(park_id=parks)[parks.notna()]
    usual = known.groupby(["home_team_id", "season"])["park_id"].agg(
        lambda found: found.value_counts().index[0]
    )
    keys = parks.astype("object").copy()
    for position in np.flatnonzero(parks.isna().to_numpy()):
        team, season = (
            int(games["home_team_id"].iloc[position]),
            int(games["season"].iloc[position]),
        )
        override = SEASON_PARK_OVERRIDES.get((team, season))
        earlier = [s for (t, s) in usual.index if t == team and s < season]
        latest = usual[(team, max(earlier))] if earlier else f"team-{team}"
        keys.iloc[position] = override if override is not None else latest
    return keys.astype(str)


def balls_in_play_sql(settings: DefenseSettings = SETTINGS) -> SqlText:
    """Every ball in play with its spray bin, conversion, xBA and the fielders on the field."""
    limit, width = settings.max_angle_degrees, settings.angle_bin_degrees
    hits = ", ".join(f"'{event}'" for event in HIT_EVENTS)
    errors = ", ".join(f"'{event}'" for event in ERROR_EVENTS)
    types = ", ".join(f"'{kind}'" for kind in BATTED_BALL_TYPES)
    fielders = ", ".join(f"p.fielder_{position}" for position in FIELD_POSITIONS)
    return f"""
        SELECT p.game_pk, CAST(g.season AS INTEGER) AS season, g.local_date,
               g.game_date AS start_time,
               p.inning_topbot = 'Top' AS is_home,
               CASE WHEN p.inning_topbot = 'Top' THEN g.home_team_id ELSE g.away_team_id END
                   AS team_id,
               p.bb_type,
               CAST(floor(least(greatest(
                   degrees(atan2(p.hc_x - 125.42, 198.27 - p.hc_y)), -{limit}), {limit} - 1e-9)
                   / {width}) * {width} AS DOUBLE) AS angle_bin,
               CAST(p.events NOT IN ({hits}, {errors}) AS DOUBLE) AS converted,
               1 - p.estimated_ba_using_speedangle AS expected_converted,
               p.hit_location, {fielders}
        FROM silver.pitches p
        JOIN silver.games g USING (game_pk)
        WHERE p.type = 'X' AND p.events <> 'home_run' AND p.bb_type IN ({types})
          AND p.estimated_ba_using_speedangle IS NOT NULL
          AND p.hc_x IS NOT NULL AND p.hc_y IS NOT NULL
        ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number
    """


def responsibility_shares(balls: pd.DataFrame) -> pd.DataFrame:
    """Each position's share of the outs per (batted-ball type, angle bin), seasons ≤ 2021.

    Positions 1-9 share each bin; only :data:`FIELD_POSITIONS` are credited later.
    """
    outs = balls[
        (balls["season"] <= GRADER_LAST_TRAINING_SEASON)
        & (balls["converted"] == 1)
        & balls["hit_location"].between(1, 9)
    ]
    counts = outs.groupby(["bb_type", "angle_bin", "hit_location"]).size().rename("outs")
    shares = counts / counts.groupby(level=["bb_type", "angle_bin"]).transform("sum")
    frame = shares.rename("share").reset_index().rename(columns={"hit_location": "position"})
    frame["position"] = frame["position"].astype(int)
    frame["bin_outs"] = counts.groupby(level=["bb_type", "angle_bin"]).transform("sum").to_numpy()
    return frame.merge(bin_offsets(balls), on=["bb_type", "angle_bin"], how="left")


def bin_offsets(balls: pd.DataFrame) -> pd.DataFrame:
    """Each (batted-ball type, angle bin)'s mean ``converted - (1 - xBA)`` minus its type's, ≤ 2021.

    xBA misjudges some parts of the field more than others (hard grounders down the third-base
    line become hits more often than it says), which would otherwise be charged to whoever plays
    there. Frozen on the training seasons like the shares.
    """
    training = balls[balls["season"] <= GRADER_LAST_TRAINING_SEASON]
    oae = training["converted"] - training["expected_converted"]
    by_bin = oae.groupby([training["bb_type"], training["angle_bin"]]).mean()
    by_type = oae.groupby(training["bb_type"]).mean()
    offsets = by_bin - by_type.reindex(by_bin.index.get_level_values("bb_type")).to_numpy()
    return offsets.rename("bin_offset").reset_index()


def adjusted_balls(
    balls: pd.DataFrame,
    parks: pd.Series[str],
    shares: pd.DataFrame,
    settings: DefenseSettings = SETTINGS,
) -> pd.DataFrame:
    """``balls`` with ``oae`` (raw), the bin, league and park adjustments and ``adjusted_oae``.

    ``parks`` maps ``game_pk`` to its park key; ``shares`` (:func:`responsibility_shares`)
    carries each bin's frozen ``bin_offset``.
    """
    offsets = shares.drop_duplicates(["bb_type", "angle_bin"])[
        ["bb_type", "angle_bin", "bin_offset"]
    ]
    balls = balls.merge(offsets, on=["bb_type", "angle_bin"], how="left")
    balls["bin_offset"] = balls["bin_offset"].fillna(0.0)
    balls = balls.assign(
        oae=balls["converted"] - balls["expected_converted"] - balls["bin_offset"], one=1.0
    )
    balls["league_adjustment"] = earlier_dates_mean(
        balls, "bb_type", "oae", "one", settings.league_prior_balls
    )
    balls["park"] = balls["game_pk"].map(parks)
    balls["league_residual"] = balls["oae"] - balls["league_adjustment"]
    park_games = (
        balls.groupby(["park", "game_pk"], sort=False)
        .agg(
            season=("season", "first"),
            start_time=("start_time", "first"),
            residual=("league_residual", "sum"),
            balls=("one", "sum"),
            variance=("expected_converted", lambda p: float((p * (1 - p)).sum())),
        )
        .reset_index()
    )
    park_games[COUNTED] = (
        balls.groupby(["park", "game_pk"], sort=False)[COUNTED].first().to_numpy()
        if COUNTED in balls
        else True
    )
    training = park_games[park_games["season"] <= GRADER_LAST_TRAINING_SEASON]
    by_park_season = training.groupby(["park", "season"])[["residual", "balls", "variance"]].sum()
    shrinkage = shrinkage_from_groups(
        by_park_season["residual"], by_park_season["balls"], by_park_season["variance"]
    )
    effects = recency_scores(
        park_games,
        "park",
        "residual",
        "balls",
        Recency(half_life_days=None, prior=shrinkage.pseudo_count),
    )
    park_games["park_adjustment"] = effects["score"] / 100
    balls = balls.merge(park_games[["game_pk", "park_adjustment"]], on="game_pk", how="left")
    balls["adjusted_oae"] = balls["league_residual"] - balls["park_adjustment"]
    balls.attrs["park_pseudo_balls"] = shrinkage.pseudo_count
    return balls.drop(columns="one")


def credited_rows(balls: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Per (game, fielding side, fielder): chances and outs above expected he was responsible for."""
    keys = [
        "game_pk",
        "is_home",
        "season",
        "local_date",
        "start_time",
        "bb_type",
        "angle_bin",
        "adjusted_oae",
    ]
    long = balls[keys + [f"fielder_{p}" for p in FIELD_POSITIONS]].melt(
        id_vars=keys, var_name="position", value_name="fielder_id"
    )
    long["position"] = long["position"].str.removeprefix("fielder_").astype(int)
    long = long.merge(
        shares[["bb_type", "angle_bin", "position", "share"]],
        on=["bb_type", "angle_bin", "position"],
    )
    long["oae_share"] = long["share"] * long["adjusted_oae"]
    return (
        long.groupby(["game_pk", "is_home", "fielder_id"], sort=False)
        .agg(
            season=("season", "first"),
            local_date=("local_date", "first"),
            start_time=("start_time", "first"),
            chances=("share", "sum"),
            outs_above_expected=("oae_share", "sum"),
        )
        .reset_index()
    )


def team_rows(balls: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Per (game, fielding side): the team, its balls in play and outs above expected.

    Every side of ``games`` gets a row (zero balls in play when none were tracked).
    """
    played = (
        balls.groupby(["game_pk", "is_home"], sort=False)
        .agg(balls_in_play=("adjusted_oae", "size"), outs_above_expected=("adjusted_oae", "sum"))
        .reset_index()
    )
    sides = pd.concat(
        [
            games.assign(is_home=True, team_id=games["home_team_id"]),
            games.assign(is_home=False, team_id=games["away_team_id"]),
        ]
    )[["game_pk", "is_home", "team_id", "season", "local_date", "start_time"]]
    rows = sides.merge(played, on=["game_pk", "is_home"], how="left")
    rows[["balls_in_play", "outs_above_expected"]] = rows[
        ["balls_in_play", "outs_above_expected"]
    ].fillna(0.0)
    return rows


# ---------------------------------------------------------------------------
# League rates and the game rows
# ---------------------------------------------------------------------------
class LeagueRates(NamedTuple):
    """Per team-game rates on seasons ≤ 2021, which turn scores into per-game amounts."""

    taken_pitches: float
    balls_in_play: float
    chances: dict[int, float]
    """Chances per team-game at each of :data:`FIELD_POSITIONS`."""


def league_rates(
    framing: pd.DataFrame, teams: pd.DataFrame, balls: pd.DataFrame, shares: pd.DataFrame
) -> LeagueRates:
    """:class:`LeagueRates` from the training seasons' tracked team-games."""
    training_teams = teams[
        (teams["season"] <= GRADER_LAST_TRAINING_SEASON) & (teams["balls_in_play"] > 0)
    ]
    team_games = float(len(training_teams))
    training_framing = framing[framing["season"] <= GRADER_LAST_TRAINING_SEASON]
    training_balls = balls[balls["season"] <= GRADER_LAST_TRAINING_SEASON]
    by_bin = training_balls.groupby(["bb_type", "angle_bin"]).size().rename("balls").reset_index()
    credited = by_bin.merge(shares, on=["bb_type", "angle_bin"])
    chances = (
        credited.assign(chances=credited["balls"] * credited["share"])
        .groupby("position")["chances"]
        .sum()
    )
    return LeagueRates(
        taken_pitches=float(training_framing["taken_pitches"].sum()) / team_games,
        balls_in_play=float(training_teams["balls_in_play"].sum()) / team_games,
        chances={
            position: float(chances.get(position, 0.0)) / team_games for position in FIELD_POSITIONS
        },
    )


def game_rows(
    framing: pd.DataFrame,
    fielders: pd.DataFrame,
    teams: pd.DataFrame,
    starters: pd.DataFrame,
    rates: LeagueRates,
) -> pd.DataFrame:
    """Rows of :data:`GAME_TABLE`: one per (game, side)."""
    catchers = framing[framing["is_starter"]][
        ["game_pk", "is_home", "catcher_id", "framing_score", "prior_taken_pitches"]
    ]
    field = starters[starters["fielding_pos"].isin(FIELD_POSITIONS)].merge(
        fielders[["game_pk", "is_home", "fielder_id", "fielder_rating"]].rename(
            columns={"fielder_id": "player_id"}
        ),
        on=["game_pk", "is_home", "player_id"],
        how="left",
    )
    field["outs"] = field["fielder_rating"] / 100 * field["fielding_pos"].map(rates.chances)
    lineup = field.groupby(["game_pk", "is_home"]).agg(
        fielders=("player_id", "size"),
        rated_fielders=("fielder_rating", "count"),
        def_lineup_outs=(
            "outs",
            lambda outs: float(outs.sum(min_count=1)) if outs.notna().any() else np.nan,
        ),
    )
    rows = teams[
        [
            "game_pk",
            "is_home",
            "team_id",
            "season",
            "local_date",
            "start_time",
            "team_score",
            "prior_balls_in_play",
        ]
    ]
    rows = rows.merge(catchers, on=["game_pk", "is_home"], how="left").merge(
        lineup.reset_index(), on=["game_pk", "is_home"], how="left"
    )
    rows["fielders"] = rows["fielders"].fillna(0).astype(int)
    rows["rated_fielders"] = rows["rated_fielders"].fillna(0).astype(int)
    rows["def_framing_strikes"] = rows["framing_score"] / 100 * rates.taken_pitches
    rows["def_team_outs"] = rows["team_score"] / 100 * rates.balls_in_play
    return rows.sort_values(["start_time", "game_pk", "is_home"], kind="stable").reset_index(
        drop=True
    )


class DefenseFrames(NamedTuple):
    """Everything :func:`build_tables` writes, plus the fitted constants it logs."""

    framing: pd.DataFrame
    responsibility: pd.DataFrame
    fielders: pd.DataFrame
    games: pd.DataFrame
    rates: LeagueRates
    park_pseudo_balls: float


def games_sql() -> SqlText:
    """Every game with its teams and time."""
    return """
        SELECT game_pk, CAST(season AS INTEGER) AS season, local_date, game_date AS start_time,
               home_team_id, away_team_id
        FROM silver.games
    """


class DefenseInputs(NamedTuple):
    """The post-game rows the scores are computed from (no pre-game values yet)."""

    framing: pd.DataFrame
    shares: pd.DataFrame
    balls: pd.DataFrame
    fielders: pd.DataFrame
    teams: pd.DataFrame
    starters: pd.DataFrame


def load_inputs(
    connection: duckdb.DuckDBPyConnection, settings: DefenseSettings = SETTINGS
) -> DefenseInputs:
    """Read the warehouse and compute the post-game rows of every table."""
    starters = connection.execute(lineup_sql()).df()
    finished_later = {int(game) for (game,) in connection.execute(finished_later_sql()).fetchall()}
    framing = framing_rows(
        connection.execute(taken_pitches_sql()).df(), starters, finished_later, settings
    )
    games = connection.execute(games_sql()).df()
    parks = connection.execute(park_sql()).df()
    park_by_game = pd.Series(park_keys(parks).to_numpy(), index=parks["game_pk"])
    raw_balls = with_counted(connection.execute(balls_in_play_sql(settings)).df(), finished_later)
    shares = responsibility_shares(raw_balls)
    balls = adjusted_balls(raw_balls, park_by_game, shares, settings)
    fielders = with_counted(
        with_starters(
            credited_rows(balls, shares),
            starters[starters["fielding_pos"].isin(FIELD_POSITIONS)],
            "fielder_id",
            ("chances", "outs_above_expected"),
        ),
        finished_later,
    )
    teams = with_counted(team_rows(balls, games), finished_later)
    return DefenseInputs(framing, shares, balls, fielders, teams, starters)


def score_inputs(inputs: DefenseInputs, settings: DefenseSettings = SETTINGS) -> DefenseFrames:
    """Attach every pre-game score and build the game rows."""
    catcher = recency_scores(
        inputs.framing, "catcher_id", "adjusted_residual", "taken_pitches", settings.catcher
    )
    framing = inputs.framing.assign(
        prior_games=catcher["prior_rows"].astype(int),
        prior_taken_pitches=catcher["prior_weight"],
        framing_score=catcher["score"],
    ).drop(columns="fielding_pos")
    fielder = recency_scores(
        inputs.fielders, "fielder_id", "outs_above_expected", "chances", settings.fielder
    )
    fielders = inputs.fielders.assign(
        prior_games=fielder["prior_rows"].astype(int),
        prior_chances=fielder["prior_weight"],
        fielder_rating=fielder["score"],
    )
    team = recency_scores(
        inputs.teams, "team_id", "outs_above_expected", "balls_in_play", settings.team
    )
    teams = inputs.teams.assign(prior_balls_in_play=team["prior_weight"], team_score=team["score"])
    rates = league_rates(framing, teams, inputs.balls, inputs.shares)
    games = game_rows(framing, fielders, teams, inputs.starters, rates)
    return DefenseFrames(
        framing=framing,
        responsibility=inputs.shares,
        fielders=fielders,
        games=games,
        rates=rates,
        park_pseudo_balls=float(inputs.balls.attrs["park_pseudo_balls"]),
    )


# ---------------------------------------------------------------------------
# Tuning (read-only)
# ---------------------------------------------------------------------------
TUNING_SEASONS: Final[tuple[int, int]] = (2017, GRADER_LAST_TRAINING_SEASON)
HALF_LIVES: Final[tuple[float | None, ...]] = (45.0, 60.0, 90.0, 180.0, 365.0, 730.0, 1095.0, None)
PRIORS: Final[dict[str, tuple[float, ...]]] = {
    "catcher": (250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0),
    "fielder": (50.0, 100.0, 200.0, 400.0, 800.0, 1_600.0),
    "team": (250.0, 500.0, 1_000.0, 2_000.0, 4_000.0),
}


class ScoreFit(NamedTuple):
    """How well pre-game scores predict the game's own rate (weighted by its observations)."""

    rows: int
    mse: float
    slope: float


def score_fit(rows: pd.DataFrame, value: str, weight: str, scores: pd.Series[float]) -> ScoreFit:
    """:class:`ScoreFit` on :data:`TUNING_SEASONS` rows with observations."""
    scored = rows.assign(score=scores)
    scored = scored[
        scored["season"].between(*TUNING_SEASONS) & scored[weight].gt(0) & scored["score"].notna()
    ]
    actual = 100 * scored[value] / scored[weight]
    weights = scored[weight] / scored[weight].sum()
    mse = float((weights * (actual - scored["score"]) ** 2).sum())
    score_mean, actual_mean = (
        float((weights * scored["score"]).sum()),
        float((weights * actual).sum()),
    )
    covariance = float((weights * (scored["score"] - score_mean) * (actual - actual_mean)).sum())
    variance = float((weights * (scored["score"] - score_mean) ** 2).sum())
    return ScoreFit(len(scored), mse, covariance / variance if variance > 0 else float("nan"))


def tune(inputs: DefenseInputs) -> pd.DataFrame:
    """Score fit for every half-life × prior of the catcher, fielder and team scores."""
    targets = {
        "catcher": (inputs.framing, "catcher_id", "adjusted_residual", "taken_pitches"),
        "fielder": (inputs.fielders, "fielder_id", "outs_above_expected", "chances"),
        "team": (inputs.teams, "team_id", "outs_above_expected", "balls_in_play"),
    }
    results = []
    for name, (rows, key, value, weight) in targets.items():
        for half_life in HALF_LIVES:
            for prior in PRIORS[name]:
                recency = Recency(half_life_days=half_life, prior=prior)
                scores = recency_scores(rows, key, value, weight, recency)["score"]
                fit = score_fit(rows, value, weight, scores)
                results.append(
                    {"score": name, "half_life_days": half_life, "prior": prior, **fit._asdict()}
                )
    return pd.DataFrame(results).sort_values(["score", "mse"])


# ---------------------------------------------------------------------------
# Game features and build
# ---------------------------------------------------------------------------
def game_features_sql() -> SqlText:
    """One row per game: each side column for both sides and home minus away."""
    sides = ", ".join(
        f"h.{column} AS home_{column}, a.{column} AS away_{column}, "
        f"h.{column} - a.{column} AS {column}_diff"
        for column in SIDE_COLUMNS
    )
    return f"""
        SELECT h.game_pk, {sides}
        FROM {GAME_TABLE} h
        JOIN {GAME_TABLE} a ON a.game_pk = h.game_pk AND NOT a.is_home
        WHERE h.is_home
        ORDER BY h.game_pk
    """


def load_game_features(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame | None:
    """The game-level columns, or ``None`` when :data:`GAME_TABLE` is not built."""
    if not table_exists(connection, "gold", GAME_TABLE.split(".")[1]):
        return None
    return connection.execute(game_features_sql()).df()


def _materialize(
    connection: duckdb.DuckDBPyConnection,
    table: str,
    depends_on: tuple[str, ...],
    frame: pd.DataFrame,
    order: str,
) -> int:
    build = TableBuild(
        table=table, layer="gold", sources=SOURCES, depends_on=depends_on, builder=BUILDER_COMMAND
    )
    connection.register("_defense_frame", frame)
    try:
        return materialize_table(
            connection, build, f"SELECT * FROM _defense_frame ORDER BY {order}"
        )
    finally:
        connection.unregister("_defense_frame")


def build_tables(
    connection: duckdb.DuckDBPyConnection, settings: DefenseSettings = SETTINGS
) -> DefenseFrames:
    """Materialise the four tables."""
    frames = score_inputs(load_inputs(connection, settings), settings)
    logger.info(
        "  league per team-game: %.1f taken pitches, %.1f balls in play; park pseudo-count %.0f balls",
        frames.rates.taken_pitches,
        frames.rates.balls_in_play,
        frames.park_pseudo_balls,
    )
    games_spine = (
        "silver.games",
        "silver.lineup_actual",
        "silver.game_crosswalk",
        "bronze.retro_games",
        "bronze.mlb_first_pitch",
    )
    _materialize(
        connection,
        FRAMING_TABLE,
        ("silver.pitches", *games_spine),
        frames.framing,
        "start_time, game_pk, is_home, catcher_id",
    )
    _materialize(
        connection,
        RESPONSIBILITY_TABLE,
        ("silver.pitches", "silver.games"),
        frames.responsibility,
        "bb_type, angle_bin, position",
    )
    _materialize(
        connection,
        FIELDER_TABLE,
        ("silver.pitches", *games_spine),
        frames.fielders,
        "start_time, game_pk, is_home, fielder_id",
    )
    _materialize(
        connection,
        GAME_TABLE,
        (FRAMING_TABLE, FIELDER_TABLE, *games_spine),
        frames.games,
        "start_time, game_pk, is_home",
    )
    return frames


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class DefenseQualityReport(BaseModel):
    """Leakage and sanity checks on the four tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    duplicate_catcher_games: int
    duplicate_fielder_games: int
    duplicate_sides: int
    sides_missing: int
    """Game sides of ``silver.games`` without a row in :data:`GAME_TABLE`."""
    rows_2020: int
    debuts_not_zero: int
    """A first game's score must be exactly 0 (no history), for catchers, fielders and teams."""
    sides_without_catcher: int
    sides_not_seven_fielders: int
    shares_not_one: int
    """Spray bins whose position shares do not sum to 1."""
    thin_bins: int
    """Spray bins with fewer than 100 training outs."""
    mean_framing_score: float | None
    mean_fielder_rating: float | None
    framing_strikes_sd: float | None
    lineup_outs_sd: float | None
    team_outs_sd: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "duplicate_catcher_games", "duplicate_fielder_games", "duplicate_sides", "sides_missing",
    "rows_2020", "debuts_not_zero", "shares_not_one", "thin_bins",
)  # fmt: skip


def quality_report(connection: duckdb.DuckDBPyConnection) -> DefenseQualityReport:
    """Evaluate the gates on the built tables (read-only)."""

    def count(sql: str) -> int:
        return fetch_count(connection, sql)

    def value(sql: str) -> float | None:
        return fetch_optional_float(connection, sql)

    def duplicates(table: str, key: str) -> int:
        return count(f"SELECT count(*) - count(DISTINCT ({key})) FROM {table}")

    return DefenseQualityReport(
        duplicate_catcher_games=duplicates(FRAMING_TABLE, "game_pk, is_home, catcher_id"),
        duplicate_fielder_games=duplicates(FIELDER_TABLE, "game_pk, is_home, fielder_id"),
        duplicate_sides=duplicates(GAME_TABLE, "game_pk, is_home"),
        sides_missing=count(
            f"SELECT 2 * (SELECT count(*) FROM silver.games) - (SELECT count(*) FROM {GAME_TABLE})"
        ),
        rows_2020=count(
            f"SELECT (SELECT count(*) FROM {FRAMING_TABLE} WHERE season = 2020) "
            f"+ (SELECT count(*) FROM {FIELDER_TABLE} WHERE season = 2020) "
            f"+ (SELECT count(*) FROM {GAME_TABLE} WHERE season = 2020)"
        ),
        debuts_not_zero=count(
            f"SELECT (SELECT count(*) FROM {FRAMING_TABLE} WHERE prior_games = 0 AND framing_score <> 0) "
            f"+ (SELECT count(*) FROM {FIELDER_TABLE} WHERE prior_games = 0 AND fielder_rating <> 0) "
            f"+ (SELECT count(*) FROM {GAME_TABLE} WHERE prior_balls_in_play = 0 AND team_score <> 0)"
        ),
        sides_without_catcher=count(f"SELECT count(*) FROM {GAME_TABLE} WHERE catcher_id IS NULL"),
        sides_not_seven_fielders=count(f"SELECT count(*) FROM {GAME_TABLE} WHERE fielders <> 7"),
        shares_not_one=count(
            f"SELECT count(*) FROM (SELECT bb_type, angle_bin FROM {RESPONSIBILITY_TABLE} "
            "GROUP BY ALL HAVING abs(sum(share) - 1) > 1e-9)"
        ),
        thin_bins=count(
            f"SELECT count(DISTINCT (bb_type, angle_bin)) FROM {RESPONSIBILITY_TABLE} WHERE bin_outs < 100"
        ),
        mean_framing_score=value(f"SELECT avg(framing_score) FROM {GAME_TABLE}"),
        mean_fielder_rating=value(
            f"SELECT avg(fielder_rating) FROM {FIELDER_TABLE} WHERE is_starter"
        ),
        framing_strikes_sd=value(f"SELECT stddev(def_framing_strikes) FROM {GAME_TABLE}"),
        lineup_outs_sd=value(f"SELECT stddev(def_lineup_outs) FROM {GAME_TABLE}"),
        team_outs_sd=value(f"SELECT stddev(def_team_outs) FROM {GAME_TABLE}"),
    )


def enforce(
    connection: duckdb.DuckDBPyConnection, report: DefenseQualityReport, persist: bool = True
) -> None:
    """Fail unless ``report`` passes every gate.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        *zero_rules(report, QUALITY_ZERO_CHECKS),
        range_rule("sides_without_catcher", report.sides_without_catcher, 0, 10),
        range_rule("sides_not_seven_fielders", report.sides_not_seven_fielders, 0, 10),
        range_rule("mean_framing_score", report.mean_framing_score, -1.0, 1.0),
        range_rule("mean_fielder_rating", report.mean_fielder_rating, -1.5, 1.5),
        range_rule("framing_strikes_sd", report.framing_strikes_sd, 0.05, 5.0),
        range_rule("lineup_outs_sd", report.lineup_outs_sd, 0.01, 2.0),
        range_rule("team_outs_sd", report.team_outs_sd, 0.01, 2.0),
    ]
    enforce_quality_rules(connection, GAME_TABLE, rules, persist=persist)


def build() -> None:
    """Build the four tables and enforce their gates."""
    with connect() as connection:
        logger.info("Catcher framing and team defence")
        build_tables(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the defence tables and enforce their gates (``--report`` / ``--tune``: read-only)."""
    parser = argparse.ArgumentParser(description="Catcher framing and team defence")
    parser.add_argument("--report", action="store_true", help="print the gates")
    parser.add_argument("--tune", action="store_true", help="recency sweep on seasons 2017-2021")
    arguments = parser.parse_args(argv)
    if not (arguments.report or arguments.tune):
        build()
        return 0
    with connect(read_only=True) as connection:
        if arguments.tune:
            print(tune(load_inputs(connection)).to_string(index=False))
        if arguments.report:
            report = quality_report(connection)
            print(report.model_dump())
            enforce(connection, report, persist=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
