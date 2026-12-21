"""``gold.lineup_context``: who is in the lineup, how fast, how new, how rested, how old.

Research-list items 36, 37, 38, 39, 40, 41, 42, 43, 46 and 97, one row per game
(``home_<c>``, ``away_<c>``, ``<c>_diff``; :mod:`src.features.datapoint_common`). A team column
describes that team's *starting lineup* of the game (``silver.lineup_actual``) and its recent
history, all known before first pitch.

==============================  ===================================================================
item 36                         ``lineup_sprint_speed``: mean sprint speed (ft/s) of the hitters
                                with a value, from the latest completed season's Savant leaderboard
item 37                         ``team_sb_attempts_r30``: steal attempts (SB + CS) per game over the
                                team's previous :attr:`LineupSettings.steal_games` games
                                (Retrosheet, which publishes a season after it ends);
                                ``catcher_pop_2b``: the starting catcher's pop time to second
                                base (s) on the latest completed season's leaderboard
item 38                         ``bench_xwoba``: mean pre-game xwOBA of up to
                                :attr:`LineupSettings.bench_players` of the team's recent starters
                                who are *not* starting (no active roster is held, so the bench is
                                the recent regulars and part-timers who sit today)
item 39                         ``regulars_missing`` and ``lineup_regular_share``: regulars (a
                                start in at least :attr:`LineupSettings.regular_starts` of the
                                previous :attr:`LineupSettings.regular_games` games) not starting,
                                and the share of today's nine who are regulars
item 40                         ``lineup_rookie_share``: the share of hitters whose first MLB season
                                is this season (Chadwick register)
item 41                         ``lineup_hot_cold``: mean over the hitters of their 15-game xwOBA
                                minus their empirical-Bayes xwOBA
item 42                         ``lineup_lhb_share``: mean share of left-handed plate appearances
                                of the nine hitters over their earlier careers in the data (a
                                hitter who never bats today still counts; switch-hitters fall
                                between), and
                                ``bullpen_lhp_share_r20``: the share of the team's relief batters
                                faced by left-handed pitchers over its previous 20 games
item 43                         ``leadoff_obp``: the leadoff hitter's season-to-date OBP
item 46                         ``lineup_age_mean``: the hitters' mean age on game day
item 97                         ``catcher_start_share_r20``: the share of the team's previous
                                20 games in which today's catcher started at catcher, and
                                ``backup_catcher``: that share is under
                                :attr:`LineupSettings.backup_share`
==============================  ===================================================================

**Leakage (README §4).** Histories hold the team's earlier games of the season in ``game_start``,
``game_pk`` order; a game finished on a later day (``silver.finished_later``) keeps its slot and
adds nothing. Hitters' xwOBA and OBP are the pre-game values of ``gold.batter_game_stats``; a
non-starter's value is his value in the latest earlier game he *started* (his lineup row; a
pinch-hit appearance does not count). Savant leaderboards of the previous
completed season only.

CLI
---
    python -m src.features.lineup_context           # build and enforce the gates
    python -m src.features.lineup_context --report  # the gates only (read-only)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, deque
from itertools import pairwise
from typing import Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import ALL_COUNTED, SqlText
from src.features.datapoint_common import FamilySpec, pivot_sides
from src.retrosheet.config import SIDES_SWAPPED_METHOD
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

TABLE: Final[str] = "gold.lineup_context"
BUILDER_COMMAND: Final[str] = "python -m src.features.lineup_context"
SOURCES: Final[tuple[str, ...]] = (
    "src/features/lineup_context.py",
    "src/features/datapoint_common.py",
    "src/strikeouts/strikeout_windows.py",
    "src/core/sql_helpers.py",
    "src/warehouse/finished_later.py",
    "src/retrosheet/config.py",
)
DEPENDS_ON: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.team_game",
    "silver.lineup_actual",
    "silver.pitches",
    "silver.game_boxscore",
    "silver.game_crosswalk",
    "bronze.chadwick_register",
    "bronze.retro_batting",
    "bronze.savant_sprint_speed",
    "bronze.savant_pop_time",
    "gold.batter_game_stats",
    FINISHED_LATER_TABLE,
)

Timelines = dict[int, tuple[NDArray[np.datetime64], NDArray[np.float64]]]

PRIOR_SEASON: Final[dict[int, int]] = {season: season - 1 for season in range(2016, 2027)}
"""The leaderboard season each game season reads: the previous one."""
SIDE_COLUMNS: Final[tuple[str, ...]] = (
    "lineup_sprint_speed", "team_sb_attempts_r30", "catcher_pop_2b", "bench_xwoba",
    "regulars_missing", "lineup_regular_share", "lineup_rookie_share", "lineup_hot_cold",
    "lineup_lhb_share", "bullpen_lhp_share_r20", "leadoff_obp", "lineup_age_mean",
    "catcher_start_share_r20", "backup_catcher",
)  # fmt: skip
SPEC: Final[FamilySpec] = FamilySpec(
    name="lineup_context",
    table=TABLE,
    builder_command=BUILDER_COMMAND,
    items={
        36: ("lineup_sprint_speed",),
        37: ("team_sb_attempts_r30", "catcher_pop_2b"),
        38: ("bench_xwoba",),
        39: ("regulars_missing", "lineup_regular_share"),
        40: ("lineup_rookie_share",),
        41: ("lineup_hot_cold",),
        42: ("lineup_lhb_share", "bullpen_lhp_share_r20"),
        43: ("leadoff_obp",),
        46: ("lineup_age_mean",),
        97: ("catcher_start_share_r20", "backup_catcher"),
    },
    side_columns=SIDE_COLUMNS,
)


class LineupSettings(BaseModel):
    """Windows and thresholds (fixed in advance, not tuned)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    steal_games: int = 30
    min_steal_games: int = 10
    bench_players: int = 5
    regular_games: int = 20
    regular_starts: int = 12
    min_regular_history: int = 10
    min_hitters: int = 6
    """Hitters with a value a lineup mean needs."""
    min_sprint_hitters: int = 5
    min_stand_pa: int = 50
    bullpen_games: int = 20
    min_bullpen_batters: float = 100.0
    backup_share: float = 0.4
    catcher_position: int = 2


SETTINGS: Final[LineupSettings] = LineupSettings()


# ---------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------
def lineup_rows_sql(counted: SqlText = ALL_COUNTED) -> SqlText:
    """The starting hitters of each team-game. ``counted`` is on ``l.game_pk``."""
    return f"""
        SELECT l.game_pk, t.team_id, l.is_home, CAST(g.season AS INTEGER) AS season,
               g.game_date AS game_start, g.local_date, l.batting_order, l.fielding_pos,
               l.mlbam_id, {counted} AS counted
        FROM silver.lineup_actual l
        JOIN silver.games g USING (game_pk)
        JOIN silver.team_game t ON t.game_pk = l.game_pk AND t.is_home = l.is_home
        ORDER BY g.game_date, l.game_pk, l.is_home, l.batting_order
    """


def batter_values_sql() -> SqlText:
    """Each hitter's pre-game xwOBA (15-game and empirical-Bayes) and OBP in each game."""
    return """
        SELECT game_pk, mlbam_id, xwoba_r15, xwoba_eb, obp_std FROM gold.batter_game_stats
    """


def person_sql() -> SqlText:
    """Birth date and first MLB season of every person in the register (numbers, not text)."""
    return """
        SELECT CAST(key_mlbam AS BIGINT) AS mlbam_id,
               TRY_CAST(birth_year AS INTEGER) AS birth_year,
               TRY_CAST(birth_month AS INTEGER) AS birth_month,
               TRY_CAST(birth_day AS INTEGER) AS birth_day,
               TRY_CAST(mlb_played_first AS INTEGER) AS mlb_played_first
        FROM bronze.chadwick_register WHERE TRY_CAST(key_mlbam AS BIGINT) IS NOT NULL
    """


def stand_lines_sql() -> SqlText:
    """Plate appearances and left-handed plate appearances per (game, batter)."""
    return """
        SELECT game_pk, batter AS mlbam_id,
               count(*) FILTER (WHERE events IS NOT NULL
                                AND events NOT IN ('truncated_pa', 'game_advisory')) AS pa,
               count(*) FILTER (WHERE events IS NOT NULL
                                AND events NOT IN ('truncated_pa', 'game_advisory')
                                AND stand = 'L') AS left_pa
        FROM silver.pitches
        WHERE description NOT IN ('automatic_ball', 'automatic_strike')
        GROUP BY game_pk, batter
    """


def bullpen_hand_sql() -> SqlText:
    """Relief batters faced per (game, pitching side) by left-handed pitchers and in all."""
    return """
        SELECT p.game_pk, (p.inning_topbot = 'Top') AS is_home,
               count(*) FILTER (WHERE p.events IS NOT NULL
                                AND p.events NOT IN ('truncated_pa', 'game_advisory')) AS relief_pa,
               count(*) FILTER (WHERE p.events IS NOT NULL
                                AND p.events NOT IN ('truncated_pa', 'game_advisory')
                                AND p.p_throws = 'L') AS relief_left_pa
        FROM silver.pitches p JOIN silver.game_boxscore b USING (game_pk)
        WHERE p.description NOT IN ('automatic_ball', 'automatic_strike')
          AND p.pitcher <> CASE WHEN p.inning_topbot = 'Top' THEN b."homeSP_ID"
                                ELSE b."awaySP_ID" END
        GROUP BY p.game_pk, (p.inning_topbot = 'Top')
    """


def steals_sql() -> SqlText:
    """Steal attempts (SB + CS) per (game, side) from Retrosheet's team lines (published seasons only).

    ``is_home`` follows ``silver.games``, also where Retrosheet lists the sides the other way.
    """
    return f"""
        SELECT x.mlb_gamepk AS game_pk,
               ((b.team_side = 'home') <> (x.matching_method = '{SIDES_SWAPPED_METHOD}')) AS is_home,
               b.SB + b.CS AS attempts
        FROM bronze.retro_batting b
        JOIN silver.game_crosswalk x USING (retrosheet_game_id)
        WHERE b.level = 'team' AND x.mlb_gamepk IS NOT NULL
    """


# ---------------------------------------------------------------------------
# Per-hitter pieces
# ---------------------------------------------------------------------------
def prior_leaderboard(
    lineup: pd.DataFrame, board: pd.DataFrame, id_column: str, value: str
) -> pd.Series[float]:
    """Each lineup row's ``value`` on the previous completed season's leaderboard.

    The season is the one before the game's (see :data:`PRIOR_SEASON`); empty when the player is
    not on that leaderboard.
    """
    keys = pd.DataFrame(
        {
            "season": lineup["season"].map(PRIOR_SEASON),
            id_column: lineup["mlbam_id"],
        },
        index=lineup.index,
    )
    merged = keys.merge(
        board[["season", id_column, value]], on=["season", id_column], how="left"
    ).set_index(lineup.index)
    result: pd.Series[float] = merged[value].astype(float)
    return result


def left_share_to_date(
    stand_lines: pd.DataFrame, counted: pd.DataFrame, lineup: pd.DataFrame
) -> pd.DataFrame:
    """Each lineup hitter's left-handed plate appearances so far, whether or not he batted today.

    ``stand_lines`` is :func:`stand_lines_sql`; ``counted`` holds ``game_pk``, ``game_start`` and
    ``counted``; ``lineup`` holds ``game_pk``, ``mlbam_id`` and ``game_start`` for every hitter
    named in a lineup. The totals are those *through the latest counted game that began strictly
    before* the lineup's game, so they do not depend on what happens in that game (a hitter who
    never comes to bat still has his history). Returns ``game_pk``, ``mlbam_id``, ``pa_to_date``
    and ``left_to_date`` for every lineup row.
    """
    rows = stand_lines.merge(counted, on="game_pk")
    rows = rows[rows["counted"].astype(bool)].copy()
    rows["game_start"] = pd.to_datetime(rows["game_start"])
    rows = rows.sort_values(["mlbam_id", "game_start", "game_pk"], kind="stable")
    rows["pa_to_date"] = rows.groupby("mlbam_id", sort=False)["pa"].cumsum()
    rows["left_to_date"] = rows.groupby("mlbam_id", sort=False)["left_pa"].cumsum()
    history = rows[["mlbam_id", "game_start", "pa_to_date", "left_to_date"]].sort_values(
        "game_start"
    )
    asked = lineup[["game_pk", "mlbam_id", "game_start"]].copy()
    asked["game_start"] = pd.to_datetime(asked["game_start"])
    merged = pd.merge_asof(
        asked.sort_values("game_start"),
        history,
        on="game_start",
        by="mlbam_id",
        direction="backward",
        allow_exact_matches=False,
    )
    merged[["pa_to_date", "left_to_date"]] = merged[["pa_to_date", "left_to_date"]].fillna(0.0)
    return merged[["game_pk", "mlbam_id", "pa_to_date", "left_to_date"]]


def hitter_table(
    lineup: pd.DataFrame,
    values: pd.DataFrame,
    person: pd.DataFrame,
    stand: pd.DataFrame,
    sprint: pd.DataFrame,
    pop: pd.DataFrame,
    settings: LineupSettings = SETTINGS,
) -> pd.DataFrame:
    """The lineup rows with every per-hitter value the team columns average."""
    out = lineup.merge(values, on=["game_pk", "mlbam_id"], how="left")
    out = out.merge(stand, on=["game_pk", "mlbam_id"], how="left")
    out = out.merge(person, on="mlbam_id", how="left")
    out["sprint_speed"] = prior_leaderboard(out, sprint, "player_id", "sprint_speed")
    out["pop_2b"] = prior_leaderboard(out, pop, "catcher_id", "pop_2b_sba")
    out["left_share"] = (out["left_to_date"] / out["pa_to_date"]).where(
        out["pa_to_date"] >= settings.min_stand_pa
    )
    out["hot_cold"] = out["xwoba_r15"] - out["xwoba_eb"]
    out["rookie"] = (
        (out["mlb_played_first"] == out["season"])
        .astype(float)
        .where(out["mlb_played_first"].notna())
    )
    out["age"] = (pd.to_datetime(out["local_date"]) - birth_dates(out)).dt.days / 365.25
    return out


def birth_dates(people: pd.DataFrame) -> pd.Series[pd.Timestamp]:
    """Each row's birth date: 1 July where only the year is known, empty where nothing is.

    A player the register does not list yet (a recent debut) has no birth year at all, which
    ``to_datetime`` rejects in a nullable integer column, hence the casts to float.
    """
    parts = pd.DataFrame(
        {
            "year": people["birth_year"].astype(float),
            "month": people["birth_month"].astype(float).fillna(7),
            "day": people["birth_day"].astype(float).fillna(1),
        }
    )
    return pd.to_datetime(parts, errors="coerce")


def lineup_means(hitters: pd.DataFrame, settings: LineupSettings = SETTINGS) -> pd.DataFrame:
    """Per (game, team): the lineup means (items 36, 40, 41, 42, 43, 46) and the catcher's pop time."""
    grouped = hitters.groupby(["game_pk", "team_id"], sort=False)

    def mean_of(column: str, minimum: int) -> pd.Series[float]:
        count = grouped[column].count()
        return grouped[column].mean().where(count >= minimum)

    catchers = hitters[hitters["fielding_pos"] == settings.catcher_position]
    leadoff = hitters[hitters["batting_order"] == 1].set_index(["game_pk", "team_id"])["obp_std"]
    out = pd.DataFrame(
        {
            "lineup_sprint_speed": mean_of("sprint_speed", settings.min_sprint_hitters),
            "lineup_rookie_share": mean_of("rookie", settings.min_hitters),
            "lineup_hot_cold": mean_of("hot_cold", settings.min_hitters),
            "lineup_lhb_share": mean_of("left_share", settings.min_hitters),
            "lineup_age_mean": mean_of("age", settings.min_hitters),
        }
    )
    out["leadoff_obp"] = leadoff.reindex(out.index)
    out["catcher_pop_2b"] = (
        catchers.groupby(["game_pk", "team_id"])["pop_2b"].first().reindex(out.index)
    )
    return out.reset_index()


# ---------------------------------------------------------------------------
# Team histories
# ---------------------------------------------------------------------------
class TeamGame(NamedTuple):
    """One team-game's lineup for the sliding windows: its hitters, its catcher, whether it counts."""

    players: frozenset[int]
    catcher: int | None
    counted: bool


def lineup_index(
    hitters: pd.DataFrame, settings: LineupSettings = SETTINGS
) -> dict[tuple[int, int], TeamGame]:
    """``(team_id, game_pk)`` -> that lineup's non-pitching hitters and its catcher."""
    index: dict[tuple[int, int], TeamGame] = {}
    for (team, game), rows in hitters.groupby(["team_id", "game_pk"], sort=False):
        fielders = rows[rows["fielding_pos"] != 1]
        catchers = rows.loc[rows["fielding_pos"] == settings.catcher_position, "mlbam_id"]
        index[(int(team), int(game))] = TeamGame(
            frozenset(int(p) for p in fielders["mlbam_id"]),
            int(catchers.iloc[0]) if len(catchers) else None,
            bool(rows["counted"].iloc[0]),
        )
    return index


def value_timelines(hitters: pd.DataFrame) -> Timelines:
    """Each player's pre-game ``xwoba_eb`` by game start: ``(sorted starts, values)``."""
    rows = hitters[hitters["xwoba_eb"].notna()].sort_values(["mlbam_id", "game_start", "game_pk"])
    out: Timelines = {}
    pid = rows["mlbam_id"].to_numpy()
    starts = pd.to_datetime(rows["game_start"]).to_numpy("datetime64[ns]")
    values = rows["xwoba_eb"].to_numpy(dtype=float)
    bounds = [0, *(np.flatnonzero(pid[1:] != pid[:-1]) + 1).tolist(), len(pid)]
    for low, high in pairwise(bounds):
        out[int(pid[low])] = (starts[low:high], values[low:high])
    return out


def last_value_before(timelines: Timelines, player: int, start: pd.Timestamp) -> float:
    """The player's pre-game ``xwoba_eb`` in his latest game that began before ``start`` (NaN if none)."""
    if player not in timelines:
        return float("nan")
    starts, values = timelines[player]
    position = int(np.searchsorted(starts, np.datetime64(start, "ns"), side="left"))
    return float(values[position - 1]) if position else float("nan")


def window_features(
    today: TeamGame,
    window: list[TeamGame],
    start: pd.Timestamp,
    timelines: Timelines,
    settings: LineupSettings = SETTINGS,
) -> dict[str, float]:
    """Items 38, 39 and 97 for one lineup given the team's previous games (``window``)."""
    nan = float("nan")
    counted = [game for game in window if game.counted]
    if len(counted) < settings.min_regular_history:
        return {k: nan for k in ("bench_xwoba", "regulars_missing", "lineup_regular_share",
                                 "catcher_start_share_r20", "backup_catcher")}  # fmt: skip
    starts: Counter[int] = Counter()
    for game in counted:
        starts.update(game.players)
    regulars = {player for player, n in starts.items() if n >= settings.regular_starts}
    sitting = sorted(
        ((n, p) for p, n in starts.items() if p not in today.players), key=lambda t: (-t[0], t[1])
    )
    bench = [last_value_before(timelines, p, start) for _, p in sitting[: settings.bench_players]]
    bench = [value for value in bench if not np.isnan(value)]
    share = nan
    if today.catcher is not None:
        share = sum(game.catcher == today.catcher for game in counted) / len(counted)
    return {
        "bench_xwoba": float(np.mean(bench)) if bench else nan,
        "regulars_missing": float(len(regulars - today.players)),
        "lineup_regular_share": len(regulars & today.players) / len(today.players)
        if today.players
        else nan,
        "catcher_start_share_r20": share,
        "backup_catcher": float(share < settings.backup_share) if not np.isnan(share) else nan,
    }


def history_features(
    team_games: pd.DataFrame,
    hitters: pd.DataFrame,
    settings: LineupSettings = SETTINGS,
) -> pd.DataFrame:
    """``game_pk``, ``team_id`` and the window columns of :func:`window_features` per team-game."""
    index = lineup_index(hitters, settings)
    timelines = value_timelines(hitters)
    games = team_games.sort_values(["team_id", "season", "game_start", "game_pk"], kind="stable")
    rows: list[dict[str, float]] = []
    for (_team, _season), block in games.groupby(["team_id", "season"], sort=False):
        window: deque[TeamGame] = deque(maxlen=settings.regular_games)
        for team, game_pk, started in zip(
            block["team_id"], block["game_pk"], pd.to_datetime(block["game_start"]), strict=True
        ):
            today = index.get((int(team), int(game_pk)))
            features = (
                window_features(today, list(window), started, timelines, settings)
                if today is not None
                else {}
            )
            rows.append({"game_pk": float(game_pk), "team_id": float(team), **features})
            window.append(today if today is not None else TeamGame(frozenset(), None, False))
    out = pd.DataFrame(rows)
    out["game_pk"] = out["game_pk"].astype(int)
    out["team_id"] = out["team_id"].astype(int)
    return out


def rolling_ratio(
    rows: pd.DataFrame, top: str, bottom: str, window: int, minimum: float
) -> pd.Series[float]:
    """Windowed ratio over each team-season's previous games (rows ordered); uncounted add nothing."""
    counted = rows["counted"].astype(bool)
    values = pd.DataFrame(
        {
            "top": rows[top].astype(float).fillna(0.0).where(counted, 0.0),
            "bottom": rows[bottom].astype(float).fillna(0.0).where(counted, 0.0),
        }
    )
    sums = lagged_window_sums(values, [rows["team_id"], rows["season"]], window)
    ratio: pd.Series[float] = sums["top"] / sums["bottom"].where(sums["bottom"] >= minimum)
    return ratio


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build_frame(
    lineup: pd.DataFrame,
    values: pd.DataFrame,
    person: pd.DataFrame,
    stand: pd.DataFrame,
    sprint: pd.DataFrame,
    pop: pd.DataFrame,
    steals: pd.DataFrame,
    bullpen: pd.DataFrame,
    settings: LineupSettings = SETTINGS,
) -> pd.DataFrame:
    """The table: one row per game, ``game_pk`` then :attr:`FamilySpec.model_columns`."""
    hitters = hitter_table(lineup, values, person, stand, sprint, pop, settings)
    slots = (
        lineup[["game_pk", "team_id", "is_home", "season", "game_start", "counted"]]
        .drop_duplicates(["game_pk", "team_id"])
        .assign(game_start=lambda f: pd.to_datetime(f["game_start"]))
        .sort_values(["team_id", "season", "game_start", "game_pk"], kind="stable")
        .reset_index(drop=True)
    )
    frame = slots.merge(lineup_means(hitters, settings), on=["game_pk", "team_id"], how="left")
    frame = frame.merge(
        history_features(slots, hitters, settings), on=["game_pk", "team_id"], how="left"
    )
    frame = frame.merge(steals, on=["game_pk", "is_home"], how="left")
    frame = frame.merge(bullpen, on=["game_pk", "is_home"], how="left")
    frame["team_sb_attempts_r30"] = rolling_ratio(
        frame.assign(has_attempts=frame["attempts"].notna().astype(float)),
        "attempts", "has_attempts", settings.steal_games, settings.min_steal_games,
    )  # fmt: skip
    frame["bullpen_lhp_share_r20"] = rolling_ratio(
        frame, "relief_left_pa", "relief_pa", settings.bullpen_games, settings.min_bullpen_batters
    )
    sides = pivot_sides(frame, list(SIDE_COLUMNS))
    return sides[["game_pk", *SPEC.model_columns]]


def load_inputs(connection: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Every raw frame :func:`build_frame` needs, read on one DuckDB thread."""
    row = connection.execute("SELECT current_setting('threads')").fetchone()
    threads = int(row[0]) if row is not None else 1
    connection.execute("SET threads = 1")
    try:
        counted = counted_condition(connection, "l.game_pk")
        lineup = connection.execute(lineup_rows_sql(counted)).df()
        games = lineup[["game_pk", "game_start", "counted"]].drop_duplicates("game_pk")
        stand = left_share_to_date(connection.execute(stand_lines_sql()).df(), games, lineup)
        return {
            "lineup": lineup,
            "values": connection.execute(batter_values_sql()).df(),
            "person": connection.execute(person_sql()).df(),
            "stand": stand,
            "sprint": connection.execute("SELECT * FROM bronze.savant_sprint_speed").df(),
            "pop": connection.execute("SELECT * FROM bronze.savant_pop_time").df(),
            "steals": connection.execute(steals_sql()).df(),
            "bullpen": connection.execute(bullpen_hand_sql()).df(),
        }
    finally:
        connection.execute(f"SET threads = {threads}")


def materialize(connection: duckdb.DuckDBPyConnection, frame: pd.DataFrame) -> int:
    """Write ``frame`` as :data:`TABLE` and record its build."""
    build = TableBuild(
        table=TABLE, layer="gold", sources=SOURCES, depends_on=DEPENDS_ON, builder=BUILDER_COMMAND
    )
    connection.register("_lineup_context_frame", frame)
    try:
        return materialize_table(
            connection,
            build,
            "SELECT f.* FROM _lineup_context_frame f JOIN silver.games g USING (game_pk) "
            "ORDER BY g.game_date, f.game_pk",
        )
    finally:
        connection.unregister("_lineup_context_frame")


class LineupReport(BaseModel):
    """Grain and sanity checks on :data:`TABLE`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    rows: int
    games: int
    duplicate_games: int
    mean_sprint_speed: float
    mean_pop_2b: float
    mean_lhb_share: float
    mean_age: float
    mean_regulars_missing: float
    backup_catcher_share: float
    steals_per_game: float


def quality_report(connection: duckdb.DuckDBPyConnection) -> LineupReport:
    """The gates' inputs, read from the built table."""
    row = connection.execute(
        f"""
        SELECT count(*), count(DISTINCT game_pk),
               avg((home_lineup_sprint_speed + away_lineup_sprint_speed) / 2),
               avg((home_catcher_pop_2b + away_catcher_pop_2b) / 2),
               avg((home_lineup_lhb_share + away_lineup_lhb_share) / 2),
               avg((home_lineup_age_mean + away_lineup_age_mean) / 2),
               avg((home_regulars_missing + away_regulars_missing) / 2),
               avg((home_backup_catcher + away_backup_catcher) / 2),
               avg((home_team_sb_attempts_r30 + away_team_sb_attempts_r30) / 2)
        FROM {TABLE}
        """
    ).fetchone()
    games = connection.execute("SELECT count(*) FROM silver.games").fetchone()
    assert row is not None and games is not None
    return LineupReport(
        rows=int(row[0]), games=int(games[0]), duplicate_games=int(row[0]) - int(row[1]),
        mean_sprint_speed=float(row[2]), mean_pop_2b=float(row[3]), mean_lhb_share=float(row[4]),
        mean_age=float(row[5]), mean_regulars_missing=float(row[6]),
        backup_catcher_share=float(row[7]), steals_per_game=float(row[8]),
    )  # fmt: skip


def enforce(
    connection: duckdb.DuckDBPyConnection, report: LineupReport, persist: bool = True
) -> None:
    """Fail unless every gate passes.

    Raises:
        DataQualityError: If a gate fails.
    """
    rules = [
        range_rule("rows_equal_games", report.rows - report.games, 0, 0),
        range_rule("duplicate_games", report.duplicate_games, 0, 0),
        range_rule("mean_sprint_speed", report.mean_sprint_speed, 26.0, 28.5),
        range_rule("mean_pop_2b", report.mean_pop_2b, 1.85, 2.1),
        range_rule("mean_lhb_share", report.mean_lhb_share, 0.25, 0.5),
        range_rule("mean_age", report.mean_age, 26.0, 31.0),
        range_rule("mean_regulars_missing", report.mean_regulars_missing, 0.0, 3.0),
        range_rule("backup_catcher_share", report.backup_catcher_share, 0.0, 0.5),
        range_rule("steals_per_game", report.steals_per_game, 0.4, 1.5),
    ]
    enforce_quality_rules(connection, TABLE, rules, persist=persist)


def build() -> None:
    """Build :data:`TABLE` in the warehouse and enforce its gates."""
    with connect() as connection:
        logger.info("Lineup context")
        inputs = load_inputs(connection)
        materialize(
            connection,
            build_frame(
                inputs["lineup"], inputs["values"], inputs["person"], inputs["stand"],
                inputs["sprint"], inputs["pop"], inputs["steals"], inputs["bullpen"],
            ),
        )  # fmt: skip
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        enforce(connection, report)


def main(argv: list[str] | None = None) -> int:
    """Build the table and enforce its gates (``--report``: read-only gates)."""
    parser = argparse.ArgumentParser(description="Lineup context")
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
