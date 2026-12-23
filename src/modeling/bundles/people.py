"""B10: the plate umpire's home bias and team tendencies standing in for the manager.

In plain words: tested ideas about umpires and managers. None made the predictions better.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.features import umpire
from src.modeling.bundles import base, plays

UMPIRE_PRIOR_TAKES: Final[int] = 2000
TENDENCY_DAYS: Final[int] = 365


def pitch_sides_sql() -> str:
    """:func:`umpire.taken_pitches_sql` with whether the home team was pitching."""
    descriptions = ", ".join(f"'{description}'" for description in umpire.TAKEN_DESCRIPTIONS)
    return f"""
        SELECT p.game_pk, g.season,
               CAST(p.inning_topbot = 'Top' AS INTEGER) AS home_pitching,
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


def home_bias(connection: duckdb.DuckDBPyConnection, context: base.Context) -> NDArray[np.float64]:
    """The plate umpire's earlier extra strikes for home pitchers minus for away ones (N108)."""
    pitches = connection.execute(pitch_sides_sql()).df()
    pitches["residual"] = pitches["called_strike"] - umpire.expected_strikes(pitches)
    home = pitches["home_pitching"] == 1
    pitches = pitches.assign(
        home_residual=np.where(home, pitches["residual"], 0.0),
        home_takes=home.astype(float),
        away_residual=np.where(home, 0.0, pitches["residual"]),
        away_takes=(~home).astype(float),
    )
    parts = ["home_residual", "home_takes", "away_residual", "away_takes"]
    by_game = pitches.groupby("game_pk", as_index=False)[parts].sum()
    plate = connection.execute(umpire.plate_umpires_sql()).df()[["game_pk", "umpire_id"]]
    games = context.games[["game_pk", "day", "counted"]].merge(plate, on="game_pk", how="left")
    history = games.merge(by_game, on="game_pk", how="inner").dropna(subset=["umpire_id"])
    wanted = games.fillna({"umpire_id": "unknown"})
    sums = base.prior_sums(history, wanted, ["umpire_id"], parts)
    per_hundred = 100 * (
        sums[:, 0] / (sums[:, 1] + UMPIRE_PRIOR_TAKES)
        - sums[:, 2] / (sums[:, 3] + UMPIRE_PRIOR_TAKES)
    )
    result: NDArray[np.float64] = np.nan_to_num(per_hundred)
    return result


def tendencies(connection: duckdb.DuckDBPyConnection, context: base.Context) -> pd.DataFrame:
    """Per side and game: intentional walks issued, bunts, pinch hitters and starter outs."""
    pitchers = base.load_lines(connection, "pitcher", context.last_season)
    issued = pitchers.groupby(["game_pk", "is_home"], as_index=False)["ibb"].sum()
    bunts = connection.execute(plays.team_game_sql()).df()[["game_pk", "is_home", "bunts"]]
    pinch = connection.execute(plays.substitutions_sql()).df()
    starters = base.starter_lines(context, pitchers)[["game_pk", "is_home", "outs"]]
    frame = context.sides[["game_pk", "is_home", "team_id", "season", "day", "counted"]]
    for part in (issued, bunts, pinch, starters):
        frame = frame.merge(part, on=["game_pk", "is_home"], how="left", validate="one_to_one")
    return frame.fillna({"ibb": 0, "bunts": 0, "pinch": 0})


def tendency_gap(frame: pd.DataFrame, column: str) -> NDArray[np.float64]:
    """The team's rate over 365 days minus the previous season's league rate (N189)."""
    held = frame[frame[column].notna()].assign(one=1)
    sums = base.prior_sums(held, frame, ["team_id"], [column, "one"], TENDENCY_DAYS)
    league = base.league_rate(held, column, "one", frame["season"])
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = sums[:, 0] / sums[:, 1] - league
    result: NDArray[np.float64] = np.nan_to_num(gap)
    return result


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The five B10 columns."""
    context = base.load_context(connection, last_season)
    frame = tendencies(connection, context)
    names = {"ibb_diff": "ibb", "bunt_diff": "bunts", "pinch_diff": "pinch", "hook_diff": "outs"}
    columns = {
        name: base.home_minus_away(context.sides, tendency_gap(frame, column))
        for name, column in names.items()
    }
    columns["ump_home_bias"] = base.game_column(context, home_bias(connection, context))
    return base.finish(context, columns)
