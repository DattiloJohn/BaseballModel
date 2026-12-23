"""B1: the starting pitcher's volatility, batted balls, splits, cold, command and park.

In plain words: tested ideas about a starting pitcher's consistency and conditions. None made the
predictions better.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.bundles import base, plays

INFIELD: Final[tuple[int, ...]] = (3, 4, 5, 6)
OUTFIELD: Final[tuple[int, ...]] = (7, 8, 9)
VOLATILITY_STARTS: Final[int] = 20
MIN_VOLATILITY_STARTS: Final[int] = 5


def starter_history(connection: duckdb.DuckDBPyConnection, context: base.Context) -> pd.DataFrame:
    """:func:`base.starter_lines` with ground and air outs and the setting."""
    pitchers = base.load_lines(connection, "pitcher", context.last_season)
    starts = base.starter_lines(context, pitchers)
    batted = connection.execute(plays.batted_outs_sql("pitcher")).df()
    merged = starts.merge(
        batted.rename(columns={"player_id": "sp_id"}),
        on=["game_pk", "sp_id"],
        how="left",
        validate="many_to_one",
    )
    return merged.fillna({"ground": 0, "air": 0})


def volatility(context: base.Context, starts: pd.DataFrame) -> pd.Series[float]:
    """``elo_logit`` times how much the two starters' runs per start vary (N80)."""
    held = starts[starts["counted"] & starts["pa"].notna()]
    ordered = held.sort_values(["player_id", "start_time", "game_pk"], kind="mergesort")
    rolled = ordered.groupby("player_id", sort=False)["runs"].rolling(
        VOLATILITY_STARTS, min_periods=MIN_VOLATILITY_STARTS
    )
    ordered = ordered.assign(sd=rolled.std().reset_index(level=0, drop=True))
    own = base.latest_before(ordered, starts, "player_id", ["sd"])["sd"].to_numpy()
    league = held.groupby("season")["runs"].std().sort_index().shift(1)
    league_sd = league.reindex(starts["season"].to_numpy()).to_numpy()
    deviation = np.where(np.isfinite(own), own - league_sd, 0.0)
    total = pd.Series(np.nan_to_num(deviation)).groupby(starts["game_pk"].to_numpy()).sum()
    logit = context.games.set_index("game_pk")["elo_logit"]
    return total.reindex(logit.index).fillna(0.0) * logit


def defence_balance(
    connection: duckdb.DuckDBPyConnection, sides: pd.DataFrame
) -> NDArray[np.float64]:
    """Tonight's starting infielders' prior ratings minus the outfielders', per side."""
    rows = connection.execute(
        "SELECT game_pk, is_home, CAST(fielding_pos AS INTEGER) AS position, fielder_rating "
        "FROM gold.fielder_defense_game WHERE is_starter"
    ).df()
    sign = np.where(rows["position"].isin(INFIELD), 1.0, 0.0)
    sign = np.where(rows["position"].isin(OUTFIELD), -1.0, sign)
    rows = rows.assign(value=sign * rows["fielder_rating"].fillna(0.0))
    totals = rows.groupby(["game_pk", "is_home"])["value"].sum()
    wanted = pd.MultiIndex.from_frame(sides[["game_pk", "is_home"]])
    balance: NDArray[np.float64] = totals.reindex(wanted).fillna(0.0).to_numpy()
    return balance


def ground_deviation(starts: pd.DataFrame, k: float = 100) -> NDArray[np.float64]:
    """Each starter's shrunk ground-out share minus the previous season's league share."""
    history = starts.assign(outs_batted=starts["ground"] + starts["air"])
    sums = base.prior_sums(
        history, starts, ["player_id"], ["ground", "outs_batted"], base.HISTORY_DAYS
    )
    league = base.league_rate(history, "ground", "outs_batted", starts["season"])
    share = base.shrunk(sums[:, 0], sums[:, 1], league, k)
    deviation: NDArray[np.float64] = np.nan_to_num(share - league)
    return deviation


def setting_split(starts: pd.DataFrame, column: str, k: float = 500) -> NDArray[np.float64]:
    """Runs per batter at tonight's ``column`` setting minus overall, shrunk (N87, N88)."""
    keyed = starts.assign(setting=starts[column].astype(int))
    split = base.prior_sums(
        keyed, keyed, ["player_id", "setting"], ["runs", "pa"], base.HISTORY_DAYS
    )
    overall = base.prior_sums(keyed, keyed, ["player_id"], ["runs", "pa"], base.HISTORY_DAYS)
    return base.split_deviation(split, overall, k)


def cold_split(starts: pd.DataFrame, k: float = 300) -> NDArray[np.float64]:
    """On a cold night, strikeouts minus walks per batter in cold starts against all (N89)."""
    history = starts[starts["season"] >= 2016].assign(margin=lambda rows: rows["k"] - rows["bb"])
    keyed = history.assign(setting=history["cold"].astype(int))
    wanted = starts.assign(setting=1)
    split = base.prior_sums(keyed, wanted, ["player_id", "setting"], ["margin", "pa"])
    overall = base.prior_sums(keyed, wanted, ["player_id"], ["margin", "pa"])
    value = base.split_deviation(split, overall, k)
    result: NDArray[np.float64] = np.where(starts["cold"], value, 0.0)
    return result


def last_start_walks(starts: pd.DataFrame) -> NDArray[np.float64]:
    """Walks per batter in the last start minus the longer rate (N90)."""
    held = starts[starts["pa"] > 0].assign(rate=lambda rows: rows["bb"] / rows["pa"])
    last = base.latest_before(held, starts, "player_id", ["rate"], within_days=365)["rate"]
    sums = base.prior_sums(starts, starts, ["player_id"], ["bb", "pa"], base.HISTORY_DAYS)
    with np.errstate(invalid="ignore", divide="ignore"):
        usual = sums[:, 0] / sums[:, 1]
    gap: NDArray[np.float64] = np.nan_to_num(last.to_numpy() - usual)
    return gap


def park_record(starts: pd.DataFrame, k: float = 200) -> NDArray[np.float64]:
    """Runs per batter in earlier starts at tonight's venue minus the career rate (N151)."""
    split = base.prior_sums(starts, starts, ["player_id", "venue_id"], ["runs", "pa"])
    overall = base.prior_sums(starts, starts, ["player_id"], ["runs", "pa"])
    return base.split_deviation(split, overall, k)


def table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """The seven B1 columns."""
    context = base.load_context(connection, last_season)
    starts = starter_history(connection, context)
    values = {
        "batted_field_diff": ground_deviation(starts) * defence_balance(connection, starts),
        "sp_site_diff": setting_split(starts, "is_home"),
        "sp_daynight_diff": setting_split(starts, "night"),
        "sp_cold_diff": cold_split(starts),
        "sp_last_bb_diff": last_start_walks(starts),
        "sp_park_diff": park_record(starts),
    }
    columns = {name: base.home_minus_away(starts, value) for name, value in values.items()}
    columns["volatility_x_elo"] = volatility(context, starts)
    return base.finish(context, columns)
