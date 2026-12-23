"""A club's record with its own debutants, as a prior for thin starters (README §9 item 51).

In plain words: a tested way to guess how a new pitcher will do, from how the club's earlier
newcomers did.

Experiments only, builds no table. A thin starter (under 15 career innings as a starter) gets his
club's runs per batter from its earlier debutants' first 100 batters, against all clubs'.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling import player_lines

THIN_OUTS: Final[int] = 45
"""15 innings as a starter."""
DEBUT_BATTERS: Final[int] = 100
WINDOW_DAYS: Final[int] = 1825
FIRST_DEBUT_SEASON: Final[int] = 2001
"""Play-by-play starts in 2000, so a first appearance that year may not be a debut."""
TUNING_SEASONS: Final[tuple[int, int]] = (2001, 2015)
SIDES: Final[tuple[str, str]] = ("home", "away")


def debut_records(lines: pd.DataFrame, first_years: pd.Series[float]) -> pd.DataFrame:
    """Debutants' appearances for their debut club while under 100 career batters.

    ``lines`` are pitcher lines, oldest first; ``first_years`` is each player's first MLB year
    from the crosswalk, which drops a veteran who only reappears in the play-by-play. A game
    finished on a later day is dropped first: it may not set a debut or count toward the 100.
    """
    lines = lines[lines["counted"]]
    first = lines.groupby("player_id", sort=False)[["season", "team_id"]].first()
    known = first_years.reindex(first.index)
    debutant = (first["season"] >= FIRST_DEBUT_SEASON) & ~(known < first["season"])
    rows = lines[lines["player_id"].isin(first.index[debutant])]
    earlier = rows.groupby("player_id", sort=False)["pa"].cumsum() - rows["pa"]
    club = first["team_id"].reindex(rows["player_id"]).to_numpy()
    kept = rows[(earlier < DEBUT_BATTERS) & (rows["team_id"] == club)]
    return kept[["game_pk", "player_id", "team_id", "season", "day", "runs", "pa"]]


def shrinkage_batters(records: pd.DataFrame) -> float:
    """``k`` by the method of moments over club-seasons of :data:`TUNING_SEASONS`.

    ``k`` is the sampling variance of runs per batter over the variance of clubs' true rates;
    infinite when the clubs differ no more than chance.
    """
    rows = records[records["season"].between(*TUNING_SEASONS)]
    season = rows.groupby("season")[["runs", "pa"]].sum()
    league = (season["runs"] / season["pa"]).reindex(rows["season"]).to_numpy()
    per_batter = float(((rows["runs"] - league * rows["pa"]) ** 2).sum() / rows["pa"].sum())
    units = rows.groupby(["season", "team_id"])[["runs", "pa"]].sum()
    unit_league = (season["runs"] / season["pa"]).reindex(units.index.get_level_values(0))
    gap = units["runs"] / units["pa"] - unit_league.to_numpy()
    observed = float((units["pa"] * gap**2).sum() / units["pa"].sum())
    between = observed - per_batter * len(units) / float(units["pa"].sum())
    return per_batter / between if between > 0 else float("inf")


def club_values(
    records: pd.DataFrame, queries: pd.DataFrame, shrinkage: float
) -> NDArray[np.float64]:
    """Each query club's shrunk runs per batter minus all clubs', over the window.

    ``queries`` has ``key`` (the club) and ``day``.
    """
    history = records.rename(columns={"team_id": "key"})
    own = player_lines.sums_before(history, queries, ["runs", "pa"], WINDOW_DAYS)
    league = player_lines.sums_before(
        history.assign(key=0), queries.assign(key=0), ["runs", "pa"], WINDOW_DAYS
    )
    rate = (league["runs"] / league["pa"]).fillna(0.0)
    values: NDArray[np.float64] = (
        (own["runs"] - rate * own["pa"]) / (own["pa"] + shrinkage)
    ).to_numpy()
    return np.nan_to_num(values)


def thin_starters(lines: pd.DataFrame, queries: pd.DataFrame) -> NDArray[np.bool_]:
    """Whether each query starter (``key``, ``day``) has under 15 innings in earlier starts.

    ``lines`` are the starters' own lines of earlier starts.
    """
    history = lines[lines["counted"]].rename(columns={"player_id": "key"})
    outs = player_lines.sums_before(history, queries, ["outs"])["outs"]
    thin: NDArray[np.bool_] = (outs < THIN_OUTS).to_numpy()
    return thin


def starter_lines(games: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    """The lines of the listed starters."""
    listed = pd.concat(
        [games[["game_pk", f"{side}_sp_id"]].set_axis(["game_pk", "player_id"], axis=1)
         for side in SIDES]
    )  # fmt: skip
    return lines.merge(listed, on=["game_pk", "player_id"])


def club_features(
    games: pd.DataFrame, lines: pd.DataFrame, first_years: pd.Series[float]
) -> pd.DataFrame:
    """Per ``game_pk``: ``club_prior_diff`` and ``thin_diff`` (home minus away)."""
    records = debut_records(lines, first_years)
    shrinkage = shrinkage_batters(records)
    starts = starter_lines(games, lines)
    values, thin = {}, {}
    for side in SIDES:
        starters = games[[f"{side}_sp_id", "day"]].set_axis(["key", "day"], axis=1)
        clubs = games[[f"{side}_team_id", "day"]].set_axis(["key", "day"], axis=1)
        thin[side] = thin_starters(starts, starters) & games[f"{side}_sp_id"].notna().to_numpy()
        values[side] = np.where(thin[side], club_values(records, clubs, shrinkage), 0.0)
    return pd.DataFrame(
        {
            "club_prior_diff": values["home"] - values["away"],
            "thin_diff": thin["home"].astype(float) - thin["away"].astype(float),
        },
        index=pd.Index(games["game_pk"], name="game_pk"),
    )


def first_mlb_years(connection: duckdb.DuckDBPyConnection) -> pd.Series[float]:
    """Each player's first MLB year (NaN when the crosswalk lacks it)."""
    frame = connection.execute(
        "SELECT mlbam_id, min(mlb_first_year) AS first_year FROM silver.player_xwalk "
        "WHERE mlbam_id IS NOT NULL GROUP BY mlbam_id"
    ).df()
    return frame.set_index("mlbam_id")["first_year"].astype(float)


def club_table(connection: duckdb.DuckDBPyConnection, last_season: int) -> pd.DataFrame:
    """:func:`club_features` from the warehouse through ``last_season``."""
    games = player_lines.load_games(connection)
    games = games[games["season"] <= last_season].reset_index(drop=True)
    lines = player_lines.load_lines(connection, "pitcher", player_lines.load_games(connection))
    return club_features(games, lines[lines["season"] <= last_season], first_mlb_years(connection))
