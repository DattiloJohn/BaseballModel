"""Comparable-player projections for thin histories (README §9 item 51).

In plain words: a tested way to guess how a little-known player will do, from similar players.

Experiments only, builds no table. A player with little recent history is projected toward what
similar earlier players did next, instead of toward the league. The value is that projection
minus the league-prior one, so it is zero for everyone with a full history.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.spatial.distance import cdist

from src.modeling import player_lines

WINDOW_DAYS: Final[int] = 1095
NEIGHBOURS: Final[int] = 100
PROFILE_SHRINKAGE: Final[float] = 100.0
"""Plate appearances of league rates mixed into a profile before distances are taken."""
MIN_SEASON_PA: Final[int] = 50
AGES: Final[tuple[int, int]] = (20, 34)
FIRST_DEBUT_SEASON: Final[int] = 2001
WOBA_WEIGHTS: Final[dict[str, float]] = {
    "bb": 0.69, "hbp": 0.72, "singles": 0.88, "doubles": 1.25, "triples": 1.58, "hr": 2.03,
}  # fmt: skip
COUNTS: Final[tuple[str, ...]] = ("pa", "k", "ibb", "no_woba", *WOBA_WEIGHTS)
RATES: Final[tuple[str, ...]] = ("k_rate", "bb_rate", "hr_rate", "babip")
SIDES: Final[tuple[str, str]] = ("home", "away")


class Role(BaseModel):
    """When a history counts as thin, and how much prior a projection mixes in."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    thin_below: int
    prior_weight: float


HITTER: Final[Role] = Role(thin_below=300, prior_weight=220.0)
STARTER: Final[Role] = Role(thin_below=400, prior_weight=300.0)


def woba_parts(counts: pd.DataFrame) -> tuple[pd.Series[float], pd.Series[float]]:
    """The numerator and denominator of wOBA."""
    numerator = counts[list(WOBA_WEIGHTS)] @ pd.Series(WOBA_WEIGHTS)
    return numerator, counts["pa"] - counts["ibb"] - counts["no_woba"]


def rate_parts(counts: pd.DataFrame) -> dict[str, tuple[pd.Series[float], pd.Series[float]]]:
    """Each rate's numerator and denominator (in-play hits are over balls put in play)."""
    hits = counts[["singles", "doubles", "triples"]].sum(axis=1)
    out_of_play = counts[["k", "bb", "ibb", "hbp", "hr", "no_woba"]].sum(axis=1)
    return {
        "k_rate": (counts["k"], counts["pa"]),
        "bb_rate": (counts["bb"], counts["pa"]),
        "hr_rate": (counts["hr"], counts["pa"]),
        "babip": (hits, counts["pa"] - out_of_play),
    }


def league_rates(totals: pd.DataFrame) -> pd.DataFrame:
    """The unshrunk rates of whole-league ``totals``."""
    parts = rate_parts(totals)
    return pd.DataFrame(
        {name: top / bottom for name, (top, bottom) in parts.items()}, index=totals.index
    )


def rates(counts: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    """Strikeout, walk, home-run and in-play hit rates, shrunk toward ``league``'s."""
    return pd.DataFrame(
        {
            name: (top + PROFILE_SHRINKAGE * league[name].to_numpy()) / (bottom + PROFILE_SHRINKAGE)
            for name, (top, bottom) in rate_parts(counts).items()
        },
        index=counts.index,
    )


def season_table(lines: pd.DataFrame, birth_years: pd.Series[float]) -> pd.DataFrame:
    """One row per player and season: counts, age, wOBA and shrunk rates."""
    counted = lines[lines["counted"]]
    table = counted.groupby(["player_id", "season"], as_index=False)[list(COUNTS)].sum()
    table["age"] = table["season"] - birth_years.reindex(table["player_id"]).to_numpy()
    league = league_rates(table.groupby("season")[list(COUNTS)].sum())
    table = table.join(rates(table, league.reindex(table["season"])))
    numerator, denominator = woba_parts(table)
    table["woba"] = numerator / denominator.where(denominator > 0)
    return table


def league_woba(seasons: pd.DataFrame) -> pd.Series[float]:
    """Each season's league wOBA."""
    numerator, denominator = woba_parts(seasons.groupby("season")[list(COUNTS)].sum())
    return numerator / denominator


def previous_season(held: pd.Index[int], season: int) -> float:
    """The latest season in ``held`` before ``season`` (2019 for 2021), NaN if there is none."""
    return float(held[held < season].max()) if (held < season).any() else float("nan")


def debut_prior(seasons: pd.DataFrame, season: int) -> pd.Series[float]:
    """Mean first-season wOBA by age of players who debuted before ``season``."""
    first = seasons.sort_values("season").drop_duplicates("player_id")
    debuts = first[first["season"].between(FIRST_DEBUT_SEASON, season - 1)].dropna(subset=["age"])
    debuts = debuts.dropna(subset=["woba"])
    ages = debuts["age"].clip(*AGES).astype(int)
    weighted = (debuts["woba"] * debuts["pa"]).groupby(ages).sum()
    prior = weighted / debuts["pa"].groupby(ages).sum()
    every = range(AGES[0], AGES[1] + 1)
    return prior.reindex(every).interpolate(limit_direction="both")


def comparable_pairs(seasons: pd.DataFrame, season: int) -> pd.DataFrame:
    """Player-seasons with the following season's wOBA, both finished before ``season``."""
    full = seasons[(seasons["pa"] >= MIN_SEASON_PA) & seasons["age"].notna()]
    following = full[["player_id", "season", "woba", "pa"]].rename(
        columns={"woba": "next_woba", "pa": "next_pa"}
    )
    following = following.assign(season=following["season"] - 1)
    pairs = full.merge(following, on=["player_id", "season"])
    return pairs[pairs["season"] <= season - 2].dropna(subset=["next_woba"])


def comparable_prior(pairs: pd.DataFrame, profiles: pd.DataFrame) -> NDArray[np.float64]:
    """The next-season wOBA of each profile's nearest comparable player-seasons.

    ``profiles`` has ``age`` and :data:`RATES`. Distances are over those, standardized by the
    pool; the neighbours' following seasons are averaged by their plate appearances.
    """
    columns = ["age", *RATES]
    pool = pairs[columns].to_numpy(dtype=float)
    centre, spread = pool.mean(axis=0), pool.std(axis=0)
    scaled = (pool - centre) / spread
    targets = (profiles[columns].to_numpy(dtype=float) - centre) / spread
    count = min(NEIGHBOURS, len(scaled))
    outcome, weight = pairs["next_woba"].to_numpy(), pairs["next_pa"].to_numpy(dtype=float)
    output = np.empty(len(targets))
    for start in range(0, len(targets), 500):
        distance = cdist(targets[start : start + 500], scaled)
        near = np.argpartition(distance, count - 1, axis=1)[:, :count]
        output[start : start + 500] = (outcome[near] * weight[near]).sum(1) / weight[near].sum(1)
    return output


def season_priors(
    seasons: pd.DataFrame, players: pd.Index[int], season: int, birth_years: pd.Series[float]
) -> pd.Series[float]:
    """Comparable-player prior of each of ``players`` going into ``season``.

    The profile is the previous three calendar years, shrunk toward the latest earlier
    season's league rates; a player with none takes the debut prior of his age. A player
    without a birth year takes NaN.
    """
    window = seasons[seasons["season"].between(season - 3, season - 1)]
    totals = window.groupby("player_id")[list(COUNTS)].sum().reindex(players).fillna(0.0)
    age = pd.Series(season - birth_years.reindex(players).to_numpy(), index=players)
    pairs = comparable_pairs(seasons, season)
    previous = previous_season(pd.Index(seasons["season"]), season)
    last = seasons[seasons["season"] == previous][list(COUNTS)].sum().to_frame().T
    repeated = pd.concat([league_rates(last)] * len(totals)).set_axis(players, axis=0)
    profiles = rates(totals, repeated).assign(age=age)
    priors = pd.Series(np.nan, index=players)
    seen = (totals["pa"] > 0) & age.notna()
    priors[seen] = comparable_prior(pairs, profiles[seen])
    fresh = (totals["pa"] == 0) & age.notna()
    by_age = debut_prior(seasons, season)
    priors[fresh] = by_age.reindex(age[fresh].clip(*AGES).astype(int)).to_numpy()
    return priors


def prior_values(
    lines: pd.DataFrame, queries: pd.DataFrame, birth_years: pd.Series[float], role: Role
) -> NDArray[np.float64]:
    """Comparable-prior projection minus league-prior projection for each query.

    ``queries`` has ``key`` (the player), ``day`` and ``season``. Zero when the history of the
    previous :data:`WINDOW_DAYS` is not thin, or the age is unknown.
    """
    seasons = season_table(lines, birth_years)
    history = lines[lines["counted"]].rename(columns={"player_id": "key"})
    totals = player_lines.sums_before(history, queries, ["pa"], WINDOW_DAYS)
    plate = totals["pa"].to_numpy()
    league = league_woba(seasons)
    values = np.zeros(len(queries))
    thin = plate < role.thin_below
    for season in np.unique(queries["season"].to_numpy()):
        rows = np.flatnonzero(thin & (queries["season"].to_numpy() == season))
        previous = previous_season(league.index, int(season))
        if len(rows) == 0 or np.isnan(previous):
            continue
        players = pd.Index(queries["key"].to_numpy()[rows]).unique()
        priors = season_priors(seasons, players, int(season), birth_years)
        gap = priors.reindex(queries["key"].to_numpy()[rows]).to_numpy() - league[int(previous)]
        share = role.prior_weight / (plate[rows] + role.prior_weight)
        values[rows] = np.nan_to_num(share * gap)
    return values


def comps_features(
    games: pd.DataFrame,
    lineups: pd.DataFrame,
    batters: pd.DataFrame,
    pitchers: pd.DataFrame,
    birth_years: pd.Series[float],
) -> pd.DataFrame:
    """Per ``game_pk``: ``hitters_diff`` and ``starters_diff`` (home minus away).

    ``games`` are the games wanting a value; the lines hold all the history they may use.
    """
    hitters = lineups.merge(games[["game_pk", "day", "season"]], on="game_pk")
    hitters["value"] = prior_values(
        batters, hitters.rename(columns={"mlbam_id": "key"}), birth_years, HITTER
    )
    lineup = hitters.groupby(["game_pk", "is_home"])["value"].mean().unstack()
    lineup = lineup.reindex(games["game_pk"])
    starters = {}
    for side in SIDES:
        queries = games[[f"{side}_sp_id", "day", "season"]]
        queries = queries.set_axis(["key", "day", "season"], axis=1)
        starters[side] = prior_values(pitchers, queries, birth_years, STARTER)
    return pd.DataFrame(
        {
            "hitters_diff": (lineup[True] - lineup[False]).to_numpy(),
            "starters_diff": starters["home"] - starters["away"],
        },
        index=pd.Index(games["game_pk"], name="game_pk"),
    )


def comps_table(
    connection: duckdb.DuckDBPyConnection, last_season: int, first_season: int = 2016
) -> pd.DataFrame:
    """:func:`comps_features` for games of ``first_season`` through ``last_season``."""
    every = player_lines.load_games(connection)
    batters = player_lines.load_lines(connection, "batter", every)
    pitchers = player_lines.load_lines(connection, "pitcher", every)
    games = every[every["season"].between(first_season, last_season)].reset_index(drop=True)
    lineups = connection.execute(
        "SELECT game_pk, is_home, mlbam_id FROM silver.lineup_actual "
        "WHERE batting_order BETWEEN 1 AND 9"
    ).df()
    births = connection.execute(
        "SELECT mlbam_id, min(birth_year) AS birth_year FROM silver.player_xwalk "
        "WHERE mlbam_id IS NOT NULL GROUP BY mlbam_id"
    ).df()
    return comps_features(
        games,
        lineups,
        batters[batters["season"] <= last_season],
        pitchers[pitchers["season"] <= last_season],
        births.set_index("mlbam_id")["birth_year"].astype(float),
    )
