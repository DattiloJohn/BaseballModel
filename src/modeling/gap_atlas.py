r"""Where the models lose to the market: the model-minus-market error by game situation.

In plain words: looks for the kinds of games where the betting market predicts better than the
model.

200-ideas #3 (2026-11-17). For each model the atlas joins its out-of-sample prediction to the
no-vig closing price of the same game and splits the games by pre-game situations (a debut or
returning starter, an opener, the month, after the trade deadline, a doubleheader, Coors Field,
the weather, the size of the favourite, the size of the model-market disagreement). Per
situation it reports:

* **gap**: model Brier minus market Brier on the situation's games (positive: the market is
  better), with a calendar-day bootstrap interval;
* **excess**: the situation's gap minus the gap on every other game, with its own day bootstrap
  (positive: the model loses more here than elsewhere);
* **lean**: the mean of model minus market probability, oriented towards the side the situation
  is about (the debut starter's team, the favourite; the home team for a game-level situation)
  and for totals the over; positive means the model rates that side higher than the market
  does. Games where both sides are in the situation count in the gap but not the lean;
* **disagreement**: the mean absolute model-market difference.

Only 2021 is scored (:data:`ATLAS_SEASONS`): the market has closing prices from 2021, and
2022-2026 are the confirmation seasons, which must not steer what is built next (README §4).
The 2021 closes are the SBR ones in ``archive.platinum_game_odds`` and
``archive.platinum_game_spread_total``. Closing lines stay benchmarks: nothing here feeds a model.

Models: the Elo-anchored logistic (fitted walk-forward here, every month), the adopted V2 run
(``meta.model_run_predictions``, June-September) and the totals walk-forward run
(``meta.total_model_run_predictions``), whose over chance at the closing line is taken from its
negative binomial and, on a whole-run line, conditioned on no push, like the no-vig price.

Usage::

    python -m src.modeling.gap_atlas --out data/research/gap_atlas_2026-11-17
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON
from src.core.sql_helpers import SqlText
from src.modeling import model_experiments as me
from src.modeling.model_runs import ADOPTED_V2_RUN_ID
from src.totals.total_models import line_probabilities
from src.warehouse.warehouse import connect

logger = logging.getLogger(__name__)

ModelName: TypeAlias = Literal["elo_anchored", "v2", "totals"]
MODEL_NAMES: Final[tuple[ModelName, ...]] = ("elo_anchored", "v2", "totals")
FIRST_MARKET_SEASON: Final[int] = 2021
"""The first season with closing prices (SBR, ``archive``)."""
ATLAS_SEASONS: Final[tuple[int, ...]] = (2021,)
TOTALS_RUN_ID: Final[str] = "55807644ef044c86ad33871a9040b2f5"
"""``total walk-forward`` (2026-10-20), the totals model without the datapoint families."""
TRADE_DEADLINES: Final[dict[int, date]] = {2021: date(2021, 7, 30)}
COORS_TEAM_ID: Final[int] = 115
BOOTSTRAP_RESAMPLES: Final[int] = 2000
SEED: Final[int] = 20261117

DEBUT_CAREER_INNINGS: Final[float] = 15.0
"""A starter with fewer innings as a starter since 2016 (about his first three starts)."""
RETURN_DAYS: Final[int] = 20
"""A starter whose previous start this season was this many days ago or more (an injury proxy)."""
OPENER_INNINGS_PER_START: Final[float] = 3.5
SHORT_REST_DAYS: Final[int] = 3
BIG_FAVOURITE: Final[float] = 0.65
COIN_FLIP: Final[float] = 0.05
"""Market chance within this distance of 0.5."""
DISAGREEMENT_LEVELS: Final[tuple[float, ...]] = (0.05, 0.10)
INNINGS_DECIMALS: Final[int] = 6
MIN_GAMES: Final[int] = 30
"""A situation with fewer games, or a lean with fewer one-sided games, is not reported."""
MONEYLINE_ONLY: Final[frozenset[str]] = frozenset({"big favourite", "coin flip"})
"""Situations defined by the size of the favourite: a totals price is always near even."""


class Situation(NamedTuple):
    """A named pre-game situation and what it means."""

    name: str
    description: str
    oriented: bool
    """Its flag is +1 for the home side, -1 for the away side (the lean is turned to that side)."""


def check_seasons(seasons: Sequence[int]) -> None:
    """Raise unless every season has closing prices and is a choosing season.

    Raises:
        ValueError: For a season before :data:`FIRST_MARKET_SEASON` or after
            ``GRADER_LAST_TRAINING_SEASON`` (a confirmation season, README §4).
    """
    bad = [s for s in seasons if not FIRST_MARKET_SEASON <= s <= GRADER_LAST_TRAINING_SEASON]
    if bad or not seasons:
        raise ValueError(
            f"atlas seasons must lie in {FIRST_MARKET_SEASON}-{GRADER_LAST_TRAINING_SEASON} "
            f"(closing prices and a choosing season); got {list(seasons)}"
        )


# ---------------------------------------------------------------------------
# SQL (pure)
# ---------------------------------------------------------------------------
def _in_seasons(seasons: Sequence[int]) -> SqlText:
    return ", ".join(str(int(s)) for s in seasons)


def context_sql(seasons: Sequence[int]) -> SqlText:
    """One row per game: date, teams, doubleheader, weather and both starters' history.

    The starter columns of ``gold.pitcher_game_stats`` are as of before the game (season and
    career starts and innings, days since the previous start).
    """
    starter = "starts_std, ip_std, ip_career, days_rest"
    return f"""
        WITH sp AS (SELECT game_pk, is_home, {starter} FROM gold.pitcher_game_stats),
        dh AS (
            SELECT game_pk,
                   count(*) OVER (PARTITION BY local_date, home_team_id, away_team_id) > 1
                       AS doubleheader
            FROM silver.games
        )
        SELECT g.game_pk, g.local_date, g.season, g.home_team_id, g.away_team_id, dh.doubleheader,
               f.weather_temp_dome, f.weather_temp_cold, f.weather_temp_hot,
               f.weather_wind_out_strong, f.weather_wind_in_strong,
               f.home_day_after_night, f.away_day_after_night,
               h.starts_std AS home_starts, h.ip_std AS home_ip, h.ip_career AS home_ip_career,
               h.days_rest AS home_days_rest,
               a.starts_std AS away_starts, a.ip_std AS away_ip, a.ip_career AS away_ip_career,
               a.days_rest AS away_days_rest
        FROM silver.games AS g
        JOIN dh USING (game_pk)
        LEFT JOIN platinum.game_features AS f ON f.game_id = g.game_pk
        LEFT JOIN sp AS h ON h.game_pk = g.game_pk AND h.is_home
        LEFT JOIN sp AS a ON a.game_pk = g.game_pk AND NOT a.is_home
        WHERE g.season IN ({_in_seasons(seasons)})
        ORDER BY g.game_pk
    """


def moneyline_market_sql(seasons: Sequence[int]) -> SqlText:
    """The SBR no-vig closing home chance and the result, from ``archive.platinum_game_odds``."""
    return f"""
        SELECT gamePk AS game_pk, close_home_prob_novig AS market,
               CAST(home_score > away_score AS INTEGER) AS label
        FROM archive.platinum_game_odds
        WHERE close_home_prob_novig IS NOT NULL AND home_score <> away_score
          AND year(local_date) IN ({_in_seasons(seasons)})
    """


def total_market_sql(seasons: Sequence[int]) -> SqlText:
    """The SBR closing total, its no-vig over chance and the runs scored."""
    return f"""
        SELECT gamePk AS game_pk, total_close_total AS line,
               total_close_over_prob_novig AS market, home_score + away_score AS runs
        FROM archive.platinum_game_spread_total
        WHERE total_close_total IS NOT NULL AND total_close_over_prob_novig IS NOT NULL
          AND year(local_date) IN ({_in_seasons(seasons)})
    """


def saved_predictions_sql(table: str, run_id: str, columns: str, seasons: Sequence[int]) -> SqlText:
    """A saved run's out-of-sample predictions."""
    return f"""
        SELECT game_pk, {columns} FROM {table}
        WHERE run_id = '{run_id}' AND season IN ({_in_seasons(seasons)})
    """


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def elo_anchored_predictions(
    connection: duckdb.DuckDBPyConnection, seasons: Sequence[int]
) -> pd.Series[float]:
    """The production Elo-anchored logistic, walk-forward on seasons up to the last atlas season."""
    data = me.compact_data(connection)
    keep = data.seasons <= max(seasons)
    data = me.ExperimentData(
        data.features[keep], data.labels[keep], data.seasons[keep], data.dates[keep],
        data.game_ids[keep],
    )  # fmt: skip
    predictions = me.out_of_sample(data, me.compact_builder(me.logistic_model(0.01)))
    scored = predictions[predictions["season"].isin(seasons)]
    probability: pd.Series[float] = scored["probability"].rename("model")
    probability.index = probability.index.rename("game_pk")
    return probability


def over_chance(
    mean: NDArray[np.float64], size: NDArray[np.float64], line: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The negative binomial's over chance at ``line``, given no push (as a no-vig price is)."""
    chances = line_probabilities(mean, size, line)
    decided = chances.over + chances.under
    over: NDArray[np.float64] = chances.over / decided
    return over


def moneyline_games(
    connection: duckdb.DuckDBPyConnection, model: ModelName, seasons: Sequence[int]
) -> pd.DataFrame:
    """``model``'s home chance beside the market and the result (``game_pk`` index)."""
    market = connection.execute(moneyline_market_sql(seasons)).df().set_index("game_pk")
    if model == "elo_anchored":
        predictions = elo_anchored_predictions(connection, seasons)
    else:
        saved = connection.execute(
            saved_predictions_sql(
                "meta.model_run_predictions", ADOPTED_V2_RUN_ID, "probability", seasons
            )
        ).df()
        predictions = saved.set_index("game_pk")["probability"].rename("model")
    return market.join(predictions, how="inner")


def totals_games(connection: duckdb.DuckDBPyConnection, seasons: Sequence[int]) -> pd.DataFrame:
    """The totals model's over chance at the closing line beside the market (pushes dropped)."""
    market = connection.execute(total_market_sql(seasons)).df().set_index("game_pk")
    saved = connection.execute(
        saved_predictions_sql(
            "meta.total_model_run_predictions", TOTALS_RUN_ID, "mean, size", seasons
        )
    ).df()
    games = market.join(saved.set_index("game_pk"), how="inner")
    games = games[games["runs"] != games["line"]]
    games["model"] = over_chance(
        games["mean"].to_numpy(float), games["size"].to_numpy(float), games["line"].to_numpy(float)
    )
    games["label"] = (games["runs"] > games["line"]).astype(int)
    return games[["market", "label", "model"]]


# ---------------------------------------------------------------------------
# Situations (pure)
# ---------------------------------------------------------------------------
SITUATIONS: Final[tuple[Situation, ...]] = (
    Situation("all games", "every scored game", False),
    Situation("debut starter", f"under {DEBUT_CAREER_INNINGS:g} career innings as a starter", True),
    Situation("returning starter", f"previous start {RETURN_DAYS}+ days ago this season", True),
    Situation(
        "opener or bulk game",
        f"3+ starts this season averaging under {OPENER_INNINGS_PER_START:g} innings",
        True,
    ),
    Situation("short rest", f"{SHORT_REST_DAYS} days or fewer since the previous start", True),
    Situation("day after night", "either team played the night before", False),
    Situation("big favourite", f"market favourite at {BIG_FAVOURITE:.0%} or more", True),
    Situation("coin flip", f"market within {COIN_FLIP:.0%} of even", False),
    *(Situation(f"disagree {d:.0%}+", f"model and market {d:.0%} or more apart", True)
      for d in DISAGREEMENT_LEVELS),
    Situation("April", "games in March or April", False),
    Situation("May", "games in May", False),
    Situation("June", "games in June", False),
    Situation("July", "games in July", False),
    Situation("August", "games in August", False),
    Situation("September", "games in September or October", False),
    Situation("after the deadline", "after the trade deadline", False),
    Situation("doubleheader", "one of two games between the teams that day", False),
    Situation("Coors Field", "the Rockies at home", False),
    Situation("dome", "roof closed or fixed dome", False),
    Situation("cold", "under 55 °F", False),
    Situation("hot", "90 °F or more", False),
    Situation("wind out, strong", "wind blowing out, strong", False),
    Situation("wind in, strong", "wind blowing in, strong", False),
)  # fmt: skip


def _sided(home: pd.Series[bool], away: pd.Series[bool]) -> pd.Series[int]:
    """+1 where only the home side is in the situation, -1 only away, 2 both, 0 neither."""
    home_in, away_in = home.fillna(False).astype(bool), away.fillna(False).astype(bool)
    flag = home_in.astype(int) - away_in.astype(int)
    return flag.where(~(home_in & away_in), 2)


def _innings(values: pd.Series[float]) -> pd.Series[float]:
    """Innings summed from thirds, rounded: 15 innings is stored as 14.999999999999998."""
    return values.round(INNINGS_DECIMALS)


def _starter_flags(context: pd.DataFrame) -> dict[str, pd.Series[int]]:
    def side(rule: Callable[[str], pd.Series[bool]]) -> pd.Series[int]:
        return _sided(rule("home"), rule("away"))

    return {
        "debut starter": side(
            lambda s: _innings(context[f"{s}_ip_career"].fillna(0.0)) < DEBUT_CAREER_INNINGS
        ),
        "returning starter": side(
            lambda s: (context[f"{s}_starts"] >= 1) & (context[f"{s}_days_rest"] >= RETURN_DAYS)
        ),
        "opener or bulk game": side(
            lambda s: (
                (context[f"{s}_starts"] >= 3)
                & (_innings(context[f"{s}_ip"] / context[f"{s}_starts"]) < OPENER_INNINGS_PER_START)
            )
        ),
        "short rest": side(
            lambda s: (context[f"{s}_starts"] >= 1) & (context[f"{s}_days_rest"] <= SHORT_REST_DAYS)
        ),
    }


def _calendar_flags(context: pd.DataFrame) -> dict[str, pd.Series[int]]:
    month = pd.to_datetime(context["local_date"]).dt.month
    day = pd.to_datetime(context["local_date"]).dt.date
    deadline = context["season"].map(TRADE_DEADLINES)
    months = {"April": (3, 4), "May": (5,), "June": (6,), "July": (7,), "August": (8,),
              "September": (9, 10)}  # fmt: skip
    flags = {name: month.isin(values).astype(int) for name, values in months.items()}
    flags["after the deadline"] = (day > deadline).astype(int)
    return flags


def _setting_flags(context: pd.DataFrame) -> dict[str, pd.Series[int]]:
    columns = {
        "dome": "weather_temp_dome", "cold": "weather_temp_cold", "hot": "weather_temp_hot",
        "wind out, strong": "weather_wind_out_strong", "wind in, strong": "weather_wind_in_strong",
    }  # fmt: skip
    flags = {name: (context[column] == 1).astype(int) for name, column in columns.items()}
    flags["day after night"] = (
        (context["home_day_after_night"] == 1) | (context["away_day_after_night"] == 1)
    ).astype(int)
    flags["doubleheader"] = context["doubleheader"].fillna(False).astype(int)
    flags["Coors Field"] = (context["home_team_id"] == COORS_TEAM_ID).astype(int)
    return flags


def _market_flags(games: pd.DataFrame, oriented_market: bool) -> dict[str, pd.Series[int]]:
    market, model = games["market"], games["model"]
    ones: pd.Series[int] = pd.Series(1, index=games.index)
    favourite: pd.Series[int] = (
        ((market > 0.5).astype(int) - (market < 0.5).astype(int)) if oriented_market else ones
    )
    leaning: pd.Series[int] = (
        ((model > market).astype(int) - (model < market).astype(int)) if oriented_market else ones
    )
    strong = (market >= BIG_FAVOURITE) | (market <= 1 - BIG_FAVOURITE)
    flags: dict[str, pd.Series[int]] = {
        "coin flip": ((market - 0.5).abs() <= COIN_FLIP).astype(int),
        "big favourite": favourite.where(strong, 0),
    }
    for level in DISAGREEMENT_LEVELS:
        # oriented to the side the model likes more than the market does
        flags[f"disagree {level:.0%}+"] = leaning.where((model - market).abs() >= level, 0)
    return flags


def situation_flags(context: pd.DataFrame, games: pd.DataFrame, moneyline: bool) -> pd.DataFrame:
    """Each game's flag per :data:`SITUATIONS` (aligned to ``games``' index).

    A flag is 0 (out) or 1 (in); an oriented flag is +1 / -1 for the home / away side and 2 when
    both sides are in. For totals (``moneyline=False``) sides do not matter: any non-zero is in.
    """
    frame = context.set_index("game_pk").reindex(games.index)
    flags = {
        "all games": pd.Series(1, games.index),
        **_starter_flags(frame),
        **_calendar_flags(frame),
        **_setting_flags(frame),
        **_market_flags(games, oriented_market=moneyline),
    }
    names = [s.name for s in SITUATIONS if moneyline or s.name not in MONEYLINE_ONLY]
    table = pd.DataFrame({name: flags[name] for name in names}, index=games.index)
    if not moneyline:
        table = (table != 0).astype(int)
    return table.fillna(0).astype(int)


# ---------------------------------------------------------------------------
# Gaps (pure)
# ---------------------------------------------------------------------------
class GapResult(NamedTuple):
    """One situation's model-minus-market comparison."""

    games: int
    model_brier: float
    market_brier: float
    gap: float
    gap_low: float
    gap_high: float
    excess: float
    excess_low: float
    excess_high: float
    lean: float
    """NaN with fewer than :data:`MIN_GAMES` one-sided games (or none for totals' sides)."""
    one_sided: int
    disagreement: float


def day_bootstrap(
    difference: NDArray[np.float64],
    inside: NDArray[np.bool_],
    day_codes: NDArray[np.int64],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bootstrap draws (resampling whole days) of the mean inside and of inside minus outside."""
    days = int(day_codes.max()) + 1
    sums_in = np.bincount(day_codes, weights=difference * inside, minlength=days)
    count_in = np.bincount(day_codes, weights=inside.astype(float), minlength=days)
    sums_out = np.bincount(day_codes, weights=difference * ~inside, minlength=days)
    count_out = np.bincount(day_codes, weights=(~inside).astype(float), minlength=days)
    draws = np.random.default_rng(seed).integers(0, days, size=(resamples, days))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_in = sums_in[draws].sum(1) / count_in[draws].sum(1)
        mean_out = sums_out[draws].sum(1) / count_out[draws].sum(1)
    return mean_in, mean_in - mean_out


def situation_gap(
    games: pd.DataFrame, flag: pd.Series[int], day_codes: NDArray[np.int64]
) -> GapResult:
    """Gap, excess over the other games, oriented lean and disagreement for one situation."""
    model, market = games["model"].to_numpy(float), games["market"].to_numpy(float)
    label = games["label"].to_numpy(float)
    difference = (model - label) ** 2 - (market - label) ** 2
    values = flag.to_numpy(int)
    inside = values != 0
    orientation = np.where(np.abs(values) == 1, values, 0)
    oriented = orientation[inside] != 0
    lean_values = (orientation * (model - market))[inside][oriented]
    gap_draws, excess_draws = day_bootstrap(difference, inside, day_codes)
    rest = difference[~inside]
    return GapResult(
        games=int(inside.sum()),
        model_brier=float(((model - label) ** 2)[inside].mean()),
        market_brier=float(((market - label) ** 2)[inside].mean()),
        gap=float(difference[inside].mean()),
        gap_low=float(np.nanquantile(gap_draws, 0.025)),
        gap_high=float(np.nanquantile(gap_draws, 0.975)),
        excess=float(difference[inside].mean() - rest.mean()) if len(rest) else 0.0,
        excess_low=float(np.nanquantile(excess_draws, 0.025)) if len(rest) else 0.0,
        excess_high=float(np.nanquantile(excess_draws, 0.975)) if len(rest) else 0.0,
        lean=float(lean_values.mean()) if len(lean_values) >= MIN_GAMES else float("nan"),
        one_sided=len(lean_values),
        disagreement=float(np.abs(model - market)[inside].mean()),
    )


def gap_table(games: pd.DataFrame, flags: pd.DataFrame, dates: pd.Series[Any]) -> pd.DataFrame:
    """:class:`GapResult` per situation with any games, in :data:`SITUATIONS` order."""
    codes, _ = pd.factorize(pd.to_datetime(dates.reindex(games.index)).dt.normalize())
    day_codes = codes.astype(np.int64)
    rows = {
        name: situation_gap(games, flags[name], day_codes)._asdict()
        for name in flags.columns
        if (flags[name] != 0).sum() >= MIN_GAMES
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("situation")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def atlas(
    connection: duckdb.DuckDBPyConnection,
    model: ModelName,
    seasons: Sequence[int] = ATLAS_SEASONS,
) -> pd.DataFrame:
    """The gap table of ``model`` on ``seasons`` (checked by :func:`check_seasons`)."""
    check_seasons(seasons)
    context = connection.execute(context_sql(seasons)).df()
    moneyline = model != "totals"
    games = (
        moneyline_games(connection, model, seasons)
        if moneyline
        else totals_games(connection, seasons)
    )
    flags = situation_flags(context, games, moneyline)
    dates = context.set_index("game_pk")["local_date"]
    table = gap_table(games, flags, dates)
    table.insert(0, "model", model)
    return table


def format_table(table: pd.DataFrame) -> str:
    """The table with Brier columns rounded for reading."""
    shown = table.drop(columns=["model"]).copy()
    return shown.round({c: 4 for c in shown.columns if c != "games"}).to_string()


def main(argv: list[str] | None = None) -> int:
    """Write and print the gap atlas of every model."""
    parser = argparse.ArgumentParser(description="Model-minus-market error by game situation")
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    arguments.out.mkdir(parents=True, exist_ok=True)
    connection = connect(read_only=True)
    try:
        for model in arguments.models:
            table = atlas(connection, model)
            table.to_csv(arguments.out / f"{model}_gaps.csv")
            print(f"\n{model}\n{format_table(table)}")
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
