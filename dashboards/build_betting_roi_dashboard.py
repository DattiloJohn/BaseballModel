"""Compute the models' betting returns at the best price by hour and build ``betting_roi_dashboard.html``.

In plain words: builds the page showing what each model's bets would have won or lost.

For every game from 2024 on (the first season with per-book prices from The Odds API), the page
holds each book's moneyline and total at 6, 5, 4, 3, 2 and 1 hours before first pitch and at the
close, the out-of-sample predictions of each model, and the result. The page itself picks the bets:
for the books the viewer selects, it takes the best price on each side at the chosen hour, bets
the side whose model chance most exceeds that price's implied chance (the same edge rule as
``src.modeling.backtest.value_bets`` and ``src.totals.total_backtest.total_value_bets``), and settles it.

Predictions, all out of sample (each season predicted by models fitted on earlier seasons):

* **V2 ensemble**: the recorded walk-forward run ``src.modeling.model_runs.ADOPTED_V2_RUN_ID`` (June–September).
* **Elo-anchored** and **Elo alone**: ``src.modeling.elo_model.walk_forward`` (all months).
* **Totals model** and **compact totals model**: ``src.totals.total_backtest.out_of_sample_totals``
  with the totals notebook's inputs (June–October regulation games).
* **Strikeout model** and **compact strikeout model**: the starting pitcher's strikeouts,
  the two-part model ``src.strikeouts.strikeout_twopart.out_of_sample_twopart`` with the strikeout notebook's
  inputs, bet against each book's main strikeout prop line. The props were pulled 0-180 minutes
  before first pitch only, so this market has the hours 3, 2 and 1 and the close
  (:data:`STRIKEOUT_LEADS`).

The functions below the data section re-implement the page's betting rule in Python. The build
prints their returns at the page's default settings so the two can be checked against each other.

**Calibrated expected return.** A model's own expected return (its chance times the price, minus
1) is far above what its bets return, because picking the games with the largest edge picks the
games where the model is most wrong. The page also scores each bet with a calibrated chance,
``sigmoid(L(market) + c * (L(model) - L(market)))`` on the log-odds scale, where the market chance
is the books' median no-vig price at that hour and ``c`` (the weight on the model's disagreement
with it, kept between 0 and 1) is fitted on the seasons before the bet's season only
(:func:`calibration_weights`).

    python -m dashboards.build_betting_roi_dashboard            # compute and build (~5 minutes)
    python -m dashboards.build_betting_roi_dashboard --reuse    # rebuild the page from the data
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Final, Literal, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dashboards.page_builder import (
    DashboardData,
    compute_or_reuse,
    dashboard_files,
    refresh_time,
    reuse_argument_parser,
    write_page,
)
from src.features import feature_sets
from src.modeling import elo_model
from src.modeling.model_runs import ADOPTED_V2_RUN_ID
from src.odds.odds_api import close as odds_api_close
from src.odds.odds_join import MATCH_UNMATCHED
from src.strikeouts import (
    strikeout_backtest,
    strikeout_features,
    strikeout_twopart,
)
from src.totals import total_backtest, total_features, total_models
from src.warehouse.warehouse import connect

FILES = dashboard_files("betting_roi")
FIRST_SEASON: Final[int] = 2024
"""The Odds API per-book prices start in 2024."""
LEADS: Final[tuple[int, ...]] = (360, 300, 240, 180, 120, 60, 0)
"""Minutes before first pitch, earliest first. 0 is the close (at most 30 minutes before)."""
STRIKEOUT_LEADS: Final[tuple[int, ...]] = (180, 120, 60, 0)
"""The leads with strikeout prop prices (the props were pulled 0-180 minutes before first pitch)."""
BOOK_NAMES: Final[dict[str, str]] = {  # Odds API bookmaker key -> the name the page shows
    "betmgm": "BetMGM",
    "betrivers": "BetRivers",
    "draftkings": "DraftKings",
    "fanatics": "Fanatics",
    "fanduel": "FanDuel",
    "hardrockbet": "Hard Rock",
    "williamhill_us": "Caesars",
}
NO_SKILL: Final[str] = "No skill: every side at the best price"
"""The page's baseline: one unit on both sides of every game."""
MIN_CONSENSUS_BOOKS: Final[int] = 3
"""Books needed for the market-consensus reference at an hour."""
PROBABILITY_SCALE: Final[int] = 10_000
"""Probabilities are stored as whole ten-thousandths; 0 means missing."""
TOTAL_SCALE: Final[int] = 1_000
"""Expected totals and distribution sizes are stored as whole thousandths; 0 means missing."""
BULLPEN_GROUPS: Final[tuple[feature_sets.BullpenGroup, ...]] = ("rest", "roster", "available")
"""The V2 notebook's bullpen groups, which the totals inputs are built from."""
DEFAULT_MONTHS: Final[tuple[int, ...]] = (6, 7, 8, 9)
"""The page's default months: the V2 run's months."""
MIN_CALIBRATION_GAMES: Final[int] = 500
"""Settled games with a market chance needed to fit a model's weight for a season."""
MAX_WEIGHT_ITERATIONS: Final[int] = 50
"""Newton steps the market-weight fit takes at most."""
WEIGHT_CONVERGENCE: Final[float] = 1e-10
"""The market-weight fit stops once a Newton step is smaller than this."""

PriceGrid = list[list[list[int]]]
"""Prices as the page stores them: ``[lead][book][game]``, American odds, 0 where missing.

For strikeouts the last index is the start (a row of ``page_data["strikeouts"]["starts"]``).
"""
OverUnder = Literal["totals", "strikeouts"]
"""The over/under markets: game totals and pitcher strikeout props."""
STRIKEOUT_KEYS: Final[list[str]] = [
    strikeout_features.GAME_ID_COLUMN,
    strikeout_features.PITCHER_COLUMN,
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def lead_prices(
    connection: duckdb.DuckDBPyConnection,
    market: odds_api_close.Market,
    cutoffs: pd.DataFrame,
    leads: Sequence[int] = LEADS,
) -> pd.DataFrame:
    """Each book's usable price for each game at each lead.

    A lead's price is the book's last snapshot before (first pitch minus the lead), taken within
    30 minutes of it, with the same validity and outlier rules as the warehouse's close
    (:func:`src.odds.odds_api.close.market_closes` on cutoffs moved earlier by the lead).

    Raises:
        ValueError: If a (game, lead, book) has more than one usable price.
    """
    prices_by_lead = []
    for lead in leads:
        shifted = cutoffs.copy()
        shifted["cutoff_ts"] = shifted["cutoff_ts"] - pd.Timedelta(minutes=lead)
        closes, _ = odds_api_close.market_closes(connection, market, shifted)
        prices_by_lead.append(closes[closes["usable"]].assign(lead=lead))
    prices = pd.concat(prices_by_lead, ignore_index=True)
    duplicated = prices.duplicated(["game_pk", "lead", "bookmaker_key"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} (game, lead, book) prices are duplicated")
    return prices


def load_games(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Regular-season games from ``FIRST_SEASON`` on, with the result and the warehouse's closes."""
    games: pd.DataFrame = connection.execute(
        f"""SELECT g.game_pk, CAST(g.season AS INTEGER) AS season,
                   strftime(g.local_date, '%Y-%m-%d') AS date,
                   coalesce(o.away_code, g.away_team) AS away, coalesce(o.home_code, g.home_team) AS home,
                   g.home_score, g.away_score, g.is_tie,
                   CASE WHEN o.odds_match_conf <> '{MATCH_UNMATCHED}'
                        THEN o.close_home_prob_novig END AS close_home_prob,
                   CASE WHEN t.total_match_conf <> '{MATCH_UNMATCHED}'
                        THEN t.total_close_total END AS close_total,
                   CASE WHEN t.total_match_conf <> '{MATCH_UNMATCHED}'
                        THEN t.total_close_over_prob_novig END AS close_over_prob
            FROM silver.games g
            LEFT JOIN platinum.game_odds o ON o.gamePk = g.game_pk
            LEFT JOIN platinum.game_spread_total t ON t.gamePk = g.game_pk
            WHERE g.season >= {FIRST_SEASON}
            ORDER BY g.game_date, g.game_pk"""
    ).df()
    return games


def moneyline_predictions(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``game_pk, v2, elo_model, elo``: out-of-sample home-win chances."""
    v2 = connection.execute(
        "SELECT game_pk, probability AS v2 FROM meta.model_run_predictions WHERE run_id = ?",
        [ADOPTED_V2_RUN_ID],
    ).df()
    if v2.empty:
        raise ValueError(
            f"run {ADOPTED_V2_RUN_ID} has no predictions in meta.model_run_predictions"
        )
    elo = elo_model.walk_forward(elo_model.load_compact_frame(connection))
    elo = elo.rename(columns={"probability": "elo_model", "elo_prob_home": "elo"})
    merged: pd.DataFrame = elo[["game_pk", "elo_model", "elo"]].merge(v2, on="game_pk", how="outer")
    return merged


def total_predictions(
    connection: duckdb.DuckDBPyConnection, inputs: total_features.TotalInputs
) -> pd.DataFrame:
    """``game_pk, total_mean, total_size, compact_mean, compact_size``.

    The totals notebook's inputs and leak guard; every season from ``FIRST_SEASON`` on is
    predicted by models fitted on the earlier seasons only.
    """
    allowed = feature_sets.load_allowed_feature_columns(connection)
    frame = total_features.prepare_total_frame(inputs)
    v2_columns = feature_sets.build_feature_set(
        "v2",
        feature_sets.lineup_feature_columns(inputs.lineup_features),
        include_team_strength=True,
        bullpen_groups=BULLPEN_GROUPS,
    ).columns
    feature_set = total_features.build_total_feature_set(
        v2_columns, list(frame.columns), total_features.TOTAL_GROUPS
    )
    total_features.require_pre_game_total_features(
        feature_set, allowed, total_features.exempt_columns(inputs)
    )
    seasons = sorted(
        int(season)
        for season in frame[feature_sets.SEASON_COLUMN].unique()
        if season >= FIRST_SEASON
    )
    full = pd.concat(
        [
            total_backtest.out_of_sample_totals(frame, list(feature_set.columns), season)
            for season in seasons
        ]
    ).rename(columns={"mean": "total_mean", "size": "total_size"})
    compact = pd.concat(
        [
            total_backtest.out_of_sample_totals(
                frame,
                list(total_features.COMPACT_TOTAL_COLUMNS),
                season,
                builder=total_models.build_compact_total_model,
            )
            for season in seasons
        ]
    ).rename(columns={"mean": "compact_mean", "size": "compact_size"})
    predictions: pd.DataFrame = full.merge(compact, on="gamePk", how="outer").rename(
        columns={"gamePk": "game_pk"}
    )
    return predictions


def strikeout_predictions(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """``game_pk, pitcher_id, is_home, strikeouts, k_mean, k_size, kc_mean, kc_size`` per start.

    The strikeout notebook's inputs (every group) and leak guard; every season from
    ``FIRST_SEASON`` on is predicted by the two-part model (all inputs and compact) fitted on
    the earlier seasons only.
    """
    allowed = feature_sets.load_allowed_feature_columns(connection)
    inputs = strikeout_features.load_strikeout_inputs(connection)
    frame = strikeout_features.prepare_strikeout_frame(inputs)
    feature_set = strikeout_features.build_strikeout_feature_set(
        strikeout_features.STRIKEOUT_GROUPS
    )
    strikeout_features.require_pre_game_strikeout_features(feature_set, allowed)
    season_column = strikeout_features.SEASON_COLUMN
    seasons = sorted(
        int(season) for season in frame[season_column].unique() if season >= FIRST_SEASON
    )
    full = pd.concat(
        [
            strikeout_twopart.out_of_sample_twopart(
                frame, list(feature_set.columns), season
            ).predictions
            for season in seasons
        ]
    ).rename(columns={"mean": "k_mean", "size": "k_size"})
    compact = pd.concat(
        [
            strikeout_twopart.out_of_sample_twopart(
                frame,
                list(strikeout_features.COMPACT_STRIKEOUT_COLUMNS),
                season,
                builder=strikeout_twopart.TwoPartBuilder(*strikeout_twopart.compact_estimators()),
            ).predictions
            for season in seasons
        ]
    ).rename(columns={"mean": "kc_mean", "size": "kc_size"})
    outcome = frame.loc[
        frame[season_column] >= FIRST_SEASON,
        [*STRIKEOUT_KEYS, "is_home", strikeout_features.STRIKEOUT_COLUMN],
    ]
    predictions: pd.DataFrame = outcome.merge(
        full, on=STRIKEOUT_KEYS, how="left", validate="one_to_one"
    ).merge(compact, on=STRIKEOUT_KEYS, how="left", validate="one_to_one")
    return predictions


def strikeout_lead_lines(
    connection: duckdb.DuckDBPyConnection, leads: Sequence[int] = STRIKEOUT_LEADS
) -> pd.DataFrame:
    """Each book's main strikeout line per start at each lead.

    :func:`src.strikeouts.strikeout_backtest.load_book_lines` at every lead in ``leads``.

    Raises:
        ValueError: If a (start, lead, book) has more than one line.
    """
    players = strikeout_backtest.load_prop_players(connection)
    lines = pd.concat(
        [
            strikeout_backtest.load_book_lines(connection, lead, players).assign(lead=lead)
            for lead in leads
        ],
        ignore_index=True,
    )
    duplicated = lines.duplicated([*STRIKEOUT_KEYS, "lead", "bookmaker_key"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} (start, lead, book) lines are duplicated")
    return lines


def pitcher_names(players: pd.DataFrame) -> pd.DataFrame:
    """``game_pk, pitcher_id, pitcher``: one book name per matched pitcher (the first in order)."""
    named = players[players["mlbam_id"].notna()].copy()
    named[strikeout_features.PITCHER_COLUMN] = named["mlbam_id"].astype(int)
    first: pd.DataFrame = (
        named.groupby(STRIKEOUT_KEYS)["player_name"].min().rename("pitcher").reset_index()
    )
    return first


def strikeout_starts(
    predictions: pd.DataFrame, lines: pd.DataFrame, game_order: pd.Series[int]
) -> pd.DataFrame:
    """The modeled starts with a book line at some lead whose game is on the page, in page order.

    Starts are sorted by the game's position (``game``), the away starter first; ``row`` is the
    start's position on the page.
    """
    priced = lines[STRIKEOUT_KEYS].drop_duplicates()
    starts = predictions.merge(priced, on=STRIKEOUT_KEYS, how="inner", validate="one_to_one")
    position = pd.Series(np.arange(len(game_order)), index=game_order.to_numpy())
    starts = starts[starts["game_pk"].isin(position.index)].copy()
    starts["game"] = starts["game_pk"].map(position).astype(int)
    starts = starts.sort_values(["game", "is_home"]).reset_index(drop=True)
    starts["row"] = np.arange(len(starts))
    return starts


def strikeout_page_data(
    starts: pd.DataFrame, lines: pd.DataFrame, closes: pd.DataFrame, books: Sequence[str]
) -> dict[str, Any]:
    """The page's strikeout block: the starts, both models, the consensus close and price grids."""
    row_lines = lines.merge(starts[[*STRIKEOUT_KEYS, "row"]], on=STRIKEOUT_KEYS, how="inner")
    order = starts["row"]
    close = starts[STRIKEOUT_KEYS].merge(closes, on=STRIKEOUT_KEYS, how="left")
    strikeouts = starts[strikeout_features.STRIKEOUT_COLUMN]

    def prices(column: str, scale: int = 1) -> PriceGrid:
        return grid(row_lines, order, books, column, scale, STRIKEOUT_LEADS, key="row")

    return {
        "leads": list(STRIKEOUT_LEADS),
        "starts": {
            "game": [int(game) for game in starts["game"]],
            "pitcher": starts["pitcher"].fillna("").tolist(),
            "home": [int(bool(is_home)) for is_home in starts["is_home"]],
            "strikeouts": [int(count) for count in strikeouts],
        },
        "models": [
            {
                "key": "strikeout",
                "name": "Strikeout model",
                "mean": scaled(starts["k_mean"], TOTAL_SCALE),
                "size": scaled(starts["k_size"], TOTAL_SCALE),
            },
            {
                "key": "k_compact",
                "name": "Compact strikeout model",
                "mean": scaled(starts["kc_mean"], TOTAL_SCALE),
                "size": scaled(starts["kc_size"], TOTAL_SCALE),
            },
        ],
        "close_line": scaled(close["k_close_line"], 2),
        "close_over": scaled(close["k_close_over_prob_novig"], PROBABILITY_SCALE),
        "prices": {
            "line": prices("line", scale=2),
            "over": prices("over_price"),
            "under": prices("under_price"),
        },
    }


def resumed_games(connection: duckdb.DuckDBPyConnection) -> set[int]:
    """Games finished on a later day than they started (suspended and resumed).

    ``bronze.mlb_first_pitch`` lists such a game once per day it was played. Retrosheet marks
    them too, but publishes a season only after it ends, so this works for every season.
    """
    resumed = connection.execute(
        f"""SELECT game_pk FROM {odds_api_close.FIRST_PITCH_TABLE}
            WHERE status IN ('Final', 'Completed Early')
            GROUP BY game_pk HAVING count(DISTINCT local_date) > 1"""
    ).fetchall()
    return {int(game_pk) for (game_pk,) in resumed}


def settlement_flags(history: pd.DataFrame, resumed: set[int]) -> pd.DataFrame:
    """``game_pk, totals_action``: whether a totals bet on the game stands (1) or is void (0).

    A total stands on a regulation game (:func:`src.totals.total_features.history_sql`: nine innings,
    no tie) that was not suspended and finished on another day.
    """
    flags = history[["game_pk", total_features.REGULATION_COLUMN]].copy()
    regulation = (
        flags[total_features.REGULATION_COLUMN].astype("boolean").fillna(False).astype(bool)
    )
    stands = regulation & ~flags["game_pk"].isin(resumed)
    return pd.DataFrame({"game_pk": flags["game_pk"], "totals_action": stands.astype(int)})


def lead_consensus(prices: pd.DataFrame, minimum_books: int = MIN_CONSENSUS_BOOKS) -> pd.DataFrame:
    """``game_pk, lead, home_prob``: the median no-vig home chance over all books at each lead."""
    grouped = prices.groupby(["game_pk", "lead"])[odds_api_close.MONEYLINE.prob]
    consensus = grouped.agg(["median", "size"]).reset_index()
    consensus = consensus[consensus["size"] >= minimum_books]
    return consensus.rename(columns={"median": "home_prob"})[["game_pk", "lead", "home_prob"]]


def scaled(values: ArrayLike, scale: int) -> list[int]:
    """Whole multiples of ``1 / scale``, with missing values as 0."""
    multiples = np.asarray(values, dtype=np.float64) * scale
    return [int(value) for value in np.where(np.isfinite(multiples), np.round(multiples), 0)]


def grid(
    prices: pd.DataFrame,
    order: pd.Series[int],
    books: Sequence[str],
    column: str,
    scale: int = 1,
    leads: Sequence[int] = LEADS,
    key: str = "game_pk",
) -> PriceGrid:
    """``[lead][book]`` arrays of ``column`` aligned to the ``key`` values in ``order`` (0 where missing)."""
    game_position = pd.Series(np.arange(len(order)), index=order.to_numpy())
    page_prices = prices[prices[key].isin(game_position.index)]
    price_grid: PriceGrid = []
    for lead in leads:
        at_lead = page_prices[page_prices["lead"] == lead]
        per_book: list[list[int]] = []
        for book in books:
            values = np.zeros(len(order))
            book_prices = at_lead[at_lead["bookmaker_key"] == book]
            positions = game_position[book_prices[key]].to_numpy()
            values[positions] = book_prices[column].to_numpy(dtype=np.float64)
            per_book.append(
                scaled(values, scale) if scale != 1 else [int(value) for value in values]
            )
        price_grid.append(per_book)
    return price_grid


def compute() -> DashboardData:
    """Every number the page needs, from the warehouse (read-only)."""
    warnings.filterwarnings("ignore")
    with connect(read_only=True) as connection:
        cutoffs = odds_api_close.game_cutoffs(connection)
        moneyline = lead_prices(connection, odds_api_close.MONEYLINE, cutoffs)
        totals = lead_prices(connection, odds_api_close.TOTALS, cutoffs)
        games = load_games(connection)
        moneyline_models = moneyline_predictions(connection)
        inputs = total_features.load_total_inputs(connection)
        totals_models = total_predictions(connection, inputs)
        flags = settlement_flags(inputs.history, resumed_games(connection))
        strikeout_models_frame = strikeout_predictions(connection)
        strikeout_lines = strikeout_lead_lines(connection)
        strikeout_closes = strikeout_backtest.load_strikeout_closes(connection)
        names = pitcher_names(strikeout_backtest.load_prop_players(connection))
    priced = set(moneyline["game_pk"]) | set(totals["game_pk"])
    games = games[games["game_pk"].isin(priced)].reset_index(drop=True)
    games = (
        games.merge(moneyline_models, on="game_pk", how="left")
        .merge(totals_models, on="game_pk", how="left")
        .merge(flags, on="game_pk", how="left")
    )
    books = sorted(
        set(moneyline["bookmaker_key"])
        | set(totals["bookmaker_key"])
        | set(strikeout_lines["bookmaker_key"])
    )
    order = games["game_pk"]
    starts = strikeout_starts(strikeout_models_frame, strikeout_lines, order).merge(
        names, on=STRIKEOUT_KEYS, how="left", validate="one_to_one"
    )
    consensus = lead_consensus(moneyline)
    consensus_grid = []
    for lead in LEADS:
        at_lead = consensus[consensus["lead"] == lead].set_index("game_pk")["home_prob"]
        consensus_grid.append(scaled(order.map(at_lead), PROBABILITY_SCALE))
    regulation = games["totals_action"].fillna(0).astype(int)
    print(
        f"{len(games):,} games {games.groupby('season').size().to_dict()}; books {books}; "
        f"moneyline rows {len(moneyline):,}, totals rows {len(totals):,}; "
        f"strikeout starts {len(starts):,}, strikeout rows {len(strikeout_lines):,}",
        flush=True,
    )
    return {
        "built": refresh_time(),
        "v2_run": ADOPTED_V2_RUN_ID,
        "leads": list(LEADS),
        "books": [{"key": book, "name": BOOK_NAMES.get(book, book)} for book in books],
        "games": {
            "pk": [int(game_pk) for game_pk in games["game_pk"]],
            "date": games["date"].tolist(),
            "season": [int(season) for season in games["season"]],
            "away": games["away"].tolist(),
            "home": games["home"].tolist(),
            "away_score": [int(score) for score in games["away_score"]],
            "home_score": [int(score) for score in games["home_score"]],
            "tie": [int(bool(is_tie)) for is_tie in games["is_tie"].fillna(False)],
            "regulation": [int(stands) for stands in regulation],
        },
        "models": {
            "moneyline": [
                {"key": "v2", "name": "V2 ensemble", "p": scaled(games["v2"], PROBABILITY_SCALE)},
                {
                    "key": "elo_model",
                    "name": "Elo-anchored",
                    "p": scaled(games["elo_model"], PROBABILITY_SCALE),
                },
                {"key": "elo", "name": "Elo alone", "p": scaled(games["elo"], PROBABILITY_SCALE)},
            ],
            "totals": [
                {
                    "key": "total",
                    "name": "Totals model",
                    "mean": scaled(games["total_mean"], TOTAL_SCALE),
                    "size": scaled(games["total_size"], TOTAL_SCALE),
                },
                {
                    "key": "compact",
                    "name": "Compact totals model",
                    "mean": scaled(games["compact_mean"], TOTAL_SCALE),
                    "size": scaled(games["compact_size"], TOTAL_SCALE),
                },
            ],
        },
        "market": {
            "consensus": consensus_grid,
            "close_home": scaled(games["close_home_prob"], PROBABILITY_SCALE),
            "close_line": scaled(games["close_total"], 2),
            "close_over": scaled(games["close_over_prob"], PROBABILITY_SCALE),
        },
        "prices": {
            "moneyline": {
                "home": grid(moneyline, order, books, "home_price"),
                "away": grid(moneyline, order, books, "away_price"),
            },
            "totals": {
                "line": grid(totals, order, books, "total", scale=2),
                "over": grid(totals, order, books, "over_price"),
                "under": grid(totals, order, books, "under_price"),
            },
        },
        "strikeouts": strikeout_page_data(starts, strikeout_lines, strikeout_closes, books),
    }


# ---------------------------------------------------------------------------
# The page's betting rule, in Python
# ---------------------------------------------------------------------------
class Filters(NamedTuple):
    """The page's settings that decide which bets are placed."""

    lead_index: int
    """Position of the hour in ``page_data["leads"]``."""
    min_edge: float = 0.0
    """A side is bet only when its edge is above this."""
    books: tuple[int, ...] | None = None
    """Book positions in ``page_data["books"]``; ``None`` means every book."""
    seasons: tuple[int, ...] | None = None
    """Seasons to bet; ``None`` means every season."""
    months: tuple[int, ...] | None = None
    """Months to bet (1-12); ``None`` means every month."""


class Bet(NamedTuple):
    """One settled bet of one unit."""

    game: int
    """Position of the game in ``page_data["games"]`` (for strikeouts, of the start in
    ``page_data["strikeouts"]["starts"]``)."""
    side: str
    """``home`` or ``away``; ``over`` or ``under``."""
    book: int
    """Position of the book in ``page_data["books"]`` the price came from."""
    decimal: float
    """Decimal odds taken."""
    edge: float
    """Model chance minus the price's implied chance (NaN for the no-skill baseline)."""
    profit: float
    """Units won (negative when lost, 0 for a push or a void bet)."""
    staked: float
    """Units staked: 1, or 0 for a void bet."""
    line: float = float("nan")
    """The total's or prop's line (NaN for a moneyline bet)."""


def american_to_decimal(price: ArrayLike) -> NDArray[np.float64]:
    """Decimal odds of American prices (0, meaning missing, becomes NaN)."""
    american = np.asarray(price, dtype=np.float64)
    with np.errstate(divide="ignore"):
        decimal = np.where(american > 0, 1 + american / 100, 1 + 100 / -american)
    decimal_odds: NDArray[np.float64] = np.where(american == 0, np.nan, decimal)
    return decimal_odds


def _eligible(page_data: DashboardData, filters: Filters) -> NDArray[np.bool_]:
    """Games in the seasons and months ``filters`` allows."""
    games = page_data["games"]
    season = np.asarray(games["season"])
    month = np.array([int(date[5:7]) for date in games["date"]])
    keep = np.ones(len(season), dtype=bool)
    if filters.seasons is not None:
        keep &= np.isin(season, filters.seasons)
    if filters.months is not None:
        keep &= np.isin(month, filters.months)
    return keep


def _over_under_prices(page_data: DashboardData, market: OverUnder) -> dict[str, PriceGrid]:
    """The ``line``, ``over`` and ``under`` grids of an over/under market."""
    prices: dict[str, PriceGrid] = (
        page_data["prices"]["totals"] if market == "totals" else page_data["strikeouts"]["prices"]
    )
    return prices


def start_games(page_data: DashboardData) -> NDArray[np.int64]:
    """Position in ``page_data["games"]`` of each strikeout start's game."""
    return np.asarray(page_data["strikeouts"]["starts"]["game"], dtype=np.int64)


def _row_eligible(
    page_data: DashboardData, filters: Filters, market: OverUnder
) -> NDArray[np.bool_]:
    """The market's rows (games, or strikeout starts) in the seasons and months ``filters`` allows."""
    eligible = _eligible(page_data, filters)
    return eligible if market == "totals" else eligible[start_games(page_data)]


def _row_seasons(page_data: DashboardData, market: str) -> NDArray[np.int64]:
    """The season of each row of the market (games, or strikeout starts)."""
    seasons = np.asarray(page_data["games"]["season"], dtype=np.int64)
    return seasons[start_games(page_data)] if market == "strikeouts" else seasons


def _outcomes(
    page_data: DashboardData, market: OverUnder
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Each row's count (runs, or the starter's strikeouts) and whether a bet on it stands.

    A total stands on a regulation game only; every modeled start's prop stands (the starts of
    games called early are not in the strikeout frame, so their props are not on the page).
    """
    if market == "totals":
        games = page_data["games"]
        runs = np.asarray(games["home_score"]) + np.asarray(games["away_score"])
        return runs.astype(np.float64), np.asarray(games["regulation"]) == 1
    counts = np.asarray(page_data["strikeouts"]["starts"]["strikeouts"], dtype=np.float64)
    return counts, np.ones(len(counts), dtype=bool)


def _books(page_data: DashboardData, filters: Filters) -> tuple[int, ...]:
    """Positions of the books ``filters`` selects (every book when it names none)."""
    if filters.books is None:
        return tuple(range(len(page_data["books"])))
    return filters.books


def best_prices(
    prices: PriceGrid, lead_index: int, books: Sequence[int]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Best decimal price per game over ``books`` at a lead, and the book it came from (-1 if none).

    A tie goes to the first book in ``books``.
    """
    if not books:
        game_count = len(prices[lead_index][0]) if prices[lead_index] else 0
        return np.full(game_count, np.nan), np.full(game_count, -1, dtype=np.int64)
    decimal_by_book = np.column_stack(
        [american_to_decimal(prices[lead_index][book]) for book in books]
    )
    comparable = np.where(np.isnan(decimal_by_book), -np.inf, decimal_by_book)
    best_column = np.argmax(comparable, axis=1)
    best = comparable[np.arange(len(comparable)), best_column]
    has_price = np.isfinite(best)
    best_book = np.where(has_price, np.asarray(books)[best_column], -1)
    return np.where(has_price, best, np.nan), best_book


def _settle_moneyline(
    page_data: DashboardData, game: int, side: str, book: int, decimal: float, edge: float
) -> Bet:
    """A one-unit moneyline bet on ``side`` of ``game``, settled (a tie is void)."""
    games = page_data["games"]
    if games["tie"][game]:
        return Bet(game, side, book, decimal, edge, 0.0, 0.0)
    home_won = games["home_score"][game] > games["away_score"][game]
    won = home_won if side == "home" else not home_won
    return Bet(game, side, book, decimal, edge, decimal - 1 if won else -1.0, 1.0)


def _settle_total(
    page_data: DashboardData,
    game: int,
    side: str,
    book: int,
    decimal: float,
    edge: float,
    line: float,
    market: OverUnder = "totals",
) -> Bet:
    """A one-unit over/under bet on ``side`` of ``line``, settled (void when it does not stand).

    ``game`` is the market's row: a game for totals, a start for strikeouts (:func:`_outcomes`).
    """
    counts, stands = _outcomes(page_data, market)
    if not stands[game]:
        return Bet(game, side, book, decimal, edge, 0.0, 0.0, line)
    runs = float(counts[game])
    if runs == line:
        return Bet(game, side, book, decimal, edge, 0.0, 1.0, line)
    won = runs > line if side == "over" else runs < line
    return Bet(game, side, book, decimal, edge, decimal - 1 if won else -1.0, 1.0, line)


def moneyline_bets(
    page_data: DashboardData, probability: Sequence[int], filters: Filters
) -> list[Bet]:
    """Bets on the side whose chance most exceeds the best price's implied chance.

    ``probability`` is a model's home-win chance in ten-thousandths (0 = no prediction). A side
    is bet when its edge is above ``min_edge``; the home side wins a tie of edges.
    """
    books = _books(page_data, filters)
    moneyline_prices = page_data["prices"]["moneyline"]
    home, home_book = best_prices(moneyline_prices["home"], filters.lead_index, books)
    away, away_book = best_prices(moneyline_prices["away"], filters.lead_index, books)
    home_chance = np.asarray(probability, dtype=np.float64) / PROBABILITY_SCALE
    eligible = (
        _eligible(page_data, filters) & (home_chance > 0) & np.isfinite(home) & np.isfinite(away)
    )
    bets: list[Bet] = []
    for game in np.flatnonzero(eligible):
        home_edge = home_chance[game] - 1 / home[game]
        away_edge = (1 - home_chance[game]) - 1 / away[game]
        side = "home" if home_edge >= away_edge else "away"
        edge = max(home_edge, away_edge)
        if not edge > filters.min_edge:
            continue
        decimal = float(home[game] if side == "home" else away[game])
        book = int(home_book[game] if side == "home" else away_book[game])
        bets.append(_settle_moneyline(page_data, int(game), side, book, decimal, float(edge)))
    return bets


def total_bets(
    page_data: DashboardData,
    mean: Sequence[int],
    size: Sequence[int],
    filters: Filters,
    market: OverUnder = "totals",
) -> list[Bet]:
    """Bets on the (book, line, side) whose push-free chance most exceeds its implied chance.

    Chances come from the model's negative binomial (:func:`src.totals.total_models.line_probabilities`)
    at each book's own line. Ties go to the first book, then the over. Games that were not
    regulation games are void (no stake); a total on the line is a push (stake returned). With
    ``market="strikeouts"`` the rows are the starts and the lines each book's main strikeout prop.
    """
    prices = _over_under_prices(page_data, market)
    lead = filters.lead_index
    books = _books(page_data, filters)
    if not books:
        return []
    means = np.asarray(mean, dtype=np.float64) / TOTAL_SCALE
    sizes = np.asarray(size, dtype=np.float64) / TOTAL_SCALE
    predicted = (means > 0) & (sizes > 0)
    lines = np.column_stack(
        [np.asarray(prices["line"][lead][book], dtype=np.float64) / 2 for book in books]
    )
    over = np.column_stack([american_to_decimal(prices["over"][lead][book]) for book in books])
    under = np.column_stack([american_to_decimal(prices["under"][lead][book]) for book in books])
    quoted = (lines > 0) & np.isfinite(over) & np.isfinite(under)
    game_count, book_count = lines.shape
    chances = total_models.line_probabilities(
        np.repeat(np.where(predicted, means, 1.0), book_count),
        np.repeat(np.where(predicted, sizes, 1.0), book_count),
        np.where(quoted, lines, 0.5).ravel(),
    )
    over_chance = chances.over_without_push().reshape(game_count, book_count)
    with np.errstate(invalid="ignore"):
        over_edge = np.where(quoted, over_chance - 1 / over, -np.inf)
        under_edge = np.where(quoted, (1 - over_chance) - 1 / under, -np.inf)
    # columns alternate over, under for each book, so argmax ties go to the first book, then over
    edges = np.stack([over_edge, under_edge], axis=2).reshape(game_count, 2 * book_count)
    best_column = np.argmax(edges, axis=1)
    best_edge = edges[np.arange(game_count), best_column]
    eligible = _row_eligible(page_data, filters, market) & predicted
    eligible &= best_edge > filters.min_edge
    bets: list[Bet] = []
    for game in np.flatnonzero(eligible):
        book_column, side_index = divmod(int(best_column[game]), 2)
        side = "over" if side_index == 0 else "under"
        decimal = float((over if side == "over" else under)[game, book_column])
        line = float(lines[game, book_column])
        edge = float(best_edge[game])
        bets.append(
            _settle_total(
                page_data, int(game), side, books[book_column], decimal, edge, line, market
            )
        )
    return bets


def no_skill_moneyline_bets(page_data: DashboardData, filters: Filters) -> list[Bet]:
    """One unit on both sides of every game at the best price: the page's no-skill baseline.

    It needs no model, so ``min_edge`` does not apply; its return is the cost of the margin left
    after picking the best price.
    """
    books = _books(page_data, filters)
    moneyline_prices = page_data["prices"]["moneyline"]
    home, home_book = best_prices(moneyline_prices["home"], filters.lead_index, books)
    away, away_book = best_prices(moneyline_prices["away"], filters.lead_index, books)
    eligible = _eligible(page_data, filters) & np.isfinite(home) & np.isfinite(away)
    bets: list[Bet] = []
    for game in np.flatnonzero(eligible):
        game_position = int(game)
        bets.append(
            _settle_moneyline(
                page_data, game_position, "home", int(home_book[game]), float(home[game]), np.nan
            )
        )
        bets.append(
            _settle_moneyline(
                page_data, game_position, "away", int(away_book[game]), float(away[game]), np.nan
            )
        )
    return bets


class TotalQuote(NamedTuple):
    """One book's two-sided total for one game at one lead."""

    line: float
    book: int
    """Position of the book in ``page_data["books"]``."""
    over: int
    """American price of the over."""
    under: int
    """American price of the under."""


def _total_quotes(
    page_data: DashboardData,
    lead_index: int,
    game: int,
    books: Sequence[int],
    market: OverUnder = "totals",
) -> list[TotalQuote]:
    """The books in ``books`` quoting a line with both prices for row ``game`` at the lead."""
    prices = _over_under_prices(page_data, market)
    return [
        TotalQuote(
            line=prices["line"][lead_index][book][game] / 2,
            book=book,
            over=prices["over"][lead_index][book][game],
            under=prices["under"][lead_index][book][game],
        )
        for book in books
        if prices["line"][lead_index][book][game]
        and prices["over"][lead_index][book][game]
        and prices["under"][lead_index][book][game]
    ]


def _most_quoted_line(quotes: Sequence[TotalQuote]) -> float:
    """The line the most quotes share (ties: the lower line)."""
    books_per_line: dict[float, int] = {}
    for quote in quotes:
        books_per_line[quote.line] = books_per_line.get(quote.line, 0) + 1
    most = max(books_per_line.values())
    return min(line for line, books in books_per_line.items() if books == most)


def no_skill_total_bets(
    page_data: DashboardData, filters: Filters, market: OverUnder = "totals"
) -> list[Bet]:
    """One unit on the over and the under of every game at the best prices on the most-quoted line.

    The line is the one most of the selected books quote (ties: the lower line); the best price
    on each side is taken among the books quoting it (ties: the first book).
    """
    lead = filters.lead_index
    books = _books(page_data, filters)
    bets: list[Bet] = []
    for game in np.flatnonzero(_row_eligible(page_data, filters, market)):
        quotes = _total_quotes(page_data, lead, int(game), books, market)
        if not quotes:
            continue
        line = _most_quoted_line(quotes)
        at_line = [quote for quote in quotes if quote.line == line]
        for side in ("over", "under"):
            decimals = [
                float(american_to_decimal([quote.over if side == "over" else quote.under])[0])
                for quote in at_line
            ]
            best = int(np.argmax(decimals))
            bets.append(
                _settle_total(
                    page_data,
                    int(game),
                    side,
                    at_line[best].book,
                    decimals[best],
                    np.nan,
                    line,
                    market,
                )
            )
    return bets


# ---------------------------------------------------------------------------
# Calibrated expected return
# ---------------------------------------------------------------------------
def _logit(probability: ArrayLike) -> NDArray[np.float64]:
    """Log-odds of ``probability``."""
    chance = np.asarray(probability, dtype=np.float64)
    log_odds: NDArray[np.float64] = np.log(chance / (1 - chance))
    return log_odds


def calibrated_chance(market: ArrayLike, model: ArrayLike, weight: float) -> NDArray[np.float64]:
    """``sigmoid(L(market) + weight * (L(model) - L(market)))``: the model pulled toward the market."""
    market_logit = _logit(market)
    shifted = market_logit + weight * (_logit(model) - market_logit)
    chance: NDArray[np.float64] = 1 / (1 + np.exp(-shifted))
    return chance


def fit_market_weight(market: ArrayLike, model: ArrayLike, outcome: ArrayLike) -> float:
    """Weight ``c`` in ``logit P(outcome) = L(market) + c * (L(model) - L(market))``, kept in [0, 1].

    One-parameter logistic regression with the market's log-odds as a fixed offset (Newton's
    method; statsmodels is broken in this environment). Below 0 the model's disagreement points
    the wrong way, which is not used as a signal here, so the weight stops at 0: the market.
    """
    offset = _logit(market)
    gap = _logit(model) - offset
    observed = np.asarray(outcome, dtype=np.float64)
    weight = 0.0
    for _ in range(MAX_WEIGHT_ITERATIONS):
        chance = 1 / (1 + np.exp(-(offset + weight * gap)))
        curvature = float(np.sum(gap * gap * chance * (1 - chance)))
        if curvature <= 0:
            break
        step = float(np.sum(gap * (observed - chance))) / curvature
        weight += step
        if abs(step) < WEIGHT_CONVERGENCE:
            break
    return float(min(max(weight, 0.0), 1.0))


def _no_vig_over(over_price: int, under_price: int) -> float:
    """The over's implied chance with the margin removed (both sides scaled to sum to 1)."""
    over, under = american_to_decimal([over_price, under_price])
    return float((1 / over) / (1 / over + 1 / under))


def market_over_chance(
    page_data: DashboardData,
    lead_index: int,
    game: int,
    line: float,
    market: OverUnder = "totals",
) -> float:
    """The median no-vig over chance of every book quoting ``line`` at the lead.

    NaN with fewer than ``MIN_CONSENSUS_BOOKS`` such books. Every book counts, not only the ones
    the viewer picks, so the market chance does not move with the page's settings.
    """
    every_book = range(len(page_data["books"]))
    chances = [
        _no_vig_over(quote.over, quote.under)
        for quote in _total_quotes(page_data, lead_index, game, every_book, market)
        if quote.line == line
    ]
    return float(np.median(chances)) if len(chances) >= MIN_CONSENSUS_BOOKS else float("nan")


def modal_line(
    page_data: DashboardData, lead_index: int, game: int, market: OverUnder = "totals"
) -> float:
    """The line most books quote at the lead (ties: the lower line); NaN if none."""
    every_book = range(len(page_data["books"]))
    quotes = _total_quotes(page_data, lead_index, game, every_book, market)
    return _most_quoted_line(quotes) if quotes else float("nan")


def _moneyline_training(
    page_data: DashboardData, probability: Sequence[int], lead_index: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``market, model, home_won`` for the settled games with both chances."""
    games = page_data["games"]
    market = np.asarray(page_data["market"]["consensus"][lead_index], dtype=np.float64)
    model = np.asarray(probability, dtype=np.float64)
    keep = (market > 0) & (model > 0) & ~np.asarray(games["tie"], dtype=bool)
    home_won = np.asarray(games["home_score"]) > np.asarray(games["away_score"])
    return (
        np.where(keep, market / PROBABILITY_SCALE, np.nan),
        np.where(keep, model / PROBABILITY_SCALE, np.nan),
        home_won.astype(np.float64),
    )


def _totals_training(
    page_data: DashboardData,
    mean: Sequence[int],
    size: Sequence[int],
    lead_index: int,
    over_under: OverUnder = "totals",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``market, model, went_over`` at each row's most-quoted line (bets that stand, no push)."""
    runs, stands = _outcomes(page_data, over_under)
    game_count = len(runs)
    means = np.asarray(mean, dtype=np.float64) / TOTAL_SCALE
    sizes = np.asarray(size, dtype=np.float64) / TOTAL_SCALE
    lines = np.array(
        [modal_line(page_data, lead_index, game, over_under) for game in range(game_count)]
    )
    market = np.array(
        [
            market_over_chance(page_data, lead_index, game, lines[game], over_under)
            if np.isfinite(lines[game])
            else np.nan
            for game in range(game_count)
        ]
    )
    keep = (means > 0) & (sizes > 0) & np.isfinite(market) & stands & (runs != lines)
    chances = total_models.line_probabilities(
        np.where(keep, means, 1.0), np.where(keep, sizes, 1.0), np.where(keep, lines, 0.5)
    )
    return (
        np.where(keep, market, np.nan),
        np.where(keep, chances.over_without_push(), np.nan),
        (runs > lines).astype(np.float64),
    )


def _season_weights(
    training: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    game_season: NDArray[np.int64],
    seasons: Sequence[int],
) -> list[float | None]:
    """The market weight for each season, fitted on every earlier season's usable games.

    ``None`` where fewer than :data:`MIN_CALIBRATION_GAMES` earlier games qualify.
    """
    market, model, outcome = training
    usable = np.isfinite(market) & np.isfinite(model)
    weights: list[float | None] = []
    for target_season in seasons:
        earlier = usable & (game_season < target_season)
        if earlier.sum() < MIN_CALIBRATION_GAMES:
            weights.append(None)
            continue
        weight = fit_market_weight(market[earlier], model[earlier], outcome[earlier])
        weights.append(round(weight, 4))
    return weights


def calibration_weights(page_data: DashboardData) -> dict[str, Any]:
    """Each model's walk-forward weight ``c`` by lead and season (None: too few earlier games).

    ``{"seasons": [...], "moneyline": {key: [[c per season] per lead]}, "totals": {...},
    "strikeouts": {...}}`` (strikeouts per strikeout lead). The weight for a season is fitted on
    every earlier season's settled games (or starts), all months.
    """
    game_season = np.asarray(page_data["games"]["season"])
    seasons = sorted({int(season) for season in game_season})
    lead_indexes = range(len(page_data["leads"]))
    weights: dict[str, Any] = {"seasons": seasons, "moneyline": {}, "totals": {}, "strikeouts": {}}
    for model in page_data["models"]["moneyline"]:
        weights["moneyline"][model["key"]] = [
            _season_weights(
                _moneyline_training(page_data, model["p"], lead_index), game_season, seasons
            )
            for lead_index in lead_indexes
        ]
    for model in page_data["models"]["totals"]:
        weights["totals"][model["key"]] = [
            _season_weights(
                _totals_training(page_data, model["mean"], model["size"], lead_index),
                game_season,
                seasons,
            )
            for lead_index in lead_indexes
        ]
    if "strikeouts" not in page_data:  # data saved before the strikeout market
        return weights
    start_season = _row_seasons(page_data, "strikeouts")
    for model in page_data["strikeouts"]["models"]:
        weights["strikeouts"][model["key"]] = [
            _season_weights(
                _totals_training(page_data, model["mean"], model["size"], lead_index, "strikeouts"),
                start_season,
                seasons,
            )
            for lead_index in range(len(page_data["strikeouts"]["leads"]))
        ]
    return weights


def _weight(
    page_data: DashboardData, market: str, key: str | None, lead_index: int, game: int
) -> float | None:
    """The fitted weight for a bet's model, lead and season; 0 for the no-model references."""
    if key is None:
        return 0.0
    calibration = page_data["calibration"]
    season = int(_row_seasons(page_data, market)[game])
    season_position = calibration["seasons"].index(season)
    weight: float | None = calibration[market][key][lead_index][season_position]
    return weight


def moneyline_calibrated(
    page_data: DashboardData,
    bets: Sequence[Bet],
    probability: Sequence[int] | None,
    key: str | None,
    lead_index: int,
) -> NDArray[np.float64]:
    """Calibrated expected return of each bet (NaN without a market chance or a fitted weight).

    ``key`` is the model's key in ``page_data["calibration"]``; ``None`` (with ``probability`` None
    for the no-skill baseline) scores the bet at the market chance itself.
    """
    consensus = page_data["market"]["consensus"][lead_index]
    market = np.asarray(consensus, dtype=np.float64) / PROBABILITY_SCALE
    expected_returns = np.full(len(bets), np.nan)
    for bet_number, bet in enumerate(bets):
        weight = _weight(page_data, "moneyline", key, lead_index, bet.game)
        if weight is None or not market[bet.game] > 0:
            continue
        model = (
            market[bet.game] if probability is None else probability[bet.game] / PROBABILITY_SCALE
        )
        home_chance = float(calibrated_chance(market[bet.game], model, weight))
        side_chance = home_chance if bet.side == "home" else 1 - home_chance
        expected_returns[bet_number] = side_chance * bet.decimal - 1
    return expected_returns


def total_calibrated(
    page_data: DashboardData,
    bets: Sequence[Bet],
    mean: Sequence[int] | None,
    size: Sequence[int] | None,
    key: str | None,
    lead_index: int,
    over_under: OverUnder = "totals",
) -> NDArray[np.float64]:
    """Calibrated expected return of each over/under bet, at the market chance on the bet's line.

    The push chance is the model's (the market's no-vig price has none); with no model (the
    no-skill baseline) it is 0.
    """
    expected_returns = np.full(len(bets), np.nan)
    for bet_number, bet in enumerate(bets):
        weight = _weight(page_data, over_under, key, lead_index, bet.game)
        market = market_over_chance(page_data, lead_index, bet.game, bet.line, over_under)
        if weight is None or not np.isfinite(market):
            continue
        over_chance, push_chance = market, 0.0
        if mean is not None and size is not None:
            chances = total_models.line_probabilities(
                [mean[bet.game] / TOTAL_SCALE], [size[bet.game] / TOTAL_SCALE], [bet.line]
            )
            over_chance = float(calibrated_chance(market, chances.over_without_push()[0], weight))
            push_chance = float(chances.push[0])
        side_chance = over_chance if bet.side == "over" else 1 - over_chance
        win_chance = side_chance * (1 - push_chance)
        expected_returns[bet_number] = win_chance * bet.decimal + push_chance - 1
    return expected_returns


class Summary(NamedTuple):
    """Totals over a set of bets (void bets are left out)."""

    bets: int
    """Placed bets (void bets are not counted)."""
    wins: int
    losses: int
    pushes: int
    staked: float
    """Units staked."""
    profit: float
    """Units won, net of the stakes lost."""

    @property
    def roi(self) -> float:
        """Profit per unit staked (NaN with nothing staked)."""
        return self.profit / self.staked if self.staked else float("nan")


def summarize(bets: Sequence[Bet]) -> Summary:
    """Record, stake and profit of the placed (non-void) bets."""
    placed = [bet for bet in bets if bet.staked > 0]
    wins = sum(bet.profit > 0 for bet in placed)
    losses = sum(bet.profit < 0 for bet in placed)
    return Summary(
        bets=len(placed),
        wins=wins,
        losses=losses,
        pushes=len(placed) - wins - losses,
        staked=float(sum(bet.staked for bet in placed)),
        profit=float(sum(bet.profit for bet in placed)),
    )


def default_report(page_data: DashboardData) -> pd.DataFrame:
    """Returns at the page's default settings: every book, every season, June–September, edge above 0."""
    report_rows = []
    for lead_index, lead in enumerate(page_data["leads"]):
        filters = Filters(lead_index=lead_index, months=DEFAULT_MONTHS)

        def report_row(
            market: str, model_name: str, bets: Sequence[Bet], lead: int = lead
        ) -> dict[str, Any]:
            return {
                "market": market,
                "model": model_name,
                "lead": lead,
                **summarize(bets)._asdict(),
            }

        moneyline_models = [
            (model["name"], model["p"]) for model in page_data["models"]["moneyline"]
        ]
        consensus = page_data["market"]["consensus"][lead_index]
        moneyline_models.append(("Market consensus (no model)", consensus))
        for model_name, probability in moneyline_models:
            bets = moneyline_bets(page_data, probability, filters)
            report_rows.append(report_row("moneyline", model_name, bets))
        report_rows.append(
            report_row("moneyline", NO_SKILL, no_skill_moneyline_bets(page_data, filters))
        )
        for model in page_data["models"]["totals"]:
            bets = total_bets(page_data, model["mean"], model["size"], filters)
            report_rows.append(report_row("totals", model["name"], bets))
        report_rows.append(report_row("totals", NO_SKILL, no_skill_total_bets(page_data, filters)))
    strikeouts = page_data.get("strikeouts", {"leads": [], "models": []})
    for lead_index, lead in enumerate(strikeouts["leads"]):
        filters = Filters(lead_index=lead_index, months=DEFAULT_MONTHS)
        for model in strikeouts["models"]:
            bets = total_bets(page_data, model["mean"], model["size"], filters, "strikeouts")
            report_rows.append(
                {
                    "market": "strikeouts",
                    "model": model["name"],
                    "lead": lead,
                    **summarize(bets)._asdict(),
                }
            )
        no_skill = no_skill_total_bets(page_data, filters, "strikeouts")
        report_rows.append(
            {
                "market": "strikeouts",
                "model": NO_SKILL,
                "lead": lead,
                **summarize(no_skill)._asdict(),
            }
        )
    report = pd.DataFrame(report_rows)
    report["roi"] = report["profit"] / report["staked"]
    return report


def compute_with_calibration() -> DashboardData:
    """The page's data from the warehouse, with each model's calibration weights."""
    page_data = compute()
    page_data["calibration"] = calibration_weights(page_data)
    return page_data


def main() -> None:
    """Command-line entry point: compute (or reuse) the data, optionally report, write the page."""
    parser = reuse_argument_parser(__doc__)
    parser.add_argument(
        "--report", action="store_true", help="print the returns at the page's defaults"
    )
    arguments = parser.parse_args()
    page_data = compute_or_reuse(FILES, arguments.reuse, compute_with_calibration)
    if arguments.reuse:
        page_data["calibration"] = calibration_weights(page_data)
    if arguments.report:
        report = default_report(page_data)
        print(report.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    write_page(FILES, page_data)


if __name__ == "__main__":
    main()
