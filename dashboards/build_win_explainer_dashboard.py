"""Compute the win-explainer results and build ``win_explainer_dashboard.html``.

In plain words: builds the page explaining why each game was won.

Reads the warehouse through ``src.analysis.win_explainer`` (read-only), embeds the results in
``win_explainer_template.html`` and writes one self-contained page:

* **One game**: any game's margin as its largest pieces, from the winner's side.
* **All games**: how much of the margin's variation each piece carries.
* **Improvement finder**: for each piece, how well the model's pre-game inputs predict it,
  how well its own lag-1 history does, and what the history would add. Run against both input
  sets: the adopted V2 baseline and V2 plus the player groups.
* **Model misses**: which pieces account for what the recorded walk-forward run did not see
  coming.

Everything on the page describes finished games. Nothing here is a model input, and the
finder is a screen with plain linear models, not the pre-registered adoption test.

    python -m dashboards.build_win_explainer_dashboard            # compute and build (~1 minute)
    python -m dashboards.build_win_explainer_dashboard --reuse    # rebuild the page from the data
"""

from __future__ import annotations

import datetime
import warnings
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd

from dashboards.page_builder import (
    DashboardData,
    dashboard_files,
    json_safe,
    refresh_time,
    run_builder,
)
from src.analysis import win_explainer
from src.core.sql_helpers import table_exists
from src.modeling import model_experiments
from src.modeling.model_runs import ADOPTED_V2_RUN_ID
from src.warehouse.warehouse import connect

FILES = dashboard_files("win_explainer")
DECIMALS = 6
"""Decimals every share, R² and Brier on the page is rounded to."""
RUNS_SCALE: Final[int] = 100
"""Per-game pieces are stored as whole hundredths of a run to keep the page small."""
EPOCH: Final[datetime.date] = datetime.date(2016, 1, 1)
"""Game dates are stored as whole days since this date."""
BASE_NAMES: Final[tuple[str, ...]] = (
    "empty",
    "1st",
    "2nd",
    "1st 2nd",
    "3rd",
    "1st 3rd",
    "2nd 3rd",
    "loaded",
)
"""Run-expectancy rows in the order of the warehouse's base code (1 first, 2 second, 4 third)."""
HOME_WIN: Final[str] = "home_win"
"""The winner target the finder predicts beside the pieces: 1 when the home team won."""
PROBABILITY_RANGE: Final[tuple[float, float]] = (0.01, 0.99)
"""A linear model of the 0/1 label can stray outside (0, 1); its predictions are kept here."""
INPUT_SETS: Final[tuple[tuple[str, str], ...]] = (
    ("baseline", "V2 baseline"),
    ("player", "V2 + player groups"),
)
"""The finder's input sets: (key, label as the page shows it)."""


def rounded(value: object) -> Any:
    """``value`` made JSON-safe and rounded to the page's :data:`DECIMALS`."""
    return json_safe(value, DECIMALS)


def counterpart(name: str) -> str:
    """The piece ``name`` becomes when a game is seen from the other team's side."""
    if name.startswith("hit_"):
        return "pit_" + name.removeprefix("hit_")
    if name.startswith("pit_"):
        return "hit_" + name.removeprefix("pit_")
    return name


def piece_rows() -> list[dict[str, Any]]:
    """Every piece's label, group, nature and definition, with its counterpart's position."""
    piece_names = list(win_explainer.PIECE_NAMES)
    return [
        {
            "name": piece.name,
            "group": piece.group,
            "label": piece.label,
            "nature": piece.nature,
            "definition": piece.definition,
            "swap": piece_names.index(counterpart(piece.name)),
        }
        for piece in win_explainer.PIECES
    ]


def encode_games(pieces: pd.DataFrame, probability: pd.Series[float]) -> dict[str, Any]:
    """Every game, column by column, for the page's game picker.

    Team and starter names are stored once and referred to by position; dates are days since
    :data:`EPOCH`; pieces are hundredths of a run from the home side, 24 per game in
    :data:`src.analysis.win_explainer.PIECE_NAMES` order; ``probability`` is the model's home-win
    probability in thousandths, where the recorded run has one.
    """
    teams = sorted(set(pieces["home_team"]) | set(pieces["away_team"]))
    starters = sorted(
        set(pieces["home_starter"].fillna("")) | set(pieces["away_starter"].fillna(""))
    )
    team_position = {name: position for position, name in enumerate(teams)}
    starter_position = {name: position for position, name in enumerate(starters)}
    days_since_epoch = (pd.to_datetime(pieces["local_date"]) - pd.Timestamp(EPOCH)).dt.days
    game_probability = probability.reindex(pieces.index)
    piece_runs = pieces[list(win_explainer.PIECE_NAMES)].to_numpy(float)
    scaled_pieces = np.rint(piece_runs * RUNS_SCALE).astype(int)
    return {
        "epoch": EPOCH.isoformat(),
        "scale": RUNS_SCALE,
        "teams": teams,
        "starters": starters,
        "pk": [int(game_pk) for game_pk in pieces.index],
        "season": [int(season) for season in pieces["season"]],
        "day": [int(days) for days in days_since_epoch],
        "home": [team_position[name] for name in pieces["home_team"]],
        "away": [team_position[name] for name in pieces["away_team"]],
        "home_score": [int(score) for score in pieces["home_score"]],
        "away_score": [int(score) for score in pieces["away_score"]],
        "home_starter": [starter_position[name] for name in pieces["home_starter"].fillna("")],
        "away_starter": [starter_position[name] for name in pieces["away_starter"].fillna("")],
        "probability": [
            None if pd.isna(chance) else round(float(chance) * 1000) for chance in game_probability
        ],
        "values": scaled_pieces.ravel().tolist(),
    }


def importance_rows(pieces: pd.DataFrame) -> list[dict[str, Any]]:
    """:func:`src.analysis.win_explainer.importance` as one record per piece."""
    importance = win_explainer.importance(pieces)
    return [
        {
            "name": name,
            **{column: rounded(importance.loc[name, column]) for column in importance.columns},
        }
        for name in importance.index
    ]


def finder_set(
    inputs: pd.DataFrame,
    histories: pd.DataFrame,
    targets: pd.DataFrame,
    data: model_experiments.ExperimentData,
) -> dict[str, Any]:
    """How well one input set predicts every piece, the margin and the winner.

    Each target is predicted three times, season by season from earlier seasons only: from the
    inputs, from the histories, and from both.

    Args:
        inputs: The model's pre-game inputs, one row per game.
        histories: :func:`src.analysis.win_explainer.history_features` for the same games.
        targets: The play pieces, ``margin`` and :data:`HOME_WIN`, aligned to ``inputs``.
        data: The model frame the rows come from (seasons, dates, labels, game ids).

    Returns:
        ``pieces`` (one record per play piece), ``margin`` (the same R² figures for the margin
        itself), ``totals`` (the shares summed over the pieces) and ``win`` (the Brier
        screen). R² figures are out-of-sample; shares are parts of the margin's out-of-sample
        variation.
    """
    seasons, dates = data.seasons, data.dates
    margin_name = win_explainer.MARGIN
    from_inputs, season_mean = win_explainer.walk_forward_ridge(inputs, targets, seasons)
    from_history, _ = win_explainer.walk_forward_ridge(histories, targets, seasons)
    inputs_and_history = pd.concat([inputs, histories], axis=1)
    from_both, _ = win_explainer.walk_forward_ridge(inputs_and_history, targets, seasons)
    r2_scores = pd.DataFrame(
        {
            "r2_inputs": win_explainer.out_of_sample_r2(targets, from_inputs, season_mean),
            "r2_history": win_explainer.out_of_sample_r2(targets, from_history, season_mean),
            "r2_both": win_explainer.out_of_sample_r2(targets, from_both, season_mean),
        }
    )
    gain = win_explainer.paired_gain(
        targets, from_inputs, from_both, season_mean, dates
    ).add_prefix("gain_")
    scored = from_inputs.notna().all(axis=1)
    play_pieces = list(win_explainer.PLAY_PIECES)
    actual_pieces = targets.loc[scored, play_pieces]
    expected_pieces = season_mean.loc[scored, play_pieces]
    margin = targets.loc[scored, margin_name]
    expected_margin = season_mean.loc[scored, margin_name]
    pieces_from_inputs = from_inputs.loc[scored, play_pieces]
    pieces_from_both = from_both.loc[scored, play_pieces]

    def share_of_margin(pieces: pd.DataFrame) -> pd.Series[float]:
        return win_explainer.margin_share(pieces, expected_pieces, margin, expected_margin)

    shares = pd.DataFrame(
        {
            "share": share_of_margin(actual_pieces),
            "anticipated": share_of_margin(pieces_from_inputs),
            "anticipated_both": share_of_margin(pieces_from_both),
        }
    )
    extra = win_explainer.margin_share_gain(
        pieces_from_inputs, pieces_from_both, margin, expected_margin, dates[scored]
    ).add_prefix("extra_")
    piece_records = []
    for name in play_pieces:
        record = {"name": name}
        for table in (shares, r2_scores, gain, extra):
            record.update({column: rounded(table.loc[name, column]) for column in table.columns})
        piece_records.append(record)
    margin_record = {
        column: rounded(table.loc[margin_name, column])
        for table in (r2_scores, gain)
        for column in table.columns
    }
    return {
        "inputs": int(inputs.shape[1]),
        "games": int(scored.sum()),
        "pieces": piece_records,
        "margin": margin_record,
        "totals": {column: rounded(shares[column].sum()) for column in shares.columns},
        "win": win_screen(from_inputs[HOME_WIN], from_both[HOME_WIN], data),
    }


def win_screen(
    base: pd.Series[float], candidate: pd.Series[float], data: model_experiments.ExperimentData
) -> dict[str, dict[str, Any]]:
    """Walk-forward Brier of two sets of home-win predictions, scored as experiments are.

    The predictions are a linear model of the home-win label (the same ridge as the pieces),
    kept inside :data:`PROBABILITY_RANGE`. Scoring is the project's protocol
    (:func:`src.modeling.model_experiments.score_experiment`): June to September, the selection and
    confirmation periods, a day-block interval and the adoption rule. It screens the
    histories as a block; it is not the registered test.
    """

    def scored(probability: pd.Series[float]) -> pd.DataFrame:
        """``probability`` with each game's label, date and season, as the scorer reads them."""
        frame = pd.DataFrame(
            {
                "label": data.labels,
                "probability": probability.clip(*PROBABILITY_RANGE),
                "date": data.dates,
                "season": data.seasons,
            }
        )
        return frame.set_index(data.game_ids.to_numpy()).dropna(subset=["probability"])

    baseline = scored(base)
    baseline_scores = model_experiments.score_experiment(baseline, baseline)
    results: dict[str, dict[str, Any]] = {}
    for period, result in model_experiments.score_experiment(scored(candidate), baseline).items():
        results[period] = {
            "games": result.games,
            "brier_inputs": rounded(baseline_scores[period].brier),
            "brier_both": rounded(result.brier),
            "difference": rounded(result.brier_difference),
            "ci_low": rounded(result.ci_low),
            "ci_high": rounded(result.ci_high),
            "seasons_improved": result.seasons_improved,
            "seasons": result.seasons,
            "meets_rule": result.meets_rule,
        }
    return results


def finder(
    connection: duckdb.DuckDBPyConnection, pieces: pd.DataFrame, histories: pd.DataFrame
) -> dict[str, Any]:
    """The improvement finder for both input sets, on the model frame's games."""
    player_family = model_experiments.PLAYER_FAMILY.columns
    data = model_experiments.v2_data(connection, False, extra_columns=player_family)
    player_columns = [column for column in player_family if column in data.features.columns]
    not_baseline = {*player_columns, *model_experiments.BOOKKEEPING_COLUMNS}
    baseline_columns = [column for column in data.features.columns if column not in not_baseline]
    columns_by_set = {"baseline": baseline_columns, "player": [*baseline_columns, *player_columns]}
    game_ids = data.game_ids.to_numpy()
    targets = (
        pieces.loc[game_ids, [*win_explainer.PLAY_PIECES, win_explainer.MARGIN]]
        .astype(float)
        .set_axis(data.features.index, axis=0)
    )
    targets[HOME_WIN] = data.labels.astype(float)
    aligned_histories = histories.reindex(game_ids).set_axis(data.features.index, axis=0)
    input_set_results = []
    for key, label in INPUT_SETS:
        inputs = data.features[columns_by_set[key]]
        result = finder_set(inputs, aligned_histories, targets, data)
        result.update({"key": key, "label": label})
        input_set_results.append(result)
        print(f"finder: {label} done", flush=True)
    seasons = sorted(int(season) for season in data.seasons.unique())
    return {
        "sets": input_set_results,
        "games": len(data.features),
        "first_season": seasons[0],
        "scored_seasons": seasons[1:],
        "histories": len(aligned_histories.columns),
        "windows": win_explainer.WINDOWS.model_dump(),
    }


def recorded_probabilities(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[str, pd.Series[float]] | None:
    """The pinned run's name and its home-win probabilities by ``game_pk``, if it is recorded."""
    if not table_exists(connection, "meta", "model_runs"):
        return None
    found = connection.execute(
        "SELECT name FROM meta.model_runs WHERE run_id = ?", [ADOPTED_V2_RUN_ID]
    ).fetchone()
    if found is None:
        return None
    predictions = connection.execute(
        "SELECT game_pk, probability FROM meta.model_run_predictions WHERE run_id = ?",
        [ADOPTED_V2_RUN_ID],
    ).df()
    return str(found[0]), predictions.set_index("game_pk")["probability"]


def misses(pieces: pd.DataFrame, run: str, probability: pd.Series[float]) -> dict[str, Any]:
    """Which pieces account for what the recorded run did not see coming."""
    shares = win_explainer.surprise_shares(pieces, probability)
    return {
        "run": run,
        "games": int(pieces.index.isin(probability.dropna().index).sum()),
        "rows": [
            {
                "name": name,
                "surprise_share": rounded(shares.loc[name, "surprise_share"]),
                "variance_share": rounded(shares.loc[name, "variance_share"]),
            }
            for name in shares.index
        ],
    }


def reference_tables(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Each season's run expectancy and event values: the numbers the pieces are built on."""
    expectancy = connection.execute(win_explainer.run_expectancy_sql()).df()
    event_values = connection.execute(win_explainer.event_value_sql()).df()
    return {
        "bases": list(BASE_NAMES),
        "run_expectancy": {
            str(season): [
                [
                    rounded(
                        season_rows.set_index(["bases", "outs"])["expected_runs"].get(
                            (base_code, outs)
                        )
                    )
                    for outs in range(3)
                ]
                for base_code in range(len(BASE_NAMES))
            ]
            for season, season_rows in expectancy.groupby("season")
        },
        "event_values": {
            str(season): {
                str(outcome): rounded(value)
                for outcome, value in zip(
                    season_rows["outcome"], season_rows["event_value"], strict=True
                )
            }
            for season, season_rows in event_values.groupby("season")
        },
    }


def compute() -> DashboardData:
    """Compute every number the page shows, from the warehouse."""
    warnings.filterwarnings("ignore")
    with connect(read_only=True) as connection:
        team_games, games = (
            win_explainer.load_team_games(connection),
            win_explainer.load_games(connection),
        )
        pieces = win_explainer.game_pieces(team_games, games)
        largest_gap = win_explainer.check_identity(pieces)
        print(
            f"{len(pieces):,} games split into pieces; largest gap {largest_gap:.1e} runs",
            flush=True,
        )
        recorded = recorded_probabilities(connection)
        probability = recorded[1] if recorded else pd.Series(dtype=float)
        histories = win_explainer.history_features(team_games, games)
        data: DashboardData = {
            "built": refresh_time(),
            "pieces": piece_rows(),
            "kpi": {
                "games": len(pieces),
                "seasons": sorted(int(season) for season in pieces["season"].unique()),
                "largest_gap": rounded(largest_gap),
                "untracked_games": int((pieces["untracked"].abs() > 1e-9).sum()),
                "home_win_share": rounded((pieces[win_explainer.MARGIN] > 0).mean()),
                "mean_margin": rounded(pieces[win_explainer.MARGIN].mean()),
                "margin_sd": rounded(pieces[win_explainer.MARGIN].std()),
            },
            "games": encode_games(pieces, probability),
            "importance": importance_rows(pieces),
            "finder": finder(connection, pieces, histories),
            "misses": misses(pieces, recorded[0], probability) if recorded else None,
            "reference": reference_tables(connection),
        }
    return data


def main() -> None:
    """Command-line entry point: compute (or reuse) the data and write the page."""
    run_builder(__doc__, FILES, compute)


if __name__ == "__main__":
    main()
