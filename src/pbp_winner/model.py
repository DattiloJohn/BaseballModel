r"""Walk-forward evaluation, final fit and prediction of the play-by-play-only winner model.

In plain words: a separate model that predicts the winner from play-by-play alone.

Each season is predicted by a model trained on earlier seasons only. The model is chosen by
Brier on :data:`SELECTION_SEASONS` and then reported on :data:`CONFIRMATION_SEASONS`, which
play no part in the choice. Nothing after :data:`LAST_SCORED_SEASON` is scored or trained on.

CLI
---
    python -m src.pbp_winner.model                # compare, report, fit and save the winner
    python -m src.pbp_winner.model --no-save      # report only
    python -m src.pbp_winner.model --predict --home Yankees --away "Red Sox" \
        --home-starter "Gerrit Cole" --away-starter "Garrett Crochet" \
        --start 2027-04-01T19:05
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Final

import duckdb
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import get_settings
from src.modeling.calibration_metrics import calibration_slope_intercept, paired_brier_difference
from src.modeling.model_store import (
    FittedModel,
    ModelArtifact,
    holdout_metrics,
    load_model,
    save_model,
)
from src.modeling.run_models import (
    EstimatorBuilder,
    Features,
    Labels,
    ProbabilityModel,
    home_win_probability,
    walk_forward_predictions,
)
from src.pbp_winner.features import FEATURES, UPCOMING_GAME_PK, UpcomingGame, build_features
from src.warehouse.warehouse import connect

LAST_SCORED_SEASON: Final[int] = 2024
"""2025 and 2026 are held back for a one-time test against the market that has not been run."""
SELECTION_SEASONS: Final[tuple[int, ...]] = (2017, 2018, 2019, 2021)
CONFIRMATION_SEASONS: Final[tuple[int, ...]] = (2022, 2023, 2024)
SUMMER_MONTHS: Final[tuple[int, ...]] = (6, 7, 8, 9)
MODEL_NAME: Final[str] = "pbp winner"
SEED: Final[int] = 20261208
BASELINES: Final[tuple[str, ...]] = ("home_rate", "elo")


def _logistic(inverse_regularization: float) -> ProbabilityModel:
    model: ProbabilityModel = make_pipeline(
        StandardScaler(), LogisticRegression(C=inverse_regularization)
    )
    return model


def _boosted_stumps() -> ProbabilityModel:
    model: ProbabilityModel = LGBMClassifier(
        max_depth=1,
        n_estimators=400,
        learning_rate=0.02,
        min_child_samples=200,
        random_state=SEED,
        n_jobs=get_settings().runtime.n_jobs,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    return model


def _neural_network() -> ProbabilityModel:
    model: ProbabilityModel = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(16, 8),
            alpha=1.0,
            batch_size=256,
            max_iter=500,
            early_stopping=True,
            random_state=SEED,
        ),
    )
    return model


CANDIDATES: Final[dict[str, Callable[[], ProbabilityModel]]] = {
    "logistic_c0.01": lambda: _logistic(0.01),
    "logistic_c0.1": lambda: _logistic(0.1),
    "logistic_c1": lambda: _logistic(1.0),
    "boosted_stumps": _boosted_stumps,
    "neural_network": _neural_network,
}


def _fit_all_rows(make: Callable[[], ProbabilityModel]) -> EstimatorBuilder:
    """Fit on every training row: none of these models needs a separate calibration slice."""

    def build(x_fit: Features, y_fit: Labels, x_cal: Features, y_cal: Labels) -> ProbabilityModel:
        model = make()
        model.fit(pd.concat([x_fit, x_cal]), pd.concat([y_fit, y_cal]))  # type: ignore[attr-defined]
        return model

    return build


def labelled_games(frame: pd.DataFrame) -> pd.DataFrame:
    """Decided games up to :data:`LAST_SCORED_SEASON`, in first-pitch order."""
    keep = frame["home_win"].notna() & (frame["season"] <= LAST_SCORED_SEASON)
    games = frame[keep].reset_index(drop=True)
    games["home_win"] = games["home_win"].astype(int)
    return games


def walk_forward(games: pd.DataFrame) -> pd.DataFrame:
    """Every candidate's out-of-sample probability for each game after the first season."""
    builders = {name: _fit_all_rows(make) for name, make in CANDIDATES.items()}
    builders["home_rate"] = _fit_all_rows(lambda: DummyClassifier(strategy="prior"))
    predictions = games[["game_pk", "season", "local_date", "home_win"]].copy()
    predictions["elo"] = games["elo_prob_home"]
    for name, builder in builders.items():
        fold = walk_forward_predictions(
            games[list(FEATURES)], games["home_win"], games["season"], estimator_builder=builder
        )
        predictions[name] = fold["probability"]
    return predictions.dropna(subset=["home_rate"]).reset_index(drop=True)


def score_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Brier, log loss, AUC, accuracy and calibration of every model on ``predictions``."""
    rows = {}
    for name in (*BASELINES, *CANDIDATES):
        metrics = holdout_metrics(predictions["home_win"], predictions[name].to_numpy())
        rows[name] = metrics._asdict()
        if name != "home_rate":
            line = calibration_slope_intercept(predictions["home_win"], predictions[name])
            rows[name] |= {"cal_slope": line.slope, "cal_intercept": line.intercept}
    return pd.DataFrame(rows).T.sort_values("brier")


def choose_model(predictions: pd.DataFrame) -> str:
    """The candidate with the lowest Brier on the selection seasons."""
    selection = predictions[predictions["season"].isin(SELECTION_SEASONS)]
    return str(score_table(selection).loc[list(CANDIDATES), "brier"].astype(float).idxmin())


def season_brier(predictions: pd.DataFrame, chosen: str) -> pd.DataFrame:
    """Brier per season of the chosen model and the two baselines."""
    columns = [chosen, *BASELINES]
    squared = predictions[columns].sub(predictions["home_win"], axis=0) ** 2
    table: pd.DataFrame = squared.groupby(predictions["season"]).mean()
    table["games"] = predictions.groupby("season").size()
    return table


def fit_final(games: pd.DataFrame, chosen: str) -> FittedModel:
    """The chosen model fitted on every labelled game."""
    features = games[list(FEATURES)]
    medians = features.median()
    model = CANDIDATES[chosen]()
    model.fit(features.fillna(medians), games["home_win"])  # type: ignore[attr-defined]
    return FittedModel(model, FEATURES, medians)


def models_directory() -> Path:
    """``models/`` beside the configured warehouse, so a worktree saves with the data."""
    return get_settings().paths.warehouse_path.parent / "models"


def save_winner(games: pd.DataFrame, chosen: str) -> ModelArtifact:
    """Fit the winner on all labelled games and index it in ``meta.model_artifacts``.

    No holdout scores are stored: the fit includes every scored season, so the walk-forward
    results do not describe a holdout of this estimator.
    """
    seasons = f"{games['season'].min()}-{games['season'].max()}"
    with connect() as connection:
        return save_model(
            connection,
            fit_final(games, chosen),
            name=f"{MODEL_NAME}: {chosen}",
            training_seasons=seasons,
            training_rows=len(games),
            base_rate=float(games["home_win"].mean()),
            directory=models_directory(),
        )


def latest_artifact_id(connection: duckdb.DuckDBPyConnection) -> str:
    """The most recently saved play-by-play winner model.

    Raises:
        LookupError: If none has been saved.
    """
    row = connection.execute(
        "SELECT artifact_id FROM meta.model_artifacts WHERE starts_with(name, ?) "
        "ORDER BY saved_at DESC LIMIT 1",
        [f"{MODEL_NAME}:"],
    ).fetchone()
    if row is None:
        raise LookupError("no saved model; run python -m src.pbp_winner.model first")
    return str(row[0])


def _only_match(matches: Sequence[tuple[int]], what: str, text: str) -> int:
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} {what}s match {text!r}; need exactly one")
    return int(matches[0][0])


def resolve_team(connection: duckdb.DuckDBPyConnection, text: str) -> int:
    """The MLB team id of the one team whose name contains ``text``."""
    matches = connection.execute(
        "SELECT DISTINCT home_team_id FROM silver.games WHERE home_team ILIKE '%' || ? || '%'",
        [text],
    ).fetchall()
    return _only_match(matches, "team", text)


def resolve_pitcher(connection: duckdb.DuckDBPyConnection, text: str) -> int:
    """An MLB player id, given as digits or as a pitcher's full name."""
    if text.isdigit():
        return int(text)
    matches = connection.execute(
        "SELECT DISTINCT pitcher_id FROM bronze.mlb_pbp_plays "
        "WHERE strip_accents(lower(pitcher_name)) = strip_accents(lower(?))",
        [text],
    ).fetchall()
    return _only_match(matches, "pitcher", text)


def predict_game(
    connection: duckdb.DuckDBPyConnection, game: UpcomingGame, fitted: FittedModel
) -> float:
    """The home team's chance of winning an unplayed game."""
    frame = build_features(connection, upcoming=game)
    row = frame[frame["game_pk"] == UPCOMING_GAME_PK]
    features = row[list(fitted.feature_columns)].fillna(fitted.medians)
    return float(home_win_probability(fitted.estimator, features)[0])


def report(predictions: pd.DataFrame, chosen: str) -> str:
    """The selection and confirmation results as printable text."""
    selection = predictions[predictions["season"].isin(SELECTION_SEASONS)]
    confirmation = predictions[predictions["season"].isin(CONFIRMATION_SEASONS)]
    summer = confirmation[pd.to_datetime(confirmation["local_date"]).dt.month.isin(SUMMER_MONTHS)]
    sections = [
        f"Selection 2017-2021 ({len(selection)} games), the model is chosen here:",
        score_table(selection).astype(float).round(5).to_string(),
        f"\nChosen: {chosen}",
        f"\nConfirmation 2022-2024 ({len(confirmation)} games), played no part in the choice:",
        score_table(confirmation).astype(float).round(5).to_string(),
        f"\nConfirmation, June-September only ({len(summer)} games):",
        score_table(summer).astype(float).round(5).to_string(),
        "\nBrier by season:",
        season_brier(predictions, chosen).round(5).to_string(),
    ]
    for baseline in BASELINES:
        comparison = paired_brier_difference(
            confirmation["home_win"],
            confirmation[baseline],
            confirmation[chosen],
            confirmation["local_date"],
            confirmation["season"],
        )
        sections.append(
            f"\n{chosen} minus {baseline}, 2022-2024: {comparison.mean_difference:+.5f} "
            f"(95% {comparison.ci_low:+.5f} to {comparison.ci_high:+.5f}), "
            f"better in {comparison.seasons_improved} of "
            f"{len(comparison.season_differences)} seasons"
        )
    return "\n".join(sections)


def _evaluate(save: bool) -> None:
    with connect(read_only=True) as connection:
        games = labelled_games(build_features(connection))
    predictions = walk_forward(games)
    chosen = choose_model(predictions)
    print(report(predictions, chosen))
    if not save:
        return
    artifact = save_winner(games, chosen)
    print(f"\nSaved {artifact.name} ({artifact.artifact_id}) to {models_directory()}")


def _predict(arguments: argparse.Namespace) -> None:
    with connect(read_only=True) as connection:
        game = UpcomingGame(
            game_start=datetime.fromisoformat(arguments.start),
            home_team_id=resolve_team(connection, arguments.home),
            away_team_id=resolve_team(connection, arguments.away),
            home_starter_id=resolve_pitcher(connection, arguments.home_starter),
            away_starter_id=resolve_pitcher(connection, arguments.away_starter),
        )
        saved = load_model(connection, latest_artifact_id(connection), directory=models_directory())
        probability = predict_game(connection, game, saved.fitted)
    winner = arguments.home if probability >= 0.5 else arguments.away
    print(f"{arguments.home} (home) win probability {probability:.3f}; pick: {winner}")


def main(argv: list[str] | None = None) -> int:
    """Evaluate and save the model, or predict one unplayed game."""
    parser = argparse.ArgumentParser(description="Play-by-play-only home-win model")
    parser.add_argument("--no-save", action="store_true", help="report without saving the model")
    parser.add_argument("--predict", action="store_true", help="predict one unplayed game")
    for name in ("--home", "--away", "--home-starter", "--away-starter", "--start"):
        parser.add_argument(name)
    arguments = parser.parse_args(argv)
    if not arguments.predict:
        _evaluate(save=not arguments.no_save)
        return 0
    needed = ("home", "away", "home_starter", "away_starter", "start")
    if any(getattr(arguments, name) is None for name in needed):
        parser.error("--predict needs --home --away --home-starter --away-starter --start")
    _predict(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
