"""Model A: predict the next pitch's class from what is known before it is thrown.

In plain words: predicts which pitch comes next, using only what is known before it is thrown.

**Protocol (README §4, §7).** Walk-forward by season: a test season is scored by models fitted on
the seasons before it, never on itself. Choices (feature blocks, hyper-parameters) are made on
the *selection* seasons 2017-2021 and *confirmed* on 2022-2026; a confirmation season never
informs a choice. 2016 is history only. Primary metrics are multiclass log loss and Brier score;
accuracy and top-2/top-3 accuracy are read beside them.

**Models.** ``lightgbm`` (multiclass) and ``logistic`` (multinomial regression) on the feature
blocks of :mod:`src.sequencing.next_pitch_data`. LightGBM trains on a fixed random sample of
:attr:`NextPitchSettings.train_rows_per_season` pitches per earlier season (the CPU cap), with a
tail of the latest training games held back for early stopping. ``lightgbm_masked`` multiplies
the probability of a class the pitcher has not thrown in his trailing games or today by
:attr:`NextPitchSettings.mask_floor` and renormalises (a pitcher cannot suddenly throw a pitch he
has not got; the floor keeps a new pitch from costing infinite loss).

**Baselines.** League mix, pitcher mix, count mix, pitcher by count, first/second/third-order
Markov, pitcher Markov and pitcher by count Markov (all fitted once on the training seasons,
:mod:`src.sequencing.estimators`), and four *rolling* pitcher baselines that update every game
(the empirical-Bayes mixes of :mod:`src.sequencing.priors`: whole mix, by batter side, by count
group, by previous pitch).

CLI
---
    python -m src.sequencing.next_pitch --seasons 2017 2018 2019 2021   # selection fold scores
    python -m src.sequencing.next_pitch --seasons 2022 2023 2024 2025 2026 --record
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.config import get_logger, get_settings
from src.core.lightgbm_params import LightGBMParams
from src.sequencing.estimators import BASELINE_LEVELS, ChainSettings, ShrinkageChain
from src.sequencing.evaluation import (
    ProbabilityMetrics,
    calibration_table,
    confusion_matrix,
    expected_calibration_error,
    score_probabilities,
    scores_by_group,
)
from src.sequencing.features import class_codes, count_code
from src.sequencing.next_pitch_data import (
    CATEGORICAL,
    DEFAULT_BLOCKS,
    LOWER,
    feature_columns,
    load_league_rates,
    load_season_matrix,
)
from src.sequencing.pitch_types import PITCH_CLASSES
from src.sequencing.priors import LeagueRates
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

SELECTION_SEASONS: Final[tuple[int, ...]] = (2017, 2018, 2019, 2020, 2021)
CONFIRMATION_SEASONS: Final[tuple[int, ...]] = (2022, 2023, 2024, 2025, 2026)
ALL_SEASONS: Final[tuple[int, ...]] = (2016, *SELECTION_SEASONS, *CONFIRMATION_SEASONS)
ROLLING_BASELINES: Final[dict[str, str]] = {
    "rolling_pitcher": "all", "rolling_pitcher_side": "side",
    "rolling_pitcher_count": "group", "rolling_pitcher_transition": "trans",
}  # fmt: skip
Matrix = NDArray[np.float64]


class NextPitchSettings(BaseModel):
    """Training settings (fixed in advance; the blocks and sample size are the tested choices)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    train_rows_per_season: int = 150_000
    validation_fraction: float = 0.1
    mask_floor: float = 0.02
    seed: int = 0
    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 200
    early_stopping_rounds: int = 30
    logistic_rows: int = 300_000
    catboost_iterations: int = 400
    n_jobs: int = 4

    def lightgbm(self) -> LightGBMParams:
        """The multiclass parameters."""
        return LightGBMParams(
            objective="multiclass", n_estimators=self.n_estimators,
            learning_rate=self.learning_rate, num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_lambda=5.0, random_state=self.seed,
            num_class=len(PITCH_CLASSES),
        )  # fmt: skip


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def fit_lightgbm(train: pd.DataFrame, columns: Sequence[str], settings: NextPitchSettings) -> Any:
    """Fit multiclass LightGBM with early stopping on the latest games of ``train``."""
    import lightgbm as lgb

    ordered = train.sort_values(["game_start", "game_pk"], kind="stable")
    cut = int(len(ordered) * (1.0 - settings.validation_fraction))
    fit, valid = ordered.iloc[:cut], ordered.iloc[cut:]
    model = settings.lightgbm().classifier(settings.n_jobs)
    categorical = [name for name in CATEGORICAL if name in columns]
    model.fit(
        fit[list(columns)],
        fit["y"],
        eval_set=[(valid[list(columns)], valid["y"])],
        categorical_feature=categorical,
        callbacks=[lgb.early_stopping(settings.early_stopping_rounds, verbose=False)],
    )
    return model


def fit_logistic(
    train: pd.DataFrame, columns: Sequence[str], settings: NextPitchSettings
) -> Pipeline:
    """Multinomial logistic regression: categorical codes one-hot, the rest imputed and scaled."""
    sample = train.sample(min(settings.logistic_rows, len(train)), random_state=settings.seed)
    categorical = [name for name in CATEGORICAL if name in columns]
    numeric = [name for name in columns if name not in categorical]
    encode = make_pipeline(OneHotEncoder(handle_unknown="ignore", min_frequency=100))
    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    transform = ColumnTransformer([("category", encode, categorical), ("number", scale, numeric)])
    model = make_pipeline(transform, LogisticRegression(max_iter=300, C=1.0))
    frame = sample[list(columns)].copy()
    frame[categorical] = frame[categorical].astype(str)
    model.fit(frame, sample["y"])
    return model


def fit_catboost(train: pd.DataFrame, columns: Sequence[str], settings: NextPitchSettings) -> Any:
    """Multiclass CatBoost on the same rows and columns (class codes as categorical features)."""
    from catboost import CatBoostClassifier

    categorical = [name for name in CATEGORICAL if name in columns]
    frame = train[list(columns)].copy()
    frame[categorical] = frame[categorical].astype("int64")
    model = CatBoostClassifier(
        loss_function="MultiClass", iterations=settings.catboost_iterations, depth=6,
        learning_rate=0.1, thread_count=settings.n_jobs, random_seed=settings.seed, verbose=0,
        cat_features=categorical,
    )  # fmt: skip
    model.fit(frame, train["y"].to_numpy())
    return model


def fit_xgboost(train: pd.DataFrame, columns: Sequence[str], settings: NextPitchSettings) -> Any:
    """Multiclass XGBoost (histogram trees) on the same rows and columns."""
    from xgboost import XGBClassifier

    model = XGBClassifier(
        objective="multi:softprob", n_estimators=settings.n_estimators, max_depth=7,
        learning_rate=settings.learning_rate, subsample=0.8, colsample_bytree=0.7,
        tree_method="hist", n_jobs=settings.n_jobs, random_state=settings.seed,
        min_child_weight=20,
    )  # fmt: skip
    model.fit(train[list(columns)], train["y"].to_numpy())
    return model


def predict_with(model: Any, rows: pd.DataFrame, columns: Sequence[str]) -> Matrix:
    """Class probabilities (all classes present, in :data:`PITCH_CLASSES` order)."""
    frame = rows[list(columns)].copy()
    categorical = [name for name in CATEGORICAL if name in columns]
    if isinstance(model, Pipeline):
        frame[categorical] = frame[categorical].astype(str)
    elif type(model).__name__ == "CatBoostClassifier":
        frame[categorical] = frame[categorical].astype("int64")
    raw = np.asarray(model.predict_proba(frame), dtype=np.float64)
    out = np.zeros((len(rows), len(PITCH_CLASSES)))
    out[:, [int(c) for c in model.classes_]] = raw
    return out


def predict_next_pitch(
    rows: pd.DataFrame, model: Any, columns: Sequence[str] | None = None
) -> pd.DataFrame:
    """Class probabilities of the next pitch for each row of a feature matrix.

    Args:
        rows: Rows with the model's feature columns (``load_season_matrix`` builds them).
        model: A fitted LightGBM or pipeline from this module, or a saved model read with
            :func:`src.modeling.model_store.load_model` (its estimator and column order are used).
        columns: The feature columns, when ``model`` is a bare estimator.

    Returns:
        One column per class in :data:`PITCH_CLASSES` order, rows summing to 1, aligned with
        ``rows``.
    """
    estimator = getattr(getattr(model, "fitted", None), "estimator", model)
    names = tuple(getattr(getattr(model, "fitted", None), "feature_columns", columns or ()))
    if not names:
        raise ValueError("the feature columns are needed to score rows")
    probabilities = predict_with(estimator, rows, names)
    return pd.DataFrame(probabilities, index=rows.index, columns=list(PITCH_CLASSES))


def apply_arsenal_mask(probabilities: Matrix, rows: pd.DataFrame, floor: float) -> Matrix:
    """Scale classes the pitcher has not thrown (trailing games or today) by ``floor``; renormalise."""
    seen = np.column_stack(
        [(rows[f"pm_n_{name}"] > 0).to_numpy() | (rows[f"game_share_{name}"] > 0).to_numpy()
         for name in LOWER]
    )  # fmt: skip
    masked = probabilities * np.where(seen, 1.0, floor)
    normalised: Matrix = masked / masked.sum(axis=1, keepdims=True)
    return normalised


# ---------------------------------------------------------------------------
# Static count baselines
# ---------------------------------------------------------------------------
def compact_season(season: int, connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The few integer columns the static baselines count: pitcher, count, three lags, target."""
    raw = connection.execute(
        "SELECT pitcher, balls, strikes, prev1_class, prev2_class, prev3_class, cur_class "
        f"FROM gold.pitch_sequence WHERE season = {int(season)} AND cur_class IS NOT NULL"
    ).df()
    out = pd.DataFrame({"pitcher": raw["pitcher"].astype("int32")})
    out["count_code"] = count_code(raw["balls"], raw["strikes"])
    for lag in (1, 2, 3):
        out[f"prev{lag}_code"] = class_codes(raw[f"prev{lag}_class"])
    out["cur_code"] = class_codes(raw["cur_class"])
    return out


def static_baselines(
    train: pd.DataFrame, test: pd.DataFrame, names: Sequence[str]
) -> dict[str, Matrix]:
    """Fit each named baseline on ``train`` and score ``test`` (both compact frames)."""
    out: dict[str, Matrix] = {}
    for name in names:
        chain = ShrinkageChain(BASELINE_LEVELS[name], ChainSettings()).fit(train)
        out[name] = chain.predict_proba(test)
    return out


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def training_seasons(test_season: int) -> list[int]:
    """The seasons a model scored on ``test_season`` may learn from: strictly earlier ones."""
    return [season for season in ALL_SEASONS if season < test_season]


class FoldScores(BaseModel):
    """One model's scores on one test season."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    model: str
    season: int
    metrics: ProbabilityMetrics
    calibration_error: float


class WalkForward:
    """Runs the folds, caching per-season training samples and compact baseline frames."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        settings: NextPitchSettings | None = None,
        blocks: Sequence[str] = DEFAULT_BLOCKS,
        models: Sequence[str] = ("lightgbm", "logistic"),
        baselines: Sequence[str] = tuple(BASELINE_LEVELS),
    ) -> None:
        """Hold the connection and the choices (feature blocks, models, baselines)."""
        self.connection = connection
        self.settings = settings or NextPitchSettings(n_jobs=get_settings().runtime.n_jobs)
        self.blocks = tuple(blocks)
        self.models = tuple(models)
        self.baselines = tuple(baselines)
        self.columns = feature_columns(self.blocks)
        self.league: dict[int, LeagueRates] = load_league_rates(connection)
        self._samples: dict[int, pd.DataFrame] = {}
        self._compact: dict[int, pd.DataFrame] = {}

    def sample(self, season: int) -> pd.DataFrame:
        """The season's fixed training sample (built once)."""
        if season not in self._samples:
            self._samples[season] = load_season_matrix(
                season, self.connection, self.league, self.blocks,
                self.settings.train_rows_per_season, self.settings.seed,
            )  # fmt: skip
        return self._samples[season]

    def compact(self, season: int) -> pd.DataFrame:
        """The season's compact frame (built once)."""
        if season not in self._compact:
            self._compact[season] = compact_season(season, self.connection)
        return self._compact[season]

    def predict_season(self, test_season: int) -> tuple[pd.DataFrame, dict[str, Matrix]]:
        """Fit on every earlier season and score ``test_season``.

        Returns:
            The test rows and each model's class probabilities for them.
        """
        earlier = training_seasons(test_season)
        test = load_season_matrix(test_season, self.connection, self.league, self.blocks)
        out: dict[str, Matrix] = {}
        train_compact = pd.concat([self.compact(season) for season in earlier], ignore_index=True)
        test_compact = compact_season(test_season, self.connection)
        out.update(static_baselines(train_compact, test_compact, self.baselines))
        for name, label in ROLLING_BASELINES.items():
            if "pitcher_prior" not in self.blocks:
                break
            block = test[[f"pm_{label}_{c}" for c in LOWER]].to_numpy(dtype=np.float64)
            out[name] = block / block.sum(axis=1, keepdims=True)
        train = pd.concat([self.sample(season) for season in earlier], ignore_index=True)
        if "lightgbm" in self.models:
            booster = fit_lightgbm(train, self.columns, self.settings)
            out["lightgbm"] = predict_with(booster, test, self.columns)
            if {"pitcher_prior", "game"} <= set(self.blocks):  # the mask reads both blocks
                out["lightgbm_masked"] = apply_arsenal_mask(
                    out["lightgbm"], test, self.settings.mask_floor
                )
        if "catboost" in self.models:
            out["catboost"] = predict_with(
                fit_catboost(train, self.columns, self.settings), test, self.columns
            )
        if "xgboost" in self.models:
            out["xgboost"] = predict_with(
                fit_xgboost(train, self.columns, self.settings), test, self.columns
            )
        if "logistic" in self.models:
            out["logistic"] = predict_with(
                fit_logistic(train, self.columns, self.settings), test, self.columns
            )
        return test, out

    def run(
        self, test_seasons: Sequence[int]
    ) -> tuple[list[FoldScores], dict[int, tuple[pd.DataFrame, dict[str, Matrix]]]]:
        """Score each test season; the fold scores and the per-season predictions."""
        scores: list[FoldScores] = []
        kept: dict[int, tuple[pd.DataFrame, dict[str, Matrix]]] = {}
        for season in test_seasons:
            started = time.time()
            test, probabilities = self.predict_season(season)
            y = test["y"].to_numpy(dtype=np.int64)
            for name, matrix in probabilities.items():
                scores.append(
                    FoldScores(
                        model=name,
                        season=season,
                        metrics=score_probabilities(y, matrix),
                        calibration_error=expected_calibration_error(y, matrix),
                    )
                )
            kept[season] = (test, probabilities)
            logger.info("season %d scored in %.0fs", season, time.time() - started)
            for fold in scores[-len(probabilities) :]:
                # One line per model and season, so a long run that stops early loses nothing.
                print("FOLD " + json.dumps(fold.model_dump()), flush=True)
        return scores, kept


def scores_table(scores: Sequence[FoldScores]) -> pd.DataFrame:
    """Fold scores as a table: one row per model and season."""
    rows = [
        {"model": s.model, "season": s.season, "calibration_error": s.calibration_error,
         **s.metrics.model_dump()}
        for s in scores
    ]  # fmt: skip
    return pd.DataFrame(rows)


def summary_by_model(table: pd.DataFrame) -> pd.DataFrame:
    """Mean scores over seasons (weighted by rows) per model, best log loss first."""
    weighted = table.assign(weight=table["rows"])
    columns = ("log_loss", "brier", "accuracy", "top2", "top3", "calibration_error")
    for column in columns:
        weighted[column] = weighted[column] * weighted["weight"]
    sums = weighted.groupby("model")[[*columns, "weight"]].sum()
    out = sums[list(columns)].div(sums["weight"], axis=0)
    return out.sort_values("log_loss")


def detail_tables(test: pd.DataFrame, probabilities: Matrix) -> dict[str, pd.DataFrame]:
    """By-pitcher, by-count, by-class scores, the confusion matrix and calibration of one model."""
    y = test["y"].to_numpy(dtype=np.int64)
    true_class = pd.Series(np.array(PITCH_CLASSES)[y], index=test.index)
    return {
        "by_pitcher": scores_by_group(y, probabilities, test["pitcher"]),
        "by_count": scores_by_group(y, probabilities, test["count_group"]),
        "by_class": scores_by_group(y, probabilities, true_class),
        "confusion": confusion_matrix(y, probabilities),
        "calibration": calibration_table(y, probabilities),
    }


ABLATION_STEPS: Final[tuple[tuple[str, ...], ...]] = (
    ("situation",),
    ("situation", "sequence"),
    ("situation", "sequence", "game"),
    ("situation", "sequence", "game", "pitcher_prior"),
    ("situation", "sequence", "game", "pitcher_prior", "batter_prior"),
    ("situation", "sequence", "game", "pitcher_prior", "batter_prior", "tunnel"),
)
"""Cumulative feature blocks: each step adds one family to the one before."""


def run_ablation(
    connection: duckdb.DuckDBPyConnection,
    seasons: Sequence[int],
    settings: NextPitchSettings,
) -> pd.DataFrame:
    """LightGBM scores for each cumulative block set of :data:`ABLATION_STEPS` (no baselines)."""
    frames = []
    for blocks in ABLATION_STEPS:
        runner = WalkForward(connection, settings, blocks, ("lightgbm",), baselines=())
        scores, _ = runner.run(seasons)
        table = scores_table(scores)
        table = table[table["model"] == "lightgbm"].assign(blocks="+".join(blocks))
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """Run the walk-forward folds for the given seasons and print the scores."""
    parser = argparse.ArgumentParser(description="Next-pitch model, walk-forward")
    parser.add_argument("--seasons", type=int, nargs="+", default=list(SELECTION_SEASONS))
    parser.add_argument("--blocks", nargs="+", default=list(DEFAULT_BLOCKS))
    parser.add_argument("--models", nargs="+", default=["lightgbm", "logistic"])
    parser.add_argument("--rows", type=int, default=NextPitchSettings().train_rows_per_season)
    parser.add_argument("--json", help="write the score table to this JSON file")
    parser.add_argument("--ablate", action="store_true", help="LightGBM by cumulative blocks")
    arguments = parser.parse_args(argv)
    settings = NextPitchSettings(
        n_jobs=get_settings().runtime.n_jobs, train_rows_per_season=arguments.rows
    )
    if arguments.ablate:
        with connect(read_only=True) as connection:
            ablation = run_ablation(connection, arguments.seasons, settings)
        print(summary_by_model(ablation.assign(model=ablation["blocks"])).round(4).to_string())
        if arguments.json:
            with open(arguments.json, "w", encoding="utf-8") as handle:
                json.dump(ablation.to_dict(orient="records"), handle)
        return 0
    with connect(read_only=True) as connection:
        runner = WalkForward(connection, settings, arguments.blocks, arguments.models)
        scores, _ = runner.run(arguments.seasons)
    table = scores_table(scores)
    print(summary_by_model(table).round(4).to_string())
    if arguments.json:
        with open(arguments.json, "w", encoding="utf-8") as handle:
            json.dump(table.to_dict(orient="records"), handle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
