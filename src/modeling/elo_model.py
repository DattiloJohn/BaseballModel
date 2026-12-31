"""Elo-anchored compact model: Elo's win probability plus a few strong pre-game signals.

In plain words: the main prediction model. It starts from a team strength rating (Elo) and adjusts
it with a few facts about tonight's game.

The primary home-win model since 2026-12-21 (run ``1a88558163184ba6a49776a137cb7b80`` in
``meta.model_runs``, recorded 2026-12-31).

The 140-column ensemble loses to Elo alone by ~0.005 Brier, because it dilutes the
strongest signal. This model starts from Elo instead: a heavily regularized logistic
regression on Elo's log-odds and thirteen pre-game differences (home − away) that
describe what Elo does not see — tonight's lineups, the starters' skill, bullpens, rest
and tonight's fielders. Every input is recorded before first pitch:

* ``gold.team_strength``      Elo (with its starter adjustment), blended run differential
* ``platinum.lineup_features`` the posted lineups' wOBA/xwOBA, lineup-vs-starter matchup,
                              starters' shrunk xwOBA allowed and innings, bullpen FIP
* ``gold.pitcher_game_stats`` the starters' shrunk K% − BB% entering the game
* ``gold.pitcher_rolling_plus_metrics`` the starters' career Stuff+ entering the game
* ``platinum.game_features``  rest days and day-after-night
* ``gold.defense_game``       tonight's seven fielders' outs above expected per game
                              (:mod:`src.players.defense`)

Walk-forward: each season is predicted by a model fit on every earlier season (all
months), and scored June–September like the other models.

Selection (on 2017-2021 only, June–September): this feature set at ``C = 0.01`` beat
Elo + lineup/starter signals and a recalibrated Elo. Held-out 2022-2024: 0.2398 vs
0.2411 for Elo alone (paired Δ −0.0013, CI below zero, 3/3 seasons).

``def_lineup_outs_diff`` was added on 2026-10-19 after the pre-registered ``defense_compact``
suite: −0.00028 Brier on 2017-2021 (4/4 seasons, interval below zero) and −0.00036 on
2022-2026 (5/5, interval below zero), recorded from commit 1a593e3 (README §9 item 27).

CLI
---
    python -m src.modeling.elo_model            # walk-forward evaluation against Elo alone
    python -m src.modeling.elo_model --record   # also record the run and save the model
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features.feature_sets import (
    MODEL_FIRST_SEASON,
    FeatureLeakageError,
    load_allowed_feature_columns,
)
from src.modeling import model_runs, model_store
from src.modeling.calibration_metrics import paired_brier_difference
from src.modeling.run_models import Features, Labels, walk_forward_predictions
from src.players import defense
from src.warehouse.warehouse import connect

ELO_LOGIT: Final[str] = "elo_logit"
COMPACT_FEATURES: Final[tuple[str, ...]] = (
    ELO_LOGIT,
    "strength_rd_pg_diff",
    "lineup_woba_diff",
    "lineup_xwoba_diff",
    "net_matchup_woba",
    "SP_xwoba_allowed_eb_diff",
    "sp_k_minus_bb_diff",
    "sp_stuff_plus_diff",
    "bp_fip_diff",
    "bp_fip_r30_diff",
    "SP_ip_std_diff",
    "rest_days_diff",
    "day_after_night_diff",
    "def_lineup_outs_diff",
)
"""Model inputs, all pre-game home − away differences except Elo's log-odds."""

GAME_FEATURE_INPUTS: Final[tuple[str, ...]] = (
    "strength_rd_pg_diff",
    "rest_days_diff",
    "day_after_night_diff",
)
"""Inputs read from ``platinum.game_features``; checked against its pre-game allowlist."""

OPEN_LOGIT: Final[str] = "open_logit"
"""Log-odds of the consensus no-vig opening line (``platinum.game_odds``).

Null for every game since 2026-10-12: that table now holds the Odds API closing lines, which
have no opening line. The SBR opening lines (2021 on) are in ``archive.platinum_game_odds``."""
HAS_OPEN: Final[str] = "has_open"
"""1 when the game has an opening line. Kept separately because walk-forward fills a missing
``open_logit`` with the training median, which would pass for a real line."""

SCORED_MONTHS: Final[tuple[int, ...]] = (6, 7, 8, 9)
"""Months the evaluation scores, as for the other models (training uses all months)."""


class CompactModelSettings(BaseModel):
    """Regularization of the logistic layer."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    inverse_regularization: float = 0.01
    """``C`` of the L2-penalized logistic regression on standardized inputs.

    Chosen on 2017-2021 June–September from 0.01 / 0.1 / 1: 0.23817 / 0.23836 / 0.23842.
    """


SETTINGS: Final[CompactModelSettings] = CompactModelSettings()


def compact_frame_sql(extra_game_features: Sequence[str] = ()) -> str:
    """One row per decided game (ties dropped): the label and :data:`COMPACT_FEATURES`.

    Also the opening line (:data:`OPEN_LOGIT`, :data:`HAS_OPEN`), which is not an input
    of the default model, and any ``extra_game_features`` of ``platinum.game_features``
    (for experiments such as the weather suites).
    """
    extra = "".join(f", f.{column}" for column in extra_game_features)
    return f"""
        SELECT g.game_pk, g.season, g.local_date,
               CAST(g.home_score > g.away_score AS INTEGER) AS home_win,
               t.elo_prob_home,
               ln(t.elo_prob_home / (1 - t.elo_prob_home)) AS elo_logit,
               f.strength_rd_pg_diff, f.rest_days_diff, f.day_after_night_diff,
               l.lineup_woba_diff, l.lineup_xwoba_diff, l.net_matchup_woba,
               l.SP_xwoba_allowed_eb_diff, l.bp_fip_diff, l.bp_fip_r30_diff, l.SP_ip_std_diff,
               (hp.k_pct_eb - hp.bb_pct_eb) - (ap.k_pct_eb - ap.bb_pct_eb) AS sp_k_minus_bb_diff,
               hs.rolling_stuff_plus_career - as_.rolling_stuff_plus_career AS sp_stuff_plus_diff,
               dh.def_lineup_outs - da.def_lineup_outs AS def_lineup_outs_diff,
               ln(o.open_home_prob_novig / (1 - o.open_home_prob_novig)) AS {OPEN_LOGIT},
               CAST(o.open_home_prob_novig IS NOT NULL AS INTEGER) AS {HAS_OPEN}{extra}
        FROM silver.games g
        JOIN gold.team_strength t USING (game_pk)
        JOIN platinum.game_features f USING (game_pk)
        LEFT JOIN platinum.lineup_features l USING (game_pk)
        LEFT JOIN silver.game_boxscore b USING (game_pk)
        LEFT JOIN gold.pitcher_game_stats hp
               ON hp.game_pk = g.game_pk AND hp.mlbam_id = b.homeSP_ID
        LEFT JOIN gold.pitcher_game_stats ap
               ON ap.game_pk = g.game_pk AND ap.mlbam_id = b.awaySP_ID
        LEFT JOIN gold.pitcher_rolling_plus_metrics hs
               ON hs.game_pk = g.game_pk AND hs.pitcher_id = b.homeSP_ID
        LEFT JOIN gold.pitcher_rolling_plus_metrics as_
               ON as_.game_pk = g.game_pk AND as_.pitcher_id = b.awaySP_ID
        LEFT JOIN {defense.GAME_TABLE} dh ON dh.game_pk = g.game_pk AND dh.is_home
        LEFT JOIN {defense.GAME_TABLE} da ON da.game_pk = g.game_pk AND NOT da.is_home
        LEFT JOIN platinum.game_odds o ON o.gamePk = g.game_pk
        WHERE NOT g.is_tie AND g.season >= {MODEL_FIRST_SEASON}
        ORDER BY g.game_date, g.game_pk
    """


def load_compact_frame(
    connection: duckdb.DuckDBPyConnection, extra_game_features: Sequence[str] = ()
) -> pd.DataFrame:
    """The model frame, with ``extra_game_features`` of ``platinum.game_features`` appended.

    Raises:
        FeatureLeakageError: If a ``platinum.game_features`` input is not on the
            warehouse's pre-first-pitch allowlist.
        ValueError: If a join fanned out.
    """
    allowed = load_allowed_feature_columns(connection)
    inputs = (*GAME_FEATURE_INPUTS, *extra_game_features)
    leaking = [column for column in inputs if column not in allowed]
    if leaking:
        raise FeatureLeakageError(f"not on the pre-game allowlist: {leaking}")
    frame = connection.execute(compact_frame_sql(extra_game_features)).df()
    if frame["game_pk"].duplicated().any():
        raise ValueError("compact frame has duplicate games (a join fanned out)")
    return frame


def compact_logistic(
    x_fit: Features,
    y_fit: Labels,
    x_cal: Features,
    y_cal: Labels,
    settings: CompactModelSettings = SETTINGS,
) -> Pipeline:
    """Standardize and fit the L2 logistic layer on every training row.

    The calibration slice is not needed (a logistic regression is already calibrated),
    so it is folded back into the fit.
    """
    features = pd.concat([x_fit, x_cal])
    labels = pd.concat([pd.Series(np.asarray(y_fit)), pd.Series(np.asarray(y_cal))])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=settings.inverse_regularization))
    fitted: Pipeline = model.fit(features, labels)
    return fitted


class MarketPriorLogistic(ClassifierMixin, BaseEstimator):  # type: ignore[misc]  # sklearn is untyped
    """Logistic regression that starts from the opening line: ``logit p = open + b + z·w``.

    The opening line's log-odds (:data:`OPEN_LOGIT`) is an *offset* — a prior with a fixed
    coefficient of 1 — and the standardised features ``z`` only learn how far to move off
    it, under the L2 penalty ``|w|² / (2C)`` of scikit-learn's convention. As
    ``inverse_regularization`` shrinks, predictions fall back to the market. Fits and
    predicts only rows with an opening line (:data:`HAS_OPEN`); other rows get ``NaN``.
    """

    def __init__(self, inverse_regularization: float = 0.01) -> None:
        """Store ``C``, the inverse L2 strength on the feature adjustments."""
        self.inverse_regularization = inverse_regularization

    def _parts(self, features: pd.DataFrame) -> tuple[NDArray[np.float64], pd.DataFrame]:
        prior = features[OPEN_LOGIT].to_numpy(dtype=float)
        return prior, features.drop(columns=[OPEN_LOGIT, HAS_OPEN])

    def fit(self, features: pd.DataFrame, labels: pd.Series[int]) -> MarketPriorLogistic:
        """Fit on the rows with an opening line.

        Raises:
            ValueError: If no row has an opening line or the optimiser fails.
        """
        with_line = features[HAS_OPEN].to_numpy() == 1
        if not with_line.any():
            raise ValueError("no training row has an opening line")
        prior, inputs = self._parts(features[with_line])
        outcome = np.asarray(labels, dtype=float)[with_line]
        self.columns_ = list(inputs.columns)
        self.mean_ = inputs.mean().to_numpy(dtype=float)
        self.scale_ = inputs.std(ddof=0).replace(0, 1).to_numpy(dtype=float)
        design = (inputs.to_numpy(dtype=float) - self.mean_) / self.scale_

        def loss_and_gradient(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            log_odds = prior + theta[0] + design @ theta[1:]
            loss = float(np.sum(np.logaddexp(0, log_odds) - outcome * log_odds))
            loss += float(theta[1:] @ theta[1:]) / (2 * self.inverse_regularization)
            residual = expit(log_odds) - outcome
            gradient = np.concatenate(
                [[residual.sum()], design.T @ residual + theta[1:] / self.inverse_regularization]
            )
            return loss, gradient

        solution = minimize(
            loss_and_gradient, np.zeros(design.shape[1] + 1), jac=True, method="L-BFGS-B"
        )
        if not solution.success:
            raise ValueError(f"market-prior fit did not converge: {solution.message}")
        self.intercept_ = float(solution.x[0])
        self.coef_ = np.asarray(solution.x[1:], dtype=float)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: pd.DataFrame) -> NDArray[np.float64]:
        """``(n, 2)`` probabilities; ``NaN`` for rows without an opening line."""
        prior, inputs = self._parts(features)
        design = (inputs[self.columns_].to_numpy(dtype=float) - self.mean_) / self.scale_
        home = expit(prior + self.intercept_ + design @ self.coef_)
        home = np.where(features[HAS_OPEN].to_numpy() == 1, home, np.nan)
        probabilities: NDArray[np.float64] = np.column_stack([1 - home, home])
        return probabilities


def walk_forward(frame: pd.DataFrame) -> pd.DataFrame:
    """Out-of-sample probability for every game after the first season, with Elo alongside."""
    predictions = walk_forward_predictions(
        frame[list(COMPACT_FEATURES)],
        frame["home_win"],
        frame["season"],
        estimator_builder=compact_logistic,
    )
    return predictions.join(frame[["game_pk", "local_date", "elo_prob_home"]])


def evaluation_report(predictions: pd.DataFrame, holdout_from: int = 2022) -> pd.DataFrame:
    """Per-season June–September Brier of the model and of Elo alone, plus summary rows."""
    scored = predictions[pd.to_datetime(predictions["local_date"]).dt.month.isin(SCORED_MONTHS)]
    squared = pd.DataFrame(
        {
            "season": scored["season"],
            "model": (scored["probability"] - scored["label"]) ** 2,
            "elo": (scored["elo_prob_home"] - scored["label"]) ** 2,
        }
    )
    report = squared.groupby("season")[["model", "elo"]].mean()
    report.loc["all"] = squared[["model", "elo"]].mean()
    report.loc[f"{holdout_from}+"] = squared[squared["season"] >= holdout_from][
        ["model", "elo"]
    ].mean()
    report["games"] = squared.groupby("season").size().reindex(report.index)
    report.loc["all", "games"] = len(squared)
    report.loc[f"{holdout_from}+", "games"] = int((squared["season"] >= holdout_from).sum())
    return report.round(5)


RUN_NAME: Final[str] = "elo-anchored walk-forward"
MODEL_NAME: Final[str] = "elo-anchored logistic"
SOURCE_TABLES: Final[tuple[str, ...]] = (
    "silver.games",
    "silver.game_boxscore",
    "gold.team_strength",
    "gold.defense_game",
    "gold.pitcher_game_stats",
    "gold.pitcher_rolling_plus_metrics",
    "platinum.game_features",
    "platinum.lineup_features",
    "platinum.game_odds",
)
"""Every table :func:`compact_frame_sql` reads; their builds are recorded with the run."""


def record(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[model_runs.ModelRun, model_store.ModelArtifact]:
    """Record the walk-forward run and save the model fitted on every season.

    The run holds the June-September out-of-sample chances, like the other recorded home-win
    runs. The saved model is trained on every season, so it has no holdout scores: the run is
    its out-of-sample record.
    """
    frame = load_compact_frame(connection)
    predictions = walk_forward(frame)
    scored = predictions[pd.to_datetime(predictions["local_date"]).dt.month.isin(SCORED_MONTHS)]
    features, labels = frame[list(COMPACT_FEATURES)], frame["home_win"]
    run = model_runs.record_run(
        connection,
        name=RUN_NAME,
        features=features,
        labels=labels,
        seasons=frame["season"],
        game_pks=frame["game_pk"],
        games=scored[["season", "label", "probability"]],
        config={
            "features": list(COMPACT_FEATURES),
            "inverse_regularization": SETTINGS.inverse_regularization,
            "scored_months": list(SCORED_MONTHS),
        },
        data_tables=SOURCE_TABLES,
    )
    medians = features.median()
    filled = features.fillna(medians).fillna(0)
    estimator = compact_logistic(filled, labels, filled.iloc[:0], labels.iloc[:0])
    artifact = model_store.save_model(
        connection,
        model_store.FittedModel(estimator, COMPACT_FEATURES, medians),
        name=MODEL_NAME,
        training_seasons=f"{int(frame['season'].min())}-{int(frame['season'].max())}",
        training_rows=len(frame),
        base_rate=float(labels.mean()),
        data_tables=SOURCE_TABLES,
    )
    return run, artifact


def main(argv: list[str] | None = None) -> int:
    """Score the Elo-anchored compact model walk-forward against Elo alone."""
    parser = argparse.ArgumentParser(description="Evaluate the Elo-anchored compact model")
    parser.add_argument("--record", action="store_true", help="record the run, save the model")
    record_requested = parser.parse_args(argv).record
    if record_requested:
        with connect() as connection:
            run, artifact = record(connection)
        print(f"run {run.run_id} ({run.code_version}, dirty={run.dirty})")
        print(f"model {artifact.artifact_id}")
    with connect(read_only=True) as connection:
        frame = load_compact_frame(connection)
    predictions = walk_forward(frame)
    print(evaluation_report(predictions).to_string())
    scored = predictions[pd.to_datetime(predictions["local_date"]).dt.month.isin(SCORED_MONTHS)]
    comparison = paired_brier_difference(
        scored["label"], scored["elo_prob_home"], scored["probability"],
        scored["local_date"], scored["season"],
    )  # fmt: skip
    print("vs Elo alone:", comparison.model_dump())
    return 0


if __name__ == "__main__":
    sys.exit(main())
