"""Model B: what the pitch does, as a chain of separate models rather than one target.

In plain words: predicts what will happen to a pitch: a swing, a miss or contact.

Targets, each its own model on the rows where it is defined:

* ``swing``: P(swing) on every pitch;
* ``whiff``: P(miss | swing) on swings;
* ``called_strike``: P(strike | taken) on pitches not swung at (balls and called strikes);
* ``contact_quality``: expected xwOBA on balls in play (regression);
* ``run_value``: runs saved per pitch, pitcher's side (regression on ``-delta_run_exp``).

From them: ``csw_rate = P(swing) * P(whiff | swing) + (1 - P(swing)) * P(called strike | take)``.

**Feature sets** are nested so the value of the earlier pitches can be read off:

* ``pitch``: the pitch itself (class, speed, spin, shape, release point, location in the hitter's
  frame, zone), the count, outs, bases, score, the hands;
* ``sequence``: ``pitch`` plus the earlier pitches of the plate appearance (classes, results,
  speed, location, the change in speed and location from the last pitch, fastball/breaking/
  offspeed counts so far).

The pitch-only expectation is what :mod:`src.sequencing.sequence_effectiveness` subtracts from the
actual outcome. These are models of an association; a pitcher's choice of sequence is not random.

Walk-forward as in :mod:`src.sequencing.next_pitch` (train on earlier seasons only, a fixed sample
of rows per season).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from src.analysis.analytics_schemas import Column
from src.core.config import get_logger, get_settings
from src.core.lightgbm_params import LightGBMParams
from src.sequencing.features import create_pitch_transition_features
from src.sequencing.next_pitch import SELECTION_SEASONS, training_seasons
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

PITCH_FEATURES: Final[tuple[str, ...]] = (
    "cur_code", "cur_speed", "cur_spin", "cur_plate_x_adj", "cur_plate_z", "cur_zone",
    "cur_pfx_x_adj", "cur_pfx_z", "cur_release_x_adj", "cur_release_z",
    "balls", "strikes", "outs", "bases", "score_diff", "inning", "same_hand", "hand_code",
)  # fmt: skip
SEQUENCE_FEATURES: Final[tuple[str, ...]] = (
    "pitch_in_seq", "prev1_code", "prev2_code", "prev3_code", "prev1_result_code",
    "prev2_result_code", "prev1_speed", "prev1_plate_x_adj", "prev1_plate_z", "prev1_zone",
    "d_speed", "d_plate_x", "d_plate_z", "seq_fastball", "seq_breaking", "seq_offspeed",
    "repeat_prev",
)  # fmt: skip
FEATURE_SETS: Final[dict[str, tuple[str, ...]]] = {
    "pitch": PITCH_FEATURES,
    "sequence": PITCH_FEATURES + SEQUENCE_FEATURES,
}
CATEGORICAL: Final[tuple[str, ...]] = (
    "cur_code", "prev1_code", "prev2_code", "prev3_code", "prev1_result_code", "prev2_result_code",
)  # fmt: skip
TARGETS: Final[tuple[str, ...]] = (
    "swing", "whiff", "called_strike", "contact_quality", "run_value",
)  # fmt: skip
RESULT_CODES: Final[dict[str, int]] = {
    "ball": 0, "called_strike": 1, "whiff": 2, "foul": 3, "in_play": 4,
}  # fmt: skip
COLUMNS_SQL: Final[str] = """
    game_pk, at_bat_number, pitch_number, pitcher, batter, season, game_start, stand, p_throws,
    balls, strikes, outs, inning, bases, score_diff, pitch_in_seq, count_group,
    cur_class, cur_speed, cur_spin, cur_plate_x, cur_plate_z, cur_zone, cur_pfx_x, cur_pfx_z,
    cur_release_x, cur_release_z, cur_result, cur_swing, cur_whiff, cur_xwoba,
    cur_delta_run_exp, prev1_class, prev2_class, prev3_class, prev4_class, prev1_result, prev2_result,
    prev1_speed, prev2_speed, prev1_plate_x, prev1_plate_z, prev1_zone, prev2_plate_x,
    prev2_plate_z, seq_fastball, seq_breaking, seq_offspeed
"""


class OutcomeSettings(BaseModel):
    """Training settings (fixed in advance)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    train_rows_per_season: int = 100_000
    n_estimators: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 63
    min_child_samples: int = 200
    seed: int = 0
    n_jobs: int = 4

    def params(self, objective: str) -> LightGBMParams:
        """LightGBM parameters for ``binary`` or ``regression``."""
        return LightGBMParams(
            objective="binary" if objective == "binary" else "regression",
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            num_leaves=self.num_leaves, min_child_samples=self.min_child_samples,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
            random_state=self.seed,
        )  # fmt: skip


def load_outcome_matrix(
    season: int,
    connection: duckdb.DuckDBPyConnection,
    sample_rows: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """One season of pitches with the outcome-model features and the five targets."""
    frame = connection.execute(
        f"SELECT {COLUMNS_SQL} FROM gold.pitch_sequence WHERE season = {int(season)} "
        "AND cur_class IS NOT NULL ORDER BY game_start, game_pk, at_bat_number, pitch_number"
    ).df()
    if sample_rows is not None and sample_rows < len(frame):
        frame = frame.sample(sample_rows, random_state=seed).sort_index().reset_index(drop=True)
    return prepare_outcome_rows(frame)


def prepare_outcome_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Add codes, hitter-frame coordinates, changes and targets to ``gold.pitch_sequence`` rows."""
    out = create_pitch_transition_features(frame)
    side = np.where(out["stand"] == "L", -1.0, 1.0)
    hand = np.where(out["p_throws"] == "L", -1.0, 1.0)
    out["cur_plate_x_adj"] = out["cur_plate_x"] * side
    out["cur_pfx_x_adj"] = out["cur_pfx_x"] * hand
    out["cur_release_x_adj"] = out["cur_release_x"] * hand
    out["prev1_plate_x_adj"] = out["prev1_plate_x"] * side
    out["d_speed"] = out["cur_speed"] - out["prev1_speed"]
    out["d_plate_x"] = out["cur_plate_x_adj"] - out["prev1_plate_x_adj"]
    out["d_plate_z"] = out["cur_plate_z"] - out["prev1_plate_z"]
    out["same_hand"] = (out["stand"] == out["p_throws"]).astype("int8")
    out["hand_code"] = (out["p_throws"] == "R").astype("int8")
    for lag in (1, 2):
        out[f"prev{lag}_result_code"] = out[f"prev{lag}_result"].map(RESULT_CODES).fillna(-1)
    result = out["cur_result"]
    out["y_swing"] = out["cur_swing"].astype("int8")
    out["y_whiff"] = out["cur_whiff"].astype("float32")
    out["y_called_strike"] = (result == "called_strike").astype("float32")
    out["y_contact_quality"] = out["cur_xwoba"].where(result == "in_play")
    out["y_run_value"] = -out["cur_delta_run_exp"]
    return out


class OutcomeModels(NamedTuple):
    """The five fitted models of one feature set."""

    feature_set: str
    columns: tuple[str, ...]
    swing: Any
    whiff: Any
    called_strike: Any
    contact_quality: Any
    run_value: Any


def _fit(model: Any, rows: pd.DataFrame, columns: Sequence[str], target: str) -> Any:
    categorical = [name for name in CATEGORICAL if name in columns]
    model.fit(rows[list(columns)], rows[target], categorical_feature=categorical)
    return model


def fit_pitch_outcome_models(
    train: pd.DataFrame, feature_set: str = "pitch", settings: OutcomeSettings | None = None
) -> OutcomeModels:
    """Fit the five models of ``feature_set`` on ``train`` (rows of :func:`load_outcome_matrix`)."""
    use = settings or OutcomeSettings(n_jobs=get_settings().runtime.n_jobs)
    columns = FEATURE_SETS[feature_set]
    swung = train[train["y_swing"] == 1]
    taken = train[(train["y_swing"] == 0) & train["cur_result"].isin(["ball", "called_strike"])]
    contact = train[train["y_contact_quality"].notna()]
    valued = train[train["y_run_value"].notna()]
    binary, regress = use.params("binary"), use.params("regression")
    return OutcomeModels(
        feature_set, columns,
        _fit(binary.classifier(use.n_jobs), train, columns, "y_swing"),
        _fit(binary.classifier(use.n_jobs), swung, columns, "y_whiff"),
        _fit(binary.classifier(use.n_jobs), taken, columns, "y_called_strike"),
        _fit(regress.regressor(use.n_jobs), contact, columns, "y_contact_quality"),
        _fit(regress.regressor(use.n_jobs), valued, columns, "y_run_value"),
    )  # fmt: skip


def predict_pitch_outcome(rows: pd.DataFrame, models: OutcomeModels) -> pd.DataFrame:
    """Expected outcomes of each pitch, aligned with ``rows``.

    Columns ``swing_rate``, ``whiff_per_swing``, ``called_strike_per_take``, ``csw_rate``,
    ``xwoba_on_contact`` and ``run_value`` (pitcher's side, runs per pitch). ``rows`` must be
    prepared by :func:`prepare_outcome_rows`.
    """
    frame = rows[list(models.columns)]
    swing = models.swing.predict_proba(frame)[:, 1]
    whiff = models.whiff.predict_proba(frame)[:, 1]
    strike = models.called_strike.predict_proba(frame)[:, 1]
    return pd.DataFrame(
        {
            "swing_rate": swing, "whiff_per_swing": whiff, "called_strike_per_take": strike,
            "csw_rate": swing * whiff + (1.0 - swing) * strike,
            "xwoba_on_contact": models.contact_quality.predict(frame),
            "run_value": models.run_value.predict(frame),
        },
        index=rows.index,
    )  # fmt: skip


def binary_log_loss(y: NDArray[np.float64], p: NDArray[np.float64]) -> float:
    """Mean log loss of probabilities ``p`` of the event ``y``."""
    clipped = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)).mean())


def score_outcome_models(test: pd.DataFrame, expected: pd.DataFrame) -> dict[str, float]:
    """Log loss of the swing, whiff and called-strike models and RMSE of the two regressions."""
    swung = test["y_swing"] == 1
    taken = (test["y_swing"] == 0) & test["cur_result"].isin(["ball", "called_strike"])
    contact = test["y_contact_quality"].notna()
    valued = test["y_run_value"].notna()

    def rmse(y: Column, p: Column) -> float:
        return float(np.sqrt(((y - p) ** 2).mean()))

    return {
        "swing_log_loss": binary_log_loss(test["y_swing"].to_numpy(), expected["swing_rate"].to_numpy()),
        "whiff_log_loss": binary_log_loss(
            test.loc[swung, "y_whiff"].to_numpy(), expected.loc[swung, "whiff_per_swing"].to_numpy()
        ),
        "called_strike_log_loss": binary_log_loss(
            test.loc[taken, "y_called_strike"].to_numpy(),
            expected.loc[taken, "called_strike_per_take"].to_numpy(),
        ),
        "contact_quality_rmse": rmse(test.loc[contact, "y_contact_quality"], expected.loc[contact, "xwoba_on_contact"]),
        "run_value_rmse": rmse(test.loc[valued, "y_run_value"], expected.loc[valued, "run_value"]),
    }  # fmt: skip


def walk_forward_outcomes(
    connection: duckdb.DuckDBPyConnection,
    test_seasons: Sequence[int],
    feature_sets: Sequence[str] = ("pitch", "sequence"),
    settings: OutcomeSettings | None = None,
) -> pd.DataFrame:
    """Score each feature set on each test season, trained on the seasons before it."""
    use = settings or OutcomeSettings(n_jobs=get_settings().runtime.n_jobs)
    samples: dict[int, pd.DataFrame] = {}
    rows = []
    for season in test_seasons:
        earlier = training_seasons(season)
        for s in earlier:
            if s not in samples:
                samples[s] = load_outcome_matrix(s, connection, use.train_rows_per_season, use.seed)
        train = pd.concat([samples[s] for s in earlier], ignore_index=True)
        test = load_outcome_matrix(season, connection)
        for feature_set in feature_sets:
            models = fit_pitch_outcome_models(train, feature_set, use)
            scores = score_outcome_models(test, predict_pitch_outcome(test, models))
            rows.append({"season": season, "feature_set": feature_set, "rows": len(test), **scores})
            logger.info("outcome models %s %d done", feature_set, season)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Walk-forward scores of the outcome models, pitch-only against with-sequence."""
    parser = argparse.ArgumentParser(description="Pitch outcome models, walk-forward")
    parser.add_argument("--seasons", type=int, nargs="+", default=list(SELECTION_SEASONS))
    parser.add_argument("--json", help="write the table to this JSON file")
    arguments = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        table = walk_forward_outcomes(connection, arguments.seasons)
    print(table.round(4).to_string())
    if arguments.json:
        table.to_json(arguments.json, orient="records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
