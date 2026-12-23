"""Predictions that need more than one fit per test season (2026-12-12, testing plan Phase 1).

In plain words: tested models that must be trained more than once for each season.

* :func:`refit_predictions` (N35, N39): the Elo-anchored logistic refitted inside the test
  season on every game played before the predicted day, optionally with exponential weights.
* :func:`choose_by_earlier_seasons` (N60, N144): per test season, the candidate that predicted
  the earlier test seasons best.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from src.modeling.run_models import CALIBRATION_FRACTION, fold_slices

PREDICTION_COLUMNS = ["season", "label", "probability", "date"]


def refit_weights(
    days: NDArray[np.datetime64], cutoff: np.datetime64, half_life: float
) -> NDArray[np.float64]:
    """``0.5 ** (age / half_life)``, age counted in distinct game dates, so winters add nothing."""
    calendar = np.unique(days)
    age = np.searchsorted(calendar, cutoff) - np.searchsorted(calendar, days)
    weights: NDArray[np.float64] = np.power(0.5, age / half_life)
    return weights


def refit_predictions(
    features: pd.DataFrame,
    labels: pd.Series[int],
    seasons: pd.Series[int],
    dates: pd.Series[pd.Timestamp],
    game_ids: pd.Series[int],
    make_model: Callable[[], Pipeline],
    *,
    block_days: int,
    unfinished: Collection[int] = (),
    half_life: float | None = None,
    dropped: Collection[str] = (),
) -> pd.DataFrame:
    """Walk forward, refitting every ``block_days`` days of each test season.

    A block starting on day ``d`` is predicted by a model fitted on every earlier season and
    on the test season's games dated before ``d``. A game finished on a later day
    (``unfinished``) never enters current-season training: its result was not known then.
    Missing values are filled and the model fitted as :func:`walk_forward_predictions` does
    it, so the first block of a season (no new games) reproduces the season-by-season
    prediction.

    Args:
        features: One row per game, in time order.
        labels: Home win per row.
        seasons: Season per row.
        dates: Calendar date per row.
        game_ids: Game id per row.
        make_model: A fresh ``StandardScaler`` + ``LogisticRegression`` pipeline.
        block_days: Days between refits (1 refits every game day).
        unfinished: Game ids finished on a later day than they started.
        half_life: Halve a training row's weight every this many game dates; ``None`` weights
            every row equally.
        dropped: Feature columns the model must not see (bookkeeping columns).

    Returns:
        ``season``, ``label``, ``probability`` and ``date`` indexed by ``game_id``.

    Raises:
        ValueError: If the rows are not in date order, or a training game is not before the
            block it predicts.
    """
    days = pd.to_datetime(dates).dt.normalize().to_numpy().astype("datetime64[D]")
    if (np.diff(days) < np.timedelta64(0, "D")).any():
        raise ValueError("rows must be in date order")
    season_values = seasons.to_numpy()
    finished = ~game_ids.isin(list(unfinished)).to_numpy()
    inputs = features.drop(columns=[c for c in dropped if c in features.columns])
    probabilities = np.full(len(features), np.nan)
    for season in np.unique(season_values)[1:]:
        current = season_values == season
        offsets = (days - days[current].min()).astype(int)
        blocks = np.where(current, offsets // block_days, -1)
        for block in np.unique(blocks[current]):
            test = blocks == block
            cutoff = days[current].min() + np.timedelta64(int(block) * block_days, "D")
            train = (season_values < season) | (current & (days < cutoff) & finished)
            if days[train].max() >= cutoff:
                raise ValueError(f"training reaches {days[train].max()} for the block of {cutoff}")
            slices = fold_slices((inputs[train], labels[train]), inputs[test], CALIBRATION_FRACTION)
            rows = pd.concat([slices.x_fit, slices.x_cal])
            outcomes = np.concatenate([np.asarray(slices.y_fit), np.asarray(slices.y_cal)])
            model = make_model()
            weights = {}
            if half_life is not None:
                row_weights = refit_weights(days[train], cutoff, half_life)
                weights = {f"{name}__sample_weight": row_weights for name, _ in model.steps}
            model.fit(rows, outcomes, **weights)
            probabilities[test] = model.predict_proba(slices.x_test)[:, 1]
    predicted = ~np.isnan(probabilities)
    return pd.DataFrame(
        {
            "season": season_values[predicted],
            "label": labels.to_numpy()[predicted],
            "probability": probabilities[predicted],
            "date": dates.to_numpy()[predicted],
        },
        index=pd.Index(game_ids.to_numpy()[predicted], name="game_id"),
    )


def choose_by_earlier_seasons(
    candidates: Mapping[str, pd.DataFrame], default: str, months: Collection[int]
) -> pd.DataFrame:
    """Each season's rows from the candidate with the lowest Brier on earlier seasons.

    Args:
        candidates: Out-of-sample predictions per candidate, on the same games
            (:data:`PREDICTION_COLUMNS`, indexed by game id).
        default: The candidate of the first season, which has nothing earlier to judge by.
        months: The months that count, matching how experiments are scored.
    """
    base = candidates[default]
    scored = pd.to_datetime(base["date"]).dt.month.isin(list(months))
    losses = pd.DataFrame(
        {
            name: (frame.loc[base.index, "probability"] - base["label"]) ** 2
            for name, frame in candidates.items()
        }
    )[scored]
    chosen = []
    for season in sorted(base["season"].unique()):
        earlier = losses[base.loc[losses.index, "season"] < season]
        name = default if earlier.empty else str(earlier.mean().idxmin())
        frame = candidates[name]
        chosen.append(frame.loc[base.index[base["season"] == season]])
    combined: pd.DataFrame = pd.concat(chosen)[PREDICTION_COLUMNS]
    return combined
