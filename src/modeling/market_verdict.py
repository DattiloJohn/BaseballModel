"""The pre-registered test of a home-win model against the closing line (fixed 2026-12-03).

In plain words: the final exam: does the model beat the betting market? The rules were fixed
beforehand and the exam games are kept sealed.

The question (user, 2026-12-03): does a model built with play-by-play data beat the market on
Brier score? The market is the Odds API's no-vig consensus close (``platinum.game_odds``,
``close_home_prob_novig``), the only closing lines the project trusts (2024-2026). The model
takes no market price as an input.

Everything about the test is fixed here, before any development:

* **Games.** Every decided game (``silver.games``, not a tie) of a season that has an Odds API
  close. The set does not depend on the model: a model must predict every one of them, and
  :func:`compare_to_close` refuses predictions that miss a game.
* **Seasons.** 2024 is the development season: model choices that need the market may look at
  it as often as they like (``--development``). 2025 and 2026 are the verdict seasons and are
  sealed: no Brier on them (against the close *or* the outcomes, since the market's Brier on a
  fixed set is a constant) until the model is final. Feature work follows the project rule
  (choices on 2017-2021, held on 2022-2024), so it never touches them either.
* **Statistic.** Model Brier minus close Brier on identical games, with a 95% interval from a
  paired bootstrap that resamples whole calendar days
  (:func:`~src.modeling.calibration_metrics.paired_brier_difference`), 10,000 resamples, seed
  :data:`VERDICT_SEED`.
* **Pass rule.** The interval's upper end is below zero: the model's Brier is lower than the
  close's, and the bootstrap excludes a tie.

A final run (``--final``) needs a clean working tree and appends its result, the commit and a
hash of the predictions to :data:`VERDICT_LOG` (``data/research/market_verdict_log.jsonl``),
so every look at the sealed seasons is on record.

At the time of fixing, the starting gap on 2024 was +0.00146 for the Elo-anchored model
(:mod:`src.modeling.elo_model`, all 2,429 games, interval +0.00012 to +0.00272) and +0.00266
for Elo alone. To pass, a model has to improve by roughly the 2025-26 gap plus 0.001.

CLI
---
    python -m src.modeling.market_verdict --development --predictions p.parquet  # 2024
    python -m src.modeling.market_verdict --final --predictions p.parquet        # 2025-2026

``p.parquet`` holds ``game_pk`` and ``probability`` (the home team's win probability).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import PROJECT_ROOT, get_settings
from src.core.sql_helpers import SqlText
from src.modeling.calibration_metrics import paired_brier_difference
from src.warehouse.warehouse import connect

DEVELOPMENT_SEASONS: Final[tuple[int, ...]] = (2024,)
VERDICT_SEASONS: Final[tuple[int, ...]] = (2025, 2026)
VERDICT_SEED: Final[int] = 20261203
N_RESAMPLES: Final[int] = 10_000
CONFIDENCE: Final[float] = 0.95


def verdict_log_path() -> Path:
    """Where every final run is recorded."""
    return get_settings().paths.data_dir / "research" / "market_verdict_log.jsonl"


class MarketComparison(BaseModel):
    """A model against the close on the fixed games of some seasons."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    seasons: list[int]
    games: int
    model_brier: float
    close_brier: float
    difference: float
    """Model Brier minus close Brier (negative: the model is better)."""
    ci_low: float
    ci_high: float
    passed: bool
    """The pass rule: ``ci_high < 0``."""


def games_sql() -> SqlText:
    """The fixed games of the seasons in ``$seasons``: decided, with an Odds API close."""
    return """
        SELECT g.game_pk, g.season, g.local_date,
               CAST(g.home_score > g.away_score AS INTEGER) AS home_win,
               o.close_home_prob_novig AS close
        FROM silver.games g
        JOIN platinum.game_odds o ON o.gamePk = g.game_pk
        WHERE g.season IN (SELECT unnest($seasons::INTEGER[]))
          AND NOT g.is_tie
          AND o.close_home_prob_novig IS NOT NULL
        ORDER BY g.game_date, g.game_pk
    """


def fixed_games(connection: duckdb.DuckDBPyConnection, seasons: Sequence[int]) -> pd.DataFrame:
    """The games of ``seasons`` every model is scored on."""
    return connection.execute(games_sql(), {"seasons": list(seasons)}).df()


def compare_to_close(
    games: pd.DataFrame, predictions: pd.DataFrame, seasons: Sequence[int]
) -> MarketComparison:
    """Score ``predictions`` (``game_pk``, ``probability``) against the close on ``games``.

    Raises:
        ValueError: If a game has no prediction, a game is predicted twice, or a probability
            is not strictly between 0 and 1.
    """
    if predictions["game_pk"].duplicated().any():
        raise ValueError("a game is predicted more than once")
    scored = games.merge(predictions[["game_pk", "probability"]], on="game_pk", how="left")
    missing = int(scored["probability"].isna().sum())
    if missing:
        raise ValueError(f"{missing} of {len(scored)} games have no prediction")
    probability = scored["probability"].to_numpy(dtype=float)
    if not ((probability > 0) & (probability < 1)).all():
        raise ValueError("every probability must be strictly between 0 and 1")
    comparison = paired_brier_difference(
        scored["home_win"], scored["close"], probability, scored["local_date"], scored["season"],
        n_resamples=N_RESAMPLES, seed=VERDICT_SEED, confidence=CONFIDENCE,
    )  # fmt: skip
    outcome = scored["home_win"].to_numpy(dtype=float)
    return MarketComparison(
        seasons=sorted(int(season) for season in seasons),
        games=comparison.games,
        model_brier=float(np.mean((probability - outcome) ** 2)),
        close_brier=float(np.mean((scored["close"].to_numpy(dtype=float) - outcome) ** 2)),
        difference=comparison.mean_difference,
        ci_low=comparison.ci_low,
        ci_high=comparison.ci_high,
        passed=comparison.ci_high < 0,
    )


def predictions_hash(predictions: pd.DataFrame) -> str:
    """SHA-256 of the predictions, by game, so a logged verdict names exactly what it scored."""
    ordered = predictions[["game_pk", "probability"]].sort_values("game_pk")
    return hashlib.sha256(ordered.to_csv(index=False).encode()).hexdigest()


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def log_final(comparison: MarketComparison, predictions: pd.DataFrame, path: Path) -> None:
    """Append one final verdict to ``path`` (JSON Lines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "at": datetime.now(UTC).isoformat(),
        "commit": _git("rev-parse", "HEAD"),
        "predictions_sha256": predictions_hash(predictions),
        **comparison.model_dump(),
    }
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def main(argv: list[str] | None = None) -> int:
    """Score a prediction file on the development season or, once, on the verdict seasons."""
    parser = argparse.ArgumentParser(description="A home-win model against the closing line")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development", action="store_true", help="2024, as often as needed")
    mode.add_argument("--final", action="store_true", help="2025-2026: the sealed verdict")
    parser.add_argument(
        "--predictions", type=Path, required=True, help="parquet: game_pk, probability"
    )
    arguments = parser.parse_args(argv)
    seasons = VERDICT_SEASONS if arguments.final else DEVELOPMENT_SEASONS
    if arguments.final and _git("status", "--porcelain", "--untracked-files=no"):
        print("refusing the final verdict: commit the model first (the working tree is dirty)")
        return 1
    predictions = pd.read_parquet(arguments.predictions)
    with connect(read_only=True) as connection:
        games = fixed_games(connection, seasons)
    comparison = compare_to_close(games, predictions, seasons)
    if arguments.final:
        log_final(comparison, predictions, verdict_log_path())
    print(json.dumps(comparison.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
