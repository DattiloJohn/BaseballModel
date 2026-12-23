"""Run each datapoint family on each model, against the same model without it.

In plain words: checks whether a new kind of information helps, by running each model with and
without it.

The pre-registered test matrix of :mod:`src.features.datapoint_registry`: for every built family
(research list items 24-100) and every model configuration (home win compact, home win V2, totals,
spread, strikeouts) the model is fitted walk-forward season by season with and without the
family's columns, and the two sets of predictions are compared on identical games with the
project's paired test (:func:`~src.modeling.calibration_metrics.paired_brier_difference`, which is
a Brier difference for the home-win models and a squared-error difference for expected counts
and margins). A family is **adopted only if the adoption rule holds in both periods**
(choose on 2017-2021, confirm on 2022-2026): the interval of the paired difference excludes 0, or
nearly every season improves and the mean gain is at least 0.0003 (README §4).

The harness reuses each model's own frames and walk-forward functions: the home-win experiment
machinery (:mod:`src.modeling.model_experiments`), the totals, spread and strikeout notebooks'
calls. Columns come from the family tables only; no market column, closing line or outcome
reaches a model.

CLI
---
    python -m src.modeling.datapoint_ablation --model strikeouts --out data/research/matrix.csv
    python -m src.modeling.datapoint_ablation --model home_compact --family game_setting

Tests run in ``--workers`` processes (default ``BASEBALL_N_JOBS``), each giving its models one
thread; ``--workers 1`` runs them one after another in this process. The scores are the same.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, Protocol

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.features import feature_sets
from src.features.datapoint_common import (
    FamilySpec,
    load_family_columns,
    orient_for_start,
    side_names,
)
from src.features.datapoint_registry import ModelName, load_specs
from src.modeling import model_experiments as me
from src.modeling.calibration_metrics import paired_brier_difference
from src.modeling.parallel_runs import default_workers, map_single_threaded
from src.spreads import spread_features, spread_models
from src.strikeouts import strikeout_features, strikeout_models
from src.totals import total_features, total_models
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

Period = Literal["selection", "confirmation"]
PERIODS: Final[tuple[Period, ...]] = ("selection", "confirmation")
Style = Literal["diff", "levels", "oriented"]


class PeriodScore(BaseModel):
    """One period's paired comparison of a candidate against its baseline."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    mean_difference: float
    ci_low: float
    ci_high: float
    seasons_improved: int
    seasons: int
    meets_rule: bool


def family_columns(spec: FamilySpec, items: Iterable[int], style: Style) -> tuple[str, ...]:
    """The columns ``items`` of ``spec`` add to a model, in the model's ``style``.

    ``diff``: home minus away (the home-win and spread models); ``levels``: both sides (totals);
    ``oriented``: the starter's own side, the opponent and their difference (strikeouts). Game
    columns come as they are.
    """
    columns: list[str] = []
    for item in items:
        for base in spec.items[item]:
            if base not in spec.side_columns:
                columns.append(base)
                continue
            home, away, diff = side_names(base)
            if style == "diff":
                columns.append(diff)
            elif style == "levels":
                columns.extend([home, away])
            else:
                columns.extend([f"own_{base}", f"opp_{base}", f"own_{base}_diff"])
    return tuple(dict.fromkeys(columns))


def compare(
    label: pd.Series[float],
    baseline: pd.Series[float],
    candidate: pd.Series[float],
    dates: pd.Series[Any],
    seasons: pd.Series[int],
) -> dict[Period, PeriodScore]:
    """The paired comparison in each period (rows aligned by index; unscored seasons dropped)."""
    periods = me.PROTOCOL.period_of(seasons)
    scores: dict[Period, PeriodScore] = {}
    for period in PERIODS:
        rows = (periods == period) & candidate.notna() & baseline.notna()
        result = paired_brier_difference(
            label[rows], baseline[rows], candidate[rows], dates[rows], seasons[rows]
        )
        scores[period] = PeriodScore(
            games=int(rows.sum()),
            mean_difference=result.mean_difference,
            ci_low=result.ci_low,
            ci_high=result.ci_high,
            seasons_improved=result.seasons_improved,
            seasons=len(result.season_differences),
            meets_rule=result.meets_adoption_rule(),
        )
    return scores


class Context(Protocol):
    """A model with its baseline fitted once: ``score(columns)`` compares a candidate with it."""

    style: Style

    def score(self, columns: tuple[str, ...]) -> dict[Period, PeriodScore]:
        """The candidate with ``columns`` added to the baseline inputs, against the baseline."""
        ...


def merged_family_frame(
    connection: duckdb.DuckDBPyConnection, specs: Iterable[FamilySpec]
) -> pd.DataFrame:
    """``game_pk`` and every model column of every built family, one row per game."""
    frame: pd.DataFrame | None = None
    for spec in specs:
        loaded = load_family_columns(connection, spec)
        if loaded is None:
            raise ValueError(f"{spec.table} is not built: {spec.builder_command}")
        frame = (
            loaded if frame is None else frame.merge(loaded, on="game_pk", validate="one_to_one")
        )
    assert frame is not None
    return frame


def merge_family(frame: pd.DataFrame, family: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with the family columns it does not already hold, joined on ``gamePk``.

    A family column named like a column of ``frame`` is not added (the frame's own is kept), so a
    candidate never carries a column twice.
    """
    names = [c for c in family.columns if c != "game_pk" and c not in frame.columns]
    merged = frame.merge(
        family[["game_pk", *names]], left_on="gamePk", right_on="game_pk", how="left"
    )
    merged.index = frame.index
    return merged


class HomeContext:
    """The Elo-anchored compact model or the V2 stumps ensemble, scored as the suites score them."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        kind: Literal["compact", "v2"],
        extra: tuple[str, ...],
    ) -> None:
        """Load the frame with every family column available and fit the baseline."""
        self.style: Style = "diff"
        self.protocol = me.ELO_ANCHORED_PROTOCOL if kind == "compact" else me.PROTOCOL
        if kind == "compact":
            self.data = me.compact_data(connection, extra_game_features=extra)
            self.builder = me.compact_builder(me.logistic_model(0.01))
        else:
            self.data = me.v2_data(connection, False, extra)
            self.builder = me.ensemble_builder("stumps")
        self.base = [c for c in self.data.features.columns if c not in extra]
        self.baseline = me.out_of_sample(self._subset(()), self.builder)

    def _subset(self, columns: tuple[str, ...]) -> me.ExperimentData:
        features = self.data.features[[*self.base, *columns]]
        return me.ExperimentData(
            features, self.data.labels, self.data.seasons, self.data.dates, self.data.game_ids
        )

    def score(self, columns: tuple[str, ...]) -> dict[Period, PeriodScore]:
        """Candidate against baseline with the experiment machinery's own scoring."""
        candidate = me.out_of_sample(self._subset(columns), self.builder)
        results = me.score_experiment(candidate, self.baseline, self.protocol)
        return {
            period: PeriodScore(
                games=r.games, mean_difference=r.brier_difference, ci_low=r.ci_low,
                ci_high=r.ci_high, seasons_improved=r.seasons_improved, seasons=r.seasons,
                meets_rule=r.meets_rule,
            )
            for period, r in results.items()
        }  # fmt: skip


class TotalsContext:
    """The totals preset on the notebook's inputs."""

    style: Style = "levels"

    def __init__(self, connection: duckdb.DuckDBPyConnection, family: pd.DataFrame) -> None:
        """Load the totals frame, add the family columns and fit the baseline."""
        inputs = total_features.load_total_inputs(connection)
        lineup_columns = feature_sets.lineup_feature_columns(inputs.lineup_features)
        v2_columns = feature_sets.build_feature_set(
            "v2", lineup_columns, include_team_strength=True,
            bullpen_groups=("rest", "roster", "available"),
        ).columns  # fmt: skip
        frame = total_features.prepare_total_frame(inputs)
        self.base = list(
            total_features.build_total_feature_set(
                v2_columns, list(frame.columns), total_features.BASE_GROUPS
            ).columns
        )
        merged = merge_family(frame, family)
        self.frame = merged
        self.totals = merged[total_features.TOTAL_COLUMN]
        self.seasons = merged[feature_sets.SEASON_COLUMN]
        self.baseline = total_models.walk_forward_totals(
            merged[self.base], self.totals, self.seasons
        )

    def score(self, columns: tuple[str, ...]) -> dict[Period, PeriodScore]:
        """Squared error of the expected total, candidate against baseline."""
        games = total_models.walk_forward_totals(
            self.frame[[*self.base, *columns]], self.totals, self.seasons
        )
        index = self.baseline.index
        return compare(
            self.baseline["label"], self.baseline["mean"], games.loc[index, "mean"],
            self.frame.loc[index, "game_date"].dt.date, self.baseline["season"],
        )  # fmt: skip


class SpreadContext:
    """The spread preset on the notebook's inputs (squared error of the expected margin)."""

    style: Style = "diff"

    def __init__(self, connection: duckdb.DuckDBPyConnection, family: pd.DataFrame) -> None:
        """Load the spread frame, add the family columns and fit the baseline."""
        inputs = spread_features.load_spread_inputs(connection)
        v2_columns = spread_features.v2_feature_columns(inputs)
        frame = spread_features.prepare_spread_frame(inputs)
        self.base = list(
            spread_features.build_spread_feature_set(
                v2_columns, spread_features.SPREAD_GROUPS
            ).columns
        )
        merged = merge_family(frame, family)
        self.frame = merged
        self.margins = merged[spread_features.MARGIN_COLUMN]
        self.seasons = merged[feature_sets.SEASON_COLUMN]
        self.baseline = spread_models.walk_forward_spreads(
            merged[self.base], self.margins, self.seasons
        ).games

    def score(self, columns: tuple[str, ...]) -> dict[Period, PeriodScore]:
        """Squared error of the expected margin, candidate against baseline."""
        games = spread_models.walk_forward_spreads(
            self.frame[[*self.base, *columns]], self.margins, self.seasons
        ).games
        index = self.baseline.index
        return compare(
            self.baseline["label"], self.baseline["mean"], games.loc[index, "mean"],
            self.frame.loc[index, "game_date"].dt.date, self.baseline["season"],
        )  # fmt: skip


class StrikeoutContext:
    """The strikeout preset on the starts frame, family columns oriented to the starter's side."""

    style: Style = "oriented"

    def __init__(
        self, connection: duckdb.DuckDBPyConnection, family: pd.DataFrame, specs: list[FamilySpec]
    ) -> None:
        """Load the starts frame, orient the family columns and fit the baseline."""
        inputs = strikeout_features.load_strikeout_inputs(connection)
        frame = strikeout_features.prepare_strikeout_frame(inputs).reset_index(drop=True)
        aligned = frame[["game_pk"]].merge(family, on="game_pk", how="left", validate="many_to_one")
        parts = [orient_for_start(aligned, frame["is_home"], spec) for spec in specs]
        # a game column the frame already holds (the experimental strikeout context table builds
        # the same clock and rule columns) is kept once: the definitions are equal
        new = [part.loc[:, ~part.columns.isin(frame.columns)] for part in parts]
        self.frame = pd.concat([frame, *new], axis=1)
        assert not self.frame.columns.duplicated().any()
        self.base = list(
            strikeout_features.build_strikeout_feature_set(
                strikeout_features.STRIKEOUT_GROUPS
            ).columns
        )
        self.target = self.frame[strikeout_features.STRIKEOUT_COLUMN]
        self.seasons = self.frame[strikeout_features.SEASON_COLUMN]
        self.baseline = strikeout_models.walk_forward_strikeouts(
            self.frame[self.base], self.target, self.seasons
        )

    def score(self, columns: tuple[str, ...]) -> dict[Period, PeriodScore]:
        """Squared error of the expected strikeouts, candidate against baseline."""
        games = strikeout_models.walk_forward_strikeouts(
            self.frame[[*self.base, *columns]], self.target, self.seasons
        )
        index = self.baseline.index
        return compare(
            self.baseline["label"], self.baseline["mean"], games.loc[index, "mean"],
            pd.to_datetime(self.frame.loc[index, "game_date"]).dt.date, self.baseline["season"],
        )  # fmt: skip


def make_context(
    connection: duckdb.DuckDBPyConnection, model: ModelName, specs: list[FamilySpec]
) -> Context:
    """The context of ``model`` with every family's columns available."""
    family = merged_family_frame(connection, specs)
    everything = tuple(
        column for spec in specs for column in family_columns(spec, spec.items, "diff")
    )
    if model == "home_compact":
        return HomeContext(connection, "compact", everything)
    if model == "home_v2":
        return HomeContext(connection, "v2", everything)
    if model == "totals":
        return TotalsContext(connection, family)
    if model == "spread":
        return SpreadContext(connection, family)
    return StrikeoutContext(connection, family, specs)


def result_row(
    model: ModelName, family: str, variant: str, columns: tuple[str, ...],
    scores: dict[Period, PeriodScore], seconds: float,
) -> dict[str, object]:  # fmt: skip
    """One flat row of the results table."""
    row: dict[str, object] = {
        "model": model, "family": family, "variant": variant, "columns": len(columns),
        "seconds": round(seconds, 1),
    }  # fmt: skip
    for period, score in scores.items():
        row |= {f"{period}_{name}": value for name, value in score.model_dump().items()}
    row["adopt"] = all(scores[period].meets_rule for period in PERIODS)
    return row


MODEL_STYLES: Final[dict[ModelName, Style]] = {
    "home_compact": "diff",
    "home_v2": "diff",
    "totals": "levels",
    "spread": "diff",
    "strikeouts": "oriented",
}
"""The column style of each model's context, known before the context is loaded."""


class PlannedTest(NamedTuple):
    """One pre-registered test: a model with a set of columns added to its baseline inputs."""

    model: ModelName
    family: str
    variant: str
    columns: tuple[str, ...]


def planned_tests(
    model: ModelName,
    families: list[str] | None,
    items: bool,
    everything: bool,
    skip_items: frozenset[int] = frozenset(),
) -> list[PlannedTest]:
    """The tests of ``model`` in the order they are reported.

    Each chosen family as a whole (without ``skip_items``; a family none of whose items is
    skipped is left out of a supplementary run), then each of its items alone if ``items``,
    and last all families together if ``everything``.
    """
    specs_by_name = load_specs()
    style = MODEL_STYLES[model]
    suffix = f" (without item {', '.join(map(str, sorted(skip_items)))})" if skip_items else ""
    tests: list[PlannedTest] = []
    for name, spec in specs_by_name.items():
        if families and name not in families:
            continue
        kept = [item for item in spec.items if item not in skip_items]
        if kept and (len(kept) < len(spec.items) or not skip_items):
            tests.append(
                PlannedTest(model, spec.name, f"family{suffix}", family_columns(spec, kept, style))
            )
        if items and not skip_items:
            tests.extend(
                PlannedTest(model, spec.name, f"item {item}", family_columns(spec, [item], style))
                for item in spec.items
            )
    if everything:
        columns = tuple(
            dict.fromkeys(
                column
                for spec in specs_by_name.values()
                for column in family_columns(
                    spec, [item for item in spec.items if item not in skip_items], style
                )
            )
        )
        tests.append(PlannedTest(model, "all families", f"everything{suffix}", columns))
    return tests


_CONTEXTS: Final[dict[ModelName, Context]] = {}
"""This process's loaded contexts: the frame and the fitted baseline, built on first use."""


def score_test(test: PlannedTest) -> tuple[dict[Period, PeriodScore], float]:
    """The scores of ``test`` and the seconds its walk-forward took.

    The model's context (its frame with every family's columns, and its baseline) is loaded
    once per process and kept, so a worker process pays for it on its first test only.
    """
    if test.model not in _CONTEXTS:
        with connect(read_only=True) as connection:
            _CONTEXTS[test.model] = make_context(
                connection, test.model, list(load_specs().values())
            )
    started = time.time()
    scores = _CONTEXTS[test.model].score(test.columns)
    return scores, time.time() - started


def run(
    model: ModelName,
    families: list[str] | None,
    items: bool,
    everything: bool,
    out: Path | None,
    skip_items: frozenset[int] = frozenset(),
    workers: int = 1,
) -> pd.DataFrame:
    """Score the pre-registered tests of ``model`` and write the results to ``out`` as they come.

    Args:
        model: The model configuration.
        families: Only these families (all of them when empty or None).
        items: Also score each item alone.
        everything: Also score all families together.
        out: A CSV rewritten after every test, so a stopped run keeps what it finished.
        skip_items: Items left out of the family and everything runs (a supplementary run).
        workers: Processes to score with (:func:`~src.modeling.parallel_runs.map_single_threaded`);
            each loads the frame and fits the baseline once. The scores do not depend on it.
    """
    tests = planned_tests(model, families, items, everything, skip_items)
    rows: list[dict[str, object]] = []
    for test, (scores, seconds) in zip(
        tests, map_single_threaded(score_test, tests, workers), strict=True
    ):
        rows.append(result_row(model, test.family, test.variant, test.columns, scores, seconds))
        logger.info(
            "%s %s %s: %s",
            model,
            test.family,
            test.variant,
            {p: round(s.mean_difference, 5) for p, s in scores.items()},
        )
        if out is not None:
            pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Run the matrix for one model."""
    parser = argparse.ArgumentParser(description="Datapoint families on one model")
    parser.add_argument("--model", required=True, choices=get_models())
    parser.add_argument("--family", action="append", help="only this family (repeatable)")
    parser.add_argument("--items", action="store_true", help="also score each item alone")
    parser.add_argument(
        "--everything", action="store_true", help="also score all families together"
    )
    parser.add_argument(
        "--skip-item",
        type=int,
        action="append",
        default=[],
        help="leave this item out of the family and everything runs (a supplementary run)",
    )
    parser.add_argument("--out", type=Path, help="CSV written after every test")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers(),
        help="processes to score with, one model thread each (default: BASEBALL_N_JOBS)",
    )
    arguments = parser.parse_args(argv)
    table = run(
        arguments.model,
        arguments.family,
        arguments.items,
        arguments.everything,
        arguments.out,
        frozenset(arguments.skip_item),
        arguments.workers,
    )
    print(table.to_string())
    return 0


def get_models() -> list[str]:
    """The model names of the pre-registered matrix."""
    from src.features.datapoint_registry import PREREGISTERED

    return list(PREREGISTERED.models)


if __name__ == "__main__":
    sys.exit(main())
