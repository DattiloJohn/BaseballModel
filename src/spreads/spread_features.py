"""Run margin: the target, the pre-game inputs and the frame the spread notebook models.

In plain words: gathers what is known before a game that may affect the winning margin.

The spread model predicts the home team's run margin (``home_score - away_score``), the number a
run line is settled on. A margin says who is better *and by how much*, so its inputs are the
home-win model's: the V2 differences (home minus away), not the totals' levels.

Groups (:func:`build_spread_feature_set`):

``v2``
    The adopted V2 home-win feature set, exactly as the model notebook's v2 mode builds it: team
    rolling batting and pitching, starter Statcast, the lineup block, team strength (Elo, the
    run-differential priors), the starter extension and bullpen availability.
``run_rates``
    Home minus away runs scored and allowed per game this season before the game, shrunk toward
    the league (built by :func:`src.totals.total_features.team_run_rates`).
``environment``
    The totals' run environment: park run effect, league level, temperature, roof, plate umpire
    and month. A margin's spread grows with the run environment, and the home edge in runs may too.

The compact model (:data:`COMPACT_SPREAD_COLUMNS`) reads the Elo-anchored model's fourteen inputs
(:data:`src.modeling.elo_model.COMPACT_FEATURES`); the four the V2 frame lacks are joined from
:func:`src.modeling.elo_model.load_compact_frame`.

The rows are the totals' regulation games (:func:`src.totals.total_features.history_sql`): a game
called before the home team pitched nine innings is dropped (sportsbooks void run-line bets on
it, as on totals: a run line needs nine innings, or eight and a half with the home team ahead,
which is what ``homePitchingIP >= 9`` measures), as are the tie, the 2020-2021 seven-inning
doubleheaders and the games finished on a later day. Extra innings count. A regulation game never
ends level, so the margin is never 0.

Leakage: as for the totals. ``platinum.game_features`` columns must be on the pre-first-pitch
allowlist; the columns of the other lag-1 tables and the built ones are exempted by name only
(:func:`require_pre_game_spread_features`), and the game's result and every market column are
refused outright.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import pandas as pd

from src.features import feature_sets
from src.modeling import elo_model
from src.totals import total_features
from src.totals.total_features import ENVIRONMENT_SETTINGS, EnvironmentSettings, TotalInputs
from src.warehouse.warehouse import EARLY_SEASON_MONTHS

SpreadGroup: TypeAlias = Literal["v2", "run_rates", "environment"]
SPREAD_GROUPS: Final[tuple[SpreadGroup, ...]] = ("v2", "run_rates", "environment")
MARGIN_COLUMN: Final[str] = "home_margin"
REGULATION_COLUMN: Final[str] = total_features.REGULATION_COLUMN

V2_PLAYER_GROUPS: Final[tuple[feature_sets.PlayerGroup, ...]] = (
    "starter_recent",
    "starter_contact",
)
V2_BULLPEN_GROUPS: Final[tuple[feature_sets.BullpenGroup, ...]] = ("rest", "roster", "available")
"""The model notebook's v2 settings (``PLAYER_GROUPS`` and ``BULLPEN_GROUPS``)."""

RUN_RATE_DIFF_COLUMNS: Final[tuple[str, ...]] = ("runs_scored_pg_diff", "runs_allowed_pg_diff")
ENVIRONMENT_COLUMNS: Final[tuple[str, ...]] = total_features.ENVIRONMENT_COLUMNS
COMPACT_SPREAD_COLUMNS: Final[tuple[str, ...]] = elo_model.COMPACT_FEATURES
"""The compact model's inputs: the Elo-anchored home-win model's, all home minus away except
Elo's log-odds."""
COMPACT_EXTRA_COLUMNS: Final[tuple[str, ...]] = (
    elo_model.ELO_LOGIT,
    "sp_k_minus_bb_diff",
    "sp_stuff_plus_diff",
    "def_lineup_outs_diff",
)
"""Compact inputs the V2 frame does not have, joined from the Elo-anchored model's frame."""
BUILT_ENVIRONMENT_COLUMNS: Final[tuple[str, ...]] = tuple(
    column for column in ENVIRONMENT_COLUMNS if column != "umpire_score"
)
"""The environment columns built by :func:`src.totals.total_features.environment_features`."""
BUILT_COLUMNS: Final[frozenset[str]] = frozenset(
    {*RUN_RATE_DIFF_COLUMNS, *BUILT_ENVIRONMENT_COLUMNS, *COMPACT_EXTRA_COLUMNS}
)
"""Columns built here or joined from lag-1 tables other than ``platinum.game_features``
(``gold.game_weather``, ``gold.team_strength``, ``gold.pitcher_game_stats``,
``gold.pitcher_rolling_plus_metrics``, ``gold.defense_game``): exempt from its allowlist by name."""
FORBIDDEN_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        *total_features.FORBIDDEN_COLUMNS, MARGIN_COLUMN, "home_win",
    }
)  # fmt: skip
"""Columns that carry the game's own result: never an input, whatever any list says."""
FORBIDDEN_PREFIXES: Final[tuple[str, ...]] = (
    *total_features.FORBIDDEN_PREFIXES, "spread_close", "spread_open",
)  # fmt: skip
"""Market columns: benchmarks and backtest prices, never inputs."""


class SpreadInputs(NamedTuple):
    """Everything the spread frame is built from, read once from the warehouse."""

    totals: TotalInputs
    """The totals' inputs: game and lineup features, bullpen tables, weather and the history."""
    compact: pd.DataFrame
    """``game_pk`` and :data:`COMPACT_EXTRA_COLUMNS` from the Elo-anchored model's frame."""


def load_spread_inputs(connection: duckdb.DuckDBPyConnection) -> SpreadInputs:
    """Read the published tables the spread frame needs (a read-only connection is enough).

    Raises:
        ValueError: If a table the totals need is not built
            (:func:`src.totals.total_features.load_total_inputs`).
        FeatureLeakageError: If an Elo-anchored input is not on the pre-game allowlist.
    """
    compact = elo_model.load_compact_frame(connection)
    return SpreadInputs(
        totals=total_features.load_total_inputs(connection),
        compact=compact[["game_pk", *COMPACT_EXTRA_COLUMNS]],
    )


def v2_feature_columns(inputs: SpreadInputs) -> tuple[str, ...]:
    """The adopted V2 home-win inputs, built as the model notebook's v2 mode builds them."""
    lineup_columns = feature_sets.lineup_feature_columns(inputs.totals.lineup_features)
    return feature_sets.build_feature_set(
        "v2",
        lineup_columns,
        include_team_strength=True,
        player_groups=V2_PLAYER_GROUPS,
        bullpen_groups=V2_BULLPEN_GROUPS,
    ).columns


def run_rate_differences(environment: pd.DataFrame) -> pd.DataFrame:
    """Home minus away runs scored and allowed per game (:data:`RUN_RATE_DIFF_COLUMNS`)."""
    return pd.DataFrame(
        {
            "game_pk": environment["game_pk"].to_numpy(),
            "runs_scored_pg_diff": (
                environment["home_runs_scored_pg"] - environment["away_runs_scored_pg"]
            ).to_numpy(),
            "runs_allowed_pg_diff": (
                environment["home_runs_allowed_pg"] - environment["away_runs_allowed_pg"]
            ).to_numpy(),
        }
    )


def prepare_spread_frame(
    inputs: SpreadInputs,
    exclude_months: Sequence[int] = EARLY_SEASON_MONTHS,
    settings: EnvironmentSettings = ENVIRONMENT_SETTINGS,
    first_season: int = feature_sets.MODEL_FIRST_SEASON,
) -> pd.DataFrame:
    """The modeled games: the V2 frame plus the built inputs and the margin, regulation games only.

    The rows are the model notebook's v2 frame (March-May dropped, time order kept, seasons from
    ``first_season``) without the games that were not regulation games; :data:`MARGIN_COLUMN` is
    the target.
    """
    totals = inputs.totals
    frame = feature_sets.prepare_model_frame(
        totals.game_features,
        totals.lineup_features,
        exclude_months=exclude_months,
        bullpen_features=totals.bullpen_availability,
        first_season=first_season,
    )
    index = frame.index
    environment = total_features.environment_features(totals.history, totals.weather, settings)
    # the umpire score is a platinum.game_features column; the rest of the environment is built
    built = environment[["game_pk", *BUILT_ENVIRONMENT_COLUMNS]]
    regulation = totals.history[["game_pk", REGULATION_COLUMN]]
    for table in (
        built.merge(run_rate_differences(environment), on="game_pk", validate="one_to_one"),
        inputs.compact,
        regulation,
    ):
        frame = frame.merge(table, on="game_pk", how="left", validate="many_to_one")
    frame.index = index
    frame[MARGIN_COLUMN] = (frame["home_score"] - frame["away_score"]).astype(int)
    keep = frame[REGULATION_COLUMN].fillna(False).astype(bool)
    return frame[keep].copy()


def spread_group_columns(v2_columns: Sequence[str]) -> dict[SpreadGroup, tuple[str, ...]]:
    """Each group's columns (see the module docstring)."""
    return {
        "v2": tuple(v2_columns),
        "run_rates": RUN_RATE_DIFF_COLUMNS,
        "environment": ENVIRONMENT_COLUMNS,
    }


def build_spread_feature_set(
    v2_columns: Sequence[str], groups: Sequence[SpreadGroup] = SPREAD_GROUPS
) -> feature_sets.FeatureSet:
    """The spread inputs of ``groups``, in group order (duplicates kept once)."""
    group_columns = spread_group_columns(v2_columns)
    columns = [column for group in groups for column in group_columns[group]]
    return feature_sets.FeatureSet(version="spread", columns=tuple(dict.fromkeys(columns)))


def exempt_columns(inputs: SpreadInputs) -> list[str]:
    """Inputs from lag-1 tables other than ``platinum.game_features``, or built here.

    The lineup block (with the starter extension, which lives in ``platinum.lineup_features``
    too), the bullpen-availability differences, and :data:`BUILT_COLUMNS`.
    """
    lineup = [column for column in inputs.totals.lineup_features.columns if column != "game_pk"]
    bullpen = [
        column
        for group in V2_BULLPEN_GROUPS
        for column in feature_sets.BULLPEN_GROUP_COLUMNS[group]
    ]
    return [*lineup, *bullpen, *sorted(BUILT_COLUMNS)]


def require_pre_game_spread_features(
    feature_set: feature_sets.FeatureSet,
    allowed_columns: frozenset[str],
    exempt: Sequence[str],
) -> None:
    """Fail unless every input is pre-game and none is a result or a market column.

    The allowlist check is :func:`src.features.feature_sets.require_pre_game_features`; on top
    of it, the game's own score, the margin and every market column are refused even if exempted.

    Raises:
        FeatureLeakageError: Naming the offending columns.
    """
    forbidden = [
        column
        for column in feature_set.columns
        if column in FORBIDDEN_COLUMNS or column.startswith(FORBIDDEN_PREFIXES)
    ]
    if forbidden:
        raise feature_sets.FeatureLeakageError(f"result or market columns as inputs: {forbidden}")
    feature_sets.require_pre_game_features(feature_set, allowed_columns, exempt)


def seasons_without_weather(frame: pd.DataFrame) -> list[int]:
    """Seasons of the frame in which no game has a temperature (no Retrosheet file yet)."""
    return total_features.seasons_without_weather(frame)
