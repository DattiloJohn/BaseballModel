"""Curated model feature sets and the model-frame preparation shared by the notebooks.

``game_features`` carries every engineered column; the models use a curated subset.
Two sets are maintained:

``v1`` (``src/notebooks/BaseballModel.ipynb``)
    Team rolling differences (minus the redundant or noisy ones), schedule/rest,
    bullpen usage, starter Statcast, the starter-vs-lineup matchup, Pythagenpat, starter
    Stuff+/Location+ and tunneling, and the full lineup Swing Decision+ block.
``v2`` (``src/notebooks/BaseballModelV2.ipynb``)
    ``v1`` without the starter-rest feature, the season/10-game Swing Decision+ columns
    and the starter tunneling scores, plus every numeric column of
    ``platinum.lineup_features``. Tunneling was dropped on 2026-09-27 after the
    pitch-level gate (``src.tunnel_gate``) found that tunnel geometry predicts no
    outcome beyond the pitch itself and plain sequencing.

Both are assembled from named groups so a group can be inspected or swapped on its own,
and parameterised by the swept windows so ``tune_windows`` scores the same set.
Every column is a pre-first-pitch feature (see ``warehouse.feature_columns``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator

from src import umpire, weather
from src.data_pipeline import DEFAULT_FEATURE_WINDOWS, ROLLING_TEAM_METRICS
from src.warehouse import EARLY_SEASON_MONTHS

FeatureSetVersion = Literal["v1", "v2"]
WeatherGroup = Literal["indicators", "power", "favorite"]
UmpireGroup = Literal["categories", "flag", "border"]

LABEL_COLUMN: Final[str] = "is_win_home"
SEASON_COLUMN: Final[str] = "season_x"
GAME_ID_COLUMN: Final[str] = "gamePk"
MODELED_BULLPEN_WINDOW: Final[int] = 5
"""The model uses a single bullpen-usage window (``bullpen_ip_5g_diff``)."""

DROPPED_TEAM_ROLLING_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "teamKPct_rolling_avg_diff",
        "teamInPlayRate_rolling_avg_diff",
        "teamSP_StrPct_rolling_avg_diff",
        "teamAVG_rolling_avg_diff",
        "teamPitchingBBPct_rolling_avg_diff",
        "teamSLG_rolling_avg_diff",
        "teamHRRate_rolling_avg_diff",
        "teamSP_BBPct_rolling_avg_diff",
        "teamRunsPerAB_rolling_avg_diff",
        "teamBattingR_rolling_avg_diff",
        "teamPopupRate_rolling_avg_diff",
        "teamLDRate_rolling_avg_diff",
        "teamBABIP_rolling_avg_diff",
        "teamAvgLA_rolling_avg_diff",
        "teamFBRate_rolling_avg_diff",
        "teamSP_FIP_rolling_avg_diff",
        "teamAvgDistance_rolling_avg_diff",
        "teamAvgDist_rolling_avg_diff",
        "teamSP_PPI_rolling_avg_diff",
        # an input to the starter-vs-lineup matchup features, not a standalone signal
        "teamLHBfrac_rolling_avg_diff",
    }
)
"""Team rolling differences excluded as redundant with kept columns or as noise."""

STARTER_REST_COLUMN: Final[str] = "sp_rest_days_diff"

STARTER_STATCAST_COLUMNS: Final[tuple[str, ...]] = (
    "teamSP_sc_whiff_rate_diff",
    "teamSP_sc_csw_rate_diff",
    "teamSP_sc_hard_hit_diff",
    "teamSP_sc_barrel_diff",
    "teamSP_sc_eff_speed_fb_diff",
    "teamSP_sc_induced_move_fb_diff",
    "teamSP_sc_xera_diff",
)
"""Rolling 45-start starter stuff quality (differences)."""

MATCHUP_COLUMNS: Final[tuple[str, ...]] = ("sp_matchup_xwOBA_diff",)
"""Each starter's projected xwOBA allowed against tonight's lineup handedness."""

COMPOSITE_COLUMNS: Final[tuple[str, ...]] = ("pyth_winpct_diff",)
"""Pythagenpat expected win% from rolling runs (removes won-lost luck)."""

STARTER_PLUS_COLUMNS: Final[tuple[str, ...]] = (
    "home_SP_stuff_plus_5",
    "away_SP_stuff_plus_5",
    "home_SP_stuff_plus_10",
    "away_SP_stuff_plus_10",
    "home_SP_location_plus_5",
    "away_SP_location_plus_5",
    "home_SP_location_plus_10",
    "away_SP_location_plus_10",
)
"""Starter Stuff+/Location+ over the last 5 and 10 starts (home and away values)."""

STARTER_TUNNEL_COLUMNS: Final[tuple[str, ...]] = (
    "home_SP_overall_tunnel_score_5",
    "away_SP_overall_tunnel_score_5",
    "home_SP_overall_tunnel_score_10",
    "away_SP_overall_tunnel_score_10",
    "home_SP_overall_tunnel_score_season",
    "away_SP_overall_tunnel_score_season",
    "home_SP_weighted_tunnel_score_season",
    "away_SP_weighted_tunnel_score_season",
)
"""Starter pitch tunneling (0-100, 50 = league average)."""

LINEUP_SWING_DECISION_SHORT_COLUMNS: Final[tuple[str, ...]] = (
    "home_lineup_decision_quality_plus_season",
    "away_lineup_decision_quality_plus_season",
    "home_lineup_decision_quality_plus_10",
    "away_lineup_decision_quality_plus_10",
    "home_lineup_chase_decision_plus_season",
    "away_lineup_chase_decision_plus_season",
    "home_lineup_two_strike_decision_plus_season",
    "away_lineup_two_strike_decision_plus_season",
    "home_lineup_take_quality_plus_season",
    "away_lineup_take_quality_plus_season",
)
"""Lineup Swing Decision+ over the season and 10 games (``v1`` only)."""

TEAM_STRENGTH_COLUMNS: Final[tuple[str, ...]] = (
    "prior_rd_pg_diff",
    "strength_rd_pg_diff",
    "elo_pre_diff",
    "sp_adj_diff",
    "elo_prob_home",
)
"""Cross-season team strength (:mod:`src.team_strength`): Marcel prior, its in-season blend,
Elo and the Elo starter adjustment. Opt-in via ``include_team_strength``."""

WEATHER_GROUP_COLUMNS: Final[dict[WeatherGroup, tuple[str, ...]]] = {
    "indicators": weather.INDICATOR_COLUMNS,
    "power": (weather.POWER_GAP_COLUMN, *weather.POWER_INTERACTION_COLUMNS),
    "favorite": weather.FAVORITE_INTERACTION_COLUMNS,
}
"""Game-time weather (:mod:`src.weather`): the temperature and wind category indicators,
the matchup power gap with its interactions, and the Elo-log-odds interactions. Opt-in via
``weather_groups``; no default set uses them until an experiment adopts them."""

UMPIRE_GROUP_COLUMNS: Final[dict[UmpireGroup, tuple[str, ...]]] = {
    "categories": umpire.CATEGORY_COLUMNS,
    "flag": (umpire.FLAG_COLUMN,),
    "border": (umpire.SCORE_COLUMN, umpire.EDGE_GAP_COLUMN, umpire.INTERACTION_COLUMN),
}
"""Plate-umpire tendency (:mod:`src.umpire`): the five category indicators, the single
pitcher-friendly flag, and the umpire score with the starters' border-share gap and their
interaction. Opt-in via
``umpire_groups``; no default set uses them until an experiment adopts them."""

LINEUP_SWING_DECISION_LONG_COLUMNS: Final[tuple[str, ...]] = (
    "home_lineup_decision_quality_plus_45",
    "away_lineup_decision_quality_plus_45",
    "home_lineup_chase_decision_plus_45",
    "away_lineup_chase_decision_plus_45",
    "home_lineup_two_strike_decision_plus_45",
    "away_lineup_two_strike_decision_plus_45",
    "home_lineup_take_quality_plus_45",
    "away_lineup_take_quality_plus_45",
)
"""Lineup Swing Decision+ over 45 games (both sets)."""


class FeatureSet(BaseModel):
    """An ordered, duplicate-free list of model feature columns."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    version: FeatureSetVersion
    columns: tuple[str, ...]

    @field_validator("columns")
    @classmethod
    def _columns_are_unique_and_present(cls, columns: tuple[str, ...]) -> tuple[str, ...]:
        if not columns:
            raise ValueError("a feature set needs at least one column")
        duplicates = sorted({column for column in columns if columns.count(column) > 1})
        if duplicates:
            raise ValueError(f"duplicate feature columns: {duplicates}")
        return columns

    def missing_from(self, frame_columns: Sequence[str]) -> list[str]:
        """Columns of this set that ``frame_columns`` does not provide."""
        available = set(frame_columns)
        return [column for column in self.columns if column not in available]


class FeatureLeakageError(ValueError):
    """Raised when a feature set uses a column that is not known to be pre-first-pitch."""


def load_allowed_feature_columns(connection: duckdb.DuckDBPyConnection) -> frozenset[str]:
    """The pre-first-pitch allowlist published by ``warehouse`` in ``meta.feature_columns``."""
    rows = connection.execute("SELECT column_name FROM meta.feature_columns").fetchall()
    return frozenset(str(row[0]) for row in rows)


def require_pre_game_features(
    feature_set: FeatureSet, allowed_columns: frozenset[str], lineup_columns: Sequence[str] = ()
) -> None:
    """Fail unless every column is in the allowlist or comes from ``platinum.lineup_features``.

    The lineup block is lag-1 by construction (see ``src.lineup_pipeline``) and lives in its
    own table, so it is not part of the ``game_features`` allowlist.

    Raises:
        FeatureLeakageError: Listing the columns that are neither.
    """
    permitted = allowed_columns | set(lineup_columns)
    unknown = [column for column in feature_set.columns if column not in permitted]
    if unknown:
        raise FeatureLeakageError(
            f"{feature_set.version} uses columns outside the pre-game allowlist: {unknown}"
        )


def team_rolling_columns() -> list[str]:
    """Kept team rolling-average differences, in pipeline order."""
    candidates = [f"{metric}_rolling_avg_diff" for metric in ROLLING_TEAM_METRICS]
    return [column for column in candidates if column not in DROPPED_TEAM_ROLLING_COLUMNS]


def rest_columns(rest_windows: Sequence[int], include_starter_rest: bool) -> list[str]:
    """Schedule, rest and fatigue differences for the given game-density windows."""
    columns = [
        "rest_days_diff",
        *(f"games_last_{window}d_diff" for window in rest_windows),
        "consecutive_games_streak_diff",
        "day_after_night_diff",
    ]
    if include_starter_rest:
        columns.append(STARTER_REST_COLUMN)
    return columns


def lineup_feature_columns(lineup_features: pd.DataFrame) -> list[str]:
    """Numeric ``platinum.lineup_features`` columns (drops the key and the hand strings)."""
    numeric_columns = lineup_features.select_dtypes(include="number").columns
    return [str(column) for column in numeric_columns if column != "game_pk"]


def build_feature_set(
    version: FeatureSetVersion,
    lineup_columns: Sequence[str] = (),
    bullpen_window: int = MODELED_BULLPEN_WINDOW,
    rest_windows: Sequence[int] = DEFAULT_FEATURE_WINDOWS.rest_windows,
    include_team_strength: bool = False,
    weather_groups: Sequence[WeatherGroup] = (),
    umpire_groups: Sequence[UmpireGroup] = (),
) -> FeatureSet:
    """Assemble a feature set.

    Args:
        version: ``v1`` or ``v2`` (see the module docstring).
        lineup_columns: ``v2`` only — from :func:`lineup_feature_columns`.
        bullpen_window: Bullpen-usage window whose difference is used.
        rest_windows: Game-density windows whose differences are used.
        include_team_strength: Append :data:`TEAM_STRENGTH_COLUMNS`.
        weather_groups: Append these :data:`WEATHER_GROUP_COLUMNS` groups.
        umpire_groups: Append these :data:`UMPIRE_GROUP_COLUMNS` groups.

    Raises:
        ValueError: If ``lineup_columns`` is given for ``v1``.
    """
    if version == "v1" and lineup_columns:
        raise ValueError("lineup_columns only apply to the v2 feature set")
    is_v1 = version == "v1"
    columns = [
        *team_rolling_columns(),
        *rest_columns(rest_windows, include_starter_rest=is_v1),
        f"bullpen_ip_{bullpen_window}g_diff",
        *STARTER_STATCAST_COLUMNS,
        *MATCHUP_COLUMNS,
        *COMPOSITE_COLUMNS,
        *STARTER_PLUS_COLUMNS,
        *(STARTER_TUNNEL_COLUMNS if is_v1 else ()),
        *(LINEUP_SWING_DECISION_SHORT_COLUMNS if is_v1 else ()),
        *LINEUP_SWING_DECISION_LONG_COLUMNS,
        *lineup_columns,
        *(TEAM_STRENGTH_COLUMNS if include_team_strength else ()),
        *(column for group in weather_groups for column in WEATHER_GROUP_COLUMNS[group]),
        *(column for group in umpire_groups for column in UMPIRE_GROUP_COLUMNS[group]),
    ]
    return FeatureSet(version=version, columns=tuple(columns))


def prepare_model_frame(
    game_features: pd.DataFrame,
    lineup_features: pd.DataFrame | None = None,
    exclude_months: Sequence[int] = EARLY_SEASON_MONTHS,
) -> pd.DataFrame:
    """The modeled games with the label attached.

    Drops ``exclude_months`` (default March-May, whose rolling features rest on too few
    games) and adds :data:`LABEL_COLUMN`. With ``lineup_features`` the lineup block is
    joined by ``game_pk`` (skipped when it is already present). Ties are kept, as the notebooks
    always have; ``platinum.training_set`` excludes them.
    """
    model_frame = game_features.copy()
    model_frame["game_date"] = pd.to_datetime(model_frame["game_date"])
    if lineup_features is not None and "net_matchup_woba" not in model_frame.columns:
        model_frame = model_frame.merge(lineup_features, on="game_pk", how="left")
    model_frame = model_frame[~model_frame["game_date"].dt.month.isin(list(exclude_months))].copy()
    model_frame[LABEL_COLUMN] = (model_frame["home_score"] > model_frame["away_score"]).astype(int)
    return model_frame
