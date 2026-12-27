"""Curated model feature sets and the model-frame preparation shared by the notebooks.

In plain words: chooses which facts about a game the model may look at, and refuses any not known
before first pitch.

``game_features`` carries every engineered column; the models use a curated subset.
Two sets are maintained:

``v1`` (``src/notebooks/BaseballModel.ipynb`` with ``FEATURE_SET_VERSION = "v1"``)
    Team rolling differences (minus the redundant or noisy ones), schedule/rest,
    bullpen usage, starter Statcast, the starter-vs-lineup matchup, Pythagenpat, starter
    Stuff+/Location+ and tunneling, and the full lineup Swing Decision+ block.
``v2`` (the same notebook with ``FEATURE_SET_VERSION = "v2"``, its default)
    ``v1`` without the starter-rest feature, the season/10-game Swing Decision+ columns
    and the starter tunneling scores, plus every numeric column of
    ``platinum.lineup_features``. Tunneling was dropped on 2026-09-27 after the
    pitch-level gate (``src.pitch_metrics.tunnel_gate``) found that tunnel geometry predicts no
    outcome beyond the pitch itself and plain sequencing.

Both are assembled from named groups so a group can be inspected or swapped on its own,
and parameterised by the swept windows so ``tune_windows`` scores the same set.
Every column is a pre-first-pitch feature (see ``warehouse.feature_columns``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, get_args

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict, field_validator

from src.features import umpire, weather
from src.features.data_pipeline import DEFAULT_FEATURE_WINDOWS, ROLLING_TEAM_METRICS
from src.pitch_metrics import swing_timing
from src.players import bullpen_availability, defense, platoon_splits, player_slots
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.warehouse.warehouse import EARLY_SEASON_MONTHS

FeatureSetVersion = Literal["v1", "v2", "total", "spread", "strikeout"]
"""``total`` is the totals model's level set (:mod:`src.totals.total_features`), ``spread`` the
spread model's set (:mod:`src.spreads.spread_features`), ``strikeout`` the starting-pitcher
strikeout model's set (:mod:`src.strikeouts.strikeout_features`)."""
WeatherGroup = Literal["indicators", "power", "favorite"]
UmpireGroup = Literal["categories", "flag", "border"]
BullpenGroup = Literal["rest", "roster", "available"]
PlatoonGroup = Literal[
    "advantage_count", "advantage_share", "share_by_side", "projection", "groups"
]
PlayerGroup = Literal[
    "batter_expected",
    "batter_discipline",
    "batter_contact",
    "batter_decision",
    "batter_matchup",
    "starter_rates",
    "starter_stuff",
    "starter_recent",
    "starter_contact",
]
"""Player-level groups of :mod:`src.players.player_slots`, opt-in through ``player_groups``."""

LINEUP_BASE_COLUMNS: Final[tuple[str, ...]] = (
    "home_lineup_woba",
    "away_lineup_woba",
    "home_lineup_xwoba",
    "away_lineup_xwoba",
    "home_lineup_woba_vs_sp",
    "away_lineup_woba_vs_sp",
    "home_lineup_top3_woba",
    "away_lineup_top3_woba",
    "home_lineup_bot3_woba",
    "away_lineup_bot3_woba",
    "home_n_thin",
    "away_n_thin",
    "home_SP_fip_std",
    "away_SP_fip_std",
    "home_SP_xfip_std",
    "away_SP_xfip_std",
    "home_SP_k_pct_std",
    "away_SP_k_pct_std",
    "home_SP_bb_pct_std",
    "away_SP_bb_pct_std",
    "home_SP_hr9_std",
    "away_SP_hr9_std",
    "home_SP_whip_std",
    "away_SP_whip_std",
    "home_SP_csw_pct_std",
    "away_SP_csw_pct_std",
    "home_SP_gb_pct_std",
    "away_SP_gb_pct_std",
    "home_SP_xwoba_allowed_eb",
    "away_SP_xwoba_allowed_eb",
    "home_SP_xwoba_allowed_vs_L",
    "away_SP_xwoba_allowed_vs_L",
    "home_SP_xwoba_allowed_vs_R",
    "away_SP_xwoba_allowed_vs_R",
    "home_SP_ip_std",
    "away_SP_ip_std",
    "home_SP_days_rest",
    "away_SP_days_rest",
    "lineup_woba_diff",
    "lineup_xwoba_diff",
    "lineup_top3_woba_diff",
    "lineup_bot3_woba_diff",
    "n_thin_diff",
    "SP_fip_std_diff",
    "SP_xfip_std_diff",
    "SP_k_pct_std_diff",
    "SP_bb_pct_std_diff",
    "SP_hr9_std_diff",
    "SP_whip_std_diff",
    "SP_csw_pct_std_diff",
    "SP_gb_pct_std_diff",
    "SP_xwoba_allowed_eb_diff",
    "SP_xwoba_allowed_vs_L_diff",
    "SP_xwoba_allowed_vs_R_diff",
    "SP_ip_std_diff",
    "SP_days_rest_diff",
    "bp_fip_diff",
    "bp_kbb_pct_diff",
    "bp_hr9_diff",
    "bp_whip_diff",
    "bp_fip_r30_diff",
    "net_matchup_woba",
)
"""The V2 baseline's lineup block: the 62 numeric columns ``platinum.lineup_features`` had when the
player-level registry was added. Pinned, so a new column cannot enter the baseline by appearing in
the table. Player-level columns enter only through :data:`PLAYER_GROUP_COLUMNS`."""

LABEL_COLUMN: Final[str] = "is_win_home"
MODEL_FIRST_SEASON: Final[int] = PITCHES_FIRST_SEASON
"""First season the models train and score on by default. The 2000-2015 rows (box scores, lineups,
play-by-play) are in the warehouse but have no pitch, weather or umpire features, so a model frame
starts here unless a run lowers it on purpose. Kept here, not in ``statcast/coverage.py``, because
every table built from that file would read as stale."""
SEASON_COLUMN: Final[str] = "season_x"
GAME_ID_COLUMN: Final[str] = "gamePk"
MODELED_BULLPEN_WINDOW: Final[int] = 4
"""The model uses a single bullpen-usage window (``bullpen_ip_4g_diff``; 5 games before
2026-10-18)."""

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
"""Cross-season team strength (:mod:`src.features.team_strength`): Marcel prior, its in-season blend,
Elo and the Elo starter adjustment. Opt-in via ``include_team_strength``."""

PLAYER_GROUP_COLUMNS: Final[dict[PlayerGroup, tuple[str, ...]]] = {
    **{
        group: player_slots.slot_columns((group,))
        for group in ("batter_expected", "batter_discipline", "batter_contact", "batter_decision", "batter_matchup")
    },
    **{
        group: player_slots.starter_columns((group,))
        for group in ("starter_rates", "starter_stuff", "starter_recent", "starter_contact")
    },
}  # fmt: skip
"""Player-level columns from :mod:`src.players.player_slots`: each batting-slot group (nine slots, both
sides) and each starter-extension group (home, away and difference). Opt-in via ``player_groups``;
no default set uses them until an experiment adopts them."""

WEATHER_GROUP_COLUMNS: Final[dict[WeatherGroup, tuple[str, ...]]] = {
    "indicators": weather.INDICATOR_COLUMNS,
    "power": (weather.POWER_GAP_COLUMN, *weather.POWER_INTERACTION_COLUMNS),
    "favorite": weather.FAVORITE_INTERACTION_COLUMNS,
}
"""Game-time weather (:mod:`src.features.weather`): the temperature and wind category indicators,
the matchup power gap with its interactions, and the Elo-log-odds interactions. Opt-in via
``weather_groups``; no default set uses them until an experiment adopts them."""

UMPIRE_GROUP_COLUMNS: Final[dict[UmpireGroup, tuple[str, ...]]] = {
    "categories": umpire.CATEGORY_COLUMNS,
    "flag": (umpire.FLAG_COLUMN,),
    "border": (umpire.SCORE_COLUMN, umpire.EDGE_GAP_COLUMN, umpire.INTERACTION_COLUMN),
}
"""Plate-umpire tendency (:mod:`src.features.umpire`): the five category indicators, the single
pitcher-friendly flag, and the umpire score with the starters' border-share gap and their
interaction. Opt-in via
``umpire_groups``; no default set uses them until an experiment adopts them."""

BULLPEN_GROUP_COLUMNS: Final[dict[BullpenGroup, tuple[str, ...]]] = {
    "rest": bullpen_availability.difference_columns(bullpen_availability.REST_COLUMNS),
    "roster": bullpen_availability.difference_columns(bullpen_availability.ROSTER_COLUMNS),
    "available": bullpen_availability.difference_columns(bullpen_availability.AVAILABLE_COLUMNS),
}
"""Bullpen availability (:mod:`src.players.bullpen_availability`), home minus away: how rested the
relievers on hand are and how much they have just thrown, the quality of everyone on hand, and
the quality of those who are rested with its gap to everyone's. The columns live in
``gold.bullpen_availability``, not in ``platinum.game_features``; only the ``bullpen_*``
experiment suites and the opt-in ``bullpen_groups`` read them. The 2026-10-13 experiments did
not adopt them; the model notebook's v2 mode uses them by the user's choice."""

SWING_GROUP_COLUMNS: Final[dict[swing_timing.SwingGroup, tuple[str, ...]]] = {
    group: swing_timing.group_columns(group) for group in get_args(swing_timing.SwingGroup)
}
"""Swing timing and contact (:mod:`src.pitch_metrics.swing_timing`): lineup whiff rates by fastball velocity
band, zone and two-strike contact with pull and opposite-field shares, each lineup's expected
whiff rate against the opposing starter's mix, a few per-slot hitter columns, and bat tracking
(2023 on). The columns live in ``gold.lineup_swing_matchup``; only the ``swing_*`` experiment
suites read them, and no default set uses them until an experiment adopts them."""

PLATOON_GROUP_COLUMNS: Final[dict[PlatoonGroup, tuple[str, ...]]] = {
    "advantage_count": ("pl_adv_hitters_diff",),
    "advantage_share": ("pl_adv_share_diff",),
    "share_by_side": platoon_splits.SHARE_BY_SIDE_COLUMNS,
    "projection": platoon_splits.difference_columns(platoon_splits.PROJECTION_COLUMNS),
    "groups": platoon_splits.difference_columns(platoon_splits.GROUP_COLUMNS),
}
"""Same- and opposite-hand splits (:mod:`src.players.platoon_splits`), home minus away: hitters with
the platoon advantage against the opposing starter, the lineup's and the starter's shrunk splits
crossed with tonight's nine, and the neutral / platoon / reverse groups of the hitters and the
starter. The columns live in ``gold.platoon_game``; only the ``platoon_*`` experiment suites read
them, and no default set uses them until an experiment adopts them."""

DEFENSE_GROUP_COLUMNS: Final[dict[defense.DefenseGroup, tuple[str, ...]]] = dict(
    defense.GROUP_COLUMNS.items()
)
"""Catcher framing and team defence (:mod:`src.players.defense`), home minus away: the starting
catcher's extra strikes per game, tonight's fielders' outs above expected per game, and the
team's own outs above expected per game. The columns live in ``gold.defense_game``; only the
``defense_*`` experiment suites read them, and no default set uses them until an experiment
adopts them."""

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

    The lineup block is lag-1 by construction (see ``src.players.lineup_pipeline``) and lives in its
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


class LineupColumnsError(ValueError):
    """Raised when ``platinum.lineup_features`` no longer matches the pinned baseline."""


def lineup_feature_columns(lineup_features: pd.DataFrame) -> list[str]:
    """The V2 baseline's lineup columns: :data:`LINEUP_BASE_COLUMNS`, checked against the table.

    Only numeric columns are checked. The model reads numeric columns only, so a string or boolean
    column in the table cannot reach the baseline whatever its name, and is not checked here.

    Raises:
        LineupColumnsError: If a pinned numeric column is missing, or the table has a numeric column
            that is neither pinned nor a player-registry column (an unreviewed new feature).
    """
    numeric = {str(column) for column in lineup_features.select_dtypes(include="number").columns}
    numeric.discard("game_pk")
    missing = [column for column in LINEUP_BASE_COLUMNS if column not in numeric]
    if missing:
        raise LineupColumnsError(f"lineup_features lacks pinned baseline columns: {missing}")
    unreviewed = sorted(numeric - set(LINEUP_BASE_COLUMNS) - player_slots.registry_columns())
    if unreviewed:
        raise LineupColumnsError(
            f"lineup_features has numeric columns outside the baseline and the player registry: "
            f"{unreviewed}. Pin them in LINEUP_BASE_COLUMNS or register them in src/players/player_slots.py."
        )
    return list(LINEUP_BASE_COLUMNS)


def build_feature_set(
    version: FeatureSetVersion,
    lineup_columns: Sequence[str] = (),
    bullpen_window: int = MODELED_BULLPEN_WINDOW,
    rest_windows: Sequence[int] = DEFAULT_FEATURE_WINDOWS.rest_windows,
    include_team_strength: bool = False,
    weather_groups: Sequence[WeatherGroup] = (),
    umpire_groups: Sequence[UmpireGroup] = (),
    player_groups: Sequence[PlayerGroup] = (),
    bullpen_groups: Sequence[BullpenGroup] = (),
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
        player_groups: Append these :data:`PLAYER_GROUP_COLUMNS` groups (``v2`` only).
        bullpen_groups: Append these :data:`BULLPEN_GROUP_COLUMNS` groups. The frame needs
            ``bullpen_features`` in :func:`prepare_model_frame`.

    Raises:
        ValueError: If ``version`` is a set built elsewhere, or ``lineup_columns`` or
            ``player_groups`` is given for ``v1``.
    """
    if version == "total":
        raise ValueError(
            "the totals set is built by src.totals.total_features.build_total_feature_set"
        )
    if version == "spread":
        raise ValueError(
            "the spread set is built by src.spreads.spread_features.build_spread_feature_set"
        )
    if version == "strikeout":
        raise ValueError(
            "the strikeout set is built by "
            "src.strikeouts.strikeout_features.build_strikeout_feature_set"
        )
    if version == "v1" and lineup_columns:
        raise ValueError("lineup_columns only apply to the v2 feature set")
    if version == "v1" and player_groups:
        raise ValueError("player_groups only apply to the v2 feature set")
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
        *(column for group in player_groups for column in PLAYER_GROUP_COLUMNS[group]),
        *(TEAM_STRENGTH_COLUMNS if include_team_strength else ()),
        *(column for group in weather_groups for column in WEATHER_GROUP_COLUMNS[group]),
        *(column for group in umpire_groups for column in UMPIRE_GROUP_COLUMNS[group]),
        *(column for group in bullpen_groups for column in BULLPEN_GROUP_COLUMNS[group]),
    ]
    return FeatureSet(version=version, columns=tuple(columns))


def prepare_model_frame(
    game_features: pd.DataFrame,
    lineup_features: pd.DataFrame | None = None,
    exclude_months: Sequence[int] = EARLY_SEASON_MONTHS,
    bullpen_features: pd.DataFrame | None = None,
    first_season: int = MODEL_FIRST_SEASON,
) -> pd.DataFrame:
    """The modeled games with the label attached.

    Drops games before ``first_season`` (default :data:`~src.statcast.coverage.MODEL_FIRST_SEASON`:
    the 2000-2015 rows have no pitch, weather or umpire features), drops ``exclude_months``
    (default March-May, whose rolling features rest on too few games) and adds
    :data:`LABEL_COLUMN`. With ``lineup_features`` the lineup block is
    joined by ``game_pk`` (skipped when it is already present). Ties are kept, as the notebooks
    always have; ``platinum.training_set`` excludes them. With ``bullpen_features``
    (:func:`src.players.bullpen_availability.load_game_features`) its model columns are joined by
    ``game_pk``; a game without a row gets missing values.
    """
    model_frame = game_features.copy()
    model_frame["game_date"] = pd.to_datetime(model_frame["game_date"])
    if lineup_features is not None and "net_matchup_woba" not in model_frame.columns:
        model_frame = model_frame.merge(lineup_features, on="game_pk", how="left")
    if bullpen_features is not None:
        bullpen_columns = ["game_pk", *bullpen_availability.MODEL_COLUMNS]
        model_frame = model_frame.merge(
            bullpen_features[bullpen_columns], on="game_pk", how="left", validate="many_to_one"
        )
    kept = ~model_frame["game_date"].dt.month.isin(list(exclude_months)) & (
        model_frame["game_date"].dt.year >= first_season
    )
    model_frame = model_frame[kept].copy()
    model_frame[LABEL_COLUMN] = (model_frame["home_score"] > model_frame["away_score"]).astype(int)
    return model_frame
