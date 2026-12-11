"""Team- and game-level feature engineering for the home-win-probability model.

The pipeline turns one row per game (``bronze.mlb_boxscore``) into one row per game of
model features, in three stages:

1. **Team games** — each game is split into a home and an away team row and joined to
   the per-game Statcast aggregates (:mod:`src.statcast.statcast_aggregates`).
2. **Rolling team form** — every raw team statistic is averaged over the team's
   previous games (lag = 1, reset each season) and turned into sabermetric rates.
3. **Game blocks** — rolling rates, rest and schedule density, Pythagorean record,
   bullpen usage, starting-pitcher blocks and the cross-season team-strength priors
   (:mod:`src.features.team_strength`) are joined back onto the game row as
   ``home_*`` / ``away_*`` pairs plus ``*_diff`` = home − away. Game-time weather
   categories and their interactions (:mod:`src.features.weather`) and the plate umpire's
   tendency with the starters' border shares (:mod:`src.features.umpire`) come last.

Every feature describes information available before first pitch. Every merge that
adds columns is guarded against key fan-out, so a duplicated key fails loudly instead
of silently inflating the dataset.

``build_game_features()`` returns a :class:`FeatureArtifacts`. For notebooks, the module
also exposes ``game_features``, ``raw_games`` and ``team_games`` as lazily built
attributes (``from src.features.data_pipeline import game_features``).
"""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Final, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.functions import (
    INNINGS_PITCHED_COLUMNS,
    add_lagged_rolling_means,
    batter_strikeout_rate,
    batter_walk_rate,
    batting_average,
    batting_average_on_balls_in_play,
    fielding_independent_pitching,
    home_run_rate,
    ip_to_decimal,
    isolated_power,
    on_base_percentage,
    on_base_plus_slugging,
    per_nine_innings,
    pitcher_strikeout_rate,
    pitcher_walk_rate,
    pitches_per_inning,
    pitches_per_plate_appearance,
    rounded_ratio,
    runs_per_at_bat,
    safe_ratio,
    slugging_percentage,
    strikeout_to_walk_ratio,
    walks_plus_hits_per_inning,
)
from src.features import umpire, weather
from src.retrosheet.config import FIRST_SEASON as RETROSHEET_FIRST_SEASON
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.statcast.statcast_aggregates import (
    BATTING_DISCIPLINE_SPLIT_COMPONENTS,
    BATTING_OFFENSE_SPLIT_COMPONENTS,
    TEAM_GAME_SPLIT_COMPONENTS,
    build_starter_platoon,
    build_starter_statcast,
    build_team_batting_statcast,
    load_optional_gold_table,
    load_or_build_gold_table,
    load_starter_hands,
)
from src.warehouse.finished_later import load_finished_later

logger = get_logger(__name__)

DateLikeSeries: TypeAlias = "pd.Series[str] | pd.Series[pd.Timestamp]"
"""Game dates as loaded (ISO strings) or already parsed (timestamps)."""


# ---------------------------------------------------------------------------
# Configuration and results
# ---------------------------------------------------------------------------
class FeatureWindowSettings(BaseModel):
    """Window lengths for the rolling features (tuned with ``src.modeling.tune_windows``)."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    team_window: int = 20
    """Team rolling-average window, in games."""
    starter_window: int = 5
    """Starting-pitcher Statcast and platoon windows, in starts."""
    bullpen_windows: tuple[int, ...] = (4,)
    """Bullpen innings-usage windows, in games."""
    rest_windows: tuple[int, ...] = (21,)
    """Schedule-density windows, in days.

    The four defaults above are the TuneWindows sweep's picks (2026-10-18, user's choice; the
    sweep scored every season and flagged all but the team window as within noise). Before
    they were 45 games, 45 starts, (3, 5, 7) games and (1, 7, 10, 14) days."""
    pythagorean_window: int = 45
    """Runs scored/allowed window for Pythagenpat, in games (not part of the window sweep)."""


DEFAULT_FEATURE_WINDOWS: Final[FeatureWindowSettings] = FeatureWindowSettings()


class FeatureArtifacts(BaseModel):
    """The frames produced by :func:`build_game_features`."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    game_features: pd.DataFrame
    """One row per game: identifiers, box-score columns and every engineered feature."""
    raw_games: pd.DataFrame
    """One row per game as loaded from ``bronze.mlb_boxscore`` (innings converted)."""
    team_games: pd.DataFrame
    """One row per team-game before rolling, joined to the Statcast aggregates."""


class MergeFanOutError(RuntimeError):
    """Raised when a merge changes the row count because a join key is duplicated."""


# ---------------------------------------------------------------------------
# Column contracts
# ---------------------------------------------------------------------------
RAW_TEAM_GAME_COLUMNS: Final[list[str]] = [
    # Box-score batting
    "teamBattingH",
    "teamBatting2B",
    "teamBatting3B",
    "teamBattingHR",
    "teamBattingBB",
    "teamBattingAB",
    "teamBattingK",
    "teamBattingR",
    # Box-score pitching
    "teamPitchingH",
    "teamPitchingBB",
    "teamPitchingK",
    "teamPitchingHR",
    "teamPitchingIP",
    # Box-score starting pitcher
    "teamSP_IP",
    "teamSP_H",
    "teamSP_R",
    "teamSP_ER",
    "teamSP_BB",
    "teamSP_K",
    "teamSP_HR",
    "teamSP_PC",
    "teamSP_STR",
    # Statcast batted-ball sums (gold.team_game_statcast)
    "exit_velocity_sum",
    "exit_velocity_nonnull_count",
    "launch_angle_sum",
    "launch_angle_nonnull_count",
    "hit_distance_sc_sum",
    "hit_distance_sc_nonnull_count",
    "bat_speed_sum",
    "bat_speed_nonnull_count",
    "swing_length_sum",
    "swing_length_nonnull_count",
    "hc_x_sum",
    "hc_x_nonnull_count",
    "hc_y_sum",
    "hc_y_nonnull_count",
    "plate_x_sum",
    "plate_x_nonnull_count",
    "plate_z_sum",
    "plate_z_nonnull_count",
    "release_speed_sum",
    "release_speed_nonnull_count",
    "is_hard_hit_sum",
    "is_barrel_sum",
    "is_hr_sum",
    "is_in_play_sum",
    "is_ground_ball_sum",
    "is_line_drive_sum",
    "is_fly_ball_sum",
    "is_popup_sum",
    "batted_events_count",
    "pitch_count",
    "swing_count",
    "whiff_count",
    "csw_count",
    "sweet_spot_count",
    # Team-offense wOBA/xwOBA/xSLG/xBA components (gold.team_batting_statcast)
    "bat_woba_num",
    "bat_woba_den",
    "bat_xwoba_num",
    "bat_xwobacon_sum",
    "bat_xslg_sum",
    "bat_xba_sum",
    "bat_bip",
    "bat_bbe_n",
    "bat_pull_air_n",
    "bat_lhb_pa",
    "bat_rhb_pa",
    # Plate discipline, batter side and pitcher side
    "bat_pitches",
    "bat_pitches_in_zone",
    "bat_pitches_out_zone",
    "bat_z_swings",
    "bat_o_swings",
    "bat_swings",
    "bat_whiffs",
    "pit_pitches",
    "pit_pitches_in_zone",
    "pit_pitches_out_zone",
    "pit_z_swings",
    "pit_o_swings",
    "pit_swings",
    "pit_whiffs",
    # Contact quality allowed
    "pit_ev_sum",
    "pit_bip",
    "pit_hard_sum",
    "pit_barrel_sum",
] + [
    # Opposing-pitcher-hand splits of the Statcast batting components
    f"{component}_{suffix}"
    for component in (
        *BATTING_OFFENSE_SPLIT_COMPONENTS,
        *BATTING_DISCIPLINE_SPLIT_COMPONENTS,
        *TEAM_GAME_SPLIT_COMPONENTS,
    )
    for suffix in ("vsL", "vsR")
]
"""Raw per-team-game columns that receive lagged rolling averages."""

PLATOON_SPLIT_METRICS: Final[list[str]] = [
    "teamwOBA",
    "teamxwOBA",
    "teamxwOBACON",
    "teamxwOBAminuswOBA",
    "teamxSLG",
    "teamxBA",
    "teamBatZonePct",
    "teamBatZSwingPct",
    "teamBatChasePct",
    "teamBatSwingPct",
    "teamBatWhiffPct",
    "teamPullAirRate",
    "teamBattingSweetSpotRate",
    "teamBattingCSWRate",
    "teamAvgEV",
    "teamHardHit",
    "teamBarrel",
    "teamGBRate",
]
"""Batting rates split by opposing-pitcher hand and matched to the opposing starter."""

ROLLING_TEAM_METRICS: Final[list[str]] = [
    # Batting
    "teamBattingR",
    "teamOBP",
    "teamSLG",
    "teamAVG",
    "teamOPS",
    "teamBABIP",
    "teamISO",
    "teamKPct",
    "teamBBPct",
    "teamHRRate",
    "teamRunsPerAB",
    # Expected offense (Statcast)
    "teamwOBA",
    "teamxwOBA",
    "teamxwOBACON",
    "teamxwOBAminuswOBA",
    "teamxSLG",
    "teamxBA",
    # Plate discipline, batter side
    "teamBatZonePct",
    "teamBatZSwingPct",
    "teamBatChasePct",
    "teamBatSwingPct",
    "teamBatWhiffPct",
    # Plate discipline, pitcher side
    "teamPitZonePct",
    "teamPitZSwingPct",
    "teamPitChasePct",
    "teamPitSwingPct",
    "teamPitWhiffPct",
    # Contact allowed
    "teamPitchAvgEV",
    "teamPitchHardHit",
    "teamPitchBarrel",
    # Lineup handedness (feeds the starter-vs-lineup matchup)
    "teamLHBfrac",
    "teamPullAirRate",
    "teamBattingSweetSpotRate",
    "teamBattingCSWRate",
    "teamBattingPitchesPerPA",
    # Pitching (team xFIP is not built: it needs fly balls *allowed*, which the aggregate lacks)
    "teamPitchingWHIP",
    "teamPitchingFIP",
    "teamPitchingKPct",
    "teamPitchingBBPct",
    "teamPitchingKBB",
    "teamPitchingHRPer9",
    "teamPitchingHitsPerNine",
    # Statcast batted balls
    "teamAvgEV",
    "teamAvgLA",
    "teamAvgDist",
    "teamHardHit",
    "teamBarrel",
    "teamGBRate",
    "teamLDRate",
    "teamFBRate",
    "teamPopupRate",
    "teamInPlayRate",
    # Starting pitcher
    "teamSP_WHIP",
    "teamSP_FIP",
    "teamSP_KPct",
    "teamSP_BBPct",
    "teamSP_StrPct",
    "teamSP_PPI",
]
"""Derived rolling metrics pivoted to home/away/diff columns on each game."""

SP_PLUS_METRICS: Final[list[str]] = [
    "rolling_stuff_plus_3",
    "rolling_stuff_plus_5",
    "rolling_stuff_plus_10",
    "rolling_stuff_plus_season",
    "rolling_stuff_plus_career",
    "rolling_location_plus_3",
    "rolling_location_plus_5",
    "rolling_location_plus_10",
    "rolling_location_plus_season",
    "rolling_location_plus_career",
]
"""Starter Stuff+/Location+ columns taken from ``gold.pitcher_rolling_plus_metrics``."""

SP_TUNNEL_METRICS: Final[list[str]] = [
    "rolling_overall_tunnel_score_5",
    "rolling_overall_tunnel_score_10",
    "rolling_overall_tunnel_score_season",
    "rolling_weighted_tunnel_score_season",
    "rolling_fb_slider_tunnel_season",
    "rolling_fb_change_tunnel_season",
    "rolling_fb_curve_tunnel_season",
    "rolling_fb_splitter_tunnel_season",
    "rolling_late_break_score_season",
    "rolling_trajectory_similarity_season",
]
"""Curated starter tunneling columns taken from ``gold.pitch_tunnel_rolling``."""

LINEUP_SD_METRICS: Final[list[str]] = [
    "lineup_decision_quality_plus_season",
    "lineup_decision_quality_plus_10",
    "lineup_decision_quality_plus_45",
    "lineup_chase_decision_plus_season",
    "lineup_chase_decision_plus_45",
    "lineup_two_strike_decision_plus_season",
    "lineup_two_strike_decision_plus_45",
    "lineup_take_quality_plus_season",
    "lineup_take_quality_plus_45",
]
"""Lineup Swing Decision+ columns taken from ``gold.swing_decision_lineup``."""

TEAM_STRENGTH_METRICS: Final[list[str]] = ["prior_rd_pg", "strength_rd_pg", "elo_pre", "sp_adj"]
"""Per-side columns taken from ``gold.team_strength`` (stored there as ``home_*``/``away_*``)."""

NIGHT_GAME_START_HOUR_EASTERN: Final[int] = 17


def calendar_dates(start_times: pd.Series[pd.Timestamp]) -> pd.Series[pd.Timestamp]:
    """The Eastern calendar date of each first-pitch time (timezone-naive, midnight).

    Every MLB park is behind UTC, so the UTC date of an evening game is the next day: an 8:05 pm ET
    first pitch is 00:05 UTC. Rest, density and streak features count calendar days, so they take
    the date where the game was played.
    """
    return start_times.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


PYTHAGENPAT_EXPONENT: Final[float] = 0.287
PYTHAGOREAN_MIN_GAMES: Final[int] = 5
XERA_LEAGUE_WOBA: Final[float] = 0.320
XERA_LEAGUE_ERA: Final[float] = 4.30
XERA_RUNS_PER_WOBA_POINT: Final[float] = 30.0
INCHES_PER_FOOT: Final[float] = 12.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def assert_no_fan_out(frame: pd.DataFrame, expected_rows: int, label: str) -> None:
    """Raise :class:`MergeFanOutError` if a merge changed the row count."""
    if len(frame) != expected_rows:
        raise MergeFanOutError(f"{label} merge changed row count: {len(frame)} != {expected_rows}")


def _season_of(dates: DateLikeSeries) -> pd.Series[int]:
    """Calendar year of (UTC-parsed) game timestamps — the key that resets windows."""
    return pd.to_datetime(dates, utc=True, errors="coerce").dt.year


def _add_home_minus_away(
    game_features: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    for column in feature_columns:
        game_features[f"{column}_diff"] = (
            game_features[f"home_{column}"] - game_features[f"away_{column}"]
        )
    return game_features


# ---------------------------------------------------------------------------
# Stage 1 — load games and build team-game rows
# ---------------------------------------------------------------------------
def load_raw_games(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the box-score games and the per-team-game Statcast aggregate.

    Innings pitched are converted from baseball notation once, here, so every
    innings-denominated rate downstream divides by real innings. Rows are sorted
    chronologically because the notebooks' train/test split relies on row order.

    Returns:
        ``(raw_games, team_game_statcast)``.
    """
    raw_games = connection.execute("SELECT * FROM bronze.mlb_boxscore").df()
    team_game_statcast = connection.execute("SELECT * FROM gold.team_game_statcast").df()
    for column in INNINGS_PITCHED_COLUMNS:
        if column in raw_games.columns:
            raw_games[column] = ip_to_decimal(raw_games[column])
    # Postponed/suspended games can appear twice under one id; keep merges one-to-one.
    raw_games = raw_games.drop_duplicates(subset=["game_id"]).reset_index(drop=True)
    start_times = pd.to_datetime(raw_games["game_date"], utc=True, errors="coerce")
    raw_games = (
        raw_games.assign(_start_time=start_times)
        .sort_values(["_start_time", "game_id"], kind="mergesort")
        .drop(columns="_start_time")
        .reset_index(drop=True)
    )
    return raw_games, team_game_statcast


def _team_rows_for_side(raw_games: pd.DataFrame, side: str) -> pd.DataFrame:
    """One team row per game for ``side``: its columns renamed from ``home``/``away`` to ``team``."""
    side_columns = raw_games.filter(like=side).columns
    team_rows = raw_games[["game_id", "game_date", *side_columns]].copy()
    team_rows = team_rows.rename(columns=lambda column: column.replace(side, "team"))
    team_rows["is_home"] = 1 if side == "home" else 0
    return team_rows


def build_team_games(
    raw_games: pd.DataFrame,
    team_game_statcast: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection,
    use_gold_cache: bool = True,
) -> pd.DataFrame:
    """Reshape game rows into one row per team-game and attach the Statcast aggregates."""
    team_games = pd.concat(
        [_team_rows_for_side(raw_games, "home"), _team_rows_for_side(raw_games, "away")]
    )
    team_games = team_games.sort_values(by=["team_name", "game_date"])
    team_games = team_games.merge(
        team_game_statcast,
        how="left",
        left_on=["game_id", "team_name"],
        right_on=["game_pk", "team"],
    )
    # Both frames carry game_date, so the merge suffixes them; keep the team row's value.
    merged_date_column = "game_date_x" if "game_date_x" in team_games.columns else "game_date_y"
    team_games["game_date"] = pd.to_datetime(team_games[merged_date_column])
    team_games = team_games.drop(
        columns=[c for c in ("game_date_x", "game_date_y") if c in team_games.columns]
    )
    team_games = team_games.drop_duplicates(subset=["game_id", "team_name"]).reset_index(drop=True)
    return _attach_team_batting_statcast(team_games, connection, use_gold_cache)


def _attach_team_batting_statcast(
    team_games: pd.DataFrame, connection: duckdb.DuckDBPyConnection, use_gold_cache: bool
) -> pd.DataFrame:
    """Join the team-offense aggregate on (game, batting side) — robust to franchise renames."""
    # The statcast merge above can suffix the side flag to is_home_x (team) / is_home_y (aggregate).
    side_column = "is_home_x" if "is_home_x" in team_games.columns else "is_home"
    team_batting = load_or_build_gold_table(
        connection,
        "team_batting_statcast",
        build_team_batting_statcast,
        depends_on=("silver.pitches",),
        use_cache=use_gold_cache,
    ).rename(columns={"game_pk": "_batting_game_pk", "bat_is_home": "_batting_is_home"})
    expected_rows = len(team_games)
    team_games = team_games.merge(
        team_batting,
        left_on=["game_id", side_column],
        right_on=["_batting_game_pk", "_batting_is_home"],
        how="left",
    ).drop(columns=["_batting_game_pk", "_batting_is_home"])
    assert_no_fan_out(team_games, expected_rows, "team batting statcast")
    return team_games


# ---------------------------------------------------------------------------
# Stage 2 — rolling team form and sabermetric rates
# ---------------------------------------------------------------------------
def add_team_rolling_features(
    team_games: pd.DataFrame,
    window: int = DEFAULT_FEATURE_WINDOWS.team_window,
    finished_later_games: AbstractSet[int] = frozenset(),
) -> pd.DataFrame:
    """Add lagged rolling averages of every raw team statistic and the derived rates.

    Games in ``finished_later_games`` keep their slot in each window and add nothing.
    """
    team_games = team_games.copy()
    # Windows reset each season so they never span the missing 2020 season or carry
    # prior-year form into the current one.
    team_games["_season"] = _season_of(team_games["game_date"])
    rolled = add_lagged_rolling_means(
        team_games,
        team_column="team_name",
        window_size=window,
        columns=RAW_TEAM_GAME_COLUMNS,
        lag=1,
        suffix="_rolling_avg",
        season_column="_season",
        excluded_games=finished_later_games,
        game_column="game_id",
    )
    rate_blocks = [
        _batting_rates(rolled),
        _expected_offense_rates(rolled),
        _plate_discipline_rates(rolled),
        _contact_and_lineup_rates(rolled),
        _pitching_rates(rolled),
        _batted_ball_rates(rolled),
        _starter_rates(rolled),
        _batting_platoon_rates(rolled, "vsL"),
        _batting_platoon_rates(rolled, "vsR"),
    ]
    return rolled.assign(
        **{name: values for block in rate_blocks for name, values in block.items()}
    )


def _rolled(team_games: pd.DataFrame, raw_column: str) -> pd.Series[float]:
    return team_games[f"{raw_column}_rolling_avg"]


def _batting_rates(team_games: pd.DataFrame) -> dict[str, pd.Series[float]]:
    def stat(name: str) -> pd.Series[float]:
        return _rolled(team_games, f"teamBatting{name}")

    return {
        "teamOBP_rolling_avg": on_base_percentage(stat("H"), stat("BB"), 0, 0, stat("AB")),
        "teamSLG_rolling_avg": slugging_percentage(
            stat("H"), stat("2B"), stat("3B"), stat("HR"), stat("AB")
        ),
        "teamAVG_rolling_avg": batting_average(stat("H"), stat("AB")),
        "teamOPS_rolling_avg": on_base_plus_slugging(
            stat("H"), stat("2B"), stat("3B"), stat("HR"), stat("BB"), 0, 0, stat("AB")
        ),
        "teamBABIP_rolling_avg": batting_average_on_balls_in_play(
            stat("H"), stat("HR"), stat("AB"), stat("K"), 0
        ),
        "teamISO_rolling_avg": isolated_power(stat("2B"), stat("3B"), stat("HR"), stat("AB")),
        "teamKPct_rolling_avg": batter_strikeout_rate(stat("K"), stat("AB"), stat("BB")),
        "teamBBPct_rolling_avg": batter_walk_rate(stat("BB"), stat("AB")),
        "teamHRRate_rolling_avg": home_run_rate(stat("HR"), stat("AB"), stat("BB")),
        "teamRunsPerAB_rolling_avg": runs_per_at_bat(stat("R"), stat("AB")),
    }


def _expected_offense_rates(
    team_games: pd.DataFrame, suffix: str = ""
) -> dict[str, pd.Series[float]]:
    """wOBA, xwOBA, xwOBACON, xwOBA−wOBA (the luck signal), xSLG and xBA."""

    def component(name: str) -> pd.Series[float]:
        return _rolled(team_games, f"{name}{suffix}")

    split = f"_{suffix[1:]}" if suffix else ""
    return {
        f"teamwOBA{split}_rolling_avg": rounded_ratio(
            component("bat_woba_num"), component("bat_woba_den")
        ),
        f"teamxwOBA{split}_rolling_avg": rounded_ratio(
            component("bat_xwoba_num"), component("bat_woba_den")
        ),
        f"teamxwOBACON{split}_rolling_avg": rounded_ratio(
            component("bat_xwobacon_sum"), component("bat_bip")
        ),
        f"teamxwOBAminuswOBA{split}_rolling_avg": rounded_ratio(
            component("bat_xwoba_num") - component("bat_woba_num"), component("bat_woba_den")
        ),
        f"teamxSLG{split}_rolling_avg": rounded_ratio(
            component("bat_xslg_sum"), component("bat_bip")
        ),
        f"teamxBA{split}_rolling_avg": rounded_ratio(
            component("bat_xba_sum"), component("bat_bip")
        ),
    }


def _discipline_rates(
    team_games: pd.DataFrame, side: str, prefix: str, suffix: str = ""
) -> dict[str, pd.Series[float]]:
    """Zone%, zone-swing%, chase%, swing% and whiff% for the batter (``bat``) or pitcher (``pit``) side."""

    def component(name: str) -> pd.Series[float]:
        return _rolled(team_games, f"{side}_{name}{suffix}")

    split = f"_{suffix[1:]}" if suffix else ""
    in_zone, out_of_zone = component("pitches_in_zone"), component("pitches_out_zone")
    return {
        # in / (in + out), so the ~0.4% of pitches with a null zone cannot skew it
        f"{prefix}ZonePct{split}_rolling_avg": rounded_ratio(in_zone, in_zone + out_of_zone),
        f"{prefix}ZSwingPct{split}_rolling_avg": rounded_ratio(component("z_swings"), in_zone),
        f"{prefix}ChasePct{split}_rolling_avg": rounded_ratio(component("o_swings"), out_of_zone),
        f"{prefix}SwingPct{split}_rolling_avg": rounded_ratio(
            component("swings"), component("pitches")
        ),
        f"{prefix}WhiffPct{split}_rolling_avg": rounded_ratio(
            component("whiffs"), component("swings")
        ),
    }


def _plate_discipline_rates(team_games: pd.DataFrame) -> dict[str, pd.Series[float]]:
    return {
        **_discipline_rates(team_games, "bat", "teamBat"),
        **_discipline_rates(team_games, "pit", "teamPit"),
    }


def _contact_and_lineup_rates(team_games: pd.DataFrame) -> dict[str, pd.Series[float]]:
    def component(name: str) -> pd.Series[float]:
        return _rolled(team_games, name)

    left_handed_pa, right_handed_pa = component("bat_lhb_pa"), component("bat_rhb_pa")
    return {
        "teamPitchAvgEV_rolling_avg": rounded_ratio(component("pit_ev_sum"), component("pit_bip")),
        "teamPitchHardHit_rolling_avg": rounded_ratio(
            component("pit_hard_sum"), component("pit_bip")
        ),
        "teamPitchBarrel_rolling_avg": rounded_ratio(
            component("pit_barrel_sum"), component("pit_bip")
        ),
        "teamLHBfrac_rolling_avg": rounded_ratio(left_handed_pa, left_handed_pa + right_handed_pa),
        "teamPullAirRate_rolling_avg": rounded_ratio(
            component("bat_pull_air_n"), component("bat_bbe_n")
        ),
        "teamBattingSweetSpotRate_rolling_avg": safe_ratio(
            component("sweet_spot_count"), component("batted_events_count")
        ),
        "teamBattingCSWRate_rolling_avg": safe_ratio(
            component("csw_count"), component("pitch_count")
        ),
        "teamBattingPitchesPerPA_rolling_avg": pitches_per_plate_appearance(
            component("pitch_count"), component("teamBattingAB"), component("teamBattingBB")
        ),
    }


def _pitching_rates(team_games: pd.DataFrame) -> dict[str, pd.Series[float]]:
    def stat(name: str) -> pd.Series[float]:
        return _rolled(team_games, f"teamPitching{name}")

    return {
        "teamPitchingWHIP_rolling_avg": walks_plus_hits_per_inning(
            stat("BB"), stat("H"), stat("IP")
        ),
        "teamPitchingFIP_rolling_avg": fielding_independent_pitching(
            stat("HR"), stat("BB"), 0, stat("K"), stat("IP")
        ),
        "teamPitchingKPct_rolling_avg": pitcher_strikeout_rate(
            stat("K"), stat("IP"), stat("H"), stat("BB")
        ),
        "teamPitchingBBPct_rolling_avg": pitcher_walk_rate(stat("BB"), stat("IP"), stat("H")),
        "teamPitchingKBB_rolling_avg": strikeout_to_walk_ratio(stat("K"), stat("BB")),
        "teamPitchingHRPer9_rolling_avg": per_nine_innings(stat("HR"), stat("IP")),
        "teamPitchingHitsPerNine_rolling_avg": per_nine_innings(stat("H"), stat("IP")),
    }


def _batted_ball_rates(team_games: pd.DataFrame, suffix: str = "") -> dict[str, pd.Series[float]]:
    def component(name: str) -> pd.Series[float]:
        return _rolled(team_games, f"{name}{suffix}")

    batted_events = component("batted_events_count")
    if suffix:
        return {
            f"teamAvgEV_{suffix[1:]}_rolling_avg": safe_ratio(
                component("exit_velocity_sum"), component("exit_velocity_nonnull_count")
            ),
            f"teamHardHit_{suffix[1:]}_rolling_avg": safe_ratio(
                component("is_hard_hit_sum"), batted_events
            ),
            f"teamBarrel_{suffix[1:]}_rolling_avg": safe_ratio(
                component("is_barrel_sum"), batted_events
            ),
            f"teamGBRate_{suffix[1:]}_rolling_avg": safe_ratio(
                component("is_ground_ball_sum"), batted_events
            ),
        }
    return {
        "teamAvgEV_rolling_avg": safe_ratio(
            component("exit_velocity_sum"), component("exit_velocity_nonnull_count")
        ),
        "teamAvgLA_rolling_avg": safe_ratio(
            component("launch_angle_sum"), component("launch_angle_nonnull_count")
        ),
        "teamAvgDist_rolling_avg": safe_ratio(
            component("hit_distance_sc_sum"), component("hit_distance_sc_nonnull_count")
        ),
        "teamHardHit_rolling_avg": safe_ratio(component("is_hard_hit_sum"), batted_events),
        "teamBarrel_rolling_avg": safe_ratio(component("is_barrel_sum"), batted_events),
        "teamGBRate_rolling_avg": safe_ratio(component("is_ground_ball_sum"), batted_events),
        "teamLDRate_rolling_avg": safe_ratio(component("is_line_drive_sum"), batted_events),
        "teamFBRate_rolling_avg": safe_ratio(component("is_fly_ball_sum"), batted_events),
        "teamPopupRate_rolling_avg": safe_ratio(component("is_popup_sum"), batted_events),
        "teamInPlayRate_rolling_avg": safe_ratio(component("is_in_play_sum"), batted_events),
    }


def _starter_rates(team_games: pd.DataFrame) -> dict[str, pd.Series[float]]:
    def stat(name: str) -> pd.Series[float]:
        return _rolled(team_games, f"teamSP_{name}")

    return {
        "teamSP_WHIP_rolling_avg": walks_plus_hits_per_inning(stat("BB"), stat("H"), stat("IP")),
        # The box score reports no hit-by-pitch for the starter.
        "teamSP_FIP_rolling_avg": fielding_independent_pitching(
            stat("HR"), stat("BB"), 0, stat("K"), stat("IP")
        ),
        "teamSP_KPct_rolling_avg": pitcher_strikeout_rate(
            stat("K"), stat("IP"), stat("H"), stat("BB")
        ),
        "teamSP_BBPct_rolling_avg": pitcher_walk_rate(stat("BB"), stat("IP"), stat("H")),
        "teamSP_StrPct_rolling_avg": safe_ratio(stat("STR"), stat("PC")),
        "teamSP_PPI_rolling_avg": pitches_per_inning(stat("PC"), stat("IP")),
    }


def _batting_platoon_rates(
    team_games: pd.DataFrame, hand_suffix: str
) -> dict[str, pd.Series[float]]:
    """vs-LHP or vs-RHP versions of the Statcast batting rates, named ``teamX_<hand>_rolling_avg``.

    Each input is a lagged, season-reset rolling mean of a ``p_throws``-filtered
    component, so the splits inherit the leakage safety of their parents.
    """
    suffix = f"_{hand_suffix}"

    def component(name: str) -> pd.Series[float]:
        return _rolled(team_games, f"{name}{suffix}")

    return {
        **_expected_offense_rates(team_games, suffix),
        **_discipline_rates(team_games, "bat", "teamBat", suffix),
        f"teamPullAirRate_{hand_suffix}_rolling_avg": rounded_ratio(
            component("bat_pull_air_n"), component("bat_bbe_n")
        ),
        f"teamBattingSweetSpotRate_{hand_suffix}_rolling_avg": safe_ratio(
            component("sweet_spot_count"), component("batted_events_count")
        ),
        f"teamBattingCSWRate_{hand_suffix}_rolling_avg": safe_ratio(
            component("csw_count"), component("pitch_count")
        ),
        **_batted_ball_rates(team_games, suffix),
    }


# ---------------------------------------------------------------------------
# Stage 3 — join helpers
# ---------------------------------------------------------------------------
def join_team_rolling_metrics(
    game_features: pd.DataFrame,
    team_games: pd.DataFrame,
    metrics: Sequence[str],
    add_diff: bool = True,
) -> pd.DataFrame:
    """Attach each team's rolling ``<metric>_rolling_avg`` as ``away_*`` then ``home_*`` columns.

    Teams are matched on ``team_id`` (not name), so franchise renames cannot break the join.
    """
    rolling_columns = [f"{metric}_rolling_avg" for metric in metrics]
    team_rows = team_games[["game_id", "team_id", *rolling_columns]].copy()
    expected_rows = len(game_features)
    for side in ("away", "home"):
        side_rows = team_rows.rename(
            columns={column: f"{side}_{column}" for column in rolling_columns}
        )
        game_features = game_features.merge(
            side_rows,
            left_on=["game_id", f"{side}_id"],
            right_on=["game_id", "team_id"],
            how="left",
        ).drop(columns=["team_id"])
        assert_no_fan_out(game_features, expected_rows, f"team rolling metrics ({side})")
    if add_diff:
        game_features = _add_home_minus_away(game_features, rolling_columns)
    return game_features


def join_team_features(
    game_features: pd.DataFrame, team_rows: pd.DataFrame, feature_columns: Sequence[str], label: str
) -> pd.DataFrame:
    """Attach per-team rows (keyed by ``game_id`` and ``team_name``) as home/away/diff columns."""
    expected_rows = len(game_features)
    for side in ("home", "away"):
        side_rows = team_rows[["game_id", "team_name", *feature_columns]].rename(
            columns={
                "team_name": f"{side}_name",
                **{column: f"{side}_{column}" for column in feature_columns},
            }
        )
        game_features = game_features.merge(side_rows, on=["game_id", f"{side}_name"], how="left")
    assert_no_fan_out(game_features, expected_rows, label)
    return _add_home_minus_away(game_features, feature_columns)


def _starter_side_rows(
    raw_games: pd.DataFrame,
    starter_rows: pd.DataFrame,
    side: str,
    pitcher_column: str,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    id_column = f"{side}SP_ID"
    game_starters = raw_games[["game_id", "game_pk", id_column]].drop_duplicates(subset=["game_id"])
    side_rows = game_starters.merge(
        starter_rows,
        left_on=["game_pk", id_column],
        right_on=["game_pk", pitcher_column],
        how="left",
    ).drop(columns=["game_pk", id_column, pitcher_column])
    return side_rows.rename(columns={column: f"{side}_{column}" for column in feature_columns})


def join_starter_features(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    starter_rows: pd.DataFrame,
    pitcher_column: str,
    feature_columns: Sequence[str],
    label: str,
    add_diff: bool = True,
) -> pd.DataFrame:
    """Attach per-(game, pitcher) rows for each game's home and away starter.

    Starters are identified by the box-score ``homeSP_ID`` / ``awaySP_ID``, so relief
    appearances never enter.
    """
    expected_rows = len(game_features)
    for side in ("home", "away"):
        side_rows = _starter_side_rows(
            raw_games, starter_rows, side, pitcher_column, feature_columns
        )
        game_features = game_features.merge(side_rows, on="game_id", how="left")
    assert_no_fan_out(game_features, expected_rows, label)
    if add_diff:
        game_features = _add_home_minus_away(game_features, feature_columns)
    return game_features


# ---------------------------------------------------------------------------
# Stage 3 — schedule, record and bullpen blocks
# ---------------------------------------------------------------------------
def _games_in_trailing_days(team_schedule: pd.DataFrame, days: int) -> pd.Series[int]:
    """Games played in the ``days`` before each game (the current game excluded)."""
    return (
        team_schedule.set_index("game_date")["played"]
        .rolling(f"{days}D", closed="left")
        .sum()
        .fillna(0)
        .astype(int)
        .reset_index(drop=True)
    )


def _recent_game_counts(
    schedule: pd.DataFrame, days: int
) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    """Games each team played in the ``days`` before each of its games, in schedule order.

    Counted team by team over row positions. A grouped ``apply`` returns differently shaped
    results when every team has the same number of games (it stacks them into a table), so
    positions are used instead; the schedule must be sorted by team and first-pitch time.
    """
    ordered = schedule.reset_index(drop=True)
    counts = np.zeros(len(ordered), dtype=np.int64)
    for team_positions in ordered.groupby("team_name").indices.values():
        team = ordered.iloc[team_positions]
        counts[team_positions] = _games_in_trailing_days(team, days).to_numpy()
    return counts


def _consecutive_game_streak(rest_days: pd.Series[float]) -> pd.Series[int]:
    """Length of the run of games on back-to-back calendar days ending at each game."""
    streak_lengths: list[int] = []
    current_streak = 1
    for days_since_previous in rest_days:
        current_streak = current_streak + 1 if days_since_previous == 1 else 1
        streak_lengths.append(current_streak)
    return pd.Series(streak_lengths, index=rest_days.index)


def _team_schedule(team_games: pd.DataFrame, windows: Sequence[int]) -> pd.DataFrame:
    """Per team-game schedule facts: density, rest days, streak and day-after-night.

    Games are ordered by first-pitch time. Two games of a doubleheader share a calendar date,
    and their game pks are not chronological, so the date alone cannot order them.
    """
    schedule = team_games[["game_id", "team_name", "game_date"]].drop_duplicates().copy()
    start_times = pd.to_datetime(schedule["game_date"], utc=True, errors="coerce")
    schedule["is_night"] = (
        start_times.dt.tz_convert("America/New_York").dt.hour >= NIGHT_GAME_START_HOUR_EASTERN
    ).astype(int)
    schedule["start_time"] = start_times
    schedule["game_date"] = calendar_dates(start_times)
    schedule = schedule.sort_values(["team_name", "start_time", "game_id"]).drop(
        columns="start_time"
    )
    schedule["played"] = 1
    for days in windows:
        schedule[f"games_last_{days}d"] = _recent_game_counts(schedule, days)
    # Rest only means something within a season: across the winter it would be ~180 days.
    schedule["_season"] = schedule["game_date"].dt.year
    schedule["rest_days"] = schedule.groupby(["team_name", "_season"])["game_date"].diff().dt.days
    schedule["consecutive_games_streak"] = schedule.groupby("team_name", group_keys=False)[
        "rest_days"
    ].apply(_consecutive_game_streak)
    previous_game_was_night = schedule.groupby(["team_name", "_season"])["is_night"].shift(1)
    schedule["day_after_night"] = (
        (schedule["rest_days"] == 1) & (schedule["is_night"] == 0) & (previous_game_was_night == 1)
    ).astype(int)
    return schedule


def add_rest_days(
    game_features: pd.DataFrame,
    team_games: pd.DataFrame,
    windows: Sequence[int] = DEFAULT_FEATURE_WINDOWS.rest_windows,
) -> pd.DataFrame:
    """Add rest days, games in the last N days, back-to-back streak and day-after-night flags."""
    schedule = _team_schedule(team_games, windows)
    rest_columns = [
        "rest_days",
        *(f"games_last_{days}d" for days in windows),
        "consecutive_games_streak",
        "day_after_night",
    ]
    return join_team_features(game_features, schedule, rest_columns, "rest days")


def add_starter_rest_days(game_features: pd.DataFrame, raw_games: pd.DataFrame) -> pd.DataFrame:
    """Add each starting pitcher's days since his previous start (home/away/diff).

    The timeline spans a pitcher's home and away starts and resets each season, so a
    season opener is ``NaN`` rather than an off-season-length gap. The gap to the
    previous start is known before first pitch, so no lag is needed.
    """
    starts = pd.concat(
        [
            raw_games[["game_id", "game_date", f"{side}SP_ID"]]
            .rename(columns={f"{side}SP_ID": "pitcher"})
            .assign(side=side)
            for side in ("home", "away")
        ],
        ignore_index=True,
    )
    starts = starts.dropna(subset=["pitcher"])
    starts["pitcher"] = starts["pitcher"].astype("int64")
    start_dates = pd.to_datetime(starts["game_date"], utc=True, errors="coerce")
    starts["game_date"] = calendar_dates(start_dates)
    starts["_season"] = starts["game_date"].dt.year
    starts = starts.sort_values(["pitcher", "game_date"])
    starts["sp_rest_days"] = starts.groupby(["pitcher", "_season"])["game_date"].diff().dt.days

    expected_rows = len(game_features)
    for side in ("home", "away"):
        side_rest = starts.loc[starts["side"] == side, ["game_id", "sp_rest_days"]].rename(
            columns={"sp_rest_days": f"{side}_sp_rest_days"}
        )
        game_features = game_features.merge(side_rest, on="game_id", how="left")
    assert_no_fan_out(game_features, expected_rows, "SP rest days")
    game_features["sp_rest_days_diff"] = (
        game_features["home_sp_rest_days"] - game_features["away_sp_rest_days"]
    )
    return game_features


def add_pythagorean_win_percentage(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    window: int = DEFAULT_FEATURE_WINDOWS.pythagorean_window,
    finished_later_games: AbstractSet[int] = frozenset(),
) -> pd.DataFrame:
    """Add each team's rolling Pythagenpat expected win% and the home−away difference.

    ``exponent = ((RS + RA) / G) ** 0.287`` and ``win% = RS^exp / (RS^exp + RA^exp)``,
    with RS/RA summed over the previous ``window`` games of the season (the current game
    excluded), which regresses out won-lost luck. A game in ``finished_later_games`` keeps its
    slot and adds nothing.
    """
    team_results = pd.concat(
        [
            raw_games[["game_id", "game_date", "home_name", "home_score", "away_score"]].rename(
                columns={
                    "home_name": "team",
                    "home_score": "runs_scored",
                    "away_score": "runs_allowed",
                }
            ),
            raw_games[["game_id", "game_date", "away_name", "away_score", "home_score"]].rename(
                columns={
                    "away_name": "team",
                    "away_score": "runs_scored",
                    "home_score": "runs_allowed",
                }
            ),
        ],
        ignore_index=True,
    )
    team_results["game_date"] = pd.to_datetime(team_results["game_date"], utc=True, errors="coerce")
    team_results["games"] = 1
    team_results["_season"] = team_results["game_date"].dt.year
    team_results = team_results.sort_values(["team", "_season", "game_date"])
    totals = ["runs_scored", "runs_allowed", "games"]
    counted = team_results[totals].mask(team_results["game_id"].isin(finished_later_games))
    trailing_totals = counted.groupby([team_results["team"], team_results["_season"]]).transform(
        lambda totals: totals.rolling(window, min_periods=PYTHAGOREAN_MIN_GAMES).sum().shift(1)
    )
    runs_scored, runs_allowed = trailing_totals["runs_scored"], trailing_totals["runs_allowed"]
    games = trailing_totals["games"]
    exponent = ((runs_scored + runs_allowed) / games.replace(0, np.nan)).pow(PYTHAGENPAT_EXPONENT)
    denominator = runs_scored.pow(exponent) + runs_allowed.pow(exponent)
    team_results["pyth_winpct"] = (
        runs_scored.pow(exponent) / denominator.replace(0, np.nan)
    ).round(4)

    expected_rows = len(game_features)
    for side in ("home", "away"):
        side_rows = team_results[["game_id", "team", "pyth_winpct"]].rename(
            columns={"team": f"{side}_name", "pyth_winpct": f"{side}_pyth_winpct"}
        )
        game_features = game_features.merge(side_rows, on=["game_id", f"{side}_name"], how="left")
    assert_no_fan_out(game_features, expected_rows, "pythagorean")
    game_features["pyth_winpct_diff"] = (
        game_features["home_pyth_winpct"] - game_features["away_pyth_winpct"]
    )
    return game_features


def _trailing_bullpen_innings(
    bullpen: pd.DataFrame, window: int, finished_later_games: AbstractSet[int] = frozenset()
) -> pd.Series[float]:
    """Bullpen innings summed over each team's previous ``window`` games of the season.

    A game in ``finished_later_games`` keeps its slot and adds nothing.
    """
    innings = bullpen["bullpen_ip"].mask(bullpen["game_id"].isin(finished_later_games))
    return innings.groupby([bullpen["team_name"], bullpen["_season"]]).transform(
        lambda values: values.rolling(window, min_periods=1).sum().shift(1)
    )


def add_bullpen_usage(
    game_features: pd.DataFrame,
    team_games: pd.DataFrame,
    windows: Sequence[int] = DEFAULT_FEATURE_WINDOWS.bullpen_windows,
    finished_later_games: AbstractSet[int] = frozenset(),
) -> pd.DataFrame:
    """Add rolling bullpen innings (team innings minus starter innings), lagged one game."""
    bullpen = team_games[
        ["game_id", "team_name", "game_date", "teamPitchingIP", "teamSP_IP"]
    ].copy()
    bullpen["bullpen_ip"] = bullpen["teamPitchingIP"].fillna(0) - bullpen["teamSP_IP"].fillna(0)
    bullpen["_season"] = _season_of(bullpen["game_date"])
    bullpen = bullpen.drop_duplicates(subset=["game_id", "team_name"]).sort_values(
        ["team_name", "_season", "game_date"]
    )
    for window in windows:
        bullpen[f"bullpen_ip_{window}g"] = _trailing_bullpen_innings(
            bullpen, window, finished_later_games
        )
    usage_columns = [f"bullpen_ip_{window}g" for window in windows]
    return join_team_features(game_features, bullpen, usage_columns, "bullpen")


# ---------------------------------------------------------------------------
# Stage 3 — starting-pitcher blocks
# ---------------------------------------------------------------------------
def _rolling_starter_sums(
    starter_games: pd.DataFrame, window: int, finished_later_games: AbstractSet[int] = frozenset()
) -> pd.DataFrame:
    """Sum each starter's aggregate columns over his previous ``window`` starts of the season.

    A start in ``finished_later_games`` keeps its slot and adds nothing.
    """
    sum_columns = [c for c in starter_games.columns if c not in ("game_pk", "game_date", "pitcher")]
    starter_games = starter_games.copy()
    starter_games["_season"] = pd.to_datetime(starter_games["game_date"], errors="coerce").dt.year
    starter_games = starter_games.sort_values(["pitcher", "_season", "game_date"])
    counted = starter_games[sum_columns].mask(starter_games["game_pk"].isin(finished_later_games))
    keys = [starter_games["pitcher"], starter_games["_season"]]
    rolled = counted.groupby(keys, sort=False).transform(
        lambda values: values.rolling(window, min_periods=1).sum().shift(1)
    )
    rolled.columns = [f"{column}_r" for column in sum_columns]
    rolled["game_pk"] = starter_games["game_pk"]
    rolled["pitcher"] = starter_games["pitcher"]
    return rolled


def _starter_statcast_metrics(rolled: pd.DataFrame) -> pd.DataFrame:
    """Turn a starter's rolling sums into rate metrics named ``teamSP_sc_*``."""

    def rolled_sum(name: str) -> pd.Series[float]:
        return rolled[f"{name}_r"]

    metrics = pd.DataFrame({"game_pk": rolled["game_pk"], "pitcher": rolled["pitcher"]})
    metrics["teamSP_sc_velo"] = rounded_ratio(rolled_sum("sp_velo_sum"), rolled_sum("sp_velo_n"))
    metrics["teamSP_sc_eff_speed"] = rounded_ratio(rolled_sum("sp_eff_sum"), rolled_sum("sp_eff_n"))
    metrics["teamSP_sc_spin"] = rounded_ratio(rolled_sum("sp_spin_sum"), rolled_sum("sp_spin_n"))
    metrics["teamSP_sc_ext"] = rounded_ratio(rolled_sum("sp_ext_sum"), rolled_sum("sp_ext_n"))
    metrics["teamSP_sc_pfx_z"] = rounded_ratio(rolled_sum("sp_pfxz_sum"), rolled_sum("sp_pfxz_n"))
    metrics["teamSP_sc_pfx_x"] = rounded_ratio(rolled_sum("sp_pfxx_sum"), rolled_sum("sp_pfxx_n"))
    metrics["teamSP_sc_break_z"] = rounded_ratio(
        rolled_sum("sp_breakz_sum"), rolled_sum("sp_breakz_n")
    )
    metrics["teamSP_sc_break_x"] = rounded_ratio(
        rolled_sum("sp_breakx_sum"), rolled_sum("sp_breakx_n")
    )
    # No arm-angle metric: Statcast publishes arm_angle only from ~2020, which would leave
    # it mostly median-filled and turn its missingness into an era indicator.
    metrics["teamSP_sc_whiff_rate"] = rounded_ratio(
        rolled_sum("sp_whiff_n"), rolled_sum("sp_swing_n")
    )
    metrics["teamSP_sc_csw_rate"] = rounded_ratio(rolled_sum("sp_csw_n"), rolled_sum("sp_pitch_n"))
    metrics["teamSP_sc_hard_hit"] = rounded_ratio(
        rolled_sum("sp_hard_hit_n"), rolled_sum("sp_batted_n")
    )
    metrics["teamSP_sc_barrel"] = rounded_ratio(
        rolled_sum("sp_barrel_n"), rolled_sum("sp_batted_n")
    )
    # No contact-only xwOBA metric: it correlated r=0.999 with xERA below.
    metrics["teamSP_sc_eff_speed_fb"] = rounded_ratio(
        rolled_sum("sp_eff_fb_sum"), rolled_sum("sp_eff_fb_n")
    )
    induced_movement_feet = rounded_ratio(rolled_sum("sp_ivm_fb_sum"), rolled_sum("sp_ivm_fb_n"))
    metrics["teamSP_sc_induced_move_fb"] = (INCHES_PER_FOOT * induced_movement_feet).round(3)
    # xERA: full xwOBA allowed rescaled to the ERA scale via league anchors. The map is
    # monotonic, so tree models only use its ordering; the ERA scale is cosmetic.
    full_xwoba_allowed = rounded_ratio(
        rolled_sum("sp_xwobafull_num"), rolled_sum("sp_wobadenom_sum")
    )
    metrics["teamSP_sc_xera"] = (
        XERA_LEAGUE_ERA + (full_xwoba_allowed - XERA_LEAGUE_WOBA) * XERA_RUNS_PER_WOBA_POINT
    ).round(3)
    return metrics


def add_starter_statcast(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection,
    window: int = DEFAULT_FEATURE_WINDOWS.starter_window,
    use_gold_cache: bool = True,
    finished_later_games: AbstractSet[int] = frozenset(),
) -> pd.DataFrame:
    """Add rolling starting-pitcher stuff and contact metrics (home/away/diff)."""
    starter_games = load_or_build_gold_table(
        connection,
        "sp_game_statcast",
        lambda gold_connection: build_starter_statcast(raw_games, gold_connection),
        depends_on=("silver.pitches", "bronze.mlb_boxscore"),
        use_cache=use_gold_cache,
    )
    metrics = _starter_statcast_metrics(
        _rolling_starter_sums(starter_games, window, finished_later_games)
    )
    metric_columns = [c for c in metrics.columns if c.startswith("teamSP_sc_")]
    return join_starter_features(
        game_features, raw_games, metrics, "pitcher", metric_columns, "SP Statcast"
    )


def _add_optional_starter_block(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None,
    table_name: str,
    metrics: Sequence[str],
    build_hint: str,
    label: str,
) -> pd.DataFrame:
    """Join an already lag-1 rolling gold table as ``home_SP_*`` / ``away_SP_*`` / ``SP_*_diff``."""
    rolling_rows = load_optional_gold_table(
        connection, table_name, ["game_pk", "pitcher_id", *metrics], build_hint
    )
    if rolling_rows is None:
        return game_features
    # rolling_stuff_plus_3 -> SP_stuff_plus_3
    renamed = {metric: "SP_" + metric.removeprefix("rolling_") for metric in metrics}
    starter_rows = rolling_rows.rename(columns=renamed)
    return join_starter_features(
        game_features, raw_games, starter_rows, "pitcher_id", list(renamed.values()), label
    )


def add_starter_stuff_plus(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Add each starter's rolling Stuff+/Location+ (no-op when the gold table is not built)."""
    return _add_optional_starter_block(
        game_features,
        raw_games,
        connection,
        "pitcher_rolling_plus_metrics",
        SP_PLUS_METRICS,
        "python -m src.pitch_metrics.pitch_plus",
        "SP Stuff+/Location+",
    )


def add_starter_tunneling(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Add each starter's rolling tunneling scores (no-op when the gold table is not built)."""
    return _add_optional_starter_block(
        game_features,
        raw_games,
        connection,
        "pitch_tunnel_rolling",
        SP_TUNNEL_METRICS,
        "python -m src.pitch_metrics.pitch_tunnel",
        "SP tunneling",
    )


def add_lineup_swing_decision(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Add each side's lineup Swing Decision+ (no-op when the gold table is not built)."""
    lineup_rows = load_optional_gold_table(
        connection,
        "swing_decision_lineup",
        ["game_pk", "is_home", *LINEUP_SD_METRICS],
        "python -m src.pitch_metrics.swing_decision",
    )
    if lineup_rows is None:
        return game_features
    home_rows = lineup_rows[lineup_rows["is_home"]][["game_pk", *LINEUP_SD_METRICS]].rename(
        columns={metric: f"home_{metric}" for metric in LINEUP_SD_METRICS}
    )
    away_rows = lineup_rows[~lineup_rows["is_home"]][["game_pk", *LINEUP_SD_METRICS]].rename(
        columns={metric: f"away_{metric}" for metric in LINEUP_SD_METRICS}
    )
    both_sides = home_rows.merge(away_rows, on="game_pk", how="outer")
    game_keys = raw_games[["game_id", "game_pk"]].drop_duplicates(subset=["game_id"])
    both_sides = game_keys.merge(both_sides, on="game_pk", how="left").drop(columns="game_pk")

    expected_rows = len(game_features)
    game_features = game_features.merge(both_sides, on="game_id", how="left")
    assert_no_fan_out(game_features, expected_rows, "lineup Swing Decision+")
    return _add_home_minus_away(game_features, LINEUP_SD_METRICS)


def add_team_strength(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Add the cross-season team-strength priors (no-op when the gold table is not built).

    Each side's Marcel-style run-differential prior and its in-season blend, pre-game Elo
    and starter adjustment (as ``home_*`` / ``away_*`` / ``*_diff``), plus ``elo_prob_home``.
    Unlike the rolling blocks these are populated from each team's first game of a season.
    """
    side_columns = [
        f"{side}_{metric}" for side in ("home", "away") for metric in TEAM_STRENGTH_METRICS
    ]
    strength_rows = load_optional_gold_table(
        connection,
        "team_strength",
        ["game_pk", *side_columns, "elo_prob_home"],
        "python -m src.features.team_strength",
    )
    if strength_rows is None:
        return game_features
    game_keys = raw_games[["game_id", "game_pk"]].drop_duplicates(subset=["game_id"])
    strength_rows = game_keys.merge(strength_rows, on="game_pk", how="left").drop(columns="game_pk")
    expected_rows = len(game_features)
    game_features = game_features.merge(strength_rows, on="game_id", how="left")
    assert_no_fan_out(game_features, expected_rows, "team strength")
    return _add_home_minus_away(game_features, TEAM_STRENGTH_METRICS)


def _blank_before_season(
    game_features: pd.DataFrame, columns: Sequence[str], first_season: int
) -> pd.DataFrame:
    """Set ``columns`` to missing for games before ``first_season`` (the source has no data).

    A game without a record elsewhere keeps its 0 (the indicator of "no weather record"), so a
    season the source covers is unchanged. Only seasons before the source began are blanked, where
    a 0 would pass for a measurement: a model could read it as an era flag and its median fill
    would hide the gap.
    """
    present = [column for column in columns if column in game_features.columns]
    before_source = pd.to_datetime(game_features["game_date"]).dt.year < first_season
    game_features = game_features.copy()
    game_features[present] = game_features[present].astype("float64")
    game_features.loc[before_source, present] = np.nan
    return game_features


def add_weather(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Add the game-time weather categories and their interactions (:mod:`src.features.weather`).

    No-op when ``gold.game_weather`` is not built. Adds the 0/1 temperature and wind
    indicators, the matchup power gap, and each indicator × the power gap and × the Elo
    log-odds (so it runs after :func:`add_team_strength`).
    """
    weather_rows = load_optional_gold_table(
        connection,
        "game_weather",
        ["game_pk", "temperature_category", "wind_category"],
        weather.BUILDER_COMMAND,
    )
    if weather_rows is None:
        return game_features
    game_keys = raw_games[["game_id", "game_pk"]].drop_duplicates(subset=["game_id"])
    weather_rows = game_keys.merge(weather_rows, on="game_pk", how="left").drop(columns="game_pk")
    expected_rows = len(game_features)
    game_features = game_features.merge(weather_rows, on="game_id", how="left")
    assert_no_fan_out(game_features, expected_rows, "weather")
    categories = game_features.pop("temperature_category").to_frame()
    categories["wind_category"] = game_features.pop("wind_category")
    game_features = pd.concat([game_features, weather.weather_indicators(categories)], axis=1)
    if weather.FAVORITE_PROBABILITY in game_features.columns:
        game_features = pd.concat(
            [game_features, weather.weather_interactions(game_features)], axis=1
        )
    return _blank_before_season(
        game_features,
        [
            *weather.INDICATOR_COLUMNS,
            *weather.POWER_INTERACTION_COLUMNS,
            *weather.FAVORITE_INTERACTION_COLUMNS,
        ],
        RETROSHEET_FIRST_SEASON,
    )


def add_umpire(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Add the plate umpire's pre-game tendency and the starters' border shares (:mod:`src.features.umpire`).

    No-op when ``gold.umpire_game`` or ``gold.starter_edge_share`` is not built. Adds the
    five category indicators, the umpire score, each starter's pre-game border share,
    their gap (home − away) and the score × gap interaction.
    """
    umpire_rows = load_optional_gold_table(
        connection,
        "umpire_game",
        ["game_pk", "umpire_score", "umpire_category"],
        umpire.BUILDER_COMMAND,
    )
    edge_rows = load_optional_gold_table(
        connection,
        "starter_edge_share",
        ["game_pk", "is_home", "edge_share"],
        umpire.BUILDER_COMMAND,
    )
    if umpire_rows is None or edge_rows is None:
        return game_features
    sides = edge_rows.pivot(index="game_pk", columns="is_home", values="edge_share")
    shares = pd.DataFrame(
        {"_home_edge_share": sides.get(True), "_away_edge_share": sides.get(False)}
    ).reset_index()
    game_keys = raw_games[["game_id", "game_pk"]].drop_duplicates(subset=["game_id"])
    rows = (
        game_keys.merge(umpire_rows, on="game_pk", how="left")
        .merge(shares, on="game_pk", how="left")
        .drop(columns="game_pk")
    )
    expected_rows = len(game_features)
    game_features = game_features.merge(rows, on="game_id", how="left")
    assert_no_fan_out(game_features, expected_rows, "umpire")
    inputs = game_features[["umpire_score", "umpire_category"]]
    features = umpire.umpire_features(
        inputs, game_features["_home_edge_share"], game_features["_away_edge_share"]
    )
    game_features = game_features.drop(
        columns=["umpire_score", "umpire_category", "_home_edge_share", "_away_edge_share"]
    )
    game_features = pd.concat([game_features, features], axis=1)
    return _blank_before_season(game_features, list(features.columns), PITCHES_FIRST_SEASON)


def _rolling_platoon_xwoba(
    platoon_games: pd.DataFrame, window: int, finished_later_games: AbstractSet[int] = frozenset()
) -> pd.DataFrame:
    """Each starter's xwOBA allowed vs LHB and vs RHB over his previous ``window`` starts.

    Note: unlike the other starter blocks this window is not reset by season (debt,
    kept to preserve the trained model's features). A start in ``finished_later_games`` keeps
    its slot and adds nothing.
    """
    platoon_games = platoon_games.sort_values(["pitcher", "stand", "game_date"])
    sums = ["sp_xwoba_num", "sp_woba_den"]
    counted = platoon_games[sums].mask(platoon_games["game_pk"].isin(finished_later_games))
    keys = [platoon_games["pitcher"], platoon_games["stand"]]
    rolled = counted.groupby(keys, sort=False, observed=True).transform(
        lambda values: values.rolling(window, min_periods=1).sum().shift(1)
    )
    platoon_games["sp_xwoba_allowed"] = rounded_ratio(rolled["sp_xwoba_num"], rolled["sp_woba_den"])
    by_hand = (
        platoon_games.pivot_table(
            index=["game_pk", "pitcher"], columns="stand", values="sp_xwoba_allowed", observed=True
        )
        .rename(columns={"L": "sp_xwoba_vsL", "R": "sp_xwoba_vsR"})
        .reset_index()
    )
    for column in ("sp_xwoba_vsL", "sp_xwoba_vsR"):
        if column not in by_hand.columns:
            by_hand[column] = np.nan
    return by_hand[["game_pk", "pitcher", "sp_xwoba_vsL", "sp_xwoba_vsR"]]


def add_starter_lineup_matchup(
    game_features: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection,
    window: int = DEFAULT_FEATURE_WINDOWS.starter_window,
    use_gold_cache: bool = True,
    finished_later_games: AbstractSet[int] = frozenset(),
) -> pd.DataFrame:
    """Add each starter's projected xwOBA allowed against the lineup he faces.

    ``projected = xwOBA_vsL · opponent_LHB_share + xwOBA_vsR · (1 − opponent_LHB_share)``.
    Both inputs are lagged. ``sp_matchup_xwOBA_diff`` is away − home, so a positive value
    means the away starter is expected to be hit harder — favouring the home team.
    Requires the ``*_teamLHBfrac_rolling_avg`` columns already on ``game_features``.
    """
    platoon_games = load_or_build_gold_table(
        connection,
        "sp_platoon",
        lambda gold_connection: build_starter_platoon(raw_games, gold_connection),
        depends_on=("silver.pitches", "bronze.mlb_boxscore"),
        use_cache=use_gold_cache,
    )
    by_hand = _rolling_platoon_xwoba(platoon_games, window, finished_later_games)
    game_features = join_starter_features(
        game_features,
        raw_games,
        by_hand,
        "pitcher",
        ["sp_xwoba_vsL", "sp_xwoba_vsR"],
        "SP platoon matchup",
        add_diff=False,
    )
    home_lineup_lhb_share = game_features["home_teamLHBfrac_rolling_avg"]
    away_lineup_lhb_share = game_features["away_teamLHBfrac_rolling_avg"]
    # The home starter faces the away lineup and vice versa.
    game_features["homeSP_proj_xwOBA_vs_lineup"] = (
        game_features["home_sp_xwoba_vsL"] * away_lineup_lhb_share
        + game_features["home_sp_xwoba_vsR"] * (1 - away_lineup_lhb_share)
    ).round(4)
    game_features["awaySP_proj_xwOBA_vs_lineup"] = (
        game_features["away_sp_xwoba_vsL"] * home_lineup_lhb_share
        + game_features["away_sp_xwoba_vsR"] * (1 - home_lineup_lhb_share)
    ).round(4)
    game_features["sp_matchup_xwOBA_diff"] = (
        game_features["awaySP_proj_xwOBA_vs_lineup"] - game_features["homeSP_proj_xwOBA_vs_lineup"]
    ).round(4)
    return game_features


def add_batting_platoon_matchup(
    game_features: pd.DataFrame,
    team_games: pd.DataFrame,
    raw_games: pd.DataFrame,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    """Add each Statcast batting rate matched to the hand of the opposing starter.

    For each metric in :data:`PLATOON_SPLIT_METRICS` the home offense's vs-hand split is
    chosen by the away starter's hand (and vice versa) and differenced into
    ``<metric>_vsSPhand_rolling_avg_diff``. The per-hand columns are intermediates and are
    dropped. When a starter's hand is unknown the matched value is ``NaN``.
    """
    split_metrics = [
        f"{metric}_{hand}" for metric in PLATOON_SPLIT_METRICS for hand in ("vsL", "vsR")
    ]
    game_features = join_team_rolling_metrics(
        game_features, team_games, split_metrics, add_diff=False
    )
    starter_hands = load_starter_hands(raw_games, connection)
    expected_rows = len(game_features)
    game_features = game_features.merge(starter_hands, on="game_id", how="left")
    assert_no_fan_out(game_features, expected_rows, "starter hand")

    away_starter_is_left = game_features["away_sp_throws"].eq("L")
    away_starter_is_right = game_features["away_sp_throws"].eq("R")
    home_starter_is_left = game_features["home_sp_throws"].eq("L")
    home_starter_is_right = game_features["home_sp_throws"].eq("R")
    intermediate_columns: list[str] = []
    for metric in PLATOON_SPLIT_METRICS:
        home_vs_left, home_vs_right = (
            f"home_{metric}_vsL_rolling_avg",
            f"home_{metric}_vsR_rolling_avg",
        )
        away_vs_left, away_vs_right = (
            f"away_{metric}_vsL_rolling_avg",
            f"away_{metric}_vsR_rolling_avg",
        )
        home_matched = np.select(
            [away_starter_is_left, away_starter_is_right],
            [game_features[home_vs_left], game_features[home_vs_right]],
            default=np.nan,
        )
        away_matched = np.select(
            [home_starter_is_left, home_starter_is_right],
            [game_features[away_vs_left], game_features[away_vs_right]],
            default=np.nan,
        )
        game_features[f"{metric}_vsSPhand_rolling_avg_diff"] = np.round(
            home_matched - away_matched, 4
        )
        intermediate_columns += [home_vs_left, home_vs_right, away_vs_left, away_vs_right]
    return game_features.drop(columns=[*intermediate_columns, "home_sp_throws", "away_sp_throws"])


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_game_features(
    windows: FeatureWindowSettings = DEFAULT_FEATURE_WINDOWS,
    connection: duckdb.DuckDBPyConnection | None = None,
    use_gold_cache: bool = True,
) -> FeatureArtifacts:
    """Run the full feature pipeline.

    Args:
        windows: Rolling-window lengths.
        connection: Warehouse connection to reuse (DuckDB refuses a second handle to an
            open file with a different configuration). ``None`` opens the warehouse.
        use_gold_cache: Read the lazily materialised gold aggregates when current.

    Returns:
        The game features plus the intermediate raw-game and team-game frames.
    """
    if connection is None:
        from src.warehouse.warehouse import connect

        with connect() as owned_connection:
            return build_game_features(windows, owned_connection, use_gold_cache)

    raw_games, team_game_statcast = load_raw_games(connection)
    late = load_finished_later(connection)
    team_games = build_team_games(raw_games, team_game_statcast, connection, use_gold_cache)
    rolled_team_games = add_team_rolling_features(team_games, windows.team_window, late)

    game_features = join_team_rolling_metrics(
        raw_games.copy(), rolled_team_games, ROLLING_TEAM_METRICS
    )
    game_features = add_rest_days(game_features, team_games, windows.rest_windows)
    game_features = add_starter_rest_days(game_features, raw_games)
    game_features = add_pythagorean_win_percentage(
        game_features, raw_games, windows.pythagorean_window, late
    )
    game_features = add_bullpen_usage(game_features, team_games, windows.bullpen_windows, late)
    game_features = add_starter_statcast(
        game_features, raw_games, connection, windows.starter_window, use_gold_cache, late
    )
    game_features = add_starter_stuff_plus(game_features, raw_games, connection)
    game_features = add_starter_tunneling(game_features, raw_games, connection)
    game_features = add_starter_lineup_matchup(
        game_features, raw_games, connection, windows.starter_window, use_gold_cache, late
    )
    game_features = add_batting_platoon_matchup(
        game_features, rolled_team_games, raw_games, connection
    )
    game_features = add_lineup_swing_decision(game_features, raw_games, connection)
    game_features = add_team_strength(game_features, raw_games, connection)
    game_features = add_weather(game_features, raw_games, connection)
    game_features = add_umpire(game_features, raw_games, connection)
    return FeatureArtifacts(game_features=game_features, raw_games=raw_games, team_games=team_games)


# ---------------------------------------------------------------------------
# Lazy module attributes for notebooks (PEP 562)
# ---------------------------------------------------------------------------
_cached_artifacts: list[FeatureArtifacts] = []
_LAZY_ATTRIBUTES: Final[tuple[str, ...]] = ("game_features", "raw_games", "team_games")


def get_feature_artifacts(refresh: bool = False) -> FeatureArtifacts:
    """Build the feature artifacts once per process and return the cached result."""
    if refresh or not _cached_artifacts:
        _cached_artifacts.clear()
        _cached_artifacts.append(build_game_features())
    return _cached_artifacts[0]


def __getattr__(name: str) -> pd.DataFrame:
    """Build the pipeline on first access to ``game_features`` / ``raw_games`` / ``team_games``."""
    if name in _LAZY_ATTRIBUTES:
        artifacts = get_feature_artifacts()
        frame: pd.DataFrame = getattr(artifacts, name)
        return frame
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *_LAZY_ATTRIBUTES])
