"""Warehouse table contracts: which tables and views exist and what each must satisfy.

In plain words: the rules every table must obey, such as "each game appears once", and the check
that they hold.

``python -m src.warehouse.warehouse --validate`` runs :func:`validate_warehouse` over
:data:`WAREHOUSE_CONTRACTS` and :data:`META_CONTRACTS`. A contract names a table, the columns that
identify one row (its grain, the primary key), and the columns that point at another table (its
foreign keys). A table in the warehouse with no contract is reported too, so the list cannot fall
behind the tables.

Primary keys are real DuckDB constraints, added by :mod:`src.warehouse.keys` after each build,
unless the contract says why not. Foreign keys are checked here instead of by DuckDB: it refuses to
replace a table that an enforced foreign key points at, and every rebuild replaces
``silver.games``. Only the append-only run tables of ``meta`` have enforced ones.

The contracts live here, apart from the module that builds the silver tables, so adding or
changing one does not change the fingerprint of any table (see "Freshness semantics" in the README).
A new table needs a contract in the same change that builds it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.core.sql_helpers import SqlText, fetch_count, table_exists
from src.warehouse.warehouse_meta import list_warehouse_tables

logger = get_logger(__name__)

UNCONTRACTED_DETAIL: Final[str] = "not in WAREHOUSE_CONTRACTS"
"""The detail of the issue reported for a table that has no contract."""


class ParentKey(BaseModel):
    """A column that other tables' foreign keys point at."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    column: str
    advisory: bool = False
    """A value missing from the parent is a warning, not a failure."""
    enforced: bool = False
    """DuckDB itself enforces references to this parent: only for a parent never replaced."""


class ForeignKey(BaseModel):
    """A column whose values, when present, must exist in its parent."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    column: str
    parent: ParentKey


GAME: Final[ParentKey] = ParentKey(table="silver.games", column="game_pk")
TEAM: Final[ParentKey] = ParentKey(table="silver.teams", column="team_id")
"""``team_id`` repeats in ``silver.teams`` (one row per franchise name), so it is no unique key."""
PLAYER: Final[ParentKey] = ParentKey(table="silver.player_xwalk", column="mlbam_id", advisory=True)
"""Advisory: the daily update does not refresh the player register, so a debut is missing at first."""
RETRO_GAME: Final[ParentKey] = ParentKey(table="bronze.retro_games", column="retrosheet_game_id")
PARK: Final[ParentKey] = ParentKey(table="bronze.retro_parks", column="park_id")
ODDS_EVENT: Final[ParentKey] = ParentKey(table="silver.odds_api_event_games", column="event_id")

LARGE: Final[str] = "millions of rows: the index would cost hundreds of MB and seconds per build"
UNRECORDED: Final[str] = (
    "the platinum step replaces it without recording a build, which adds the key"
)
EMPTY_KEY_VALUES: Final[str] = "a key column is empty in some rows, which a primary key forbids"


class TableContract(BaseModel):
    """A documented warehouse table or view, its uniqueness grain and its foreign keys."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    grain: tuple[str, ...] = ()
    game_key: str | None = None
    """Column that must be filled in and resolve to ``silver.games.game_pk``."""
    foreign_keys: tuple[ForeignKey, ...] = ()
    """Other columns that must resolve to a parent table; an empty value is allowed."""
    unenforced: str | None = None
    """Why the grain is checked by ``--validate`` only, with no primary key in DuckDB."""
    optional: bool = False
    """The table is created on first use, so its absence is not an issue."""

    @property
    def primary_key(self) -> tuple[str, ...]:
        """The columns DuckDB must enforce as the primary key (empty: none)."""
        return () if self.unenforced else self.grain


class ValidationIssue(BaseModel):
    """One problem found by :func:`validate_warehouse`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    check: str
    detail: str
    blocking: bool = True
    """False for a warning, which does not fail the validation."""


def _contract(
    table: str,
    grain: str = "",
    game_key: str | None = None,
    references: Mapping[str, ParentKey] | None = None,
    unenforced: str | None = None,
    optional: bool = False,
) -> TableContract:
    columns = tuple(column.strip() for column in grain.split(",") if column.strip())
    return TableContract(
        table=table,
        grain=columns,
        game_key=game_key,
        foreign_keys=tuple(
            ForeignKey(column=column, parent=parent)
            for column, parent in (references or {}).items()
        ),
        unenforced=unenforced,
        optional=optional,
    )


# These tables have a weaker contract on purpose, each a verified exception of the 2026-11-28 and
# 2027-01-01 audits:
# * the Odds API tables, MLB schedules and raw Statcast hold postseason, exhibition or unplayed games
#   too, so they have no game key (raw Statcast also has players outside the crosswalk);
# * `bronze.asos_observations` has 332 repeated station-times (audit finding L1) and
#   `bronze.retro_substitutions` 20 repeated entries, so they have no grain;
# * `fielder_defense_game` and the prop prices have empty grain columns for non-starters and
#   yes/no markets, which count as equal values when rows are grouped;
# * `bronze.mlb_pbp_events` names umpires and coaches as players in substitutions and ejections, so
#   only its `replaced_player_id` is a player reference.
WAREHOUSE_CONTRACTS: Final[tuple[TableContract, ...]] = (
    _contract(
        "bronze.mlb_boxscore",
        "game_pk",
        references={"awaySP_ID": PLAYER, "away_id": TEAM, "homeSP_ID": PLAYER, "home_id": TEAM},
    ),
    _contract(
        "bronze.mlb_lineups",
        "game_pk, team_side, batting_order",
        game_key="game_pk",
        references={"mlbam_id": PLAYER},
    ),
    _contract(
        "bronze.mlb_pbp_plays",
        "game_pk, at_bat_index",
        game_key="game_pk",
        references={"batter_id": PLAYER, "pitcher_id": PLAYER},
        unenforced=LARGE,
    ),
    _contract(
        "bronze.mlb_pbp_events",
        "game_pk, at_bat_index, event_index",
        game_key="game_pk",
        references={"replaced_player_id": PLAYER},
        unenforced=LARGE,
    ),
    _contract(
        "bronze.mlb_pbp_runners",
        "game_pk, at_bat_index, runner_index",
        game_key="game_pk",
        references={"responsible_pitcher_id": PLAYER, "runner_id": PLAYER},
        unenforced=LARGE,
    ),
    _contract(
        "bronze.mlb_pbp_credits",
        "game_pk, at_bat_index, runner_index, credit_index",
        game_key="game_pk",
        references={"player_id": PLAYER},
        unenforced=LARGE,
    ),
    _contract("bronze.statcast_pitches", "game_pk, at_bat_number, pitch_number", unenforced=LARGE),
    _contract("bronze.chadwick_register", "key_uuid"),
    _contract("bronze.retro_games", "retrosheet_game_id", references={"park_id": PARK}),
    _contract(
        "bronze.retro_batting",
        "retrosheet_game_id, team_side",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract(
        "bronze.retro_fielding",
        "retrosheet_game_id, team_side",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract(
        "bronze.retro_pitching",
        "retrosheet_game_id, team_side",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract(
        "bronze.retro_game_info",
        "retrosheet_game_id",
        references={"park_id": PARK, "retrosheet_game_id": RETRO_GAME},
    ),
    _contract(
        "bronze.retro_lineups",
        "retrosheet_game_id, team_side, batting_order",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract("bronze.retro_parks", "park_id"),
    _contract(
        "bronze.retro_umpires",
        "retrosheet_game_id, position",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract(
        "bronze.retro_events",
        "retrosheet_game_id, event_number",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract(
        "bronze.retro_event_starts",
        "retrosheet_game_id, team, player_id, position",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract("bronze.retro_substitutions", references={"retrosheet_game_id": RETRO_GAME}),
    _contract(
        "bronze.retro_weather", "retrosheet_game_id", references={"retrosheet_game_id": RETRO_GAME}
    ),
    _contract("silver.games", "game_pk", references={"away_team_id": TEAM, "home_team_id": TEAM}),
    _contract("silver.teams", "team_id, team_name"),
    _contract(
        "silver.team_game",
        "game_pk, team_id",
        game_key="game_pk",
        references={"opponent_id": TEAM, "team_id": TEAM},
    ),
    _contract(
        "silver.game_boxscore",
        "game_pk",
        game_key="game_pk",
        references={"awaySP_ID": PLAYER, "homeSP_ID": PLAYER},
    ),
    _contract(
        "silver.pitches",
        "game_pk, at_bat_number, pitch_number",
        game_key="game_pk",
        references={"batter": PLAYER, "pitcher": PLAYER},
    ),
    _contract(
        "silver.game_crosswalk",
        "retrosheet_game_id",
        references={"mlb_gamepk": GAME, "retrosheet_game_id": RETRO_GAME},
    ),
    _contract("silver.player_xwalk", "mlbam_id"),
    _contract(
        "silver.lineup_actual",
        "game_pk, team_side, batting_order",
        game_key="game_pk",
        references={"mlbam_id": PLAYER},
    ),
    _contract("silver.odds_book_lines", "game_date, start_utc, home_team, away_team, sportsbook"),
    _contract("gold.team_game_statcast", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.team_batting_statcast", "game_pk, bat_is_home", game_key="game_pk"),
    _contract(
        "gold.sp_game_statcast",
        "game_pk, pitcher",
        game_key="game_pk",
        references={"pitcher": PLAYER},
    ),
    _contract(
        "gold.sp_platoon",
        "game_pk, pitcher, stand",
        game_key="game_pk",
        references={"pitcher": PLAYER},
    ),
    _contract(
        "gold.batter_game_stats",
        "mlbam_id, game_pk",
        game_key="game_pk",
        references={"mlbam_id": PLAYER},
    ),
    _contract(
        "gold.pitcher_game_stats",
        "mlbam_id, game_pk",
        game_key="game_pk",
        references={"mlbam_id": PLAYER},
    ),
    _contract(
        "gold.bullpen_game_stats",
        "team_id, game_pk",
        game_key="game_pk",
        references={"team_id": TEAM},
    ),
    _contract(
        "gold.pitcher_game_plus",
        "pitcher_id, game_pk",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "gold.pitcher_rolling_plus_metrics",
        "pitcher_id, game_pk",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "gold.pitch_tunnel_game",
        "pitcher_id, game_pk",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "gold.pitch_tunnel_rolling",
        "pitcher_id, game_pk",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "gold.swing_decision_game",
        "batter_id, game_pk",
        game_key="game_pk",
        references={"batter_id": PLAYER},
    ),
    _contract(
        "gold.swing_decision_rolling",
        "batter_id, game_pk",
        game_key="game_pk",
        references={"batter_id": PLAYER},
    ),
    _contract("gold.swing_decision_lineup", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.odds_by_game", "game_date, start_utc, away_code, home_code"),
    _contract("gold.team_strength", "game_pk", game_key="game_pk"),
    _contract(
        "gold.game_weather",
        "game_pk",
        game_key="game_pk",
        references={"retrosheet_game_id": RETRO_GAME},
    ),
    _contract("gold.umpire_game", "game_pk", game_key="game_pk"),
    _contract(
        "gold.starter_edge_share",
        "game_pk, is_home",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "platinum.game_features",
        "game_pk",
        game_key="game_pk",
        references={"awaySP_ID": PLAYER, "away_id": TEAM, "homeSP_ID": PLAYER, "home_id": TEAM},
    ),
    _contract("platinum.lineup_features", "game_pk", game_key="game_pk"),
    _contract("platinum.game_odds", "gamePk", game_key="gamePk"),
    _contract("platinum.training_features"),
    _contract("platinum.training_labels"),
    _contract("platinum.training_set"),
    _contract("platinum.inference_set"),
    _contract("platinum.training_set_lineup"),
    _contract("platinum.inference_set_lineup"),
    _contract("bronze.asos_observations"),
    _contract("bronze.mlb_first_pitch", "game_pk, local_date, scheduled_ts"),
    _contract("bronze.mlb_schedule_games", "game_pk, local_date"),
    _contract(
        "bronze.mlb_schedule_info",
        "game_pk",
        references={"away_team_id": TEAM, "home_team_id": TEAM},
    ),
    _contract(
        "bronze.odds_api_pitcher_prop_snapshots",
        "event_id, offset_minutes",
        references={"event_id": ODDS_EVENT},
    ),
    _contract("bronze.odds_api_snapshots", "requested_ts"),
    _contract("bronze.odds_api_spread_total_snapshots", "requested_ts"),
    _contract(
        "bronze.savant_pop_time",
        "season, catcher_id",
        references={"catcher_id": PLAYER, "team_id": TEAM},
    ),
    _contract("bronze.savant_arm_strength", "season, player_id", references={"player_id": PLAYER}),
    _contract(
        "bronze.savant_baserunning_run_value", "season, player_id", references={"player_id": PLAYER}
    ),
    _contract(
        "bronze.savant_batter_percentiles", "season, player_id", references={"player_id": PLAYER}
    ),
    _contract(
        "bronze.savant_batting_run_value",
        "season, player_id",
        references={"player_id": PLAYER, "team_id": TEAM},
    ),
    _contract(
        "bronze.savant_fielding_run_value", "season, player_id", references={"player_id": PLAYER}
    ),
    _contract(
        "bronze.savant_outs_above_average",
        "season, player_id, position",
        references={"player_id": PLAYER},
    ),
    _contract(
        "bronze.savant_pitch_arsenal_run_value",
        "season, player_id, pitch_type",
        references={"player_id": PLAYER},
    ),
    _contract(
        "bronze.savant_pitcher_percentiles", "season, player_id", references={"player_id": PLAYER}
    ),
    _contract(
        "bronze.savant_pitching_run_value",
        "season, player_id",
        references={"player_id": PLAYER, "team_id": TEAM},
    ),
    _contract(
        "bronze.savant_sprint_speed",
        "season, player_id",
        references={"player_id": PLAYER, "team_id": TEAM},
    ),
    _contract("silver.finished_later", "game_pk", game_key="game_pk"),
    _contract(
        "silver.odds_api_close_h2h", "game_pk, bookmaker_key", references={"event_id": ODDS_EVENT}
    ),
    _contract(
        "silver.odds_api_close_spreads",
        "game_pk, bookmaker_key",
        references={"event_id": ODDS_EVENT},
    ),
    _contract(
        "silver.odds_api_close_totals",
        "game_pk, bookmaker_key",
        references={"event_id": ODDS_EVENT},
    ),
    _contract("silver.odds_api_event_games", "event_id"),
    _contract(
        "silver.odds_api_events",
        "requested_ts, event_id, copy_no",
        references={"event_id": ODDS_EVENT},
    ),
    _contract(
        "silver.odds_api_h2h_prices",
        "requested_ts, event_id, copy_no, bookmaker_key, outcome_side",
        references={"event_id": ODDS_EVENT},
        unenforced=LARGE,
    ),
    _contract(
        "silver.odds_api_pitcher_prop_players",
        "game_pk, player_name",
        references={"mlbam_id": PLAYER, "team_id": TEAM},
    ),
    _contract(
        "silver.odds_api_pitcher_prop_prices",
        "event_id, offset_minutes, bookmaker_key, market_key, player_name, outcome_name, point, line_copy",
        references={"event_id": ODDS_EVENT},
        unenforced=EMPTY_KEY_VALUES,
    ),
    _contract(
        "silver.odds_api_spread_total_events",
        "requested_ts, event_id, copy_no",
        references={"event_id": ODDS_EVENT},
    ),
    _contract(
        "silver.odds_api_spread_total_prices",
        "requested_ts, event_id, copy_no, bookmaker_key, market_key, outcome_side, point",
        references={"event_id": ODDS_EVENT},
        unenforced=LARGE,
    ),
    _contract("silver.odds_spread_lines", "game_date, start_utc, home_team, away_team, sportsbook"),
    _contract("silver.odds_total_lines", "game_date, start_utc, home_team, away_team, sportsbook"),
    _contract("gold.air_weather", "game_pk", game_key="game_pk"),
    _contract("gold.batter_card", "season, player_id, stat", references={"player_id": PLAYER}),
    _contract(
        "gold.batter_card_splits",
        "season, player_id, pitcher_hand, stat",
        references={"player_id": PLAYER},
    ),
    _contract("gold.batter_season_stats", "season, player_id", references={"player_id": PLAYER}),
    _contract(
        "gold.batter_pitch_seen_prior",
        "batter, game_pk",
        game_key="game_pk",
        references={"batter": PLAYER},
    ),
    _contract(
        "gold.batter_swing_game",
        "mlbam_id, game_pk",
        game_key="game_pk",
        references={"mlbam_id": PLAYER},
    ),
    _contract(
        "gold.bullpen_availability",
        "game_pk, is_home",
        game_key="game_pk",
        references={"team_id": TEAM},
    ),
    _contract(
        "gold.catcher_framing_game",
        "game_pk, is_home, catcher_id",
        game_key="game_pk",
        references={"catcher_id": PLAYER},
    ),
    _contract(
        "gold.defense_game",
        "game_pk, is_home",
        game_key="game_pk",
        references={"catcher_id": PLAYER, "team_id": TEAM},
    ),
    _contract(
        "gold.fielder_defense_game",
        "game_pk, is_home, fielder_id, fielding_pos",
        game_key="game_pk",
        references={"fielder_id": PLAYER},
        unenforced=EMPTY_KEY_VALUES,
    ),
    _contract("gold.fielding_responsibility", "bb_type, angle_bin, position"),
    _contract("gold.game_setting", "game_pk", game_key="game_pk"),
    _contract("gold.lineup_context", "game_pk", game_key="game_pk"),
    _contract("gold.lineup_swing_matchup", "game_pk", game_key="game_pk"),
    _contract(
        "gold.odds_api_close_by_game",
        "game_pk",
        references={
            "h2h_event_id": ODDS_EVENT,
            "spread_event_id": ODDS_EVENT,
            "total_event_id": ODDS_EVENT,
        },
    ),
    _contract("gold.odds_spread_by_game", "game_date, start_utc, home_code, away_code"),
    _contract("gold.odds_total_by_game", "game_date, start_utc, home_code, away_code"),
    _contract("gold.park_ball", "game_pk", game_key="game_pk"),
    _contract(
        "gold.pitch_sequence",
        "game_pk, at_bat_number, pitch_number",
        game_key="game_pk",
        references={"batter": PLAYER, "pitcher": PLAYER},
        unenforced=LARGE,
    ),
    _contract(
        "gold.pitcher_appearance",
        "game_pk, pitcher_id",
        game_key="game_pk",
        references={"pitcher_id": PLAYER, "team_id": TEAM},
    ),
    _contract("gold.pitcher_card", "season, player_id, stat", references={"player_id": PLAYER}),
    _contract(
        "gold.pitcher_card_splits",
        "season, player_id, batter_side, stat",
        references={"player_id": PLAYER},
    ),
    _contract("gold.pitcher_season_stats", "season, player_id", references={"player_id": PLAYER}),
    _contract(
        "gold.pitcher_pitch_mix_prior",
        "pitcher, game_pk",
        game_key="game_pk",
        references={"pitcher": PLAYER},
    ),
    _contract(
        "gold.pitcher_pitch_usage",
        "season, player_id, pitch_type, batter_side",
        references={"player_id": PLAYER},
    ),
    _contract("gold.platoon_corrected_inputs", "game_pk", game_key="game_pk"),
    _contract("gold.platoon_game", "game_pk, is_home", game_key="game_pk"),
    _contract(
        "gold.platoon_game_splits",
        "game_pk, player_id, role, own_side, opponent_hand",
        game_key="game_pk",
        references={"player_id": PLAYER},
    ),
    _contract(
        "gold.platoon_player_game",
        "game_pk, player_id, role",
        game_key="game_pk",
        references={"player_id": PLAYER},
    ),
    _contract(
        "gold.reliever_availability",
        "game_pk, team_id, pitcher_id",
        game_key="game_pk",
        references={"pitcher_id": PLAYER, "team_id": TEAM},
    ),
    _contract("gold.reliever_rest_effect", "yesterday_bucket, pitched_two_days_ago"),
    _contract("gold.schedule_travel", "game_pk", game_key="game_pk"),
    _contract("gold.starter_extras", "game_pk", game_key="game_pk"),
    _contract(
        "gold.starter_pitch_mix",
        "game_pk, is_home",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "gold.strikeout_context_inputs",
        "game_pk, pitcher_id",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "gold.strikeout_matchup_inputs",
        "game_pk, pitcher_id",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract(
        "gold.strikeout_pitch_inputs",
        "game_pk, pitcher_id",
        game_key="game_pk",
        references={"pitcher_id": PLAYER},
    ),
    _contract("gold.strikeout_umpire_inputs", "game_pk", game_key="game_pk"),
    _contract("gold.team_roles", "game_pk", game_key="game_pk"),
    _contract(
        "gold.team_timing", "game_pk, is_home", game_key="game_pk", references={"team_id": TEAM}
    ),
    _contract("gold.timing_windows", "context"),
    _contract("platinum.game_spread_total", "gamePk", game_key="gamePk"),
)


def _run_tables(family: str, prediction_key: str = "game_pk") -> tuple[TableContract, ...]:
    """Contracts of one model family's saved models and walk-forward runs in ``meta``."""
    run = ParentKey(table=f"meta.{family}_runs", column="run_id", enforced=True)
    players = {"pitcher_id": PLAYER} if "pitcher_id" in prediction_key else {}
    return (
        _contract(f"meta.{family}_artifacts", "artifact_id", optional=True),
        _contract(run.table, "run_id", optional=True),
        _contract(
            f"meta.{family}_run_seasons",
            "run_id, season",
            references={"run_id": run},
            optional=True,
        ),
        _contract(
            f"meta.{family}_run_predictions",
            f"run_id, {prediction_key}",
            game_key="game_pk",
            references={"run_id": run, **players},
            optional=True,
        ),
    )


NEXT_PITCH_RUN: Final[ParentKey] = ParentKey(
    table="meta.next_pitch_runs", column="run_id", enforced=True
)

# `dq_results`, `ingest_log` and `pipeline_run` are logs: rows are only added, and nothing identifies one.
META_CONTRACTS: Final[tuple[TableContract, ...]] = (
    _contract("meta.build_state", "table_name", optional=True),
    _contract("meta.feature_columns", "column_name", unenforced=UNRECORDED, optional=True),
    _contract("meta.model_experiments", "experiment_id, period", optional=True),
    *_run_tables("model"),
    *_run_tables("total_model"),
    *_run_tables("spread_model"),
    *_run_tables("strikeout_model", "game_pk, pitcher_id"),
    _contract("meta.next_pitch_runs", "run_id", optional=True),
    _contract(
        "meta.next_pitch_seasons",
        "run_id, model, season",
        references={"run_id": NEXT_PITCH_RUN},
        optional=True,
    ),
    _contract(
        "meta.next_pitch_predictions",
        "run_id, model, game_pk, at_bat_number, pitch_number",
        game_key="game_pk",
        references={
            "run_id": NEXT_PITCH_RUN.model_copy(update={"enforced": False}),
            "pitcher": PLAYER,
        },
        unenforced=LARGE,
        optional=True,
    ),
)
"""The ``meta`` tables with a key. They hold records, not data, so they are no data layer."""


def _count_issue(
    connection: duckdb.DuckDBPyConnection,
    contract: TableContract,
    check: str,
    query: SqlText,
    detail: str,
    blocking: bool = True,
) -> list[ValidationIssue]:
    """An issue saying ``<count> <detail>`` if ``query`` counts anything, else nothing."""
    count = fetch_count(connection, query)
    if not count:
        return []
    return [
        ValidationIssue(
            table=contract.table, check=check, detail=f"{count} {detail}", blocking=blocking
        )
    ]


def missing_columns(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> frozenset[str]:
    """Columns the contract names that the table or view does not have."""
    rows = connection.execute(f"DESCRIBE {contract.table}").fetchall()
    named = {*contract.grain, *(key.column for key in contract.foreign_keys)}
    if contract.game_key:
        named.add(contract.game_key)
    return frozenset(named - {row[0] for row in rows})


def _grain_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    """Repeated keys, and empty key values unless the contract allows them."""
    grain = ", ".join(contract.grain)
    issues = _count_issue(
        connection,
        contract,
        "grain",
        f"SELECT count(*) FROM (SELECT {grain} FROM {contract.table} GROUP BY ALL HAVING count(*) > 1)",
        f"duplicate ({grain})",
    )
    if contract.unenforced == EMPTY_KEY_VALUES:
        return issues
    empty = " OR ".join(f"{column} IS NULL" for column in contract.grain)
    return issues + _count_issue(
        connection,
        contract,
        "grain",
        f"SELECT count(*) FROM {contract.table} WHERE {empty}",
        f"rows with an empty ({grain})",
    )


def _foreign_key_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    """Values missing from the parent table, and rows with no game where one is required."""
    issues: list[ValidationIssue] = []
    foreign_keys = contract.foreign_keys
    if contract.game_key:
        foreign_keys = (ForeignKey(column=contract.game_key, parent=GAME), *foreign_keys)
        issues += _count_issue(
            connection,
            contract,
            "game_key",
            f"SELECT count(*) FROM {contract.table} WHERE {contract.game_key} IS NULL",
            "rows with no game key",
        )
    for key in foreign_keys:
        is_game_key = key.column == contract.game_key
        issues += _count_issue(
            connection,
            contract,
            "game_key" if is_game_key else "foreign_key",
            f"SELECT count(*) FROM {contract.table} AS child ANTI JOIN {key.parent.table} AS parent "
            f"ON child.{key.column} = parent.{key.parent.column} WHERE child.{key.column} IS NOT NULL",
            f"rows not in {key.parent.table}" + ("" if is_game_key else f" ({key.column})"),
            blocking=not key.parent.advisory,
        )
    return issues


def enforced_keys(
    connection: duckdb.DuckDBPyConnection, table: str, kind: Literal["PRIMARY KEY", "FOREIGN KEY"]
) -> frozenset[str]:
    """The columns of ``table`` in a primary or foreign key that DuckDB itself enforces."""
    rows = connection.execute(
        "SELECT unnest(constraint_column_names) FROM duckdb_constraints() "
        "WHERE database_name = current_database() AND schema_name || '.' || table_name = ? "
        "AND constraint_type = ?",
        [table, kind],
    ).fetchall()
    return frozenset(row[0] for row in rows)


def missing_foreign_keys(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ForeignKey]:
    """The contract's foreign keys that DuckDB should enforce and does not."""
    wanted = [key for key in contract.foreign_keys if key.parent.enforced]
    if not wanted:
        return []
    present = enforced_keys(connection, contract.table, "FOREIGN KEY")
    return [key for key in wanted if key.column not in present]


def primary_key_is_missing(connection: duckdb.DuckDBPyConnection, contract: TableContract) -> bool:
    """Whether DuckDB does not enforce the contract's primary key."""
    wanted = frozenset(contract.primary_key)
    return bool(wanted) and enforced_keys(connection, contract.table, "PRIMARY KEY") != wanted


def _constraint_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    """Keys the contract wants in DuckDB and the table does not have."""
    missing = [f"FOREIGN KEY ({key.column})" for key in missing_foreign_keys(connection, contract)]
    if primary_key_is_missing(connection, contract):
        missing.append(f"PRIMARY KEY ({', '.join(contract.primary_key)})")
    return [
        ValidationIssue(
            table=contract.table,
            check="constraint",
            detail=f"no {name}: run python -m src.warehouse.keys --apply",
        )
        for name in missing
    ]


def _contract_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    schema, table_name = contract.table.split(".")
    if not table_exists(connection, schema, table_name):
        missing = ValidationIssue(table=contract.table, check="exists", detail="missing")
        return [] if contract.optional else [missing]
    try:
        connection.execute(f"SELECT * FROM {contract.table} LIMIT 0").fetchall()
    except duckdb.Error as error:
        return [
            ValidationIssue(table=contract.table, check="binds", detail=str(error).splitlines()[0])
        ]
    if absent := missing_columns(connection, contract):
        detail = f"no column {', '.join(sorted(absent))}"
        return [ValidationIssue(table=contract.table, check="columns", detail=detail)]
    return [
        *(_grain_issues(connection, contract) if contract.grain else ()),
        *_foreign_key_issues(connection, contract),
        *_constraint_issues(connection, contract),
    ]


def validate_warehouse(
    connection: duckdb.DuckDBPyConnection,
    contracts: tuple[TableContract, ...] = (*WAREHOUSE_CONTRACTS, *META_CONTRACTS),
) -> list[ValidationIssue]:
    """Check every documented table and view: existence, binding, keys and references.

    Tables present in the warehouse but not documented in ``contracts`` are reported too, so the
    documentation cannot silently fall behind. Warnings (issues that are not ``blocking``) are
    logged, not returned, so a debut missing from the player register does not fail the daily update.

    Args:
        connection: A warehouse connection (read-only is enough).
        contracts: The contracts to check.
    """
    issues = [issue for contract in contracts for issue in _contract_issues(connection, contract)]
    documented = {contract.table for contract in contracts}
    issues += [
        ValidationIssue(table=table, check="documented", detail=UNCONTRACTED_DETAIL)
        for table in list_warehouse_tables(connection)
        if table not in documented
    ]
    for issue in issues:
        if not issue.blocking:
            logger.warning("  [%s] %s: %s (warning)", issue.check, issue.table, issue.detail)
    return [issue for issue in issues if issue.blocking]
