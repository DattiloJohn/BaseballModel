"""Warehouse table contracts: which tables and views exist and what each must satisfy.

In plain words: the rules every table must obey, such as "each game appears once", and the check
that they hold.

``python -m src.warehouse.warehouse --validate`` runs :func:`validate_warehouse` over
:data:`WAREHOUSE_CONTRACTS`. A contract names a table, the columns that identify one row (its
grain) and, for a table of games, the column that must point at ``silver.games``. A table in the
warehouse with no contract is reported too, so the list cannot fall behind the tables.

The contracts live here, apart from the module that builds the silver tables, so adding or
changing one does not change the fingerprint of any table (see "Freshness semantics" in the README).
A new table needs a contract in the same change that builds it.
"""

from __future__ import annotations

from typing import Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import fetch_count, table_exists
from src.warehouse.warehouse_meta import list_warehouse_tables

UNCONTRACTED_DETAIL: Final[str] = "not in WAREHOUSE_CONTRACTS"
"""The detail of the issue reported for a table that has no contract."""


class TableContract(BaseModel):
    """A documented warehouse table or view and its uniqueness grain."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    kind: Literal["table", "view"] = "table"
    grain: tuple[str, ...] = ()
    game_key: str | None = None
    """Column that must resolve to ``silver.games.game_pk``."""


class ValidationIssue(BaseModel):
    """One problem found by :func:`validate_warehouse`."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    table: str
    check: str
    detail: str


def _contract(table: str, grain: str = "", game_key: str | None = None) -> TableContract:
    columns = tuple(column.strip() for column in grain.split(",") if column.strip())
    return TableContract(table=table, grain=columns, game_key=game_key)


# Three groups of tables have a weaker contract on purpose, each a verified exception of the
# 2026-11-28 data-quality audit:
# * the Odds API tables hold postseason and unplayed games too, so they have no game key;
# * `bronze.asos_observations` has 332 repeated station-times (audit finding L1), so it has no grain;
# * `fielder_defense_game` and the prop prices have empty grain columns for non-starters and
#   yes/no markets, which count as equal values when rows are grouped.
WAREHOUSE_CONTRACTS: Final[tuple[TableContract, ...]] = (
    _contract("bronze.mlb_boxscore", "game_pk"),
    _contract("bronze.mlb_lineups", "game_pk, team_side, batting_order", game_key="game_pk"),
    _contract("bronze.mlb_pbp_plays", "game_pk, at_bat_index", game_key="game_pk"),
    _contract("bronze.mlb_pbp_events", "game_pk, at_bat_index, event_index", game_key="game_pk"),
    _contract("bronze.mlb_pbp_runners", "game_pk, at_bat_index, runner_index", game_key="game_pk"),
    _contract(
        "bronze.mlb_pbp_credits",
        "game_pk, at_bat_index, runner_index, credit_index",
        game_key="game_pk",
    ),
    _contract("bronze.statcast_pitches", "game_pk, at_bat_number, pitch_number"),
    _contract("bronze.chadwick_register", "key_uuid"),
    _contract("bronze.retro_games", "retrosheet_game_id"),
    _contract("bronze.retro_batting"),
    _contract("bronze.retro_fielding"),
    _contract("bronze.retro_pitching"),
    _contract("bronze.retro_game_info"),
    _contract("bronze.retro_lineups"),
    _contract("bronze.retro_parks"),
    _contract("bronze.retro_umpires"),
    _contract("bronze.retro_events"),
    _contract("bronze.retro_event_starts"),
    _contract("bronze.retro_substitutions"),
    _contract("bronze.retro_weather"),
    _contract("silver.games", "game_pk"),
    _contract("silver.teams", "team_id, team_name"),
    _contract("silver.team_game", "game_pk, team_id", game_key="game_pk"),
    _contract("silver.game_boxscore", "game_pk", game_key="game_pk"),
    _contract("silver.pitches", "game_pk, at_bat_number, pitch_number", game_key="game_pk"),
    _contract("silver.game_crosswalk", "retrosheet_game_id"),
    _contract("silver.player_xwalk", "mlbam_id"),
    _contract("silver.lineup_actual", "game_pk, team_side, batting_order", game_key="game_pk"),
    _contract("silver.odds_book_lines", "game_date, start_utc, home_team, away_team, sportsbook"),
    _contract("gold.team_game_statcast", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.team_batting_statcast", "game_pk, bat_is_home", game_key="game_pk"),
    _contract("gold.sp_game_statcast", "game_pk, pitcher", game_key="game_pk"),
    _contract("gold.sp_platoon", "game_pk, pitcher, stand", game_key="game_pk"),
    _contract("gold.batter_game_stats", "mlbam_id, game_pk", game_key="game_pk"),
    _contract("gold.pitcher_game_stats", "mlbam_id, game_pk", game_key="game_pk"),
    _contract("gold.bullpen_game_stats", "team_id, game_pk", game_key="game_pk"),
    _contract("gold.pitcher_game_plus", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.pitcher_rolling_plus_metrics", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.pitch_tunnel_game", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.pitch_tunnel_rolling", "pitcher_id, game_pk", game_key="game_pk"),
    _contract("gold.swing_decision_game", "batter_id, game_pk", game_key="game_pk"),
    _contract("gold.swing_decision_rolling", "batter_id, game_pk", game_key="game_pk"),
    _contract("gold.swing_decision_lineup", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.odds_by_game", "game_date, start_utc, away_code, home_code"),
    _contract("gold.team_strength", "game_pk", game_key="game_pk"),
    _contract("gold.game_weather", "game_pk", game_key="game_pk"),
    _contract("gold.umpire_game", "game_pk", game_key="game_pk"),
    _contract("gold.starter_edge_share", "game_pk, is_home", game_key="game_pk"),
    _contract("platinum.game_features", "game_pk", game_key="game_pk"),
    _contract("platinum.lineup_features", "game_pk", game_key="game_pk"),
    _contract("platinum.game_odds", "gamePk", game_key="gamePk"),
    TableContract(table="platinum.training_features", kind="view"),
    TableContract(table="platinum.training_labels", kind="view"),
    TableContract(table="platinum.training_set", kind="view"),
    TableContract(table="platinum.inference_set", kind="view"),
    TableContract(table="platinum.training_set_lineup", kind="view"),
    TableContract(table="platinum.inference_set_lineup", kind="view"),
    _contract("bronze.asos_observations"),
    _contract("bronze.mlb_first_pitch", "game_pk, local_date, scheduled_ts"),
    _contract("bronze.mlb_schedule_games", "game_pk, local_date"),
    _contract("bronze.mlb_schedule_info", "game_pk"),
    _contract("bronze.odds_api_pitcher_prop_snapshots", "event_id, offset_minutes"),
    _contract("bronze.odds_api_snapshots", "requested_ts"),
    _contract("bronze.odds_api_spread_total_snapshots", "requested_ts"),
    _contract("bronze.savant_pop_time", "season, catcher_id"),
    _contract("bronze.savant_arm_strength", "season, player_id"),
    _contract("bronze.savant_baserunning_run_value", "season, player_id"),
    _contract("bronze.savant_batter_percentiles", "season, player_id"),
    _contract("bronze.savant_batting_run_value", "season, player_id"),
    _contract("bronze.savant_fielding_run_value", "season, player_id"),
    _contract("bronze.savant_outs_above_average", "season, player_id, position"),
    _contract("bronze.savant_pitch_arsenal_run_value", "season, player_id, pitch_type"),
    _contract("bronze.savant_pitcher_percentiles", "season, player_id"),
    _contract("bronze.savant_pitching_run_value", "season, player_id"),
    _contract("bronze.savant_sprint_speed", "season, player_id"),
    _contract("silver.finished_later", "game_pk", game_key="game_pk"),
    _contract("silver.odds_api_close_h2h", "game_pk, bookmaker_key"),
    _contract("silver.odds_api_close_spreads", "game_pk, bookmaker_key"),
    _contract("silver.odds_api_close_totals", "game_pk, bookmaker_key"),
    _contract("silver.odds_api_event_games", "event_id"),
    _contract("silver.odds_api_events", "requested_ts, event_id, copy_no"),
    _contract(
        "silver.odds_api_h2h_prices", "requested_ts, event_id, copy_no, bookmaker_key, outcome_side"
    ),
    _contract("silver.odds_api_pitcher_prop_players", "game_pk, player_name"),
    _contract(
        "silver.odds_api_pitcher_prop_prices",
        (
            "event_id, offset_minutes, bookmaker_key, market_key, player_name, "
            "outcome_name, point, line_copy"
        ),
    ),
    _contract("silver.odds_api_spread_total_events", "requested_ts, event_id, copy_no"),
    _contract(
        "silver.odds_api_spread_total_prices",
        "requested_ts, event_id, copy_no, bookmaker_key, market_key, outcome_side, point",
    ),
    _contract("silver.odds_spread_lines", "game_date, start_utc, home_team, away_team, sportsbook"),
    _contract("silver.odds_total_lines", "game_date, start_utc, home_team, away_team, sportsbook"),
    _contract("gold.air_weather", "game_pk", game_key="game_pk"),
    _contract("gold.batter_card", "season, player_id, stat"),
    _contract("gold.batter_card_splits", "season, player_id, pitcher_hand, stat"),
    _contract("gold.batter_season_stats", "season, player_id"),
    _contract("gold.batter_pitch_seen_prior", "batter, game_pk", game_key="game_pk"),
    _contract("gold.batter_swing_game", "mlbam_id, game_pk", game_key="game_pk"),
    _contract("gold.bullpen_availability", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.catcher_framing_game", "game_pk, is_home, catcher_id", game_key="game_pk"),
    _contract("gold.defense_game", "game_pk, is_home", game_key="game_pk"),
    _contract(
        "gold.fielder_defense_game",
        "game_pk, is_home, fielder_id, fielding_pos",
        game_key="game_pk",
    ),
    _contract("gold.fielding_responsibility", "bb_type, angle_bin, position"),
    _contract("gold.game_setting", "game_pk", game_key="game_pk"),
    _contract("gold.lineup_context", "game_pk", game_key="game_pk"),
    _contract("gold.lineup_swing_matchup", "game_pk", game_key="game_pk"),
    _contract("gold.odds_api_close_by_game", "game_pk"),
    _contract("gold.odds_spread_by_game", "game_date, start_utc, home_code, away_code"),
    _contract("gold.odds_total_by_game", "game_date, start_utc, home_code, away_code"),
    _contract("gold.park_ball", "game_pk", game_key="game_pk"),
    _contract("gold.pitch_sequence", "game_pk, at_bat_number, pitch_number", game_key="game_pk"),
    _contract("gold.pitcher_appearance", "game_pk, pitcher_id", game_key="game_pk"),
    _contract("gold.pitcher_card", "season, player_id, stat"),
    _contract("gold.pitcher_card_splits", "season, player_id, batter_side, stat"),
    _contract("gold.pitcher_season_stats", "season, player_id"),
    _contract("gold.pitcher_pitch_mix_prior", "pitcher, game_pk", game_key="game_pk"),
    _contract("gold.pitcher_pitch_usage", "season, player_id, pitch_type, batter_side"),
    _contract("gold.platoon_corrected_inputs", "game_pk", game_key="game_pk"),
    _contract("gold.platoon_game", "game_pk, is_home", game_key="game_pk"),
    _contract(
        "gold.platoon_game_splits",
        "game_pk, player_id, role, own_side, opponent_hand",
        game_key="game_pk",
    ),
    _contract("gold.platoon_player_game", "game_pk, player_id, role", game_key="game_pk"),
    _contract("gold.reliever_availability", "game_pk, team_id, pitcher_id", game_key="game_pk"),
    _contract("gold.reliever_rest_effect", "yesterday_bucket, pitched_two_days_ago"),
    _contract("gold.schedule_travel", "game_pk", game_key="game_pk"),
    _contract("gold.starter_extras", "game_pk", game_key="game_pk"),
    _contract("gold.starter_pitch_mix", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.strikeout_context_inputs", "game_pk, pitcher_id", game_key="game_pk"),
    _contract("gold.strikeout_matchup_inputs", "game_pk, pitcher_id", game_key="game_pk"),
    _contract("gold.strikeout_pitch_inputs", "game_pk, pitcher_id", game_key="game_pk"),
    _contract("gold.strikeout_umpire_inputs", "game_pk", game_key="game_pk"),
    _contract("gold.team_roles", "game_pk", game_key="game_pk"),
    _contract("gold.team_timing", "game_pk, is_home", game_key="game_pk"),
    _contract("gold.timing_windows", "context"),
    _contract("platinum.game_spread_total", "gamePk", game_key="gamePk"),
)


def _grain_issue(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> ValidationIssue | None:
    grain = ", ".join(contract.grain)
    duplicates = fetch_count(
        connection,
        f"SELECT count(*) FROM (SELECT {grain} FROM {contract.table} GROUP BY ALL HAVING count(*) > 1)",
    )
    if not duplicates:
        return None
    return ValidationIssue(
        table=contract.table, check="grain", detail=f"{duplicates} duplicate ({grain})"
    )


def _game_key_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    key = contract.game_key
    issues: list[ValidationIssue] = []
    empty = fetch_count(connection, f"SELECT count(*) FROM {contract.table} WHERE {key} IS NULL")
    if empty:
        issues.append(
            ValidationIssue(
                table=contract.table, check="game_key", detail=f"{empty} rows with no game key"
            )
        )
    orphans = fetch_count(
        connection,
        f"SELECT count(*) FROM {contract.table} "
        f"WHERE {key} NOT IN (SELECT game_pk FROM silver.games)",
    )
    if orphans:
        issues.append(
            ValidationIssue(
                table=contract.table, check="game_key", detail=f"{orphans} rows not in silver.games"
            )
        )
    return issues


def _contract_issues(
    connection: duckdb.DuckDBPyConnection, contract: TableContract
) -> list[ValidationIssue]:
    schema, table_name = contract.table.split(".")
    if not table_exists(connection, schema, table_name):
        return [ValidationIssue(table=contract.table, check="exists", detail="missing")]
    try:
        connection.execute(f"SELECT * FROM {contract.table} LIMIT 0").fetchall()
    except duckdb.Error as error:
        return [
            ValidationIssue(table=contract.table, check="binds", detail=str(error).splitlines()[0])
        ]
    issues: list[ValidationIssue] = []
    if contract.grain:
        grain_issue = _grain_issue(connection, contract)
        if grain_issue is not None:
            issues.append(grain_issue)
    if contract.game_key:
        issues.extend(_game_key_issues(connection, contract))
    return issues


def validate_warehouse(
    connection: duckdb.DuckDBPyConnection,
    contracts: tuple[TableContract, ...] = WAREHOUSE_CONTRACTS,
) -> list[ValidationIssue]:
    """Check every documented table and view: existence, binding, grain and game keys.

    Tables present in the warehouse but not documented in ``contracts`` are reported too, so the
    documentation cannot silently fall behind.

    Args:
        connection: A warehouse connection (read-only is enough).
        contracts: The contracts to check; defaults to :data:`WAREHOUSE_CONTRACTS`.
    """
    issues = [issue for contract in contracts for issue in _contract_issues(connection, contract)]
    documented = {contract.table for contract in contracts}
    for table in list_warehouse_tables(connection):
        if table not in documented:
            issues.append(
                ValidationIssue(table=table, check="documented", detail=UNCONTRACTED_DETAIL)
            )
    return issues
