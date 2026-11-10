"""Total runs: the target, the pre-game inputs and the frame the totals notebook models.

The home-win model reads mostly home-minus-away differences: who is better. A total depends
on how many runs *both* sides are likely to score, so the totals inputs are levels — each
side's value — plus the run environment the game is played in.

Groups (:func:`build_total_feature_set`):

``levels``
    Every V2 input in level form: the home and away value of each difference (team rolling
    batting and pitching, starter Statcast, lineup and starter blocks, rest), the inputs that
    already are levels (Stuff+/Location+, lineup Swing Decision+), and each starter's projected
    xwOBA against tonight's lineup. Inputs that only say which team is better (run-differential
    priors, Elo, Pythagenpat, the net lineup matchup) have no level form and are left out.
``bullpen_levels``
    Each relief corps: FIP, K-BB%, HR/9, WHIP and 30-day FIP (``gold.bullpen_game_stats``,
    lag-1) and its availability (``gold.bullpen_availability``).
``run_rates``
    Each team's runs scored and allowed per game this season before the game, shrunk toward the
    league (built here from ``silver.games``).
``environment``
    The ballpark's run effect, the league's scoring level so far this season, the temperature
    and roof at first pitch (``gold.game_weather``), the plate umpire's strike-zone score and the
    month.
``humidity``
    The dew point, relative humidity and vapour pressure of the air an hour before the scheduled
    start (``gold.air_weather``, research item 70): adopted 2026-10-30 after meeting the adoption
    rule in both periods (README §9 item 29). Empty when that table is not built.

The target is ``home_score + away_score`` of regulation games: a game called before the home
team had pitched nine innings (rain, and the 2021 seven-inning doubleheaders) is dropped, as
sportsbooks void totals on it; extra innings count, as they do for a bet. The one tie is dropped.

Leakage: every value comes from games that started earlier (the league level from earlier
*dates*). Columns from ``platinum.game_features`` must be on the pre-first-pitch allowlist;
the columns of the other lag-1 tables and the ones built here are exempted by name only
(:func:`require_pre_game_total_features`). Weather is recorded at first pitch, so it is
pre-game for these first-pitch models (as for the closing line), not for an earlier forecast.
2026 has no Retrosheet file yet, so its temperature and umpire are missing (filled with training
medians), its roof flag is each park's share of closed-roof games in its latest season, and its
parks are each team's 2025 park (the Rays' return to Tropicana Field is set by hand).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.core.sql_helpers import SqlText, table_exists
from src.features import feature_sets
from src.odds.odds_api.close import FIRST_PITCH_BUILD, FIRST_PITCH_TABLE, PLAYED_SQL
from src.players import bullpen_availability
from src.players.lineup_pipeline import BULLPEN_STAT_COLUMNS
from src.warehouse.warehouse import EARLY_SEASON_MONTHS

TotalGroup: TypeAlias = Literal["levels", "bullpen_levels", "run_rates", "environment", "humidity"]
TOTAL_GROUPS: Final[tuple[TotalGroup, ...]] = (
    "levels",
    "bullpen_levels",
    "run_rates",
    "environment",
    "humidity",
)
BASE_GROUPS: Final[tuple[TotalGroup, ...]] = TOTAL_GROUPS[:-1]
"""The groups before ``humidity`` was adopted (2026-10-30): the baseline the datapoint matrix
(:mod:`src.modeling.datapoint_ablation`) measures against."""
HUMIDITY_COLUMNS: Final[tuple[str, ...]] = ("dew_point_f", "humidity_pct", "vapor_pressure_hpa")
"""Research item 70, from ``gold.air_weather`` (the latest complete airport report at least an hour
before the scheduled start). Adopted for totals only: it met the adoption rule in both periods
(squared error -0.064 on 2017-2021, -0.020 on 2022-2026), see README §9 item 29."""
TOTAL_COLUMN: Final[str] = "total_runs"
REGULATION_COLUMN: Final[str] = "is_regulation"
REGULATION_INNINGS: Final[float] = 9.0

V2_ONLY_COLUMNS: Final[frozenset[str]] = frozenset(
    {*feature_sets.TEAM_STRENGTH_COLUMNS, *feature_sets.COMPOSITE_COLUMNS, "net_matchup_woba"}
)
"""V2 inputs that say which team is better and have no level form."""
LEVEL_REPLACEMENTS: Final[dict[str, tuple[str, ...]]] = {
    "sp_matchup_xwOBA_diff": ("homeSP_proj_xwOBA_vs_lineup", "awaySP_proj_xwOBA_vs_lineup"),
}
"""Differences whose two sides go by other names."""
BULLPEN_STAT_LEVELS: Final[tuple[str, ...]] = tuple(
    f"{side}_{stat}" for stat in BULLPEN_STAT_COLUMNS for side in ("home", "away")
)
BULLPEN_AVAILABILITY_LEVELS: Final[tuple[str, ...]] = tuple(
    f"{side}_{column}" for column in bullpen_availability.TEAM_COLUMNS for side in ("home", "away")
)
RUN_RATE_COLUMNS: Final[tuple[str, ...]] = (
    "home_runs_scored_pg",
    "home_runs_allowed_pg",
    "away_runs_scored_pg",
    "away_runs_allowed_pg",
)
ENVIRONMENT_COLUMNS: Final[tuple[str, ...]] = (
    "park_run_effect",
    "league_runs_pg",
    "temperature_f",
    "is_dome",
    "umpire_score",
    "game_month",
)
COMPACT_TOTAL_COLUMNS: Final[tuple[str, ...]] = (
    "park_run_effect",
    "league_runs_pg",
    "temperature_f",
    "is_dome",
    *RUN_RATE_COLUMNS,
    "home_SP_xwoba_allowed_eb",
    "away_SP_xwoba_allowed_eb",
    "home_lineup_woba",
    "away_lineup_woba",
    "home_bp_full_xwoba",
    "away_bp_full_xwoba",
)
"""The compact baseline's inputs: run environment, each side's run rates, its starter's expected
wOBA allowed, its lineup's projected wOBA and its bullpen's quality."""
BUILT_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        *RUN_RATE_COLUMNS,
        *(column for column in ENVIRONMENT_COLUMNS if column != "umpire_score"),
        *HUMIDITY_COLUMNS,
    }
)
"""Columns built here or joined from ``gold.game_weather``: lag-1 by construction, exempt
from the ``game_features`` allowlist by name."""
FORBIDDEN_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "home_score", "away_score", TOTAL_COLUMN, feature_sets.LABEL_COLUMN, REGULATION_COLUMN,
        "homePitchingIP", "awayPitchingIP",
    }
)  # fmt: skip
"""Columns that carry the game's own result: never an input, whatever any list says."""
FORBIDDEN_PREFIXES: Final[tuple[str, ...]] = ("total_close", "total_open", "close_", "open_")
"""Market columns: benchmarks and backtest prices, never inputs."""


GAME_PARK_OVERRIDES: Final[dict[int, str]] = {
    492302: "MIL06",  # Marlins "home" at Milwaukee (Hurricane Irma), 2017-09-15
    492317: "MIL06",  # 2017-09-16
    492332: "MIL06",  # 2017-09-17
    632208: "ANA01",  # Blue Jays "home" at Anaheim, 2021-08-10
    662412: "DET05",  # Athletics "home" at Detroit, 2022-05-10
}
"""Games played away from the listed home team's park that the Retrosheet crosswalk cannot
match (MLB and Retrosheet disagree on which team was home): their park, from Retrosheet."""
SEASON_PARK_OVERRIDES: Final[dict[tuple[int, int], str]] = {
    (139, 2026): "STP01",
}
"""Home parks for seasons without a Retrosheet file that differ from the team's last park: the
Rays returned to Tropicana Field (STP01) in 2026 after playing 2025 at Steinbrenner Field (TAM02),
per public reports (the warehouse has no 2026 venue data to confirm it)."""


class EnvironmentSettings(BaseModel):
    """Windows and shrinkage of the built run-environment inputs."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    park_seasons: int = 3
    """Earlier seasons (as present in the data) whose games at a park count, besides this one's."""
    park_prior_games: float = 40.0
    """Games of league-average scoring mixed into a park's effect; a park's games are noisy."""
    league_prior_games: float = 400.0
    """Games of the previous season's scoring mixed into this season's league level."""
    team_prior_games: float = 20.0
    """Games of league-average scoring mixed into a team's runs scored or allowed per game."""
    first_season_league_runs: float = 9.0
    """League runs per game assumed before the first season in the data (2016: none earlier)."""


ENVIRONMENT_SETTINGS: Final[EnvironmentSettings] = EnvironmentSettings()


class TotalInputs(NamedTuple):
    """Everything the totals frame is built from, read once from the warehouse."""

    game_features: pd.DataFrame
    lineup_features: pd.DataFrame
    bullpen_availability: pd.DataFrame
    bullpen_stats: pd.DataFrame
    weather: pd.DataFrame
    history: pd.DataFrame
    air_weather: pd.DataFrame | None = None
    """``game_pk`` and :data:`HUMIDITY_COLUMNS` from ``gold.air_weather``; ``None`` when that
    table is not built (the ``humidity`` group is then empty)."""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def history_sql() -> SqlText:
    """Every game with its result, whether it is a regulation game, and its Retrosheet park.

    A regulation game was scheduled for nine innings (every 2021 doubleheader game was scheduled
    for seven: Retrosheet's ``doubleheader`` is 1 or 2), was not suspended and finished on a later
    day (its result was not known after its first pitch's day, so it never counts toward
    anything), is not a tie, and saw the home team pitch at least nine innings (not called early).

    A game finished on a later day is one Retrosheet marks ``game_status = 'suspended'``, or one
    ``bronze.mlb_first_pitch`` lists as played on more than one date (it lists such a game once
    per day it was played; it starts in 2024). The second rule is what catches them in 2026,
    which has no Retrosheet file yet; the seven-inning rule only concerns 2021.
    """
    return f"""
        WITH resumed AS (
            SELECT game_pk FROM {FIRST_PITCH_TABLE}
            WHERE status IN ({PLAYED_SQL})
            GROUP BY game_pk HAVING count(DISTINCT local_date) > 1
        )
        SELECT g.game_pk, CAST(g.season AS INTEGER) AS season, g.local_date,
               g.game_date AS game_start, g.home_team_id, g.away_team_id,
               g.home_score, g.away_score, g.is_tie,
               (coalesce(r.game_status = 'suspended', FALSE) OR m.game_pk IS NOT NULL)
                   AS was_suspended,
               coalesce(g.season = 2021 AND r.doubleheader IN (1, 2), FALSE) AS seven_innings,
               (b."homePitchingIP" >= {REGULATION_INNINGS} AND NOT g.is_tie
                AND NOT coalesce(r.game_status = 'suspended', FALSE) AND m.game_pk IS NULL
                AND NOT coalesce(g.season = 2021 AND r.doubleheader IN (1, 2), FALSE)
               ) AS is_regulation,
               r.park_id
        FROM silver.games g
        LEFT JOIN silver.game_boxscore b USING (game_pk)
        LEFT JOIN resumed m ON m.game_pk = g.game_pk
        LEFT JOIN silver.game_crosswalk x ON x.mlb_gamepk = g.game_pk
        LEFT JOIN bronze.retro_games r ON r.retrosheet_game_id = x.retrosheet_game_id
        ORDER BY g.game_date, g.game_pk
    """


def bullpen_stats_sql() -> SqlText:
    """``gold.bullpen_game_stats`` pivoted to one row per game with each side's levels."""
    sides = ", ".join(
        f"max(b.{column}) FILTER (WHERE b.is_home) AS home_{column}, "
        f"max(b.{column}) FILTER (WHERE NOT b.is_home) AS away_{column}"
        for column in BULLPEN_STAT_COLUMNS
    )
    return f"SELECT b.game_pk, {sides} FROM gold.bullpen_game_stats b GROUP BY b.game_pk"


def load_total_inputs(connection: duckdb.DuckDBPyConnection) -> TotalInputs:
    """Read the published tables the totals frame needs (a read-only connection is enough).

    Raises:
        ValueError: If ``gold.bullpen_availability`` or ``bronze.mlb_first_pitch`` is not built.
    """
    availability = bullpen_availability.load_game_features(connection)
    if availability is None:
        raise ValueError(
            f"{bullpen_availability.BULLPEN_TABLE} is not built: "
            f"{bullpen_availability.BUILDER_COMMAND}"
        )
    if not table_exists(connection, *FIRST_PITCH_TABLE.split(".")):
        raise ValueError(f"{FIRST_PITCH_TABLE} is not built: {FIRST_PITCH_BUILD.builder}")
    return TotalInputs(
        game_features=connection.execute("SELECT * FROM platinum.game_features").df(),
        lineup_features=connection.execute("SELECT * FROM platinum.lineup_features").df(),
        bullpen_availability=availability,
        bullpen_stats=connection.execute(bullpen_stats_sql()).df(),
        weather=connection.execute(
            "SELECT game_pk, temperature_f, CAST(is_dome AS DOUBLE) AS is_dome FROM gold.game_weather"
        ).df(),
        history=connection.execute(history_sql()).df(),
        air_weather=(
            connection.execute(
                f"SELECT game_pk, {', '.join(HUMIDITY_COLUMNS)} FROM gold.air_weather"
            ).df()
            if table_exists(connection, "gold", "air_weather")
            else None
        ),
    )


# ---------------------------------------------------------------------------
# Built run-environment inputs
# ---------------------------------------------------------------------------
def _ordered(history: pd.DataFrame) -> pd.DataFrame:
    games = history.copy()
    games["game_start"] = pd.to_datetime(games["game_start"], utc=True)
    games["local_date"] = pd.to_datetime(games["local_date"])
    games["total"] = (games["home_score"] + games["away_score"]).astype(float)
    games["is_regulation"] = games["is_regulation"].fillna(False).astype(bool)
    return games.sort_values(["game_start", "game_pk"]).reset_index(drop=True)


def season_means(games: pd.DataFrame) -> pd.Series[float]:
    """Mean total of each season's regulation games (used only once a season is over)."""
    regulation = games[games["is_regulation"]]
    means: pd.Series[float] = regulation.groupby("season")["total"].mean()
    return means


def league_runs_per_game(
    games: pd.DataFrame, settings: EnvironmentSettings = ENVIRONMENT_SETTINGS
) -> pd.Series[float]:
    """League runs per game before each game's date, shrunk toward the previous season.

    Only earlier dates count, so no game of the same day (or the game itself) is used; the
    previous season present in the data is the prior (2019 for 2021, as 2020 is not here).

    Returns:
        One value per row of ``games`` (as ordered by :func:`_ordered`).
    """
    means = season_means(games)
    seasons = sorted(games["season"].unique())
    prior = {
        season: (means[seasons[index - 1]] if index else settings.first_season_league_runs)
        for index, season in enumerate(seasons)
    }
    regulation = games[games["is_regulation"]]
    daily = (
        regulation.groupby(["season", "local_date"])["total"].agg(["sum", "count"]).reset_index()
    )
    daily[["runs_through", "games_through"]] = daily.groupby("season")[["sum", "count"]].cumsum()
    # each game takes its season's totals through the last date strictly before its own, so a
    # date with no regulation game (or the game's own date) never hides an earlier one
    keyed = (
        pd.merge_asof(
            games[["season", "local_date"]].reset_index().sort_values("local_date"),
            daily[["season", "local_date", "runs_through", "games_through"]].sort_values(
                "local_date"
            ),
            on="local_date",
            by="season",
            allow_exact_matches=False,
        )
        .set_index("index")
        .reindex(games.index)
    )
    runs_before = keyed["runs_through"].fillna(0.0)
    games_before = keyed["games_through"].fillna(0.0)
    season_prior = games["season"].map(prior).astype(float)
    level: pd.Series[float] = (runs_before + settings.league_prior_games * season_prior) / (
        games_before + settings.league_prior_games
    )
    return level


def park_keys(games: pd.DataFrame) -> pd.Series[str]:
    """Each game's ballpark: Retrosheet's park, or else the home team's usual park last season.

    Retrosheet has no 2026 file yet, so a 2026 game takes the park its home team played most of
    its home games in during the latest earlier season with parks (2025), unless
    :data:`SEASON_PARK_OVERRIDES` says the team moved. The few games played away from the listed
    home team's park that the crosswalk cannot match take :data:`GAME_PARK_OVERRIDES`.
    """
    games = games.assign(
        park_id=games["park_id"].where(
            games["park_id"].notna(), games["game_pk"].map(GAME_PARK_OVERRIDES)
        )
    )
    known = games[games["park_id"].notna()]
    usual = (
        known.groupby(["home_team_id", "season"])["park_id"]
        .agg(lambda parks: parks.value_counts().index[0])
        .reset_index()
        .sort_values("season")
    )
    keys = games["park_id"].astype("object").copy()
    for position in np.flatnonzero(games["park_id"].isna().to_numpy()):
        row = games.iloc[position]
        override = SEASON_PARK_OVERRIDES.get((int(row["home_team_id"]), int(row["season"])))
        if override is not None:
            keys.iloc[position] = override
            continue
        earlier = usual[
            (usual["home_team_id"] == row["home_team_id"]) & (usual["season"] < row["season"])
        ]
        keys.iloc[position] = (
            earlier["park_id"].iloc[-1] if len(earlier) else f"team-{row['home_team_id']}"
        )
    return keys.astype(str)


def park_run_effects(
    games: pd.DataFrame,
    league_level: pd.Series[float],
    settings: EnvironmentSettings = ENVIRONMENT_SETTINGS,
) -> pd.Series[float]:
    """Runs per game above the league at each game's park, from earlier games there only.

    Earlier seasons' games (the last :attr:`EnvironmentSettings.park_seasons` present) are
    measured against their season's mean, which is complete before this season starts; this
    season's earlier games against the league level of their own date (:func:`league_runs_per_game`),
    so nothing after a game is used. The sum is shrunk toward 0 by
    :attr:`EnvironmentSettings.park_prior_games`.
    """
    frame = games.assign(park=park_keys(games), level=league_level.to_numpy())
    means = season_means(games)
    frame["residual_full"] = frame["total"] - frame["season"].map(means)
    frame["residual_live"] = frame["total"] - frame["level"]
    regulation = frame["is_regulation"]
    frame.loc[~regulation, ["residual_full", "residual_live"]] = 0.0
    frame["counted"] = regulation.astype(float)
    # this season, strictly earlier games at the park
    by_park_season = frame.groupby(["park", "season"], sort=False)
    # shift before summing, so the game's own residual never enters (not even in the last bit)
    live_sum = by_park_season["residual_live"].transform(
        lambda values: values.shift(fill_value=0.0).cumsum()
    )
    live_count = by_park_season["counted"].transform(
        lambda values: values.shift(fill_value=0.0).cumsum()
    )
    # earlier seasons at the park, within the window
    totals = frame.groupby(["park", "season"])[["residual_full", "counted"]].sum().reset_index()
    seasons = sorted(frame["season"].unique())
    rank = {season: position for position, season in enumerate(seasons)}
    totals["rank"] = totals["season"].map(rank)
    earlier_sum = np.zeros(len(frame))
    earlier_count = np.zeros(len(frame))
    park_season = frame[["park", "season"]].assign(rank=frame["season"].map(rank))
    for lag in range(1, settings.park_seasons + 1):
        shifted = totals.assign(rank=totals["rank"] + lag)[
            ["park", "rank", "residual_full", "counted"]
        ]
        joined = park_season.merge(shifted, on=["park", "rank"], how="left")
        earlier_sum += joined["residual_full"].fillna(0.0).to_numpy()
        earlier_count += joined["counted"].fillna(0.0).to_numpy()
    effect = (live_sum.to_numpy() + earlier_sum) / (
        live_count.to_numpy() + earlier_count + settings.park_prior_games
    )
    return pd.Series(effect, index=games.index)


def team_run_rates(
    games: pd.DataFrame,
    league_level: pd.Series[float],
    settings: EnvironmentSettings = ENVIRONMENT_SETTINGS,
) -> pd.DataFrame:
    """Each side's runs scored and allowed per game this season before the game.

    Only the team's earlier regulation games count; each rate is shrunk toward half the league
    level by :attr:`EnvironmentSettings.team_prior_games`.

    Returns:
        :data:`RUN_RATE_COLUMNS`, one row per row of ``games``.
    """
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(
            pd.DataFrame(
                {
                    "row": games.index,
                    "side": side,
                    "team": games[f"{side}_team_id"].to_numpy(),
                    "season": games["season"].to_numpy(),
                    "game_start": games["game_start"].to_numpy(),
                    "game_pk": games["game_pk"].to_numpy(),
                    "scored": np.where(games["is_regulation"], games[f"{side}_score"], 0.0),
                    "allowed": np.where(games["is_regulation"], games[f"{other}_score"], 0.0),
                    "counted": games["is_regulation"].astype(float).to_numpy(),
                }
            )
        )
    team_games = pd.concat(sides).sort_values(["game_start", "game_pk"]).reset_index(drop=True)
    grouped = team_games.groupby(["team", "season"], sort=False)
    for column in ("scored", "allowed", "counted"):
        team_games[f"{column}_before"] = grouped[column].cumsum() - team_games[column]
    half_level = league_level.loc[team_games["row"]].to_numpy() / 2
    prior = settings.team_prior_games
    for column in ("scored", "allowed"):
        team_games[f"runs_{column}_pg"] = (team_games[f"{column}_before"] + prior * half_level) / (
            team_games["counted_before"] + prior
        )
    rates = team_games.pivot(
        index="row", columns="side", values=["runs_scored_pg", "runs_allowed_pg"]
    )
    return pd.DataFrame(
        {
            f"{side}_{measure}": rates[(measure, side)]
            for side in ("home", "away")
            for measure in ("runs_scored_pg", "runs_allowed_pg")
        }
    ).reindex(games.index)[list(RUN_RATE_COLUMNS)]


def known_roofs(
    games: pd.DataFrame, keys: pd.Series[str], weather: pd.DataFrame
) -> pd.Series[float]:
    """Each game's roof flag, or its park's share of closed-roof games in the latest earlier season.

    A park's roof rarely changes, so a season without weather (2026, no Retrosheet file yet)
    takes the park's last known share: 1 for a dome, 0 for an open park, the share of closed-roof
    games for a retractable roof. Only earlier seasons are used.
    """
    frame = games[["game_pk", "season"]].assign(park=keys.to_numpy())
    frame = frame.merge(weather[["game_pk", "is_dome"]], on="game_pk", how="left")
    frame.index = games.index
    shares: pd.DataFrame = (
        frame.dropna(subset=["is_dome"]).groupby(["park", "season"])["is_dome"].mean().reset_index()
    )
    seasons = shares.rename(columns={"is_dome": "park_share"}).sort_values("season")
    missing = frame[frame["is_dome"].isna()].reset_index().sort_values("season")
    filled = pd.merge_asof(
        missing, seasons, on="season", by="park", allow_exact_matches=False
    ).set_index("index")
    roofs = frame["is_dome"].copy()
    roofs.loc[filled.index] = filled["park_share"]
    return roofs


def environment_features(
    history: pd.DataFrame,
    weather: pd.DataFrame,
    settings: EnvironmentSettings = ENVIRONMENT_SETTINGS,
) -> pd.DataFrame:
    """The built inputs for every game: run rates, park effect, league level, weather, month.

    Returns:
        ``game_pk`` with :data:`RUN_RATE_COLUMNS` and the built :data:`ENVIRONMENT_COLUMNS`.
    """
    games = _ordered(history)
    level = league_runs_per_game(games, settings)
    built = pd.DataFrame({"game_pk": games["game_pk"].to_numpy()}, index=games.index)
    built = pd.concat([built, team_run_rates(games, level, settings)], axis=1)
    built["park_run_effect"] = park_run_effects(games, level, settings)
    built["league_runs_pg"] = level
    built["game_month"] = games["local_date"].dt.month.astype(float)
    built["is_dome"] = known_roofs(games, park_keys(games), weather).to_numpy()
    built = built.merge(weather[["game_pk", "temperature_f"]], on="game_pk", how="left")
    return built


# ---------------------------------------------------------------------------
# The frame and the feature set
# ---------------------------------------------------------------------------
def prepare_total_frame(
    inputs: TotalInputs,
    exclude_months: Sequence[int] = EARLY_SEASON_MONTHS,
    settings: EnvironmentSettings = ENVIRONMENT_SETTINGS,
) -> pd.DataFrame:
    """The modeled games: the V2 frame plus the level, bullpen and environment inputs and the total.

    The rows are the V2 frame's (March-May dropped, time order kept) without the games that were
    not regulation games; :data:`TOTAL_COLUMN` is the target.
    """
    frame = feature_sets.prepare_model_frame(
        inputs.game_features, inputs.lineup_features, exclude_months=exclude_months
    )
    index = frame.index
    availability = inputs.bullpen_availability[["game_pk", *BULLPEN_AVAILABILITY_LEVELS]]
    regulation = inputs.history[["game_pk", REGULATION_COLUMN]]
    for table in (
        availability,
        inputs.bullpen_stats,
        environment_features(inputs.history, inputs.weather, settings),
        regulation,
        *([inputs.air_weather] if inputs.air_weather is not None else []),
    ):
        frame = frame.merge(table, on="game_pk", how="left", validate="many_to_one")
    frame.index = index
    frame[TOTAL_COLUMN] = (frame["home_score"] + frame["away_score"]).astype(int)
    keep = frame[REGULATION_COLUMN].fillna(False).astype(bool)
    return frame[keep].copy()


def seasons_without_weather(frame: pd.DataFrame) -> list[int]:
    """Seasons of the frame in which no game has a temperature (no Retrosheet file yet)."""
    seasons = frame[feature_sets.SEASON_COLUMN]
    known = frame["temperature_f"].notna().groupby(seasons).any()
    return [int(str(season)) for season in known.index[~known.to_numpy()]]


def level_columns(v2_columns: Sequence[str], available: Sequence[str]) -> list[str]:
    """The level form of the V2 inputs, in V2 order.

    A difference ``x_diff`` becomes ``home_x`` and ``away_x`` when both exist (or its
    :data:`LEVEL_REPLACEMENTS`); a level input is kept; :data:`V2_ONLY_COLUMNS` are dropped.

    Raises:
        ValueError: If a difference has no level form and is not known to be V2-only.
    """
    present = set(available)
    columns: list[str] = []
    missing: list[str] = []
    for column in v2_columns:
        if column in V2_ONLY_COLUMNS:
            continue
        if column in LEVEL_REPLACEMENTS:
            columns.extend(LEVEL_REPLACEMENTS[column])
        elif column.endswith("_diff"):
            base = column.removesuffix("_diff")
            home, away = f"home_{base}", f"away_{base}"
            if home in present and away in present:
                columns.extend((home, away))
            else:
                missing.append(column)
        else:
            columns.append(column)
    if missing:
        raise ValueError(f"differences without a level form in the frame: {missing}")
    return list(dict.fromkeys(columns))


def total_group_columns(
    v2_columns: Sequence[str], available: Sequence[str]
) -> dict[TotalGroup, tuple[str, ...]]:
    """Each group's columns for this frame (see the module docstring)."""
    levels = level_columns(v2_columns, available)
    bullpen = set(BULLPEN_STAT_LEVELS) | set(BULLPEN_AVAILABILITY_LEVELS)
    return {
        "levels": tuple(column for column in levels if column not in bullpen),
        "bullpen_levels": (*BULLPEN_STAT_LEVELS, *BULLPEN_AVAILABILITY_LEVELS),
        "run_rates": RUN_RATE_COLUMNS,
        "environment": ENVIRONMENT_COLUMNS,
        "humidity": tuple(column for column in HUMIDITY_COLUMNS if column in available),
    }


def build_total_feature_set(
    v2_columns: Sequence[str],
    available: Sequence[str],
    groups: Sequence[TotalGroup] = TOTAL_GROUPS,
) -> feature_sets.FeatureSet:
    """The totals inputs of ``groups``, in group order.

    Args:
        v2_columns: The V2 feature set's columns (what the home-win notebook models).
        available: The columns of the totals frame (:func:`prepare_total_frame`).
        groups: Which groups to use.
    """
    group_columns = total_group_columns(v2_columns, available)
    columns = [column for group in groups for column in group_columns[group]]
    return feature_sets.FeatureSet(version="total", columns=tuple(dict.fromkeys(columns)))


def exempt_columns(inputs: TotalInputs) -> list[str]:
    """Inputs that come from lag-1 tables other than ``platinum.game_features``, or are built here."""
    lineup = [column for column in inputs.lineup_features.columns if column != "game_pk"]
    return [*lineup, *BULLPEN_STAT_LEVELS, *BULLPEN_AVAILABILITY_LEVELS, *sorted(BUILT_COLUMNS)]


def require_pre_game_total_features(
    feature_set: feature_sets.FeatureSet,
    allowed_columns: frozenset[str],
    exempt: Sequence[str],
) -> None:
    """Fail unless every input is pre-game and none is a result or a market column.

    The allowlist check is :func:`src.features.feature_sets.require_pre_game_features`; on top of it, the
    game's own score, the target and every market column are refused even if exempted.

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
