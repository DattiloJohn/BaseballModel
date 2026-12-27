"""Home-plate umpire tendencies and starting pitchers' share of border pitches.

**Umpire score.** For every taken pitch (called strike, ball or blocked ball) an
expected-strike model gives the chance it is called a strike from its location — side
to side, and height within the batter's zone — the batter's and pitcher's hands and the
count. The model is LightGBM, trained on seasons up to
:data:`~src.core.lightgbm_params.GRADER_LAST_TRAINING_SEASON` (2021) like the other frozen
graders. A pitch's residual is called strike (1/0) minus that chance.

The whole league drifts: residuals average −1.0 per 100 taken pitches in 2016, +0.6 in
2019 and −2.1 in 2025, as large as the spread between umpires. Each pitch is therefore
measured against the league *at the time*: the league's mean residual on earlier dates of
the same season, shrunk toward the previous season's mean
(:attr:`UmpireSettings.league_prior_pitches`). Only earlier dates are used, so nothing
from the game day or later enters.

An umpire's score before a game is his adjusted residual per 100 taken pitches over his
earlier plate games, each weighted by recency (half-life 365 days), shrunk toward 0
(neutral) by 1,200 taken pitches. Both were tuned on seasons 2017–2021 (``--tune``);
weighting the whole career equally overstated umpires by about 20% because their
tendencies drift. Positive = more strikes than his peers = pitcher-friendly. A debut umpire
scores 0. The pitcher-friendly flag marks a score of +0.5 or more.

**Categories** (fixed thresholds on the score, :class:`UmpireSettings`):
``most_pitcher_friendly`` ≥ +1.5 > ``pitcher_friendly`` ≥ +0.5 > ``neutral`` ≥ −0.5 >
``hitter_friendly`` ≥ −1.5 > ``most_hitter_friendly``.

**Border pitches.** Umpires differ mostly on pitches near the zone edge (their spread on
edge pitches is about five times that elsewhere), so a pitcher-friendly umpire should
help the pitcher who works the edges. A pitch is a border pitch when it lies in Baseball
Savant's "shadow" region: between 67% and 133% of the zone's half-width or half-height
from its centre, the zone being the plate plus a ball's radius side to side and the
batter's zone plus a ball's radius top and bottom. A starter's border share before a
game is his share of border pitches over all earlier starts, shrunk toward the league's
2016–2021 share by a number of pitches estimated the same way.

``gold.umpire_game``          one row per MLB game: the plate umpire, the game's taken
                              pitches, called and expected strikes and league adjustment
                              (post-game), and the umpire's pre-game score and category.
``gold.starter_edge_share``   one row per starter per game: his pitches and border
                              pitches in the game (post-game) and his pre-game border
                              share.

The plate umpire is known before the game (crews are assigned ahead), and every score
and share uses earlier games only. A game finished on a later day
(:mod:`src.warehouse.finished_later`) gets its own pre-game values and adds nothing to any
league adjustment, umpire score or border share.

CLI
---
    python -m src.features.umpire          # build both tables
    python -m src.features.umpire --check  # data-quality report, no writes
    python -m src.features.umpire --tune   # recency sweep on seasons 2017-2021, no writes
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Final, Literal, NamedTuple, TypeAlias

import duckdb
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from src.core.config import get_logger, get_settings
from src.core.lightgbm_params import GRADER_LAST_TRAINING_SEASON, LightGBMParams
from src.core.sql_helpers import fetch_count, fetch_optional_float
from src.retrosheet.config import FIRST_SEASON as RETROSHEET_FIRST_SEASON
from src.retrosheet.config import LAST_SEASON as RETROSHEET_LAST_SEASON
from src.statcast.coverage import PITCHES_FIRST_SEASON
from src.warehouse.finished_later import TABLE as FINISHED_LATER_TABLE
from src.warehouse.finished_later import load_finished_later
from src.warehouse.warehouse import connect
from src.warehouse.warehouse_meta import (
    TableBuild,
    enforce_quality_rules,
    materialize_table,
    range_rule,
    zero_rules,
)

logger = get_logger(__name__)

SOURCES: Final[tuple[str, ...]] = (
    "src/features/umpire.py",
    "src/core/lightgbm_params.py",
    "src/retrosheet/config.py",
    "src/warehouse/finished_later.py",
    "src/statcast/coverage.py",
)
BUILDER_COMMAND: Final[str] = "python -m src.features.umpire"
UMPIRE_TABLE: Final[str] = "gold.umpire_game"
EDGE_TABLE: Final[str] = "gold.starter_edge_share"

UmpireCategory: TypeAlias = Literal[
    "most_pitcher_friendly",
    "pitcher_friendly",
    "neutral",
    "hitter_friendly",
    "most_hitter_friendly",
]
UMPIRE_CATEGORIES: Final[tuple[UmpireCategory, ...]] = (
    "most_pitcher_friendly", "pitcher_friendly", "neutral", "hitter_friendly", "most_hitter_friendly",
)  # fmt: skip
"""From the most pitcher-friendly umpires to the most hitter-friendly."""

TAKEN_DESCRIPTIONS: Final[tuple[str, ...]] = ("called_strike", "ball", "blocked_ball")
"""Pitches the umpire judged. Automatic balls/strikes, pitchouts and hit batters are left out."""


class UmpireSettings(BaseModel):
    """Category thresholds, the league adjustment and the border-pitch region."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    most_pitcher_friendly_from: float = 1.5
    pitcher_friendly_from: float = 0.5
    neutral_from: float = -0.5
    hitter_friendly_from: float = -1.5
    """Score thresholds (strikes above expected per 100 taken pitches); each lower edge
    belongs to the more pitcher-friendly category."""
    umpire_half_life_days: float | None = 365.0
    """Age (days) at which an earlier plate game counts half; ``None`` weights the whole
    career equally.

    ``--tune`` on seasons 2017-2021 (taken-pitch-weighted squared error of each game's
    residual per 100 against the pre-game score; slope 1 = calibrated): 365 days with 1,200
    prior pitches 6.5741 (slope 1.02), 180 / 800 6.5743 (0.99), 545 / 1,200 6.5828 (0.98),
    career-equal with the method-of-moments 530 (the first version) 6.6522 (0.81).
    Weighting the whole career equally overstated umpires by ~20%, because tendencies drift
    (year-to-year correlation ≈ 0.65).
    """
    umpire_prior_pitches: float = 1_200.0
    """Neutral (0) taken pitches mixed into an umpire's weighted history (tuned with the half-life)."""
    pitcher_friendly_flag_from: float = 0.5
    """Score at which the pitcher-friendly flag is set: either pitcher-friendly category."""
    league_prior_pitches: float = 20_000.0
    """Taken pitches of the previous season's league mean mixed into the season-to-date
    league mean (about a week of games), so the first days of a season are stable."""
    plate_half_width_ft: float = 17.0 / 24.0
    ball_radius_ft: float = 1.45 / 12.0
    shadow_inner: float = 0.67
    shadow_outer: float = 1.33
    """Savant's shadow region: 67%–133% of the zone's half-size from its centre."""

    @model_validator(mode="after")
    def _ordered(self) -> UmpireSettings:
        thresholds = (
            self.hitter_friendly_from,
            self.neutral_from,
            self.pitcher_friendly_from,
            self.most_pitcher_friendly_from,
        )
        if list(thresholds) != sorted(set(thresholds)):
            raise ValueError(f"thresholds must strictly increase: {thresholds}")
        if not 0 < self.shadow_inner < 1 < self.shadow_outer:
            raise ValueError("the shadow region must straddle the zone edge (inner < 1 < outer)")
        return self


SETTINGS: Final[UmpireSettings] = UmpireSettings()

EXPECTED_STRIKE_FEATURES: Final[tuple[str, ...]] = (
    "plate_x", "zone_height", "right_handed_batter", "right_handed_pitcher", "balls", "strikes",
)  # fmt: skip
"""Location side to side (ft), height within the batter's zone (0 = bottom, 1 = top),
hands and count."""
EXPECTED_STRIKE_PARAMS: Final[LightGBMParams] = LightGBMParams(
    objective="binary",
    n_estimators=200,
    learning_rate=0.1,
    num_leaves=63,
    min_child_samples=500,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=1.0,
    reg_lambda=1.0,
    random_state=17,
)


# ---------------------------------------------------------------------------
# Expected strikes and the umpire score
# ---------------------------------------------------------------------------
def taken_pitches_sql() -> str:
    """Every judged pitch with a location, in game and pitch order."""
    descriptions = ", ".join(f"'{description}'" for description in TAKEN_DESCRIPTIONS)
    return f"""
        SELECT p.game_pk, g.season,
               CAST(p.description = 'called_strike' AS INTEGER) AS called_strike,
               p.plate_x,
               (p.plate_z - p.sz_bot) / (p.sz_top - p.sz_bot) AS zone_height,
               CAST(p.stand = 'R' AS INTEGER) AS right_handed_batter,
               CAST(p.p_throws = 'R' AS INTEGER) AS right_handed_pitcher,
               p.balls, p.strikes
        FROM silver.pitches p
        JOIN silver.games g USING (game_pk)
        WHERE p.description IN ({descriptions})
          AND p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL AND p.sz_top > p.sz_bot
        ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number
    """


def expected_strikes(pitches: pd.DataFrame) -> pd.Series[float]:
    """Each pitch's called-strike probability from a model fit on seasons ≤ 2021 only."""
    features = pitches[list(EXPECTED_STRIKE_FEATURES)]
    training = (pitches["season"] <= GRADER_LAST_TRAINING_SEASON).to_numpy()
    model = EXPECTED_STRIKE_PARAMS.classifier(n_jobs=get_settings().runtime.n_jobs)
    model.fit(features[training], pitches.loc[training, "called_strike"])
    probabilities = np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    expected: pd.Series[float] = pd.Series(
        probabilities, index=pitches.index, name="expected_strike"
    )
    return expected


def game_call_totals(pitches: pd.DataFrame, expected: pd.Series[float]) -> pd.DataFrame:
    """Per game: taken pitches, called and expected strikes, and summed binomial variance."""
    frame = pitches[["game_pk", "called_strike"]].assign(
        expected_strike=expected, call_variance=expected * (1 - expected)
    )
    totals = frame.groupby("game_pk", sort=False).agg(
        taken_pitches=("called_strike", "size"),
        called_strikes=("called_strike", "sum"),
        expected_strikes=("expected_strike", "sum"),
        call_variance=("call_variance", "sum"),
    )
    return totals.reset_index()


def league_adjustment(games: pd.DataFrame, prior_pitches: float) -> pd.Series[float]:
    """Each game's league mean residual per pitch, from earlier dates only.

    The season-to-date mean over dates before the game's date, shrunk toward the mean of
    the previous season in ``games`` (0 for the first) by ``prior_pitches``.
    """
    games = games.assign(residual=games["called_strikes"] - games["expected_strikes"])
    by_date = games.groupby(["season", "local_date"], sort=True)[
        ["residual", "taken_pitches"]
    ].sum()
    # sums over strictly earlier dates, built without the date's own totals
    earlier = (
        by_date.groupby(level="season").shift(1, fill_value=0).groupby(level="season").cumsum()
    )
    season_totals = by_date.groupby(level="season").sum()
    season_means = season_totals["residual"] / season_totals["taken_pitches"]
    previous_mean = season_means.shift(1).fillna(0.0)
    previous = previous_mean.reindex(earlier.index.get_level_values("season")).to_numpy()
    adjustment = (earlier["residual"] + prior_pitches * previous) / (
        earlier["taken_pitches"] + prior_pitches
    )
    keys = pd.MultiIndex.from_frame(games[["season", "local_date"]])
    return pd.Series(adjustment.reindex(keys).to_numpy(), index=games.index)


class ShrinkageEstimate(NamedTuple):
    """Method-of-moments shrinkage: pseudo-observations at the prior."""

    pseudo_count: float
    between_variance: float
    within_variance: float


def shrinkage_from_groups(
    excess: pd.Series[float], counts: pd.Series[float], variance_sums: pd.Series[float]
) -> ShrinkageEstimate:
    """Pseudo-count = per-observation variance / true between-group variance.

    ``excess`` is each group's summed deviation from its expectation, ``counts`` its
    observations and ``variance_sums`` its summed per-observation variance.

    Raises:
        ValueError: If the groups show no variance beyond chance.
    """
    rates = excess / counts
    weights = counts / counts.sum()
    mean_rate = float((weights * rates).sum())
    observed = float((weights * (rates - mean_rate) ** 2).sum())
    within = float(variance_sums.sum() / counts.sum())
    chance = float((weights * (variance_sums / counts**2)).sum())
    between = observed - chance
    if between <= 0:
        raise ValueError("no variance between groups beyond chance; cannot shrink")
    return ShrinkageEstimate(within / between, between, within)


def prior_career_totals(
    rows: pd.DataFrame, key: str, columns: Sequence[str], order: Sequence[str]
) -> pd.DataFrame:
    """For each row, the sums of ``columns`` over the same ``key``'s earlier rows."""
    ordered = rows.sort_values([key, *order], kind="stable")
    # each row's own values never enter its sums (not even through rounding)
    previous = ordered.groupby(key, sort=False)[list(columns)].shift(1, fill_value=0)
    cumulative = previous.groupby(ordered[key], sort=False).cumsum()
    counts = ordered.groupby(key, sort=False).cumcount()
    return cumulative.assign(prior_rows=counts).reindex(rows.index)


def categorize(scores: pd.Series[float], settings: UmpireSettings = SETTINGS) -> pd.Series[str]:
    """The :data:`UMPIRE_CATEGORIES` label of each score (``None`` where the score is missing)."""
    labels = np.select(
        [
            scores >= settings.most_pitcher_friendly_from,
            scores >= settings.pitcher_friendly_from,
            scores >= settings.neutral_from,
            scores >= settings.hitter_friendly_from,
            scores.notna(),
        ],
        list(UMPIRE_CATEGORIES),
        default="",
    )
    categories: pd.Series[str] = pd.Series(labels, index=scores.index, dtype=object)
    return categories.mask(categories == "", None)


def plate_umpires_sql() -> str:
    """The plate umpire of every ``silver.games`` game (``NULL`` where unmatched)."""
    return """
        SELECT g.game_pk, g.season, g.local_date, g.game_date AS start_time,
               u.umpire_id, u.umpire_name
        FROM silver.games g
        LEFT JOIN silver.game_crosswalk x ON x.mlb_gamepk = g.game_pk
        LEFT JOIN bronze.retro_umpires u
               ON u.retrosheet_game_id = x.retrosheet_game_id AND u.position = 'HP'
    """


def game_calls_frame(
    connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS
) -> pd.DataFrame:
    """Every game with its plate umpire, call totals and league-adjusted residual (post-game).

    ``counted`` is False for a game finished on a later day, which the league adjustment and
    the umpire scores leave out.
    """
    pitches = connection.execute(taken_pitches_sql()).df()
    totals = game_call_totals(pitches, expected_strikes(pitches))
    games = connection.execute(plate_umpires_sql()).df().merge(totals, on="game_pk", how="left")
    games["counted"] = ~games["game_pk"].isin(load_finished_later(connection))
    with_calls = games["taken_pitches"].notna()
    counted_games = games[with_calls].copy()
    late = ~counted_games["counted"]
    counted_games.loc[late, ["taken_pitches", "called_strikes", "expected_strikes"]] = 0
    games["league_adjustment"] = np.nan
    games.loc[with_calls, "league_adjustment"] = league_adjustment(
        counted_games, settings.league_prior_pitches
    )
    games["adjusted_residual"] = (
        games["called_strikes"] - games["expected_strikes"]
        - games["taken_pitches"] * games["league_adjustment"]
    )  # fmt: skip
    return games


def recency_weighted_scores(
    games: pd.DataFrame, half_life_days: float | None, prior_pitches: float
) -> pd.DataFrame:
    """Each plate game's pre-game umpire score from the umpire's earlier games only.

    An earlier game counts ``0.5 ** (days since it / half_life_days)`` (1 when
    ``half_life_days`` is ``None``). The score is ``100 × weighted residual /
    (weighted taken pitches + prior_pitches)``. A game without pitch tracking is scored
    but adds nothing to the history. Returns ``prior_games``, ``prior_taken_pitches``
    (unweighted), ``prior_weighted_pitches`` and ``umpire_score``, indexed like ``games``;
    games without an umpire get ``NaN``.
    """
    officiated = games[games["umpire_id"].notna()].sort_values(
        ["umpire_id", "start_time", "game_pk"], kind="stable"
    )
    # a game finished on a later day (``counted`` False) is scored but adds nothing
    counted = (
        officiated["counted"].astype(bool)
        if "counted" in officiated
        else pd.Series(True, index=officiated.index)
    ).to_numpy(dtype=float)
    residuals = officiated["adjusted_residual"].fillna(0.0).to_numpy(dtype=float) * counted
    pitches = officiated["taken_pitches"].fillna(0.0).to_numpy(dtype=float) * counted
    days = (
        (officiated["start_time"] - pd.Timestamp("2000-01-01")).dt.total_seconds() / 86_400
    ).to_numpy()
    rows = len(officiated)
    prior_games, raw, weighted, scores = (np.zeros(rows) for _ in range(4))
    umpire_ids = officiated["umpire_id"].to_numpy()
    weighted_residual = weighted_pitches = raw_pitches = 0.0
    count = 0
    for row in range(rows):
        new_umpire = row == 0 or umpire_ids[row] != umpire_ids[row - 1]
        if new_umpire:  # an umpire's first plate game: no history yet
            weighted_residual = weighted_pitches = raw_pitches = 0.0
            count = 0
        elif half_life_days is not None:  # older games count less as time passes
            decay = 0.5 ** ((days[row] - days[row - 1]) / half_life_days)
            weighted_residual *= decay
            weighted_pitches *= decay
        # the score before this game uses only the umpire's earlier games
        prior_games[row], raw[row], weighted[row] = count, raw_pitches, weighted_pitches
        scores[row] = 100 * weighted_residual / (weighted_pitches + prior_pitches)
        weighted_residual += residuals[row]
        weighted_pitches += pitches[row]
        raw_pitches += pitches[row]
        count += int(counted[row])  # a game finished later is not an earlier game
    result = pd.DataFrame(
        {
            "prior_games": prior_games,
            "prior_taken_pitches": raw,
            "prior_weighted_pitches": weighted,
            "umpire_score": scores,
        },
        index=officiated.index,
    )
    return result.reindex(games.index)


def umpire_game_frame(
    connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS
) -> pd.DataFrame:
    """Rows of ``gold.umpire_game``."""
    games = game_calls_frame(connection, settings)
    scores = recency_weighted_scores(
        games, settings.umpire_half_life_days, settings.umpire_prior_pitches
    )
    games = games.join(scores)
    games["umpire_category"] = categorize(games["umpire_score"], settings)
    return games


class ScoreFit(BaseModel):
    """How well pre-game scores predict the calls in the game itself."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    games: int
    mse: float
    """Taken-pitch-weighted squared error of the game's residual per 100 against the score."""
    slope: float
    """Least-squares slope of the game's residual on the score (1 = calibrated)."""


def score_fit(games: pd.DataFrame, scores: pd.Series[float], seasons: tuple[int, int]) -> ScoreFit:
    """:class:`ScoreFit` on the games of ``seasons`` (inclusive) with an umpire and calls."""
    scored = games.assign(score=scores)
    scored = scored[
        scored["season"].between(*seasons) & scored["score"].notna() & scored["taken_pitches"].gt(0)
    ]
    actual = 100 * scored["adjusted_residual"] / scored["taken_pitches"]
    weights = scored["taken_pitches"] / scored["taken_pitches"].sum()
    mse = float((weights * (actual - scored["score"]) ** 2).sum())
    score_mean = float((weights * scored["score"]).sum())
    actual_mean = float((weights * actual).sum())
    covariance = float((weights * (scored["score"] - score_mean) * (actual - actual_mean)).sum())
    variance = float((weights * (scored["score"] - score_mean) ** 2).sum())
    return ScoreFit(games=len(scored), mse=mse, slope=covariance / variance)


TUNING_SEASONS: Final[tuple[int, int]] = (2017, GRADER_LAST_TRAINING_SEASON)
"""Seasons the recency weighting is chosen on (2016 is the first history)."""
HALF_LIVES: Final[tuple[float | None, ...]] = (90.0, 180.0, 365.0, 545.0, 730.0, 1095.0, None)
PRIOR_PITCHES: Final[tuple[float, ...]] = (250.0, 530.0, 800.0, 1200.0, 1800.0, 2500.0)


def tune_umpire_score(games: pd.DataFrame) -> pd.DataFrame:
    """Score fit on :data:`TUNING_SEASONS` for every half-life × prior-pitches pair."""
    rows = []
    for half_life in HALF_LIVES:
        for prior in PRIOR_PITCHES:
            scores = recency_weighted_scores(games, half_life, prior)["umpire_score"]
            fit = score_fit(games, scores, TUNING_SEASONS)
            rows.append({"half_life_days": half_life, "prior_pitches": prior, **fit.model_dump()})
    return pd.DataFrame(rows).sort_values("mse")


# ---------------------------------------------------------------------------
# Starters' border-pitch share
# ---------------------------------------------------------------------------
def starter_pitches_sql(settings: UmpireSettings = SETTINGS) -> str:
    """Per starter per game: pitches with a location and border (shadow-region) pitches."""
    half_width = settings.plate_half_width_ft + settings.ball_radius_ft
    return f"""
        WITH starters AS (
            SELECT game_pk, homeSP_ID AS pitcher_id, TRUE AS is_home FROM silver.game_boxscore
            UNION ALL
            SELECT game_pk, awaySP_ID, FALSE FROM silver.game_boxscore
        ),
        located AS (
            SELECT p.game_pk, p.pitcher,
                   greatest(
                       abs(p.plate_x) / {half_width},
                       abs(p.plate_z - (p.sz_top + p.sz_bot) / 2)
                           / ((p.sz_top - p.sz_bot) / 2 + {settings.ball_radius_ft})
                   ) AS zone_distance
            FROM silver.pitches p
            WHERE p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL AND p.sz_top > p.sz_bot
        )
        SELECT s.game_pk, s.pitcher_id, s.is_home, g.season, g.game_date AS start_time,
               count(l.zone_distance) AS pitches,
               count(*) FILTER (WHERE l.zone_distance BETWEEN {settings.shadow_inner}
                                                       AND {settings.shadow_outer}) AS edge_pitches
        FROM starters s
        JOIN silver.games g USING (game_pk)
        LEFT JOIN located l ON l.game_pk = s.game_pk AND l.pitcher = s.pitcher_id
        WHERE s.pitcher_id IS NOT NULL
        GROUP BY ALL
    """


def starter_edge_frame(
    connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS
) -> tuple[pd.DataFrame, ShrinkageEstimate, float]:
    """Rows of ``gold.starter_edge_share``, the shrinkage used and the league share."""
    starts = connection.execute(starter_pitches_sql(settings)).df()
    late = starts["game_pk"].isin(load_finished_later(connection))
    training = starts[(starts["season"] <= GRADER_LAST_TRAINING_SEASON) & (starts["pitches"] > 0)]
    league_share = float(training["edge_pitches"].sum() / training["pitches"].sum())
    by_pitcher_season = training.groupby(["pitcher_id", "season"])[
        ["edge_pitches", "pitches"]
    ].sum()
    shrinkage = shrinkage_from_groups(
        by_pitcher_season["edge_pitches"] - league_share * by_pitcher_season["pitches"],
        by_pitcher_season["pitches"].astype(float),
        by_pitcher_season["pitches"] * league_share * (1 - league_share),
    )
    # a start finished on a later day adds nothing to the career totals
    counted_starts = starts.assign(
        edge_pitches=starts["edge_pitches"].where(~late, 0),
        pitches=starts["pitches"].where(~late, 0),
    )
    prior = prior_career_totals(
        counted_starts, "pitcher_id", ["edge_pitches", "pitches"], ["start_time", "game_pk"]
    )
    starts["prior_starts"] = prior["prior_rows"]
    starts["prior_pitches"] = prior["pitches"]
    starts["edge_share"] = (prior["edge_pitches"] + shrinkage.pseudo_count * league_share) / (
        prior["pitches"] + shrinkage.pseudo_count
    )
    return starts, shrinkage, league_share


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _materialize_frame(
    connection: duckdb.DuckDBPyConnection, build: TableBuild, frame: pd.DataFrame, order: str
) -> int:
    connection.register("_umpire_frame", frame)
    try:
        return materialize_table(connection, build, f"SELECT * FROM _umpire_frame ORDER BY {order}")
    finally:
        connection.unregister("_umpire_frame")


def build_tables(
    connection: duckdb.DuckDBPyConnection, settings: UmpireSettings = SETTINGS
) -> None:
    """Materialise ``gold.umpire_game`` and ``gold.starter_edge_share``."""
    games = umpire_game_frame(connection, settings)
    logger.info(
        "  umpire score: half-life %s days, %.0f prior pitches",
        settings.umpire_half_life_days,
        settings.umpire_prior_pitches,
    )
    _materialize_frame(
        connection,
        TableBuild(
            table=UMPIRE_TABLE,
            layer="gold",
            sources=SOURCES,
            depends_on=(
                "silver.pitches",
                "silver.games",
                "silver.game_crosswalk",
                "bronze.retro_umpires",
                FINISHED_LATER_TABLE,
            ),
            builder=BUILDER_COMMAND,
        ),
        games,
        "start_time, game_pk",
    )
    starts, edge_shrinkage, league_share = starter_edge_frame(connection, settings)
    logger.info(
        "  border share: league %.3f, shrinkage %.0f pitches",
        league_share,
        edge_shrinkage.pseudo_count,
    )
    _materialize_frame(
        connection,
        TableBuild(
            table=EDGE_TABLE,
            layer="gold",
            sources=SOURCES,
            depends_on=(
                "silver.pitches",
                "silver.games",
                "silver.game_boxscore",
                FINISHED_LATER_TABLE,
            ),
            builder=BUILDER_COMMAND,
        ),
        starts,
        "start_time, game_pk, is_home",
    )


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------
class UmpireQualityReport(BaseModel):
    """Coverage and validity checks on both tables."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    umpire_rows: int
    mlb_games: int
    missing_games: int
    duplicate_games: int
    games_without_umpire: int
    """Games with no plate umpire, in the seasons loaded from Retrosheet
    (``retrosheet.config.FIRST_SEASON`` through ``LAST_SEASON``)."""
    games_awaiting_retrosheet: int
    """Games in later seasons, which have no umpire until Retrosheet publishes them."""
    games_without_calls: int
    invalid_category: int
    debut_not_neutral: int
    """An umpire's first plate game must score exactly 0."""
    mean_umpire_score: float | None
    edge_rows: int
    duplicate_starts: int
    starts_without_pitches: int
    edge_share_out_of_range: int
    mean_edge_share: float | None


QUALITY_ZERO_CHECKS: Final[tuple[str, ...]] = (
    "missing_games", "duplicate_games", "invalid_category", "debut_not_neutral",
    "duplicate_starts", "edge_share_out_of_range",
)  # fmt: skip
MAX_GAMES_WITHOUT_UMPIRE: Final[int] = 25
"""The five games the Retrosheet crosswalk does not match, plus a little slack."""


def quality_report(connection: duckdb.DuckDBPyConnection) -> UmpireQualityReport:
    """Compute :class:`UmpireQualityReport` (read-only)."""
    categories = ", ".join(f"'{category}'" for category in UMPIRE_CATEGORIES)
    return UmpireQualityReport(
        umpire_rows=fetch_count(connection, f"SELECT count(*) FROM {UMPIRE_TABLE}"),
        mlb_games=fetch_count(connection, "SELECT count(*) FROM silver.games"),
        missing_games=fetch_count(
            connection,
            f"SELECT count(*) FROM silver.games ANTI JOIN {UMPIRE_TABLE} USING (game_pk)",
        ),
        duplicate_games=fetch_count(
            connection,
            f"SELECT count(*) FROM (SELECT game_pk FROM {UMPIRE_TABLE} GROUP BY 1 HAVING count(*) > 1)",
        ),
        games_without_umpire=fetch_count(
            connection,
            f"SELECT count(*) FROM {UMPIRE_TABLE} "
            f"WHERE umpire_id IS NULL AND season BETWEEN {RETROSHEET_FIRST_SEASON} "
            f"AND {RETROSHEET_LAST_SEASON}",
        ),
        games_awaiting_retrosheet=fetch_count(
            connection,
            f"SELECT count(*) FROM {UMPIRE_TABLE} WHERE season > {RETROSHEET_LAST_SEASON}",
        ),
        games_without_calls=fetch_count(
            connection,
            f"SELECT count(*) FROM {UMPIRE_TABLE} "
            f"WHERE taken_pitches IS NULL AND season >= {PITCHES_FIRST_SEASON}",
        ),
        invalid_category=fetch_count(
            connection,
            f"SELECT count(*) FROM {UMPIRE_TABLE} WHERE umpire_category NOT IN ({categories})",
        ),
        debut_not_neutral=fetch_count(
            connection,
            f"SELECT count(*) FROM {UMPIRE_TABLE} WHERE prior_games = 0 AND umpire_score <> 0",
        ),
        mean_umpire_score=fetch_optional_float(
            connection, f"SELECT avg(umpire_score) FROM {UMPIRE_TABLE}"
        ),
        edge_rows=fetch_count(connection, f"SELECT count(*) FROM {EDGE_TABLE}"),
        duplicate_starts=fetch_count(
            connection,
            f"SELECT count(*) FROM (SELECT game_pk, is_home FROM {EDGE_TABLE} GROUP BY ALL HAVING count(*) > 1)",
        ),
        starts_without_pitches=fetch_count(
            connection,
            f"SELECT count(*) FROM {EDGE_TABLE} JOIN silver.games g USING (game_pk) "
            f"WHERE pitches = 0 AND g.season >= {PITCHES_FIRST_SEASON}",
        ),
        edge_share_out_of_range=fetch_count(
            connection, f"SELECT count(*) FROM {EDGE_TABLE} WHERE NOT edge_share BETWEEN 0 AND 1"
        ),
        mean_edge_share=fetch_optional_float(
            connection, f"SELECT avg(edge_share) FROM {EDGE_TABLE}"
        ),
    )


def build() -> None:
    """Build both tables and enforce their data-quality gates."""
    with connect() as connection:
        logger.info("Umpire tendencies and starters' border share")
        build_tables(connection)
        report = quality_report(connection)
        logger.info("  dq: %s", report.model_dump())
        rules = [
            *zero_rules(report, QUALITY_ZERO_CHECKS),
            range_rule(
                "games_without_umpire", report.games_without_umpire, 0, MAX_GAMES_WITHOUT_UMPIRE
            ),
            range_rule(
                "games_without_calls", report.games_without_calls, 0, MAX_GAMES_WITHOUT_UMPIRE
            ),
            range_rule("starts_without_pitches", report.starts_without_pitches, 0, 50),
            range_rule("mean_umpire_score", report.mean_umpire_score, -0.5, 0.5),
            range_rule("mean_edge_share", report.mean_edge_share, 0.2, 0.6),
        ]
        enforce_quality_rules(connection, UMPIRE_TABLE, rules)


# ---------------------------------------------------------------------------
# Model features (added to platinum.game_features by data_pipeline.add_umpire)
# ---------------------------------------------------------------------------
CATEGORY_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"umpire_{category}" for category in UMPIRE_CATEGORIES
)
"""One 0/1 column per category; all 0 for a game without a plate umpire."""
SCORE_COLUMN: Final[str] = "umpire_score"
EDGE_GAP_COLUMN: Final[str] = "sp_edge_share_diff"
"""Home starter's pre-game border share minus the away starter's."""
FLAG_COLUMN: Final[str] = "umpire_pitcher_friendly_flag"
"""1 when the umpire's pre-game score is ≥ :attr:`UmpireSettings.pitcher_friendly_flag_from`
(pitcher-friendly or most pitcher-friendly), else 0 (also 0 without a plate umpire)."""
INTERACTION_COLUMN: Final[str] = "umpire_score_x_edge_gap"
"""Umpire score × border-share gap: a pitcher-friendly umpire (positive score) should
help the side whose starter works the edges more (positive gap)."""


def umpire_features(
    umpire_rows: pd.DataFrame, home_share: pd.Series[float], away_share: pd.Series[float]
) -> pd.DataFrame:
    """Category indicators, the flag, the score, the border-share gap and their interaction.

    ``umpire_rows`` carries ``umpire_score`` and ``umpire_category`` aligned with the
    starters' pre-game shares.
    """
    columns: dict[str, pd.Series[float]] = {
        column: (umpire_rows["umpire_category"] == category).astype(float)
        for category, column in zip(UMPIRE_CATEGORIES, CATEGORY_COLUMNS, strict=True)
    }
    gap = home_share - away_share
    columns[FLAG_COLUMN] = (
        umpire_rows["umpire_score"] >= SETTINGS.pitcher_friendly_flag_from
    ).astype(float)
    columns["home_sp_edge_share"] = home_share
    columns["away_sp_edge_share"] = away_share
    columns[SCORE_COLUMN] = umpire_rows["umpire_score"]
    columns[EDGE_GAP_COLUMN] = gap
    columns[INTERACTION_COLUMN] = umpire_rows["umpire_score"] * gap
    return pd.DataFrame(columns, index=umpire_rows.index)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build umpire tendencies and border shares")
    parser.add_argument("--check", action="store_true", help="data-quality report, no writes")
    parser.add_argument(
        "--tune",
        action="store_true",
        help=f"umpire-score recency sweep on seasons {TUNING_SEASONS[0]}-{TUNING_SEASONS[1]}, no writes",
    )
    arguments = parser.parse_args(argv)
    if arguments.check or arguments.tune:
        with connect(read_only=True) as connection:
            if arguments.check:
                print("dq:", quality_report(connection).model_dump())
            if arguments.tune:
                print(tune_umpire_score(game_calls_frame(connection)).to_string(index=False))
        return 0
    build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
