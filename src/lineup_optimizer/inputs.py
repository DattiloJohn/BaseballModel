"""Plate appearances for the hitter model, and the five yes/no steps that make up an outcome.

In plain words: loads every plate appearance with who, where and what happened, and splits each
result into a short series of yes/no questions.

The package's only warehouse reader (read-only). Intentional walks, catcher interference,
sacrifice bunts and pitchers batting are left out: none shows how a hitter hits.
"""

from __future__ import annotations

from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.modeling.player_lines import RUNNER_EVENTS
from src.warehouse.finished_later import load_finished_later

OUTCOMES: Final[tuple[str, ...]] = ("out", "strikeout", "free", "single", "double", "triple", "hr")
OUT, STRIKEOUT, FREE, SINGLE, DOUBLE, TRIPLE, HOMER = range(len(OUTCOMES))
STEPS: Final[tuple[str, ...]] = ("free", "strikeout", "hr", "hit", "extra")
"""Free base? If not, strikeout? If not, homer? If not, hit? If a hit, extra bases?"""
SKIPPED_EVENTS: Final[tuple[str, ...]] = (
    *RUNNER_EVENTS,
    "intent_walk",
    "catcher_interf",
    "sac_bunt",
    "sac_bunt_double_play",
    "game_advisory",
)


def plate_appearance_filter_sql() -> str:
    """Condition on ``bronze.mlb_pbp_plays`` that keeps the plate appearances a hitter decides."""
    skipped = ", ".join(f"'{event}'" for event in SKIPPED_EVENTS)
    return (
        f"is_complete AND event_type NOT IN ({skipped})"
        " AND NOT regexp_matches(event_type, '^(stolen_base|caught_stealing|pickoff)')"
    )


def outcome_case_sql() -> str:
    """The code in :data:`OUTCOMES` of a plate appearance's ``event_type``."""
    return f"""
        CASE WHEN event_type LIKE 'strikeout%' THEN {STRIKEOUT}
             WHEN event_type IN ('walk', 'hit_by_pitch') THEN {FREE}
             WHEN event_type = 'single' THEN {SINGLE}
             WHEN event_type = 'double' THEN {DOUBLE}
             WHEN event_type = 'triple' THEN {TRIPLE}
             WHEN event_type = 'home_run' THEN {HOMER} ELSE {OUT} END"""


def pitchers_sql() -> str:
    """``id`` of everyone who has faced more batters than he has plate appearances."""
    return f"""
        SELECT faced.id
        FROM (SELECT pitcher_id AS id, count(*) AS n FROM bronze.mlb_pbp_plays
              WHERE {plate_appearance_filter_sql()} GROUP BY 1) faced
        LEFT JOIN (SELECT batter_id AS id, count(*) AS n FROM bronze.mlb_pbp_plays
                   WHERE {plate_appearance_filter_sql()} GROUP BY 1) batted USING (id)
        WHERE faced.n > coalesce(batted.n, 0)"""


def plate_appearances_sql() -> str:
    """One row per plate appearance of the seasons between two parameters, oldest first."""
    return f"""
        SELECT p.game_pk, CAST(p.at_bat_index AS INTEGER) AS at_bat,
               CAST(g.season AS INTEGER) AS season,
               CAST(g.local_date AS TIMESTAMP) AS day, p.batter_id, p.pitcher_id,
               coalesce(i.venue_id, -1) AS venue_id, p.bat_side = 'L' AS bats_left,
               p.pitch_hand = 'L' AS throws_left, NOT p.is_top_inning AS batter_home,
               CAST(g.season - x.birth_year AS DOUBLE) AS age,
               {outcome_case_sql()} AS outcome
        FROM (SELECT * FROM bronze.mlb_pbp_plays WHERE {plate_appearance_filter_sql()}) p
        JOIN silver.games g USING (game_pk)
        LEFT JOIN bronze.mlb_schedule_info i USING (game_pk)
        LEFT JOIN silver.player_xwalk x ON x.mlbam_id = p.batter_id
        WHERE g.season BETWEEN ? AND ? AND p.batter_id NOT IN ({pitchers_sql()})
        ORDER BY g.game_date, p.game_pk, p.at_bat_index
    """


def load_plate_appearances(
    connection: duckdb.DuckDBPyConnection, first_season: int, last_season: int
) -> pd.DataFrame:
    """The plate appearances with ``counted`` (False: the game ended on a later day).

    Raises:
        ValueError: If a key is missing.
    """
    rows = connection.execute(plate_appearances_sql(), [first_season, last_season]).df()
    keys = ["batter_id", "pitcher_id", "bats_left", "throws_left", "outcome", "day"]
    if rows[keys].isna().any().any():
        raise ValueError("a plate appearance has no batter, pitcher, side, outcome or day")
    rows["age"] = rows["age"].fillna(rows["age"].median())
    rows["counted"] = ~rows["game_pk"].isin(load_finished_later(connection))
    return rows


def step_results(
    outcome: NDArray[np.int64],
) -> dict[str, tuple[NDArray[np.bool_], NDArray[np.bool_]]]:
    """Per step: which plate appearances reach it, and which of all of them answer yes."""
    free, strikeout, homer = outcome == FREE, outcome == STRIKEOUT, outcome == HOMER
    extra = np.isin(outcome, (DOUBLE, TRIPLE))
    hit = extra | (outcome == SINGLE)
    in_play = ~free & ~strikeout
    return {
        "free": (np.ones(len(outcome), dtype=bool), free),
        "strikeout": (~free, strikeout),
        "hr": (in_play, homer),
        "hit": (in_play & ~homer, hit),
        "extra": (hit, extra),
    }


def outcome_probabilities(
    steps: dict[str, NDArray[np.float64]], triple_share: NDArray[np.float64] | float
) -> NDArray[np.float64]:
    """Chances of the seven :data:`OUTCOMES` (last axis) from the five step chances."""
    contact = (1 - steps["free"]) * (1 - steps["strikeout"])
    in_park = contact * (1 - steps["hr"])
    hit = in_park * steps["hit"]
    extra = hit * steps["extra"]
    parts = [
        in_park - hit,
        (1 - steps["free"]) * steps["strikeout"],
        steps["free"],
        hit - extra,
        extra * (1 - triple_share),
        extra * triple_share,
        contact * steps["hr"],
    ]
    result: NDArray[np.float64] = np.stack(parts, axis=-1)
    return result
