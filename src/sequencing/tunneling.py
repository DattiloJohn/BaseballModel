"""Consecutive-pitch tunneling: how alike two pitches look early and how far they end up apart.

In plain words: measures how alike two pitches in a row look before they separate.

**This is a trajectory-fit approximation, not a measurement of what a hitter sees.** It reuses
the repository's tunnel geometry (:mod:`src.pitch_metrics.pitch_tunnel`, after Long, Judge and
Pavlidis' tunnel point at 23.8 ft, Baseball Prospectus 2017): Statcast's constant-acceleration
fit of each pitch gives its position at the release point, at the commit point and at the plate.
For a pitch and the previous pitch of the same plate appearance:

* ``release_sep``: distance between the two release points (ft);
* ``commit_sep``: distance between the two pitches at the commit point (ft), small is deceptive;
* ``plate_sep``: distance between them at the front of the plate, in every season (ft);
* ``late_break = plate_sep - commit_sep``: how far they come apart after the commit point;
* ``tunnel_ratio = late_break / (release_sep + commit_sep + 0.10)``: late separation per unit of
  early separation, the pair score of ``gold.pitch_tunnel_game`` applied pitch by pitch.

**It did not add predictive power.** ``tunnel_gate`` (README, 2026-09-27) fitted nested models of
whiff, chase and CSW with current-pitch, sequence and tunnel blocks and the tunnel block did not
beat the sequence block, so tunnel inputs were dropped from the v2 game model. Here the pair
geometry is offered as a candidate block of the next-pitch model, and the effectiveness table
reports the plain relation inside each pitch pair type (high against low ``tunnel_ratio``) with
an interval, so nobody has to take the score on trust.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import duckdb
import numpy as np
import pandas as pd

from src.core.sql_helpers import SqlText
from src.pitch_metrics.pitch_tunnel import SEPARATION_FLOOR_FT, position_at_commit_point_sql
from src.sequencing.data import SEQUENCE_KEY
from src.sequencing.outcomes import calculate_sequence_outcome_metrics
from src.sequencing.stats import MIN_PITCHES
from src.statcast.fit_reference import pitches_at_reference_sql
from src.statcast.pitch_trajectory import plate_at_front_sql
from src.warehouse.warehouse import connect

GEOMETRY_COLUMNS: Final[tuple[str, ...]] = (
    "release_sep", "commit_sep", "plate_sep", "late_break", "tunnel_ratio",
)  # fmt: skip
TUNNEL_RATES: Final[tuple[str, ...]] = ("whiff_per_swing", "chase_rate", "csw_rate")
MIN_PAIR_PITCHES: Final[int] = 400


def pair_geometry_sql(seasons: Sequence[int] = ()) -> SqlText:
    """SQL: separations of each pitch from the previous one (same pitcher, plate appearance).

    Keyed like ``gold.pitch_sequence``. Both pitches need a full trajectory fit and a release
    point, as in :func:`src.pitch_metrics.tunnel_gate.pitch_pairs_sql`.
    """
    commit_x, commit_z = position_at_commit_point_sql("p")
    season_filter = (
        f"AND game_year IN ({', '.join(str(int(season)) for season in seasons)})" if seasons else ""
    )
    return f"""
        WITH p AS (
            SELECT game_pk, at_bat_number, pitch_number, pitcher, plate_x, plate_z,
                   release_pos_x AS rx, release_pos_y AS ry, release_pos_z AS rz,
                   vx0, vy0, vz0, ax, ay, az, game_year
            FROM {pitches_at_reference_sql()} AS pitch
            WHERE vy0 IS NOT NULL AND ay IS NOT NULL AND release_pos_x IS NOT NULL
              AND plate_x IS NOT NULL {season_filter}
        ), c AS (SELECT p.*, {commit_x} AS xc, {commit_z} AS zc,
                          {plate_at_front_sql("p", "x")} AS xp,
                          {plate_at_front_sql("p", "z")} AS zp FROM p)
        SELECT cur.game_pk, cur.at_bat_number, cur.pitch_number,
               sqrt((cur.rx-prev.rx)*(cur.rx-prev.rx) + (cur.rz-prev.rz)*(cur.rz-prev.rz))
                   AS release_sep,
               sqrt((cur.xc-prev.xc)*(cur.xc-prev.xc) + (cur.zc-prev.zc)*(cur.zc-prev.zc))
                   AS commit_sep,
               sqrt((cur.xp-prev.xp)*(cur.xp-prev.xp)
                    + (cur.zp-prev.zp)*(cur.zp-prev.zp)) AS plate_sep,
               plate_sep - commit_sep AS late_break,
               late_break / (release_sep + commit_sep + {SEPARATION_FLOOR_FT}) AS tunnel_ratio
        FROM c cur
        JOIN c prev ON prev.game_pk = cur.game_pk AND prev.at_bat_number = cur.at_bat_number
                   AND prev.pitch_number = cur.pitch_number - 1 AND prev.pitcher = cur.pitcher
    """


def load_pair_geometry(
    seasons: Sequence[int] = (), connection: duckdb.DuckDBPyConnection | None = None
) -> pd.DataFrame:
    """The separations for the given seasons (all when empty), read-only."""
    sql = pair_geometry_sql(seasons)
    if connection is not None:
        return connection.execute(sql).df()
    with connect(read_only=True) as owned:
        return owned.execute(sql).df()


def attach_pair_geometry(pitches: pd.DataFrame, geometry: pd.DataFrame) -> pd.DataFrame:
    """Pitches with their pair separations (missing without a trajectory on both pitches)."""
    return pitches.merge(geometry, on=list(SEQUENCE_KEY), how="left")


def calculate_pitch_tunneling_metrics(
    pitches: pd.DataFrame, min_pitches: int = MIN_PAIR_PITCHES
) -> pd.DataFrame:
    """Per pitch pair (previous class to this class): geometry and what the pair earns.

    Args:
        pitches: Rows with the pair separations (:func:`attach_pair_geometry`).
        min_pitches: Smallest pair kept.

    Returns:
        One row per ``prev1_class > cur_class`` with ``pitches``; the mean of each geometry
        column; ``velocity_change``; the pair's outcome rates (``whiff_per_swing``,
        ``chase_rate``, ``csw_rate``) with their intervals; and, for each rate,
        ``<rate>_high_minus_low``: the rate of the pair's top third of ``tunnel_ratio`` minus its
        bottom third, with ``_se`` (a two-proportion standard error). It is an association
        between a trajectory score and an outcome, not evidence that deception caused it.
    """
    frame = pitches.dropna(subset=["tunnel_ratio", "prev1_class", "cur_class"]).copy()
    frame["pair"] = frame["prev1_class"] + ">" + frame["cur_class"]
    frame["velocity_change"] = frame["cur_speed"] - frame["prev1_speed"]
    table = calculate_sequence_outcome_metrics(frame, ["pair"], TUNNEL_RATES)
    means = frame.groupby("pair")[[*GEOMETRY_COLUMNS, "velocity_change"]].mean().reset_index()
    table = table.merge(means, on="pair")
    table = table[table["pitches"] >= min_pitches].reset_index(drop=True)
    rank = frame.groupby("pair")["tunnel_ratio"].rank(pct=True)
    frame["tier"] = np.select([rank <= 1 / 3, rank > 2 / 3], ["low", "high"], "mid")
    split = calculate_sequence_outcome_metrics(
        frame[frame["tier"].isin(["low", "high"])], ["pair", "tier"], TUNNEL_RATES
    )
    for rate in TUNNEL_RATES:
        wide = split.pivot(index="pair", columns="tier", values=[rate, f"{rate}_n"])
        difference = wide[(rate, "high")] - wide[(rate, "low")]
        variance = sum(
            wide[(rate, tier)] * (1 - wide[(rate, tier)]) / wide[(f"{rate}_n", tier)]
            for tier in ("high", "low")
        )
        table[f"{rate}_high_minus_low"] = table["pair"].map(difference.to_dict())
        table[f"{rate}_high_minus_low_se"] = table["pair"].map(
            pd.Series(np.sqrt(variance)).to_dict()
        )
    table["low_sample"] = table["pitches"] < MIN_PITCHES
    return table.sort_values("pitches", ascending=False).reset_index(drop=True)
