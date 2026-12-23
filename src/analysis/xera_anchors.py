"""Per-season league anchors for the xERA scale: league xwOBA, league ERA, runs per wOBA point.

In plain words: finds each season's league averages, which set the scale of the "expected ERA"
statistic.

**Analysis only.** The feature pipeline uses fixed anchors
(:data:`src.features.data_pipeline.XERA_LEAGUE_WOBA` and the two beside it) for every season.
That is harmless for the models: a fixed affine map keeps xwOBA's ordering, and the home/away
diff cancels the anchors. As an ERA, though, the result can't be compared across seasons. This
module computes each season's own anchors so xERA can be read as an ERA in its own season.
Nothing is written to the warehouse.

The wOBA scale
--------------
Statcast's ``woba_value`` uses the same weights every season (BB/HBP 0.70, 1B 0.90, 2B 1.25,
3B 1.60, HR 2.00, a batter reaching on an error or fielder's choice counted as a single). Its
league wOBA is therefore about .33, not FanGraphs' .32. The anchors here are on that same
Statcast scale, since that is the scale ``teamSP_sc_xera`` uses.

* ``lg_woba`` / ``lg_xwoba``: league wOBA and *full* xwOBA, which is xwOBAcon on batted balls
  and ``woba_value`` on everything else. This is the same definition as
  ``sp_xwobafull_num / sp_wobadenom_sum`` in ``statcast_aggregates``. ``lg_xwoba`` is the
  anchor for xERA.
* ``lg_era``: 27 x earned runs / outs, from the MLB Stats API team pitching totals.
* ``runs_per_woba_point_linear``: the linear-weights slope
  ``9 x (wOBA PA per inning) x (ER / R) / wOBA scale``. Here *wOBA scale* is the number of
  Statcast wOBA points per run above an out, measured from ``delta_run_exp``.
* ``runs_per_woba_point_team_fit``: the slope of team ERA on team wOBA allowed, within the
  season (30 teams, so noisy).

The team-level fit pooled over seasons is about 30, close to the fixed constant. The
linear-weights slope is about 27: it measures a marginal change at the league average, and
the spread between teams is a little steeper. Leave-one-season-out, the pooled 30 predicted
team ERA best (RMSE 0.15 from actual wOBA). Use the per-season *levels* with a slope of about
30. The per-season slope columns are there to show the slope barely moves.

CLI
---
    python -m src.analysis.xera_anchors              # print the table, write the CSV
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import duckdb
import pandas as pd
import requests

from src.core.config import get_logger
from src.core.http_client import JsonGetter, RetryPolicy, with_retries
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

TEAM_STATS_URL: Final[str] = "https://statsapi.mlb.com/api/v1/teams/stats"
REQUEST_TIMEOUT_SECONDS: Final[float] = 30.0
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=3, first_wait_seconds=2.0, growth="exponential"
)
OUTS_PER_NINE: Final[int] = 27
DEFAULT_OUTPUT: Final[Path] = Path("data/research/xera_anchors.csv")

FULL_XWOBA_SQL: Final[str] = """
    CASE WHEN type = 'X' AND estimated_woba_using_speedangle IS NOT NULL
         THEN estimated_woba_using_speedangle ELSE woba_value END
"""
"""Full xwOBA of one plate appearance, as in ``sp_xwobafull_num``."""


def league_statcast(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """League wOBA, full xwOBA and wOBA scale per regular season, from ``silver.pitches``.

    The wOBA scale is the Statcast wOBA points per run above an out: total ``woba_value`` over
    total (run value - an out's average run value), where run value is ``delta_run_exp`` of the
    plate appearance's last pitch.
    """
    return connection.execute(f"""
        WITH pa AS (
            SELECT game_year AS season, woba_value, woba_denom, delta_run_exp,
                   {FULL_XWOBA_SQL} AS full_xwoba
            FROM silver.pitches
            WHERE game_type = 'R' AND woba_denom > 0
        ),
        valued AS (SELECT * FROM pa WHERE delta_run_exp IS NOT NULL)
        SELECT pa.season,
               SUM(woba_value) / SUM(woba_denom) AS lg_woba,
               SUM(full_xwoba) / SUM(woba_denom) AS lg_xwoba,
               SUM(woba_denom)                   AS woba_pa,
               ANY_VALUE(scale.woba_scale)       AS woba_scale
        FROM pa
        JOIN (
            SELECT season,
                   SUM(woba_value)
                     / (SUM(delta_run_exp)
                        - COUNT(*) * AVG(delta_run_exp) FILTER (WHERE woba_value = 0))
                     AS woba_scale
            FROM valued GROUP BY season
        ) scale USING (season)
        GROUP BY pa.season
        ORDER BY pa.season
    """).df()


def fetch_team_pitching(seasons: Sequence[int], get: JsonGetter = requests.get) -> pd.DataFrame:
    """Each team's regular-season pitching totals from the MLB Stats API.

    Returns:
        One row per (season, team_id) with ``earned_runs``, ``runs`` and ``outs``.
    """
    rows: list[dict[str, int]] = []
    for season in seasons:
        params = {
            "season": season,
            "group": "pitching",
            "stats": "season",
            "sportIds": 1,
            "gameType": "R",
        }

        def request(_attempt: int, params: dict[str, object] = params) -> list[dict[str, object]]:
            response = get(TEAM_STATS_URL, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            splits: list[dict[str, object]] = response.json()["stats"][0]["splits"]
            return splits

        splits = with_retries(request, RETRY_POLICY, retry_on=(requests.RequestException,))
        for split in splits:
            stat = split["stat"]
            team = split["team"]
            assert isinstance(stat, dict) and isinstance(team, dict)
            rows.append(
                {
                    "season": season,
                    "team_id": int(team["id"]),
                    "earned_runs": int(stat["earnedRuns"]),
                    "runs": int(stat["runs"]),
                    "outs": int(stat["outs"]),
                }
            )
    return pd.DataFrame(rows)


def team_woba_allowed(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Each team's regular-season wOBA and full xwOBA allowed, keyed by MLB team id."""
    return connection.execute(f"""
        WITH teams AS (SELECT DISTINCT game_pk, home_id, away_id FROM bronze.mlb_boxscore)
        SELECT p.game_year AS season,
               CASE WHEN p.inning_topbot = 'Top' THEN t.home_id ELSE t.away_id END AS team_id,
               SUM(p.woba_value) / SUM(p.woba_denom)   AS woba,
               SUM({FULL_XWOBA_SQL}) / SUM(p.woba_denom) AS xwoba
        FROM silver.pitches p JOIN teams t USING (game_pk)
        WHERE p.game_type = 'R' AND p.woba_denom > 0
        GROUP BY 1, 2
    """).df()


def within_season_slope(frame: pd.DataFrame, x: str, y: str) -> float:
    """Least-squares slope of ``y`` on ``x`` after removing each season's mean."""
    by_season = frame.groupby("season")
    x_dev = frame[x] - by_season[x].transform("mean")
    y_dev = frame[y] - by_season[y].transform("mean")
    return float((x_dev * y_dev).sum() / (x_dev * x_dev).sum())


def runs_per_woba_point(
    woba_pa: pd.Series[float],
    outs: pd.Series[float],
    earned_share: pd.Series[float],
    woba_scale: pd.Series[float],
) -> pd.Series[float]:
    """ERA points per wOBA point: wOBA PA per nine innings x ER/R / wOBA scale."""
    return OUTS_PER_NINE * woba_pa / outs * earned_share / woba_scale


def xera_anchors(
    connection: duckdb.DuckDBPyConnection, get: JsonGetter = requests.get
) -> tuple[pd.DataFrame, float]:
    """The per-season anchors and the pooled within-season team slope.

    Returns:
        ``(anchors, pooled_slope)``. ``anchors`` has one row per season, with the columns
        listed in the module docstring.
    """
    statcast = league_statcast(connection)
    team_pitching = fetch_team_pitching(statcast["season"].astype(int).tolist(), get)
    league = team_pitching.groupby("season")[["earned_runs", "runs", "outs"]].sum().reset_index()
    anchors = statcast.merge(league, on="season", how="inner", validate="one_to_one")
    anchors["lg_era"] = OUTS_PER_NINE * anchors["earned_runs"] / anchors["outs"]
    anchors["earned_share"] = anchors["earned_runs"] / anchors["runs"]
    anchors["runs_per_woba_point_linear"] = runs_per_woba_point(
        anchors["woba_pa"], anchors["outs"], anchors["earned_share"], anchors["woba_scale"]
    )

    teams = team_woba_allowed(connection).merge(
        team_pitching, on=["season", "team_id"], how="inner", validate="one_to_one"
    )
    teams["era"] = OUTS_PER_NINE * teams["earned_runs"] / teams["outs"]
    per_season_fit = {
        season: within_season_slope(group, "woba", "era")
        for season, group in teams.groupby("season")
    }
    anchors["runs_per_woba_point_team_fit"] = anchors["season"].map(per_season_fit)
    anchors["teams"] = anchors["season"].map(teams.groupby("season").size())
    pooled_slope = within_season_slope(teams, "woba", "era")
    columns = [
        "season",
        "lg_woba",
        "lg_xwoba",
        "lg_era",
        "woba_scale",
        "earned_share",
        "runs_per_woba_point_linear",
        "runs_per_woba_point_team_fit",
        "teams",
    ]
    return anchors[columns], pooled_slope


def main(argv: Sequence[str] | None = None) -> None:
    """Print the anchors and write them to a CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    with connect(read_only=True) as connection:
        anchors, pooled_slope = xera_anchors(connection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    anchors.to_csv(args.output, index=False)
    print(anchors.round(4).to_string(index=False))
    print(f"\npooled within-season team slope: {pooled_slope:.2f} ERA per wOBA point")
    logger.info("wrote %s", args.output)


if __name__ == "__main__":
    main()
