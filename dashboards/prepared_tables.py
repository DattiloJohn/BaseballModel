"""Tables made for the Baseball Analysis page, which the warehouse does not hold.

In plain words: a dashboard about teams needs wins, and ``silver.team_game`` has only runs. Each query here
is exported like a warehouse table and travels with the page, so the SQL the page shows under a chart
gives the same numbers in the warehouse.

They describe finished games. ``won``, ``run_difference``, ``games_over_500`` and ``opponent_record`` include
the game itself or the whole season, so none of them may be a feature of a model.
"""

from __future__ import annotations

from typing import Final

PREPARED_SCHEMA: Final[str] = "page"
"""The group the page lists these tables under."""

TEAM_GAMES_SQL: Final[str] = """\
WITH club AS (
    SELECT team_id, arg_max(team_name, local_date) AS name
    FROM silver.team_game
    GROUP BY team_id
), season_record AS (
    SELECT season, team_id,
           avg(CASE WHEN runs_scored <> runs_allowed THEN CAST(runs_scored > runs_allowed AS INTEGER) END) AS win_rate
    FROM silver.team_game
    GROUP BY season, team_id
)
SELECT t.game_pk, t.season, t.local_date AS game_date, club.name AS team, rival.name AS opponent,
       CASE WHEN t.is_home THEN 'Home' ELSE 'Away' END AS venue,
       CASE sign(t.runs_scored - t.runs_allowed) WHEN 1 THEN 'Win' WHEN -1 THEN 'Loss' ELSE 'Tie' END AS result,
       CASE WHEN t.runs_scored <> t.runs_allowed THEN CAST(t.runs_scored > t.runs_allowed AS INTEGER) END AS won,
       t.runs_scored, t.runs_allowed,
       CAST(t.runs_scored - t.runs_allowed AS INTEGER) AS run_difference,
       CASE WHEN abs(t.runs_scored - t.runs_allowed) <= 1 THEN '1 run'
            WHEN abs(t.runs_scored - t.runs_allowed) <= 4 THEN '2 to 4 runs' ELSE '5 or more' END AS margin,
       CASE WHEN rival_record.win_rate >= 0.5 THEN '.500 or better' ELSE 'Under .500' END AS opponent_record,
       CAST(row_number() OVER so_far AS INTEGER) AS game_number,
       CAST(sum(sign(t.runs_scored - t.runs_allowed)) OVER so_far AS INTEGER) AS games_over_500
FROM silver.team_game AS t
JOIN silver.games AS g USING (game_pk)
JOIN club USING (team_id)
JOIN club AS rival ON rival.team_id = t.opponent_id
JOIN season_record AS rival_record ON rival_record.season = t.season AND rival_record.team_id = t.opponent_id
WINDOW so_far AS (PARTITION BY t.season, t.team_id ORDER BY g.game_date, t.game_pk ROWS UNBOUNDED PRECEDING)
ORDER BY t.season, game_date, t.game_pk, venue"""

PREPARED_TABLES: Final[dict[str, str]] = {f"{PREPARED_SCHEMA}.team_games": TEAM_GAMES_SQL}
"""Each prepared table and the warehouse query that makes it."""
