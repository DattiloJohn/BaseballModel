"""Tables made for the Baseball Analysis page, which the warehouse does not hold.

In plain words: a dashboard about teams needs wins, and ``silver.team_game`` has only runs. Each query here
is exported like a warehouse table and travels with the page, so the SQL the page shows under a chart
gives the same numbers in the warehouse.

The player lines list who batted and pitched in each game, for a click on a game in the Team Performance log.

They describe finished games, so no player line may be a feature of that game's model. ``won``,
``run_difference``, ``games_over_500`` and ``opponent_record`` include the game itself or the whole season,
so none of them may be a feature of a model.
"""

from __future__ import annotations

from typing import Final

from src.modeling.player_lines import player_lines_sql
from src.players.season_stats import pitching_lines_sql

PREPARED_SCHEMA: Final[str] = "page"
"""The group the page lists these tables under."""

CLUB_SQL: Final[str] = """\
    SELECT team_id, arg_max(team_name, local_date) AS name
    FROM silver.team_game
    GROUP BY team_id"""
"""Each club under its latest name."""

TEAM_GAMES_SQL: Final[str] = f"""\
WITH club AS (
{CLUB_SQL}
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

_SIDE: Final[str] = """\
JOIN silver.games AS g USING (game_pk)
JOIN club ON club.team_id = CASE WHEN is_home THEN g.home_team_id ELSE g.away_team_id END"""
"""Names the club a player's line is for."""

BATTING_LINES_SQL: Final[str] = f"""\
WITH club AS (
{CLUB_SQL}
), counted AS ({player_lines_sql("batter")}
), batted AS (
    SELECT game_pk, batter_id AS player_id, NOT is_top_inning AS is_home,
           arg_max(batter_name, at_bat_index) AS player, min(at_bat_index) AS entered,
           sum(rbi) AS rbi, count(*) FILTER (WHERE event_type LIKE 'sac_fly%') AS sac_flies
    FROM bronze.mlb_pbp_plays
    GROUP BY ALL
), ran AS (
    SELECT r.game_pk, r.runner_id AS player_id, NOT p.is_top_inning AS is_home,
           arg_max(r.runner_name, r.at_bat_index) AS player, min(r.at_bat_index) AS entered,
           count(*) FILTER (WHERE r.is_scoring_event) AS runs,
           count(DISTINCT (r.at_bat_index, r.play_index))
               FILTER (WHERE r.movement_reason LIKE 'r_stolen_base%') AS stolen_bases
    FROM bronze.mlb_pbp_runners AS r
    JOIN bronze.mlb_pbp_plays AS p USING (game_pk, at_bat_index)
    GROUP BY ALL
), appeared AS (   -- a pinch runner has no plate appearance, a batter may never reach base
    SELECT game_pk, player_id, is_home, coalesce(batted.player, ran.player) AS player,
           least(batted.entered, ran.entered) AS entered, rbi, sac_flies, runs, stolen_bases
    FROM batted
    FULL JOIN ran USING (game_pk, player_id, is_home)
), carded AS (   -- a starter taken out before batting or running is still in the box score
    FROM appeared
    UNION ALL BY NAME
    SELECT game_pk, mlbam_id AS player_id, is_home, player_name AS player
    FROM silver.lineup_actual AS starting
    ANTI JOIN appeared AS a
        ON a.game_pk = starting.game_pk AND a.player_id = starting.mlbam_id
        AND a.is_home = starting.is_home
    WHERE game_pk IN (SELECT game_pk FROM batted)
)
SELECT game_pk, CAST(g.season AS INTEGER) AS season, g.local_date AS game_date,
       club.name AS team, player, lineup.batting_order AS lineup_spot,
       CAST(coalesce(pa, 0) AS INTEGER) AS plate_appearances,
       CAST(coalesce(pa - bb - ibb - hbp - no_woba - sac_flies, 0) AS INTEGER) AS at_bats,
       CAST(coalesce(carded.runs, 0) AS INTEGER) AS runs,
       CAST(coalesce(singles + doubles + triples + hr, 0) AS INTEGER) AS hits,
       CAST(coalesce(doubles, 0) AS INTEGER) AS doubles,
       CAST(coalesce(triples, 0) AS INTEGER) AS triples,
       CAST(coalesce(hr, 0) AS INTEGER) AS home_runs,
       CAST(coalesce(rbi, 0) AS INTEGER) AS rbi,
       CAST(coalesce(bb + ibb, 0) AS INTEGER) AS walks,
       CAST(coalesce(k, 0) AS INTEGER) AS strikeouts,
       CAST(coalesce(stolen_bases, 0) AS INTEGER) AS stolen_bases
FROM carded
LEFT JOIN counted USING (game_pk, player_id, is_home)
{_SIDE}
LEFT JOIN silver.lineup_actual AS lineup
    ON lineup.game_pk = carded.game_pk AND lineup.is_home = carded.is_home
    AND lineup.mlbam_id = carded.player_id
ORDER BY game_pk, team, lineup_spot, entered, player"""

PITCHING_LINES_SQL: Final[str] = f"""\
WITH club AS (
{CLUB_SQL}
), charged AS ({pitching_lines_sql()}
), pitched AS (
    SELECT game_pk, pitcher_id AS player_id, bool_or(is_top_inning) AS is_home,
           arg_max(pitcher_name, at_bat_index) AS player, min(at_bat_index) AS entered,
           count(*) FILTER (WHERE event_type = 'home_run') AS home_runs
    FROM bronze.mlb_pbp_plays
    GROUP BY ALL
), came_in AS (   -- a reliever gone before the appearance ended is named on none of its plays
    SELECT e.game_pk, e.player_id, bool_or(p.is_top_inning) AS is_home,
           min(e.at_bat_index) AS entered,
           arg_min(e.event_index, e.at_bat_index) AS substituted   -- two can enter in one at bat
    FROM bronze.mlb_pbp_events AS e
    JOIN bronze.mlb_pbp_plays AS p USING (game_pk, at_bat_index)
    WHERE e.event_type = 'pitching_substitution'
    GROUP BY ALL
), named AS (
    SELECT player_id, arg_max(player, game_pk) AS player FROM pitched GROUP BY player_id
), official AS (   -- the box score's starter, now and then replaced before facing anyone
    SELECT game_pk, true AS is_home, homeSP_ID AS player_id, homeSP_name AS player
    FROM silver.game_boxscore
    UNION ALL
    SELECT game_pk, false, awaySP_ID, awaySP_name FROM silver.game_boxscore
), mound AS (
    SELECT game_pk, player_id FROM pitched
    UNION
    SELECT game_pk, player_id FROM charged
    UNION
    SELECT game_pk, player_id FROM came_in   -- some leave after a few pitches, charged nothing
    WHERE (game_pk, player_id) IN (SELECT game_pk, pitcher FROM silver.pitches)
    UNION
    SELECT game_pk, player_id FROM official
    WHERE player_id IS NOT NULL AND game_pk IN (SELECT game_pk FROM pitched)
), lines AS (
    SELECT game_pk, player_id,
           coalesce(pitched.is_home, official.is_home, came_in.is_home) AS is_home,
           coalesce(pitched.player, official.player, named.player) AS player,
           coalesce(pitched.entered, came_in.entered) AS entered,
           came_in.substituted, player_id,
           official.player_id IS NULL AS unlisted,
           pitching_outs, hits_allowed, runs_allowed, earned_runs, walks_allowed, strikeout_total,
           home_runs
    FROM mound
    LEFT JOIN pitched USING (game_pk, player_id)
    LEFT JOIN charged USING (game_pk, player_id)
    LEFT JOIN official USING (game_pk, player_id)
    LEFT JOIN came_in USING (game_pk, player_id)
    LEFT JOIN named USING (player_id)
), ordered AS (   -- the official starter leads; without a box score, the first to pitch
    SELECT *, row_number() OVER (
        PARTITION BY game_pk, is_home ORDER BY unlisted, entered, substituted, player_id
    ) AS nth
    FROM lines
)
SELECT game_pk, CAST(g.season AS INTEGER) AS season, g.local_date AS game_date,
       club.name AS team, player,
       CASE WHEN nth = 1 THEN 'Starter' ELSE 'Reliever' END AS role,
       CAST(coalesce(pitching_outs, 0) // 3 + (coalesce(pitching_outs, 0) % 3) / 10 AS DOUBLE)
           AS innings_pitched,
       CAST(coalesce(hits_allowed, 0) AS INTEGER) AS hits_allowed,
       CAST(coalesce(runs_allowed, 0) AS INTEGER) AS runs_allowed,
       CAST(coalesce(earned_runs, 0) AS INTEGER) AS earned_runs,
       CAST(coalesce(walks_allowed, 0) AS INTEGER) AS walks_allowed,
       CAST(coalesce(strikeout_total, 0) AS INTEGER) AS strikeouts,
       CAST(coalesce(home_runs, 0) AS INTEGER) AS home_runs_allowed
FROM ordered
{_SIDE}
ORDER BY game_pk, team, nth"""

PREPARED_TABLES: Final[dict[str, str]] = {
    f"{PREPARED_SCHEMA}.team_games": TEAM_GAMES_SQL,
    f"{PREPARED_SCHEMA}.batting_lines": BATTING_LINES_SQL,
    f"{PREPARED_SCHEMA}.pitching_lines": PITCHING_LINES_SQL,
}
"""Each prepared table and the warehouse query that makes it."""
