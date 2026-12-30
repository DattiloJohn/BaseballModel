/* What Baseball Analysis has different from the other dashboards: its colors, the words the AI helper knows, and so on.
   The page itself is in sports-core (src/sports_core/dashboard_page/page); scripts/01_page_setup.js there lists every setting. */

// ---- the statistics a viewer added to the percentile cards, one of the lists serve.py keeps
// The store and the card hold them as four lists: the names ticked and the viewer's own statistics, for hitters and for
// pitchers. The page's list code (23_saved_queries.js) wants one list of named items, so they are turned into that and back.
const CARD_KEY = "baseball-analysis-card-v1";
const CARD_STAT_KEYS = ["extras", "pitcherExtras", "custom", "pitcherCustom"];
const cardItems = choice => CARD_STAT_KEYS.flatMap(list => (Array.isArray(choice?.[list]) ? choice[list] : [])
  .map(value => ({ name: `${list}[${value.id ?? value}]`, list, value, at: "" })));
const cardLists = items => Object.fromEntries(CARD_STAT_KEYS.map(list => [list, items.filter(e => e.list === list).map(e => e.value)]));
let shownCardStats = null;   // as this tab last read or saved them: another tab's change is one it has not shown yet
const localCardStats = () => (shownCardStats ??= cardItems(readJson(CARD_KEY, {})));
/** Keeps them in this browser, beside the card's other choices. */
function keepCardStats(items) {
  if (!writeJson(CARD_KEY, { ...readJson(CARD_KEY, {}), ...cardLists(items) })) return false;
  shownCardStats = items;
  return true;
}
// this browser was in step with the store under an older mark: without it, what was deleted elsewhere would be added again
if (localStorage.getItem("baseball-analysis-shared-v2") === null) {
  const mark = localStorage.getItem("baseball-analysis-shared-v1");
  if (mark !== null) try { localStorage.setItem("baseball-analysis-shared-v2", mark); } catch (e) { /* the browser's storage is full */ }
}

/** The tables a question about baseball is likely to need, from its words. */
function baseballTablesFor(question) {
  const HINTS = [
    [/\b(games?|teams?|attendance|duration|ballpark|day of the week|innings?)\b/i, ["bronze.retro_games"]],
    [/\b(hitters?|batters?|hitting|batting|barrels?|sprint|bat speed|home runs?)\b/i, ["gold.batter_card"]],
    [/\b(pitchers?|pitching|xera|era)\b/i, ["gold.pitcher_card"]],
    [/\b(fastballs?|sinkers?|cutters?|sweepers?|sliders?|curve(ball)?s?|change-?ups?|splitters?|four-?seam|4-?seam|pitch (type|usage|mix))\b/i,
      ["gold.pitcher_pitch_usage", "gold.pitcher_card"]],
  ];
  const found = HINTS.filter(([pattern]) => pattern.test(question)).flatMap(([, tables]) => tables);
  const aboutPlayers = /\b(x?woba|exit velo(city)?|hard.?hit|whiff|chase|strikeouts?|walks?|percentiles?)\b/i;
  if (aboutPlayers.test(question) && ![...referencedTables(question), ...found].some(t => t.endsWith("_card"))) found.push("gold.batter_card", "gold.pitcher_card");
  return found;
}
/** The columns that number a team's games. A date alone would leave a doubleheader's two games in no order. */
function gameNumberColumns(names) {
  const time = names.includes("game_start") ? "game_start"
    : names.includes("game_date") && /first pitch|time of/i.test(defOf("game_date")) ? "game_date" : null;
  return time && ["game_pk", "season", "team_id"].every(name => names.includes(name)) ? { season: "season", team: "team_id", time, key: "game_pk" } : null;
}
const CARD_NOTE = grain => `holds one row per (${grain}). Filter on stat; value is the number and percentile is 0-100. ` +
  "When ranking players keep only rows where qualified is true. For names alone use SELECT DISTINCT season, player_id, player_name.";

globalThis.PROJECT_SETTINGS = {
  example_table: "gold.batter_game_stats",
  data_file: "baseball_analysis_data.json",
  how_to_open: "Open the page through python -m dashboards.serve (the dashboards launch configuration) instead of python -m http.server.",
  no_description: "",
  first_chart: { table: "bronze.retro_games", across: "season", up: "duration_minutes" },
  first_query: `-- Average game length by season (Retrosheet)
SELECT season, round(avg(duration_minutes), 1) AS minutes, count(*) AS games
FROM bronze.retro_games
GROUP BY season
ORDER BY season;`,
  ready_dashboards: () => [teamPerformance()],   // 00a_team_dashboard.js
  // a game in the Game log lists who batted and pitched for the club (dashboards/prepared_tables.py)
  row_details: {
    "page.team_games": [
      { title: "Batting", table: "page.batting_lines", match: ["game_pk", "team"], columns: [["player", "Player"], ["lineup_spot", "Spot"],
        ["plate_appearances", "PA"], ["at_bats", "AB"], ["runs", "R"], ["hits", "H"], ["doubles", "2B"], ["triples", "3B"], ["home_runs", "HR"],
        ["rbi", "RBI"], ["walks", "BB"], ["strikeouts", "SO"], ["stolen_bases", "SB"]] },
      { title: "Pitching", table: "page.pitching_lines", match: ["game_pk", "team"], columns: [["player", "Player"], ["role", "Role"],
        ["innings_pitched", "IP", "one"], ["hits_allowed", "H"], ["runs_allowed", "R"], ["earned_runs", "ER"], ["walks_allowed", "BB"],
        ["strikeouts", "SO"], ["home_runs_allowed", "HR"]] },
    ],
  },
  suggested_charts: {
    "bronze.retro_games": [
      { label: "Game length by season (mean, 95% interval)", chart: "line", fields: { x: "season", y: "duration_minutes", agg: "mean" } },
      { label: "Game length distribution, with a normal curve", chart: "histogram", fields: { x: "duration_minutes", bins: 40 }, opts: { overlay: "normal" } },
      { label: "Runs by the home team: a negative binomial over the counts", chart: "histogram", fields: { x: "home_score", bins: 40 }, opts: { overlay: "nbinom" } },
      { label: "Game length by season, as violins", chart: "violin", fields: { y: "duration_minutes", x: "season", shape: "violin" } },
      { label: "Attendance against game length (heatmap)", chart: "heat", fields: { x: "attendance", y: "duration_minutes", bins: 30 } },
      { label: "Mean game length, day against night, by season", chart: "pivot", fields: { r1: "season", c1: "day_night", agg: "mean", y: "duration_minutes" } },
    ],
    "silver.team_game": [
      { label: "Runs scored by season (mean, 95% interval)", chart: "line", fields: { x: "season", y: "runs_scored", agg: "mean" } },
      { label: "Runs scored: a negative binomial over the counts", chart: "histogram", fields: { x: "runs_scored", bins: 40 }, opts: { overlay: "nbinom" } },
      { label: "Runs scored, one panel per season", chart: "histogram", fields: { x: "runs_scored", bins: 40 }, opts: { facet: "season" } },
    ],
    "silver.pitches": [
      { label: "Release speed distribution", chart: "histogram", fields: { x: "release_speed", bins: 60 } },
      { label: "Release point (hexagonal bins)", chart: "scatter", fields: { x: "release_pos_x", y: "release_pos_z", fit: false }, opts: { style: "hex" } },
    ],
    "gold.game_weather": [
      { label: "Temperature against wind speed (heatmap)", chart: "heat", fields: { x: "temperature_f", y: "wind_speed_mph", bins: 30 } },
      { label: "Temperature by season, as violins", chart: "violin", fields: { y: "temperature_f", x: "season", shape: "violin" } },
    ],
  },
  // each date is that season's first game in silver.games
  season_notes: [
    { season: 2020, date: "2020-07-23", label: "2020 · 60-game season, three-batter minimum" },
    { season: 2023, date: "2023-03-30", label: "2023 · pitch clock, shift limits" },
    { season: 2026, date: "2026-03-25", label: "2026 · automated ball-strike challenges" },
  ],
  season_notes_name: "rule changes",
  // Source: the "MLB HEX Color Codes Table" at https://teamcolorcodes.com/mlb-color-codes/ (its Color 1 and Color 2 columns),
  // read 2026-12-05. Nothing here is from memory. The page does not call the columns primary and secondary; the order is its own.
  team_colors: {
    "Arizona Diamondbacks": ["#A71930", "#E3D4AD"], "Atlanta Braves": ["#CE1141", "#13274F"], "Baltimore Orioles": ["#DF4601", "#000000"],
    "Boston Red Sox": ["#BD3039", "#0C2340"], "Chicago Cubs": ["#0E3386", "#CC3433"], "Chicago White Sox": ["#27251F", "#C4CED4"],
    "Cincinnati Reds": ["#C6011F", "#000000"], "Cleveland Guardians": ["#00385D", "#E50022"], "Colorado Rockies": ["#333366", "#C4CED4"],
    "Detroit Tigers": ["#0C2340", "#FA4616"], "Houston Astros": ["#002D62", "#EB6E1F"], "Kansas City Royals": ["#004687", "#BD9B60"],
    "Los Angeles Angels": ["#003263", "#BA0021"], "Los Angeles Dodgers": ["#005A9C", "#EF3E42"], "Miami Marlins": ["#00A3E0", "#EF3340"],
    "Milwaukee Brewers": ["#12284B", "#FFC52F"], "Minnesota Twins": ["#002B5C", "#D31145"], "New York Mets": ["#002D72", "#FF5910"],
    "New York Yankees": ["#003087", "#E4002C"], "Oakland Athletics": ["#003831", "#EFB21E"], "Philadelphia Phillies": ["#E81828", "#002D72"],
    "Pittsburgh Pirates": ["#27251F", "#FDB827"], "San Diego Padres": ["#2F241D", "#FFC425"], "San Francisco Giants": ["#FD5A1E", "#27251F"],
    "Seattle Mariners": ["#0C2C56", "#005C5C"], "St. Louis Cardinals": ["#C41E3A", "#0C2340"], "Tampa Bay Rays": ["#092C5C", "#8FBCE6"],
    "Texas Rangers": ["#003278", "#C0111F"], "Toronto Blue Jays": ["#134A8E", "#1D2D5C"], "Washington Nationals": ["#AB0003", "#14225A"],
  },
  team_aliases: { Athletics: "Oakland Athletics" },   // the same franchise under its 2025 name; Cleveland Indians has no entry in the source
  team_colors_note: " from teamcolorcodes.com",
  team_names_help: "Needs full team names (for example team_name).",
  game_order: "first pitch",
  game_number_columns: gameNumberColumns,
  time_columns: ["game_date", "game_start", "start_time", "first_pitch_ts", "first_pitch_utc", "scheduled_ts",
    "commence_ts", "start_utc", "local_date", "close_ts", "snapshot_ts", "requested_ts"],
  id_columns: ["game_pk", "gamePk", "game_id", "mlb_gamepk"],
  key_columns: ["season", "game_pk", "gamepk", "game_id", "mlbam_id", "player_id", "pitcher_id", "pitcher", "batter", "team_id", "team",
    "pitch_type", "batter_side", "pitcher_hand", "stat", "game_date", "date", "is_home", "home_name", "away_name", "player_name", "name", "month"],
  join_columns: ["gamepk", "playerid", "batter", "pitcher", "teamid"],
  date_join_warning: "a doubleheader's two games get each other's rows. Match on game_pk where you can.",
  ai_subject: "MLB baseball",
  ai_background: "Games, box scores, lineups and the play-by-play (bronze.mlb_pbp_ tables) start in 2000; pitches (silver.pitches, "
    + "Statcast tables) and what is built from them in 2016; Retrosheet weather and umpires in 2015; betting closing prices in 2024.",
  ai_table_help: "Tables with _rolling or _prior in their name, batter_game_stats, pitcher_game_stats, batter_swing_game and bullpen_game_stats " +
    "hold what was known before a game, not what happened in it. ",
  ai_example: "average game length by season",
  ai_tables_for: baseballTablesFor,
  table_notes: {
    "bronze.mlb_pbp_plays": "one row per plate appearance: batter, pitcher, inning, event (strikeout, home run...). For anything a player or team did in a game; join bronze.mlb_boxscore for dates and team names",
    "bronze.mlb_boxscore": "one row per game: date, team names, score, starting pitchers",
    "bronze.retro_games": "one row per game: score, ballpark, attendance, duration, day or night",
    "silver.pitches": "one row per pitch: speed, pitch type, location, exit velocity",
    "silver.player_xwalk": "player ids in each source, with names",
    "silver.teams": "team ids and names",
    "gold.batter_card": "one row per batter, season and stat: season totals and percentiles",
    "gold.pitcher_card": "one row per pitcher, season and stat: season totals and percentiles",
    "gold.batter_card_splits": "batters' season stats against left and right-handed pitchers",
    "gold.pitcher_card_splits": "pitchers' season stats against left and right-handed batters",
    "gold.pitcher_pitch_usage": "how often each pitcher threw each pitch type in a season",
    "gold.batter_game_stats": "each batter's form before each game",
    "gold.pitcher_game_stats": "each starting pitcher's form before each game",
  },
  query_notes: {
    "bronze.mlb_pbp_plays": "holds one row per plate appearance and has no dates or team names: join bronze.mlb_boxscore on mlb_boxscore.gamePk = game_pk. " +
      "The batting team is away_name when is_top_inning, else home_name. Strikeouts are event_type LIKE 'strikeout%'. Count per game by game_pk, never by date (doubleheaders).",
    "gold.pitcher_card": CARD_NOTE("season, player, stat"),
    "gold.batter_card": CARD_NOTE("season, player, stat"),
    "gold.pitcher_card_splits": CARD_NOTE("season, player, batter_side, stat"),
    "gold.batter_card_splits": CARD_NOTE("season, player, pitcher_hand, stat"),
    "gold.pitcher_pitch_usage": "holds one row per (season, player_id, pitch_type, batter_side) and has no names. usage is the percent of the " +
      "pitches to that side; side_pitches counts pitches to that side; season_share is the type's percent of all the pitcher's pitches and " +
      "season_pitches the pitcher's total, both repeated on the two side rows. pitch_type codes: FF four-seam, SI sinker, FC cutter, " +
      "CH change-up, FS splitter, FO forkball, SC screwball, CU curve, SL slider, ST sweeper, SV slurve, KN knuckleball, EP eephus, FA other fastball.",
  },
  sql_boxes: ["query", "pc-sql"],
  shared_lists: {
    "card-statistics": { key: CARD_KEY, local: localCardStats, clean: cardItems, pack: cardLists, save: keepCardStats,
      content: () => "",   // of two versions of a statistic, the store's stays
      redraw: () => showSharedCardStats(cardLists(localCardStats())), note: "pc-form-status" },
  },
  worker_functions: [cvsPlot, cvsLayer],
};
