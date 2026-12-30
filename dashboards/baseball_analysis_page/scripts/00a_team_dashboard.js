/* The "Team Performance" dashboard that every viewer starts with: how one club is doing, where its wins come from and how
   that compares with the league and its own past. Its table, page.team_games, is made in dashboards/prepared_tables.py. */
const TEAM_ON_SHOW = "New York Yankees";   // the club shown first
function teamPerformance() {
  const table = "page.team_games", ofRuns = { table, agg: "mean", by: "season" };
  const number = (title, column, more) => ({ kind: "number", w: 3, h: 2, title, column, ...ofRuns, format: "two", ...more });
  const heading = (title, words) => ({ kind: "text", w: 12, h: 1, text: `# ${title}\n${words}` });
  const winRate = { yTitle: "Win rate", format: "three", target: "0.5", targetLabel: "Even record", noTargetLabel: true };
  const split = (title, about, column, xTitle) => ({ kind: "chart", w: 4, h: 4, about, table, chart: "bar", fields: { x: column, agg: "mean", y: "won", ci: true },
    look: { ...winRate, title, xTitle, yMin: "0", yMax: "1" } });
  return {
    name: "Team Performance",
    about: "Choose a team and a season, or click a team in the league table. Regular season only.",
    style: { arrows: "arrows", good: "#0aff27", bad: "#df0f0c", valueByTarget: true, bare: true, noFoot: true, titleFont: "montserrat" },   // chosen in the Format panel
    filters: [{ column: "team", role: "category", label: "Team", one: true, values: [TEAM_ON_SHOW] },
      { column: "season", role: "numeric", label: "Season", one: true, min: Number(DATA.games_through.slice(-4)), max: Number(DATA.games_through.slice(-4)) }],
    tiles: [
      number("Win rate", "won", { format: "three" }),
      number("Runs scored per game", "runs_scored"),
      number("Runs allowed per game", "runs_allowed", { better: "lower" }),
      number("Run difference per game", "run_difference"),
      { kind: "chart", w: 5, h: 9, about: "All 30 clubs in the season. Click one to see it in the rest of the page.", ignores: ["team"], table, chart: "bar",
        fields: { x: "team", agg: "mean", y: "won", sort: "value", ci: false }, look: { ...winRate, title: "League table by win rate", xTitle: " ", labels: true, noGrid: true } },
      { kind: "chart", w: 7, h: 5, about: "Wins minus losses after each game. A rising line is a winning stretch.", table, chart: "line",
        fields: { x: "game_number", agg: "mean", y: "games_over_500", ci: false }, look: { title: "The season, game by game", xTitle: "Game of the season", yTitle: "Wins minus losses", target: "0", targetLabel: "Even record", format: "whole" } },
      { kind: "chart", w: 7, h: 4, about: "Average runs scored minus runs allowed. Months with few games, such as March, swing the most.", table, chart: "line",
        fields: { x: "game_date", bucket: "month", agg: "mean", y: "run_difference", ci: false }, look: { title: "Run difference by month", xTitle: "Month", yTitle: "Runs per game", target: "0", targetLabel: "Even", format: "one" } },
      heading("Where the games are won", "Win rate in each kind of game. The dashed line is an even record. The thin lines are 95% intervals: when they overlap a lot, the gap may be luck."),
      split("Home and away", "At the club’s own park against on the road.", "venue", "Venue"),
      split("Close games and blowouts", "By the size of the final margin.", "margin", "Final margin"),
      split("Strong and weak opponents", "By the opponent’s record over the whole season.", "opponent_record", "Opponent’s season record"),
      heading("Over the years", "The chosen team in every season since 2000, and its games in the chosen season."),
      { kind: "chart", w: 4, h: 5, about: "Every season, whatever season is chosen above. The dashed line is an even record; 2020 had only 60 games.", ignores: ["season"], table, chart: "line",
        fields: { x: "season", agg: "mean", y: "won", ci: false }, look: { ...winRate, title: "Win rate by season", xTitle: "Season" } },
      { kind: "chart", w: 8, h: 5, about: "Newest first. Click a game for its players.", table, chart: "table",
        fields: { cols_table: ["game_date", "opponent", "venue", "result", "runs_scored", "runs_allowed"], cols_table_table: table, rows: "all", order: "newest" }, look: { title: "Game log" } },
    ],
    views: [],
  };
}
