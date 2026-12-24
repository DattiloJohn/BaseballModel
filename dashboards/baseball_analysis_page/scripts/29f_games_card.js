/* The card above the chart, "Games, teams and pitches": its choices, and what every view of it uses. */
// ================================================================ games, teams and the league (ideas 23–58)
// One card under the percentile card: a group (one game, one day, one team, the league), a view, and the date, game,
// season or team the view needs. Every view reads the snapshot through the page's own DuckDB connection (snapshotRows).
const GT_GROUPS = [["game", "One game"], ["day", "One day"], ["team", "One team"], ["league", "The league"]];
const GT_VIEWS = {
  game: [["page", "Game page"], ["wp", "Win probability"], ["replay", "At-bat replay"], ["weather", "Weather"], ["pregame", "Pre-game view"], ["series", "Series"]],
  day: [["scoreboard", "Scoreboard"], ["standings", "Standings"]],
  team: [["team", "Team page"], ["compare", "Compare teams"], ["travel", "Schedule and travel"], ["bullpen", "Bullpen usage"], ["lineups", "Lineup history"], ["positions", "Positions played"],
    ["h2h", "Head to head"], ["platoon", "Against LHP and RHP"], ["runs", "Run distributions"], ["luck", "Luck table"]],
  league: [["elo", "Elo history"], ["re", "Run expectancy"], ["swings", "Biggest swings"], ["evla", "Exit velocity × launch angle"], ["zones", "Called zone by season"],
    ["umpires", "Umpires"], ["parks", "Parks"], ["filter", "Pitch filter"]],
};
const GT_FIELDS = { game: ["date", "game"], day: ["date"], team: ["season", "team"], league: ["season"] };

// ---- 2020: the warehouse keeps it apart in the schema isolated, out of every model. When the snapshot carries it,
// the card reads the union views (isolated.*_all: every season, 2020 included) in place of the silver tables, and
// builds 2020's starting lineups from isolated.mlb_lineups by silver.lineup_actual's rule (both sides list nine
// different starters in nine slots). No other table holds 2020, so views that need one say so.
const GT_UNIONS = { "silver.games": "isolated.games_all", "silver.pitches": "isolated.pitches_all",
  "silver.game_boxscore": "isolated.game_boxscore_all", "silver.team_game": "isolated.team_game_all" };
const LINEUPS_WITH_ISOLATED = `(SELECT game_pk, season, is_home, batting_order, mlbam_id, player_name, fielding_pos FROM silver.lineup_actual
UNION ALL SELECT m.game_pk, CAST(g.season AS SMALLINT), m.team_side = 'home', m.batting_order, m.mlbam_id, m.player_name, m.fielding_pos
FROM isolated.mlb_lineups AS m JOIN isolated.games AS g USING (game_pk)
WHERE m.game_pk IN (SELECT game_pk FROM isolated.mlb_lineups GROUP BY game_pk
  HAVING count(*) = 18 AND count(DISTINCT (team_side, batting_order)) = 18 AND count(DISTINCT (team_side, mlbam_id)) = 18))`;
function gtSql(sql) {
  let out = sql;
  for (const [main, all] of Object.entries(GT_UNIONS)) if (TABLES.has(all)) out = out.replace(new RegExp(`\\b${main.replace(".", "\\.")}\\b`, "g"), all);
  if (TABLES.has("isolated.mlb_lineups") && TABLES.has("isolated.games")) out = out.replace(/\bsilver\.lineup_actual\b/g, LINEUPS_WITH_ISOLATED);
  return out;
}
const gtRows = sql => snapshotRows(gtSql(sql));
/** What a view needs that the isolated seasons do not have. */
const GT_NEEDS = {
  pregame: "the model's pre-game inputs (platinum.game_features)", weather: "first-pitch times and airport weather (bronze.mlb_schedule_info)",
  series: "series numbers (bronze.mlb_schedule_info)", travel: "the schedule facts (gold.schedule_travel)",
  bullpen: "pitcher appearances and reliever availability (gold.pitcher_appearance, gold.reliever_availability)",
  platoon: "the opposing starters' hands (gold.platoon_game)", elo: "Elo ratings (gold.team_strength)",
  umpires: "plate umpires (gold.umpire_game)", parks: "ballparks and park factors (bronze.mlb_schedule_info, gold.park_ball)",
};
const GT_KEY = "baseball-analysis-games-v1";   // per port, like the card's own choices
let gtChoice = (() => { try { return JSON.parse(localStorage.getItem(GT_KEY) || "{}"); } catch (e) { return {}; } })();
gtChoice = { group: "game", views: {}, options: {}, ...gtChoice };
let gtToken = 0, gtData = null;
const saveGt = () => { try { localStorage.setItem(GT_KEY, JSON.stringify(gtChoice)); } catch (e) { /* storage full or blocked: the choice lasts this visit */ } };
const gtOption = (name, fallback) => gtChoice.options?.[name] ?? fallback;
const gtField = (name, label, options, fallback) => optionField(name, label, options, fallback, gtOption);
const gtView = () => { const views = GT_VIEWS[gtChoice.group]; return views.some(([k]) => k === gtChoice.views[gtChoice.group]) ? gtChoice.views[gtChoice.group] : views[0][0]; };

// ---- what every view shares: the games (with schedule, closing line and the finished-later flag), teams and names
function gtBase() {
  return cached("gt-base", async () => {
    const games = await gtRows(`SELECT CAST(g.game_pk AS INTEGER) AS game_pk, strftime(g.game_date, '%Y-%m-%d %H:%M') AS start,
  strftime(g.local_date, '%Y-%m-%d') AS date, CAST(g.season AS INTEGER) AS season, g.home_team, g.away_team,
  CAST(g.home_team_id AS INTEGER) AS home_id, CAST(g.away_team_id AS INTEGER) AS away_id, CAST(g.home_score AS INTEGER) AS home_score,
  CAST(g.away_score AS INTEGER) AS away_score, g.is_tie, s.venue_name AS venue, CAST(s.venue_id AS INTEGER) AS venue_id, s.day_night,
  CAST(s.series_game_number AS INTEGER) AS series_game, CAST(s.games_in_series AS INTEGER) AS series_games, s.roof_type,
  epoch_ms(s.first_pitch_utc) AS first_pitch_ms, o.close_home_prob_novig AS close_home, o.close_home_dec, o.close_away_dec,
  o.close_source, CAST(o.n_books AS INTEGER) AS books, f.game_pk IS NOT NULL AS finished_later
FROM silver.games AS g LEFT JOIN bronze.mlb_schedule_info AS s ON s.game_pk = g.game_pk
LEFT JOIN platinum.game_odds AS o ON o.gamePk = g.game_pk LEFT JOIN silver.finished_later AS f ON f.game_pk = g.game_pk
ORDER BY g.game_date, g.game_pk`);
    const teams = await gtRows("SELECT CAST(team_id AS INTEGER) AS id, team_name AS name, CAST(first_season AS INTEGER) AS first, CAST(last_season AS INTEGER) AS last FROM silver.teams");
    const people = await gtRows(`SELECT CAST(mlbam_id AS INTEGER) AS id, name_first || ' ' || name_last AS name FROM silver.player_xwalk
WHERE mlbam_id IS NOT NULL AND name_last IS NOT NULL`);
    const codes = new Map(), seasonCodes = new Map();
    for (const g of games) for (const [id, code] of [[g.home_id, g.home_team], [g.away_id, g.away_team]]) { codes.set(id, code); seasonCodes.set(`${g.season}|${id}`, code); }
    const isolated = TABLES.has("isolated.games") ? await gtRows("SELECT DISTINCT CAST(season AS INTEGER) AS season FROM isolated.games") : [];
    const byDate = groupBy(games, g => g.date);
    return { games, byPk: new Map(games.map(g => [g.game_pk, g])), byDate, dates: [...byDate.keys()], seasons: [...new Set(games.map(g => g.season))],
      teamNames: groupBy(teams, t => t.id), names: new Map(people.map(p => [p.id, p.name])), codes, seasonCodes,
      isolated: new Set(isolated.map(r => r.season)) };
  });
}
const personName = id => gtData?.names.get(id) || `#${id}`;
const teamCode = (id, season) => gtData.seasonCodes.get(`${season}|${id}`) || gtData.codes.get(id) || `#${id}`;
// a renamed franchise has one row per name in silver.teams (Indians to 2021, Guardians from 2022): take the name of the season shown, else the latest
const teamName = (id, season) => {
  const rows = gtData.teamNames.get(id) || [], latest = rows.reduce((a, b) => (b.last > (a?.last ?? -Infinity) ? b : a), null);
  return (rows.find(r => r.first <= season && season <= r.last) || latest)?.name || gtData.codes.get(id) || `#${id}`;
};
// silver.games names teams in full; silver.pitches uses Statcast's abbreviations (SF), carried in the manifest
const statcastCode = id => DATA.statcast_codes?.[String(id)] ?? `#${id}`;
// abbreviations before a move or rename (team id, last season, abbreviation); statcastCode is for matching pitches
const OLD_ABBREVIATIONS = [[108, 2004, "ANA"], [120, 2004, "MON"], [146, 2011, "FLA"]];
const teamAbbrev = (id, season) => OLD_ABBREVIATIONS.find(([team, last]) => team === id && season <= last)?.[2] ?? statcastCode(id);
const teamGames = (team, season) => gtData.games.filter(g => g.season === season && (g.home_id === team || g.away_id === team));
const decided = g => !g.is_tie && g.home_score !== g.away_score;
const won = (g, team) => decided(g) && (g.home_id === team ? g.home_score > g.away_score : g.away_score > g.home_score);
const scored = (g, team) => g.home_id === team ? g.home_score : g.away_score;
const allowed = (g, team) => g.home_id === team ? g.away_score : g.home_score;
const versus = (g, team) => g.home_id === team ? `vs ${teamCode(g.away_id, g.season)}` : `@ ${teamCode(g.home_id, g.season)}`;
const clock = start => start.slice(11, 16);
const pctText = p => isNum(p) ? `${(100 * p).toFixed(1)}%` : "—";
const gameButton = (g, text) => `<button type="button" class="pp-open" data-game="${g.game_pk}">${esc(text)}</button>`;
// pitches are tracked from 2016, and so are the percentile cards: an earlier name is plain text, not a link to a card
const FIRST_PITCH_SEASON = 2016, FIRST_RETRO_SEASON = 2015;
const playerButton = (id, season, roleName, text = personName(id)) => season < FIRST_PITCH_SEASON ? esc(text)
  : `<button type="button" class="pp-open" data-player="${roleName}|${season}|${id}">${esc(text)}</button>`;
const gameLabel = g => `${teamCode(g.away_id, g.season)} ${g.away_score}, ${teamCode(g.home_id, g.season)} ${g.home_score}`;
const winPct = (w, l) => w + l ? (w / (w + l)).toFixed(3).replace(/^0/, "") : "—";

function gtContext(token) {
  const game = gtData.byPk.get(gtChoice.game) || null;
  return { live: () => token === gtToken, bodyId: "gt-body", controlsId: "gt-controls", season: gtChoice.season, date: gtChoice.date, game, team: gtChoice.team };
}

// ---- pickers: the date decides the season for game and day views; the team list follows the season
function settleGt() {
  const d = gtData;
  if (!d.seasons.includes(gtChoice.season)) gtChoice.season = d.seasons.at(-1);
  if (!d.byDate.has(gtChoice.date)) {
    const later = d.dates.find(x => x >= (gtChoice.date || "")) || d.dates.at(-1);
    gtChoice.date = gtChoice.date ? later : d.dates.filter(x => x.startsWith(String(gtChoice.season))).at(-1);
  }
  const onDate = d.byDate.get(gtChoice.date);
  if (!onDate.some(g => g.game_pk === gtChoice.game)) gtChoice.game = onDate[0].game_pk;
  const playing = new Set(d.games.filter(g => g.season === gtChoice.season).flatMap(g => [g.home_id, g.away_id]));
  if (!playing.has(gtChoice.team)) gtChoice.team = d.byPk.get(gtChoice.game)?.home_id ?? [...playing][0];
}

function renderGtPickers() {
  const d = gtData, group = gtChoice.group, view = gtView(), fields = new Set(GT_FIELDS[group]);
  if (group === "team" && view === "bullpen") fields.add("date");
  $("gt-groups").innerHTML = GT_GROUPS.map(([k, t]) => `<button type="button" data-group="${k}" aria-pressed="${k === group}">${t}</button>`).join("");
  $("gt-tabs").innerHTML = GT_VIEWS[group].map(([k, t]) => `<button type="button" data-view="${k}" aria-pressed="${k === view}">${t}</button>`).join("");
  for (const name of ["season", "date", "game", "team"]) $(`gt-${name}-field`).hidden = !fields.has(name);
  $("gt-season").innerHTML = d.seasons.slice().reverse().map(s => `<option${s === gtChoice.season ? " selected" : ""}>${s}</option>`).join("");
  const date = $("gt-date");
  date.min = d.dates[0]; date.max = d.dates.at(-1); date.value = gtChoice.date;
  if (fields.has("date") && group === "team") { date.min = d.dates.find(x => x.startsWith(String(gtChoice.season))); date.max = d.dates.filter(x => x.startsWith(String(gtChoice.season))).at(-1); }
  $("gt-game").innerHTML = (d.byDate.get(gtChoice.date) || []).map(g => `<option value="${g.game_pk}"${g.game_pk === gtChoice.game ? " selected" : ""}>` +
    `${esc(`${clock(g.start)} · ${teamCode(g.away_id, g.season)} ${g.away_score} @ ${teamCode(g.home_id, g.season)} ${g.home_score}`)}</option>`).join("");
  const teams = [...new Set(d.games.filter(g => g.season === gtChoice.season).flatMap(g => [g.home_id, g.away_id]))].sort((a, b) => teamName(a, gtChoice.season).localeCompare(teamName(b, gtChoice.season)));
  $("gt-team").innerHTML = teams.map(t => `<option value="${t}"${t === gtChoice.team ? " selected" : ""}>${esc(teamName(t, gtChoice.season))}</option>`).join("");
}

// views that need the pitches, or tables built from them
const GT_PITCH_VIEWS = new Set(["re", "swings", "evla", "filter", "umpires", "bullpen"]);
async function drawGt() {
  settleGt();
  renderGtPickers();
  saveGt();
  const token = ++gtToken, view = gtView(), ctx = gtContext(token);
  if (view !== "elo") eloMenuOpen = false;   // the team list starts closed when the Elo history is opened again
  dropCharts("gt-");
  $("gt-controls").innerHTML = "";
  $("gt-body").innerHTML = `<div class="status" role="status">Loading…</div>`;
  const apart = gtData.isolated.has(ctx.season);
  $("gt-status").innerHTML = apart ? `${ctx.season} is held apart (the warehouse's <code>isolated</code> schema) and kept out of every model: its games, box scores, pitches and lineups are here, the rest is not.` : "";
  if (apart && GT_NEEDS[view]) { $("gt-body").innerHTML = `<div class="status">No ${esc(String(ctx.season))} data for this view: it needs ${esc(GT_NEEDS[view])}, which the warehouse holds only for the modeled seasons.</div>`; return; }
  if (GT_PITCH_VIEWS.has(view) && ctx.season < FIRST_PITCH_SEASON) {
    $("gt-body").innerHTML = `<div class="status">This view needs pitch tracking, which starts in ${FIRST_PITCH_SEASON}: nothing to show for ${esc(String(ctx.season))}. Pick a later season.</div>`;
    return;
  }
  try {
    await GT_DRAW[view](ctx);
  } catch (e) {
    if (ctx.live()) $("gt-body").innerHTML = `<div class="status error">This view did not load: ${esc(e.message)}</div>`;
  }
}

function openGame(pk) {
  const g = gtData.byPk.get(pk);
  if (!g) return;
  Object.assign(gtChoice, { group: "game", date: g.date, season: g.season, game: pk });
  gtChoice.views.game = "page";
  drawGt();
  $("games-card").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---- sortable tables in the games card: click a header (or press Enter or Space on it) to sort by that column, again to
// reverse. Number columns sort high to low first, text columns A to Z; blanks and "—" stay at the bottom either way.
const SORT_TEXT = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
function markSortable(root) {
  for (const th of root.querySelectorAll("table.data:not(.gt-line) thead th")) { th.classList.add("sort"); th.tabIndex = 0; }
}
/** A cell's number: records (6-4) sort by win share, streaks (W3, L2) by signed length. */
function numberKey(td) {
  const text = td.innerText.trim().replace(/\u2212/g, "-").replace(/,/g, "");
  let m = text.match(/^([WL])(\d+)$/);
  if (m) return (m[1] === "W" ? 1 : -1) * Number(m[2]);
  m = text.match(/^(\d+)-(\d+)$/);
  if (m) return Number(m[1]) + Number(m[2]) ? Number(m[1]) / (Number(m[1]) + Number(m[2])) : null;
  if (text.startsWith("±")) return 0;
  m = text.match(/^[+-]?(\d+\.?\d*|\.\d+)/);
  return m ? Number(m[0]) : null;
}
function sortTable(th) {
  const table = th.closest("table"), column = th.cellIndex, numeric = th.classList.contains("num");
  const first = numeric ? "descending" : "ascending", other = numeric ? "ascending" : "descending";
  const direction = th.getAttribute("aria-sort") === first ? other : first, sign = direction === "ascending" ? 1 : -1;
  for (const cell of th.parentElement.cells) cell.removeAttribute("aria-sort");
  th.setAttribute("aria-sort", direction);
  const keyed = [...table.tBodies[0].rows].map((row, at) => {
    const td = row.cells[column], text = td ? td.innerText.trim() : "";
    const tagged = td?.querySelector("[data-sort]");  // a cell's own sort value beats the blank test (the leader's "—" GB is 0)
    return { row, at, key: tagged ? Number(tagged.dataset.sort) : !td || !text || text === "—" ? null : numeric ? numberKey(td) : text };
  });
  keyed.sort((a, b) => {
    if (a.key === null || b.key === null) return a.key === b.key ? a.at - b.at : a.key === null ? 1 : -1;
    return (numeric ? a.key - b.key : SORT_TEXT.compare(a.key, b.key)) * sign || a.at - b.at;
  });
  table.tBodies[0].append(...keyed.map(x => x.row));
}

async function startGames() {
  if (!TABLES.has("silver.games") || !TABLES.has("silver.pitches")) return;
  $("games-card").hidden = false;
  $("gt-status").textContent = "Loading the games…";
  try {
    gtData = await gtBase();
  } catch (e) {
    $("gt-status").textContent = `The games did not load: ${e.message}`;
    return;
  }
  $("gt-status").textContent = "";
  $("gt-groups").addEventListener("click", e => { const b = e.target.closest("button[data-group]"); if (b) { gtChoice.group = b.dataset.group; drawGt(); } });
  $("gt-tabs").addEventListener("click", e => { const b = e.target.closest("button[data-view]"); if (b) { gtChoice.views[gtChoice.group] = b.dataset.view; drawGt(); } });
  $("gt-season").addEventListener("change", e => {
    gtChoice.season = Number(e.target.value);
    gtChoice.date = gtData.dates.filter(x => x.startsWith(e.target.value)).at(-1);
    drawGt();
  });
  $("gt-date").addEventListener("change", e => {
    if (!e.target.value) return;
    gtChoice.date = gtData.dates.find(x => x >= e.target.value) || gtData.dates.at(-1);
    gtChoice.season = Number(gtChoice.date.slice(0, 4));
    drawGt();
  });
  $("gt-game").addEventListener("change", e => { gtChoice.game = Number(e.target.value); drawGt(); });
  $("gt-team").addEventListener("change", e => { gtChoice.team = Number(e.target.value); drawGt(); });
  $("gt-controls").addEventListener("change", async e => {
    if (e.target.dataset?.elo) {   // one box per team in the Elo history's team list
      const id = Number(e.target.dataset.elo), list = e.target.closest(".team-menu-list"), scrolled = list.scrollTop;
      const shown = new Set([...list.querySelectorAll("input[data-elo]")].map(box => Number(box.dataset.elo)));
      const now = eloPicked(shown).filter(t => t !== id);
      if (e.target.checked && now.length >= ELO_MAX_TEAMS) { e.target.checked = false; return; }   // the full list disables the other boxes; this is a guard
      gtChoice.options = { ...gtChoice.options, "elo.teams": (e.target.checked ? [...now, id] : now).join(",") };
      await drawGt();   // the controls are redrawn: put the list's scroll position and the keyboard focus back
      const again = document.querySelector("#elo-menu .team-menu-list");
      if (again) again.scrollTop = scrolled;
      document.querySelector(`#elo-menu input[data-elo="${id}"]`)?.focus();
      return;
    }
    const name = e.target.dataset?.option;
    if (!name) return;
    gtChoice.options = { ...gtChoice.options, [name]: e.target.type === "checkbox" ? e.target.checked : e.target.value };
    drawGt();
  });
  $("gt-controls").addEventListener("toggle", e => { if (e.target.id === "elo-menu") eloMenuOpen = e.target.open; }, true);
  $("gt-body").addEventListener("keydown", e => {
    const th = e.target.closest("th.sort");
    if (th && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); sortTable(th); }
  });
  $("gt-body").addEventListener("click", e => {
    const header = e.target.closest("th.sort");
    if (header) { sortTable(header); return; }
    const game = e.target.closest("button[data-game]"), team = e.target.closest("button[data-team]"), player = e.target.closest("button[data-player]");
    if (game) openGame(Number(game.dataset.game));
    else if (team) { Object.assign(gtChoice, { group: "team", team: Number(team.dataset.team) }); gtChoice.views.team = "team"; drawGt(); }
    else if (player) {
      const [roleName, season, id] = player.dataset.player.split("|");
      location.hash = `#player=${id}&role=${roleName}&season=${season}`;
      tabs.open("card");
      $("player-card").open = true;
      $("player-card").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });
  drawGt();
}
