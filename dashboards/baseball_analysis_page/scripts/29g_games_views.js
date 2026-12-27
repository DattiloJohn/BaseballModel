/* The views of that card, one function each, such as the box score, the standings and the umpires. */
// ================================================================ one game
function gamePitches(g) {
  return cached(`game-pitches|${g.game_pk}`, () => gtRows(`SELECT CAST(p.at_bat_number AS INTEGER) AS ab, CAST(p.pitch_number AS INTEGER) AS pn,
  CAST(p.inning AS INTEGER) AS inning, p.inning_topbot = 'Top' AS top, CAST(p.batter AS INTEGER) AS batter, CAST(p.pitcher AS INTEGER) AS pitcher,
  p.stand, p.p_throws, p.pitch_type, p.pitch_name, p.release_speed AS velo, p.release_spin_rate AS spin,
  ${plateAtFront("p", "x")} AS plate_x, ${plateAtFront("p", "z")} AS plate_z, p.sz_top, p.sz_bot, p.description, p.events, p.des,
  CAST(p.balls AS INTEGER) AS balls, CAST(p.strikes AS INTEGER) AS strikes, CAST(p.outs_when_up AS INTEGER) AS outs,
  p.on_1b IS NOT NULL AS on1, p.on_2b IS NOT NULL AS on2, p.on_3b IS NOT NULL AS on3,
  CAST(p.bat_score AS INTEGER) AS bat_score, CAST(p.post_bat_score AS INTEGER) AS post_bat_score, p.home_win_exp, p.delta_home_win_exp,
  p.launch_speed, p.launch_angle, p.hit_distance_sc AS distance, p.estimated_woba_using_speedangle AS xwoba, p.woba_value, CAST(p.woba_denom AS DOUBLE) AS woba_denom,
  CAST(p.zone AS INTEGER) AS zone, p.release_pos_x AS rx, p.release_pos_y AS ry, p.release_pos_z AS rz, p.vx0, p.vy0, p.vz0, p.ax, p.ay, p.az
FROM silver.pitches AS p WHERE p.game_date = DATE '${g.date}' AND p.game_pk = ${g.game_pk}
ORDER BY p.at_bat_number, p.pitch_number`));
}

// Seasons without pitch tracking (before 2016) are filled from the play-by-play. A play that is only a runner's
// (caught stealing, pickoff and so on) carries a score but is no plate appearance.
const PLAY_EVENT = `CASE WHEN regexp_matches(p.event_type, '^(caught_stealing|pickoff|stolen_base|wild_pitch|passed_ball|other_out|runner_double_play|pitching_substitution|defensive)') THEN NULL ELSE p.event_type END`;
/** A game's plays shaped like its pitches, as far as the line score and the batting and pitching lines read them. */
function gamePlays(g) {
  return cached(`game-plays|${g.game_pk}`, () => gtRows(`SELECT CAST(p.at_bat_index + 1 AS INTEGER) AS ab, CAST(p.inning AS INTEGER) AS inning, p.is_top_inning AS top,
  CAST(p.batter_id AS INTEGER) AS batter, CAST(p.pitcher_id AS INTEGER) AS pitcher, ${PLAY_EVENT} AS events,
  CAST(coalesce(lag(CASE WHEN p.is_top_inning THEN p.away_score ELSE p.home_score END) OVER (PARTITION BY p.is_top_inning ORDER BY p.at_bat_index), 0) AS INTEGER) AS bat_score,
  CAST(CASE WHEN p.is_top_inning THEN p.away_score ELSE p.home_score END AS INTEGER) AS post_bat_score
FROM bronze.mlb_pbp_plays AS p WHERE p.season = ${g.season} AND p.game_pk = ${g.game_pk} ORDER BY p.at_bat_index`));
}

/** The plate appearances of a game: the pitches of each at-bat number, with the result on the last pitch. */
function plateAppearances(pitches) {
  return [...groupBy(pitches, p => p.ab)].map(([ab, list]) => {
    const last = list.at(-1), first = list[0];
    const after = isNum(last.home_win_exp) ? last.home_win_exp + (last.delta_home_win_exp || 0) : null;
    return { ab, list, first, last, inning: first.inning, top: first.top, batter: first.batter, pitcher: first.pitcher, events: last.events, des: last.des,
      before: first.home_win_exp, after, swing: isNum(after) && isNum(first.home_win_exp) ? after - first.home_win_exp : null };
  });
}
const halfLabel = pa => `${pa.top ? "Top" : "Bottom"} ${pa.inning}`;
const eventText = e => e ? e.replaceAll("_", " ") : "no result";

function gameRows(g, sql) { return cached(`${sql}|${g.game_pk}`, () => gtRows(sql.replaceAll("$PK", g.game_pk))); }

async function drawGamePage(ctx) {
  const g = ctx.game, season = g.season;
  const [pitches, [box], lineups, [weather], [air], [ump], [elo]] = await Promise.all([gamePitches(g),
    gameRows(g, "SELECT * FROM silver.game_boxscore WHERE game_pk = $PK"),
    gameRows(g, "SELECT is_home, CAST(batting_order AS INTEGER) AS slot, CAST(mlbam_id AS INTEGER) AS id, player_name, CAST(fielding_pos AS INTEGER) AS pos FROM silver.lineup_actual WHERE game_pk = $PK ORDER BY is_home, slot"),
    gameRows(g, "SELECT * FROM gold.game_weather WHERE game_pk = $PK"), gameRows(g, "SELECT * FROM gold.air_weather WHERE game_pk = $PK"),
    gameRows(g, "SELECT * FROM gold.umpire_game WHERE game_pk = $PK"), gameRows(g, "SELECT * FROM gold.team_strength WHERE game_pk = $PK")]);
  const tracked = pitches.length > 0, rows = tracked ? pitches : await gamePlays(g);
  if (!ctx.live()) return;
  const away = teamCode(g.away_id, season), home = teamCode(g.home_id, season);
  // line score from the pitches: a half-inning's runs are its last post-pitch score less its first pre-pitch score
  const halves = [...groupBy(rows, p => `${p.inning}|${p.top ? 0 : 1}`)].map(([k, list]) => ({ inning: list[0].inning, top: list[0].top,
    runs: Math.max(...list.map(p => p.post_bat_score)) - list[0].bat_score, hits: list.filter(p => BASES[p.events]).length }));
  const lastInning = Math.max(...halves.map(h => h.inning));   // 7-inning doubleheaders (2020–21) and shortened games show what was played
  const line = top => Array.from({ length: lastInning }, (_, k) => { const h = halves.find(x => x.inning === k + 1 && x.top === top); return h ? h.runs : k + 1 === lastInning && !top ? "x" : ""; });
  const sum = (top, key) => halves.filter(h => h.top === top).reduce((s, h) => s + h[key], 0);
  const lineHead = [["Team"], ...Array.from({ length: lastInning }, (_, k) => [String(k + 1), true]), ["R", true], ["H", true]];
  const lineRows = [[esc(away), ...line(true), `<b>${g.away_score}</b>`, sum(true, "hits")], [esc(home), ...line(false), `<b>${g.home_score}</b>`, sum(false, "hits")]];
  const checks = [];
  if (sum(true, "runs") !== g.away_score || sum(false, "runs") !== g.home_score) checks.push(`The innings from ${tracked ? "Statcast" : "the play-by-play"} do not add up to the final score.`);
  if (box && (box.awayBattingH !== sum(true, "hits") || box.homeBattingH !== sum(false, "hits"))) checks.push(`Hits in the box score: ${away} ${box.awayBattingH}, ${home} ${box.homeBattingH}.`);
  // batting lines: the starting order (silver.lineup_actual), then anyone who batted without starting
  const pas = plateAppearances(rows);
  const battingLines = isHomeSide => {
    const order = lineups.filter(l => l.is_home === isHomeSide);
    const mine = pas.filter(pa => pa.top !== isHomeSide), ids = [...order.map(l => l.id), ...new Set(mine.map(pa => pa.batter))].filter((id, k, all) => all.indexOf(id) === k);
    return ids.map(id => {
      const t = tally(mine.filter(pa => pa.batter === id).map(pa => pa.last)), start = order.find(l => l.id === id);
      return [start ? start.slot : "", playerButton(id, season, "hitters", start?.player_name || personName(id)), start ? POSITIONS[start.pos] ?? "—" : "sub",
        t.pa, t.ab, t.h, t.hr, t.bb, t.so, rate3(t.xwobaRate)];
    }).filter(r => r[3] || r[0] !== "");
  };
  const pitchingLines = isHomeSide => [...groupBy(rows.filter(p => p.top === isHomeSide), p => p.pitcher)].map(([id, list]) => {
    const t = tally(list);
    return [playerButton(id, season, "pitchers"), t.pa, tracked ? t.pitches : "—", t.so, t.bb, t.h, t.hr, rate3(t.xwobaRate)];
  });
  const bat = [["#", true], ["Batter"], ["Pos"], ["PA", true], ["AB", true], ["H", true], ["HR", true], ["BB", true], ["K", true], ["xwOBA", true]];
  const pit = [["Pitcher"], ["BF", true], ["Pitches", true], ["K", true], ["BB", true], ["H", true], ["HR", true], ["xwOBA", true]];
  const starter = side => box ? `${playerButton(box[`${side}SP_ID`], season, "pitchers", box[`${side}SP_name`] || personName(box[`${side}SP_ID`]))}: ` +
    `${innings(box[`${side}SP_IP`])} IP, ${box[`${side}SP_H`]} H, ${box[`${side}SP_R`]} R, ${box[`${side}SP_ER`]} ER, ${box[`${side}SP_BB`]} BB, ${box[`${side}SP_K`]} K, ${box[`${side}SP_PC`]} pitches` : "—";
  const close = isNum(g.close_home)
    ? `${esc(home)} ${pctText(g.close_home)} to win (no-vig), decimal ${fixed(g.close_home_dec, 2)} / ${esc(away)} ${fixed(g.close_away_dec, 2)}, ${g.books ?? "?"} books (${esc(g.close_source || "Odds API")})`
    : "No closing line held (the Odds API closes cover 2024–2026)";
  const facts = [
    ["First pitch", `${esc(g.start)} Eastern${g.finished_later ? " · suspended and finished on a later day" : ""}`],
    ["Ballpark", `${esc(g.venue || "—")}${g.day_night ? ` · ${esc(g.day_night)}` : ""}${g.roof_type ? ` · roof: ${esc(g.roof_type)}` : ""}`],
    ["Starters", `${esc(away)}: ${starter("away")}<br>${esc(home)}: ${starter("home")}`],
    ["Closing line", close],
    ["Weather (Retrosheet, game time)", season < FIRST_RETRO_SEASON ? `Not held (the Retrosheet weather here starts in ${FIRST_RETRO_SEASON})` : weather && isNum(weather.temperature_f) ? `${fixed(weather.temperature_f, 0)} °F, wind ${fixed(weather.wind_speed_mph, 0)} mph${WIND[weather.wind_direction] ? ` ${WIND[weather.wind_direction]}` : ""}${weather.sky && weather.sky !== "unknown" ? `, ${esc(weather.sky)}` : ""}${weather.is_dome && weather.sky !== "dome" ? ", dome" : ""}` : gtData.isolated.has(season) ? `Not held for ${season}` : "Not held (Retrosheet has not published this game)"],
    ["Air before first pitch", air && isNum(air.air_temp_f_pre) ? `${fixed(air.air_temp_f_pre, 0)} °F, humidity ${fixed(air.humidity_pct, 0)}%, air density ${fixed(air.air_density_kgm3, 3)} kg/m³ (${esc(air.station || "")}, ${fixed(air.obs_age_min, 0)} min before)` : "—"],
    ["Plate umpire", season < FIRST_RETRO_SEASON ? `Not held (the Retrosheet umpires here start in ${FIRST_RETRO_SEASON})` : ump && !isNum(ump.called_strikes) ? esc(ump.umpire_name || "—") : ump ? `${esc(ump.umpire_name || "Not named (Retrosheet has not published this game)")} · this game: ${fixed(ump.called_strikes, 0)} called strikes on ${fixed(ump.taken_pitches, 0)} takes, ${plusMinus(ump.called_strikes - ump.expected_strikes)} against the expected ${fixed(ump.expected_strikes, 1)} · ${isNum(ump.umpire_score) ? `score entering the game ${fixed(ump.umpire_score, 2)} over ${fixed(ump.prior_games, 0)} earlier games` : "no score entering the game"}` : "—"],
    ["Elo entering the game", elo ? `${esc(away)} ${fixed(elo.away_elo_pre, 0)}, ${esc(home)} ${fixed(elo.home_elo_pre, 0)} · ${esc(home)} win chance ${pctText(elo.elo_prob_home)}` : "—"],
    ["Video", `<a href="https://baseballsavant.mlb.com/gamefeed?gamePk=${g.game_pk}" target="_blank" rel="noopener">Baseball Savant’s game feed</a> (opens MLB’s site; this page downloads nothing from it)`],
  ];
  setBody(ctx, `<h3 class="gt-title">${esc(`${away} ${g.away_score} @ ${home} ${g.home_score}`)} <small>${esc(g.date)}</small></h3>` +
    dataTable(lineHead, lineRows, null, "gt-line") + (checks.length ? notes(...checks.map(esc)) : "") +
    `<dl class="gt-facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>` +
    `<div class="pp-two"><div><h4>${esc(away)} batting</h4>${dataTable(bat, battingLines(false))}</div><div><h4>${esc(home)} batting</h4>${dataTable(bat, battingLines(true))}</div></div>` +
    `<div class="pp-two"><div><h4>${esc(away)} pitching</h4>${dataTable(pit, pitchingLines(false))}</div><div><h4>${esc(home)} pitching</h4>${dataTable(pit, pitchingLines(true))}</div></div>` +
    notes((tracked ? "Line score and batting and pitching lines from the pitches (<code>silver.pitches</code>)"
      : "Line score and batting and pitching lines from the play-by-play (<code>bronze.mlb_pbp_plays</code>): pitches are tracked from 2016, so pitch counts and xwOBA are blank") +
      "; R and the starters’ lines from the box score (<code>silver.game_boxscore</code>). " +
      "The order and positions are the starting lineup (<code>silver.lineup_actual</code>), so substitutes read “sub”. Errors are not held.",
      "Elo and the umpire score are values <b>entering</b> the game; the umpire’s called strikes against expected are this game’s own. " +
      "Tables: <code>gold.game_weather</code>, <code>gold.air_weather</code>, <code>gold.umpire_game</code>, <code>gold.team_strength</code>, <code>platinum.game_odds</code> (a backtest price, never a model input)."));
}

async function drawWinProbability(ctx) {
  const g = ctx.game, pas = plateAppearances(await gamePitches(g)).filter(pa => isNum(pa.after));
  if (!ctx.live()) return;
  if (!pas.length) { setBody(ctx, `<div class="status">No win expectancy held for this game.</div>`); return; }
  const away = teamCode(g.away_id, g.season), home = teamCode(g.home_id, g.season);
  const biggest = pas.slice().sort((a, b) => Math.abs(b.swing) - Math.abs(a.swing)).slice(0, 10);
  const labels = ["Start", ...pas.map(pa => `${pa.top ? "T" : "B"}${pa.inning}`)];
  const points = [pas[0].before, ...pas.map(pa => pa.after)].map((v, k) => ({ x: k, y: 100 * v }));
  const marks = biggest.slice(0, 5).map(pa => ({ x: pas.indexOf(pa) + 1, y: 100 * pa.after, pa }));
  const final = pas.at(-1).after, winner = g.home_score > g.away_score ? 1 : 0;
  const rows = biggest.map(pa => [halfLabel(pa), playerButton(pa.batter, g.season, "hitters"), playerButton(pa.pitcher, g.season, "pitchers"),
    esc(pa.des || eventText(pa.events)), plusMinus(100 * pa.swing), pctText(pa.after)]);
  if (!setBody(ctx, panelHolder(false, `${home} win probability through the game`, "gt-canvas") +
    dataTable([["Half"], ["Batter"], ["Pitcher"], ["Play"], ["Swing (points)", true], [`${esc(home)} after`, true]], rows) +
    notes(`${esc(home)}’s chance to win before each plate appearance and after the last one, from Statcast’s win expectancy (<code>home_win_exp</code> plus <code>delta_home_win_exp</code>). ` +
      `It ends at ${pctText(final)}${Math.abs(final - winner) < 0.005 ? ", the actual result" : ` against an actual ${winner ? "win" : "loss"}`}. The five largest swings are marked.`,
      "These are the game’s biggest win-probability swings. Statcast holds no leverage index, so this is not a leverage ranking."))) return;
  panelChart({ type: "line", data: { labels, datasets: [
    { label: `${home} win %`, data: points, borderColor: token("--s1"), borderWidth: 2, pointRadius: 0, stepped: false },
    { label: "Biggest swings", data: marks, type: "scatter", backgroundColor: token("--s2"), pointRadius: 5 },
  ] }, options: { ...chartOptions(axis("Plate appearance (half-inning)", { type: "linear", ticks: { color: token("--ink-2"), callback: v => labels[v] ?? "" } }),
    axis(`${home} win %`, { min: 0, max: 100 })),
  plugins: { legend: { labels: { color: token("--ink-2") } }, tooltip: { callbacks: { label: c => c.raw.pa ? `${c.raw.pa.des || eventText(c.raw.pa.events)} (${plusMinus(100 * c.raw.pa.swing)})` : `${fixed(c.raw.y, 1)}% after ${labels[c.raw.x]}` } } } } }, "gt-canvas");
}

async function drawReplay(ctx) {
  const g = ctx.game, pitches = await gamePitches(g), pas = plateAppearances(pitches);
  if (!ctx.live()) return;
  if (!pas.length) { setBody(ctx, `<div class="status">No pitches held for this game.</div>`); return; }
  const options = pas.map(pa => [String(pa.ab), `${pa.top ? "T" : "B"}${pa.inning} · ${personName(pa.batter)} vs ${personName(pa.pitcher)} · ${eventText(pa.events)}`]);
  const chosen = pas.find(pa => String(pa.ab) === String(gtOption(`replay.${g.game_pk}`, pas[0].ab))) || pas[0];
  setControls(ctx, gtField(`replay.${g.game_pk}`, "Plate appearance", options, String(pas[0].ab)));
  const list = chosen.list;
  const rows = list.map((p, k) => [k + 1, `${p.balls}-${p.strikes}`, `${pitchChip(p.pitch_type)}${esc(p.pitch_name || p.pitch_type || "—")}`, fixed(p.velo, 1), fixed(p.spin, 0),
    esc((p.description || "").replaceAll("_", " ")), isNum(p.launch_speed) ? `${fixed(p.launch_speed, 1)} mph, ${fixed(p.launch_angle, 0)}°` : ""]);
  const paths = list.map((p, k) => ({ label: `${k + 1} ${p.pitch_type || ""}`, color: PITCH_COLORS[p.pitch_type] || token("--muted"), points: flightPath(p) })).filter(p => p.points);
  // the strike zone from the catcher's view, each pitch numbered where it crossed the front of the plate
  const top = list[0].sz_top ?? 3.4, bottom = list[0].sz_bot ?? 1.6, sx = x => 150 + x * 80, sz = z => 330 - z * 70;
  const dots = list.map((p, k) => isNum(p.plate_x) && isNum(p.plate_z) ? `<g><circle cx="${sx(p.plate_x)}" cy="${sz(p.plate_z)}" r="11" fill="${PITCH_COLORS[p.pitch_type] || "#999"}" opacity="0.85"/>` +
    `<text x="${sx(p.plate_x)}" y="${sz(p.plate_z) + 4}" text-anchor="middle" class="num">${k + 1}</text><title>${esc(`${k + 1}: ${p.pitch_name || p.pitch_type}, ${fixed(p.velo, 1)} mph, ${(p.description || "").replaceAll("_", " ")}`)}</title></g>` : "").join("");
  const zone = `<svg viewBox="0 0 300 340" role="img" aria-label="Pitch locations"><rect class="plate" x="${sx(-17 / 24)}" y="${sz(top)}" width="${(17 / 12) * 80}" height="${(top - bottom) * 70}"/>${dots}</svg>`;
  if (!setBody(ctx, `<h3 class="gt-title">${esc(`${halfLabel(chosen)}, ${chosen.first.outs} out · ${personName(chosen.batter)} (${chosen.first.stand}) vs ${personName(chosen.pitcher)} (${chosen.first.p_throws})`)}</h3>` +
    `<p>${esc(chosen.des || eventText(chosen.events))}</p>` +
    `<div class="pp-two"><div class="pp-zone gt-replay">${zone}</div><div>${dataTable([["#", true], ["Count"], ["Pitch"], ["mph", true], ["rpm", true], ["Result"], ["Batted ball"]], rows)}</div></div>` +
    `<div class="pp-two"><div>${panelHolder(false, "Pitch flight from the side", "gt-canvas")}</div><div>${panelHolder(false, "Pitch flight from above", "gt-canvas-2")}</div></div>` +
    notes("Locations at the front of the plate (2026 pitches moved there from Statcast’s middle-of-plate values), from the catcher’s view; the box is this batter’s zone (sz_top, sz_bot).",
      "Flights from each pitch’s release to the front of the plate with Statcast’s constant-acceleration fit (vx0…az), anchored at the release point as <code>src/pitch_metrics/pitch_tunnel.py</code> does.",
      `Video: <a href="https://baseballsavant.mlb.com/gamefeed?gamePk=${g.game_pk}" target="_blank" rel="noopener">Baseball Savant’s game feed</a> shows each pitch’s clip (MLB’s site; nothing is downloaded by this page). Table: <code>silver.pitches</code>`))) return;
  flightCharts(paths, ["gt-canvas", "gt-canvas-2"]);
}

async function drawGameWeather(ctx) {
  const g = ctx.game;
  const [air] = await gameRows(g, "SELECT * FROM gold.air_weather WHERE game_pk = $PK");
  if (!ctx.live()) return;
  if (!air?.station || !isNum(g.first_pitch_ms)) { setBody(ctx, `<div class="status">No airport station or first-pitch time is held for this game.</div>`); return; }
  setBody(ctx, `<div class="status" role="status">Reading the airport observations (the first read loads about 29 MB)…</div>`);
  // both sides as instants: the schedule's first pitch is a time-zone-aware timestamp (read as epoch milliseconds, never
  // relabelled) and ASOS's valid_utc is UTC wall-clock time, so epoch_ms of it is the same instant scale (never the Eastern game_date)
  const at = g.first_pitch_ms, hour = 3600000;
  const obs = await gtRows(`SELECT CAST(round((epoch_ms(valid_utc) - ${at}) / 60000) AS INTEGER) AS minutes, tmpf, dwpf, relh, mslp_hpa
FROM bronze.asos_observations WHERE station = '${air.station.replaceAll("'", "''")}'
  AND epoch_ms(valid_utc) BETWEEN ${at - 6 * hour} AND ${at + 4 * hour} ORDER BY valid_utc`);
  if (!ctx.live()) return;
  if (!obs.length) { setBody(ctx, `<div class="status">Station ${esc(air.station)} has no observations within six hours of first pitch.</div>`); return; }
  const series = (key, label, color) => ({ label, data: obs.filter(o => isNum(o[key])).map(o => ({ x: o.minutes / 60, y: o[key] })), borderColor: token(color), backgroundColor: token(color), borderWidth: 2, pointRadius: 2, showLine: true });
  const rows = obs.map(o => [`${o.minutes >= 0 ? "+" : "−"}${Math.floor(Math.abs(o.minutes) / 60)}:${String(Math.abs(o.minutes) % 60).padStart(2, "0")}`, fixed(o.tmpf, 0), fixed(o.dwpf, 0), fixed(o.relh, 0), fixed(o.mslp_hpa, 1)]);
  if (!setBody(ctx, panelHolder(false, "Temperature and dew point around first pitch", "gt-canvas") +
    `<details class="gt-more"><summary>Every observation (${obs.length})</summary>${dataTable([["From first pitch (h:mm)"], ["°F", true], ["Dew point °F", true], ["Humidity %", true], ["Pressure hPa", true]], rows)}</details>` +
    notes(`Airport observations at ${esc(air.station)} from six hours before to four after first pitch (${esc(new Date(g.first_pitch_ms).toISOString().slice(0, 16).replace("T", " "))} UTC, the MLB schedule’s time). ` +
      `The model’s inputs use only the last one at or before first pitch: ${fixed(air.air_temp_f_pre, 0)} °F, ${fixed(air.obs_age_min, 0)} minutes old (<code>gold.air_weather</code>); later ones are shown for context.`,
      "Table: <code>bronze.asos_observations</code>"))) return;
  panelChart({ type: "scatter", data: { datasets: [series("tmpf", "Temperature (°F)", "--s2"), series("dwpf", "Dew point (°F)", "--s1"),
    { label: "", data: [{ x: 0, y: Math.min(...obs.map(o => o.dwpf).filter(isNum)) }, { x: 0, y: Math.max(...obs.map(o => o.tmpf).filter(isNum)) }], borderColor: token("--muted"), borderDash: [4, 4], borderWidth: 1, pointRadius: 0, showLine: true }] },
  options: chartOptions(axis("Hours from first pitch (dashed line)"), axis("°F")) }, "gt-canvas");
}

// Retrosheet's wind codes, as words
const WIND = { fromlf: "in from left field", fromcf: "in from centre field", fromrf: "in from right field", tolf: "out to left field",
  tocf: "out to centre field", torf: "out to right field", ltor: "left to right", rtol: "right to left" };
// identifiers on the allowlist (game, team and starter ids, the season) are known before the game but are not inputs worth reading
const IDENTIFIER = /(^|_)id$|^game_?pk$|^season(_x)?$/i;
async function drawPregame(ctx) {
  const g = ctx.game, allowedColumns = new Set(DATA.pre_game_columns || []);
  if (!allowedColumns.size) { setBody(ctx, `<div class="status">This build of the page has no pre-game column list; rebuild it with the current builder.</div>`); return; }
  const meta = TABLES.get("platinum.game_features").columns.filter(c => allowedColumns.has(c.name) && c.role === "numeric" && !IDENTIFIER.test(c.name));
  const [row] = await gameRows(g, `SELECT ${meta.map(c => `"${c.name}"`).join(", ")} FROM platinum.game_features WHERE game_pk = $PK`);
  if (!ctx.live()) return;
  if (!row) { setBody(ctx, `<div class="status">No pre-game row for this game.</div>`); return; }
  const find = gtOption("pregame.find", "").toLowerCase();
  setControls(ctx, `<label class="field grow">Find<input type="search" data-option="pregame.find" value="${esc(find)}" placeholder="elo, xwOBA, bullpen…"></label>`);
  const definition = new Map(meta.map(c => [c.name, c.definition])), groups = new Map();
  for (const c of meta) {
    const m = c.name.match(/^(home|away)_?(.+)$/) || c.name.match(/^(.+)_(diff)$/), base = m ? (m[1] === "home" || m[1] === "away" ? m[2] : m[1]) : c.name;
    if (!groups.has(base)) groups.set(base, {});
    groups.get(base)[m ? (m[1] === "home" || m[1] === "away" ? m[1] : "diff") : "value"] = c.name;
  }
  const show = v => !isNum(v) ? "—" : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3);
  const rows = [...groups].filter(([base, cols]) => !find || base.toLowerCase().includes(find) || Object.values(cols).some(n => (definition.get(n) || "").toLowerCase().includes(find)))
    .map(([base, cols]) => [`<span title="${esc(definition.get(cols.home || cols.away || cols.diff || cols.value) || "")}">${esc(base)}</span>`,
      show(row[cols.away]), show(row[cols.home]), show(row[cols.diff] ?? row[cols.value])]);
  setBody(ctx, dataTable([["Input"], [esc(teamCode(g.away_id, g.season)), true], [esc(teamCode(g.home_id, g.season)), true], ["Difference or value", true]], rows) +
    notes(`The game as the model saw it before first pitch: ${rows.length} of the ${meta.length} numeric columns of <code>platinum.game_features</code> on the pre-game allowlist, identifiers left out (<code>meta.feature_columns</code>, carried in the page’s manifest). ` +
      "The box score, final score and other columns known only after the game are never shown here. Hover a name for its definition.",
      "Every value is computed from games before this one (rolling windows end one game earlier)."));
}

async function drawSeries(ctx) {
  const g = ctx.game, pair = gtData.games.filter(x => x.home_id === g.home_id && x.away_id === g.away_id);
  const at = pair.indexOf(g), dayGap = (a, b) => (Date.parse(b.date) - Date.parse(a.date)) / 864e5;
  let lo = at, hi = at;
  while (lo > 0 && dayGap(pair[lo - 1], pair[lo]) <= 2 && (pair[lo - 1].series_game ?? 0) < (pair[lo].series_game ?? 99)) lo--;
  while (hi < pair.length - 1 && dayGap(pair[hi], pair[hi + 1]) <= 2 && (pair[hi + 1].series_game ?? 99) > (pair[hi].series_game ?? 0)) hi++;
  const series = pair.slice(lo, hi + 1), elo = await gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, elo_prob_home FROM gold.team_strength WHERE game_pk IN (${series.map(x => x.game_pk).join(", ")})`);
  if (!ctx.live()) return;
  const eloOf = new Map(elo.map(r => [r.game_pk, r.elo_prob_home]));
  const homeWins = series.filter(x => won(x, x.home_id)).length, awayWins = series.filter(x => won(x, x.away_id)).length;
  const rows = series.map(x => [x.series_game ?? "—", gameButton(x, x.date), clock(x.start), esc(gameLabel(x)), won(x, x.home_id) ? esc(teamCode(x.home_id, x.season)) : decided(x) ? esc(teamCode(x.away_id, x.season)) : "tie",
    pctText(x.close_home), pctText(eloOf.get(x.game_pk))]);
  setBody(ctx, `<h3 class="gt-title">${esc(`${teamName(g.away_id, g.season)} at ${teamName(g.home_id, g.season)}`)} <small>${esc(`${teamCode(g.home_id, g.season)} ${homeWins}, ${teamCode(g.away_id, g.season)} ${awayWins}`)}</small></h3>` +
    dataTable([["Game", true], ["Date"], ["Start (ET)"], ["Score"], ["Winner"], ["Home close (no-vig)", true], ["Home Elo entering", true]], rows) +
    notes("The series is the run of games between these two teams at this ballpark with the schedule’s series numbering and no more than a day off between them.",
      "The close is the Odds API’s (2024–2026), a backtest price; Elo is the project’s chance for the home team entering the game (<code>gold.team_strength</code>)."));
}

// ================================================================ one day
function drawScoreboard(ctx) {
  const games = gtData.byDate.get(ctx.date) || [];
  const rows = games.map(g => {
    const fav = isNum(g.close_home) ? (g.close_home >= 0.5 ? `${teamCode(g.home_id, g.season)} ${pctText(g.close_home)}` : `${teamCode(g.away_id, g.season)} ${pctText(1 - g.close_home)}`) : "—";
    const upset = isNum(g.close_home) && decided(g) && (g.close_home >= 0.5) !== (g.home_score > g.away_score);
    return [clock(g.start), esc(teamCode(g.away_id, g.season)), `${gameButton(g, `${g.away_score} – ${g.home_score}`)}`, esc(teamCode(g.home_id, g.season)), esc(g.venue || "—"),
      fav + (upset ? " · upset" : ""), g.finished_later ? "finished later" : g.is_tie ? "tie" : ""];
  });
  setBody(ctx, `<h3 class="gt-title">${esc(new Date(`${ctx.date}T12:00:00`).toLocaleDateString(undefined, { weekday: "long", year: "numeric", month: "long", day: "numeric" }))} <small>${games.length} games</small></h3>` +
    dataTable([["Start (ET)"], ["Away"], ["Score"], ["Home"], ["Ballpark"], ["Closing favourite (no-vig)"], [""]], rows) +
    notes("Click a score for its game page. Closing lines are held for 2024–2026 only (the Odds API), and are backtest prices, never model inputs."));
}

/** Standings at the end of the day before `date`, by the project's rule (src/features/schedule_travel.py standings):
    decided games before that date, games finished on a later day left out; leader by (wins − losses, wins, team id). */
// one wild card a league until 2011, two until 2021, three since
const PLAYOFF_FORMAT = season => season === 2020 ? { perDivision: 2, slots: 2 } : { perDivision: 1, slots: season <= 2011 ? 1 : season <= 2021 ? 2 : 3 };
// DATA.divisions is the line-up since 2013: before that Houston was in the NL Central
const divisionOf = (id, season) => id === 117 && season <= 2012 ? "NL Central" : (DATA.divisions || {})[id] || "—";
function standingsBefore(season, date) {
  const table = new Map();
  const row = id => { if (!table.has(id)) table.set(id, { id, w: 0, l: 0, rs: 0, ra: 0, results: [], division: divisionOf(id, season) }); return table.get(id); };
  for (const g of gtData.games) {
    if (g.season !== season) continue;
    row(g.home_id); row(g.away_id);
    if (g.date >= date || g.finished_later || !decided(g)) continue;
    for (const team of [g.home_id, g.away_id]) {
      const r = row(team), w = won(g, team);
      r.w += w; r.l += !w; r.rs += scored(g, team); r.ra += allowed(g, team); r.results.push(w);
    }
  }
  const rows = [...table.values()].map(r => ({ ...r, diff: r.w - r.l, league: r.division.slice(0, 2) }));
  rows.sort((a, b) => b.diff - a.diff || b.w - a.w || a.id - b.id);
  const leaders = new Map();
  for (const r of rows) if (!leaders.has(r.division)) leaders.set(r.division, r);
  for (const r of rows) r.gb = (leaders.get(r.division).diff - r.diff) / 2;
  // the field: each division's top (2020: top two) plus the wild cards (schedule_travel's settings; 2020 took two)
  const { perDivision, slots } = PLAYOFF_FORMAT(season), automatic = new Set();
  for (const division of new Set(rows.map(r => r.division))) rows.filter(r => r.division === division).slice(0, perDivision).forEach(r => automatic.add(r));
  for (const league of ["AL", "NL"]) {
    const others = rows.filter(r => r.league === league && !automatic.has(r));
    others.forEach((r, k) => { r.rank = k + 1; });
    const lastIn = others[slots - 1]?.diff, firstOut = others[slots]?.diff;
    for (const r of rows.filter(x => x.league === league)) r.margin = (automatic.has(r) || r.rank <= slots) ? (r.diff - firstOut) / 2 : (r.diff - lastIn) / 2;
  }
  return rows;
}

function drawStandings(ctx) {
  const rows = standingsBefore(ctx.season, ctx.date);
  const streak = results => { if (!results.length) return "—"; const last = results.at(-1); let n = 0; for (let k = results.length - 1; k >= 0 && results[k] === last; k--) n++; return `${last ? "W" : "L"}${n}`; };
  const ten = r => { const t = r.results.slice(-10); return `${t.filter(Boolean).length}-${t.filter(x => !x).length}`; };
  // two rows, as standings are usually printed: the AL's East, Central and West, then the NL's
  const held = new Set(Object.values(DATA.divisions || {}));
  const head = [["Team"], ["W", true], ["L", true], ["Pct", true], ["GB", true], ['<span title="Run differential">RD</span>', true],
    ['<span title="Record in the last 10 games">L10</span>', true], ['<span title="Current streak">Strk</span>', true], ['<span title="Playoff margin (see below)">PM</span>', true]];
  const games = x => Number.isInteger(x) ? String(x) : x.toFixed(1);  // half games keep their .5
  const table = div => `<div><h4>${esc(div)}</h4>${dataTable(head, rows.filter(r => r.division === div).map(r =>
    [`<button type="button" class="pp-open" data-team="${r.id}" title="${esc(teamCode(r.id, ctx.season))}">${esc(teamAbbrev(r.id, ctx.season))}</button>`, r.w, r.l, winPct(r.w, r.l),
      r.gb ? games(r.gb) : '<span data-sort="0">—</span>', plusMinus(r.rs - r.ra, 0), ten(r), streak(r.results), !isNum(r.margin) ? "—" : r.margin > 0 ? `+${games(r.margin)}` : r.margin < 0 ? `−${games(-r.margin)}` : "0"]))}</div>`;
  const leagues = ["AL", "NL"].map(league => `<div class="gt-standings">${["East", "Central", "West"].map(part => `${league} ${part}`).filter(div => held.has(div)).map(table).join("")}</div>`).join("");
  setBody(ctx, `<h3 class="gt-title">Standings entering ${esc(ctx.date)}</h3>${leagues}` +
    notes("Every decided game before this date, as the project’s pre-game standings count them (<code>src/features/schedule_travel.py</code>): ties and the games finished on a later day (<code>silver.finished_later</code>, whose finishing date is not held) are left out, so a season’s final standings can differ from the official ones by those games.",
      `Hover a team for its name. RD: run differential; L10: the last ten games; Strk: the current streak. PM, playoff margin: games ahead of the first team out (in the field) or behind the last team in (out of it), with ${ctx.season === 2020 ? "the top two of each division and two wild cards a league (2020’s format)" : ctx.season <= 2011 ? "one wild card a league" : `${ctx.season <= 2021 ? "two" : "three"} wild cards a league`}. Divisions from <code>DIVISIONS</code> in that module (Houston in the NL Central through 2012).`));
}

// ================================================================ one team
function teamSeasonRows(ctx) {
  return teamGames(ctx.team, ctx.season).map(g => ({ g, rs: scored(g, ctx.team), ra: allowed(g, ctx.team), w: won(g, ctx.team), home: g.home_id === ctx.team }));
}

/** A team's record in a season, such as 95-67. */
const winLoss = (team, season) => { const games = teamGames(team, season).filter(decided), wins = games.filter(g => won(g, team)).length; return `${wins}-${games.length - wins}`; };

async function drawTeamPage(ctx) {
  const rows = teamSeasonRows(ctx), code = statcastCode(ctx.team);
  const [elo, pas] = await Promise.all([
    gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, CASE WHEN game_pk IN (SELECT game_pk FROM silver.games WHERE home_team_id = ${ctx.team}) THEN home_elo_pre ELSE away_elo_pre END AS elo
FROM gold.team_strength WHERE season = ${ctx.season} AND game_pk IN (SELECT game_pk FROM silver.games WHERE season = ${ctx.season} AND (home_team_id = ${ctx.team} OR away_team_id = ${ctx.team}))`),
    cached(`team-pas|${ctx.season}|${code}`, async () => {
      const pitched = await gtRows(`SELECT CAST(batter AS INTEGER) AS batter, CAST(pitcher AS INTEGER) AS pitcher,
  (CASE WHEN inning_topbot = 'Top' THEN away_team ELSE home_team END) = '${code}' AS batting, description, events,
  estimated_woba_using_speedangle AS xwoba, woba_value, CAST(woba_denom AS DOUBLE) AS woba_denom, launch_speed, CAST(zone AS INTEGER) AS zone
FROM silver.pitches WHERE game_year = ${ctx.season} AND events IS NOT NULL AND (home_team = '${code}' OR away_team = '${code}')`);
      return pitched.length ? pitched : gtRows(`SELECT CAST(p.batter_id AS INTEGER) AS batter, CAST(p.pitcher_id AS INTEGER) AS pitcher,
  (CASE WHEN p.is_top_inning THEN g.away_team_id ELSE g.home_team_id END) = ${ctx.team} AS batting, ${PLAY_EVENT} AS events
FROM bronze.mlb_pbp_plays AS p JOIN silver.games AS g ON g.game_pk = p.game_pk
WHERE p.season = ${ctx.season} AND (g.home_team_id = ${ctx.team} OR g.away_team_id = ${ctx.team})`);
    })]);
  if (!ctx.live()) return;
  const eloOf = new Map(elo.map(r => [r.game_pk, r.elo]));
  const sum = (list, key) => list.reduce((s, r) => s + r[key], 0), rec = list => `${list.filter(r => r.w).length}-${list.filter(r => decided(r.g) && !r.w).length}`;
  let running = 0;
  const diffLine = rows.map((r, k) => ({ x: k + 1, y: (running += r.rs - r.ra) }));
  const eloLine = rows.map((r, k) => ({ x: k + 1, y: eloOf.get(r.g.game_pk) })).filter(p => isNum(p.y));
  const tracked = pas.some(p => p.woba_denom), quality = t => tracked ? t.xwobaRate : t.obp + t.slg, measure = tracked ? "xwOBA" : "OPS";
  const leaders = (batting, minimum, idKey, roleName) => [...groupBy(pas.filter(p => p.batting === batting), p => p[idKey])].map(([id, list]) => ({ id, t: tally(list) }))
    .filter(x => x.t.pa >= minimum).sort((a, b) => batting ? quality(b.t) - quality(a.t) : quality(a.t) - quality(b.t)).slice(0, 8)
    .map(x => [playerButton(x.id, ctx.season, roleName), x.t.pa, batting ? x.t.hr : pct1(x.t.kRate), batting ? `${rate3(x.t.avg)}/${rate3(x.t.obp)}/${rate3(x.t.slg)}` : pct1(x.t.bbRate), rate3(quality(x.t))]);
  const summary = [["Record", rec(rows)], ["Home", rec(rows.filter(r => r.home))], ["Away", rec(rows.filter(r => !r.home))], ["Runs scored", sum(rows, "rs")], ["Runs allowed", sum(rows, "ra")], ["Run differential", plusMinus(sum(rows, "rs") - sum(rows, "ra"), 0)]];
  if (!setBody(ctx, `<h3 class="gt-title">${esc(teamName(ctx.team, ctx.season))} <small>${ctx.season}</small></h3><dl class="gt-facts">${summary.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>` +
    `<div class="pp-two"><div>${panelHolder(false, "Run differential through the season", "gt-canvas")}</div><div>${panelHolder(false, "Elo entering each game", "gt-canvas-2")}</div></div>` +
    `<div class="pp-two"><div><h4>Hitters by ${measure} (100+ PA)</h4>${dataTable([["Hitter"], ["PA", true], ["HR", true], ["AVG/OBP/SLG", true], [measure, true]], leaders(true, 100, "batter", "hitters"))}</div>` +
    `<div><h4>Pitchers by ${measure} allowed (100+ batters)</h4>${dataTable([["Pitcher"], ["BF", true], ["K %", true], ["BB %", true], [measure, true]], leaders(false, 100, "pitcher", "pitchers"))}</div></div>` +
    notes("Every game of the season, suspended ones included (this is a look back, not a pre-game figure). Elo is the project’s rating <b>entering</b> each game (<code>gold.team_strength</code>).",
      tracked ? "Leaders from the plate appearances in <code>silver.pitches</code>; click a name for the player’s card."
        : "Leaders from the plate appearances in <code>bronze.mlb_pbp_plays</code> (pitches are tracked from 2016, so there is no xwOBA)."))) return;
  panelChart({ type: "line", data: { datasets: [{ label: "Run differential", data: diffLine, borderColor: token("--single"), borderWidth: 2, pointRadius: 0 }] },
    options: chartOptions(axis("Game of the season", { type: "linear" }), axis("Runs")) }, "gt-canvas");
  panelChart({ type: "line", data: { datasets: [{ label: "Elo entering the game", data: eloLine, borderColor: token("--single"), borderWidth: 2, pointRadius: 0 }] },
    options: chartOptions(axis("Game of the season", { type: "linear" }), axis("Elo")) }, "gt-canvas-2");
}

// ---- two teams side by side: what each statistic adds up over a team's games, from its own batting (b) and the other side's (o)
const perGame = name => `sum(${name}) / count(*)`, over = (top, bottom) => `sum(${top}) / nullif(sum(${bottom}), 0)`;
const sluggingOf = side => over(`${side}.h + ${side}.doubles + 2 * ${side}.triples + 3 * ${side}.hr`, `${side}.ab`);
const twoPlaces = v => v.toFixed(2);
const TEAM_STATISTICS = [
  ["Results", "Winning percentage", "sum(CAST(b.scored > o.scored AS INTEGER)) / nullif(sum(CAST(b.scored <> o.scored AS INTEGER)), 0)", rate3],
  ["Results", "Runs scored a game", perGame("b.scored"), twoPlaces],
  ["Results", "Runs allowed a game", perGame("o.scored"), twoPlaces, "lower"],
  ["Results", "Run difference a game", perGame("b.scored - o.scored"), v => plusMinus(v, 2)],
  ["Batting", "AVG", over("b.h", "b.ab"), rate3],
  ["Batting", "SLG", sluggingOf("b"), rate3],
  ["Batting", "wOBA", over("b.woba", "b.woba_pa"), rate3],
  ["Batting", "xwOBA", over("b.xwoba", "b.woba_pa"), rate3],
  ["Batting", "Home runs a game", perGame("b.hr"), twoPlaces],
  ["Batting", "Walks a game", perGame("b.bb"), twoPlaces],
  ["Batting", "Strikeouts a game", perGame("b.k"), twoPlaces, "lower"],
  ["Batting", "Hard-hit %", over("o.hard_allowed", "o.contact_allowed"), pctText],
  ["Batting", "Barrel %", over("o.barrels_allowed", "o.contact_allowed"), pctText],
  ["Batting", "Chase %", over("b.chases", "b.outside"), pctText, "lower"],
  ["Batting", "Whiff %", over("b.whiffs", "b.swings"), pctText, "lower"],
  ["Pitching and defense", "AVG allowed", over("o.h", "o.ab"), rate3, "lower"],
  ["Pitching and defense", "SLG allowed", sluggingOf("o"), rate3, "lower"],
  ["Pitching and defense", "wOBA allowed", over("o.woba", "o.woba_pa"), rate3, "lower"],
  ["Pitching and defense", "xwOBA allowed", over("o.xwoba", "o.woba_pa"), rate3, "lower"],
  ["Pitching and defense", "Home runs allowed a game", perGame("o.hr"), twoPlaces, "lower"],
  ["Pitching and defense", "Walks allowed a game", perGame("o.bb"), twoPlaces, "lower"],
  ["Pitching and defense", "Strikeouts thrown a game", perGame("o.k"), twoPlaces],
  ["Pitching and defense", "Hard-hit % allowed", over("b.hard_allowed", "b.contact_allowed"), pctText, "lower"],
  ["Pitching and defense", "Barrel % allowed", over("b.barrels_allowed", "b.contact_allowed"), pctText, "lower"],
  ["Pitching and defense", "Chase % drawn", over("o.chases", "o.outside"), pctText],
  ["Pitching and defense", "Whiff % drawn", over("o.whiffs", "o.swings"), pctText],
].map(([section, label, sql, show, better], n) => ({ key: `s${n}`, section, label, sql, show, lower: better === "lower" }));

/** Every team of a season, one row each: its id and s0, s1, … as in TEAM_STATISTICS. */
function teamComparisonSql(season) {
  const box = name => `CASE WHEN t.is_home THEN x.homeBatting${name} ELSE x.awayBatting${name} END`;
  return `WITH sides AS (
  SELECT t.game_pk, t.is_home, t.team_id, t.runs_scored AS scored, ${box("AB")} AS ab, ${box("H")} AS h, ${box("2B")} AS doubles, ${box("3B")} AS triples,
    ${box("HR")} AS hr, ${box("BB")} AS bb, ${box("K")} AS k, s.bat_woba_num AS woba, s.bat_xwoba_num AS xwoba, s.bat_woba_den AS woba_pa, s.bat_o_swings AS chases,
    s.bat_pitches_out_zone AS outside, s.bat_whiffs AS whiffs, s.bat_swings AS swings, s.pit_hard_sum AS hard_allowed, s.pit_barrel_sum AS barrels_allowed, s.pit_bip AS contact_allowed
  FROM silver.team_game AS t JOIN silver.game_boxscore AS x ON x.game_pk = t.game_pk
  LEFT JOIN gold.team_batting_statcast AS s ON s.game_pk = t.game_pk AND s.bat_is_home = CAST(t.is_home AS INTEGER) WHERE t.season = ${season})
SELECT CAST(b.team_id AS INTEGER) AS id, CAST(count(*) AS INTEGER) AS games, ${TEAM_STATISTICS.map(s => `CAST(${s.sql} AS DOUBLE) AS ${s.key}`).join(", ")}
FROM sides AS b JOIN sides AS o ON o.game_pk = b.game_pk AND o.is_home <> b.is_home GROUP BY b.team_id`;
}
async function drawTeamComparison(ctx) {
  const teams = await cached(`team-comparison|${ctx.season}`, () => gtRows(teamComparisonSql(ctx.season)));
  if (!ctx.live()) return;
  const name = id => teamName(id, ctx.season), rowOf = id => teams.find(t => t.id === id);
  const others = teams.map(t => t.id).filter(id => id !== ctx.team).sort((a, b) => name(a).localeCompare(name(b)));
  const picked = Number(gtOption("compare.other", others[0])), other = others.includes(picked) ? picked : others[0];
  setControls(ctx, gtField("compare.other", "Side by side with", others.map(id => [String(id), name(id)]), String(others[0])));
  const held = TEAM_STATISTICS.filter(s => teams.some(t => isNum(t[s.key])));
  setBody(ctx, twoSideBySide(teams, [ctx.team, other].map(id => [`${name(id)} · ${winLoss(id, ctx.season)}`, rowOf(id)]), held) +
    notes(`Percentiles rank against the ${teams.length} teams of ${ctx.season}, with ties counted half. Every regular-season game counts, suspended ones included.`,
      "Runs from <code>silver.team_game</code>, hits, walks and strikeouts from the box scores (<code>silver.game_boxscore</code>)" +
      (held.length < TEAM_STATISTICS.length ? `. Pitches are tracked from ${FIRST_PITCH_SEASON}, so ${ctx.season} has no wOBA, hard-hit, chase or whiff figures.`
        : ", and the rest from the tracked pitches (<code>gold.team_batting_statcast</code>). Chase and whiff rates leave out foul bunts, which the player card counts: the difference is a few tenths of a point at most.")));
}

const KM_PER_MILE = 1.609344;  // gold.schedule_travel holds kilometres; the page shows miles
async function drawTravel(ctx) {
  const rows = teamSeasonRows(ctx);
  const travel = await gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, home_trip_game_number, away_trip_game_number, home_tz_shift_hours, away_tz_shift_hours,
  home_travel_km, away_travel_km, home_getaway_day, away_getaway_day FROM gold.schedule_travel WHERE game_pk IN (${rows.map(r => r.g.game_pk).join(", ") || 0})`);
  if (!ctx.live()) return;
  const of = new Map(travel.map(t => [t.game_pk, t]));
  const side = (r, key) => of.get(r.g.game_pk)?.[`${r.home ? "home" : "away"}_${key}`];
  let previous = null;
  const table = rows.map(r => {
    const rest = previous ? Math.max(0, Math.round((Date.parse(r.g.date) - Date.parse(previous)) / 864e5) - 1) : null;   // the second game of a doubleheader: 0 days off
    previous = r.g.date;
    return { r, rest, mi: isNum(side(r, "travel_km")) ? side(r, "travel_km") / KM_PER_MILE : null, tz: side(r, "tz_shift_hours"), trip: side(r, "trip_game_number"), getaway: side(r, "getaway_day") };
  });
  const total = table.reduce((s, x) => s + (x.mi || 0), 0), shifted = table.filter(x => Math.abs(x.tz || 0) >= 2).length;
  if (!setBody(ctx, `<p>${esc(teamName(ctx.team, ctx.season))} travelled about ${Math.round(total).toLocaleString()} miles in ${ctx.season}; ${shifted} games came after a time-zone shift of two hours or more.</p>` +
    panelHolder(false, "Miles travelled before each game", "gt-canvas") +
    `<details class="gt-more"><summary>Game by game (${table.length})</summary>${dataTable([["Date"], ["Game"], ["Days off before", true], ["Miles travelled", true], ["Time-zone shift (h)", true], ["Game of trip or homestand", true], ["Getaway day"]],
      table.map(x => [gameButton(x.r.g, x.r.g.date), esc(versus(x.r.g, ctx.team)), x.rest ?? "—", isNum(x.mi) ? Math.round(x.mi).toLocaleString() : "—", plusMinus(x.tz, 0) || "0", fixed(x.trip, 0), x.getaway ? "yes" : ""]))}</details>` +
    notes("Schedule facts known before each game (<code>gold.schedule_travel</code>): miles from the previous game’s ballpark (the table holds kilometres; the page divides by 1.609344), the shift in time zones, the game’s place in its trip or homestand, and whether the team leaves town after it. Days off come from the schedule."))) return;
  panelChart({ type: "bar", data: { datasets: [{ label: "Miles travelled", data: table.map((x, k) => ({ x: k + 1, y: x.mi || 0 })), backgroundColor: token("--single"), borderRadius: 2 }] },
    options: chartOptions(axis("Game of the season", { type: "linear" }), axis("Miles")) }, "gt-canvas");
}

async function drawBullpen(ctx) {
  const end = ctx.date, days = Array.from({ length: 7 }, (_, k) => new Date(Date.parse(`${end}T12:00:00Z`) - (7 - k) * 864e5).toISOString().slice(0, 10));
  const [apps, avail] = await Promise.all([
    gtRows(`SELECT CAST(pitcher_id AS INTEGER) AS id, strftime(game_date, '%Y-%m-%d') AS day, CAST(pitches AS INTEGER) AS pitches, is_starter
FROM gold.pitcher_appearance WHERE team_id = ${ctx.team} AND season = ${ctx.season} AND game_date BETWEEN DATE '${days[0]}' AND DATE '${days[6]}'`),
    gtRows(`SELECT CAST(pitcher_id AS INTEGER) AS id, pitches_1d, pitches_2d, availability, CAST(relief_games AS INTEGER) AS relief_games
FROM gold.reliever_availability WHERE team_id = ${ctx.team} AND game_date = DATE '${end}' AND game_pk = (SELECT min(game_pk) FROM gold.reliever_availability WHERE team_id = ${ctx.team} AND game_date = DATE '${end}')`)]);
  if (!ctx.live()) return;
  const relievers = [...new Set([...apps.filter(a => !a.is_starter).map(a => a.id), ...avail.map(a => a.id)])];
  const cell = (id, day) => { const list = apps.filter(a => a.id === id && a.day === day); return list.length ? list.reduce((s, a) => s + a.pitches, 0) + (list.some(a => a.is_starter) ? " S" : "") : ""; };
  const of = new Map(avail.map(a => [a.id, a]));
  const rows = relievers.map(id => ({ id, cells: days.map(d => cell(id, d)), a: of.get(id) }))
    .sort((x, y) => (y.cells.filter(Boolean).length - x.cells.filter(Boolean).length) || personName(x.id).localeCompare(personName(y.id)));
  const heat = v => { const n = parseInt(v, 10); return n ? ` class="cell" style="--heat:${Math.min(90, 15 + n * 2)}%"` : ""; };
  const head = `<tr><th>Reliever</th>${days.map(d => `<th class="num">${esc(new Date(`${d}T12:00:00Z`).toLocaleDateString(undefined, { weekday: "short", month: "numeric", day: "numeric", timeZone: "UTC" }))}</th>`).join("")}` +
    `<th class="num">Yesterday (table)</th><th class="num">Two days before (table)</th><th class="num">Availability</th></tr>`;
  const body = rows.map(r => `<tr><th scope="row">${playerButton(r.id, ctx.season, "pitchers")}</th>${r.cells.map(v => `<td${heat(v)}>${esc(String(v))}</td>`).join("")}` +
    `<td class="num">${fixed(r.a?.pitches_1d, 0)}</td><td class="num">${fixed(r.a?.pitches_2d, 0)}</td><td class="num">${isNum(r.a?.availability) ? pctText(r.a.availability) : "—"}</td></tr>`).join("");
  setBody(ctx, `<h3 class="gt-title">${esc(teamName(ctx.team, ctx.season))} bullpen entering ${esc(end)}</h3>` +
    (rows.length ? `<div class="table-wrap"><table class="data pp-counts gt-bullpen"><thead>${head}</thead><tbody>${body}</tbody></table></div>` : `<div class="status">No relief appearances in the seven days before ${esc(end)}.</div>`) +
    notes("Pitches thrown on each of the seven days before the date, as managers read a bullpen card (an S marks a start). From <code>gold.pitcher_appearance</code>.",
      `The last three columns are <code>gold.reliever_availability</code>’s values <b>entering</b> the team’s game that day (the first game of a doubleheader); they are blank when the team did not play on ${esc(end)}.`));
}

function lineupRows(ctx) {
  return cached(`lineups|${ctx.season}|${ctx.team}`, () => gtRows(`SELECT CAST(l.game_pk AS INTEGER) AS game_pk, CAST(l.batting_order AS INTEGER) AS slot,
  CAST(l.mlbam_id AS INTEGER) AS id, l.player_name, CAST(l.fielding_pos AS INTEGER) AS pos
FROM silver.lineup_actual AS l JOIN silver.games AS g ON g.game_pk = l.game_pk
WHERE l.season = ${ctx.season} AND ((l.is_home AND g.home_team_id = ${ctx.team}) OR (NOT l.is_home AND g.away_team_id = ${ctx.team}))
ORDER BY g.game_date, l.game_pk, slot`));
}

/** The name on a player's back, with a suffix kept: "Guerrero Jr.". */
function lastName(full) {
  const words = full.trim().split(/\s+/), suffixed = words.length > 2 && /^(Jr|Sr|II|III|IV)\.?$/i.test(words.at(-1));
  return words.slice(suffixed ? -2 : -1).join(" ");
}

async function drawLineupGrid(ctx, kind) {
  const rows = await lineupRows(ctx);
  if (!ctx.live()) return;
  const show = gtOption(`${kind}.show`, "grid"), games = teamSeasonRows(ctx), byGame = groupBy(rows, r => r.game_pk);
  setControls(ctx, gtField(`${kind}.show`, "Show", [["grid", kind === "lineups" ? "Who hit where" : "Who played where"], ["games", "Game by game"]], "grid"));
  const keys = kind === "lineups" ? [1, 2, 3, 4, 5, 6, 7, 8, 9] : [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const keyOf = r => kind === "lineups" ? r.slot : r.pos, label = k => kind === "lineups" ? String(k) : POSITIONS[k];
  const name = r => r.player_name || personName(r.id);
  if (show === "games") {
    const table = games.filter(x => byGame.has(x.g.game_pk)).map(x => {
      const list = byGame.get(x.g.game_pk);
      return [gameButton(x.g, x.g.date), esc(versus(x.g, ctx.team)), ...keys.map(k => { const r = list.find(l => keyOf(l) === k); return r ? esc(lastName(name(r))) : ""; })];
    });
    setBody(ctx, dataTable([["Date"], ["Game"], ...keys.map(k => [label(k)])], table) + notes("Starting lineups only (<code>silver.lineup_actual</code>): substitutions are not held. Last names shown; hover nothing, click the date for the game."));
    return;
  }
  const players = [...groupBy(rows, r => r.id)].map(([id, list]) => ({ id, name: name(list[0]), list })).sort((a, b) => b.list.length - a.list.length);
  const most = Math.max(1, ...players.flatMap(p => keys.map(k => p.list.filter(l => keyOf(l) === k).length)));
  const body = players.map(p => `<tr><th scope="row">${playerButton(p.id, ctx.season, "hitters", p.name)}</th><td class="num">${p.list.length}</td>` +
    keys.map(k => { const n = p.list.filter(l => keyOf(l) === k).length; return `<td${n ? ` class="cell" style="--heat:${Math.round(10 + 80 * n / most)}%"` : ""}>${n || ""}</td>`; }).join("") + `</tr>`).join("");
  setBody(ctx, `<div class="table-wrap"><table class="data pp-counts"><thead><tr><th>Player</th><th class="num">Starts</th>${keys.map(k => `<th class="num">${label(k)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>` +
    notes(`${kind === "lineups" ? "Starts in each batting slot" : "Starts at each position"} in ${ctx.season}, redder for more. Starting lineups only (<code>silver.lineup_actual</code>): substitutions and late-game moves are not held.`));
}

function drawHeadToHead(ctx) {
  const others = [...new Set(gtData.games.filter(g => g.home_id === ctx.team || g.away_id === ctx.team).flatMap(g => [g.home_id, g.away_id]))].filter(t => t !== ctx.team)
    .sort((a, b) => teamName(a, ctx.season).localeCompare(teamName(b, ctx.season)));
  const opp = Number(gtOption("h2h.opponent", others[0]));
  const opponent = others.includes(opp) ? opp : others[0];
  setControls(ctx, gtField("h2h.opponent", "Opponent", others.map(t => [String(t), teamName(t, ctx.season)]), String(others[0])));
  const meetings = gtData.games.filter(g => (g.home_id === ctx.team && g.away_id === opponent) || (g.away_id === ctx.team && g.home_id === opponent));
  const bySeason = [...groupBy(meetings, g => g.season)].map(([season, list]) => [season, `${list.filter(g => won(g, ctx.team)).length}-${list.filter(g => won(g, opponent)).length}`,
    list.reduce((s, g) => s + scored(g, ctx.team), 0), list.reduce((s, g) => s + scored(g, opponent), 0)]);
  const total = ["All", `${meetings.filter(g => won(g, ctx.team)).length}-${meetings.filter(g => won(g, opponent)).length}`, meetings.reduce((s, g) => s + scored(g, ctx.team), 0), meetings.reduce((s, g) => s + scored(g, opponent), 0)];
  const recent = meetings.slice(-15).reverse().map(g => [gameButton(g, g.date), esc(versus(g, ctx.team)), esc(gameLabel(g)), won(g, ctx.team) ? "W" : decided(g) ? "L" : "T", pctText(g.close_home)]);
  setBody(ctx, `<div class="pp-two"><div><h4>${esc(teamName(ctx.team, ctx.season))} against ${esc(teamName(opponent, ctx.season))}</h4>${dataTable([["Season"], ["W-L", true], ["Runs for", true], ["Runs against", true]], bySeason, total)}</div>` +
    `<div><h4>Last ${recent.length} meetings</h4>${dataTable([["Date"], ["Game"], ["Score"], ["Result"], ["Home close (no-vig)", true]], recent)}</div></div>` +
    notes(`Every regular-season meeting in the snapshot (${gtData.games.reduce((a, g) => Math.min(a, g.season), Infinity)}–${gtData.games.reduce((a, g) => Math.max(a, g.season), 0)}; 2020 is kept apart), suspended games included.`));
}

async function drawPlatoonResults(ctx) {
  const all = gtData.games.filter(g => g.home_id === ctx.team || g.away_id === ctx.team);
  const hands = await cached(`platoon-hands|${ctx.team}`, async () => {
    const theirs = "game_pk IN (SELECT game_pk FROM silver.games WHERE home_team_id = " + ctx.team + " OR away_team_id = " + ctx.team + ")";
    const held = await gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, is_home, opposing_starter_hand AS hand FROM gold.platoon_game WHERE ${theirs}`);
    if (held.every(h => h.hand)) return held;
    // no pitches to read a hand from: the hand of the first pitcher each side faced
    const faced = await gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, NOT is_top_inning AS is_home, arg_min(pitch_hand, at_bat_index) AS hand FROM bronze.mlb_pbp_plays WHERE season < ${FIRST_PITCH_SEASON} AND ${theirs} GROUP BY ALL`);
    return [...faced, ...held.filter(h => h.hand)];   // the later entry wins below
  });
  if (!ctx.live()) return;
  const handOf = new Map(hands.map(h => [`${h.game_pk}|${h.is_home}`, h.hand]));
  const hand = g => handOf.get(`${g.game_pk}|${g.home_id === ctx.team}`);
  const line = list => { const w = list.filter(g => won(g, ctx.team)).length, l = list.filter(g => decided(g) && !won(g, ctx.team)).length;
    if (!list.length) return [0, "—", "—", "—", "—"];   // no starter hand held (the isolated 2020 season has no gold.platoon_game)
    return [list.length, `${w}-${l}`, winPct(w, l), fixed(list.reduce((s, g) => s + scored(g, ctx.team), 0) / list.length, 2), fixed(list.reduce((s, g) => s + allowed(g, ctx.team), 0) / list.length, 2)]; };
  const rows = [...groupBy(all, g => g.season)].flatMap(([season, list]) => ["L", "R"].map(h => [season === ctx.season ? `<b>${season}</b>` : season, h === "L" ? "Left-handed" : "Right-handed", ...line(list.filter(g => hand(g) === h))]));
  setBody(ctx, dataTable([["Season"], ["Opposing starter"], ["Games", true], ["W-L", true], ["Pct", true], ["Runs scored / game", true], ["Runs allowed / game", true]], rows,
    ["All", "", ...line(all.filter(g => hand(g)))]) +
    notes("Results by the throwing hand of the opposing starter (<code>gold.platoon_game</code>, known before the game; before 2016 the hand comes from the play-by-play). Every season of the team, the chosen one in bold."));
}

function drawRunDistributions(ctx) {
  const rows = teamSeasonRows(ctx), league = gtData.games.filter(g => g.season === ctx.season).flatMap(g => [g.home_score, g.away_score]);
  const top = 15, bins = list => Array.from({ length: top + 1 }, (_, k) => list.filter(v => k === top ? v >= top : v === k).length / (list.length || 1));
  const labels = Array.from({ length: top + 1 }, (_, k) => k === top ? `${top}+` : String(k));
  const mean = list => list.reduce((s, v) => s + v, 0) / (list.length || 1);
  if (!setBody(ctx, panelHolder(false, "Runs per game", "gt-canvas") +
    notes(`${esc(teamName(ctx.team, ctx.season))} scored ${fixed(mean(rows.map(r => r.rs)), 2)} and allowed ${fixed(mean(rows.map(r => r.ra)), 2)} runs a game in ${ctx.season}; a league team scored ${fixed(mean(league), 2)}. Bars are shares of the team’s games; the line is the league’s.`,
      "Table: <code>silver.games</code>"))) return;
  panelChart({ type: "bar", data: { labels, datasets: [
    { label: "Runs scored", data: bins(rows.map(r => r.rs)).map(v => 100 * v), backgroundColor: token("--s1"), borderRadius: 2 },
    { label: "Runs allowed", data: bins(rows.map(r => r.ra)).map(v => 100 * v), backgroundColor: token("--s2"), borderRadius: 2 },
    { label: "League team", data: bins(league).map(v => 100 * v), type: "line", borderColor: token("--muted"), borderWidth: 2, pointRadius: 2 },
  ] }, options: chartOptions(axis("Runs in the game"), axis("% of games")) }, "gt-canvas");
}

async function drawLuck(ctx) {
  const season = ctx.season, games = gtData.games.filter(g => g.season === season);
  const [box, length] = await Promise.all([
    cached(`box|${season}`, () => gtRows(`SELECT CAST(b.game_pk AS INTEGER) AS game_pk, b.awayBattingAB, b.awayBattingH, b.awayBatting2B, b.awayBatting3B, b.awayBattingHR, b.awayBattingBB,
  b.homeBattingAB, b.homeBattingH, b.homeBatting2B, b.homeBatting3B, b.homeBattingHR, b.homeBattingBB FROM silver.game_boxscore AS b JOIN silver.games AS g ON g.game_pk = b.game_pk WHERE g.season = ${season}`)),
    cached(`innings|${season}`, async () => {
      const pitched = await gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, CAST(max(inning) AS INTEGER) AS innings FROM silver.pitches WHERE game_year = ${season} GROUP BY 1`);
      return pitched.length ? pitched : gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, CAST(max(inning) AS INTEGER) AS innings FROM bronze.mlb_pbp_plays WHERE season = ${season} GROUP BY 1`);
    })]);
  if (!ctx.live()) return;
  const boxOf = new Map(box.map(b => [b.game_pk, b])), inningsOf = new Map(length.map(r => [r.game_pk, r.innings]));
  // BaseRuns (David Smyth) without hit batters, which this box score does not hold
  const baseRuns = s => { const tb = s.H + s.D + 2 * s.T + 3 * s.HR, a = s.H + s.BB - s.HR, b = (1.4 * tb - 0.6 * s.H - 3 * s.HR + 0.1 * s.BB) * 1.02, c = s.AB - s.H; return b + c > 0 ? a * b / (b + c) + s.HR : 0; };
  const add = (s, b, side) => { for (const [k, col] of [["AB", "AB"], ["H", "H"], ["D", "2B"], ["T", "3B"], ["HR", "HR"], ["BB", "BB"]]) s[k] += b?.[`${side}Batting${col}`] || 0; };
  const pyth = (rs, ra, g) => { if (!g || !(rs + ra)) return 0; const x = ((rs + ra) / g) ** 0.287; return g * rs ** x / (rs ** x + ra ** x); };
  const teams = new Map();
  for (const g of games) for (const team of [g.home_id, g.away_id]) {
    if (!teams.has(team)) teams.set(team, { id: team, g: 0, w: 0, l: 0, rs: 0, ra: 0, oneW: 0, oneL: 0, xW: 0, xL: 0, bat: { AB: 0, H: 0, D: 0, T: 0, HR: 0, BB: 0 }, opp: { AB: 0, H: 0, D: 0, T: 0, HR: 0, BB: 0 } });
    const t = teams.get(team), home = g.home_id === team, w = won(g, team);
    t.g++; t.rs += scored(g, team); t.ra += allowed(g, team);
    if (decided(g)) { t[w ? "w" : "l"]++; if (Math.abs(g.home_score - g.away_score) === 1) t[w ? "oneW" : "oneL"]++; if ((inningsOf.get(g.game_pk) || 9) > (g.scheduled_innings || 9)) t[w ? "xW" : "xL"]++; }
    add(t.bat, boxOf.get(g.game_pk), home ? "home" : "away"); add(t.opp, boxOf.get(g.game_pk), home ? "away" : "home");
  }
  const rows = [...teams.values()].map(t => ({ ...t, pw: pyth(t.rs, t.ra, t.w + t.l), bw: pyth(baseRuns(t.bat), baseRuns(t.opp), t.w + t.l), bsr: baseRuns(t.bat), bsra: baseRuns(t.opp) }))
    .sort((a, b) => (b.w - b.pw) - (a.w - a.pw));
  const cell = (t, text) => t.id === ctx.team ? `<b>${text}</b>` : text;
  setBody(ctx, dataTable([["Team"], ["W-L", true], ["RS", true], ["RA", true], ["Pythagenpat W", true], ["W − Pyth", true], ["BaseRuns RS", true], ["BaseRuns RA", true], ["BaseRuns W", true], ["W − BaseRuns", true], ["One-run", true], ["Extra innings", true]],
    rows.map(t => [cell(t, `<button type="button" class="pp-open" data-team="${t.id}">${esc(teamCode(t.id, season))}</button>`), cell(t, `${t.w}-${t.l}`), t.rs, t.ra, fixed(t.pw, 1), cell(t, plusMinus(t.w - t.pw)),
      fixed(t.bsr, 0), fixed(t.bsra, 0), fixed(t.bw, 1), plusMinus(t.w - t.bw), `${t.oneW}-${t.oneL}`, `${t.xW}-${t.xL}`])) +
    notes("Sorted by wins above Pythagenpat (exponent ((RS + RA) / G)^0.287). BaseRuns estimates runs from hits, extra-base hits, home runs, walks and outs in the box score (<code>silver.game_boxscore</code>), without hit batters, which it does not hold; its record uses the same Pythagenpat formula.",
      "One-run and extra-inning records from the final scores and the last inning in <code>silver.pitches</code>, against the scheduled length (seven innings in the 2020 and 2021 doubleheaders). Every game counts, suspended ones included."));
}

// ================================================================ the league
const ELO_MAX_TEAMS = 4;
let eloMenuOpen = false;   // the team list stays open while boxes are ticked (the controls are redrawn on every change)
const eloPicked = (valid = null) => String(gtOption("elo.teams", String(gtChoice.team))).split(",").map(Number).filter(t => t && (!valid || valid.has(t))).slice(0, ELO_MAX_TEAMS);

async function drawEloHistory(ctx) {
  const rows = await cached(`elo|${ctx.season}`, () => gtRows(`SELECT CAST(t.game_pk AS INTEGER) AS game_pk, strftime(t.start_time, '%Y-%m-%d') AS date, t.home_elo_pre, t.away_elo_pre,
  CAST(g.home_team_id AS INTEGER) AS home_id, CAST(g.away_team_id AS INTEGER) AS away_id FROM gold.team_strength AS t JOIN silver.games AS g ON g.game_pk = t.game_pk
WHERE t.season = ${ctx.season} ORDER BY t.start_time, t.game_pk`));
  if (!ctx.live()) return;
  const start = Date.parse(rows[0]?.date), day = d => Math.round((Date.parse(d) - start) / 864e5);
  const lines = new Map();
  for (const r of rows) for (const [id, elo] of [[r.home_id, r.home_elo_pre], [r.away_id, r.away_elo_pre]]) { if (!lines.has(id)) lines.set(id, []); if (isNum(elo)) lines.get(id).push({ x: day(r.date), y: elo }); }
  const teams = [...lines.keys()].sort((a, b) => teamCode(a, ctx.season).localeCompare(teamCode(b, ctx.season)));
  const picked = eloPicked(lines), full = picked.length >= ELO_MAX_TEAMS;
  const summary = picked.length ? picked.map(t => esc(teamCode(t, ctx.season))).join(", ") : "none";
  setControls(ctx, `<div class="field grow"><span>Highlight up to four teams</span><details class="team-menu" id="elo-menu"${eloMenuOpen ? " open" : ""}>
    <summary><span class="team-menu-names">${summary}</span> <small>(${picked.length} of ${ELO_MAX_TEAMS})</small></summary>
    <div class="team-menu-list"><p class="team-menu-note">${full ? "Four teams at most: untick one to add another." : "Tick up to four teams."}</p>${teams.map(t => `<label><input type="checkbox" data-elo="${t}"${picked.includes(t) ? " checked" : full ? " disabled" : ""}> ${esc(teamName(t, ctx.season))}${teamCode(t, ctx.season) === teamName(t, ctx.season) ? "" : ` <small>${esc(teamCode(t, ctx.season))}</small>`}</label>`).join("")}</div></details></div>`);
  const colors = ["--s1", "--s2", "--s3", "--s7"];
  const datasets = teams.map(t => { const k = picked.indexOf(t); return { label: k >= 0 ? teamName(t, ctx.season) : "", data: lines.get(t), borderColor: k >= 0 ? token(picked.length === 1 ? "--single" : colors[k]) : alpha(token("--muted"), 0.35), borderWidth: k >= 0 ? 2.5 : 1, pointRadius: 0, order: k >= 0 ? 0 : 1 }; });
  if (!setBody(ctx, panelHolder(false, `Elo in ${ctx.season}`, "gt-canvas") +
    notes("Each team’s Elo <b>entering</b> each game (<code>gold.team_strength</code>, the project’s rating with margin of victory). Grey lines are the other teams.",
      "Days from the season’s first game on the x axis."))) return;
  panelChart({ type: "line", data: { datasets }, options: chartOptions(axis("Days into the season", { type: "linear" }), axis("Elo")) }, "gt-canvas");
}

async function drawRunExpectancy(ctx) {
  const rows = await cached(`re|${ctx.season}`, () => gtRows(`WITH p AS (
  SELECT game_pk, CAST(inning AS INTEGER) AS inning, inning_topbot, at_bat_number, pitch_number, CAST(outs_when_up AS INTEGER) AS outs,
    on_1b IS NOT NULL AS b1, on_2b IS NOT NULL AS b2, on_3b IS NOT NULL AS b3, bat_score, post_bat_score
  FROM silver.pitches WHERE game_year = ${ctx.season}),
half AS (SELECT game_pk, inning, inning_topbot, max(post_bat_score) AS end_score FROM p GROUP BY ALL),
last AS (SELECT game_pk, max(inning) AS last_inning FROM p GROUP BY ALL),
starts AS (SELECT * FROM p QUALIFY row_number() OVER (PARTITION BY game_pk, at_bat_number ORDER BY pitch_number) = 1)
SELECT s.outs, s.b1, s.b2, s.b3, CAST(count(*) AS INTEGER) AS n, avg(h.end_score - s.bat_score) AS re
FROM starts AS s JOIN half AS h USING (game_pk, inning, inning_topbot) JOIN last AS l USING (game_pk)
WHERE NOT (s.inning_topbot = 'Bot' AND s.inning >= 9) AND NOT (s.inning = l.last_inning AND l.last_inning < 9) AND s.outs BETWEEN 0 AND 2
GROUP BY ALL`));
  if (!ctx.live()) return;
  const states = [[0, 0, 0, "Bases empty"], [1, 0, 0, "1st"], [0, 1, 0, "2nd"], [0, 0, 1, "3rd"], [1, 1, 0, "1st and 2nd"], [1, 0, 1, "1st and 3rd"], [0, 1, 1, "2nd and 3rd"], [1, 1, 1, "Loaded"]];
  const find = (o, b) => rows.find(r => r.outs === o && r.b1 === Boolean(b[0]) && r.b2 === Boolean(b[1]) && r.b3 === Boolean(b[2]));
  const table = states.map(b => [b[3], ...[0, 1, 2].map(o => { const r = find(o, b); return r ? `${fixed(r.re, 3)}<small>${r.n.toLocaleString()}</small>` : "—"; })]);
  setBody(ctx, dataTable([["Runners"], ["0 out", true], ["1 out", true], ["2 out", true]], table, null, "gt-re") +
    notes(`Average runs scored from each base-out state to the end of the half-inning in ${ctx.season} (RE24), with the number of plate appearances that began in it. From the first pitch of each plate appearance in <code>silver.pitches</code>.`,
      "Half-innings that may stop before three outs are left out: the bottom of the ninth and later (walk-offs) and the last inning of a game shortened before nine."));
}

async function drawSwings(ctx) {
  const teamFilter = gtOption("swings.team", "all"), code = teamFilter === "all" ? null : statcastCode(Number(teamFilter));
  const teams = [...new Set(gtData.games.filter(g => g.season === ctx.season).flatMap(g => [g.home_id, g.away_id]))].sort((a, b) => teamName(a, ctx.season).localeCompare(teamName(b, ctx.season)));
  setControls(ctx, gtField("swings.team", "Team", [["all", "Every team"], ...teams.map(t => [String(t), teamName(t, ctx.season)])], "all"));
  const rows = await gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, CAST(inning AS INTEGER) AS inning, inning_topbot = 'Top' AS top, CAST(batter AS INTEGER) AS batter,
  CAST(pitcher AS INTEGER) AS pitcher, events, des, home_win_exp + delta_home_win_exp AS after, delta_home_win_exp AS swing
FROM silver.pitches WHERE game_year = ${ctx.season} AND events IS NOT NULL AND delta_home_win_exp IS NOT NULL${code ? ` AND (home_team = '${code}' OR away_team = '${code}')` : ""}
ORDER BY abs(delta_home_win_exp) DESC LIMIT 25`);
  if (!ctx.live()) return;
  setBody(ctx, dataTable([["Game"], ["Half"], ["Batter"], ["Pitcher"], ["Play"], ["Swing (points)", true], ["Home after", true]],
    rows.map(r => { const g = gtData.byPk.get(r.game_pk); return [g ? gameButton(g, `${g.date} ${gameLabel(g)}`) : r.game_pk, `${r.top ? "Top" : "Bottom"} ${r.inning}`,
      playerButton(r.batter, ctx.season, "hitters"), playerButton(r.pitcher, ctx.season, "pitchers"), esc(r.des || eventText(r.events)), plusMinus(100 * r.swing), pctText(r.after)]; })) +
    notes("The season’s 25 plate appearances that moved the home team’s win expectancy most (Statcast’s <code>delta_home_win_exp</code> on the deciding pitch). Statcast holds no leverage index, so this ranks the swings themselves, not the pressure of the moment."));
}

async function drawExitVelocity(ctx) {
  const scope = gtOption("evla.team", "all"), code = scope === "all" ? null : statcastCode(Number(scope));
  const teams = [...new Set(gtData.games.filter(g => g.season === ctx.season).flatMap(g => [g.home_id, g.away_id]))].sort((a, b) => teamName(a, ctx.season).localeCompare(teamName(b, ctx.season)));
  setControls(ctx, gtField("evla.team", "Batted balls of", [["all", "Every hitter"], ...teams.map(t => [String(t), `${teamName(t, ctx.season)} hitters`])], "all"));
  const ev0 = 40, la0 = -60, evs = 2, las = 4, nx = 41, nz = 33;
  const rows = await cached(`evla|${ctx.season}|${code}`, () => gtRows(`SELECT ${binSql("launch_speed", ev0, evs)} AS ix, ${binSql("launch_angle", la0, las)} AS iz, CAST(count(*) AS INTEGER) AS n,
  avg(estimated_woba_using_speedangle) AS xwoba, avg(CASE WHEN launch_speed_angle = 6 THEN 1.0 ELSE 0.0 END) AS barrel
FROM silver.pitches WHERE game_year = ${ctx.season} AND type = 'X' AND launch_speed >= ${ev0} AND launch_speed < ${ev0 + nx * evs} AND launch_angle >= ${la0} AND launch_angle < ${la0 + nz * las}
${code ? `AND (CASE WHEN inning_topbot = 'Top' THEN away_team ELSE home_team END) = '${code}'` : ""} GROUP BY ALL`));
  if (!ctx.live()) return;
  const at = new Map(rows.map(r => [`${r.ix}|${r.iz}`, r])), min = code ? 3 : 10;
  const svg = heatSvg({ nx, nz, size: 14, format: rate3,
    cell: (ix, iz) => { const r = at.get(`${ix}|${iz}`); return r ? { value: r.n >= min ? r.xwoba : null, n: r.n, tip: `${ev0 + ix * evs}–${ev0 + (ix + 1) * evs} mph, ${la0 + iz * las}° to ${la0 + (iz + 1) * las}°: ${r.n} balls, xwOBA ${rate3(r.xwoba)}, barrels ${pct1(r.barrel)}%` } : null; },
    outline: (ix, iz) => (at.get(`${ix}|${iz}`)?.barrel ?? 0) >= 0.5,
    xTick: ix => (ev0 + ix * evs) % 10 === 0 ? String(ev0 + ix * evs) : null, zTick: iz => (la0 + iz * las) % 20 === 0 ? `${la0 + iz * las}°` : null,
    xTitle: "Exit velocity (mph)", zTitle: "Launch angle" });
  setBody(ctx, `<div class="pp-zone gt-wide">${svg}</div>` +
    notes(`Mean expected wOBA (Statcast’s <code>estimated_woba_using_speedangle</code>) of the ${ctx.season} batted balls in each 2 mph × 4° cell; grey cells have fewer than ${min}. ` +
      "Framed cells are the barrel zone: half or more of their balls carry Statcast’s barrel code (<code>launch_speed_angle</code> 6). Table: <code>silver.pitches</code>"));
}

async function calledZoneRows(season, grid, extra = "", key = "") {
  return cached(`called|${season}|${grid.feet}|${key}`, () => gtRows(`SELECT ${binSql(grid.xSql("p"), grid.x0, grid.xs)} AS ix, ${binSql(grid.zSql("p"), grid.z0, grid.zs)} AS iz,
  CAST(count(*) AS INTEGER) AS n, avg(CASE WHEN p.description = 'called_strike' THEN 1.0 ELSE 0.0 END) AS rate, avg(p.sz_top) AS top, avg(p.sz_bot) AS bottom
FROM silver.pitches AS p ${extra} WHERE p.game_year = ${season} AND p.${TAKE_SQL} AND p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL GROUP BY ALL`));
}

function zoneMap(grid, rows, other = null, min = 30) {
  const at = new Map(rows.map(r => [`${r.ix}|${r.iz}`, r])), base = other ? new Map(other.map(r => [`${r.ix}|${r.iz}`, r])) : null;
  const n = rows.reduce((s, r) => s + r.n, 0), mean = k => rows.reduce((s, r) => s + r[k] * r.n, 0) / (n || 1);
  return heatSvg({ nx: grid.nx, nz: grid.nz, scale: base ? "div" : "seq", format: v => `${(100 * v).toFixed(0)}%`, size: 24,
    cell: (ix, iz) => {
      const r = at.get(`${ix}|${iz}`), b = base?.get(`${ix}|${iz}`);
      if (!r) return null;
      const value = r.n < min || (base && (!b || b.n < min)) ? null : base ? r.rate - b.rate : r.rate;
      return { value, n: r.n, tip: `${r.n.toLocaleString()} takes, ${pct1(r.rate)}% called strikes${b ? `; ${pct1(b.rate)}% in the comparison` : ""}` };
    },
    xTick: ix => grid.xTick(ix), zTick: iz => grid.zTick(iz), xTitle: "Across (ft), catcher’s view", zTitle: grid.zTitle, box: grid.box(mean("top"), mean("bottom")) });
}

async function drawCalledZones(ctx) {
  const seasons = gtData.seasons, a = Number(gtOption("zones.a", seasons.includes(2025) ? 2025 : seasons.at(-2))), b = Number(gtOption("zones.b", seasons.at(-1)));
  const height = gtOption("zones.height", "feet"), grid = zoneGrid(height);
  setControls(ctx, gtField("zones.a", "Season", seasons.map(s => [String(s), String(s)]), String(a)) + gtField("zones.b", "Against", seasons.map(s => [String(s), String(s)]), String(b)) +
    gtField("zones.height", "Height", HEIGHT_OPTIONS, "feet"));
  setBody(ctx, `<div class="status" role="status">Counting the called pitches of ${a} and ${b}…</div>`);
  const [ra, rb] = [await calledZoneRows(a, grid), await calledZoneRows(b, grid)];
  if (!ctx.live()) return;
  setBody(ctx, `<div class="gt-three"><div class="pp-zone"><h4>${a}</h4>${zoneMap(grid, ra)}</div><div class="pp-zone"><h4>${b}</h4>${zoneMap(grid, rb)}</div>` +
    `<div class="pp-zone"><h4>${b} minus ${a}</h4>${zoneMap(grid, rb, ra)}</div></div>` +
    notes("Share of taken pitches (called strikes, balls, blocked balls) called strikes in each 3-inch column, from the catcher’s view; a cell needs 30 takes. The box is the plate and the season’s average zone.",
      height === "feet" ? "Height in feet at the <b>front</b> of the plate in every season: 2026 pitches are moved there from Statcast’s middle-of-plate values along their own flight, so both maps are one plane."
        : "Height as a share of each batter’s zone as the season itself defines it: stored locations against the stored zone. In 2026 that is the automated (ABS) zone measured at the middle of the plate, a rule change as well as a new measurement (README §9 gap 19).",
      "Table: <code>silver.pitches</code>"));
}

async function drawUmpires(ctx) {
  const list = await cached(`umpires|${ctx.season}`, () => gtRows(`SELECT u.umpire_id, any_value(u.umpire_name) AS name, CAST(count(*) AS INTEGER) AS games,
  sum(u.taken_pitches) AS takes, sum(u.called_strikes) AS strikes, sum(u.expected_strikes) AS expected, avg(g.home_score + g.away_score) AS runs,
  arg_max(u.umpire_score, u.start_time) AS last_score
FROM gold.umpire_game AS u JOIN silver.games AS g ON g.game_pk = u.game_pk WHERE u.season = ${ctx.season} AND u.counted AND u.umpire_id IS NOT NULL GROUP BY ALL ORDER BY games DESC`));
  if (!ctx.live()) return;
  if (!list.length) { setBody(ctx, `<div class="status">No plate umpires held for ${ctx.season} (Retrosheet may not have published the season).</div>`); return; }
  const chosen = list.find(u => u.umpire_id === gtOption("umpires.id", list[0].umpire_id)) || list[0], height = gtOption("umpires.height", "zone"), grid = zoneGrid(height);
  setControls(ctx, gtField("umpires.id", "Umpire", list.map(u => [u.umpire_id, `${u.name} (${u.games})`]), list[0].umpire_id) + gtField("umpires.height", "Height", HEIGHT_OPTIONS, "zone"));
  const leagueRuns = list.reduce((s, u) => s + u.runs * u.games, 0) / list.reduce((s, u) => s + u.games, 0);
  const table = dataTable([["Umpire"], ["Games", true], ["Takes", true], ["Strikes over expected / 100 takes", true], ["Runs / game", true], ["Score entering last game", true]],
    list.map(u => [u.umpire_id === chosen.umpire_id ? `<b>${esc(u.name)}</b>` : esc(u.name), u.games, Math.round(u.takes).toLocaleString(), plusMinus(100 * (u.strikes - u.expected) / u.takes, 2), fixed(u.runs, 2), fixed(u.last_score, 2)]));
  setBody(ctx, `<div class="status" role="status">Counting ${esc(chosen.name)}’s called pitches…</div>`);
  const join = `JOIN gold.umpire_game AS u ON u.game_pk = p.game_pk AND u.umpire_id = '${chosen.umpire_id.replaceAll("'", "''")}' AND u.counted`;
  const [mine, league] = [await calledZoneRows(ctx.season, grid, join, chosen.umpire_id), await calledZoneRows(ctx.season, grid)];
  if (!ctx.live()) return;
  setBody(ctx, `<div class="pp-two"><div class="pp-zone"><h4>${esc(chosen.name)}: called-strike rate</h4>${zoneMap(grid, mine, null, 20)}</div>` +
    `<div class="pp-zone"><h4>Against the league’s ${ctx.season}</h4>${zoneMap(grid, mine, league, 20)}</div></div>` + table +
    notes(`Plate umpires of ${ctx.season} (<code>gold.umpire_game</code>, from Retrosheet), counted games only. Strikes over expected are each game’s own called strikes against the project’s expected strikes for those takes; runs per game are both teams’ (the league’s: ${fixed(leagueRuns, 2)}).`,
      "The score is the project’s rating <b>entering</b> the umpire’s last game of the season. Maps: share of takes called strikes in 3-inch columns (20 takes a cell); red where this umpire calls more strikes than the league."));
}

async function drawParks(ctx) {
  const season = ctx.season, games = gtData.games.filter(g => g.season === season && g.venue_id);
  const [extra, venues] = await Promise.all([
    cached(`parks|${season}`, () => gtRows(`SELECT CAST(g.game_pk AS INTEGER) AS game_pk, w.temperature_f, w.is_dome, b.homeBattingHR + b.awayBattingHR AS hr, k.park_hr_factor_lhb, k.park_hr_factor_rhb, k.park_carry_r60
FROM silver.games AS g LEFT JOIN gold.game_weather AS w ON w.game_pk = g.game_pk LEFT JOIN silver.game_boxscore AS b ON b.game_pk = g.game_pk LEFT JOIN gold.park_ball AS k ON k.game_pk = g.game_pk
WHERE g.season = ${season}`)),
    cached(`venues|${season}`, () => gtRows(`SELECT CAST(venue_id AS INTEGER) AS venue_id, any_value(venue_elevation_ft) AS elevation, any_value(left_line_ft) AS lf, any_value(center_ft) AS cf, any_value(right_line_ft) AS rf,
  any_value(roof_type) AS roof FROM bronze.mlb_schedule_info WHERE season = ${season} GROUP BY 1`))]);
  if (!ctx.live()) return;
  const of = new Map(extra.map(r => [r.game_pk, r])), venueOf = new Map(venues.map(v => [v.venue_id, v]));
  const parks = [...groupBy(games, g => g.venue_id)].map(([id, list]) => {
    const home = list[0].home_id, mean = (rows, f) => { const v = rows.map(f).filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
    const homeTeamAway = games.filter(g => g.away_id === home);
    const runsHome = mean(list.filter(g => g.home_id === home), g => g.home_score + g.away_score), runsAway = mean(homeTeamAway, g => g.home_score + g.away_score);
    const last = list.at(-1), lastExtra = of.get(last.game_pk) || {};
    return { id, name: list[0].venue, home, games: list.length, runs: mean(list, g => g.home_score + g.away_score), hr: mean(list, g => of.get(g.game_pk)?.hr),
      temp: mean(list.filter(g => !of.get(g.game_pk)?.is_dome), g => of.get(g.game_pk)?.temperature_f), factor: isNum(runsHome) && isNum(runsAway) && runsAway ? runsHome / runsAway : null,
      lhb: lastExtra.park_hr_factor_lhb, rhb: lastExtra.park_hr_factor_rhb, v: venueOf.get(id) || {}, list };
  }).sort((a, b) => b.games - a.games);
  const chosen = parks.find(p => String(p.id) === String(gtOption("parks.id", parks[0]?.id))) || parks[0];
  setControls(ctx, gtField("parks.id", "Ballpark", parks.map(p => [String(p.id), `${p.name} (${p.games})`]), String(parks[0]?.id)));
  const table = dataTable([["Ballpark"], ["Home team"], ["Games", true], ["Runs / game", true], ["HR / game", true], ["Run factor (one season)", true], ["HR factor LHB / RHB entering last game", true], ["Mean °F (open air)", true], ["Elevation ft", true], ["Lines / centre ft", true], ["Roof"]],
    parks.map(p => [p.id === chosen.id ? `<b>${esc(p.name)}</b>` : esc(p.name), esc(teamCode(p.home, season)), p.games, fixed(p.runs, 2), fixed(p.hr, 2), fixed(p.factor, 2),
      `${fixed(p.lhb, 2)} / ${fixed(p.rhb, 2)}`, fixed(p.temp, 0), fixed(p.v.elevation, 0), `${p.v.lf ?? "—"} · ${p.v.cf ?? "—"} · ${p.v.rf ?? "—"}`, esc(p.v.roof || "—")]));
  const recent = chosen ? chosen.list.slice().reverse().slice(0, 20).map(g => [gameButton(g, g.date), esc(gameLabel(g)), g.home_score + g.away_score, fixed(of.get(g.game_pk)?.temperature_f, 0)]) : [];
  setBody(ctx, table + (chosen ? `<h4>Latest games at ${esc(chosen.name)}</h4>${dataTable([["Date"], ["Score"], ["Runs", true], ["°F", true]], recent)}` : "") +
    notes("Run factor: runs per game (both teams) in the home team’s home games over its road games, one season and not regressed, so small samples swing. HR factors are the project’s rolling park values (<code>gold.park_ball</code>) <b>entering</b> the park’s last game of the season.",
      "Tables: <code>silver.games</code>, <code>silver.game_boxscore</code>, <code>gold.game_weather</code>, <code>bronze.mlb_schedule_info</code>"));
}

// ---- pitch filter builder: conditions → a live count and summary of the season's pitches (one season at a time)
const FILTER_FIELDS = [
  ["type", "Pitch type", "all"], ["balls", "Balls", "any"], ["strikes", "Strikes", "any"], ["stand", "Batter", "any"], ["throws", "Pitcher", "any"],
  ["across", "Across the plate", "any"], ["height", "Height in the zone", "any"], ["zone", "Zone", "any"], ["result", "Result", "any"],
];
function filterWhere(o) {
  const away = "(CASE WHEN stand = 'R' THEN plate_x ELSE -plate_x END)", share = "((plate_z - sz_bot) / nullif(sz_top - sz_bot, 0))", third = 17 / 72;
  const parts = [];
  if (o.type !== "all") parts.push(`pitch_type = '${o.type.replaceAll("'", "''")}'`);
  if (o.balls !== "any") parts.push(`balls = ${Number(o.balls)}`);
  if (o.strikes !== "any") parts.push(`strikes = ${Number(o.strikes)}`);
  if (o.stand !== "any") parts.push(`stand = '${o.stand === "L" ? "L" : "R"}'`);
  if (o.throws !== "any") parts.push(`p_throws = '${o.throws === "L" ? "L" : "R"}'`);
  if (o.across === "inside") parts.push(`${away} < -${third}`);
  if (o.across === "middle") parts.push(`abs(${away}) <= ${third}`);
  if (o.across === "away") parts.push(`${away} > ${third}`);
  if (o.height === "low") parts.push(`${share} < 1.0 / 3`);
  if (o.height === "middle") parts.push(`${share} BETWEEN 1.0 / 3 AND 2.0 / 3`);
  if (o.height === "high") parts.push(`${share} > 2.0 / 3`);
  if (o.zone === "in") parts.push("zone BETWEEN 1 AND 9");
  if (o.zone === "out") parts.push("zone >= 11");
  const results = { swing: SWINGS, whiff: WHIFFS, called: new Set(["called_strike"]), ball: new Set(["ball", "blocked_ball"]), play: new Set(["hit_into_play"]) };
  if (results[o.result]) parts.push(`description IN (${sqlSet(results[o.result])})`);
  const lo = Number(o.min), hi = Number(o.max);
  if (o.min !== "" && Number.isFinite(lo)) parts.push(`release_speed >= ${lo}`);
  if (o.max !== "" && Number.isFinite(hi)) parts.push(`release_speed <= ${hi}`);
  return parts;
}

async function drawPitchFilter(ctx) {
  const types = await leaguePitchTypes(ctx.season);
  if (!ctx.live()) return;
  const typeNames = [...new Set(types.map(t => t.pitch_type))].sort();
  const choices = {
    type: [["all", "Any"], ...typeNames.map(t => [t, t])], balls: [["any", "Any"], ["0", "0"], ["1", "1"], ["2", "2"], ["3", "3"]], strikes: [["any", "Any"], ["0", "0"], ["1", "1"], ["2", "2"]],
    stand: [["any", "Either"], ["L", "Left"], ["R", "Right"]], throws: [["any", "Either"], ["L", "Left"], ["R", "Right"]],
    across: [["any", "Anywhere"], ["inside", "Inside third"], ["middle", "Middle third"], ["away", "Away third"]],
    height: [["any", "Anywhere"], ["low", "Low third (or below)"], ["middle", "Middle third"], ["high", "High third (or above)"]],
    zone: [["any", "Anywhere"], ["in", "In the zone (1–9)"], ["out", "Outside it (11–14)"]],
    result: [["any", "Any"], ["swing", "Swing"], ["whiff", "Whiff"], ["called", "Called strike"], ["ball", "Ball"], ["play", "Ball in play"]],
  };
  const o = Object.fromEntries(FILTER_FIELDS.map(([k, , d]) => [k, gtOption(`filter.${k}`, d)]));
  o.min = gtOption("filter.min", ""); o.max = gtOption("filter.max", "");
  setControls(ctx, FILTER_FIELDS.map(([k, label, d]) => gtField(`filter.${k}`, label, choices[k], d)).join("") +
    `<label class="field">Min mph<input type="number" data-option="filter.min" value="${esc(o.min)}" min="40" max="110" step="0.5"></label>` +
    `<label class="field">Max mph<input type="number" data-option="filter.max" value="${esc(o.max)}" min="40" max="110" step="0.5"></label>`);
  const where = [`game_year = ${ctx.season}`, `description NOT IN (${sqlSet(NOT_PITCHES)})`, ...filterWhere(o)];
  const sql = `SELECT count(*) AS pitches,
  count(*) FILTER (WHERE description IN (${sqlSet(SWINGS)})) AS swings,
  count(*) FILTER (WHERE description IN (${sqlSet(WHIFFS)})) AS whiffs,
  count(*) FILTER (WHERE description = 'called_strike') AS called,
  sum(CASE WHEN woba_denom > 0 THEN coalesce(estimated_woba_using_speedangle, woba_value) END) / nullif(sum(CAST(woba_denom AS DOUBLE)), 0) AS xwoba,
  avg(release_speed) AS mph
FROM silver.pitches
WHERE ${where.join("\n  AND ")}`;
  setBody(ctx, `<div class="status" role="status">Counting…</div>`);
  const started = performance.now(), [r] = await gtRows(sql);
  const [all] = await cached(`season-pitches|${ctx.season}`, () => gtRows(`SELECT CAST(count(*) AS INTEGER) AS n FROM silver.pitches WHERE game_year = ${ctx.season} AND description NOT IN (${sqlSet(NOT_PITCHES)})`));
  if (!ctx.live()) return;
  const facts = [["Pitches", `${r.pitches.toLocaleString()} (${pctText(r.pitches / all.n)} of ${ctx.season}’s)`], ["Swing %", pct1(ratio(r.swings, r.pitches))], ["Whiff % per swing", pct1(ratio(r.whiffs, r.swings))],
    ["Called-strike + whiff %", pct1(ratio(r.called + r.whiffs, r.pitches))], ["xwOBA on plate appearances ending there", rate3(r.xwoba)], ["Mean speed", `${fixed(r.mph, 1)} mph`]];
  setBody(ctx, `<dl class="gt-facts">${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>` +
    `<details class="gt-more"><summary>The query (${Math.round(performance.now() - started)} ms)</summary><pre class="gt-sql">${esc(sql)}</pre></details>` +
    notes("Every condition narrows the season’s pitches; the counts update when a choice changes (typed speeds when you leave the box or press Enter). Inside and away follow the batter’s side; thirds of the plate are 17/3 inches.",
      "Height and zone use the stored locations against each batter’s zone, the season’s own definition (2026: the ABS zone). Swings and whiffs as Savant counts them."));
}

const GT_DRAW = {
  page: drawGamePage, wp: drawWinProbability, replay: drawReplay, weather: drawGameWeather, pregame: drawPregame, series: drawSeries,
  scoreboard: drawScoreboard, standings: drawStandings,
  team: drawTeamPage, compare: drawTeamComparison, travel: drawTravel, bullpen: drawBullpen, lineups: ctx => drawLineupGrid(ctx, "lineups"), positions: ctx => drawLineupGrid(ctx, "positions"),
  h2h: drawHeadToHead, platoon: drawPlatoonResults, runs: drawRunDistributions, luck: drawLuck,
  elo: drawEloHistory, re: drawRunExpectancy, swings: drawSwings, evla: drawExitVelocity, zones: drawCalledZones, umpires: drawUmpires, parks: drawParks, filter: drawPitchFilter,
};
