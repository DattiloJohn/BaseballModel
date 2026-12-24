/* The panels under the card: career, similar players, form, game log, pitches, movement, spray chart, zones, counts and more. */
// ================================================================ the panels
// ---- career grid: statistic × season, each cell in the card's colours
function drawCareerGrid(ctx) {
  const c = cardColumns, chosen = extrasShown(), seasons = playerSeasons(ctx.id);
  const base = cards.get(ctx.season).get(ctx.id), positions = base.map((i, p) => p).filter(p => shownStat(c, base[p], chosen));
  const rows = positions.map(p => {
    const stat = c.stat[base[p]], neutral = c.direction[base[p]] === "neutral";
    const cells = seasons.map(s => {
      const i = cards.get(s).get(ctx.id)[p];
      if (c.stat[i] !== stat) return `<td class="num">—</td>`;
      const { pct, qualified } = poolRank(i), value = c.display[i] ?? "—";
      if (pct === null) return `<td class="num muted" title="${esc(`${stat} · ${s}: ${value}, no percentile`)}">${esc(value)}</td>`;
      const tip = `${stat} · ${s}: ${value} · ${ordinal(pct)} percentile${qualified ? "" : " (not qualified)"}`;
      return `<td class="cell${qualified ? "" : " faded"}" style="--cell:${percentileColor(pct, neutral)}" title="${esc(tip)}">` +
        `${qualified ? `<b>${pct}</b>` : ""}<small>${esc(value)}</small></td>`;
    });
    return `<tr><th scope="row">${esc(stat)}</th>${cells.join("")}</tr>`;
  });
  const head = `<tr><th>Statistic</th>${seasons.map(s => `<th class="num">${s}</th>`).join("")}</tr>`;
  setBody(ctx, `<div class="table-wrap"><table class="data pp-grid"><thead>${head}</thead><tbody>${rows.join("")}</tbody></table></div>` +
    notes(`Percentile (large) and value (small) for every season ${esc(ctx.name)} has a ${ctx.kind.noun} card, in the card’s colours. A pale cell without a percentile is a season without enough playing time to qualify.`,
      `The statistics are the card’s rows now shown, ranked in the pool chosen above (${esc(poolLabel())}). Table: <code>${ctx.kind.table}</code>`));
}

// ---- similar players: nearest player-seasons on the card's default percentiles
function drawSimilar(ctx) {
  const c = cardColumns, base = cards.get(ctx.season).get(ctx.id);
  const used = base.map((i, p) => p).filter(p => c.shown_by_default[base[p]] === "true");
  const vector = rows => used.map(p => { const i = rows[p]; return c.qualified[i] === "true" && c.percentile[i] !== null ? c.percentile[i] - 50 : null; });
  const qualifies = rows => rows.some(i => c.stat[i] === ctx.kind.poolStat && c.qualified[i] === "true");
  const mine = vector(base), have = mine.filter(v => v !== null).length;
  const scope = ppOption("similar.scope", "all");
  setControls(ctx, optionField("similar.scope", "Look in", [["all", "Every season"], ["season", `${ctx.season} only`]], "all"));
  if (have < 6) { setBody(ctx, `<div class="status">${esc(ctx.name)} qualifies on too few of the card’s statistics in ${ctx.season} to compare.</div>`); return; }
  const scored = [];
  for (const [season, players] of cards) {
    if (scope === "season" && season !== ctx.season) continue;
    for (const [id, rows] of players) {
      if (id === ctx.id || !qualifies(rows)) continue;
      const other = vector(rows);
      let dot = 0, a = 0, b = 0, shared = 0;
      mine.forEach((v, k) => { if (v !== null && other[k] !== null) { dot += v * other[k]; a += v * v; b += other[k] * other[k]; shared++; } });
      if (shared < 0.8 * have || !a || !b) continue;
      scored.push({ season, id, rows, other, score: dot / Math.sqrt(a * b) });
    }
  }
  scored.sort((x, y) => y.score - x.score);
  const rows = scored.slice(0, 15).map(s => {
    const gaps = used.map((p, k) => ({ stat: c.stat[base[p]], gap: mine[k] !== null && s.other[k] !== null ? s.other[k] - mine[k] : null }))
      .filter(g => g.gap !== null).sort((x, y) => Math.abs(y.gap) - Math.abs(x.gap)).slice(0, 3);
    const name = c.player_name[s.rows[0]];
    return [`<button type="button" class="pp-open" data-open="${s.season}|${s.id}">${esc(name)}</button>`, s.season, (100 * s.score).toFixed(0),
      gaps.map(g => `${esc(g.stat)} ${plusMinus(g.gap, 0)}`).join(" · ")];
  });
  setBody(ctx, dataTable([["Player"], ["Season", true], ["Similarity", true], ["Largest differences (their percentile minus this one’s)"]], rows) +
    notes(`Similarity: cosine of the two seasons’ percentiles (centred on 50) over the card’s default statistics both qualified on; 100 is the same shape. Only qualified ${ctx.kind.noun}s are compared, never ${esc(ctx.name)}’s own seasons.`,
      "It uses the card’s own percentiles (the qualified pool) whatever pool is chosen above. Click a name to open that card."));
}

// ---- form: rolling values entering each game, against the league
const HITTER_FORM = [["xwoba", "xwOBA", 3, false], ["k_pct", "K %", 1, true], ["bb_pct", "BB %", 1, true], ["barrel_pct", "Barrel %", 1, true],
  ["hardhit_pct", "Hard-hit %", 1, true], ["exit_velocity", "Exit velocity (mph)", 1, false]];
const PITCHER_FORM = [["xwoba_allowed", "xwOBA allowed", 3, false, ["r10", "std"]], ["fip", "FIP", 2, false, ["r10", "std"]], ["k_pct", "K %", 1, true, ["r10", "std"]],
  ["bb_pct", "BB %", 1, true, ["r10", "std"]], ["csw_pct", "CSW %", 1, true, ["r10", "std"]], ["whip", "WHIP", 2, false, ["r10", "std"]]];
/** The last-10-starts rates gold.pitcher_game_stats sums but does not store, made here with its definitions: the starter's box score
    (innings, strikeouts, walks, hits; batters faced = 3 × innings + hits + walks) and Statcast's called and swinging strikes, over the
    10 starts before each start (the start itself left out), games finished on a later day left out of the sums. The season-to-date
    columns of the same query equal the table's own `*_std` columns, which is how this is checked. */
const PITCHER_ROLLED = new Set(["k_pct", "bb_pct", "csw_pct", "whip"]);
function pitcherRollingSql(id, season) {
  const csw = ["called_strike", "swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt", "bunt_foul_tip"].map(d => `'${d}'`).join(", ");
  const rates = window => `round(sum(k) FILTER (WHERE counted) OVER ${window} / NULLIF(sum(ip) FILTER (WHERE counted) OVER ${window} * 3 + sum(h) FILTER (WHERE counted) OVER ${window} + sum(bb) FILTER (WHERE counted) OVER ${window}, 0), 4) AS k_pct_${window},
  round(sum(bb) FILTER (WHERE counted) OVER ${window} / NULLIF(sum(ip) FILTER (WHERE counted) OVER ${window} * 3 + sum(h) FILTER (WHERE counted) OVER ${window} + sum(bb) FILTER (WHERE counted) OVER ${window}, 0), 4) AS bb_pct_${window},
  round(sum(csw) FILTER (WHERE counted) OVER ${window} / NULLIF(sum(pitches) FILTER (WHERE counted) OVER ${window}, 0), 4) AS csw_pct_${window},
  round((sum(bb) FILTER (WHERE counted) OVER ${window} + sum(h) FILTER (WHERE counted) OVER ${window}) / NULLIF(sum(ip) FILTER (WHERE counted) OVER ${window}, 0), 3) AS whip_${window}`;
  return `WITH sp AS (
  SELECT game_pk, homeSP_IP AS ip, homeSP_K AS k, homeSP_BB AS bb, homeSP_H AS h FROM silver.game_boxscore WHERE homeSP_ID = ${id}
  UNION ALL SELECT game_pk, awaySP_IP, awaySP_K, awaySP_BB, awaySP_H FROM silver.game_boxscore WHERE awaySP_ID = ${id}),
sc AS (SELECT game_pk, count(*) FILTER (WHERE description IN (${csw})) AS csw, count(*) AS pitches FROM silver.pitches WHERE pitcher = ${id} AND game_year = ${season} GROUP BY game_pk),
starts AS (SELECT sp.*, sc.csw, sc.pitches, g.game_date AS game_start, sp.game_pk NOT IN (SELECT game_pk FROM silver.finished_later) AS counted
  FROM sp JOIN silver.games AS g USING (game_pk) LEFT JOIN sc USING (game_pk) WHERE g.season = ${season})
SELECT CAST(game_pk AS INTEGER) AS game_pk, ${rates("r10")}, ${rates("std")}
FROM starts WINDOW r10 AS (ORDER BY game_start, game_pk ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING),
  std AS (ORDER BY game_start, game_pk ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)`;
}
const WINDOW_NAMES = { r15: "Last 15 games", r30: "Last 30 games", r10: "Last 10 starts", std: "Season to date" };

async function drawForm(ctx) {
  const hitters = ctx.role === "hitters", list = hitters ? HITTER_FORM : PITCHER_FORM;
  const metric = list.find(m => m[0] === ppOption(`form.${ctx.role}`, list[0][0])) || list[0];
  const [name, label, digits, percent] = metric, windows = hitters ? ["r15", "r30", "std"] : metric[4];
  setControls(ctx, optionField(`form.${ctx.role}`, "Statistic", list.map(m => [m[0], m[1]]), list[0][0]));
  const table = hitters ? "gold.batter_game_stats" : "gold.pitcher_game_stats", idColumn = "mlbam_id";
  setBody(ctx, `<div class="status" role="status">Reading <code>${table}</code>${hitters ? " (65 MB the first time)" : ""}…</div>`);
  const rolled = !hitters && PITCHER_ROLLED.has(name);   // the last-10-starts window is made here (pitcherRollingSql)
  const select = windows.filter(w => !(rolled && w === "r10")).map(w => `s.${name}_${w} AS ${w}`).join(", ");
  const [games, league, made] = await Promise.all([
    cached(`form|${ctx.role}|${ctx.id}|${ctx.season}|${name}`, () => snapshotRows(`SELECT CAST(s.game_pk AS INTEGER) AS game_pk, strftime(s.game_date, '%Y-%m-%d') AS date, ${select}
FROM ${table} AS s LEFT JOIN silver.games AS g ON g.game_pk = s.game_pk
WHERE s.season = ${ctx.season} AND s.${idColumn} = ${ctx.id} ORDER BY g.game_date, s.game_pk`)),
    cached(`form-league|${ctx.role}|${ctx.season}|${name}`, () => snapshotRows(`SELECT avg(${name}_std) AS std FROM ${table} WHERE season = ${ctx.season}`)),
    rolled ? cached(`form-r10|${ctx.id}|${ctx.season}`, () => snapshotRows(pitcherRollingSql(ctx.id, ctx.season))) : null,
  ]);
  if (made) { const byGame = new Map(made.map(r => [r.game_pk, r])); for (const g of games) g.r10 = byGame.get(g.game_pk)?.[`${name}_r10`] ?? null; }
  if (!games.length) {
    setBody(ctx, `<div class="status">${hitters ? "No games" : "No starts"} held for ${esc(ctx.name)} in ${ctx.season}${hitters ? "" : ": this table covers starting pitchers only"}.</div>`);
    return;
  }
  const scale = v => isNum(v) ? (percent ? 100 * v : v) : null, colors = windows.length === 1 ? [token("--single")] : [token("--s1"), token("--s2"), token("--s3")];
  const datasets = windows.map((w, k) => ({ label: WINDOW_NAMES[w], data: games.map(g => scale(g[w])), borderColor: colors[k], backgroundColor: colors[k],
    borderWidth: 2, pointRadius: 0, pointHitRadius: 6, spanGaps: false, tension: 0 }));
  const leagueLine = scale(league[0]?.std);
  if (isNum(leagueLine)) datasets.push({ label: "League (mean season to date)", data: games.map(() => leagueLine), borderColor: token("--muted"), borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0 });
  const unit = percent ? "%" : "";
  if (!setBody(ctx, panelHolder(false, `${label} through ${ctx.season}`) +
    notes(`${hitters ? "Rolling windows of the last 15 and 30 games" : "A rolling window of the last 10 starts"} against the season to date. Each point is the value <b>entering</b> that ${hitters ? "game" : "start"} (it leaves the game itself out, as the model’s inputs do), so a hot game shows up one game later.` +
      (rolled ? " The last-10-starts line is made in the page from the box score and Statcast with the table’s own definitions (its season-to-date values equal the table’s)." : ""),
      `League line: the mean of the season-to-date column over every ${hitters ? "hitter’s games" : "starter’s starts"} this season. Table: <code>${table}</code>`))) return;
  panelChart({ type: "line", data: { labels: games.map(g => g.date), datasets },
    options: chartOptions(axis("Game date", { ticks: { color: token("--ink-2"), maxTicksLimit: 10 } }), axis(`${label}`),
      { tooltip: { callbacks: { label: item => `${item.dataset.label}: ${isNum(item.parsed.y) ? item.parsed.y.toFixed(digits) : "—"}${unit}` } } }) });
}

// ---- game log from the pitches (and the box score's innings and earned runs for starts)
async function drawLog(ctx) {
  const rows = await needPitches(ctx, "game log");
  if (!rows) return;
  const hitters = ctx.role === "hitters";
  let starts = new Map();
  if (!hitters && TABLES.has("silver.game_boxscore")) {
    const box = await cached(`box|${ctx.id}`, () => gtRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk,
  CASE WHEN homeSP_ID = ${ctx.id} THEN homeSP_IP ELSE awaySP_IP END AS ip, CAST(CASE WHEN homeSP_ID = ${ctx.id} THEN homeSP_ER ELSE awaySP_ER END AS INTEGER) AS er
FROM silver.game_boxscore WHERE homeSP_ID = ${ctx.id} OR awaySP_ID = ${ctx.id}`));
    starts = new Map(box.map(r => [r.game_pk, r]));
  }
  const games = [...groupBy(rows, r => r.game_pk)].map(([pk, pitches]) => ({ pk, pitches, t: tally(pitches), first: pitches[0] }));
  const line = (t, first, pk) => {
    const start = starts.get(pk);
    return hitters
      ? [first ? first.date : "Season", first ? esc(opponent(ctx, first)) : "", t.pa, t.ab, t.h, t.d, t.tr, t.hr, t.bb, t.so, t.hbp, rate3(t.xwobaRate), fixed(t.ev), t.pitches]
      : [first ? first.date : "Season", first ? esc(opponent(ctx, first)) : "", first ? (start ? "Start" : "Relief") : "", start ? innings(start.ip) : first ? "—" : "",
        start ? start.er : first ? "—" : "", t.pa, t.pitches, t.so, t.bb, t.h, t.hr, rate3(t.xwobaRate), pct1(t.cswRate), t.whiffs];
  };
  const head = hitters
    ? [["Date"], ["Opponent"], ["PA", true], ["AB", true], ["H", true], ["2B", true], ["3B", true], ["HR", true], ["BB", true], ["SO", true], ["HBP", true], ["xwOBA", true], ["Avg EV", true], ["Pitches", true]]
    : [["Date"], ["Opponent"], ["Role"], ["IP", true], ["ER", true], ["BF", true], ["Pitches", true], ["SO", true], ["BB", true], ["H", true], ["HR", true], ["xwOBA", true], ["CSW %", true], ["Whiffs", true]];
  setBody(ctx, dataTable(head, games.map(g => line(g.t, g.first, g.pk)), line(tally(rows), null, null)) +
    notes(`One row per game from <code>silver.pitches</code> (regular season), in first-pitch order. xwOBA counts batted balls at their expected value and walks, hit batters and strikeouts at their actual one.`,
      hitters ? "Hits, walks and strikeouts are the plate appearance’s final event, as Statcast logs it." : "IP (5.2 is 5⅔ innings) and ER are the box score’s, for starts only (<code>silver.game_boxscore</code> holds starters’ lines); a relief outing shows —. BF counts plate appearances."));
}

// ---- arsenal: each pitch type against the league's same-hand mean
async function drawArsenal(ctx) {
  const rows = await needPitches(ctx, "arsenal");
  if (!rows) return;
  setBody(ctx, `<div class="status" role="status">Reading the league’s ${ctx.season} pitch types for the comparison…</div>`);
  const [league] = await Promise.all([leaguePitchTypes(ctx.season), stores.pitchers.usage ? null : loadUsage()]);
  const hand = groupBy(rows, r => r.p_throws), throws = [...hand].sort((a, b) => b[1].length - a[1].length)[0][0];
  const lg = new Map(league.filter(r => r.p_throws === throws).map(r => [r.pitch_type, r]));
  const usage = stores.pitchers.usage, pairs = usage?.index.get(`${ctx.season}|${ctx.id}`) || [];
  const runValues = new Map(pairs.map(([l, r]) => [usage.columns.pitch_type[l], [usage.columns.run_value_display[l], usage.columns.run_value_display[r]]]));
  const total = rows.filter(r => !NOT_PITCHES.has(r.description) && r.pitch_type).length;
  const types = [...groupBy(rows.filter(r => r.pitch_type && !NOT_PITCHES.has(r.description)), r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length);
  const mean = (list, key) => { const v = list.map(r => r[key]).filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  const vs = (value, base, d) => `${fixed(value, d)}${isNum(value) && isNum(base) ? `<small>${plusMinus(value - base, d)}</small>` : ""}`;
  const vsRate = (value, base) => `${pct1(value)}${isNum(value) && isNum(base) ? `<small>${plusMinus(100 * (value - base))}</small>` : ""}`;
  const table = types.map(([type, list]) => {
    const t = tally(list), l = lg.get(type) || {}, rv = runValues.get(type) || ["—", "—"];
    return [`${pitchChip(type)}${esc(list[0].pitch_name || type)}`, list.length.toLocaleString(), pct1(list.length / total), vs(mean(list, "velo"), l.velo, 1),
      vs(mean(list, "spin"), l.spin, 0), vs(mean(list, "hb"), l.hb, 1), vs(mean(list, "vb"), l.vb, 1), vs(mean(list, "extension"), l.extension, 1),
      vsRate(t.zoneRate, l.zone_rate), vsRate(t.whiffRate, l.whiff), vsRate(t.chaseRate, l.chase), rate3(t.xwobaRate), esc(rv[0]), esc(rv[1])];
  });
  setBody(ctx, dataTable([["Pitch"], ["Pitches", true], ["Usage %", true], ["Velo (mph)", true], ["Spin (rpm)", true], ["H-break (in)", true],
    ["V-break (in)", true], ["Extension (ft)", true], ["Zone %", true], ["Whiff %", true], ["Chase %", true], ["xwOBA", true], ["RV vs LHB", true], ["RV vs RHB", true]], table) +
    notes(`Small figures: the pitcher’s value minus the league mean for that pitch type from ${throws === "L" ? "left" : "right"}-handed pitchers in ${ctx.season}. Break is Statcast’s pfx in inches from the catcher’s view (horizontal: positive toward the first-base side; vertical: induced, without gravity).`,
      "Whiff % per swing, chase % per pitch outside the zone (zones 11–14), xwOBA on plate appearances that ended on the pitch.",
      `Run value: Savant’s runs saved on the pitch against each side, from <code>${ROLES.pitchers.usageTable}</code>; the rest from <code>silver.pitches</code>.`));
}

// ---- movement: the pitcher's pitches over a sample of the league's from the same hand
async function drawMovement(ctx) {
  const rows = await needPitches(ctx, "movement plot");
  if (!rows) return;
  const cloud = await leagueCloud(ctx.season);
  const throws = [...groupBy(rows, r => r.p_throws)].sort((a, b) => b[1].length - a[1].length)[0][0];
  const types = [...groupBy(rows.filter(r => r.pitch_type && isNum(r.hb) && isNum(r.vb)), r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length);
  const datasets = [{ label: `League sample, ${throws}HP`, data: cloud.filter(r => r.p_throws === throws).map(r => ({ x: r.hb, y: r.vb })),
    backgroundColor: alpha(token("--muted"), 0.14), borderWidth: 0, pointRadius: 1.6, order: 9 }];
  for (const [type, list] of types) {
    datasets.push({ label: list[0].pitch_name || type, data: list.map(r => ({ x: r.hb, y: r.vb })), backgroundColor: alpha(PITCH_COLORS[type] || "#999999", 0.7),
      borderColor: token("--surface"), borderWidth: 0.5, pointRadius: 2.8 });
  }
  if (!setBody(ctx, panelHolder(true, `${ctx.name} pitch movement ${ctx.season}`) +
    notes("Statcast’s pfx in inches, catcher’s view: horizontal positive toward the first-base side, vertical induced (gravity taken out).",
      `Grey: a fixed random sample of 8,000 ${ctx.season} pitches, ${throws === "L" ? "left" : "right"}-handed throwers only. Table: <code>silver.pitches</code>`))) return;
  panelChart({ type: "scatter", data: { datasets }, options: chartOptions(axis("Horizontal break (in)", { min: -25, max: 25 }), axis("Induced vertical break (in)", { min: -25, max: 25 }),
    { tooltip: { callbacks: { label: item => `${item.dataset.label}: ${item.parsed.x.toFixed(1)}, ${item.parsed.y.toFixed(1)} in` } } }) });
}

// ---- release point and arm angle
async function drawRelease(ctx) {
  const rows = await needPitches(ctx, "release points");
  if (!rows) return;
  const types = [...groupBy(rows.filter(r => r.pitch_type && isNum(r.rel_x) && isNum(r.rel_z)), r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length);
  const mean = (list, key) => { const v = list.map(r => r[key]).filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  const datasets = types.map(([type, list]) => ({ label: list[0].pitch_name || type, data: list.map(r => ({ x: r.rel_x, y: r.rel_z })),
    backgroundColor: alpha(PITCH_COLORS[type] || "#999999", 0.6), borderWidth: 0, pointRadius: 2.4 }));
  const table = dataTable([["Pitch"], ["Release side (ft)", true], ["Release height (ft)", true], ["Extension (ft)", true], ["Arm angle (°)", true]],
    types.map(([type, list]) => [`${pitchChip(type)}${esc(list[0].pitch_name || type)}`, fixed(mean(list, "rel_x"), 2), fixed(mean(list, "rel_z"), 2), fixed(mean(list, "extension"), 2), fixed(mean(list, "arm_angle"))]));
  if (!setBody(ctx, `<div class="pp-two"><div>${panelHolder(true, `${ctx.name} release points ${ctx.season}`)}</div><div>${table}</div></div>` +
    notes("Release point in feet from the catcher’s view (side: positive toward first base, negative toward third). Arm angle is Statcast’s, held from 2021; earlier seasons show —. Table: <code>silver.pitches</code>"))) return;
  panelChart({ type: "scatter", data: { datasets }, options: chartOptions(axis("Release side (ft)", { min: -4.5, max: 4.5 }), axis("Release height (ft)", { min: 0, max: 8 })) });
}

// ---- spray chart of batted balls
const OUTCOMES = [["single", "Single", "--s1"], ["double", "Double", "--s3"], ["triple", "Triple", "--s4"], ["home_run", "Home run", "--s8"], ["out", "Out/Error", "--muted"]];
const COUNT_FILTERS = [["all", "Every count"], ["first", "First pitch (0-0)"], ["ahead", "Hitter ahead"], ["even", "Even"], ["behind", "Hitter behind"], ["two", "Two strikes"]];
function countMatches(filter, r) {
  return filter === "all" || (filter === "first" && r.balls === 0 && r.strikes === 0) || (filter === "ahead" && r.balls > r.strikes)
    || (filter === "even" && r.balls === r.strikes) || (filter === "behind" && r.balls < r.strikes) || (filter === "two" && r.strikes === 2);
}

/** Where the five listed distances are placed: degrees from dead center, left field negative (MLB gives no angles). */
const FENCE_ANGLES = [-45, -22.5, 0, 22.5, 45];
const feetAt = (feet, degrees) => ({ x: feet * Math.sin(degrees * Math.PI / 180), y: feet * Math.cos(degrees * Math.PI / 180) });
const fencePoints = park => park.feet.map((feet, i) => (feet ? { ...feetAt(feet, FENCE_ANGLES[i]), feet } : null)).filter(Boolean);

/** Home, first, second and third base, 90 ft apart, in the chart's feet. */
const BASES_XY = [{ x: 0, y: 0 }, feetAt(90, 45), { x: 0, y: 90 * Math.SQRT2 }, feetAt(90, -45)];
/** Chart.js plugin: each fence distance written just outside its point. */
const fenceLabels = park => ({ id: "fenceLabels", afterDatasetsDraw({ ctx: c, scales: { x, y } }) {
  c.save(); c.fillStyle = token("--ink-2"); c.font = `11px ${token("--mono") || "monospace"}`; c.textAlign = "center"; c.textBaseline = "middle";
  for (const p of fencePoints(park)) c.fillText(`${p.feet} ft`, x.getPixelForValue(p.x * 1.07), y.getPixelForValue(p.y * 1.07));
  c.restore();
} });

/** The ballpark a hitter batted in most as the home team that season, with its fence distances
 *  (null when none is recorded, as in 2020). */
async function homePark(ctx) {
  const [row] = await cached(`home-park|${ctx.id}|${ctx.season}`, () => gtRows(`SELECT max(s.venue_name) AS name, max(s.left_line_ft) AS a, max(s.left_center_ft) AS b,
  max(s.center_ft) AS c, max(s.right_center_ft) AS d, max(s.right_line_ft) AS e
FROM (SELECT DISTINCT game_pk FROM silver.pitches WHERE game_year = ${ctx.season} AND batter = ${ctx.id} AND inning_topbot = 'Bot') AS p
JOIN bronze.mlb_schedule_info AS s ON s.game_pk = p.game_pk GROUP BY s.venue_id ORDER BY count(*) DESC, s.venue_id LIMIT 1`));
  if (!row) return null;
  const park = { name: row.name, feet: [row.a, row.b, row.c, row.d, row.e].map(v => (v == null ? null : Number(v))) };
  return fencePoints(park).length ? park : null;
}

function parkNote(park, season) {
  if (!park) return "No park is recorded for this hitter’s home games in this season, so no fence is drawn.";
  const distances = fencePoints(park).map(p => p.feet).join(", ");
  return `Fence: <b>${esc(park.name)}</b>, ${season} (where they batted in most of their home games), ${distances} ft from the left-field line to the right-field line. MLB lists distances only, so the angles between the two lines are assumed, the corners are joined straight and wall heights are not shown: a ball past the line is not necessarily a home run.`;
}

async function drawSpray(ctx) {
  const rows = await needPitches(ctx, "spray chart");
  if (!rows) return;
  const park = await homePark(ctx);
  const balls = rows.filter(r => r.description === "hit_into_play" && isNum(r.hc_x) && isNum(r.hc_y));
  const types = [...groupBy(balls, r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length);
  const type = ppOption("spray.type", "all"), count = ppOption("spray.count", "all"), hand = ppOption("spray.hand", "all");
  setControls(ctx, optionField("spray.type", "Pitch type", [["all", "Every pitch"], ...types.map(([t, l]) => [t, l[0].pitch_name || t])], "all") +
    optionField("spray.count", "Count", COUNT_FILTERS, "all") + optionField("spray.hand", "Pitcher", [["all", "Either hand"], ["L", "Left-handed"], ["R", "Right-handed"]], "all") +
    optionField("spray.view", "View", [["chart", "Chart"], ["field", "Field (canvas)"]], "chart"));
  const shown = balls.filter(r => (type === "all" || r.pitch_type === type) && countMatches(count, r) && (hand === "all" || r.p_throws === hand));
  // Statcast's hit coordinates: home plate at (125.42, 198.27), about 2.5 feet a unit
  const point = r => ({ x: (r.hc_x - 125.42) * 2.5, y: (198.27 - r.hc_y) * 2.5 });
  const datasets = OUTCOMES.map(([key, label, color]) => ({ label: `${label} (${shown.filter(r => (BASES[r.events] ? r.events : "out") === key).length})`,
    data: shown.filter(r => (BASES[r.events] ? r.events : "out") === key).map(point), backgroundColor: alpha(token(color), key === "out" ? 0.45 : 0.8), borderWidth: 0, pointRadius: 3 }));
  const line = data => ({ label: "", data, type: "line", borderColor: token("--rule"), borderWidth: 1.5, pointRadius: 0 });
  if (park) datasets.push({ ...line([{ x: 0, y: 0 }, ...fencePoints(park), { x: 0, y: 0 }]), borderColor: token("--ink-2") });
  else datasets.push(...[-45, 45].map(a => line([{ x: 0, y: 0 }, feetAt(325, a)])));
  datasets.push({ ...line([...BASES_XY, BASES_XY[0]]), borderColor: token("--ink-2"), borderWidth: 1, pointStyle: "rectRot", pointRadius: [5, 5, 5, 5, 0],
    pointHoverRadius: [5, 5, 5, 5, 0], pointHitRadius: 0, pointBackgroundColor: token("--ink") });
  const t = tally(shown);
  if (ppOption("spray.view", "chart") === "field") {   // canvas features: the same balls on a drawn field
    const legend = OUTCOMES.map(([key, label, color]) => `<span><i style="background:${token(color)}"></i>${label} ${shown.filter(r => (BASES[r.events] ? r.events : "out") === key).length}</span>`).join("");
    if (!setBody(ctx, `<div class="cv-legend">${legend}</div><div class="cv-host" id="cv-spray-host"><canvas></canvas></div><div class="cv-tip" id="cv-spray-tip" role="status">Hover a ball for its detail.</div>` +
      notes(`${shown.length} balls in play · AVG on them ${rate3(ratio(t.h, shown.length))} · xwOBA ${rate3(t.xwobaRate)}. Plotted from Statcast’s hit coordinates (about 2.5 ft a unit), so distances are approximate.`,
        parkNote(park, ctx.season), `${park ? "" : "The dotted arcs are reference distances from home plate (250, 300, 350, 400 ft), not park walls. "}The count is the one the ball was hit in. Table: <code>silver.pitches</code>`))) return;
    drawSprayField(ctx, shown, point, park);
    return;
  }
  if (!setBody(ctx, panelHolder(true, `${ctx.name} spray chart ${ctx.season}`) +
    notes(`${shown.length} balls in play · AVG on them ${rate3(ratio(t.h, shown.length))} · xwOBA ${rate3(t.xwobaRate)}. Plotted from Statcast’s hit coordinates (about 2.5 ft a unit), so distances are approximate.`,
      parkNote(park, ctx.season),
      "The count is the one the ball was hit in. Table: <code>silver.pitches</code>"))) return;
  panelChart({ type: "scatter", data: { datasets }, options: chartOptions(axis("Feet from home plate, toward right field", { min: -300, max: 300 }),
    axis("Feet toward centre field", { min: -20, max: 480 })), plugins: park ? [fenceLabels(park)] : [] });
}

// ---- zone heatmaps over plate_x and plate_z, catcher's view
const ZONE_METRICS = [["share", "Share of pitches"], ["swing", "Swing %"], ["whiff", "Whiff % (per swing)"], ["called", "Called strike % (per take)"], ["xwoba", "xwOBA (plate appearances ending there)"]];
const ZONE_GRID = { x0: -5 / 3, z0: 0.5, step: 1 / 3, nx: 10, nz: 12, min: 6 };

function zoneCells(rows, metric) {
  const cells = Array.from({ length: ZONE_GRID.nx * ZONE_GRID.nz }, () => []);
  for (const r of rows) {
    if (!isNum(r.plate_x) || !isNum(r.plate_z) || NOT_PITCHES.has(r.description)) continue;
    const ix = Math.floor((r.plate_x - ZONE_GRID.x0) / ZONE_GRID.step), iz = Math.floor((r.plate_z - ZONE_GRID.z0) / ZONE_GRID.step);
    if (ix >= 0 && ix < ZONE_GRID.nx && iz >= 0 && iz < ZONE_GRID.nz) cells[iz * ZONE_GRID.nx + ix].push(r);
  }
  const total = cells.reduce((s, c) => s + c.length, 0);
  return cells.map(list => {
    const t = tally(list);
    const [value, base] = { share: [ratio(list.length, total), list.length], swing: [t.swingRate, t.pitches], whiff: [t.whiffRate, t.swings],
      called: [t.calledRate, t.takes], xwoba: [t.xwobaRate, t.wobaDen] }[metric];
    return { value: metric === "share" || base >= (metric === "xwoba" ? 3 : ZONE_GRID.min) ? value : null, base, n: list.length };
  });
}

function zoneSvg(cells, rows, metric) {
  const size = 30, pad = 34, width = ZONE_GRID.nx * size + pad + 8, height = ZONE_GRID.nz * size + 30;
  const values = cells.map(c => c.value).filter(isNum), lo = Math.min(...values), hi = Math.max(...values);
  const label = v => metric === "xwoba" ? rate3(v) : `${pct1(v)}%`;
  const rects = cells.map((c, k) => {
    const ix = k % ZONE_GRID.nx, iz = Math.floor(k / ZONE_GRID.nx), x = pad + ix * size, y = (ZONE_GRID.nz - 1 - iz) * size + 6;
    const share = isNum(c.value) && hi > lo ? (c.value - lo) / (hi - lo) : 0;
    const fill = isNum(c.value) ? `color-mix(in srgb, var(--pc-high) ${Math.round(8 + 82 * share)}%, var(--surface))` : "var(--wash)";
    const x0 = ZONE_GRID.x0 + ix * ZONE_GRID.step, z0 = ZONE_GRID.z0 + iz * ZONE_GRID.step;
    return `<rect x="${x}" y="${y}" width="${size - 2}" height="${size - 2}" rx="2" fill="${fill}"><title>${x0.toFixed(2)} to ${(x0 + ZONE_GRID.step).toFixed(2)} ft across, ${z0.toFixed(2)} to ${(z0 + ZONE_GRID.step).toFixed(2)} ft up: ${c.n} pitches${isNum(c.value) ? `, ${label(c.value)}` : ", too few to rate"}</title></rect>`;
  }).join("");
  const mean = key => { const v = rows.map(r => r[key]).filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  const top = mean("sz_top") ?? 3.4, bottom = mean("sz_bot") ?? 1.6;
  const px = x => pad + (x - ZONE_GRID.x0) / ZONE_GRID.step * size - 1, pz = z => (ZONE_GRID.nz - (z - ZONE_GRID.z0) / ZONE_GRID.step) * size + 6 - 1;
  const plate = `<rect class="plate" x="${px(-17 / 24)}" y="${pz(top)}" width="${px(17 / 24) - px(-17 / 24)}" height="${pz(bottom) - pz(top)}"/>`;
  const ticks = [1, 2, 3, 4].map(z => `<text x="${pad - 6}" y="${pz(z) + 4}" text-anchor="end">${z} ft</text>`).join("");
  const scale = values.length ? `<text x="${pad}" y="${height - 4}">${label(lo)}</text><text x="${pad + ZONE_GRID.nx * size - 2}" y="${height - 4}" text-anchor="end">${label(hi)}</text>` +
    `<text x="${pad + ZONE_GRID.nx * size / 2}" y="${height - 4}" text-anchor="middle">redder = higher</text>` : "";
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Zone heatmap">${rects}${plate}${ticks}${scale}</svg>`;
}

async function drawZones(ctx) {
  const rows = await needPitches(ctx, "zone heatmaps");
  if (!rows) return;
  const types = [...groupBy(rows.filter(r => r.pitch_type), r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length);
  const metric = ppOption("zones.metric", "swing"), type = ppOption("zones.type", "all"), hand = ppOption("zones.hand", "all");
  const sideColumn = ctx.role === "hitters" ? "p_throws" : "stand", who = ctx.role === "hitters" ? "Pitcher" : "Batter";
  setControls(ctx, optionField("zones.metric", "Show", ZONE_METRICS, "swing") +
    optionField("zones.type", "Pitch type", [["all", "Every pitch"], ...types.map(([t, l]) => [t, l[0].pitch_name || t])], "all") +
    optionField("zones.hand", who, [["all", "Either side"], ["L", "Left"], ["R", "Right"]], "all"));
  const shown = rows.filter(r => (type === "all" || r.pitch_type === type) && (hand === "all" || r[sideColumn] === hand));
  const cells = zoneCells(shown, ZONE_METRICS.some(([m]) => m === metric) ? metric : "swing");
  setBody(ctx, `<div class="pp-two"><div class="pp-zone">${zoneSvg(cells, shown, metric)}</div><div>` +
    notes(`${shown.length.toLocaleString()} pitches, from the catcher’s view, in squares of 4 inches. The box is the plate’s width and the average top and bottom of ${ctx.role === "hitters" ? "the hitter’s own" : "the batters’"} strike zone (sz_top, sz_bot).`,
      `A rate needs ${ZONE_GRID.min} pitches in the square (3 plate appearances for xwOBA); grey squares have fewer. Hover a square for its counts.`,
      "Swings and whiffs as Savant counts them. Table: <code>silver.pitches</code>") + `</div></div>`);
}

// ---- bat tracking against the league
const SWING_METRICS = [["bat_speed", "Bat speed (mph)", 1], ["swing_length", "Swing length (ft)", 2], ["attack_angle", "Attack angle (°)", 1],
  ["attack_direction", "Attack direction (°)", 1], ["swing_path_tilt", "Swing path tilt (°)", 1]];

async function drawBat(ctx) {
  const rows = await needPitches(ctx, "bat tracking");
  if (!rows) return;
  const swings = rows.filter(r => isNum(r.bat_speed));
  if (!swings.length) { setBody(ctx, `<div class="status">No tracked swings for ${esc(ctx.name)} in ${ctx.season}: bat tracking starts in 2023 (partly) and is complete from 2024.</div>`); return; }
  setBody(ctx, `<div class="status" role="status">Reading the league’s ${ctx.season} swings…</div>`);
  const league = await leagueSwings(ctx.season);
  const mean = key => { const v = swings.map(r => r[key]).filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  const table = dataTable([["Measure"], ["Player mean", true], ["League mean", true], ["Difference", true]],
    SWING_METRICS.map(([key, label, d]) => [label, fixed(mean(key), d), fixed(league.means[key], d), plusMinus(mean(key) - league.means[key], d) || "—"]));
  const bins = new Map(), lgTotal = league.speeds.reduce((s, r) => s + r.n, 0);
  for (const r of swings) { const b = Math.floor(r.bat_speed); bins.set(b, (bins.get(b) || 0) + 1); }
  const speeds = league.speeds.map(r => r.mph).filter(m => m >= 40 && m <= 95);
  if (!setBody(ctx, `<div class="pp-two"><div>${table}</div><div>${panelHolder(false, "Bat speed distribution")}</div></div>` +
    notes(`Means over all ${swings.length.toLocaleString()} of the hitter’s tracked swings (and the league’s ${league.means.n.toLocaleString()}), not Savant’s “competitive swings”, which drop the slowest; these means therefore run lower than Savant’s.`,
      "Attack direction and swing path tilt are as Statcast records them (2025 onward in full). Table: <code>silver.pitches</code>"))) return;
  panelChart({ type: "bar", data: { labels: speeds, datasets: [
    { label: "Player’s swings", data: speeds.map(m => 100 * (bins.get(m) || 0) / swings.length), backgroundColor: alpha(token("--single"), 0.75), borderRadius: 2 },
    { label: "League", type: "line", data: speeds.map(m => 100 * (league.speeds.find(r => r.mph === m)?.n || 0) / lgTotal), borderColor: token("--muted"), borderWidth: 2, pointRadius: 0 },
  ] }, options: chartOptions(axis("Bat speed (mph, 1-mph bins)", { ticks: { color: token("--ink-2"), maxTicksLimit: 12 } }), axis("Share of swings (%)")) });
}

// ---- counts: a 4 × 3 grid of balls and strikes
async function drawCounts(ctx) {
  const rows = await needPitches(ctx, "count profile");
  if (!rows) return;
  const pitcher = ctx.role === "pitchers";
  const options = [...(pitcher ? [["mix", "Pitch mix"]] : []), ["pitches", "Pitches"], ["swing", "Swing %"], ["whiff", "Whiff % (per swing)"], ["chase", "Chase %"], ["zone", "Zone %"]];
  const metric = options.some(([m]) => m === ppOption(`counts.${ctx.role}`)) ? ppOption(`counts.${ctx.role}`) : options[0][0];
  setControls(ctx, optionField(`counts.${ctx.role}`, "Show", options, options[0][0]));
  const byCount = groupBy(rows.filter(r => !NOT_PITCHES.has(r.description) && r.balls <= 3 && r.strikes <= 2), r => `${r.balls}-${r.strikes}`);
  const total = [...byCount.values()].reduce((s, l) => s + l.length, 0);
  const values = new Map([...byCount].map(([k, list]) => {
    const t = tally(list);
    return [k, { list, t, value: { pitches: list.length / total, swing: t.swingRate, whiff: t.whiffRate, chase: t.chaseRate, zone: t.zoneRate, mix: null }[metric] }];
  }));
  const rated = [...values.values()].map(v => v.value).filter(isNum), hi = Math.max(...rated, 0), lo = Math.min(...rated, hi);
  const cell = (balls, strikes) => {
    const v = values.get(`${balls}-${strikes}`);
    if (!v) return `<td>—</td>`;
    if (metric === "mix") {
      const types = [...groupBy(v.list.filter(r => r.pitch_type), r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length);
      const tip = types.map(([t, l]) => `${l[0].pitch_name || t} ${pct1(l.length / v.list.length)}%`).join(", ");
      return `<td title="${esc(tip)}"><b>${esc(types[0]?.[1][0].pitch_name || "—")}</b> ${pct1(types[0] ? types[0][1].length / v.list.length : null)}%` +
        `<div class="pp-mix">${types.map(([t, l]) => `<i style="width:${100 * l.length / v.list.length}%;background:${PITCH_COLORS[t] || "#999999"}"></i>`).join("")}</div><small>${v.list.length} pitches</small></td>`;
    }
    const heat = isNum(v.value) && hi > lo ? Math.round(8 + 60 * (v.value - lo) / (hi - lo)) : 0;
    return `<td class="cell" style="--heat:${heat}%"><b>${pct1(v.value)}%</b><small>${v.list.length} pitches</small></td>`;
  };
  const body = [0, 1, 2, 3].map(b => `<tr><th scope="row">${b} ball${b === 1 ? "" : "s"}</th>${[0, 1, 2].map(s => cell(b, s)).join("")}</tr>`).join("");
  setBody(ctx, `<div class="table-wrap"><table class="data pp-counts"><thead><tr><th></th><th>0 strikes</th><th>1 strike</th><th>2 strikes</th></tr></thead><tbody>${body}</tbody></table></div>` +
    notes(metric === "mix" ? "Each count’s most-used pitch and its share; the bar is the whole mix in the pitch colours (hover for the shares)." : "Redder cells are higher. Each pitch counts in the count it was thrown in.",
      "Chase % per pitch outside the zone, zone % per pitch with a zone. Table: <code>silver.pitches</code>"));
}

// ---- times through the order (pitchers)
async function drawOrder(ctx) {
  const rows = await needPitches(ctx, "times through the order");
  if (!rows) return;
  const main = [...groupBy(rows.filter(r => r.pitch_type && isNum(r.velo)), r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length)[0];
  const groups = groupBy(rows, r => isNum(r.tto) ? Math.min(r.tto, 4) : null);
  const mean = (list, key) => { const v = list.map(r => r[key]).filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  const table = [1, 2, 3, 4].filter(k => groups.has(k)).map(k => {
    const list = groups.get(k), t = tally(list);
    return [k === 4 ? "4th or later" : ordinal(k), t.pa, pct1(t.kRate), pct1(t.bbRate), rate3(t.avg), rate3(t.woba), rate3(t.xwobaRate), pct1(t.whiffRate),
      fixed(mean(list.filter(r => main && r.pitch_type === main[0]), "velo"))];
  });
  setBody(ctx, dataTable([["Time through"], ["PA", true], ["K %", true], ["BB %", true], ["AVG", true], ["wOBA", true], ["xwOBA", true], ["Whiff %", true],
    [`${esc(main?.[1][0].pitch_name || "Main pitch")} velo`, true]], table) +
    notes("Statcast’s n_thruorder_pitcher: how many times this pitcher has faced the batting order in the game when the plate appearance happened (relief outings count from 1).",
      `Velocity is the mean of the pitcher’s most-thrown pitch. Table: <code>silver.pitches</code>`));
}

// ---- situational splits
async function drawSituations(ctx) {
  const rows = await needPitches(ctx, "situations");
  if (!rows) return;
  let dayNight = new Map();
  if (TABLES.has("bronze.mlb_schedule_info")) {
    const schedule = await cached(`daynight|${ctx.season}`, () => snapshotRows(`SELECT CAST(game_pk AS INTEGER) AS game_pk, day_night FROM bronze.mlb_schedule_info WHERE season = ${ctx.season}`));
    dayNight = new Map(schedule.map(r => [r.game_pk, r.day_night]));
  }
  const hitters = ctx.role === "hitters", side = hitters ? "p_throws" : "stand", sideWord = hitters ? "HP" : "HB";
  const month = r => { const m = Number(r.date.slice(5, 7)); return m <= 4 ? "March and April" : m >= 9 ? "September and October" : ["", "", "", "", "", "May", "June", "July", "August"][m]; };
  const groups = [
    ["All plate appearances", () => true],
    ["Bases empty", r => r.empty], ["Runners on", r => !r.empty], ["Runners in scoring position", r => r.risp],
    ["Innings 1–3", r => r.inning <= 3], ["Innings 4–6", r => r.inning >= 4 && r.inning <= 6], ["Innings 7 and later", r => r.inning >= 7],
    ["Home", r => isHome(ctx, r)], ["Away", r => !isHome(ctx, r)],
    ...(dayNight.size ? [["Day games", r => dayNight.get(r.game_pk) === "day"], ["Night games", r => dayNight.get(r.game_pk) === "night"]] : []),
    [`vs L${sideWord}`, r => r[side] === "L"], [`vs R${sideWord}`, r => r[side] === "R"],
    ...["March and April", "May", "June", "July", "August", "September and October"].map(m => [m, r => month(r) === m]),
  ];
  const table = groups.map(([label, test]) => {
    const t = tally(rows.filter(test));
    return t.pa ? [label, t.pa, rate3(t.avg), rate3(t.obp), rate3(t.slg), rate3(t.woba), rate3(t.xwobaRate), pct1(t.kRate), pct1(t.bbRate)] : null;
  }).filter(Boolean);
  setBody(ctx, dataTable([["Split"], ["PA", true], ["AVG", true], ["OBP", true], ["SLG", true], ["wOBA", true], ["xwOBA", true], ["K %", true], ["BB %", true]], table) +
    notes(`${hitters ? "The hitter’s results" : "Results against the pitcher"} in ${ctx.season}. Runners are those on base when the plate appearance ended.`,
      `Day or night is the MLB schedule’s label (<code>bronze.mlb_schedule_info</code>), not a clock time; months are calendar months. Table: <code>silver.pitches</code>`));
}

// ---- Stuff+ and Location+ by start, with the rolling grade entering each start
async function drawStuff(ctx) {
  const windowName = ppOption("stuff.window", "5");
  setControls(ctx, optionField("stuff.window", "Rolling line", [["3", "Last 3 starts"], ["5", "Last 5 starts"], ["10", "Last 10 starts"], ["season", "Season to date"]], "5"));
  setBody(ctx, `<div class="status" role="status">Reading <code>gold.pitcher_game_plus</code>…</div>`);
  const starts = await cached(`stuff|${ctx.id}|${ctx.season}|${windowName}`, () => snapshotRows(`SELECT strftime(p.game_date, '%Y-%m-%d') AS date,
  p.stuff_plus, p.location_plus, CAST(p.pitches AS INTEGER) AS pitches,
  r.rolling_stuff_plus_${windowName} AS stuff_roll, r.rolling_location_plus_${windowName} AS location_roll
FROM gold.pitcher_game_plus AS p
LEFT JOIN gold.pitcher_rolling_plus_metrics AS r ON r.pitcher_id = p.pitcher_id AND r.game_pk = p.game_pk
LEFT JOIN silver.games AS g ON g.game_pk = p.game_pk
WHERE p.pitcher_id = ${ctx.id} AND p.season = ${ctx.season} ORDER BY g.game_date, p.game_pk`));
  if (!starts.length) { setBody(ctx, `<div class="status">No starts held for ${esc(ctx.name)} in ${ctx.season}: Stuff+ by start covers starting pitchers only.</div>`); return; }
  const [s1, s2] = [token("--s1"), token("--s2")];
  const datasets = [
    { label: "Stuff+ in the start", data: starts.map(r => r.stuff_plus), backgroundColor: alpha(s1, 0.8), borderColor: s1, pointRadius: 4, showLine: false },
    { label: "Location+ in the start", data: starts.map(r => r.location_plus), backgroundColor: alpha(s2, 0.8), borderColor: s2, pointRadius: 4, pointStyle: "rect", showLine: false },
    { label: "Stuff+ entering (rolling)", data: starts.map(r => r.stuff_roll), borderColor: s1, borderWidth: 2, pointRadius: 0 },
    { label: "Location+ entering (rolling)", data: starts.map(r => r.location_roll), borderColor: s2, borderWidth: 2, pointRadius: 0 },
    { label: "League average (100)", data: starts.map(() => 100), borderColor: token("--muted"), borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0 },
  ];
  if (!setBody(ctx, panelHolder(false, `${ctx.name} Stuff+ and Location+ by start`) +
    notes("Points: the start’s own grade. Lines: the rolling grade <b>entering</b> each start (it leaves that start out, as the model’s inputs do). 100 is the season’s average pitch, 10 points one standard deviation; the graders are frozen on seasons up to 2021.",
      "Tables: <code>gold.pitcher_game_plus</code>, <code>gold.pitcher_rolling_plus_metrics</code>"))) return;
  panelChart({ type: "line", data: { labels: starts.map(r => r.date), datasets }, options: chartOptions(axis("Start", { ticks: { color: token("--ink-2"), maxTicksLimit: 12 } }), axis("Grade (100 = average)")) });
}

// ---- Swing Decision+ trend (hitters)
async function drawDecisions(ctx) {
  const windowName = ppOption("decisions.window", "25");
  setControls(ctx, optionField("decisions.window", "Window", [["10", "Last 10 games"], ["25", "Last 25 games"], ["45", "Last 45 games"], ["season", "Season to date"]], "25"));
  setBody(ctx, `<div class="status" role="status">Reading <code>gold.swing_decision_rolling</code>…</div>`);
  const games = await cached(`decisions|${ctx.id}|${ctx.season}|${windowName}`, () => snapshotRows(`SELECT strftime(s.game_date, '%Y-%m-%d') AS date,
  s.rolling_decision_quality_plus_${windowName} AS quality, s.rolling_chase_decision_plus_${windowName} AS chase,
  s.rolling_two_strike_decision_plus_${windowName} AS two_strike, s.rolling_take_quality_plus_${windowName} AS take
FROM gold.swing_decision_rolling AS s LEFT JOIN silver.games AS g ON g.game_pk = s.game_pk
WHERE s.batter_id = ${ctx.id} AND s.season = ${ctx.season} ORDER BY g.game_date, s.game_pk`));
  if (!games.length) { setBody(ctx, `<div class="status">No games held for ${esc(ctx.name)} in ${ctx.season}.</div>`); return; }
  const lines = [["quality", "Decision quality+", "--s1"], ["chase", "Chase decisions+", "--s2"], ["two_strike", "Two-strike decisions+", "--s3"], ["take", "Take quality+", "--s7"]];
  const datasets = lines.map(([key, label, color]) => ({ label, data: games.map(g => g[key]), borderColor: token(color), backgroundColor: token(color), borderWidth: 2, pointRadius: 0, pointHitRadius: 6 }));
  datasets.push({ label: "Average (100)", data: games.map(() => 100), borderColor: token("--muted"), borderDash: [5, 4], borderWidth: 1.5, pointRadius: 0 });
  if (!setBody(ctx, panelHolder(false, `${ctx.name} Swing Decision+`) +
    notes("Each point is the rolling value <b>entering</b> that game (the game itself left out). 100 is average; the grader is frozen on seasons up to 2021.",
      "Table: <code>gold.swing_decision_rolling</code>"))) return;
  panelChart({ type: "line", data: { labels: games.map(g => g.date), datasets }, options: chartOptions(axis("Game date", { ticks: { color: token("--ink-2"), maxTicksLimit: 10 } }), axis("Grade (100 = average)")) });
}

// ---- defence: this project's outs above expected, and framing for catchers
async function drawDefence(ctx) {
  setBody(ctx, `<div class="status" role="status">Reading <code>gold.fielder_defense_game</code> and <code>gold.catcher_framing_game</code>…</div>`);
  const [fielding, framing, curve] = await Promise.all([
    cached(`fielding|${ctx.id}`, () => snapshotRows(`SELECT CAST(season AS INTEGER) AS season, CAST(fielding_pos AS INTEGER) AS pos,
  CAST(count(DISTINCT game_pk) AS INTEGER) AS games, CAST(sum(chances) AS DOUBLE) AS chances, CAST(sum(outs_above_expected) AS DOUBLE) AS oae
FROM gold.fielder_defense_game WHERE fielder_id = ${ctx.id} AND counted GROUP BY ALL ORDER BY 1, 2`)),
    TABLES.has("gold.catcher_framing_game") ? cached(`framing|${ctx.id}`, () => snapshotRows(`SELECT CAST(season AS INTEGER) AS season, CAST(count(*) AS INTEGER) AS games,
  CAST(sum(taken_pitches) AS INTEGER) AS taken, CAST(sum(called_strikes) AS DOUBLE) AS called, CAST(sum(expected_strikes) AS DOUBLE) AS expected, CAST(sum(adjusted_residual) AS DOUBLE) AS extra
FROM gold.catcher_framing_game WHERE catcher_id = ${ctx.id} AND counted GROUP BY ALL ORDER BY 1`)) : [],
    cached(`fielding-curve|${ctx.id}|${ctx.season}`, () => snapshotRows(`SELECT strftime(local_date, '%Y-%m-%d') AS date, CAST(sum(outs_above_expected) AS DOUBLE) AS oae
FROM gold.fielder_defense_game WHERE fielder_id = ${ctx.id} AND season = ${ctx.season} AND counted GROUP BY local_date ORDER BY min(start_time)`)),
  ]);
  if (!fielding.length && !framing.length) { setBody(ctx, `<div class="status">No fielding held for ${esc(ctx.name)} (positions 3–9, and catchers’ framing).</div>`); return; }
  const fieldTable = fielding.length ? `<div class="pc-section">Outs above expected</div>` + dataTable([["Season"], ["Position"], ["Games", true], ["Chances", true], ["Outs above expected", true], ["Per 100 chances", true]],
    fielding.map(r => [r.season, POSITIONS[r.pos] ?? "not recorded", r.games, fixed(r.chances), plusMinus(r.oae) || "0.0", plusMinus(100 * r.oae / r.chances)])) : "";
  const frameTable = framing.length ? `<div class="pc-section">Framing (catcher)</div>` + dataTable([["Season"], ["Games", true], ["Taken pitches", true], ["Called strikes", true], ["Expected", true], ["Extra strikes", true], ["Per 100 taken", true]],
    framing.map(r => [r.season, r.games, r.taken.toLocaleString(), fixed(r.called, 0), fixed(r.expected), plusMinus(r.extra), plusMinus(100 * r.extra / r.taken, 2)])) : "";
  let running = 0;
  const points = curve.map(r => { running += r.oae; return running; });
  const chart = curve.length ? panelHolder(false, "Outs above expected through the season") : "";
  if (!setBody(ctx, `<div class="pp-two"><div>${fieldTable}${frameTable}</div><div>${chart}</div></div>` +
    notes("This project’s own fielding model (each ball in play’s converted minus expected outs, shared among the fielders responsible), summed over the player’s games; it is not Savant’s OAA, which the card’s Range row shows. Games finished on a later day are left out.",
      "Framing: called strikes minus expected strikes on taken pitches, less the league’s drift; pitcher and umpire are not separated out. The chart adds up the player’s outs above expected game by game this season.",
      "Tables: <code>gold.fielder_defense_game</code>, <code>gold.catcher_framing_game</code>"))) return;
  if (curve.length) panelChart({ type: "line", data: { labels: curve.map(r => r.date), datasets: [{ label: `${ctx.season} outs above expected, running total`, data: points,
    borderColor: token("--single"), borderWidth: 2, pointRadius: 0, pointHitRadius: 6 }] }, options: chartOptions(axis("Game date", { ticks: { color: token("--ink-2"), maxTicksLimit: 10 } }), axis("Outs above expected")) });
}
