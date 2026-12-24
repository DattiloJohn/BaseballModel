/* What the panels under the card share: facts about each player, the pool percentiles rank against, the player's address,
   the row of panel buttons, and the pitches of one season. */
// ---------------------------------------------------------------- player page
// Everything about one player around the card: a header line over it (hand, age, position, teams, other
// sites' ids), the pool the percentiles rank against, an address naming the player, and panels under it.
// Each panel reads the snapshot through DuckDB when it is opened. The pitch-level panels share one query
// per player and season on silver.pitches, which reads only that season's row groups (about 45 MB).
const POSITIONS = { 1: "P", 2: "C", 3: "1B", 4: "2B", 5: "3B", 6: "SS", 7: "LF", 8: "CF", 9: "RF", 10: "DH" };
const POOLS = {
  hitters: [["card", "Qualified hitters"], ["everyone", "Every hitter"], ["position", "Same position"], ["team", "Same team"], ["hand", "Same batting side"]],
  pitchers: [["card", "Qualified pitchers"], ["everyone", "Every pitcher"], ["position", "Starters or relievers"], ["team", "Same team"], ["hand", "Same throwing hand"]],
};
const POOL_MIN = 5;   // fewer players than this in a pool: no percentile (a team has about 9 qualified hitters)
const PANELS = {
  hitters: [["grid", "Career grid"], ["similar", "Similar players"], ["form", "Rolling trend"], ["log", "Game log"], ["spray", "Spray chart"],
    ["zones", "Zones"], ["pitchmap", "Pitch map"], ["counts", "Counts"], ["situations", "Situations"], ["bat", "Bat tracking"], ["timing", "Swing timing"], ["decisions", "Swing Decision+"], ["defence", "Defence"], ["framing", "Framing map"]],
  pitchers: [["grid", "Career grid"], ["similar", "Similar players"], ["form", "Rolling trend"], ["log", "Game log"], ["arsenal", "Arsenal"],
    ["movement", "Movement"], ["release", "Release point"], ["flight", "Flight"], ["zones", "Zones"], ["pitchmap", "Pitch map"], ["counts", "Counts"], ["order", "Times through"],
    ["situations", "Situations"], ["stuff", "Stuff+ by start"], ["tunnels", "Tunnels"], ["sequencing", "Sequencing"], ["drift", "Pitch labels"],
    ["fatigue", "Velocity curve"], ["spin", "Spin axis"]],
};
// Savant's pitch outcome sets, as src.analysis.stat_stability counts them (SAVANT_SWING_DESCRIPTIONS and so on).
const SWINGS = new Set(["swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "hit_into_play", "hit_into_play_no_out",
  "hit_into_play_score", "missed_bunt", "bunt_foul_tip", "foul_bunt", "swinging_pitchout", "foul_pitchout"]);
const WHIFFS = new Set(["swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt", "bunt_foul_tip", "swinging_pitchout"]);
const TAKES = new Set(["called_strike", "ball", "blocked_ball"]);
const NOT_PITCHES = new Set(["automatic_ball", "automatic_strike"]);
const NOT_PA = new Set(["truncated_pa", "game_advisory"]);
const NOT_AB = new Set(["walk", "intent_walk", "hit_by_pitch", "sac_fly", "sac_bunt", "sac_fly_double_play", "sac_bunt_double_play", "catcher_interf"]);
const BASES = { single: 1, double: 2, triple: 3, home_run: 4 };
const sqlSet = set => [...set].map(v => `'${v}'`).join(", ");

let linked = null;          // the player an address names, until the card has shown them
let ppFacts = null, ppFactsError = null;
let ppToken = 0, ppShown = "", ppTab = null;
const ppCache = new Map();

// ---- facts per player and season: hand, teams, age, position, other sites' ids
// Per role, `${season}|${id}` -> { hand, teams (most pitches first), age, position }; plus ids by MLB id.
// Hand and team come from the pitches (a hitter's batting side, a pitcher's throwing hand; "S" when the
// other side has at least a tenth of them), the age is Savant's season age, the position a hitter's most
// started (silver.lineup_actual) or a pitcher's starts against relief outings (gold.pitcher_appearance).
function playerFacts() {
  return cached("facts", async () => {
    const pitches = await gtRows(`WITH p AS (
  SELECT game_year AS season, batter, pitcher, stand, p_throws, age_bat, age_pit,
    CASE WHEN inning_topbot = 'Top' THEN away_team ELSE home_team END AS bat_team,
    CASE WHEN inning_topbot = 'Top' THEN home_team ELSE away_team END AS field_team
  FROM silver.pitches)
SELECT 'hitters' AS role, CAST(season AS INTEGER) AS season, CAST(batter AS INTEGER) AS id, stand AS hand, bat_team AS team,
  CAST(max(age_bat) AS INTEGER) AS age, CAST(count(*) AS INTEGER) AS n FROM p GROUP BY ALL
UNION ALL
SELECT 'pitchers', CAST(season AS INTEGER), CAST(pitcher AS INTEGER), p_throws, field_team, CAST(max(age_pit) AS INTEGER), CAST(count(*) AS INTEGER)
FROM p GROUP BY ALL`);
    const starts = await gtRows(`SELECT 'hitters' AS role, CAST(season AS INTEGER) AS season, CAST(mlbam_id AS INTEGER) AS id,
  CAST(fielding_pos AS INTEGER) AS pos, CAST(count(*) AS INTEGER) AS n FROM silver.lineup_actual GROUP BY ALL
UNION ALL
SELECT 'pitchers', CAST(season AS INTEGER), CAST(pitcher_id AS INTEGER), CASE WHEN is_starter THEN 1 ELSE 0 END, CAST(count(*) AS INTEGER)
FROM gold.pitcher_appearance GROUP BY ALL`);
    const ids = TABLES.has("silver.player_xwalk")
      ? await snapshotRows("SELECT CAST(mlbam_id AS INTEGER) AS id, retro_id, fangraphs_id, bbref_id FROM silver.player_xwalk") : [];
    return buildFacts(pitches, starts, ids);
  });
}

function buildFacts(pitches, starts, ids) {
  const facts = { hitters: new Map(), pitchers: new Map(), ids: new Map(ids.map(r => [r.id, r])) };
  const entry = r => {
    const map = facts[r.role], key = `${r.season}|${r.id}`;
    if (!map.has(key)) map.set(key, { hands: {}, teams: {}, starts: {}, age: null });
    return map.get(key);
  };
  for (const r of pitches) {
    const f = entry(r);
    if (r.hand) f.hands[r.hand] = (f.hands[r.hand] || 0) + r.n;
    if (r.team) f.teams[r.team] = (f.teams[r.team] || 0) + r.n;
    if (r.age) f.age = Math.max(f.age ?? 0, r.age);
  }
  for (const r of starts) if (r.pos !== null) { const f = entry(r); f.starts[r.pos] = (f.starts[r.pos] || 0) + r.n; }
  for (const [role, map] of Object.entries(facts)) {
    if (role === "ids") continue;
    for (const f of map.values()) {
      const hands = Object.entries(f.hands).sort((a, b) => b[1] - a[1]), total = hands.reduce((s, [, n]) => s + n, 0);
      f.hand = !hands.length ? null : hands.length > 1 && hands[1][1] >= 0.1 * total ? "S" : hands[0][0];
      f.teams = Object.entries(f.teams).sort((a, b) => b[1] - a[1]).map(([t]) => t);
      const most = Object.entries(f.starts).sort((a, b) => b[1] - a[1])[0];
      f.position = role === "pitchers" ? (Object.keys(f.starts).length ? ((f.starts[1] || 0) >= (f.starts[0] || 0) ? "SP" : "RP") : null)
        : most ? POSITIONS[most[0]] ?? null : null;
    }
  }
  return facts;
}

let factsLoad = null;
/** Starts the facts load once; when it ends the card (header, pool, panel) is drawn again. */
function loadFacts() {
  factsLoad ||= playerFacts().then(f => { ppFacts = f; }, e => { ppFactsError = e.message; }).then(() => { if (cards) renderCard(); });
  return factsLoad;
}

const factsOf = (kind, season, id) => ppFacts?.[kind].get(`${season}|${id}`) ?? null;

// ---- the pool percentiles rank against (idea: rank against qualified, everyone, position, team or hand)
const poolChoice = () => POOLS[role].some(([v]) => v === cardChoice.pool[role]) ? cardChoice.pool[role] : "card";
const poolNeedsFacts = () => ["position", "team", "hand"].includes(poolChoice());
const poolLabel = () => POOLS[role].find(([v]) => v === poolChoice())[1].toLowerCase();

/** The player's group in the chosen pool ("" for every player), or null when it is not known. */
function poolGroup(season, id) {
  const pool = poolChoice();
  if (pool === "everyone") return "";
  const f = factsOf(role, season, id);
  if (!f) return null;
  return pool === "team" ? f.teams[0] ?? null : pool === "hand" ? f.hand : f.position;
}

const poolSorted = new Map();   // pool|season|position|group -> sorted values

/** Row `i`'s percentile in the chosen pool: { pct, qualified, source, note? }; the card's own for "card". */
function poolRank(i) {
  const c = cardColumns, pool = poolChoice();
  if (pool === "card" || c.percentile_source[i] === "none thrown") {
    return { pct: c.percentile[i], qualified: c.qualified[i] === "true", source: c.percentile_source[i] === "savant" ? "Savant's rank" : "ranked by this project" };
  }
  const value = c.value[i], season = c.season[i], id = c.player_id[i];
  if (value === null || value === undefined || !Number.isFinite(value)) return { pct: null, qualified: false, source: "" };
  const group = poolGroup(season, id);
  if (group === null) return { pct: null, qualified: false, source: "", note: { text: "no group", detail: `No ${poolLabel()} group is known for this player.` } };
  const players = cards.get(season), position = players.get(id).indexOf(i);
  const key = `${role}|${pool}|${season}|${position}|${group}`;
  if (!poolSorted.has(key)) {
    const values = [];
    for (const [other, rows] of players) {
      const j = rows[position];
      if (c.stat[j] !== c.stat[i] || c.value[j] === null || !Number.isFinite(c.value[j])) continue;
      if (pool !== "everyone" && (c.qualified[j] !== "true" || poolGroup(season, other) !== group)) continue;
      values.push(c.value[j]);
    }
    poolSorted.set(key, values.sort((a, b) => a - b));
  }
  const values = poolSorted.get(key), where = pool === "everyone" ? "" : ` (${group})`;
  if (values.length < POOL_MIN) {
    return { pct: null, qualified: false, source: "", note: { text: "pool too small", detail: `Only ${values.length} ${poolLabel()}${where} to rank against.` } };
  }
  return {
    pct: percentileAgainst(value, values, c.direction[i] === "lower"),
    qualified: pool === "everyone" || c.qualified[i] === "true",
    source: `ranked by this page against ${values.length} ${pool === "everyone" ? "players with a value" : `qualified players: ${poolLabel()}${where}`}`,
  };
}

function poolNote() {
  const pool = poolChoice(), { noun } = spec();
  const who = { everyone: `every ${noun} with a value, qualified or not`, position: role === "hitters" ? "qualified hitters at the same position (most starts)" : "qualified starters, or qualified relievers (more starts than relief outings makes a starter)",
    team: "qualified players on the same team (a traded player counts for the team with most of their season)", hand: role === "hitters" ? "qualified hitters on the same batting side (S: switch hitters)" : "qualified pitchers with the same throwing hand" }[pool];
  return `Whole-season percentiles ranked by this page against ${who}; split rows and your own statistics keep their own pools`;
}

// ---- the address: #player=…&role=…&season=…&panel=…
function cardAddress() {
  const params = new URLSearchParams({ player: chosenPlayer(), role, season: $("pc-season").value });
  if (PANELS[role].some(([k]) => k === cardChoice.tab)) params.set("panel", cardChoice.tab);
  return `#${params}`;
}

function readAddress() {
  const params = new URLSearchParams(location.hash.slice(1)), player = Number(params.get("player"));
  if (!Number.isInteger(player) || player <= 0) return null;
  const season = Number(params.get("season"));
  if (season) cardChoice.season = season;
  return { player, role: ROLES[params.get("role")] ? params.get("role") : null, panel: params.get("panel") };
}

/** An address typed or pasted into the bar while the page is open. */
function followAddress() {
  if (location.hash === cardAddress()) return;
  linked = readAddress();
  if (!linked) return;
  if (linked.panel) cardChoice.tab = linked.panel;
  const target = linked.role && TABLES.has(ROLES[linked.role].table) ? linked.role : role;
  $("pc-role").value = target;
  $("pc-season").value = cardChoice.season;
  showRole(target);
}

// ---- the header line over the card
function seasonRuns(seasons) {
  const runs = [];
  for (const s of seasons) {
    const last = runs.at(-1);
    if (last && s === last[1] + 1) last[1] = s; else runs.push([s, s]);
  }
  return runs.map(([a, b]) => a === b ? `${a}` : `${a}–${b}`).join(", ");
}

// "2016–2018 NYY, 2019 NYY/SD": seasons with the same teams run together.
function teamRuns(kind, id) {
  const seasons = [...new Set([...ppFacts[kind].keys()].filter(k => k.endsWith(`|${id}`)).map(k => Number(k.split("|")[0])))].sort((a, b) => a - b);
  const runs = [];
  for (const s of seasons) {
    const teams = factsOf(kind, s, id).teams.join("/"), last = runs.at(-1);
    if (last && last.teams === teams && s === last.to + 1) last.to = s; else runs.push({ from: s, to: s, teams });
  }
  return runs.map(r => `${r.from === r.to ? r.from : `${r.from}–${r.to}`} ${r.teams}`).join(", ");
}

const HANDS = { L: "L", R: "R", S: "Both" };

function renderPlayerHead() {
  const id = chosenPlayer(), season = Number($("pc-season").value), kind = spec();
  const parts = [`<span>MLB id <b>${id}</b></span>`, `<span>${kind.label} cards <b>${seasonRuns(playerSeasons(id))}</b></span>`];
  if (!ppFacts && !ppFactsError) {
    parts.push(`<span class="muted">Loading hand, age, position and teams…</span>`);
    loadFacts();
  } else if (ppFactsError) {
    parts.push(`<span class="muted">Hand, age and teams did not load: ${esc(ppFactsError)}</span>`);
  } else {
    const hitting = factsOf("hitters", season, id), pitching = factsOf("pitchers", season, id), own = role === "hitters" ? hitting : pitching;
    if (hitting?.hand) parts.push(`<span>Bats <b>${HANDS[hitting.hand]}</b></span>`);
    if (pitching?.hand) parts.push(`<span>Throws <b>${HANDS[pitching.hand]}</b></span>`);
    if (own?.age) parts.push(`<span>Age <b>${own.age}</b> <span class="muted">(${season}, Savant’s season age)</span></span>`);
    if (own?.position) parts.push(`<span>${role === "hitters" ? "Most starts at" : "Role"} <b>${own.position}</b></span>`);
    if (own) parts.push(`<span>Teams <b>${esc(teamRuns(role, id))}</b></span>`);
    const ids = ppFacts.ids.get(id);
    if (ids?.bbref_id) parts.push(`<span>Baseball-Reference <a href="https://www.baseball-reference.com/players/${esc(ids.bbref_id[0])}/${esc(ids.bbref_id)}.shtml" target="_blank" rel="noopener">${esc(ids.bbref_id)}</a></span>`);
    if (ids?.fangraphs_id) parts.push(`<span>FanGraphs <a href="https://www.fangraphs.com/statss.aspx?playerid=${esc(ids.fangraphs_id)}" target="_blank" rel="noopener">${esc(ids.fangraphs_id)}</a></span>`);
    if (ids?.retro_id) parts.push(`<span>Retrosheet <b>${esc(ids.retro_id)}</b></span>`);
  }
  $("pp-head").innerHTML = parts.join("");
}

// ---- panels under the card
function renderPlayerPage(force = false) {
  const panels = PANELS[role];
  ppTab = panels.some(([k]) => k === cardChoice.tab) ? cardChoice.tab : panels[0][0];
  $("pp").hidden = false;
  $("pp-tabs").innerHTML = panels.map(([k, t]) => `<button type="button" data-panel="${k}" aria-pressed="${k === ppTab}">${t}</button>`).join("");
  const key = [role, chosenPlayer(), $("pc-season").value, ppTab, poolChoice(), [...extrasShown()].join(), poolNeedsFacts() && Boolean(ppFacts)].join("|");
  if (key === ppShown && !force) return;
  ppShown = key;
  drawPanel();
}

async function drawPanel() {
  const token = ++ppToken, body = $("pp-body"), panel = PANEL_DRAW[ppTab];
  dropCharts("pp-");
  $("pp-controls").innerHTML = "";
  const season = Number($("pc-season").value), id = chosenPlayer();
  const ctx = { role, kind: spec(), id, season, name: playerName(id, season), live: () => token === ppToken };
  if (panel.slow) body.innerHTML = `<div class="status" role="status">${panel.slow}</div>`;
  try {
    if (PANEL_NEEDS[ppTab] && (await isolatedSeasons()).has(season)) {
      if (ctx.live()) body.innerHTML = `<div class="status">No ${season} data for this panel: it needs ${esc(PANEL_NEEDS[ppTab])}, which the warehouse holds only for the modeled seasons (${season} is held apart in the <code>isolated</code> schema, out of every model).</div>`;
      return;
    }
    await panel.draw(ctx);
  } catch (e) {
    if (ctx.live()) body.innerHTML = `<div class="status error">This panel did not load: ${esc(e.message)}</div>`;
  }
}

// 2020 is held apart (schema isolated): the pitch panels read it through the union views (gtRows), and the
// panels built on gold tables, which hold no isolated season, say so.
const PANEL_NEEDS = {
  form: "the rolling game statistics (gold.batter_game_stats, gold.pitcher_game_stats)",
  stuff: "Stuff+ by start (gold.pitcher_game_plus)", decisions: "Swing Decision+ (gold.swing_decision_rolling)",
  tunnels: "the tunnel scores (gold.pitch_tunnel_game)", sequencing: "the next-pitch model (gold.pitch_sequence)",
};
const isolatedSeasons = () => cached("isolated-seasons", async () => new Set(TABLES.has("isolated.games")
  ? (await snapshotRows("SELECT DISTINCT CAST(season AS INTEGER) AS season FROM isolated.games")).map(r => r.season) : []));

// Panel options (statistic, pitch type, window…) are kept with the card's other choices, per port.
const ppOption = (name, fallback) => cardChoice.ppOptions?.[name] ?? fallback;

function optionField(name, label, options, fallback, get = ppOption) {
  const current = options.some(([v]) => String(v) === String(get(name, fallback))) ? get(name, fallback) : fallback;
  return `<label class="field">${label}<select data-option="${name}">` +
    options.map(([v, t]) => `<option value="${esc(v)}"${String(v) === String(current) ? " selected" : ""}>${esc(t)}</option>`).join("") + `</select></label>`;
}

function setControls(ctx, html) { if (ctx.live()) $(ctx.controlsId || "pp-controls").innerHTML = html; }
function setBody(ctx, html) {
  if (!ctx.live()) return false;
  const body = $(ctx.bodyId || "pp-body");
  body.innerHTML = html;
  if (body.id === "gt-body") markSortable(body);
  return true;
}

function startPlayerPage() {
  $("pp-tabs").addEventListener("click", e => {
    const button = e.target.closest("button[data-panel]");
    if (!button || button.dataset.panel === ppTab) return;
    cardChoice.tab = button.dataset.panel;
    renderPlayerPage();
    saveCard();
  });
  $("pp-controls").addEventListener("change", e => {
    const name = e.target.dataset?.option;
    if (!name) return;
    cardChoice.ppOptions = { ...cardChoice.ppOptions, [name]: e.target.value };
    saveCard();
    drawPanel();
  });
  $("pp-body").addEventListener("click", e => {
    const open = e.target.closest("button[data-open]");
    if (!open) return;
    const [season, id] = open.dataset.open.split("|").map(Number);
    cardChoice[spec().choice] = id;
    cardChoice.compare = [];
    cardChoice.versus[role] = null;
    $("pc-season").value = season;
    chooseSeason();
    renderExtras();
    $("player-card").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  $("pp-link").addEventListener("click", async () => {
    const button = $("pp-link");
    try { await navigator.clipboard.writeText(location.href); button.textContent = "Link copied"; } catch (e) { button.textContent = "Copy the address bar instead"; }
    setTimeout(() => { button.textContent = "Copy link to this player"; }, 1800);
  });
}

// ---- formatting and small tables
const isNum = v => typeof v === "number" && Number.isFinite(v);
/** A difference with its sign: "+1.5"; nothing when it is not known. */
const plusMinus = (v, d = 1) => (isNum(v) ? signed(v, d) : "");
const fixed = (v, d = 1) => isNum(v) ? v.toFixed(d) : "—";
const rate3 = v => isNum(v) ? v.toFixed(3).replace(/^(-?)0\./, "$1.") : "—";
const pct1 = v => isNum(v) ? (100 * v).toFixed(1) : "—";
const ratio = (a, b) => b > 0 ? a / b : null;
// silver.game_boxscore holds true innings (5.667); print them as baseball does (5.2)
const innings = ip => { if (!isNum(ip)) return "—"; const whole = Math.floor(ip + 1e-6); return `${whole}.${Math.round((ip - whole) * 3)}`; };

const notes = (...lines) => `<div class="pp-note">${lines.map(l => `<p>${l}</p>`).join("")}</div>`;
const pitchChip = type => `<i class="pp-chip" style="background:${PITCH_COLORS[type] || "#999999"}"></i>`;

// ---- the player's pitches in one season (silver.pitches; regular season only)
function seasonPitches(kind, id, season) {
  const column = kind === "hitters" ? "batter" : "pitcher";
  return cached(`pitches|${kind}|${id}|${season}`, () => gtRows(`SELECT CAST(p.game_pk AS INTEGER) AS game_pk, strftime(p.game_date, '%Y-%m-%d') AS date,
  p.pitch_type, p.pitch_name, p.release_speed AS velo, p.release_spin_rate AS spin, p.pfx_x * 12 AS hb, p.pfx_z * 12 AS vb,
  p.plate_x, p.plate_z, p.sz_top, p.sz_bot, p.release_pos_x AS rel_x, p.release_pos_z AS rel_z, p.release_extension AS extension, p.arm_angle,
  p.description, p.events, CAST(p.balls AS INTEGER) AS balls, CAST(p.strikes AS INTEGER) AS strikes, p.stand, p.p_throws,
  p.hc_x, p.hc_y, p.launch_speed, p.launch_angle, p.estimated_woba_using_speedangle AS xwoba, p.woba_value, CAST(p.woba_denom AS DOUBLE) AS woba_denom,
  CAST(p.zone AS INTEGER) AS zone, (p.on_2b IS NOT NULL OR p.on_3b IS NOT NULL) AS risp, (p.on_1b IS NULL AND p.on_2b IS NULL AND p.on_3b IS NULL) AS empty,
  CAST(p.inning AS INTEGER) AS inning, p.inning_topbot = 'Top' AS top, CAST(p.n_thruorder_pitcher AS INTEGER) AS tto,
  p.bat_speed, p.swing_length, p.attack_angle, p.attack_direction, p.swing_path_tilt, p.home_team, p.away_team,
  CAST(p.at_bat_number AS INTEGER) AS ab, p.release_pos_x AS rx, p.release_pos_y AS ry, p.release_pos_z AS rz, p.vx0, p.vy0, p.vz0, p.ax, p.ay, p.az,
  p.spin_axis, p.miss_distance, p.intercept_ball_minus_batter_pos_y_inches AS contact_depth
FROM silver.pitches AS p LEFT JOIN silver.games AS g ON g.game_pk = p.game_pk
WHERE p.game_year = ${season} AND p.${column} = ${id}
ORDER BY g.game_date, p.game_pk, p.at_bat_number, p.pitch_number`));
}

/** Counting statistics and the rates built on them, over `rows` (pitches; PAs are the rows with `events`). */
function tally(rows) {
  const t = { pitches: 0, swings: 0, whiffs: 0, called: 0, takes: 0, inZone: 0, outZone: 0, chases: 0, pa: 0, ab: 0, h: 0, d: 0, tr: 0, hr: 0,
    bb: 0, so: 0, hbp: 0, sf: 0, tb: 0, wobaNum: 0, xwobaNum: 0, wobaDen: 0, evSum: 0, evN: 0 };
  for (const r of rows) {
    if (!NOT_PITCHES.has(r.description)) {
      t.pitches++;
      const swing = SWINGS.has(r.description);
      if (swing) t.swings++;
      if (WHIFFS.has(r.description)) t.whiffs++;
      if (r.description === "called_strike") t.called++;
      if (TAKES.has(r.description)) t.takes++;
      if (r.zone >= 1 && r.zone <= 9) t.inZone++;
      else if (r.zone >= 11) { t.outZone++; if (swing) t.chases++; }
    }
    if (!r.events || NOT_PA.has(r.events)) continue;
    t.pa++;
    if (!NOT_AB.has(r.events)) t.ab++;
    const bases = BASES[r.events] || 0;
    if (bases) { t.h++; t.tb += bases; if (bases === 2) t.d++; if (bases === 3) t.tr++; if (bases === 4) t.hr++; }
    if (r.events === "walk" || r.events === "intent_walk") t.bb++;
    if (r.events === "strikeout" || r.events === "strikeout_double_play") t.so++;
    if (r.events === "hit_by_pitch") t.hbp++;
    if (r.events === "sac_fly" || r.events === "sac_fly_double_play") t.sf++;
    const den = r.woba_denom || 0;
    // only plate appearances in the denominator count (an intentional walk carries a value but no denominator);
    // batted balls count their expected value, walks, hit batters and strikeouts their actual one (Savant's xwOBA)
    if (den) {
      t.wobaDen += den;
      t.wobaNum += r.woba_value || 0;
      t.xwobaNum += isNum(r.xwoba) ? r.xwoba : r.woba_value || 0;
    }
    if (r.description === "hit_into_play" && isNum(r.launch_speed)) { t.evSum += r.launch_speed; t.evN++; }
  }
  return Object.assign(t, {
    avg: ratio(t.h, t.ab), obp: ratio(t.h + t.bb + t.hbp, t.ab + t.bb + t.hbp + t.sf), slg: ratio(t.tb, t.ab),
    woba: ratio(t.wobaNum, t.wobaDen), xwobaRate: ratio(t.xwobaNum, t.wobaDen), kRate: ratio(t.so, t.pa), bbRate: ratio(t.bb, t.pa),
    swingRate: ratio(t.swings, t.pitches), whiffRate: ratio(t.whiffs, t.swings), chaseRate: ratio(t.chases, t.outZone),
    zoneRate: ratio(t.inZone, t.inZone + t.outZone), cswRate: ratio(t.called + t.whiffs, t.pitches), calledRate: ratio(t.called, t.takes), ev: ratio(t.evSum, t.evN),
  });
}

const groupBy = (rows, keyOf) => {
  const groups = new Map();
  for (const r of rows) { const k = keyOf(r); if (k === undefined || k === null) continue; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); }
  return groups;
};

// The player's side of the game: a hitter bats in the top half when away, a pitcher pitches in it when at home.
const isHome = (ctx, r) => ctx.role === "hitters" ? !r.top : r.top;
const opponent = (ctx, r) => isHome(ctx, r) ? `vs ${r.away_team}` : `@ ${r.home_team}`;

async function needPitches(ctx, what) {
  setBody(ctx, `<div class="status" role="status">Reading ${esc(ctx.name)}’s ${ctx.season} pitches for the ${what} (the first panel of a season reads about 45 MB)…</div>`);
  const rows = await seasonPitches(ctx.role, ctx.id, ctx.season);
  if (!rows.length) { setBody(ctx, `<div class="status">No pitches held for ${esc(ctx.name)} in ${ctx.season}.</div>`); return null; }
  return rows;
}

// ---- league figures for a season (cached): pitch types by throwing hand, a movement sample, swings
function leaguePitchTypes(season) {
  return cached(`league-types|${season}`, () => gtRows(`SELECT p_throws, pitch_type, CAST(count(*) AS INTEGER) AS n,
  avg(release_speed) AS velo, avg(release_spin_rate) AS spin, avg(pfx_x) * 12 AS hb, avg(pfx_z) * 12 AS vb, avg(release_extension) AS extension,
  count(*) FILTER (WHERE description IN (${sqlSet(WHIFFS)})) / nullif(count(*) FILTER (WHERE description IN (${sqlSet(SWINGS)})), 0) AS whiff,
  count(*) FILTER (WHERE zone >= 11 AND description IN (${sqlSet(SWINGS)})) / nullif(count(*) FILTER (WHERE zone >= 11), 0) AS chase,
  count(*) FILTER (WHERE zone BETWEEN 1 AND 9) / nullif(count(*) FILTER (WHERE zone IS NOT NULL), 0) AS zone_rate,
  avg(sin(radians(spin_axis))) AS axis_sin, avg(cos(radians(spin_axis))) AS axis_cos
FROM silver.pitches WHERE game_year = ${season} AND description NOT IN (${sqlSet(NOT_PITCHES)}) AND pitch_type IS NOT NULL
GROUP BY ALL`));
}

function leagueCloud(season) {
  return cached(`league-cloud|${season}`, () => gtRows(`SELECT p_throws, hb, vb FROM (
  SELECT p_throws, pfx_x * 12 AS hb, pfx_z * 12 AS vb FROM silver.pitches WHERE game_year = ${season} AND pfx_x IS NOT NULL AND pfx_z IS NOT NULL
) USING SAMPLE reservoir(8000 ROWS) REPEATABLE (42)`));
}

function leagueSwings(season) {
  return cached(`league-swings|${season}`, async () => ({
    means: (await gtRows(`SELECT CAST(count(*) AS INTEGER) AS n, avg(bat_speed) AS bat_speed, avg(swing_length) AS swing_length,
  avg(attack_angle) AS attack_angle, avg(attack_direction) AS attack_direction, avg(swing_path_tilt) AS swing_path_tilt
FROM silver.pitches WHERE game_year = ${season} AND bat_speed IS NOT NULL`))[0],
    speeds: await gtRows(`SELECT CAST(floor(bat_speed) AS INTEGER) AS mph, CAST(count(*) AS INTEGER) AS n
FROM silver.pitches WHERE game_year = ${season} AND bat_speed IS NOT NULL GROUP BY ALL ORDER BY 1`),
  }));
}
