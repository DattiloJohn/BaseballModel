/* The percentile card: a hitter's or pitcher's season as percentile bars, splits, seasons or players side by side, and
   statistics the viewer adds. It reads the card tables (one row per season, player and statistic). */
// ---------------------------------------------------------------- player percentile card
// Reads the hitter and pitcher card tables (one row per season, player and statistic) from the
// snapshot. On the hitter card the viewer can add its other statistics, and statistics of their own
// from a DuckDB query on the snapshot.
const CARD_COLUMNS = ["season", "player_id", "player_name", "pa", "stat_order", "section", "stat", "shown_by_default", "direction", "value", "display", "percentile", "qualified", "percentile_source"];
const ROLES = {
  hitters: {
    table: "gold.batter_card", splitTable: "gold.batter_card_splits", sideColumn: "pitcher_hand",
    noun: "hitter", label: "Hitter", choice: "player",
    extrasKey: "extras", customKey: "custom", poolStat: "xwOBA", kind: "batting", splitBy: "pitcher hand",
    idColumns: ["player_id", "mlbam_id", "batter", "batter_id"], otherTables: /pitcher|pitching|pitch_tunnel|pitch_arsenal|starter|reliever|strikeout/,
    defaultTable: "gold.batter_game_stats", hint: "",
    sections: ["Value", "Batting", "Fielding", "Running"], splitSection: "Batting",
    threeOrder: ["Batting", "Value", "Fielding", "Running"],   // batting first, level with the splits
    everyone: "All pitchers", opponents: "pitchers", side: "HP", sidePreposition: "from",
    count: "plate appearances", short: "PA",
    overallNotes: ["† Percentile ranked by this project, not by Savant"],
    splitNotes: ["Split percentiles are all ranked by this project, against the hitters who qualify against that hand",
      "Qualifying: 2.1 plate appearances per team game × the league’s share of them against that hand"],
    unsplitNote: "Run values, fielding, running and season totals are not split by pitcher hand",
  },
  pitchers: {
    table: "gold.pitcher_card", splitTable: "gold.pitcher_card_splits", sideColumn: "batter_side",
    noun: "pitcher", label: "Pitcher", choice: "pitcher",
    extrasKey: "pitcherExtras", customKey: "pitcherCustom", poolStat: "xERA", kind: "pitching", splitBy: "batter side",
    idColumns: ["player_id", "mlbam_id", "pitcher", "pitcher_id"], otherTables: /batter|batting|swing_decision|lineup|arm_strength|baserunning|fielding|outs_above|sprint/,
    defaultTable: "gold.pitcher_appearance",
    hint: " Many pitcher tables cover starters only; gold.pitcher_appearance covers relievers too.",
    sections: ["Value", "Pitching"], splitSection: "Pitching", threeOrder: ["Pitching", "Value"],
    everyone: "All batters", opponents: "batters", side: "HB", sidePreposition: "to",
    count: "batters faced", short: "BF",
    overallNotes: ["† Percentile ranked by this project, not by Savant",
      "The xERA value is this project’s estimate (Savant’s percentile)",
      "Pitch-family run values add every pitch’s unrounded run value, then round once"],
    splitNotes: ["Split percentiles are all ranked by this project, against the pitchers who qualify against that side",
      "Qualifying: 1.25 batters faced per team game × the league’s share of batters of that side"],
    unsplitNote: "Run value percentiles and season totals are not split by batter side",
    usageTable: "gold.pitcher_pitch_usage",
  },
};
// 2020 is held apart in schema isolated: the card reads each gold table together with its 2020
// rows (the union isolated.<table>_all) when the snapshot has it.
for (const kind of Object.values(ROLES)) for (const key of ["table", "splitTable", "usageTable"]) {
  const union = kind[key] && `isolated.${kind[key].split(".")[1]}_all`;
  if (union && TABLES.has(union)) kind[key] = union;
}
const HAND_WORDS = { L: "left-handed", R: "right-handed" };
const AGGREGATES = { avg: "Mean", sum: "Sum", max: "Maximum", min: "Minimum", median: "Median", count: "Count of values", last: "Latest (by game_start)" };
let cards = null;          // season -> Map(player id -> row indices in card order)
let cardColumns = null;
let cardChoice = {};
try { cardChoice = JSON.parse(localStorage.getItem(CARD_KEY)) || {}; } catch (e) { /* ignore */ }
// each card keeps its own added statistics: the two share names that read the other way round
for (const kind of Object.values(ROLES)) {
  for (const key of [kind.extrasKey, kind.customKey]) if (!Array.isArray(cardChoice[key])) cardChoice[key] = [];
}
const customResults = new Map();   // custom id -> { seasons } | { error }; absent while it runs
let customQueue = Promise.resolve();
const stores = { hitters: {}, pitchers: {} };   // each: cards, columns, load, splits, splitLoad, usage, usageLoad
let role = "hitters";
const spec = () => ROLES[role];
if (!Array.isArray(cardChoice.compare)) cardChoice.compare = [];   // seasons picked to sit beside the chosen one
let comparing = false;     // whether the Split list holds the compare view's choices
let rowSeasons = false;    // whether rows name their season in the tooltip (seasons side by side)
let rowPlayers = false;    // whether rows name their player in the tooltip (two players side by side)
if (!cardChoice.versus || typeof cardChoice.versus !== "object") cardChoice.versus = {};   // per role: the player beside the chosen one
if (!cardChoice.pool || typeof cardChoice.pool !== "object") cardChoice.pool = {};         // per role: the pool percentiles rank against
const chosenPlayer = () => cardChoice[spec().choice];
let drawingPlayer = null;  // the player whose rows are being drawn, when two sit side by side
const shownPlayer = () => drawingPlayer ?? chosenPlayer();
/** Runs `draw` with the rows read for `player`, then puts the chosen player back. */
function drawAs(player, draw) {
  const before = drawingPlayer;
  drawingPlayer = player;
  try { return draw(); } finally { drawingPlayer = before; }
}
const playerName = (id, season) => cardColumns.player_name[cards.get(season).get(id)[0]];
const extrasShown = () => new Set(cardChoice[spec().extrasKey]);
const ownStats = () => cardChoice[spec().customKey];

function cardLabels(season) {
  const players = cards.get(season), names = new Map();
  for (const [, rows] of players) { const n = cardColumns.player_name[rows[0]]; names.set(n, (names.get(n) || 0) + 1); }
  const labels = new Map();   // label -> id; namesakes carry their MLB id
  for (const [id, rows] of players) {
    const n = cardColumns.player_name[rows[0]];
    labels.set(names.get(n) > 1 ? `${n} (${id})` : n, id);
  }
  return labels;
}

// The season's leader in run value (the first row of either card).
function bestPlayer(season) {
  const c = cardColumns; let best = null, top = -Infinity;
  for (const [id, rows] of cards.get(season)) {
    const runs = c.display[rows[0]] === null ? -Infinity : Number(c.display[rows[0]]);
    const score = Number.isFinite(runs) ? runs : c.pa[rows[0]] - 1e6;   // no run value held: most plate appearances
    if (score > top) { top = score; best = id; }
  }
  return best;
}

function ordinal(n) {
  const tail = n % 100 >= 11 && n % 100 <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th";
  return `${n}${tail}`;
}

/** The percentile bar: a dot with the number for a qualified player, a faded bar (flagged on request) otherwise. */
function percentileTrack(pct, neutral, qualified, flag = false) {
  const color = percentileColor(pct, neutral);
  const bar = `<span class="pc-bar${qualified ? "" : " faded"}" style="width:${pct}%;background:${color}"></span>`;
  if (!qualified) return flag ? `${bar}<span class="pc-flag">Not qualified</span>` : bar;
  return `${bar}<span class="pc-dot${pct >= 100 ? " wide" : ""}" style="left:clamp(calc(12px * var(--text-scale)), ${pct}%, calc(100% - 12px * var(--text-scale)));border-color:${color}">${pct}</span>`;
}

// One row of the card from { stat, value, pct, qualified, source, neutral, flag, remove }.
function cardRow(row) {
  const { stat, value, pct, qualified, source, neutral } = row;
  let track, detail;
  if (row.note) {
    detail = row.note.detail;
    track = `<span class="pc-none">${esc(row.note.text)}</span>`;
  } else if (pct === null) {
    detail = value === null ? "Not held for this player and season." : "No percentile.";
    track = `<span class="pc-none">${value === null ? "not held" : "not ranked"}</span>`;
  } else {
    track = percentileTrack(pct, neutral, qualified, row.flag);
    detail = `${ordinal(pct)} percentile${neutral ? " (higher value; neither good nor bad)" : ""} · ${qualified ? "qualified" : "not qualified"} · ${source}`;
  }
  const mark = qualified && !row.note && !row.noMark && source !== "Savant's rank" ? " †" : "";
  const change = row.delta ? `${row.delta > 0 ? "▲" : "▼"} ${Math.abs(row.delta)}` : "";
  const history = row.spark?.length > 1 ? ` · By season: ${row.spark.map(p => `${p.season} ${p.pct ?? "—"}`).join(", ")}` : "";
  const summary = `${value === null ? "" : `${value} · `}${detail}${change ? ` · ${change} point${Math.abs(row.delta) === 1 ? "" : "s"} from ${row.deltaFrom}` : ""}${history}`;
  const remove = row.remove ? `<button type="button" class="pc-remove" data-remove="${esc(row.remove)}" aria-label="${esc(`Remove ${stat}`)}">×</button>` : "";
  // which column, when seasons or players sit side by side: "xwOBA · 2024", "xwOBA · Aaron Judge vs LHP"
  const column = rowSeasons ? row.season : rowPlayers ? row.who : null;
  const title = column ? `${stat} · ${column}${row.side ? ` vs ${row.side}${spec().side}` : ""}` : stat;
  return `<div class="pc-row" tabindex="0" data-tip-title="${esc(title)}" data-tip="${esc(summary)}" aria-label="${esc(`${title}: ${summary}`)}">` +
    `<span class="pc-label">${remove}${esc(stat)}${mark}</span><span class="pc-track">${track}</span>` +
    `<span class="pc-value">${value === null ? "—" : esc(value)}${change ? `<span class="pc-delta">${change}</span>` : ""}</span>` +
    (row.sparkLine ? `<span class="pc-sparkcell">${row.spark ? sparkline(row.spark, row.season) : ""}</span>` : "") + `</div>`;
}

// blue (0) through grey (50) to red (100); one violet for a statistic that is neither good nor bad
function percentileColor(pct, neutral) {
  return neutral ? "var(--pc-neutral)"
    : `color-mix(in srgb, var(${pct >= 50 ? "--pc-high" : "--pc-low"}) ${Math.round(Math.abs(pct - 50) * 2)}%, var(--pc-mid))`;
}

// The row's percentile in each season the player has a card in, as a small line (the season shown is the dot).
function sparkline(points, season) {
  if (points.length < 2) return "";
  const width = 60, height = 20, x = k => 3 + (width - 6) * k / (points.length - 1), y = pct => height - 2 - (height - 4) * pct / 100;
  let lines = "", run = [];
  const flush = () => { if (run.length > 1) lines += `<polyline points="${run.join(" ")}"/>`; run = []; };
  points.forEach((p, k) => { if (p.pct === null) flush(); else run.push(`${x(k).toFixed(1)},${y(p.pct).toFixed(1)}`); });
  flush();
  const here = points.findIndex(p => p.season === season);
  const dot = here >= 0 && points[here].pct !== null ? `<circle cx="${x(here).toFixed(1)}" cy="${y(points[here].pct).toFixed(1)}" r="2.6"/>` : "";
  return `<svg class="pc-spark" viewBox="0 0 ${width} ${height}" aria-hidden="true"><line class="mid" x1="0" x2="${width}" y1="${y(50)}" y2="${y(50)}"/>${lines}${dot}</svg>`;
}

// `extra.previous` (stat -> percentile in the column to the left) adds a change badge; `extra.history`
// (stat -> [{ season, pct }]) adds the line of percentiles by season.
function tableRow(i, extra = {}) {
  const c = cardColumns, shown = c.shown_by_default[i] === "true", rank = poolRank(i);
  const before = extra.previous?.get(c.stat[i]);
  return cardRow({
    stat: c.stat[i], value: c.display[i], pct: rank.pct, qualified: rank.qualified, source: rank.source,
    note: c.percentile_source[i] === "none thrown" ? { text: "none thrown", detail: "No pitches of this kind this season." } : rank.note ?? null,
    neutral: c.direction[i] === "neutral", flag: c.stat_order[i] === 1,
    remove: shown ? null : `extra:${c.stat[i]}`, season: c.season[i], who: c.player_name[i],
    delta: rank.qualified && before !== undefined ? rank.pct - before : 0, deltaFrom: extra.previousSeason,
    spark: extra.history?.get(c.stat[i]), sparkLine: extra.line,
  });
}

function customRow(def, season) {
  const base = { stat: def.label, value: null, pct: null, qualified: false, source: "ranked by this project from your query", neutral: def.direction === "neutral", remove: `custom:${def.id}`, season };
  const result = customResults.get(def.id);
  if (!result) return cardRow({ ...base, note: { text: "loading…", detail: "Running your query." } });
  if (result.error) return cardRow({ ...base, note: { text: "query failed", detail: result.error } });
  const found = result.seasons.get(season)?.get(shownPlayer());
  return cardRow(found ? { ...base, ...found } : base);
}

const cardScale = () => `<div class="pc-scale" aria-hidden="true"><span></span><span class="marks">` +
  `<span><i style="background:var(--pc-low)"></i>POOR</span><span><i style="background:var(--pc-mid)"></i>AVERAGE</span>` +
  `<span>GREAT<i style="background:var(--pc-high)"></i></span></span><span></span></div>`;
const cardKey = (neutral, ...notes) => `<div class="pc-key"><span><i class="stripes"></i>Not qualified (no number shown)</span>` +
  (neutral ? `<span><i class="dot" style="background:var(--pc-neutral)"></i>Neither good nor bad: longer = higher value</span>` : "") +
  notes.map(n => `<span>${n}</span>`).join("") + `</div>`;
const shownStat = (c, i, chosen) => c.shown_by_default[i] === "true" || chosen.has(c.stat[i]);

// ---------------------------------------------------------------- splits by the opponent's side
function loadSplits() {
  const store = stores[role], { splitTable, sideColumn } = spec();
  store.splitLoad ||= (async () => {
    const meta = TABLES.get(splitTable);
    const columns = await loadColumns(meta, [...CARD_COLUMNS.filter(n => !["player_name", "percentile_source", "value"].includes(n)), sideColumn, "qualifying_pa"]);
    const index = new Map();
    for (let i = 0; i < meta.rows; i++) {
      const key = `${columns.season[i]}|${columns.player_id[i]}|${columns[sideColumn][i]}`;
      if (!index.has(key)) index.set(key, []);
      index.get(key).push(i);
    }
    for (const rows of index.values()) rows.sort((a, b) => columns.stat_order[a] - columns.stat_order[b]);
    store.splits = { columns, index };
  })().catch(e => { store.splitLoad = null; throw e; });
  return store.splitLoad;
}

const splitRows = (season, hand) => stores[role].splits.index.get(`${season}|${shownPlayer()}|${hand}`);

// `compact` panels sit under one shared heading, so their own title and note are short.
// One hand's rows: the line on who is counted, a row per statistic, then the viewer's own (not split).
function splitParts(season, hand, chosen, compact, previous = null) {
  const kind = spec(), c = stores[role].splits.columns, rows = splitRows(season, hand), who = playerName(shownPlayer(), season);
  const opponents = `${HAND_WORDS[hand]} ${kind.opponents}`;
  if (!rows) return { meta: `<div class="table-meta">No pitches ${kind.sidePreposition} ${opponents} this season.</div>`, rows: null, own: "" };
  const first = rows[0];
  const bar = Math.ceil(c.qualifying_pa[first] - 1e-9);
  const meta = `<div class="table-meta">${c.pa[first].toLocaleString()} ${compact ? kind.short : kind.count} · qualifies from ${bar}</div>`;
  const shown = rows.filter(i => shownStat(c, i, chosen)).map(i => cardRow({
    stat: c.stat[i], value: c.display[i], pct: c.percentile[i], qualified: c.qualified[i] === "true",
    source: "ranked by this project", noMark: true, neutral: c.direction[i] === "neutral",
    remove: c.shown_by_default[i] === "true" ? null : `extra:${c.stat[i]}`, season, side: hand, who,
    delta: c.qualified[i] === "true" && previous?.has(c.stat[i]) ? c.percentile[i] - previous.get(c.stat[i]) : 0, deltaFrom: previous?.season,
  }));
  let own = "";
  if (ownStats().length) {
    own = `<div class="pc-section">Your statistics</div>` + ownStats().map(def => cardRow({
      stat: def.label, value: null, pct: null, qualified: false, source: "", remove: `custom:${def.id}`, season, side: hand, who,
      note: { text: "not split", detail: `Your own statistics are not split by ${kind.splitBy}.` },
    })).join("");
  }
  return { meta, rows: shown, own };
}

const splitHeading = (name, season, hand) => `<div class="pc-title">${esc(name)} · ${season} vs ${HAND_WORDS[hand]} ${spec().opponents}</div>`;
const sectionHeading = text => `<div class="pc-section">${text}</div>`;

// A narrow panel beside others (the three-column and two-hand views).
function splitPanel(name, season, hand, chosen, compact = false) {
  const kind = spec(), parts = splitParts(season, hand, chosen, compact);
  const title = compact ? `<div class="pc-title">vs ${hand}${kind.side}</div>` : splitHeading(name, season, hand);
  const body = parts.rows ? cardScale() + sectionHeading(kind.splitSection) + parts.rows.join("") + parts.own : "";
  return `<div>${title}${parts.meta}${body}</div>`;
}

// A hand shown alone, in two columns: its rows beside the pitch usage, or the rows themselves halved.
function singleSplit(name, season, hand, chosen, usage) {
  const kind = spec(), parts = splitParts(season, hand, chosen, false);
  const heading = splitHeading(name, season, hand) + parts.meta;
  if (!parts.rows) return heading + usage;
  const column = (title, rows, after = "") => `<div>${cardScale()}${sectionHeading(title)}${rows.join("")}${after}</div>`;
  if (usage) return `${heading}<div class="pc-columns">${column(kind.splitSection, parts.rows, parts.own)}${usage}</div>`;
  const half = Math.ceil(parts.rows.length / 2);
  return `${heading}<div class="pc-columns">${column(kind.splitSection, parts.rows.slice(0, half))}` +
    `${column(`${kind.splitSection}, continued`, parts.rows.slice(half), parts.own)}</div>`;
}

function cardSection(rows, chosen, section, extra = {}) {
  const c = cardColumns;
  const shown = rows.filter(i => c.section[i] === section && shownStat(c, i, chosen));
  return shown.length ? `<div class="pc-section">${esc(section)}</div>` + shown.map(i => tableRow(i, extra)).join("") : "";
}

// The whole-season rows, section by section in `order`, then the viewer's own statistics.
function overallSections(rows, season, chosen, order, extra = {}) {
  let html = order.map(section => cardSection(rows, chosen, section, extra)).join("");
  if (ownStats().length) {
    html += `<div class="pc-section">Your statistics</div>` + ownStats().map(d => customRow(d, season)).join("");
  }
  return html;
}

const anyNeutral = (c, rows, chosen) => (rows || []).some(i => c.direction[i] === "neutral" && shownStat(c, i, chosen));

// ---------------------------------------------------------------- pitch usage by batter side
// Savant's pitch colours; each row also prints the pitch's name, so colour never stands alone.
const PITCH_COLORS = {
  FF: "#d22d49", SI: "#fe9d00", FC: "#933f2c", CH: "#1dbe3a", FS: "#3bacac", FO: "#55ccab", SC: "#60db33",
  CU: "#00d1ed", SL: "#eee716", ST: "#ddb33a", SV: "#93afd4", KN: "#3c44cd", EP: "#888888",
};
const USAGE_COLUMNS = ["season", "player_id", "pitch_type", "pitch_name", "pitch_order", "listed", "batter_side", "side_pitches", "pitches", "usage", "usage_display", "run_value_display"];

// season|pitcher -> [row vs left, row vs right] for each listed pitch type, most thrown first.
function loadUsage() {
  const store = stores[role], { usageTable } = spec();
  store.usageLoad ||= (async () => {
    const meta = TABLES.get(usageTable);
    const columns = await loadColumns(meta, USAGE_COLUMNS);
    const index = new Map();
    for (let i = 0; i < meta.rows; i++) {
      if (columns.listed[i] !== "true") continue;
      const key = `${columns.season[i]}|${columns.player_id[i]}`;
      if (!index.has(key)) index.set(key, new Map());
      const pitches = index.get(key), type = columns.pitch_type[i];
      if (!pitches.has(type)) pitches.set(type, []);
      pitches.get(type)[columns.batter_side[i] === "L" ? 0 : 1] = i;
    }
    for (const [key, pitches] of index) {
      index.set(key, [...pitches.values()].sort((a, b) => columns.pitch_order[a[0]] - columns.pitch_order[b[0]]));
    }
    store.usage = { columns, index };
  })().catch(e => { store.usageError = e.message; });
  return store.usageLoad;
}

function usageRow(c, [left, right], widest) {
  const name = c.pitch_name[left], color = PITCH_COLORS[c.pitch_type[left]] || "#999999";
  const side = (i, hand) => `vs ${hand}HB: ${c.usage_display[i]} (${c.pitches[i].toLocaleString()} of ${c.side_pitches[i].toLocaleString()} pitches), run value ${c.run_value_display[i]}`;
  const summary = `${side(left, "L")} · ${side(right, "R")}`;
  const bar = (i, edge) => `<span class="pu-track ${edge}"><span style="width:${100 * (c.usage[i] ?? 0) / widest}%;background:${color}"></span></span>`;
  return `<div class="pu-row" tabindex="0" data-tip-title="${esc(name)}" data-tip="${esc(summary)}" aria-label="${esc(`${name}: ${summary}`)}">` +
    `<span class="pu-share left">${esc(c.usage_display[left])}</span>${bar(left, "left")}<span class="pu-runs left">${esc(c.run_value_display[left])}</span>` +
    `<span class="pu-name"><i style="background:${color}"></i>${esc(name)}</span>` +
    `<span class="pu-runs right">${esc(c.run_value_display[right])}</span>${bar(right, "right")}<span class="pu-share right">${esc(c.usage_display[right])}</span></div>`;
}

// The chosen pitcher's pitch usage, or nothing on a card (or snapshot) without the table. Side by
// side, each season's block leaves its notes to the card's key (`usageNotes`).
const usageNotes = table => ["Pitch usage run value: runs saved on the pitch against that side (higher is better)",
  "Pitch types under 0.5% of the season’s pitches are left out", `Table: <code>${table}</code>`];
function usageBlock(season, withKey = true) {
  const { usageTable } = spec(), store = stores[role];
  if (!usageTable || !TABLES.has(usageTable)) return "";
  const block = body => `<div class="pc-usage"><div class="pc-section">Pitch usage</div>${body}</div>`;
  if (store.usageError) return block(`<div class="status error">Pitch usage did not load: ${esc(store.usageError)}</div>`);
  if (!store.usage) {
    loadUsage().then(renderCard);
    return block(`<div class="status" role="status">Loading pitch usage…</div>`);
  }
  const c = store.usage.columns, pitches = store.usage.index.get(`${season}|${shownPlayer()}`);
  if (!pitches) return block(`<div class="table-meta">No pitch types held for this season.</div>`);
  const widest = Math.max(1, ...pitches.flat().map(i => c.usage[i] ?? 0));
  return block(`<div class="pu-head" aria-hidden="true"><span>Usage vs LHB</span><span>Run value</span><span>Usage vs RHB</span></div>` +
    pitches.map(pair => usageRow(c, pair, widest)).join("") +
    (withKey ? `<div class="pc-key">${usageNotes(usageTable).map(n => `<span>${n}</span>`).join("")}</div>` : ""));
}

// "three": everyone, vs right and vs left side by side. "both": the two sides. "L" or "R": one.
function renderSplits(rows, name, season, view) {
  const body = $("pc-body"), kind = spec();
  if (!stores[role].splits) {
    body.innerHTML = `<div class="status" role="status">Loading the splits…</div>`;
    loadSplits().then(renderCard, e => { body.innerHTML = `<div class="status error">The splits did not load: ${esc(e.message)}</div>`; });
    return;
  }
  const chosen = extrasShown();
  const three = view === "three";
  const hands = three ? ["R", "L"] : view === "both" ? ["L", "R"] : [view];
  let neutral = hands.some(h => anyNeutral(stores[role].splits.columns, splitRows(season, h), chosen));
  const single = hands.length === 1;
  let panels = single ? "" : hands.map(h => splitPanel(name, season, h, chosen, three)).join("");
  const usage = usageBlock(season);
  let heading = "", below = usage;
  const notes = [...kind.splitNotes];
  if (three) {
    neutral ||= anyNeutral(cardColumns, rows, chosen) || ownStats().some(d => d.direction === "neutral");
    heading = `<div class="pc-title">${esc(name)} · ${season} percentile rankings</div>`;
    // with pitch usage to show, the run value rows drop below the panels so it can sit beside them
    const order = usage ? kind.threeOrder.filter(s => s !== "Value") : kind.threeOrder;
    const extra = { history: percentileHistory(chosenPlayer()) };   // in the tooltip: no room for the line here
    if (usage) below = `<div class="pc-below"><div>${cardScale()}${cardSection(rows, chosen, "Value", extra)}</div>${usage}</div>`;
    panels = `<div><div class="pc-title">${kind.everyone}</div><div class="table-meta">${cardColumns.pa[rows[0]].toLocaleString()} ${kind.short}, regular season</div>` +
      cardScale() + overallSections(rows, season, chosen, order, extra) + `</div>` + panels;
    notes.unshift(...kind.overallNotes.map((n, i) => i ? n : `† ${kind.everyone}: ranked by this project, not by Savant`));
    if (poolChoice() !== "card") notes.push(poolNote());
  } else notes.push(kind.unsplitNote);
  const content = single ? singleSplit(name, season, view, chosen, usage) : `${heading}<div class="pc-panels">${panels}</div>${below}`;
  body.innerHTML = content +
    cardKey(neutral, ...notes, `Tables: <code>${three ? `${kind.table}</code>, <code>` : ""}${kind.splitTable}</code>`);
}

// ---------------------------------------------------------------- seasons side by side
// The chosen season and the picked seasons the player has a card in, oldest first; empty when
// nothing else is picked. Every player-season card holds the same rows in the same order, so the
// columns line up row for row.
function comparedSeasons() {
  const anchor = Number($("pc-season").value), player = chosenPlayer();
  const picked = cardChoice.compare.filter(s => s !== anchor && cards.get(s)?.has(player));
  return picked.length ? [anchor, ...picked].sort((a, b) => a - b) : [];
}

// One button per season the player has a card in; the chosen season is always on.
function renderYears() {
  const anchor = Number($("pc-season").value), player = chosenPlayer(), picked = new Set(cardChoice.compare);
  const seasons = [...cards.keys()].filter(s => cards.get(s).has(player)).sort((a, b) => a - b);
  $("pc-years-field").hidden = seasons.length < 2;
  $("pc-years").innerHTML = seasons.map(s => s === anchor
    ? `<button type="button" aria-pressed="true" disabled title="The season chosen above">${s}</button>`
    : `<button type="button" data-season="${s}" aria-pressed="${picked.has(s)}">${s}</button>`).join("");
  syncCompareMode();
}

// Comparing swaps the Split list for the compare view's (everyone first, its own choice), and back.
function syncCompareMode() {
  $("pc-years-clear").hidden = comparedSeasons().length === 0;
  if (sideBySide() !== comparing) splitOptions();
}

// The player shown beside the chosen one: null when none is picked or they have no card this season.
function versusPlayer() {
  const id = cardChoice.versus[role], season = Number($("pc-season").value);
  return id && id !== chosenPlayer() && cards?.get(season)?.has(id) ? id : null;
}
const sideBySide = () => comparedSeasons().length > 0 || versusPlayer() !== null;

function showVersus() {
  const id = versusPlayer();
  $("pc-other").value = id === null ? "" : [...cardLabels(Number($("pc-season").value))].find(([, v]) => v === id)?.[0] ?? "";
}

function chooseVersus() {
  const season = Number($("pc-season").value), typed = $("pc-other").value.trim().toLowerCase(), status = $("pc-status");
  const match = [...cardLabels(season)].find(([label]) => label.toLowerCase() === typed);
  status.hidden = Boolean(match) || !typed;
  status.textContent = match || !typed ? "" : `No ${spec().noun} named “${$("pc-other").value}” in ${season}: pick a name from the list.`;
  if (typed && !match) return;
  cardChoice.versus[role] = match ? match[1] : null;
  if (match) cardChoice.compare = [];   // one comparison at a time: two players, or one player's seasons
  tip.hidden = true;
  renderYears(); saveCard(); renderCard();
}

function startYears() {
  $("pc-years").addEventListener("click", e => {
    const button = e.target.closest("button[data-season]");
    if (!button) return;
    const season = Number(button.dataset.season), on = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", String(on));
    cardChoice.compare = on ? [...cardChoice.compare, season] : cardChoice.compare.filter(s => s !== season);
    if (on) { cardChoice.versus[role] = null; showVersus(); }   // one comparison at a time
    tip.hidden = true;
    syncCompareMode(); saveCard(); renderCard();
  });
  $("pc-years-clear").addEventListener("click", () => {
    cardChoice.compare = [];
    renderYears(); saveCard(); renderCard();
    $("pc-years").querySelector("button:not(:disabled)")?.focus();
  });
}

// Seasons or players side by side, in a band per split: "all" (the whole-season card), "L" or "R" (the
// rows against one side), "both" (vs L, then vs R) or "three" (all, vs R, vs L). Each band has one column
// per season (or player), so a split reads across the columns and a column reads down.
const COMPARE_BANDS = { all: ["all"], L: ["L"], R: ["R"], both: ["L", "R"], three: ["all", "R", "L"] };

// Qualified percentiles of `rows` (stat -> percentile), for the change badges; `season` names the column.
function qualifiedPercentiles(c, rows, season, ranked = false) {
  const found = new Map();
  for (const i of rows || []) {
    const rank = ranked ? poolRank(i) : { pct: c.percentile[i], qualified: c.qualified[i] === "true" };
    if (rank.qualified && rank.pct !== null) found.set(c.stat[i], rank.pct);
  }
  found.season = season;
  return found;
}

// One column: `col` is { season, player, title }; `prev`, the column to its left when seasons sit side by side.
function compareColumn(col, band, chosen, usage, prev) {
  const kind = spec(), { season, player } = col;
  const heading = `<div class="pc-title">${esc(col.title)}</div>`;
  if (band === "all") {
    const rows = cards.get(season).get(player);
    const previous = prev ? qualifiedPercentiles(cardColumns, cards.get(prev.season).get(prev.player), prev.season, true) : null;
    return drawAs(player, () => `<div>${heading}<div class="table-meta">${cardColumns.pa[rows[0]].toLocaleString()} ${kind.short}, regular season</div>` +
      cardScale() + overallSections(rows, season, chosen, kind.threeOrder, { previous, previousSeason: prev?.season }) +
      (usage ? usageBlock(season, false) : "") + `</div>`);
  }
  const previous = prev ? drawAs(prev.player, () => qualifiedPercentiles(stores[role].splits.columns, splitRows(prev.season, band), prev.season)) : null;
  return drawAs(player, () => {
    const parts = splitParts(season, band, chosen, true, previous);
    const rows = parts.rows ? cardScale() + sectionHeading(kind.splitSection) + parts.rows.join("") + parts.own : "";
    return `<div>${heading}${parts.meta}${rows}${usage ? usageBlock(season, false) : ""}</div>`;
  });
}

// `columns`: [{ season, player, title }], oldest season first; `bySeason` adds the change badges.
function renderSideBySide(heading, columns, view, bySeason) {
  const body = $("pc-body"), kind = spec(), chosen = extrasShown();
  const bands = COMPARE_BANDS[view] || ["all"], hands = bands.filter(b => b !== "all");
  if (hands.length && !stores[role].splits) {
    body.innerHTML = `<div class="status" role="status">Loading the splits…</div>`;
    loadSplits().then(renderCard, e => { body.innerHTML = `<div class="status error">The splits did not load: ${esc(e.message)}</div>`; });
    return;
  }
  let neutral = bands.includes("all") && ownStats().some(d => d.direction === "neutral");
  for (const { season, player } of columns) {
    if (bands.includes("all")) neutral ||= anyNeutral(cardColumns, cards.get(season).get(player), chosen);
    for (const hand of hands) neutral ||= drawAs(player, () => anyNeutral(stores[role].splits.columns, splitRows(season, hand), chosen));
  }
  // pitch usage covers both sides, so it is drawn once: in the whole-season band, else the last band
  const usageBand = bands.includes("all") ? "all" : bands.at(-1);
  const bandTitle = band => band === "all" ? kind.everyone : `vs ${HAND_WORDS[band]} ${kind.opponents}`;
  const html = bands.map(band => {
    const cells = columns.map((col, k) => compareColumn(col, band, chosen, band === usageBand, bySeason ? columns[k - 1] : null)).join("");
    const title = bands.length > 1 ? `<div class="pc-title pc-band">${bandTitle(band)}</div>` : "";
    return `${title}<div class="pc-panels">${cells}</div>`;
  }).join("");
  const against = bands.length === 1 && hands.length ? ` vs ${HAND_WORDS[hands[0]]} ${kind.opponents}` : "";
  const notes = [];
  if (bySeason) notes.push("▲ ▼ Change in percentile points from the season to the left (both seasons qualified)");
  if (bands.includes("all")) notes.push(...kind.overallNotes);
  if (hands.length) notes.push(...kind.splitNotes, kind.unsplitNote);
  const tables = [...(bands.includes("all") ? [kind.table] : []), ...(hands.length ? [kind.splitTable] : [])];
  notes.push(`Hover a row for its detail. Table${tables.length > 1 ? "s" : ""}: ${tables.map(t => `<code>${t}</code>`).join(", ")}`);
  if (html.includes("pu-row")) notes.push(...usageNotes(kind.usageTable));
  if (bands.includes("all") && poolChoice() !== "card") notes.push(poolNote());
  body.innerHTML = `<div class="pc-title">${esc(heading)}${against}</div>` + html + cardKey(neutral, ...notes);
}

function renderCard() {
  if (!cards) return;
  const season = Number($("pc-season").value), kind = spec();
  const rows = cards.get(season).get(chosenPlayer());
  if (!rows) return;
  const c = cardColumns, first = rows[0];
  renderPlayerHead();
  renderPlayerPage();
  if (poolNeedsFacts() && !ppFacts) {
    $("pc-body").innerHTML = ppFactsError ? `<div class="status error">Teams, hands and positions did not load: ${esc(ppFactsError)}</div>`
      : `<div class="status" role="status">Loading each player’s team, hand and position for the ranking pool…</div>`;
    if (!ppFactsError) loadFacts().then(renderCard);
    return;
  }
  const view = TABLES.has(kind.splitTable) ? $("pc-hand").value : "all";
  const years = comparedSeasons(), other = versusPlayer();
  rowSeasons = years.length > 0;
  rowPlayers = other !== null;
  const sideBySide = rowSeasons || rowPlayers;
  $("pc-body").classList.toggle("compare", sideBySide);
  $("pc-body").classList.toggle("both", !sideBySide && view === "both");
  $("pc-body").classList.toggle("three", !sideBySide && view === "three");
  $("pc-body").classList.toggle("spark", !sideBySide && view === "all");
  $("pc-body").classList.toggle("usage", !sideBySide && Boolean(kind.usageTable) && TABLES.has(kind.usageTable));
  if (rowPlayers) {
    const columns = [chosenPlayer(), other].map(player => ({ season, player, title: playerName(player, season) }));
    renderSideBySide(`${season} percentile rankings`, columns, view, false);
    return;
  }
  if (rowSeasons) {
    const columns = years.map(s => ({ season: s, player: chosenPlayer(), title: String(s) }));
    renderSideBySide(`${c.player_name[first]} · percentile rankings by season`, columns, view, true);
    return;
  }
  if (view !== "all") { renderSplits(rows, c.player_name[first], season, view); return; }
  const chosen = extrasShown(), extra = { history: percentileHistory(chosenPlayer()), line: true };
  const neutral = anyNeutral(c, rows, chosen) || ownStats().some(d => d.direction === "neutral");
  // the long batting or pitching rows on the left; everything else, with any pitch usage, on the right
  const others = kind.sections.filter(s => s !== kind.splitSection);
  const left = cardScale() + cardSection(rows, chosen, kind.splitSection, extra);
  const right = cardScale() + overallSections(rows, season, chosen, others, extra) + usageBlock(season);
  const notes = [...kind.overallNotes, "The small line on each row: its percentile in every season the player has a card in (the dot is this season)"];
  if (poolChoice() !== "card") notes.push(poolNote());
  $("pc-body").innerHTML = `<div class="pc-title">${esc(c.player_name[first])} · ${season} percentile rankings</div>` +
    `<div class="table-meta">${c.pa[first].toLocaleString()} ${kind.count}, regular season</div>` +
    `<div class="pc-columns"><div>${left}</div><div>${right}</div></div>` +
    cardKey(neutral, ...notes, `Hover a row for its detail. Table: <code>${kind.table}</code>`);
}

// stat -> [{ season, pct }] over every season the player has a card in, oldest first (in the chosen pool).
function percentileHistory(player) {
  const history = new Map();
  for (const season of playerSeasons(player)) {
    for (const i of cards.get(season).get(player)) {
      const { pct } = poolRank(i);
      if (!history.has(cardColumns.stat[i])) history.set(cardColumns.stat[i], []);
      history.get(cardColumns.stat[i]).push({ season, pct });
    }
  }
  return history;
}

const playerSeasons = player => [...cards.keys()].filter(s => cards.get(s).has(player)).sort((a, b) => a - b);

function renderExtras() {
  const c = cardColumns;
  const [rows] = cards.get(Number($("pc-season").value)).values();
  const chosen = extrasShown();
  $("pc-extras").innerHTML = rows.filter(i => c.shown_by_default[i] !== "true").map(i =>
    `<label class="check"><input type="checkbox" value="${esc(c.stat[i])}"${chosen.has(c.stat[i]) ? " checked" : ""}>${esc(c.stat[i])}</label>`).join("");
}

function chooseSeason() {
  const season = Number($("pc-season").value);
  const labels = cardLabels(season);
  $("pc-players").innerHTML = [...labels.keys()].sort((a, b) => a.localeCompare(b)).map(n => `<option value="${esc(n)}"></option>`).join("");
  if (!cards.get(season).has(chosenPlayer())) cardChoice[spec().choice] = bestPlayer(season);
  $("pc-player").value = [...labels].find(([, id]) => id === chosenPlayer())[0];
  showVersus();
  renderYears(); saveCard(); renderCard();
}

function saveCard() {
  cardChoice.season = Number($("pc-season").value);
  cardChoice[comparing ? "compareView" : "view"] = $("pc-hand").value;
  cardChoice.role = role;
  const added = cardItems(cardChoice);
  if (sameJson(added, localCardStats()) || writeShared("card-statistics", added)) writeJson(CARD_KEY, cardChoice);
  const address = cardAddress();
  if (location.hash !== address && tabs.isOpen("card")) history.replaceState(null, "", address);
}

/** Statistics another tab or port added or removed: new own statistics are run, and the card is drawn again. */
function showSharedCardStats(stats) {
  const before = new Set(CARD_STAT_KEYS.filter(k => k.endsWith("ustom")).flatMap(k => cardChoice[k].map(d => d.id)));
  Object.assign(cardChoice, stats);
  writeJson(CARD_KEY, cardChoice);
  const now = new Set();
  for (const [name, kind] of Object.entries(ROLES)) {
    for (const def of cardChoice[kind.customKey]) {
      now.add(def.id);
      if (before.has(def.id) || !stores[name].cards) continue;   // a card not loaded yet runs its own when it loads
      queueCustom(def, name).then(result => customResults.set(def.id, result), e => customResults.set(def.id, { error: queryError(e, def.sql) }))
        .then(renderCard);
    }
  }
  for (const id of before) if (!now.has(id)) customResults.delete(id);
  if (cards) { renderExtras(); renderCard(); }
}

function choosePlayer() {
  const season = Number($("pc-season").value), typed = $("pc-player").value.trim().toLowerCase();
  const match = [...cardLabels(season)].find(([label]) => label.toLowerCase() === typed);
  const status = $("pc-status");
  status.hidden = Boolean(match) || !typed;
  status.textContent = match || !typed ? "" : `No ${spec().noun} named “${$("pc-player").value}” in ${season}: pick a name from the list.`;
  if (match) { cardChoice[spec().choice] = match[1]; showVersus(); renderYears(); saveCard(); renderCard(); }
}

// ---------------------------------------------------------------- your own statistics
// The same ranking as src.players.batter_card.percentile_against: the share of the pool a value
// beats, ties counting half, from 1 to 100.
function percentileAgainst(value, pool, lower) {
  if (!pool.length) return null;
  const firstNot = test => { let lo = 0, hi = pool.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (test(pool[mid])) lo = mid + 1; else hi = mid; } return lo; };
  let share = (firstNot(v => v < value) + firstNot(v => v <= value)) / (2 * pool.length);
  if (lower) share = 1 - share;
  return Math.min(100, Math.max(1, Math.floor(100 * share + 0.5)));
}

function formatStat(value, decimals) {
  let text = value.toFixed(decimals);
  // an exact tie (31.25) rounds to the even digit, as the table's Python formatting does
  const exact = Math.abs(value).toFixed(60), end = exact.indexOf(".") + 1 + decimals;
  const kept = exact.slice(0, decimals ? end : end - 1);
  if (/^50*$/.test(exact.slice(end)) && Number(kept.at(-1)) % 2 === 0) text = (value < 0 ? "-" : "") + kept;
  if (Number(text) === 0) text = text.replace(/^-/, "");
  return decimals === 3 ? text.replace(/^(-?)0\./, "$1.") : text;
}

// Runs a definition's query and ranks each season's values against its qualified players (those
// who qualify on the card's `poolStat`, as the table's rate statistics do).
async function computeCustom(def, kind) {
  const { noun, poolStat } = ROLES[kind];
  const sql = def.sql.trim().replace(/;\s*$/, "");
  await ensureTables(referencedTables(sql));
  const { conn } = await duckdb();
  // describing the query first reports its own errors, with its own line numbers
  const names = new Set((await conn.query(`DESCRIBE\n${sql}\n`)).toArray().map(r => String(r.column_name).toLowerCase()));
  if (!["season", "player_id", "value"].every(n => names.has(n))) {
    throw new Error("The query must return three columns named season, player_id and value.");
  }
  const arrow = await conn.query(`SELECT CAST(season AS INTEGER) AS season, CAST(player_id AS BIGINT) AS player_id, CAST(value AS DOUBLE) AS value FROM (\n${sql}\n) AS custom`);
  const column = name => Array.from(arrow.getChild(name), v => v === null ? null : Number(v));
  const season = column("season"), player = column("player_id"), value = column("value");
  const { cards: onCard, columns: c } = stores[kind];
  const values = new Map(), seen = new Set();
  for (let i = 0; i < arrow.numRows; i++) {
    const players = onCard.get(season[i]);
    if (!players || !players.has(player[i])) continue;
    const key = `${season[i]}|${player[i]}`;
    if (seen.has(key)) throw new Error(`The query returns more than one row for player ${player[i]} in ${season[i]}: group by season and player_id.`);
    seen.add(key);
    if (!Number.isFinite(value[i])) continue;
    if (!values.has(season[i])) values.set(season[i], new Map());
    values.get(season[i]).set(player[i], value[i]);
  }
  if (!values.size) throw new Error(`No row matches a ${noun} and season on the card (player_id must be the MLB id).`);
  const seasons = new Map();
  let matched = 0, carded = 0;
  for (const [year, players] of values) {
    const qualified = new Set();
    for (const [id, rows] of onCard.get(year)) {
      if (rows.some(i => c.stat[i] === poolStat && c.qualified[i] === "true")) qualified.add(id);
    }
    carded += onCard.get(year).size;
    const pool = [...players].filter(([id]) => qualified.has(id)).map(([, v]) => v).sort((a, b) => a - b);
    const ranked = new Map();
    for (const [id, v] of players) {
      const pct = percentileAgainst(v, pool, def.direction === "lower");
      ranked.set(id, { value: formatStat(v, def.decimals), pct, qualified: pct !== null && qualified.has(id) });
      matched++;
    }
    seasons.set(year, ranked);
  }
  return { seasons, matched, carded };
}

function queueCustom(def, kind) {
  const run = customQueue.then(() => computeCustom(def, kind));
  customQueue = run.catch(() => {});
  return run;
}

function columnsOf(table) {
  const { idColumns } = spec();
  const names = new Set(table.columns.map(c => c.name));
  const id = idColumns.find(n => names.has(n));
  const values = table.columns.filter(c => c.role === "numeric" && !idColumns.includes(c.name) && !["season", "game_pk", "team_id"].includes(c.name));
  return { id, values, hasStart: names.has("game_start"), usable: Boolean(id) && names.has("season") && values.length > 0 };
}

function fillTemplateColumns() {
  const { values, hasStart } = columnsOf(TABLES.get($("pc-t-table").value));
  $("pc-t-column").innerHTML = values.map(c => `<option value="${esc(c.name)}">${esc(c.name)}</option>`).join("");
  $("pc-t-agg").innerHTML = Object.entries(AGGREGATES).filter(([k]) => k !== "last" || hasStart).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
  describeTemplateColumn();
}

function describeTemplateColumn() {
  $("pc-t-def").textContent = defOf($("pc-t-column").value, $("pc-t-table").value);
}

function writeTemplate() {
  const table = $("pc-t-table").value, column = $("pc-t-column").value, agg = $("pc-t-agg").value;
  if (!column || !agg) return;
  const [schema, name] = table.split(".");
  const { id } = columnsOf(TABLES.get(table));
  const value = agg === "last" ? `arg_max(${q(column)}, game_start)` : `${agg}(${q(column)})`;
  setSql("pc-sql", `-- ${AGGREGATES[agg]} of ${column} per ${spec().noun} and season\nSELECT season, ${q(id)} AS player_id, ${value} AS value\nFROM ${schema}.${q(name)}\nGROUP BY ALL`);
  if (!$("pc-label").value.trim()) $("pc-label").value = column;
}

async function addCustom(event) {
  event.preventDefault();
  const status = $("pc-form-status"), button = $("pc-add-button");
  const kind = role, { customKey, noun } = ROLES[kind];
  const def = {
    id: `${kind}-${Date.now().toString(36)}-${cardChoice[customKey].length}`,
    label: $("pc-label").value.trim(), sql: $("pc-sql").value, direction: $("pc-direction").value,
    decimals: Math.min(4, Math.max(0, Math.round(Number($("pc-decimals").value) || 0))),
  };
  const [anyCard] = cards.values().next().value.values();
  const taken = new Set([...anyCard.map(i => cardColumns.stat[i]), ...cardChoice[customKey].map(d => d.label)]);
  status.classList.add("error");
  if (!def.label || !def.sql.trim()) { status.textContent = "Give the statistic a name and a query."; return; }
  if (taken.has(def.label)) { status.textContent = `The card already has a statistic named “${def.label}”.`; return; }
  status.classList.remove("error");
  status.textContent = duck ? "Running…" : "Starting DuckDB (the first run downloads its engine, about 35 MB)…";
  button.disabled = true;
  try {
    const result = await queueCustom(def, kind);
    customResults.set(def.id, result);
    cardChoice[customKey].push(def);
    saveCard(); renderCard();
    // a table of the other kind still matches the few who both bat and pitch (about a fifth before 2022)
    const few = result.matched < 0.3 * result.carded;
    status.textContent = `Added “${def.label}”: ${result.matched.toLocaleString()} ${noun}-seasons matched.` +
      (few ? ` That is under 30% of the ${noun}s in those seasons: check that the query’s player_id is a ${noun}’s.` : "");
    $("pc-label").value = "";
  } catch (e) {
    status.classList.add("error");
    status.textContent = queryError(e, def.sql);
  } finally {
    button.disabled = false;
  }
}

function removeStatistic(key) {
  const [kind, ...rest] = key.split(":"), name = rest.join(":");
  const { extrasKey, customKey } = spec();
  if (kind === "extra") cardChoice[extrasKey] = cardChoice[extrasKey].filter(s => s !== name);
  else {
    const def = cardChoice[customKey].find(d => d.id === name);
    if (def) { $("pc-label").value = def.label; setSql("pc-sql", def.sql); $("pc-direction").value = def.direction; $("pc-decimals").value = def.decimals; }
    cardChoice[customKey] = cardChoice[customKey].filter(d => d.id !== name);
    customResults.delete(name);
  }
  tip.hidden = true;
  saveCard(); renderExtras(); renderCard();
}

// The form's tables, wording and empty fields for the card now showing.
function fillForm() {
  const { noun, kind, hint, otherTables, defaultTable } = spec();
  const tables = DATA.tables.filter(t => !otherTables.test(t.table) && columnsOf(t).usable);
  $("pc-t-table").innerHTML = tables.map(t => `<option value="${esc(t.table)}">${esc(t.table)}</option>`).join("");
  if (tables.some(t => t.table === defaultTable)) $("pc-t-table").value = defaultTable;
  fillTemplateColumns();
  $("pc-extras-title").textContent = `Ready-made ${kind} statistics`;
  $("pc-hint").textContent = `A DuckDB query on the snapshot that returns season, player_id (MLB id) and value, one row per ${noun} and season. ` +
    `It is ranked against the season’s qualified ${noun}s. Pitch-level tables are not in the snapshot. Start from a column, or write the query yourself.${hint}`;
  setSqlHint("pc-sql", `SELECT season, … AS player_id, … AS value FROM ${defaultTable} GROUP BY ALL`);
  $("pc-label").value = ""; setSql("pc-sql", ""); $("pc-form-status").textContent = "";
}

function startForm() {
  $("pc-t-table").addEventListener("change", fillTemplateColumns);
  $("pc-t-column").addEventListener("change", describeTemplateColumn);
  $("pc-t-write").addEventListener("click", writeTemplate);
  $("pc-form").addEventListener("submit", addCustom);
  $("pc-extras").addEventListener("change", e => {
    const chosen = extrasShown();
    if (e.target.checked) chosen.add(e.target.value); else chosen.delete(e.target.value);
    cardChoice[spec().extrasKey] = [...chosen];
    saveCard(); renderCard();
  });
  $("pc-body").addEventListener("click", e => {
    const b = e.target.closest("button[data-remove]");
    if (b) removeStatistic(b.dataset.remove);
  });
}

// Reads one role's card table once: season -> Map(player id -> row indices in card order).
function loadRole(name) {
  const store = stores[name];
  store.load ||= (async () => {
    const meta = TABLES.get(ROLES[name].table);
    const columns = await loadColumns(meta, CARD_COLUMNS);
    const bySeason = new Map();
    for (let i = 0; i < meta.rows; i++) {
      const season = columns.season[i], id = columns.player_id[i];
      if (!bySeason.has(season)) bySeason.set(season, new Map());
      const players = bySeason.get(season);
      if (!players.has(id)) players.set(id, []);
      players.get(id).push(i);
    }
    for (const players of bySeason.values()) for (const rows of players.values()) rows.sort((a, b) => columns.stat_order[a] - columns.stat_order[b]);
    store.columns = columns; store.cards = bySeason;
    for (const def of cardChoice[ROLES[name].customKey]) {   // saved statistics: their queries run again
      queueCustom(def, name).then(result => customResults.set(def.id, result), e => customResults.set(def.id, { error: queryError(e, def.sql) }))
        .then(renderCard);
    }
  })().catch(e => { store.load = null; throw e; });
  return store.load;
}

// Comparing seasons lists everyone first, and keeps its choice apart from the one-season view's.
function splitOptions() {
  const { everyone, side } = spec();
  comparing = sideBySide();
  const options = comparing ? [["all", everyone], ["L", `vs L${side}`], ["R", `vs R${side}`], ["both", `vs L${side} and vs R${side}`], ["three", `All, vs R${side}, vs L${side}`]]
    : [["three", `All, vs R${side}, vs L${side}`], ["all", everyone], ["L", `vs L${side}`], ["R", `vs R${side}`], ["both", `vs L${side} and vs R${side}`]];
  const saved = comparing ? cardChoice.compareView : cardChoice.view;
  $("pc-hand").innerHTML = options.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  $("pc-hand").value = options.some(([v]) => v === saved) ? saved : options[0][0];
}

async function showRole(name) {
  $("pc-status").hidden = false;
  $("pc-status").className = "status";
  $("pc-status").textContent = "Loading the cards…";
  try {
    await loadRole(name);
    if ($("pc-role").value !== name) return;   // switched again while this one loaded
    role = name;
    cards = stores[name].cards; cardColumns = stores[name].columns;
    const seasons = [...cards.keys()].sort((a, b) => b - a);
    let season = Number($("pc-season").value) || cardChoice.season;
    if (linked) {   // an address naming a player: their season, else their latest
      const id = linked.player;
      linked = null;
      if (seasons.some(s => cards.get(s).has(id))) {
        cardChoice[spec().choice] = id;
        if (!cards.get(season)?.has(id)) season = seasons.find(s => cards.get(s).has(id));
      }
    }
    $("pc-season").innerHTML = seasons.map(s => `<option value="${s}">${s}</option>`).join("");
    $("pc-season").value = cards.has(season) ? season : seasons[0];
    $("pc-player-label").textContent = spec().label;
    $("pc-hand-field").hidden = !TABLES.has(spec().splitTable);
    $("pc-pool").innerHTML = POOLS[name].map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
    $("pc-pool").value = poolChoice();
    splitOptions();
    fillForm();
    $("pc-add").hidden = false;
    $("pc-status").hidden = true;
    chooseSeason();
    renderExtras();
  } catch (e) {
    $("pc-status").hidden = false;
    $("pc-status").textContent = `The cards did not load: ${e.message}`;
    $("pc-status").className = "status error";
  }
}

async function startCard() {
  const available = Object.keys(ROLES).filter(name => TABLES.has(ROLES[name].table));
  if (!available.length) return;
  $("player-card").hidden = false;
  linked = readAddress();
  if (linked?.panel) cardChoice.tab = linked.panel;
  const wanted = linked?.role ?? cardChoice.role;
  const first = available.includes(wanted) ? wanted : available[0];
  $("pc-role-field").hidden = available.length < 2;
  $("pc-role").value = first;
  $("pc-role").addEventListener("change", e => { tip.hidden = true; showRole(e.target.value); });
  $("pc-season").addEventListener("change", () => { chooseSeason(); renderExtras(); });
  $("pc-hand").addEventListener("change", () => { tip.hidden = true; saveCard(); renderCard(); });
  $("pc-player").addEventListener("change", choosePlayer);
  $("pc-player").addEventListener("focus", () => $("pc-player").select());
  $("pc-other").addEventListener("change", chooseVersus);
  $("pc-other").addEventListener("focus", () => $("pc-other").select());
  $("pc-pool").addEventListener("change", e => { cardChoice.pool[role] = e.target.value; tip.hidden = true; saveCard(); renderCard(); });
  window.addEventListener("hashchange", followAddress);
  startYears();
  startForm();
  startPlayerPage();
  await showRole(first);
}

function setSqlHint(id, text) {
  $(id).placeholder = text;
  const editor = sqlEditors.get(id);
  if (editor) editor.view.dispatch({ effects: editor.hint.reconfigure(editor.placeholder(text)) });
}

function showRowTip(row) {
  tip.innerHTML = `<b>${esc(row.dataset.tipTitle)}</b><br>${esc(row.dataset.tip)}`;
  tip.hidden = false;
}
$("pc-body").addEventListener("mouseover", e => {
  const row = e.target.closest("[data-tip]");
  if (row) { showRowTip(row); placeTip(e); } else tip.hidden = true;
});
$("pc-body").addEventListener("mouseleave", () => { tip.hidden = true; });
$("pc-body").addEventListener("focusin", e => {
  const row = e.target.closest("[data-tip]"); if (!row) return;
  showRowTip(row);
  const box = row.getBoundingClientRect();
  placeTip({ clientX: box.left + 160, clientY: box.bottom - 10 });
});
$("pc-body").addEventListener("focusout", () => { tip.hidden = true; });
