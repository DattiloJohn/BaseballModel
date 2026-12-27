/* The rest of the panels under the card: tunnels, sequencing, fatigue, spin axis, swing timing and the framing map. */
// ================================================================ canvas features: end

const PANEL_DRAW = {
  grid: { draw: drawCareerGrid }, similar: { draw: drawSimilar }, form: { draw: drawForm, slow: "Loading…" }, log: { draw: drawLog, slow: "Loading…" },
  arsenal: { draw: drawArsenal, slow: "Loading…" }, movement: { draw: drawMovement, slow: "Loading…" }, release: { draw: drawRelease, slow: "Loading…" },
  spray: { draw: drawSpray, slow: "Loading…" }, zones: { draw: drawZones, slow: "Loading…" }, bat: { draw: drawBat, slow: "Loading…" },
  counts: { draw: drawCounts, slow: "Loading…" }, order: { draw: drawOrder, slow: "Loading…" }, situations: { draw: drawSituations, slow: "Loading…" },
  stuff: { draw: drawStuff, slow: "Loading…" }, decisions: { draw: drawDecisions, slow: "Loading…" }, defence: { draw: drawDefence, slow: "Loading…" },
  tunnels: { draw: drawTunnels, slow: "Loading…" }, sequencing: { draw: drawSequencing, slow: "Loading…" }, drift: { draw: drawDrift, slow: "Loading…" },
  fatigue: { draw: drawFatigue, slow: "Loading…" }, spin: { draw: drawSpinAxis, slow: "Loading…" }, timing: { draw: drawTiming, slow: "Loading…" },
  framing: { draw: drawFramingMap, slow: "Loading…" },
  flight: { draw: drawFlight, slow: "Loading…" }, pitchmap: { draw: drawPitchMap, slow: "Loading…" },   // canvas features
};

// ---- shared by the game views and the newer player panels: the plate plane, pitch flight and heat grids
// From 2026 Statcast measures plate_x/plate_z at the middle of home plate, not the front (README §9 gap 19). Views that
// plot a physical position move 2026 pitches back to the front along each pitch's own flight, as
// src/statcast/pitch_trajectory.py does; views relative to the batter's zone keep the stored values, the season's own rule.
const PLATE = { reference: 50, front: 1.417, middle: 8.5 / 12, firstMiddle: 2026, commit: 23.8 };
const flightTimeSql = (a, distance) => `((-${a}.vy0 - sqrt(greatest(${a}.vy0 * ${a}.vy0 - 2 * ${a}.ay * (${PLATE.reference} - (${distance})), 0))) / ${a}.ay)`;
const displacementSql = (a, axis, distance) => { const t = flightTimeSql(a, distance); return `(${a}.v${axis}0 * ${t} + ${a}.a${axis} * ${t} * ${t} / 2)`; };
const plateAtFront = (a, axis) => `(CASE WHEN ${a}.game_year >= ${PLATE.firstMiddle} THEN ${a}.plate_${axis} + (${displacementSql(a, axis, PLATE.front)} - ` +
  `${displacementSql(a, axis, PLATE.middle)}) ELSE ${a}.plate_${axis} END)`;
const TAKE_SQL = "description IN ('called_strike', 'ball', 'blocked_ball')";
const binSql = (expr, origin, step) => `CAST(floor(((${expr}) - (${origin})) / ${step}) AS INTEGER)`;

/** A pitch's flight from release to the front of the plate (constant acceleration, anchored at the release point as
    src/pitch_metrics/pitch_tunnel.py does): points {y, x, z} in feet, y measured from the plate. */
function flightPath(p, steps = 40) {
  if (![p.rx, p.ry, p.rz, p.vx0, p.vy0, p.vz0, p.ax, p.ay, p.az].every(isNum) || !p.ay) return null;
  const time = y => (-p.vy0 - Math.sqrt(Math.max(p.vy0 * p.vy0 - 2 * p.ay * (PLATE.reference - y), 0))) / p.ay;
  const move = (v, a, t) => v * t + a * t * t / 2;
  const tr = time(p.ry), x0 = p.rx - move(p.vx0, p.ax, tr), z0 = p.rz - move(p.vz0, p.az, tr);
  return Array.from({ length: steps + 1 }, (_, k) => {
    const y = p.ry + (PLATE.front - p.ry) * k / steps, t = time(y);
    return { y, x: x0 + move(p.vx0, p.ax, t), z: z0 + move(p.vz0, p.az, t), t: t - tr };   // t: seconds since release
  });
}
const FLIGHT_KEYS = ["rx", "ry", "rz", "vx0", "vy0", "vz0", "ax", "ay", "az"];
const meanShape = list => Object.fromEntries(FLIGHT_KEYS.map(k => { const v = list.map(r => r[k]).filter(isNum); return [k, v.length ? v.reduce((s, x) => s + x, 0) / v.length : null]; }));

/** Side and top views of pitch flights as two Chart.js charts (`paths`: [{label, color, points}]). */
function flightCharts(paths, ids, mark = null) {
  const marker = (lo, hi) => mark ? [{ label: "", data: [{ x: mark, y: lo }, { x: mark, y: hi }], borderColor: token("--muted"), borderDash: [4, 4], borderWidth: 1, pointRadius: 0 }] : [];
  const sets = key => paths.map(p => ({ label: p.label, data: p.points.map(q => ({ x: q.y, y: q[key] })), borderColor: p.color, backgroundColor: p.color, borderWidth: 2, pointRadius: 0, showLine: true }));
  const options = (title, extra) => chartOptions(axis("Feet from the front of home plate", { reverse: true, min: 0, max: 56 }), axis(title, extra));
  panelChart({ type: "scatter", data: { datasets: [...sets("z"), ...marker(0, 7)] }, options: options("Height (ft)", { min: 0, max: 7 }) }, ids[0]);
  panelChart({ type: "scatter", data: { datasets: [...sets("x"), ...marker(-3, 3)] }, options: options("Across (ft), catcher’s view: + toward first base", { min: -3, max: 3 }) }, ids[1]);
}

/** An SVG heat grid. `cell(ix, iz)` gives {value, n, tip} or null; iz = 0 is the bottom row. `scale` is "seq" (redder =
    higher) or "div" (red above zero, blue below). `outline(ix, iz)` frames a cell; `box` draws a rectangle in grid units. */
function heatSvg({ nx, nz, cell, xTick, zTick, xTitle, zTitle, scale = "seq", format = v => fixed(v, 2), outline = () => false, box = null, size = 22 }) {
  const padL = 48, padB = 40, width = nx * size + padL + 8, height = nz * size + padB + 6;
  const cells = [];
  for (let iz = 0; iz < nz; iz++) for (let ix = 0; ix < nx; ix++) { const c = cell(ix, iz); if (c) cells.push({ ix, iz, ...c }); }
  const values = cells.map(c => c.value).filter(isNum);
  const lo = values.length ? Math.min(...values) : 0, hi = values.length ? Math.max(...values) : 0, edge = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
  const fill = v => {
    if (!isNum(v)) return "var(--wash)";
    if (scale === "div") return `color-mix(in srgb, var(${v >= 0 ? "--pc-high" : "--pc-low"}) ${Math.round(90 * Math.abs(v) / edge)}%, var(--surface))`;
    return `color-mix(in srgb, var(--pc-high) ${Math.round(8 + 82 * (hi > lo ? (v - lo) / (hi - lo) : 0))}%, var(--surface))`;
  };
  const gx = ix => padL + ix * size, gz = iz => (nz - iz) * size + 4;
  const rects = cells.map(c => `<rect x="${gx(c.ix)}" y="${gz(c.iz + 1)}" width="${size - 1.5}" height="${size - 1.5}" rx="2" fill="${fill(c.value)}"><title>${esc(c.tip)}</title></rect>`).join("");
  const frames = cells.filter(c => outline(c.ix, c.iz)).map(c => `<rect class="frame" x="${gx(c.ix) - 0.5}" y="${gz(c.iz + 1) - 0.5}" width="${size - 0.5}" height="${size - 0.5}"/>`).join("");
  const plate = box ? `<rect class="plate" x="${gx(box.x0)}" y="${gz(box.z1)}" width="${(box.x1 - box.x0) * size}" height="${(box.z1 - box.z0) * size}"/>` : "";
  const xt = Array.from({ length: nx + 1 }, (_, ix) => xTick(ix)).map((t, ix) => t === null ? "" : `<text x="${gx(ix)}" y="${nz * size + 18}" text-anchor="middle">${esc(t)}</text>`).join("");
  const zt = Array.from({ length: nz + 1 }, (_, iz) => zTick(iz)).map((t, iz) => t === null ? "" : `<text x="${padL - 5}" y="${gz(iz) + 4}" text-anchor="end">${esc(t)}</text>`).join("");
  const key = values.length ? (scale === "div" ? `<text x="${padL}" y="${height - 4}">blue −${format(edge)}</text><text x="${padL + nx * size}" y="${height - 4}" text-anchor="end">red +${format(edge)}</text>`
    : `<text x="${padL}" y="${height - 4}">${esc(format(lo))}</text><text x="${padL + nx * size}" y="${height - 4}" text-anchor="end">${esc(format(hi))}</text><text x="${padL + nx * size / 2}" y="${height - 4}" text-anchor="middle">redder = higher</text>`) : "";
  const titles = `<text x="${padL + nx * size / 2}" y="${nz * size + 31}" text-anchor="middle" class="title">${esc(xTitle)}</text>` +
    `<text transform="translate(11 ${gz(nz / 2)}) rotate(-90)" text-anchor="middle" class="title">${esc(zTitle)}</text>`;
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(`${zTitle} by ${xTitle}`)}">${rects}${frames}${plate}${xt}${zt}${titles}${key}</svg>`;
}

/** The location grid shared by the zone maps: across −1.5 to 1.5 ft in 3-inch columns; height in feet (at the front of
    the plate) or as a share of the batter's zone (the season's own definition). */
function zoneGrid(height) {
  const feet = height !== "zone";
  return { feet, nx: 12, x0: -1.5, xs: 0.25, nz: 16, z0: feet ? 0.5 : -0.5, zs: feet ? 0.25 : 0.125,
    xSql: a => feet ? plateAtFront(a, "x") : `${a}.plate_x`,
    zSql: a => feet ? plateAtFront(a, "z") : `(${a}.plate_z - ${a}.sz_bot) / nullif(${a}.sz_top - ${a}.sz_bot, 0)`,
    zTitle: feet ? "Height at the front of the plate (ft)" : "Share of the batter’s zone (0 bottom, 1 top)",
    zTick(iz) { const z = this.z0 + iz * this.zs; return Math.abs(z - Math.round(feet ? z : z * 2) / (feet ? 1 : 2)) < 1e-9 ? (feet ? `${z}` : z.toFixed(1)) : null; },
    xTick(ix) { const x = this.x0 + ix * this.xs; return Math.abs(x * 2 - Math.round(x * 2)) < 1e-9 ? `${x}` : null; },
    box(top = 3.4, bottom = 1.6) {
      const ux = x => (x - this.x0) / this.xs, uz = z => (z - this.z0) / this.zs;
      return { x0: ux(-17 / 24), x1: ux(17 / 24), z0: uz(feet ? bottom : 0), z1: uz(feet ? top : 1) };
    } };
}
const HEIGHT_OPTIONS = [["feet", "Feet, at the front of the plate"], ["zone", "Share of the batter’s zone"]];
// ================================================================ more player panels (ideas 25, 26, 30, 35–38)
// ---- tunnels: two pitch types' average flights to the commit point, and the project's tunnel scores by start
async function drawTunnels(ctx) {
  const rows = await needPitches(ctx, "tunnel picture");
  if (!rows) return;
  const types = [...groupBy(rows.filter(r => r.pitch_type && isNum(r.vy0)), r => r.pitch_type)].filter(([, l]) => l.length >= 30).sort((a, b) => b[1].length - a[1].length);
  if (types.length < 2) { setBody(ctx, `<div class="status">${esc(ctx.name)} threw fewer than two pitch types 30 times in ${ctx.season}.</div>`); return; }
  const options = types.map(([t, l]) => [t, `${l[0].pitch_name || t} (${l.length})`]);
  const pick = (name, fallback) => types.some(([t]) => t === ppOption(name, fallback)) ? ppOption(name, fallback) : fallback;
  const a = pick("tunnel.a", types[0][0]), b = pick("tunnel.b", types[1][0] === a ? types[0][0] : types[1][0]);
  setControls(ctx, optionField("tunnel.a", "Pitch", options, types[0][0]) + optionField("tunnel.b", "Against", options, b));
  const shape = type => flightPath(meanShape(types.find(([t]) => t === type)[1]), 80);
  const pa = shape(a), pb = shape(b), gap = pa.map((p, k) => ({ y: p.y, d: Math.hypot(p.x - pb[k].x, p.z - pb[k].z) * 12 }));
  const at = y => gap.reduce((best, g) => Math.abs(g.y - y) < Math.abs(best.y - y) ? g : best, gap[0]);
  const scores = TABLES.has("gold.pitch_tunnel_game") ? await snapshotRows(`SELECT strftime(game_date, '%Y-%m-%d') AS date, overall_tunnel_score, best_pair, best_tunnel_score, overall_tunnel_pctl
FROM gold.pitch_tunnel_game WHERE pitcher_id = ${ctx.id} AND season = ${ctx.season} ORDER BY game_date`) : [];
  const name = t => types.find(([x]) => x === t)[1][0].pitch_name || t;
  const table = scores.length ? `<details class="gt-more"><summary>The project’s tunnel score by start (${scores.length})</summary>` +
    dataTable([["Date"], ["Tunnel score", true], ["Percentile", true], ["Best pair"], ["Its score", true]], scores.map(s => [s.date, fixed(s.overall_tunnel_score, 2), fixed(s.overall_tunnel_pctl, 0), esc(s.best_pair || "—"), fixed(s.best_tunnel_score, 2)])) + `</details>` : "";
  if (!setBody(ctx, `<p>${esc(name(a))} and ${esc(name(b))} are ${fixed(at(PLATE.commit).d, 1)} inches apart at the commit point (${PLATE.commit} ft) and ${fixed(gap.at(-1).d, 1)} inches apart at the plate.</p>` +
    `<div class="pp-two"><div>${panelHolder(false, "Average flights from the side", "pp-canvas")}</div><div>${panelHolder(false, "Average flights from above", "pp-canvas-2")}</div></div>` + table +
    notes("Each pitch type’s season-average flight (its mean release point, velocity and acceleration), from release to the front of the plate, solved as <code>src/pitch_metrics/pitch_tunnel.py</code> does. The dashed line is the hitter’s commit point, about 170 ms before the plate.",
      "Tunnel scores: <code>gold.pitch_tunnel_game</code>, a start’s own value (dropped from the V2 model). Table: <code>silver.pitches</code>"))) return;
  flightCharts([{ label: name(a), color: PITCH_COLORS[a] || token("--s1"), points: pa }, { label: name(b), color: PITCH_COLORS[b] || token("--s2"), points: pb }], ["pp-canvas", "pp-canvas-2"], PLATE.commit);
}

// ---- sequencing: what follows what within a plate appearance
async function drawSequencing(ctx) {
  const rows = await needPitches(ctx, "sequencing");
  if (!rows) return;
  const count = ppOption("seq.count", "all"), side = ppOption("seq.side", "all");
  setControls(ctx, optionField("seq.count", "Count of the next pitch", COUNT_FILTERS.map(([k, t]) => [k, t.replace("Hitter", "Batter")]), "all") +
    optionField("seq.side", "Batter", [["all", "Either side"], ["L", "Left"], ["R", "Right"]], "all"));
  const usable = rows.filter(r => r.pitch_type && !NOT_PITCHES.has(r.description));
  const types = [...groupBy(usable, r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length).map(([t]) => t);
  const pairs = [];
  for (const [, list] of groupBy(usable, r => `${r.game_pk}|${r.ab}`)) {
    list.forEach((r, k) => { if ((side === "all" || r.stand === side) && countMatches(count, r)) pairs.push([k ? list[k - 1].pitch_type : "first", r.pitch_type]); });
  }
  const from = ["first", ...types], total = from.map(p => pairs.filter(x => x[0] === p).length);
  const body = from.map((p, i) => `<tr><th scope="row">${p === "first" ? "First pitch" : `${pitchChip(p)}${esc(p)}`}</th><td class="num">${total[i]}</td>` + types.map(t => {
    const share = ratio(pairs.filter(x => x[0] === p && x[1] === t).length, total[i]);
    return `<td${share ? ` class="cell" style="--heat:${Math.round(8 + 82 * share)}%"` : ""}>${share ? `${pct1(share)}%` : ""}</td>`;
  }).join("") + `</tr>`).join("");
  setBody(ctx, `<div class="table-wrap"><table class="data pp-counts"><thead><tr><th>After</th><th class="num">Pitches</th>${types.map(t => `<th class="num">${pitchChip(t)}${esc(t)}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>` +
    notes(`Each row: the pitch before (or the plate appearance’s first pitch); each column: the share of what came next, redder for more. ${pairs.length.toLocaleString()} pitches in ${ctx.season}.`,
      "Pairs stay inside one plate appearance, the same previous-pitch link as <code>gold.pitch_sequence</code>’s <code>prev1</code>; counted here from <code>silver.pitches</code>, which reads far less than that 472 MB table."));
}

// ---- pitch-label drift: a pitch's share and shape month by month, with flags for a new, dropped or relabelled pitch
async function drawDrift(ctx) {
  const rows = await needPitches(ctx, "label drift");
  if (!rows) return;
  const usable = rows.filter(r => r.pitch_type && !NOT_PITCHES.has(r.description)), months = [...new Set(usable.map(r => r.date.slice(0, 7)))].sort();
  const byMonth = groupBy(usable, r => r.date.slice(0, 7)), types = [...groupBy(usable, r => r.pitch_type)].sort((a, b) => b[1].length - a[1].length);
  const mean = (list, k) => { const v = list.map(r => r[k]).filter(isNum); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
  const half = Math.ceil(usable.length / 2), early = usable.slice(0, half), late = usable.slice(half);
  const flags = [];
  for (const [t, list] of types) {
    const share = list.length / usable.length, e = early.filter(r => r.pitch_type === t).length / (early.length || 1), l = late.filter(r => r.pitch_type === t).length / (late.length || 1);
    if (share < 0.03 && Math.max(e, l) < 0.05) continue;
    const first = list[0].date.slice(0, 7), last = list.at(-1).date.slice(0, 7), label = list[0].pitch_name || t;
    if (first > months[0]) flags.push(`${label} first appears in ${first}.`);
    if (last < months.at(-1)) flags.push(`${label} is last thrown in ${last}.`);
    if (Math.abs(l - e) >= 0.1) flags.push(`${label}: ${pct1(e)}% of the first half’s pitches, ${pct1(l)}% of the second.`);
  }
  const head = [["Pitch"], ...months.map(m => [m, true])];
  const table = types.map(([t, list]) => [`${pitchChip(t)}${esc(list[0].pitch_name || t)}`, ...months.map(m => {
    const inMonth = byMonth.get(m), mine = inMonth.filter(r => r.pitch_type === t);
    return mine.length ? `${pct1(mine.length / inMonth.length)}%<small>${fixed(mean(mine, "velo"), 1)} mph · ${fixed(mean(mine, "hb"), 0)}/${fixed(mean(mine, "vb"), 0)} in</small>` : "";
  })]);
  setBody(ctx, (flags.length ? `<ul class="gt-flags">${flags.map(f => `<li>${esc(f)}</li>`).join("")}</ul>` : `<p>No pitch was added, dropped or moved by 10 points of usage between the season’s halves.</p>`) +
    dataTable(head, table) +
    notes("Each month: the pitch’s share of the pitcher’s pitches, with its mean speed and horizontal / vertical break (inches). A pitch that appears as another fades, with the same speed and break, is usually a relabelled one.",
      "Flags count pitches with at least 3% of the season (or 5% of a half). Table: <code>silver.pitches</code>"));
}

// ---- fatigue: the primary fastball's speed by pitch count and inning, in starts
async function drawFatigue(ctx) {
  const rows = await needPitches(ctx, "velocity curve");
  if (!rows) return;
  const games = [...groupBy(rows, r => r.game_pk)].filter(([, list]) => list[0].inning === 1);
  const starts = games.flatMap(([, list]) => list);
  const fastballs = ["FF", "SI", "FC"].map(t => [t, starts.filter(r => r.pitch_type === t && isNum(r.velo)).length]).filter(f => f[1]).sort((a, b) => b[1] - a[1]);
  if (!fastballs.length) { setBody(ctx, `<div class="status">No starts with a four-seamer, sinker or cutter for ${esc(ctx.name)} in ${ctx.season}.</div>`); return; }
  // the saved choice may be a pitch of an earlier pitcher
  const saved = ppOption("fatigue.type"), type = fastballs.some(([t]) => t === saved) ? saved : fastballs[0][0];
  setControls(ctx, optionField("fatigue.type", "Pitch", fastballs.map(([t, n]) => [t, `${t} (${n})`]), fastballs[0][0]));
  const step = 15, buckets = new Map(), innings = new Map();
  for (const [, list] of games) list.forEach((r, k) => {
    if (r.pitch_type !== type || !isNum(r.velo)) return;
    const b = Math.min(Math.floor(k / step), 7);
    if (!buckets.has(b)) buckets.set(b, []); buckets.get(b).push(r.velo);
    if (!innings.has(r.inning)) innings.set(r.inning, []); innings.get(r.inning).push(r.velo);
  });
  const avg = v => v.reduce((s, x) => s + x, 0) / v.length, keys = [...buckets.keys()].sort((a, b) => a - b), base = avg(buckets.get(keys[0]));
  const label = b => b === 7 ? `${7 * step + 1}+` : `${b * step + 1}–${(b + 1) * step}`;
  const table = [...innings].sort((a, b) => a[0] - b[0]).map(([inning, v]) => [inning, v.length, fixed(avg(v), 1), plusMinus(avg(v) - avg(innings.get(Math.min(...innings.keys()))))]);
  if (!setBody(ctx, `<div class="pp-two"><div>${panelHolder(false, `${type} speed by pitch count`, "pp-canvas")}</div><div>${dataTable([["Inning", true], ["Pitches", true], ["mph", true], ["Against the first", true]], table)}</div></div>` +
    notes(`Mean ${type} speed in ${games.length} starts by the start’s pitch count (in groups of ${step}) and by inning, against the first group or inning. Table: <code>silver.pitches</code>`))) return;
  panelChart({ type: "line", data: { labels: keys.map(label), datasets: [{ label: `${type} mph`, data: keys.map(b => avg(buckets.get(b))), borderColor: token("--single"), borderWidth: 2, pointRadius: 3 }] },
    options: chartOptions(axis("Pitch of the start"), axis(`mph (first group ${fixed(base, 1)})`)) }, "pp-canvas");
}

// ---- spin axis as a clock: Savant's axis in degrees, 180 = pure backspin = 12:00
const axisClock = deg => { const h = ((deg / 30) + 6) % 12, hours = Math.floor(h) || 12, minutes = Math.round((h % 1) * 60); return minutes === 60 ? `${hours % 12 + 1}:00` : `${hours}:${String(minutes).padStart(2, "0")}`; };
const circularMean = values => { let s = 0, c = 0; for (const v of values) { s += Math.sin(v * Math.PI / 180); c += Math.cos(v * Math.PI / 180); } return { angle: (Math.atan2(s, c) * 180 / Math.PI + 360) % 360, r: Math.hypot(s, c) / (values.length || 1) }; };

async function drawSpinAxis(ctx) {
  const rows = await needPitches(ctx, "spin axis");
  if (!rows) return;
  const league = await leaguePitchTypes(ctx.season);
  if (!ctx.live()) return;
  const throws = [...groupBy(rows, r => r.p_throws)].sort((a, b) => b[1].length - a[1].length)[0][0];
  const lg = new Map(league.filter(r => r.p_throws === throws && isNum(r.axis_sin)).map(r => [r.pitch_type, (Math.atan2(r.axis_sin, r.axis_cos) * 180 / Math.PI + 360) % 360]));
  const types = [...groupBy(rows.filter(r => r.pitch_type && isNum(r.spin_axis)), r => r.pitch_type)].filter(([, l]) => l.length >= 10).sort((a, b) => b[1].length - a[1].length)
    .map(([t, list]) => ({ t, list, ...circularMean(list.map(r => r.spin_axis)) }));
  // clock hands: 12:00 at the top, clockwise as the hour reads
  const hand = (deg, length) => { const a = (((deg / 30) + 6) % 12) / 12 * 2 * Math.PI; return { x: 120 + length * Math.sin(a), y: 120 - length * Math.cos(a) }; };
  const marks = Array.from({ length: 12 }, (_, k) => { const p = hand((k * 30 + 180) % 360, 102); return `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle">${k || 12}</text>`; }).join("");
  const hands = types.map(x => { const p = hand(x.angle, 85 * Math.max(x.r, 0.3)); return `<line x1="120" y1="120" x2="${p.x}" y2="${p.y}" stroke="${PITCH_COLORS[x.t] || "#999"}" stroke-width="4" stroke-linecap="round"><title>${esc(`${x.list[0].pitch_name || x.t}: ${axisClock(x.angle)}`)}</title></line>`; }).join("");
  const clockSvg = `<svg viewBox="0 0 240 240" role="img" aria-label="Spin axis clock"><circle cx="120" cy="120" r="114" class="face"/>${marks}${hands}<circle cx="120" cy="120" r="4" fill="var(--ink)"/></svg>`;
  const table = types.map(x => [`${pitchChip(x.t)}${esc(x.list[0].pitch_name || x.t)}`, x.list.length, axisClock(x.angle), `${fixed(x.angle, 0)}°`, lg.has(x.t) ? axisClock(lg.get(x.t)) : "—", fixed(x.r, 2)]);
  setBody(ctx, `<div class="pp-two"><div class="pp-zone gt-clock">${clockSvg}</div><div>${dataTable([["Pitch"], ["Pitches", true], ["Tilt", true], ["Axis", true], [`League (${throws}HP)`, true], ["Consistency", true]], table)}</div></div>` +
    notes("Savant’s spin axis read as a clock: 180° (pure backspin) is 12:00 and 0° (pure topspin) is 6:00, 30° an hour. Each hand is the pitch’s circular mean; a shorter hand is a less consistent axis (consistency is the mean resultant length, 1 = every pitch the same).",
      "League: the circular mean for that pitch type from pitchers of the same hand. Table: <code>silver.pitches</code>"));
}

// ---- swing timing: contact depth by pitch class and location, miss distance on whiffs
const PITCH_CLASS = { FF: "Fastball", SI: "Fastball", FC: "Cutter", SL: "Breaking", ST: "Breaking", CU: "Breaking", KC: "Breaking", SV: "Breaking", CS: "Breaking", CH: "Offspeed", FS: "Offspeed", FO: "Offspeed", SC: "Offspeed" };
function leagueTiming(season) {
  return cached(`league-timing|${season}`, () => gtRows(`SELECT CASE WHEN pitch_type IN ('FF', 'SI') THEN 'Fastball' WHEN pitch_type = 'FC' THEN 'Cutter'
  WHEN pitch_type IN ('SL', 'ST', 'CU', 'KC', 'SV', 'CS') THEN 'Breaking' WHEN pitch_type IN ('CH', 'FS', 'FO', 'SC') THEN 'Offspeed' END AS class,
  avg(intercept_ball_minus_batter_pos_y_inches) FILTER (WHERE description NOT IN (${sqlSet(WHIFFS)})) AS depth, avg(miss_distance) FILTER (WHERE description IN (${sqlSet(WHIFFS)})) AS miss
FROM silver.pitches WHERE game_year = ${season} AND bat_speed IS NOT NULL AND description IN (${sqlSet(SWINGS)}) GROUP BY ALL`));
}

async function drawTiming(ctx) {
  const rows = await needPitches(ctx, "swing timing");
  if (!rows) return;
  const swings = rows.filter(r => SWINGS.has(r.description) && isNum(r.bat_speed) && PITCH_CLASS[r.pitch_type]);
  if (!swings.length) { setBody(ctx, `<div class="status">No tracked swings for ${esc(ctx.name)} in ${ctx.season} (bat tracking covers 2023 on).</div>`); return; }
  const league = new Map((await leagueTiming(ctx.season)).map(r => [r.class, r]));
  if (!ctx.live()) return;
  const mean = v => v.length ? v.reduce((s, x) => s + x, 0) / v.length : null;
  const across = r => { const away = r.stand === "R" ? r.plate_x : -r.plate_x; return !isNum(away) ? null : away < -17 / 72 ? "Inside" : away > 17 / 72 ? "Away" : "Middle"; };
  const classes = ["Fastball", "Cutter", "Breaking", "Offspeed"];
  const contact = swings.filter(r => !WHIFFS.has(r.description) && isNum(r.contact_depth)), whiffs = swings.filter(r => WHIFFS.has(r.description) && isNum(r.miss_distance));
  const table = classes.map(c => {
    const mine = contact.filter(r => PITCH_CLASS[r.pitch_type] === c), lg = league.get(c) || {};
    return [c, mine.length, fixed(mean(mine.map(r => r.contact_depth)), 1), fixed(lg.depth, 1), ...["Inside", "Middle", "Away"].map(z => fixed(mean(mine.filter(r => across(r) === z).map(r => r.contact_depth)), 1)),
      fixed(mean(whiffs.filter(r => PITCH_CLASS[r.pitch_type] === c).map(r => r.miss_distance)), 1), fixed(lg.miss, 1)];
  });
  const binsOf = list => Array.from({ length: 16 }, (_, k) => list.filter(v => v >= -20 + 4 * k && v < -16 + 4 * k).length / (list.length || 1));
  if (!setBody(ctx, dataTable([["Pitch class"], ["Contact swings", true], ["Contact depth (in)", true], ["League", true], ["Inside", true], ["Middle", true], ["Away", true], ["Miss distance on whiffs", true], ["League", true]], table) +
    panelHolder(false, "Where the bat met the ball", "pp-canvas") +
    notes("Contact depth: Statcast’s point of contact in inches from the batter’s centre toward the mound (<code>intercept_ball_minus_batter_pos_y_inches</code>, the measure <code>src/pitch_metrics/swing_timing.py</code> uses); larger is further out front. Inside and away follow the batter’s side.",
      "Miss distance is Savant’s, on tracked whiffs (it does not state the unit). Classes are this page’s grouping of pitch types. Table: <code>silver.pitches</code>"))) return;
  const depths = contact.map(r => r.contact_depth);
  panelChart({ type: "bar", data: { labels: Array.from({ length: 16 }, (_, k) => `${-20 + 4 * k}`), datasets: [{ label: "Share of contact swings", data: binsOf(depths).map(v => 100 * v), backgroundColor: token("--single"), borderRadius: 2 }] },
    options: chartOptions(axis("Contact depth, inches (4-inch bins, from the label)"), axis("% of contact swings")) }, "pp-canvas");
}

// ---- framing map: extra called strikes by location for a catcher, against the league's rate in each cell
async function drawFramingMap(ctx) {
  const height = ppOption("framing.height", "zone"), grid = zoneGrid(height);
  setControls(ctx, optionField("framing.height", "Height", HEIGHT_OPTIONS, "zone"));
  setBody(ctx, `<div class="status" role="status">Counting the ${ctx.season} called pitches ${esc(ctx.name)} caught…</div>`);
  const cells = await cached(`framing|${ctx.season}|${ctx.id}|${height}`, () => gtRows(`WITH t AS (
  SELECT p.fielder_2 = ${ctx.id} AS mine, ${binSql(grid.xSql("p"), grid.x0, grid.xs)} AS ix, ${binSql(grid.zSql("p"), grid.z0, grid.zs)} AS iz,
    CAST(p.description = 'called_strike' AS DOUBLE) AS strike, p.sz_top, p.sz_bot
  FROM silver.pitches AS p WHERE p.game_year = ${ctx.season} AND p.${TAKE_SQL} AND p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL),
league AS (SELECT ix, iz, avg(strike) AS rate FROM t GROUP BY ALL)
SELECT t.ix, t.iz, CAST(count(*) AS INTEGER) AS n, sum(t.strike) AS strikes, sum(l.rate) AS expected, avg(t.sz_top) AS top, avg(t.sz_bot) AS bottom
FROM t JOIN league AS l USING (ix, iz) WHERE t.mine GROUP BY ALL`));
  if (!ctx.live()) return;
  const takes = cells.reduce((s, c) => s + c.n, 0);
  if (takes < 200) { setBody(ctx, `<div class="status">${esc(ctx.name)} caught fewer than 200 called pitches in ${ctx.season}; the framing map is for catchers.</div>`); return; }
  const model = TABLES.has("gold.catcher_framing_game") ? (await snapshotRows(`SELECT sum(adjusted_residual) AS total, CAST(count(*) AS INTEGER) AS games FROM gold.catcher_framing_game
WHERE catcher_id = ${ctx.id} AND season = ${ctx.season} AND counted`))[0] : null;
  if (!ctx.live()) return;
  const at = new Map(cells.map(c => [`${c.ix}|${c.iz}`, c])), extra = cells.reduce((s, c) => s + c.strikes - c.expected, 0);
  const mean = k => cells.reduce((s, c) => s + c[k] * c.n, 0) / takes;
  const svg = heatSvg({ nx: grid.nx, nz: grid.nz, scale: "div", size: 24, format: v => v.toFixed(1),
    cell: (ix, iz) => { const c = at.get(`${ix}|${iz}`); return c ? { value: c.n >= 15 ? c.strikes - c.expected : null, n: c.n, tip: `${c.n} takes: ${fixed(c.strikes, 0)} called strikes, ${fixed(c.expected, 1)} at the league’s rate (${plusMinus(c.strikes - c.expected)})` } : null; },
    xTick: ix => grid.xTick(ix), zTick: iz => grid.zTick(iz), xTitle: "Across (ft), catcher’s view", zTitle: grid.zTitle, box: grid.box(mean("top"), mean("bottom")) });
  setBody(ctx, `<p>${plusMinus(extra, 1)} called strikes over ${takes.toLocaleString()} takes against the league’s rate in each cell` +
    (model?.games ? `; the project’s framing model gives ${plusMinus(model.total, 1)} over ${model.games} games.` : ".") + `</p><div class="pp-zone">${svg}</div>` +
    notes("Red cells: more strikes than the league calls there, blue: fewer (cells with 15 or more takes). Most of the difference sits on the edges of the zone.",
      "This map compares only location, not the pitcher, count or umpire; the project’s model (<code>gold.catcher_framing_game</code>) adjusts for more, so the totals differ. Table: <code>silver.pitches</code> (the catcher is <code>fielder_2</code>)."));
}
