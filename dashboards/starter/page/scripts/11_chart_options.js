/* The extra choices under “Chart options”: a log scale, reference lines, season notes, team colors,
   weighted averages and running totals. */
// ---------------------------------------------------------------- chart options
// What a viewer can switch on top of the chart's own fields. They live in state.opts (saved with the view) and are applied
// by drawWithOptions: some change the numbers (weights, intervals, cumulative, index, game number) and so are read inside
// DRAW, where the chart's SQL is written too; the rest (log axis, reference lines, season notes, brush) are drawn
// over the finished chart by decorate().
// Notes from settings.toml, such as "2023 · in-season tournament". ``date`` is the day it began, for charts with dates along the bottom.
const SEASON_NOTES = SETTINGS.season_notes.map(note => ({ ...note, date: note.date ? Date.parse(note.date) : null }));
const SEASON_COLUMN = /^(season|game_year|year)$/;
/** "date" for a date X, "season" for a numeric season/year X, else null: the axes where season notes can be marked. */
function timeAxisKind(name) {
  const info = name ? columnInfo(name) : null;
  if (!info) return null;
  if (info.role === "date") return "date";
  return info.role === "numeric" && SEASON_COLUMN.test(info.name) ? "season" : null;
}
function seasonNoteLines(axisName) {
  const kind = timeAxisKind(axisName);
  if (!kind) return [];
  return SEASON_NOTES.map(note => ({ axis: "x", kind: "note", label: note.label, value: note[kind] })).filter(line => finite(line.value));
}

// -------- game number in the season: the row's place among its team's games, by date then game id
const PSEUDO_COLUMNS = { game_number: { name: "game_number", type: "INTEGER", role: "numeric", definition: "Which game of the season this was for the team (1 = its first), ordered by date, then game id." } };
let gameNumberActive = null;   // the spec while a chart is being drawn with it
function gameNumberSpec() {
  const names = meta().columns.map(c => c.name);
  const first = choices => choices.find(name => names.includes(name));
  const season = first(["season"]), team = first(["team_id", "team"]), time = first(["game_start", "game_date"]), key = first(["game_id", "game_pk"]);
  return season && team && time && key ? { season, team, time, key } : null;
}
/** Game numbers for every row of the table, or null when the table is not one row per team-game. */
function gameNumbers(cols, spec, n) {
  const s = cols[spec.season], t = cols[spec.team], when = cols[spec.time], k = cols[spec.key];
  const order = [];
  for (let i = 0; i < n; i++) if (s[i] !== null && t[i] !== null && when[i] !== null && k[i] !== null) order.push(i);
  const compare = (x, y) => x < y ? -1 : x > y ? 1 : 0;
  order.sort((a, b) => compare(s[a], s[b]) || compare(t[a], t[b]) || compare(when[a], when[b]) || compare(k[a], k[b]));
  const out = new Array(n).fill(null), seen = new Set();
  let id = "", count = 0;
  for (const i of order) {
    const team = `${s[i]}|${t[i]}`;
    if (team !== id) { id = team; count = 0; }
    out[i] = ++count;
    seen.add(`${team}|${k[i]}`);
  }
  return seen.size === order.length ? out : null;
}
function gameNumberFrom() {
  const g = gameNumberActive;
  return `FROM (\nSELECT *,\n       CASE WHEN ${q(g.time)} IS NOT NULL AND ${q(g.key)} IS NOT NULL THEN row_number() OVER (PARTITION BY ${q(g.season)}, ${q(g.team)} ORDER BY ${q(g.time)}, ${q(g.key)}) END AS game_number\n${tableFrom()}\n) AS numbered`;
}

// -------- plugins: reference lines and season notes, and the brush rectangle
Chart.register({
  id: "refLines",
  afterDatasetsDraw(c, args, opts) {
    const lines = opts.lines || [];
    if (!lines.length) return;
    const { ctx, chartArea } = c;
    ctx.save();
    ctx.beginPath(); ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height); ctx.clip();
    ctx.font = `${chartPx(11)}px ${token("--mono")}`;
    const lanes = { x: 0, y: 0 };
    lines.forEach(line => {
      const scale = c.scales[line.axis];
      if (!scale) return;
      const p = scale.getPixelForValue(line.value);
      if (!Number.isFinite(p)) return;
      ctx.beginPath();
      ctx.strokeStyle = line.kind === "note" ? token("--muted") : token("--ink-2");
      ctx.lineWidth = line.kind === "note" ? 1.25 : 1.5;
      ctx.setLineDash(line.kind === "note" ? [2, 3] : [6, 4]);
      ctx.fillStyle = token("--ink-2");
      const lane = lanes[line.axis]++;
      if (line.axis === "y") {
        ctx.moveTo(chartArea.left, p); ctx.lineTo(chartArea.right, p); ctx.stroke();
        ctx.setLineDash([]); ctx.textAlign = "right"; ctx.textBaseline = "bottom";
        ctx.fillText(line.label, chartArea.right - 4, p - 2 - lane * chartPx(13));
      } else {
        ctx.moveTo(p, chartArea.top); ctx.lineTo(p, chartArea.bottom); ctx.stroke();
        ctx.setLineDash([]); ctx.textAlign = "left"; ctx.textBaseline = "top";
        ctx.fillText(line.label, p + 4, chartArea.top + 3 + lane * chartPx(14));
      }
    });
    ctx.restore();
  },
});
Chart.register({
  id: "brushRect",
  afterDraw(c) {
    const b = c.$brush;
    if (!b || !b.active) return;
    const { ctx, chartArea } = c;
    const left = Math.max(chartArea.left, Math.min(b.x0, b.x1)), right = Math.min(chartArea.right, Math.max(b.x0, b.x1));
    const top = b.both ? Math.max(chartArea.top, Math.min(b.y0, b.y1)) : chartArea.top;
    const bottom = b.both ? Math.min(chartArea.bottom, Math.max(b.y0, b.y1)) : chartArea.bottom;
    ctx.save();
    ctx.fillStyle = alpha(token("--single"), 0.18); ctx.strokeStyle = token("--single"); ctx.lineWidth = 1;
    ctx.fillRect(left, top, right - left, bottom - top); ctx.strokeRect(left, top, right - left, bottom - top);
    ctx.restore();
  },
});

// -------- log scale
const logTick = v => { const e = 10 ** Math.floor(Math.log10(v)), m = Math.round(v / e); return m === 1 || m === 2 || m === 5 ? fmt(v) : ""; };
/** Switch the value axis (and, for numbers on X, the X axis) to a log scale; values at or below 0 are not drawn and are counted. */
function applyLogScale(chart, out, notes) {
  const o = state.opts;
  if (o.log === "off") return;
  const kind = state.chart, horizontal = chart.options.indexAxis === "y";
  const wantY = o.log === "y" || o.log === "both", wantX = o.log === "x" || o.log === "both";
  const xNumeric = (kind === "scatter" || kind === "line") && columnInfo(state.fields.x)?.role === "numeric";
  const valueId = horizontal ? "x" : "y";
  let dropped = 0;
  const logScale = id => { const s = chart.options.scales[id]; s.type = "logarithmic"; delete s.suggestedMin; delete s.suggestedMax; s.ticks.callback = logTick; };
  if (kind === "box") {
    const smallest = Math.min(...chart.data.datasets[0].data.map(d => d[0]));
    if (!(smallest > 0)) { notes.push(" · log scale not applied: some values are 0 or below"); return; }
  }
  const isFit = d => d.label === "Least-squares line";
  if (wantY) {
    logScale(valueId);
    for (const d of chart.data.datasets) {
      if (isFit(d)) continue;
      d.data = d.data.map(p => {
        if (p !== null && typeof p === "object" && !Array.isArray(p)) { if (finite(p.y) && p.y <= 0) { dropped++; return kind === "scatter" ? null : { ...p, y: null }; } return p; }
        if (typeof p === "number" && p <= 0) { dropped++; return null; }
        return p;
      }).filter(p => p !== null || kind !== "scatter");
    }
  }
  if (wantX && xNumeric) {
    logScale("x");
    for (const d of chart.data.datasets) {
      if (isFit(d)) continue;
      d.data = d.data.map(p => (p && finite(p.x) && p.x <= 0 ? (dropped++, kind === "scatter" ? null : { ...p, y: null }) : p)).filter(p => p !== null || kind !== "scatter");
    }
  } else if (wantX) notes.push(" · log X works in Scatter and Trend, with a number on X: ignored");
  if (kind === "scatter") {
    const fit = chart.data.datasets.findIndex(isFit);
    if (fit >= 0) { chart.data.datasets.splice(fit, 1); notes.push(" · fitted line hidden on a log axis (it is fitted to the values themselves)"); }
  }
  notes.push(` · log scale${dropped ? `: ${dropped.toLocaleString()} ${kind === "scatter" ? "drawn point" : "value"}${dropped === 1 ? "" : "s"} at or below 0 not drawn` : ""}${kind === "bar" ? " (bar lengths are not proportional to values)" : ""}`);
}

// -------- reference lines
function parsePercentiles(text) {
  return String(text || "").split(/[ ,;]+/).map(Number).filter(p => Number.isFinite(p) && p > 0 && p < 100).slice(0, 6);
}
function referenceLines(out, notes) {
  const o = state.opts, r = out.refs;
  if (!r || (!o.refMean && !o.refPcts)) return [];
  const pcts = parsePercentiles(o.refPcts);
  const values = sortedNumbers(r.values);
  const show = v => fmt(v);
  const lines = [];
  const place = v => (r.toPos ? r.toPos(v) : v);
  const pooled = r.pooled !== undefined;
  if (o.refMean) {
    const v = pooled ? r.pooled : mean(values);
    if (finite(v)) lines.push({ axis: r.axis, kind: "ref", value: place(v), label: `${pooled ? r.pooledLabel : "Mean"} ${show(v)}` });
  }
  for (const p of pcts) {
    const v = quantileSorted(values, p / 100);
    if (finite(v)) lines.push({ axis: r.axis, kind: "ref", value: place(v), label: `${p}th pct${r.ofPlotted ? " of plotted" : ""} ${show(v)}` });
  }
  if (lines.length) {
    const names = [o.refMean ? (pooled ? "all rows" : "mean") : null, ...pcts.map(p => `${p}th pct`)].filter(Boolean);
    notes.push(` · reference lines: ${names.join(", ")}${r.ofPlotted ? " (percentiles of the plotted values)" : ""}`);
  }
  return lines;
}
function referenceSql(out) {
  const o = state.opts, r = out.refs;
  if (!r || (!o.refMean && !o.refPcts)) return "";
  const pcts = parsePercentiles(o.refPcts).map(p => p / 100);
  if (r.ofPlotted) {
    const parts = [];
    if (o.refMean && r.sqlPooled) parts.push(`SELECT ${r.sqlPooled} AS all_rows\n${fromSql()}${sqlWhere(r.sqlWhere || [])};`);
    if (pcts.length) parts.push(`WITH plotted AS (\n${out.sql.replace(/;\s*$/, "")}\n)\nSELECT quantile_cont(value, [${pcts.join(", ")}]) AS plotted_percentiles\nFROM plotted;`);
    return parts.join("\n\n");
  }
  if (!r.sqlColumn) return "";
  const c = q(r.sqlColumn), pieces = [];
  if (o.refMean) pieces.push(`avg(${c}) AS mean`);
  if (pcts.length) pieces.push(`quantile_cont(${c}, [${pcts.join(", ")}]) AS percentiles`);
  return `SELECT ${pieces.join(", ")}\n${fromSql()}${sqlWhere([`${c} IS NOT NULL`])};`;
}

// -------- team colors: colors only; the names are always printed (legend, axis, tooltips)
const TEAM_COLORS = SETTINGS.team_colors;   // from settings.toml: { "Team name": ["#first", "#second"] }
const hexChannels = hex => { const n = parseInt(hex.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; };
const linearRgb = hex => hexChannels(hex).map(v => { const s = v / 255; return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; });
const luminance = hex => { const [r, g, b] = linearRgb(hex); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const contrastRatio = (a, b) => { const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };
// A team color is used only if it can be told apart from the background and from the other colors on the chart, also by
// people with color blindness (Machado 2009 model).
const PALETTE_BAND = { light: [0.43, 0.78], dark: [0.48, 0.7] };
const PALETTE_CHROMA_FLOOR = 0.10;
const PALETTE_CVD_TARGET = 8;
const PALETTE_NORMAL_FLOOR = 15;
const PALETTE_CONTRAST_MIN = 3;
const MACHADO = {
  protan: [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
  deutan: [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
};
function oklab([r, g, b]) {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s];
}
const colorDistance = (a, b, kind) => {
  const seen = hex => { const rgb = linearRgb(hex); return oklab(kind ? MACHADO[kind].map(row => Math.max(0, Math.min(1, row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2]))) : rgb); };
  const [p, q] = [seen(a), seen(b)];
  return 100 * Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
};
const colorsSeparate = (a, b) => colorDistance(a, b) >= PALETTE_NORMAL_FLOOR && Math.min(colorDistance(a, b, "protan"), colorDistance(a, b, "deutan")) >= PALETTE_CVD_TARGET;
/** Whether a color alone is fit to draw on this background: inside the lightness band, chroma above the floor, contrast of 3. */
function colorFitsTheme(hex, background) {
  const [L, a, b] = oklab(linearRgb(hex)), [lo, hi] = PALETTE_BAND[luminance(background) < 0.2 ? "dark" : "light"];
  return L >= lo && L <= hi && Math.hypot(a, b) >= PALETTE_CHROMA_FLOOR && contrastRatio(hex, background) >= PALETTE_CONTRAST_MIN;
}
const teamPair = name => Object.hasOwn(TEAM_COLORS, name) ? TEAM_COLORS[name] : null;
/** A color as #RRGGBB, from a #RRGGBB or rgba() string; null otherwise. */
function hexOf(color) {
  if (typeof color !== "string") return null;
  if (/^#[0-9a-f]{6}$/i.test(color)) return color.toUpperCase();
  const m = color.match(/^rgba?\((\d+), (\d+), (\d+)/);
  return m ? "#" + [m[1], m[2], m[3]].map(v => Number(v).toString(16).padStart(2, "0")).join("").toUpperCase() : null;
}
/**
 * Which color each team gets on one chart. A team takes its first color, else its second, only if that color fits the
 * theme and is distinct (by the validator's normal-vision and color-blindness checks) from the colors of the series that
 * are not teams and from the team colors already taken; teams are taken in name order, so the answer does not depend on
 * the order of the series. A team that cannot take its own color takes the next free color of the page's default
 * palette (``slots``) that is distinct from the team colors in use. ``entities`` is [{ name, base }], ``base`` being the
 * color the series has without this option (#RRGGBB or null). Returns { colors: Map team -> color or null, own: count }.
 */
function assignTeamColors(entities, background, slots) {
  const fixed = entities.filter(e => !teamPair(e.name) && e.base).map(e => e.base), chosen = new Map();
  const teams = entities.filter(e => teamPair(e.name));
  for (const e of [...teams].sort((a, b) => a.name.localeCompare(b.name))) {
    const inUse = [...fixed, ...chosen.values()];
    const hex = teamPair(e.name).find(h => colorFitsTheme(h, background) && inUse.every(o => colorsSeparate(h, o)));
    if (hex) chosen.set(e.name, hex);
  }
  const taken = [...fixed], colors = new Map();
  for (const e of teams) {
    if (chosen.has(e.name)) { colors.set(e.name, chosen.get(e.name)); continue; }
    const slot = slots.find(s => !taken.includes(s) && [...chosen.values()].every(c => colorsSeparate(s, c)));
    colors.set(e.name, slot ?? null);
    if (slot) taken.push(slot);
  }
  return { colors, own: chosen.size };
}
function applyTeamColors(chart, out, notes) {
  const background = token("--surface"), sets = chart.data.datasets, labels = chart.data.labels || [];
  const legendColor = Object.fromEntries((out.legend || []).map(([l, c]) => [l, hexOf(c)]));
  const byBar = chart.config.type === "bar" && sets.length === 1 && labels.some(teamPair);
  const entities = byBar ? labels.map(l => ({ name: l, base: hexOf(seriesColor(0, 1)) })) : sets.map(d => ({ name: d.label, base: legendColor[d.label] ?? null }));
  const teams = entities.filter(e => teamPair(e.name));
  if (!teams.length) { notes.push(" · team colors: no team names found on this chart"); return; }
  const slots = Array.from({ length: 8 }, (_, i) => hexOf(seriesColor(i)));
  const { colors: painted, own } = assignTeamColors(entities, background, slots);
  if (byBar) {
    const base = sets[0].backgroundColor;
    sets[0].backgroundColor = labels.map(l => painted.get(l) || (Array.isArray(base) ? base[0] : base));
  } else {
    const points = chart.config.type === "scatter";
    for (const d of sets) {
      const hex = painted.get(d.label);
      if (!hex) continue;
      if (points && !d.type) d.backgroundColor = alpha(hex, 0.55);
      else {
        const was = d.borderColor;
        d.borderColor = hex; d.backgroundColor = hex;
        for (const [key, a] of [["pointBackgroundColor", 0.35], ["pointBorderColor", 0.45]]) if (Array.isArray(d[key])) d[key] = d[key].map(c => (c === was ? hex : alpha(hex, a)));
      }
    }
  }
  out.legend = out.legend ? out.legend.map(([l, c]) => [l, painted.get(l) || c]) : out.legend;
  const kept = teams.length - own;
  notes.push(` · team colors: ${own} in their own colors${kept ? `, ${kept} in the page's default colors (theirs fail the palette checks here: too dark or gray for this theme, or too close to another color on the chart)` : ""}; the names are always shown`);
}

/** Everything drawn over a finished chart: log axes, reference lines, season notes, brush, notices. Mutates ``out``. */
function decorate(out) {
  const chart = surface.chart;
  if (!chart) return out;
  const notes = [], lines = [];
  applyLogScale(chart, out, notes);
  if (state.opts.teamColors) applyTeamColors(chart, out, notes);
  lines.push(...referenceLines(out, notes));
  if (state.opts.markers) {
    const seasonNotes = seasonNoteLines(state.fields.x);
    if (seasonNotes.length && (state.chart === "line" || state.chart === "scatter")) {
      lines.push(...seasonNotes);
      notes.push(" · dotted lines: season notes");
    } else notes.push(" · season notes need a season on X, or a date on X and a date for the note");
  }
  chart.options.plugins.refLines = { lines };
  chart.$brushable = out.brush || null;
  chart.update("none");
  if (notes.length) out.note = (out.note || "") + notes.join("");
  const extra = referenceSql(out);
  if (extra) out.sqlExtra = [...(out.sqlExtra || []), { title: "Reference lines", sql: extra }];
  return out;
}

// -------- measures with weights, intervals, cumulative and index
/** Weighted mean of ``values``: sum(w·y) / sum(w) over the rows where both are present. */
function weightedMean(values, weights) {
  let sw = 0, swy = 0, n = 0;
  for (let i = 0; i < values.length; i++) { const y = values[i], w = weights[i]; if (finite(y) && finite(w)) { sw += w; swy += w * y; n++; } }
  return { value: sw ? swy / sw : null, n };
}
const QUANTILE_AGG = { median: 0.5, p10: 0.1, p25: 0.25, p75: 0.75, p90: 0.9 };
/** "mean", "quantile" (exact order-statistic interval), "bootstrap" or null: which 95% interval a measure can draw. */
function intervalKindOf(aggKey) { return aggKey === "mean" ? "mean" : aggKey in QUANTILE_AGG ? "quantile" : aggKey === "sd" ? "bootstrap" : null; }
function intervalFor(aggKey, values) {
  const kind = intervalKindOf(aggKey);
  if (kind === "mean") return meanInterval(values);
  if (kind === "quantile") return quantileInterval(sortedNumbers(values), QUANTILE_AGG[aggKey]);
  return bootstrapInterval(values, sd);
}
/** Why a requested interval is not drawn, or "" when it is (or needs no explanation). */
function noIntervalReason({ weights, transformed, kind, rowCount }) {
  if (weights) return "95% intervals are not drawn for a weighted mean";
  if (transformed) return "95% intervals are not drawn on cumulative, share or index values";
  if (kind === "bootstrap" && rowCount > BOOTSTRAP_MAX_VALUES) return `bootstrap intervals skipped: more than ${BOOTSTRAP_MAX_VALUES.toLocaleString()} values`;
  return "";
}
function intervalNoteFor(shown, requested, anyThin, reason) {
  if (!requested) return "";
  const agg = state.fields.agg, kind = intervalKindOf(agg);
  if (!shown) return reason ? ` · ${reason}` : agg === "count" ? "" : kind ? "" : " · 95% intervals are drawn for Mean, Median, percentiles and SD";
  const thin = anyThin ? ` · lighter: fewer than ${THIN_N} values` : "";
  if (kind === "mean") return ` · 95% interval of the mean (t; Wilson for 0/1 columns)${thin}`;
  if (kind === "quantile") return ` · 95% interval of the ${AGGREGATIONS[agg].label.toLowerCase()}: exact, from the sorted values (binomial ranks)${thin}`;
  return ` · 95% bootstrap interval of the SD (${BOOTSTRAP_RESAMPLES} resamples, seed ${BOOTSTRAP_SEED})${thin}`;
}
/** The statement that reproduces a measure per key and split (the exact-interval case needs a ranks table of its own). */
function measureStatement({ keys, from, where, y, aggKey, ciKind, weight, ranks, order }) {
  const agg = AGGREGATIONS[aggKey], c = y ? q(y) : null;
  const tail = `\n${from}${where}\nGROUP BY ALL`;
  if (weight) {
    const w = q(weight), both = `${c} IS NOT NULL AND ${w} IS NOT NULL`;
    return `SELECT ${keys}, sum(${w} * ${c}) / sum(${w}) FILTER (WHERE ${both}) AS value, count(*) FILTER (WHERE ${both}) AS n${tail}\nORDER BY ${order};`;
  }
  if (ciKind === "mean") return `SELECT ${keys}, ${intervalSql(y)}${tail}\nORDER BY ${order};`;
  if (ciKind === "quantile") {
    const values = ranks.map(([n, l, u]) => `(${n}, ${l ?? "NULL"}, ${u ?? "NULL"})`).join(", ");
    return `WITH ranks(n, l, u) AS (VALUES ${values || "(0, NULL, NULL)"}),   -- ranks of the sorted values that bracket the quantile, for each group size\n`
      + `cells AS (\n  SELECT ${keys}, ${agg.sql(c)} AS value, count(${c}) AS n,\n         array_agg(${c} ORDER BY ${c}) FILTER (WHERE ${c} IS NOT NULL) AS sorted${tail}\n)\n`
      + `SELECT cells.* EXCLUDE (sorted), sorted[l] AS lo_95, sorted[u] AS hi_95\nFROM cells LEFT JOIN ranks USING (n)\nORDER BY ${order};`;
  }
  const comment = ciKind === "bootstrap" ? `-- the page's interval is a seeded bootstrap (${BOOTSTRAP_RESAMPLES} resamples, seed ${BOOTSTRAP_SEED}); this reproduces the statistic and n\n` : "";
  return `${comment}SELECT ${keys}, ${agg.sql(c)} AS value, ${y ? `count(${c})` : "count(*)"} AS n${tail}\nORDER BY ${order};`;
}
/** Wrap a statement in window columns (cumulative, share, index, moving average) computed over its rows. */
function windowStatement(base, extras, order, where = "") {
  return `WITH plotted AS (\n${base.replace(/;\s*$/, "")}\n)\nSELECT *, ${extras}\nFROM plotted${where}\nORDER BY ${order};`;
}
/** Cumulative, share-of-total or index applied to arrays of points ``{x, y}`` per series. Returns how many series were dropped. */
function transformPoints(series, mode) {
  let dropped = 0;
  if (mode === "cumulative") {
    for (const pts of series) { let run = 0; for (const p of pts) { if (!finite(p.y)) continue; run += p.y; p.y = run; p.ci = null; } }
  } else if (mode === "share") {
    let total = 0;
    for (const pts of series) for (const p of pts) if (finite(p.y)) total += p.y;
    for (const pts of series) for (const p of pts) { p.y = finite(p.y) && total ? 100 * p.y / total : null; p.ci = null; }
  } else if (mode === "index") {
    series.forEach((pts, k) => {
      const base = pts[0] && finite(pts[0].y) && pts[0].y !== 0 ? pts[0].y : null;
      if (base === null) { dropped++; series[k] = []; return; }
      for (const p of pts) { p.y = 100 * p.y / base; p.ci = null; }
    });
  }
  return dropped;
}
function movingAverage(points, half) {
  return points.map((p, i) => {
    let s = 0, n = 0;
    for (let j = Math.max(0, i - half); j <= Math.min(points.length - 1, i + half); j++) if (finite(points[j].y)) { s += points[j].y; n++; }
    return { x: p.x, y: n ? s / n : null };
  });
}
/** The (group size, lower rank, upper rank) rows the exact-interval SQL joins on. */
function rankTable(sizes, aggKey) {
  const p = QUANTILE_AGG[aggKey];
  return [...new Set(sizes)].filter(n => n >= 2).sort((a, b) => a - b).map(n => { const r = quantileRanks(n, p); return [n, r.l, r.u]; });
}

/** Means of x and y in equal-count bins of the rows sorted by (x, y): the same bins as SQL's ntile(n) over that order. */
function binnedMeans(pairs, bins = 40) {
  const n = pairs.length;
  if (n < 2) return null;
  const sorted = pairs.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const count = Math.min(bins, n), small = Math.floor(n / count), big = n % count, boundary = big * (small + 1);
  const sums = Array.from({ length: count }, () => [0, 0, 0]);
  sorted.forEach(([x, y], r) => {
    const b = r < boundary ? Math.floor(r / (small + 1)) : big + Math.floor((r - boundary) / small);
    sums[b][0] += x; sums[b][1] += y; sums[b][2]++;
  });
  return sums.map(([sx, sy, c]) => ({ x: sx / c, y: sy / c }));
}

// -------- the options panel
const ALL_CHARTS = ["histogram", "scatter", "line", "bar", "box"];
const hasCountOrSum = () => state.fields.agg === "count" || state.fields.agg === "sum";
const numericChoices = () => [["", "None"], ...columnsWithRole(["numeric"]).filter(c => !ID_PATTERN.test(c.name)).map(c => [c.name, c.name])];
const OPTION_SPECS = [
  { id: "log", label: "Log scale", kind: "select", charts: ALL_CHARTS, options: [["off", "Off"], ["y", "Value axis"], ["x", "X axis (numbers)"], ["both", "Both"]],
    help: "Values at or below 0 are not drawn; the note counts them." },
  { id: "markers", label: "Mark the season notes", kind: "check", charts: ["line", "scatter"], when: () => SEASON_NOTES.length > 0 && !!timeAxisKind(state.fields.x),
    help: "Dotted lines at the seasons listed under season_notes in settings.toml." },
  { id: "refMean", label: "Reference line: mean", kind: "check", charts: ALL_CHARTS },
  { id: "refPcts", label: "Percentile lines (for example 10, 90)", kind: "text", charts: ALL_CHARTS },
  { id: "weight", label: "Weight the mean by", kind: "select", charts: ["line", "bar"], when: () => state.fields.agg === "mean", options: numericChoices, reflow: false,
    help: "A weighted mean: sum(weight × value) ÷ sum(weight) over rows with both present. Intervals are not drawn." },
  { id: "transform", label: "Show as", kind: "select", charts: ["line", "bar"], when: () => hasCountOrSum(), options: [["none", "Values"], ["cumulative", "Running total"], ["share", "Share of total (%)"]],
    help: "Needs at most 8 split groups and, for bars, every category." },
  { id: "index", label: "Index each series to its first value (= 100)", kind: "check", charts: ["line"] },
  { id: "compare", label: "Compare with a second measure (indexed to 100, one axis)", kind: "select", charts: ["line"], when: () => state.fields.agg !== "count" && !state.fields.group.length, options: numericChoices },
  { id: "smooth", label: "Moving average of the plotted points", kind: "check", charts: ["line"], reflow: true },
  { id: "smoothWidth", label: "Moving average half-width (points)", kind: "number", min: 1, max: 20, charts: ["line"], when: () => state.opts.smooth },
  { id: "style", label: "Draw the points as", kind: "select", charts: ["scatter"], reflow: true, options: [["points", "Points (a sample)"], ["hex", "Hexagonal bins (every row)"], ["canvas", "Every point (canvas worker)"]] },
  { id: "hexBins", label: "Hexagons across", kind: "number", min: 8, max: 80, charts: ["scatter"], when: () => state.opts.style === "hex" },
  { id: "overlay", label: "Fit a distribution over the bars", kind: "select", charts: ["histogram"],
    when: () => !state.fields.group.length && !state.fields.trim && columnInfo(state.fields.x)?.role === "numeric",
    options: [["off", "None"], ["normal", "Normal (mean, SD)"], ["nbinom", "Negative binomial (method of moments)"]],
    help: "Expected rows per bar from the fitted curve. The negative binomial is drawn only for whole numbers from 0 up whose variance exceeds the mean." },
  { id: "facet", label: "Small multiples: one panel per value of", kind: "select", charts: [...FACETABLE], when: () => !state.fields.group.length && !state.opts.playBy && !(state.chart === "scatter" && ["hex", "canvas"].includes(state.opts.style)),
    options: () => [["", "None (one chart)"], ...meta().columns.filter(c => c.role !== "date" && ![state.fields.x, state.fields.y].includes(c.name)).map(c => [c.name, c.name])],
    help: "Up to 12 panels on the same axes (bins and scales are shared); each panel's filter is its value. Not combined with a split." },
  { id: "playBy", label: "Play through the values of", kind: "select", charts: [...PLAYABLE], when: () => !state.opts.facet && !(state.chart === "scatter" && ["hex", "canvas"].includes(state.opts.style)),
    options: () => [["", "Off"], ...meta().columns.filter(c => c.role === "numeric").map(c => [c.name, c.name])],
    help: "One frame per value (at most 40), for example each season, on bins and axes fixed to all frames." },
  { id: "teamColors", label: "Color teams by their own colors", kind: "check", charts: ["line", "scatter", "histogram", "bar"], when: () => Object.keys(TEAM_COLORS).length > 0,
    help: "Only colors change: names stay in the legend, axis and tooltips. The names must match team_colors in settings.toml." },
  { id: "gameNumber", label: "X is the game number in the season", kind: "check", charts: ["line"], when: () => !!gameNumberSpec(),
    help: "Each team's games in date order: 1 is its first game of the season." },
];
function optionValue(spec) { return state.opts[spec.id]; }
function renderOptions() {
  const visible = OPTION_SPECS.filter(s => s.charts.includes(state.chart) && (!s.when || s.when()));
  $("options-card").hidden = !visible.length;
  $("options-body").innerHTML = visible.map(s => {
    const id = `opt-${s.id}`, v = optionValue(s);
    const help = s.help ? `<span class="def">${esc(s.help)}</span>` : "";
    if (s.kind === "check") return `<label class="check" for="${id}"><input type="checkbox" id="${id}" data-opt="${s.id}"${v ? " checked" : ""}>${s.label}</label>${help}`;
    if (s.kind === "select") {
      const options = (typeof s.options === "function" ? s.options() : s.options).map(([val, label]) => `<option value="${esc(val)}"${val === v ? " selected" : ""}>${esc(label)}</option>`).join("");
      return `<label class="field" for="${id}">${s.label}<select id="${id}" data-opt="${s.id}">${options}</select>${help}</label>`;
    }
    if (s.kind === "number") return `<label class="field" for="${id}">${s.label}<input type="number" id="${id}" data-opt="${s.id}" min="${s.min}" max="${s.max}" value="${v}">${help}</label>`;
    return `<label class="field" for="${id}">${s.label}<input type="text" id="${id}" data-opt="${s.id}" value="${esc(v)}" autocomplete="off">${help}</label>`;
  }).join("");
}
$("options-body").addEventListener("change", e => {
  const el = e.target, id = el.dataset.opt; if (!id) return;
  const spec = OPTION_SPECS.find(s => s.id === id);
  state.opts[id] = el.type === "checkbox" ? el.checked : spec.kind === "number" ? Number(el.value) : el.value;
  if (spec.reflow) renderOptions();
  render();
});

const COLUMN_OPTIONS = ["weight", "compare", "facet", "playBy"];
/** The column options a chart type reads: a choice left over from another type reads nothing. */
function columnOptions(chart, opts) {
  return COLUMN_OPTIONS.filter(id => opts[id] && OPTION_SPECS.find(spec => spec.id === id).charts.includes(chart)).map(id => opts[id]);
}
/** The columns the chart's options read beyond its own fields. */
function extraColumns() {
  const o = state.opts, out = columnOptions(state.chart, o).filter(name => columnInfo(name));
  if (state.chart === "line" && o.gameNumber) { const s = gameNumberSpec(); if (s) out.push(s.season, s.team, s.time, s.key); }
  return out;
}

