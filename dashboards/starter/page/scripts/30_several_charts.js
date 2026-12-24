/* Shows several small charts side by side (one for each season, for example), or plays them like a film. */
// ---------------------------------------------------------------- several charts at once
// One chart is "drawn on" a surface: the page's own, a panel of small multiples, or a card of the board. A chart is a
// spec ({ table, chart, fields, filters, opts }); withSpec puts it in `state` and the surface in `surface` for the
// synchronous drawing and puts both back, so DRAW needs no change to draw anywhere.
const MAX_FACETS = 12, MAX_FRAMES = 40;
const specOf = () => structuredClone({ table: state.table, chart: state.chart, fields: state.fields, filters: state.filters, opts: state.opts });

function withSpec(spec, surf, work) {
  const saved = { table: state.table, chart: state.chart, fields: state.fields, filters: state.filters, opts: state.opts }, savedSurface = surface;
  Object.assign(state, { table: spec.table, chart: spec.chart, fields: spec.fields, filters: spec.filters, opts: { ...OPT_DEFAULTS, ...(spec.opts || {}) } });
  surface = surf;
  try { return work(); } finally { Object.assign(state, saved); surface = savedSurface; }
}

/** A canvas box, an SVG container and a rows grid inside ``holder``: what DRAW draws on. */
function makeSurface(holder, boxClass) {
  const box = document.createElement("div"), canvas = document.createElement("canvas"), heat = document.createElement("div"), grid = document.createElement("div");
  const frame = document.createElement("div");
  box.className = boxClass; frame.className = "chart-fit"; frame.append(canvas); box.append(frame);
  heat.hidden = grid.hidden = true; heat.className = "mini-heat";
  holder.append(box, heat, grid);
  return { box, canvas, heat, grid, chart: null };
}
const disposeSurface = surf => { if (surf.chart) { surf.chart.destroy(); surf.chart = null; } };

/** The columns a stored chart names that its table no longer has. */
function missingColumns(spec) {
  const has = new Set(TABLES.get(spec.table).columns.map(c => c.name));
  const named = CHARTS[spec.chart].fields.flatMap(f => f.kind === "column" ? [spec.fields[f.id]] : f.kind === "group" ? [spec.fields[f.id]].flat()
    : f.kind === "columns" ? spec.fields[`${f.id}_${spec.chart}`] || [] : []);
  return [...named, ...(spec.filters || []).map(f => f.column), ...columnOptions(spec.chart, spec.opts || {})].filter(name => name && !has.has(name));
}
/**
 * Draw ``spec`` on ``surf``. ``extraFilters`` are added to the spec's own; with ``shareDomain`` the bins of every
 * panel come from the rows that pass the spec's own filters only, so panels are comparable.
 */
async function drawSpec(spec, surf, { extraFilters = [], shareDomain = false, admit } = {}) {
  const s = structuredClone(spec), own = (s.filters || []).length;
  s.filters = [...(s.filters || []), ...extraFilters];
  const gone = missingColumns(s);
  if (gone.length) throw new ChartMessage(`${gone[0]} is no longer a column of ${s.table}.`);   // never draw another in its place
  const names = withSpec(s, surf, () => { ensureFields(); return neededNames(); });
  const tooWide = tooWideMessage(TABLES.get(s.table), names);
  if (tooWide) throw new ChartMessage(extraFilters.length ? `${tooWide} Clearing the linked selection frees columns too.` : tooWide);
  admit?.(TABLES.get(s.table), names);
  const cols = await loadColumns(TABLES.get(s.table), names);
  return withSpec(s, surf, () => {
    ensureFields();
    const rows = meta().rows;
    if (shareDomain) {
      const all = state.filters; state.filters = all.slice(0, own);
      domainRows = rowMask(cols, rows).keep; state.filters = all;
    }
    try { return drawWithOptions(cols, rowMask(cols, rows).keep); } finally { domainRows = null; }
  });
}

// -------- small multiples
let facetSurfaces = [];
function clearFacets() { facetSurfaces.forEach(disposeSurface); facetSurfaces = []; $("facets").innerHTML = ""; }
/** The same axes on every panel: linear axes take the widest range any panel needs. */
function shareAxes(charts) {
  for (const axis of ["x", "y"]) {
    const scales = charts.map(c => c.scales[axis]);
    if (!scales.length || scales.some(s => !s || s.type !== "linear")) continue;
    const lo = Math.min(...scales.map(s => s.min)), hi = Math.max(...scales.map(s => s.max));
    for (const c of charts) { c.options.scales[axis].min = lo; c.options.scales[axis].max = hi; c.update("none"); }
  }
}
async function drawFacets(keep) {
  const o = state.opts, column = o.facet, info = columnInfo(column);
  if (state.fields.group.length) throw new ChartMessage("Small multiples cannot be combined with a split: clear the split, or choose no small multiples.");
  const values = (await loadColumns(meta(), [column]))[column];
  const present = [...new Set(keep.map(i => values[i]).filter(v => v !== null && v !== undefined))];
  if (present.length < 2) throw new ChartMessage(`${column} has fewer than two values among the rows passing the filters.`);
  if (present.length > MAX_FACETS) throw new ChartMessage(`${column} has ${present.length} values; small multiples draw at most ${MAX_FACETS} panels. Filter it, or choose a column with fewer values.`);
  if (info.role === "category" && present.some(v => String(v).includes(","))) throw new ChartMessage(`${column} has values with commas, which a filter cannot select one at a time.`);
  present.sort((a, b) => (typeof a === "number" ? a - b : String(a).localeCompare(String(b))));
  const spec = specOf(); spec.opts.facet = "";
  clearFacets(); destroyChart(); showSurface("none");
  $("facets").hidden = false;
  const panels = present.map(value => {
    const figure = document.createElement("figure"), caption = document.createElement("figcaption");
    caption.innerHTML = `<span>${esc(column)} = ${esc(String(value))}</span><small></small>`;
    figure.append(caption); $("facets").append(figure);
    const surf = makeSurface(figure, "facet-box"); facetSurfaces.push(surf);
    return { value, figure, surf, small: caption.querySelector("small") };
  });
  const filterOf = v => info.role === "category" ? { column, values: String(v) } : { column, min: v, max: v };
  const done = await Promise.all(panels.map(p => drawSpec(spec, p.surf, { extraFilters: [filterOf(p.value)], shareDomain: true }).then(out => ({ ...p, out }), error => ({ ...p, error }))));
  for (const d of done) {
    if (d.out) d.small.textContent = d.out.note.split(" · ")[0];
    else { disposeSurface(d.surf); d.surf.box.hidden = true; d.figure.insertAdjacentHTML("beforeend", `<div class="facet-message">No chart: ${esc(d.error.message || String(d.error))}</div>`); }
  }
  const good = done.filter(d => d.out);
  if (!good.length) throw done[0].error ?? new ChartMessage("No panel could be drawn.");
  shareAxes(good.map(d => d.surf.chart).filter(Boolean));
  const first = good[0].out;
  return {
    title: `${first.title}, one panel per ${column}`,
    note: `${counted(keep.length, "row")} pass the filters · ${panels.length} panels on shared axes${good.length < panels.length ? ` · ${panels.length - good.length} without rows to draw` : ""}`,
    sql: good.map(d => `-- Panel: ${column} = ${d.value}\n${d.out.sql}`).join("\n\n"),
    noPicture: true,
    table: first.table ? () => {
      const parts = good.map(d => ({ value: d.value, t: d.out.table() }));
      return { head: [column, ...parts[0].t.head], rows: parts.flatMap(p => p.t.rows.map(r => [p.value, ...r])) };
    } : null,
    summaryColumns: [...(first.summaryColumns || []), column],
  };
}

// -------- play through the values of a column: one frame per value, on scales fixed to all frames
const play = { index: 0, timer: null, by: "", peak: { key: "", value: 0 } };
function stopPlay() { clearInterval(play.timer); play.timer = null; $("play-toggle").textContent = "Play"; $("play-toggle").setAttribute("aria-label", "Play"); }
function startPlay() {
  $("play-toggle").textContent = "Pause"; $("play-toggle").setAttribute("aria-label", "Pause");
  play.timer = setInterval(() => { const last = Number($("play-slider").max); play.index = play.index >= last ? 0 : play.index + 1; render(); }, 1000);
}
$("play-toggle").addEventListener("click", () => { if (play.timer) stopPlay(); else startPlay(); });
$("play-slider").addEventListener("input", e => { play.index = Number(e.target.value); render(); });

/** The tallest bar (or curve) of any frame, so the vertical scale does not jump between frames. */
function histogramPeak(cols, keep, frames, by) {
  const key = JSON.stringify([state.table, state.fields, state.filters, state.opts, keep.length]);
  if (play.peak.key === key) return play.peak.value;
  const holder = document.createElement("div");
  holder.style.cssText = "position:fixed;left:-10000px;top:0;width:640px;height:300px";
  document.body.append(holder);
  const surf = makeSurface(holder, "board-box"), savedSurface = surface;
  let peak = 0;
  try {
    surface = surf; domainRows = keep;   // the same bins as the frame on show
    for (const v of frames) {
      const rows = keep.filter(i => by[i] === v);
      if (!rows.length) continue;
      for (const r of DRAW.histogram(cols, rows).table().rows) for (const cell of r.slice(1)) peak = Math.max(peak, Number(cell) || 0);
    }
  } finally { domainRows = null; surface = savedSurface; disposeSurface(surf); holder.remove(); }
  play.peak = { key, value: peak };
  return peak;
}
function drawPlayFrame(cols, keep) {
  const o = state.opts, by = cols[o.playBy];
  if (state.chart === "scatter" && o.style === "hex") throw new ChartMessage("Play works on points, not hexagons: set “Draw the points as” to Points.");
  const frames = sortedNumbers([...new Set(keep.filter(i => finite(by[i])).map(i => by[i]))]);
  if (frames.length < 2) throw new ChartMessage(`${o.playBy} has fewer than two values among the rows passing the filters.`);
  if (frames.length > MAX_FRAMES) throw new ChartMessage(`${o.playBy} has ${frames.length} values; play shows at most ${MAX_FRAMES} frames. Choose a column with fewer values, for example season.`);
  if (play.by !== o.playBy) { play.by = o.playBy; play.index = 0; stopPlay(); }
  play.index = Math.max(0, Math.min(frames.length - 1, play.index));
  const value = frames[play.index], saved = state.filters;
  state.filters = [...saved, { column: o.playBy, min: value, max: value }];
  domainRows = keep;
  let out;
  try { out = drawWithOptions(cols, keep.filter(i => by[i] === value)); } finally { domainRows = null; state.filters = saved; }
  const chart = surface.chart;
  if (chart && state.chart === "scatter") {
    const xs = cols[state.fields.x], ys = cols[state.fields.y], both = keep.filter(i => finite(xs[i]) && finite(ys[i]));
    const range = v => [Math.min(...both.map(i => v[i])), Math.max(...both.map(i => v[i]))];
    [chart.options.scales.x.min, chart.options.scales.x.max] = range(xs);
    [chart.options.scales.y.min, chart.options.scales.y.max] = range(ys);
    chart.update("none");
  } else if (chart && state.chart === "histogram") {
    chart.options.scales.y.min = 0; chart.options.scales.y.max = histogramPeak(cols, keep, frames, by) * 1.05;
    chart.update("none");
  }
  $("play-bar").hidden = false;
  $("play-slider").max = String(frames.length - 1); $("play-slider").value = String(play.index);
  $("play-label").textContent = `${o.playBy} = ${fmt(value)} · frame ${play.index + 1} of ${frames.length} · bins and axes are fixed to all ${frames.length} frames`;
  out.title = `${out.title}, ${o.playBy} = ${fmt(value)}`;
  out.sql = `-- Frame ${o.playBy} = ${fmt(value)}; the scales use all frames\n${out.sql}`;
  return out;
}

