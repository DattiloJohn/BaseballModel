/* Draws the business charts: stacked bars, pie, funnel, waterfall, Pareto, radar, area, bubble, gauge and number cards. */
// ---------------------------------------------------------------- drawing the more chart types
const measureTitle = f => (f.agg === "count" ? "Rows" : `${AGGREGATIONS[f.agg].label} of ${f.y}`);
/** Category indexes in the order the chart shows them: by label, or by `values` (largest first). */
function categoryOrder(cats, values, sortKey) {
  const order = cats.keys.map((_, i) => i);
  if (sortKey === "value") order.sort((a, b) => (values[b] ?? -Infinity) - (values[a] ?? -Infinity) || compareKeys(cats.keys[a], cats.keys[b]));
  else order.sort((a, b) => compareKeys(cats.keys[a], cats.keys[b]));
  return order;
}
/** The measure per category (and split), the same statement the bars run. */
function categorySql({ withSplit = false, extraWhere = [] } = {}) {
  const f = state.fields, split = withSplit && f.group.length;
  return measureStatement({ keys: `${q(f.x)}${split ? ", " + splitSql() : ""}`, from: fromSql(),
    where: sqlWhere([`${q(f.x)} IS NOT NULL`, ...(split ? f.group.map(n => `${q(n)} IS NOT NULL`) : []), ...extraWhere]),
    y: f.agg === "count" ? null : f.y, aggKey: f.agg, ciKind: null, weight: null, ranks: [], order: "ALL" });
}
/** The numbers behind a category chart: one row per category and split. */
const categoryTable = (c, order, extra = []) => () => ({
  head: [state.fields.x, ...(c.g ? [splitLabel()] : []), "value", "n", ...extra.map(e => e.name)],
  rows: c.groups.shown.flatMap((gk, k) => order.flatMap((i, j) => (c.counts[k][i] || c.values[k][i] !== null ? [[c.cats.label(c.cats.keys[i]), ...(c.g ? [gk] : []), c.values[k][i], c.counts[k][i], ...extra.map(e => e.at(k, i, j))]] : []))),
});
/** Tall category lists scroll: the chart grows with its rows and the value axis moves to the top. */
let tallRows = 0;   // set when a chart grew past its box, so its note can say it scrolls
function growForRows(opts, rows, perRow) {
  const tall = rows * chartPx(perRow) + 80;
  if (tall > (surface.box.clientHeight || chartFit())) { surface.canvas.parentElement.style.height = `${tall}px`; opts.scales.x.position = "top"; tallRows = rows; }
}
/** Chart.js options for a chart without Cartesian axes (pie, radar and the like). */
function roundOptions() { const o = baseOptions({}); delete o.scales; delete o.interaction; return o; }
function radialScale() {
  const grid = token("--grid"), ink2 = token("--ink-2"), muted = token("--muted");
  return { beginAtZero: true, grid: { color: grid }, angleLines: { color: grid }, pointLabels: { color: ink2, font: { family: token("--body"), size: chartPx(11) } },
    ticks: { color: muted, backdropColor: "transparent", font: { family: token("--mono"), size: chartPx(10) }, callback: v => fmt(v), maxTicksLimit: surface.box.clientWidth < 520 ? 3 : 6 } };
}
// labels drawn on the marks: percentages on slices, values on bars, names beside bubbles, big numbers in cards and gauges
const halo = (ctx, text, x, y, width) => { ctx.lineWidth = 3; ctx.strokeStyle = token("--surface"); ctx.strokeText(text, x, y, width); ctx.fillStyle = token("--ink"); ctx.fillText(text, x, y, width); };
Chart.register({
  id: "markLabels",
  afterDatasetsDraw(c) {
    const { ctx } = c;
    ctx.save(); ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = `600 ${chartPx(11.5)}px ${token("--body")}`;
    const slices = c.options.plugins.markLabels?.slices;
    if (slices) c.getDatasetMeta(0).data.forEach((arc, i) => { if (slices[i]) { const p = arc.tooltipPosition(); halo(ctx, slices[i], p.x, p.y); } });
    c.data.datasets.forEach((d, di) => {
      if (!d.markLabels || !c.isDatasetVisible(di)) return;
      const elements = c.getDatasetMeta(di).data;
      if (d.labelSide === "right") {
        const placed = [], height = chartPx(14);
        elements.map((el, i) => ({ el, text: d.markLabels[i] })).filter(l => l.text).sort((a, b) => (b.el.options?.radius || 0) - (a.el.options?.radius || 0)).forEach(({ el, text }) => {
          const gap = (el.options?.radius || 0) + 4, wide = ctx.measureText(text).width, flip = el.x + gap + wide > c.width - 4;
          const box = { x: flip ? el.x - gap - wide : el.x + gap, y: el.y - height / 2, w: wide, h: height };
          if (placed.some(o => box.x < o.x + o.w && o.x < box.x + box.w && box.y < o.y + o.h && o.y < box.y + box.h)) return;
          placed.push(box); ctx.textAlign = flip ? "right" : "left"; halo(ctx, text, flip ? el.x - gap : el.x + gap, el.y);
        });
        ctx.textAlign = "center";
        return;
      }
      elements.forEach((el, i) => {
        const text = d.markLabels[i]; if (!text) return;
        const p = el.getCenterPoint ? el.getCenterPoint() : el, room = el.width > 0 && c.options.indexAxis !== "y" ? Math.max(1, el.width - 2) : undefined;
        if (room !== undefined && ctx.measureText(text).width > room * 1.5) return;   // a squeezed label cannot be read; the tooltip has the number
        halo(ctx, text, p.x, p.y, room);
      });
    });
    ctx.restore();
  },
});
// text in the middle of the plot: a gauge's value, or a row of KPI cards
Chart.register({
  id: "plotText",
  afterDraw(c) {
    const spec = c.options.plugins.plotText; if (!spec) return;
    const { ctx, chartArea: a } = c;
    ctx.save(); ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const family = token("--body");
    if (spec.center) {
      const x = (a.left + a.right) / 2, y = a.bottom - (a.bottom - a.top) * 0.18;
      ctx.fillStyle = token("--ink"); ctx.font = `600 ${chartPx(30)}px ${family}`; ctx.fillText(spec.center.value, x, y - chartPx(14));
      ctx.fillStyle = token("--muted"); ctx.font = `${chartPx(12.5)}px ${family}`; ctx.fillText(spec.center.label, x, y + chartPx(14));
    }
    if (spec.cards) {
      const cards = spec.cards, cols = Math.min(cards.length, Math.max(1, Math.floor(a.width / chartPx(190)))), rows = Math.ceil(cards.length / cols);
      const w = a.width / cols, h = Math.min(chartPx(130), a.height / rows);
      cards.forEach((card, i) => {
        const x0 = a.left + (i % cols) * w, y0 = a.top + Math.floor(i / cols) * h, pad = chartPx(6);
        ctx.fillStyle = token("--wash"); ctx.strokeStyle = token("--rule"); ctx.beginPath(); ctx.roundRect(x0 + pad, y0 + pad, w - 2 * pad, h - 2 * pad, 8); ctx.fill(); ctx.stroke();
        ctx.fillStyle = token("--muted"); ctx.font = `${chartPx(12)}px ${family}`; ctx.fillText(card.label, x0 + w / 2, y0 + h * 0.25, w - 4 * pad);
        ctx.fillStyle = token("--ink"); ctx.font = `600 ${chartPx(28)}px ${family}`; ctx.fillText(card.value, x0 + w / 2, y0 + h * 0.54, w - 4 * pad);
        ctx.fillStyle = token("--muted"); ctx.font = `${chartPx(11)}px ${family}`; ctx.fillText(card.sub, x0 + w / 2, y0 + h * 0.8, w - 4 * pad);
      });
    }
    ctx.restore();
  },
});
/** A chart with a plot area but no axes, for the plugins above to draw on. */
function textCanvasChart(spec) {
  const opts = baseOptions({}); delete opts.interaction;
  for (const s of Object.values(opts.scales)) s.display = false;
  opts.plugins.plotText = spec; opts.plugins.tooltip.enabled = false;
  return new Chart(surface.canvas, { type: "scatter", data: { datasets: [] }, options: opts });
}

// ---- stacked bars and 100% stacked bars
function drawStacked(cols, keep) {
  const f = state.fields, percent = CHARTS[state.chart].fixed.layout === "percent";
  const c = categoryCells(cols, keep, {});
  const { cats, groups, g, rows, values } = c;
  const totals = cats.keys.map((_, i) => values.reduce((s, series) => s + (finite(series[i]) ? series[i] : 0), 0));
  const order = categoryOrder(cats, totals, f.sort);
  const horizontal = cats.keys.length > 12, color = k => seriesColor(k, groups.shown.length);
  const datasets = groups.shown.map((gk, k) => ({
    label: gk === null ? measureTitle(f) : String(gk), actual: order.map(i => values[k][i]),
    data: order.map(i => (percent ? (totals[i] ? 100 * (values[k][i] ?? 0) / totals[i] : null) : values[k][i])),
    backgroundColor: color(k), borderRadius: 0, borderSkipped: false, categoryPercentage: 0.8, barPercentage: 0.92,
  }));
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: percent ? "Share of the category (%)" : measureTitle(f), indexAxis: horizontal ? "y" : "x" });
  opts.scales.x.stacked = opts.scales.y.stacked = true;
  if (percent) opts.scales[horizontal ? "x" : "y"].max = 100;
  opts.interaction = { mode: "index", intersect: false, axis: horizontal ? "y" : "x" };
  opts.plugins.tooltip.callbacks = { label: t => `${t.dataset.label}: ${fmt(t.dataset.actual[t.dataIndex])}${percent ? ` (${fmt(t.raw)}%)` : ""}` };
  if (horizontal) growForRows(opts, order.length, 18);
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets }, options: opts });
  let sql = categorySql({ withSplit: true });
  if (percent) sql = windowStatement(sql, `100 * value / sum(value) OVER (PARTITION BY ${q(f.x)}) AS share_pct`, "ALL");
  return {
    title: `${percent ? "Share of " : ""}${measureTitle(f)} by ${f.x}${g ? `, stacked by ${splitLabel()}` : ""}`,
    note: `${noteRows(rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""}${g ? splitNote(groups) : " · split by a column to stack"}${percent ? " · each bar adds to 100%" : ""}`,
    legend: g ? datasets.map((d, k) => [d.label, color(k)]) : null, sql,
    summaryColumns: [f.x, f.agg === "count" ? null : f.y, ...f.group].filter(Boolean),
    table: categoryTable(c, order, percent ? [{ name: "share_pct", at: (k, i) => (totals[i] ? 100 * (values[k][i] ?? 0) / totals[i] : null) }] : []),
  };
}

// ---- lollipop
function drawLollipop(cols, keep) {
  const f = state.fields, c = categoryCells(cols, keep, { splitOn: false });
  const { cats, rows, values, counts } = c;
  const order = categoryOrder(cats, values[0], f.sort), horizontal = cats.keys.length > 12, color = seriesColor(0, 1);
  const data = order.map(i => values[0][i]), labels = order.map(i => cats.label(cats.keys[i]));
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: measureTitle(f), indexAxis: horizontal ? "y" : "x" });
  opts.interaction = { mode: "index", intersect: false, axis: horizontal ? "y" : "x" };
  opts.plugins.tooltip.filter = t => t.datasetIndex === 1;
  opts.plugins.tooltip.callbacks = { label: t => `${measureTitle(f)}: ${fmt(t.raw)}, n = ${counts[0][order[t.dataIndex]].toLocaleString()}` };
  if (horizontal) growForRows(opts, order.length, 18);
  const dots = { type: "line", data, showLine: false, borderColor: color, backgroundColor: color, pointRadius: chartPx(6), pointHoverRadius: chartPx(8), indexAxis: horizontal ? "y" : "x" };
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels, datasets: [{ type: "bar", data, backgroundColor: alpha(color, 0.55), barThickness: 3 }, dots] }, options: opts });
  return {
    title: `${measureTitle(f)} by ${f.x}`,
    note: `${noteRows(rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""}`,
    legend: null, sql: categorySql(), summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean), table: categoryTable(c, order),
  };
}

// ---- pie, donut and polar area: the biggest parts, the rest folded into "Other"
function partsOf(c, n) {
  const parts = c.cats.keys.map((k, i) => ({ label: c.cats.label(k), value: c.values[0][i], n: c.counts[0][i] })).filter(p => finite(p.value) && p.value > 0).sort((a, b) => b.value - a.value || (a.label < b.label ? -1 : a.label > b.label ? 1 : 0));
  const cut = parts.length - n === 1 ? n + 1 : n, rest = parts.slice(cut), shown = parts.slice(0, cut);
  if (rest.length) shown.push({ label: `Other (${rest.length.toLocaleString()})`, value: rest.reduce((s, p) => s + p.value, 0), n: rest.reduce((s, p) => s + p.n, 0), other: true });
  return { parts: shown, total: parts.reduce((s, p) => s + p.value, 0), dropped: c.cats.keys.length - parts.length, folded: rest.length };
}
const partColors = parts => parts.map((p, i) => (p.other ? seriesColor(-1) : seriesColor(i, parts.length)));
const partsTable = (f, parts, total) => () => ({ head: [f.x, "value", "share_pct", "n"], rows: parts.map(p => [p.label, p.value, 100 * p.value / total, p.n]) });
function partsNote(c, p) {
  return `${noteRows(c.rows.length)} · the biggest ${p.parts.length - (p.folded ? 1 : 0)} of ${c.cats.total.toLocaleString()} values${p.folded ? `, the other ${p.folded.toLocaleString()} as “Other”` : ""}` +
    `${p.dropped ? ` · ${p.dropped.toLocaleString()} with a zero or negative total left out` : ""} · shares need a measure that adds up: count or sum`;
}
function drawRound(cols, keep) {
  const f = state.fields, shape = CHARTS[state.chart].fixed.shape, c = categoryCells(cols, keep, { splitOn: false, maxCats: Infinity });
  const p = partsOf(c, Math.max(2, Math.min(8, Number(f.top) || 6)));
  const foldedNote = partsNote(c, p);
  if (shape === "polarArea") p.parts = p.parts.filter(x => !x.other);   // the area of a folded “Other” cannot be compared with a single value
  if (!p.parts.length) throw new ChartMessage(`No positive ${measureTitle(f).toLowerCase()} to divide among the values of ${f.x}.`);
  const colors = partColors(p.parts);
  showSurface("chart"); destroyChart();
  const opts = roundOptions();
  if (shape === "doughnut") opts.cutout = "55%";
  if (shape === "polarArea") opts.scales = { r: radialScale() };
  opts.plugins.markLabels = { slices: p.parts.map(x => (x.value / p.total >= 0.05 ? `${Math.round(100 * x.value / p.total)}%` : "")) };
  opts.plugins.tooltip.callbacks = { label: t => `${t.label}: ${fmt(t.raw)} (${(100 * t.raw / p.total).toFixed(1)}%)` };
  surface.chart = new Chart(surface.canvas, { type: shape, data: { labels: p.parts.map(x => x.label), datasets: [{ data: p.parts.map(x => x.value), backgroundColor: colors, borderColor: token("--surface"), borderWidth: 2 }] }, options: opts });
  const leftOut = shape === "polarArea" && p.folded ? foldedNote.replace(/the biggest \d+ of/, `the biggest ${p.parts.length} of`).replace(/, the other (\S+) as “Other”/, ", the other $1 left out (a folded total is not comparable with one value)") : foldedNote;
  return { title: `${measureTitle(f)} by ${f.x}`, note: leftOut, legend: p.parts.map((x, i) => [x.label, colors[i]]), sql: categorySql(),
    summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean), table: partsTable(f, p.parts, p.total) };
}

// ---- funnel: stages from the biggest down, each bar centred
function drawFunnel(cols, keep) {
  const f = state.fields, c = categoryCells(cols, keep, { splitOn: false, maxCats: Infinity });
  const p = partsOf(c, Math.max(2, Math.min(12, Number(f.top) || 8)));
  const parts = p.parts.filter(x => !x.other), first = parts[0]?.value, color = seriesColor(0, 1);
  if (!parts.length) throw new ChartMessage(`No positive ${measureTitle(f).toLowerCase()} to draw as stages.`);
  const share = (i, base) => (base ? `${(100 * parts[i].value / base).toFixed(1)}%` : "—");
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ yTitle: measureTitle(f), indexAxis: "y" });
  opts.scales.x.min = -first / 2 * 1.02; opts.scales.x.max = first / 2 * 1.02; opts.scales.x.ticks.callback = v => fmt(Math.abs(v));
  opts.scales.x.grid = { display: false }; opts.scales.y.grid = { display: false };
  opts.interaction = { mode: "nearest", intersect: true, axis: "y" };
  opts.plugins.tooltip.callbacks = { label: t => [`${measureTitle(f)}: ${fmt(parts[t.dataIndex].value)}`, `${share(t.dataIndex, first)} of the first stage`, ...(t.dataIndex ? [`${share(t.dataIndex, parts[t.dataIndex - 1].value)} of the stage before`] : [])] };
  growForRows(opts, parts.length, 36);
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: parts.map(x => x.label), datasets: [{ data: parts.map(x => [-x.value / 2, x.value / 2]),
    backgroundColor: parts.map((x, i) => alpha(color, 1 - 0.55 * i / Math.max(1, parts.length - 1))), borderRadius: 3, borderSkipped: false, barPercentage: 0.92, categoryPercentage: 1,
    markLabels: parts.map(x => fmt(x.value)) }] }, options: opts });
  return { title: `${measureTitle(f)} by stage of ${f.x}`, note: `${noteRows(c.rows.length)} · the biggest ${parts.length} of ${c.cats.total.toLocaleString()} values, in order of size${c.cats.total > parts.length ? "; the rest are not stages and are left out" : ""}`, legend: null, sql: categorySql(),
    summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean),
    table: () => ({ head: [f.x, "value", "pct_of_first", "pct_of_previous", "n"], rows: parts.map((x, i) => [x.label, x.value, 100 * x.value / first, i ? 100 * x.value / parts[i - 1].value : null, x.n]) }) };
}

// ---- waterfall: each category adds to or takes from a running total
function drawWaterfall(cols, keep) {
  const f = state.fields, c = categoryCells(cols, keep, { splitOn: false });
  const { cats, rows, values, counts } = c;
  const order = categoryOrder(cats, values[0], f.sort).filter(i => finite(values[0][i]));
  if (!order.length) throw new ChartMessage(`No values of ${measureTitle(f).toLowerCase()} by ${f.x} to add up.`);
  let run = 0;
  const steps = order.map(i => { const start = run; run += values[0][i]; return { label: cats.label(cats.keys[i]), change: values[0][i], start, end: run, n: counts[0][i] }; });
  const bars = [...steps, { label: "Total", change: run, start: 0, end: run, total: true, n: steps.reduce((s, x) => s + x.n, 0) }];
  const pos = `rgb(${token("--pos-rgb")})`, neg = `rgb(${token("--neg-rgb")})`;
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: measureTitle(f) });
  opts.interaction = { mode: "index", intersect: false };
  opts.plugins.tooltip.callbacks = { label: t => { const b = bars[t.dataIndex]; return b.total ? `Total: ${fmt(b.end)}` : `${b.change >= 0 ? "+" : "−"}${fmt(Math.abs(b.change))} → running total ${fmt(b.end)}`; } };
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: bars.map(b => b.label), datasets: [{ data: bars.map(b => [b.start, b.end]),
    backgroundColor: bars.map(b => (b.total ? token("--ink-2") : b.change >= 0 ? pos : neg)), borderRadius: 3, borderSkipped: false, categoryPercentage: 0.9, barPercentage: 0.9,
    markLabels: bars.map(b => (b.total ? fmt(b.end) : `${b.change >= 0 ? "+" : "−"}${fmt(Math.abs(b.change))}`)) }] }, options: opts });
  return { title: `${measureTitle(f)} by ${f.x}, added up`, note: `${noteRows(rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""} · blue adds, red takes away, grey is the total`,
    legend: null, sql: windowStatement(categorySql(), `sum(value) OVER (ORDER BY ${f.sort === "value" ? `value DESC, ${q(f.x)}` : q(f.x)} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total`, f.sort === "value" ? "value DESC" : "ALL"),
    summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean),
    table: () => ({ head: [f.x, "change", "running_total", "n"], rows: bars.map(b => [b.label, b.change, b.end, b.n]) }) };
}

// ---- Pareto: bars from the biggest, and the share of the total they add up to (the right axis is that same total as a percentage)
function drawPareto(cols, keep) {
  const f = state.fields, c = categoryCells(cols, keep, { splitOn: false, maxCats: Infinity });
  const p = partsOf(c, Math.max(2, Math.min(40, Number(f.top) || 12)));
  if (!p.parts.length) throw new ChartMessage(`No positive ${measureTitle(f).toLowerCase()} to rank.`);
  const parts = p.parts; let run = 0;
  const cumulative = parts.map(x => (run += x.value, 100 * run / p.total)), color = seriesColor(0, 1), line = seriesColor(1, 2);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: measureTitle(f) });
  opts.scales.y.min = 0; opts.scales.y.max = p.total;
  opts.scales.y1 = { ...baseOptions({ yTitle: "Cumulative share (%)" }).scales.y, position: "right", min: 0, max: 100, grid: { drawOnChartArea: false } };
  opts.scales.y1.ticks.callback = v => `${v}%`;
  opts.interaction = { mode: "index", intersect: false };
  opts.plugins.tooltip.callbacks = { label: t => (t.dataset.yAxisID === "y1" ? `Cumulative: ${t.raw.toFixed(1)}%` : `${measureTitle(f)}: ${fmt(t.raw)} (${(100 * t.raw / p.total).toFixed(1)}%)`) };
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: parts.map(x => x.label), datasets: [
    { type: "bar", label: measureTitle(f), data: parts.map(x => x.value), backgroundColor: parts.map(x => (x.other ? seriesColor(-1) : color)), borderRadius: 3, borderSkipped: "start", categoryPercentage: 0.85, barPercentage: 0.9, order: 2 },
    { type: "line", label: "Cumulative share", data: cumulative, yAxisID: "y1", borderColor: line, backgroundColor: line, borderWidth: 2, pointRadius: 3, tension: 0, order: 1 }] }, options: opts });
  return { title: `Pareto of ${measureTitle(f).toLowerCase()} by ${f.x}`, note: partsNote(c, p).replace(/ · shares need.*$/, "") + " · both axes are the same total: the left in units, the right as a share of it",
    legend: [[measureTitle(f), color], ["Cumulative share", line]],
    sql: windowStatement(categorySql(), `100 * sum(value) OVER (ORDER BY value DESC, ${q(f.x)} ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) / sum(value) OVER () AS cumulative_pct`, "value DESC"),
    summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean),
    table: () => ({ head: [f.x, "value", "cumulative_pct", "n"], rows: parts.map((x, i) => [x.label, x.value, cumulative[i], x.n]) }) };
}

// ---- bars and a line: two measures over the same categories, on one axis unless the line asks for its own
function drawCombo(cols, keep) {
  const f = state.fields, y2 = f.y2 || (f.agg === "count" ? null : f.y), wantY2 = f.agg2 !== "count" && !!y2, agg2 = wantY2 ? f.agg2 : "count";
  const bars = categoryCells(cols, keep, { splitOn: false }), line = categoryCells(cols, keep, { splitOn: false, y: y2, aggKey: agg2 });
  const { cats, rows } = bars, order = categoryOrder(cats, bars.values[0], f.sort);
  const name2 = wantY2 ? `${AGGREGATIONS[agg2].label} of ${y2}` : "Rows", color = seriesColor(0, 2), color2 = seriesColor(1, 2);
  const same = name2 === measureTitle(f), nameBars = same ? `${measureTitle(f)} (bars)` : measureTitle(f), nameLine = same ? `${name2} (line)` : name2;
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: f.ownAxis ? measureTitle(f) : `${measureTitle(f)} and ${name2}` });
  if (f.ownAxis) opts.scales.y1 = { ...baseOptions({ yTitle: name2 }).scales.y, position: "right", grid: { drawOnChartArea: false } };
  opts.interaction = { mode: "index", intersect: false };
  opts.plugins.tooltip.callbacks = { label: t => `${t.dataset.label}: ${fmt(t.raw)}` };
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets: [
    { type: "bar", label: nameBars, data: order.map(i => bars.values[0][i]), backgroundColor: alpha(color, 0.85), borderRadius: 3, borderSkipped: "start", order: 2 },
    { type: "line", label: nameLine, data: order.map(i => line.values[0][i]), yAxisID: f.ownAxis ? "y1" : "y", borderColor: color2, backgroundColor: color2, borderWidth: 2, pointRadius: 3, tension: 0, order: 1 }] }, options: opts });
  const sqlColumn = (agg, y) => `${AGGREGATIONS[agg].sql(y ? q(y) : "")}`;
  const sql = `SELECT ${q(f.x)}, ${sqlColumn(f.agg, f.agg === "count" ? null : f.y)} AS bar_value, ${sqlColumn(agg2, wantY2 ? y2 : null)} AS line_value, ${f.agg === "count" ? "count(*)" : `count(${q(f.y)})`} AS n\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`])}\nGROUP BY ALL\nORDER BY ALL;`;
  return { title: `${measureTitle(f)} (bars) and ${name2} (line) by ${f.x}`, note: `${noteRows(rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""}${f.ownAxis ? " · the line reads on the right axis" : " · one axis for both: pick a measure on a similar scale or give the line its own axis"}`,
    legend: [[nameBars, color], [nameLine, color2]], sql, summaryColumns: [f.x, f.agg === "count" ? null : f.y, wantY2 ? y2 : null].filter(Boolean),
    table: () => ({ head: [f.x, "bar_value", "line_value", "n"], rows: order.map(i => [cats.label(cats.keys[i]), bars.values[0][i], line.values[0][i], bars.counts[0][i]]) }) };
}

// ---- radar: one spoke for each category, one outline for each split value
function drawRadar(cols, keep) {
  const f = state.fields, c = categoryCells(cols, keep, { maxCats: Math.max(3, Math.min(12, Number(f.top) || 8)) });
  const { cats, groups, g, rows, values } = c, order = categoryOrder(cats, values[0], "label"), color = k => seriesColor(k, groups.shown.length);
  if (cats.keys.length < 3) throw new ChartMessage(`${f.x} has ${cats.keys.length} value${cats.keys.length === 1 ? "" : "s"}: a radar needs at least 3 spokes.`);
  showSurface("chart"); destroyChart();
  const opts = roundOptions(); opts.scales = { r: radialScale() };
  opts.plugins.tooltip.callbacks = { label: t => `${t.dataset.label}: ${fmt(t.raw)}` };
  surface.chart = new Chart(surface.canvas, { type: "radar", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets: groups.shown.map((gk, k) => ({
    label: gk === null ? measureTitle(f) : String(gk), data: order.map(i => values[k][i]), borderColor: color(k), backgroundColor: alpha(color(k), 0.18), borderWidth: 2, pointRadius: 3, pointBackgroundColor: color(k) })) }, options: opts });
  return { title: `${measureTitle(f)} by ${f.x}${g ? `, one outline for each ${splitLabel()}` : ""}`, note: `${noteRows(rows.length)} · ${cats.keys.length} spokes${cats.total > cats.keys.length ? ` (the most common of ${cats.total.toLocaleString()} values)` : ""}${g ? splitNote(groups) : ""} · every spoke shares one scale`,
    legend: g ? groups.shown.map((gk, k) => [String(gk), color(k)]) : null, sql: categorySql({ withSplit: true }), summaryColumns: [f.x, f.agg === "count" ? null : f.y, ...f.group].filter(Boolean), table: categoryTable(c, order) };
}

// ---- over time: area, stacked area, 100% stacked area, stream and step line
/** Running tops of each layer: from 0, or from half the total below zero for a stream; as shares of the total for 100%. */
function stackLayers(values, layout) {
  const n = values[0].length, total = Array.from({ length: n }, (_, j) => values.reduce((s, v) => s + (finite(v[j]) ? v[j] : 0), 0));
  const run = Array.from({ length: n }, (_, j) => (layout === "stream" ? -total[j] / 2 : 0)), base = run.slice();
  const tops = values.map(v => v.map((x, j) => (run[j] += (finite(x) ? x : 0) * (layout === "percent" ? (total[j] ? 100 / total[j] : 0) : 1))));
  return { tops, base, total };
}
function drawArea(cols, keep) {
  const f = state.fields, layout = CHARTS[state.chart].fixed.layout, stacked = ["stack", "percent", "stream"].includes(layout);
  const info = columnInfo(f.x), xs = cols[f.x], agg = AGGREGATIONS[f.agg], ys = f.agg === "count" ? null : cols[f.y];
  const g = splitValues(cols), rows = keep.filter(i => finite(xs[i]));
  if (!rows.length) throw new ChartMessage(`No values of ${f.x} pass the filters.`);
  const { key, keyLabel, sqlKey } = timeKey(rows, xs, info, f.x, f.bucket);
  const groups = g ? groupKeys(g, rows) : { shown: [null], index: new Map([[null, 0]]), total: 1 };
  const cells = groups.shown.map(() => new Map());
  for (const i of rows) {
    const k = g ? groups.index.get(g[i]) : 0; if (k === undefined) continue;
    const kx = key(xs[i]); let list = cells[k].get(kx); if (!list) cells[k].set(kx, list = []);
    list.push(ys ? ys[i] : 1);
  }
  const at = [...new Set(cells.flatMap(m => [...m.keys()]))].sort((a, b) => a - b);
  const values = cells.map(m => at.map(x => (m.has(x) ? agg.fn(m.get(x)) : null)));
  const counts = cells.map(m => at.map(x => (m.has(x) ? (ys ? countFinite(m.get(x)) : m.get(x).length) : 0)));
  const color = k => seriesColor(k, groups.shown.length), label = k => (groups.shown[k] === null ? measureTitle(f) : String(groups.shown[k]));
  const dots = at.length <= 60 ? 2 : 0;
  let datasets;
  if (stacked) {
    const { tops, base } = stackLayers(values, layout);
    datasets = tops.map((top, k) => ({ label: label(k), actual: values[k], data: at.map((x, j) => ({ x, y: top[j] })), fill: k === 0 && layout !== "stream" ? "origin" : "-1",
      backgroundColor: alpha(color(k), 0.78), borderColor: color(k), borderWidth: 1, pointRadius: 0, pointHoverRadius: 4, tension: 0, order: -k }));
    if (layout === "stream") datasets.unshift({ label: "baseline", isBase: true, data: at.map((x, j) => ({ x, y: base[j] })), fill: false, borderWidth: 0, pointRadius: 0, pointHoverRadius: 0, order: 1 });
  } else {
    datasets = values.map((v, k) => ({ label: label(k), data: at.map((x, j) => ({ x, y: v[j] })), borderColor: color(k), backgroundColor: alpha(color(k), layout === "area" ? 0.28 : 1),
      fill: layout === "area" ? "origin" : false, stepped: layout === "step" ? "after" : false, borderWidth: 2, pointRadius: dots, pointHoverRadius: 4, tension: 0 }));
  }
  showSurface("chart"); destroyChart();
  const yTitle = layout === "percent" ? "Share of the total (%)" : layout === "stream" ? `${measureTitle(f)} (the band's thickness)` : measureTitle(f);
  const opts = baseOptions({ xTitle: f.x, yTitle, xType: "linear" });
  opts.scales.x.ticks.callback = v => keyLabel(v);
  if (layout === "percent") { opts.scales.y.min = 0; opts.scales.y.max = 100; }
  if (layout === "area" || layout === "stack") opts.scales.y.beginAtZero = true;
  if (layout === "stream") opts.scales.y.ticks.display = false;
  opts.interaction = { mode: "index", intersect: false, axis: "x" };
  opts.plugins.tooltip.filter = t => !t.dataset.isBase;
  opts.plugins.tooltip.callbacks = { title: items => (items.length ? keyLabel(items[0].parsed.x) : ""), label: t => `${t.dataset.label}: ${fmt(stacked ? t.dataset.actual[t.dataIndex] : t.parsed.y)}` };
  surface.chart = new Chart(surface.canvas, { type: "line", data: { datasets }, options: opts });
  const keys = `${sqlKey} AS x${g ? ", " + splitSql() : ""}`, split = g ? f.group.map(n => `${q(n)} IS NOT NULL`) : [];
  let sql = measureStatement({ keys, from: fromSql(), where: sqlWhere([`${q(f.x)} IS NOT NULL`, ...split]), y: ys ? f.y : null, aggKey: f.agg, ciKind: null, weight: null, ranks: [], order: "ALL" });
  if (layout === "percent") sql = windowStatement(sql, "100 * value / sum(value) OVER (PARTITION BY x) AS share_pct", "ALL");
  const notes = { stack: " · layers add up", percent: " · each period adds to 100%", stream: " · layers centred on a flowing baseline: read thickness, not height", area: " · areas overlap", step: " · the value holds until the next period" };
  return { title: `${yTitle} by ${f.x}${g ? `, split by ${splitLabel()}` : ""}`, note: `${noteRows(rows.length)} · ${counted(at.length, "point")}${g ? splitNote(groups) : ""}${notes[layout]}${stacked && !g ? " · split by a column to see layers" : ""}`,
    legend: g ? groups.shown.map((gk, k) => [String(gk), color(k)]) : null, sql, summaryColumns: [f.x, ys ? f.y : null, ...f.group].filter(Boolean),
    table: () => ({ head: ["x", ...(g ? [splitLabel()] : []), "value", "n"], rows: groups.shown.flatMap((gk, k) => at.map((x, j) => [keyLabel(x), ...(g ? [gk] : []), values[k][j], counts[k][j]]).filter(r => r.at(-1))) }) };
}

/** The split's key as one text value, the way the page joins several columns. */
const splitKeySql = () => `concat_ws('${SPLIT_JOIN}', ${state.fields.group.map(n => `CAST(${q(n)} AS VARCHAR)`).join(", ")})`;
// ---- slope (the first and last period) and bump (the rank in every period)
function periodCells(cols, keep) {
  const f = state.fields, g = splitValues(cols);
  if (!g) throw new ChartMessage("Split by a column: each of its values becomes a line.");
  const c = categoryCells(cols, keep, {});
  if (c.cats.keys.length < 2) throw new ChartMessage(`${f.x} has only one value, so there is nothing to compare.`);
  return c;
}
function drawSlope(cols, keep) {
  const f = state.fields, c = periodCells(cols, keep), { cats, groups, rows, values } = c;
  const order = categoryOrder(cats, null, "label"), first = order[0], last = order.at(-1), color = k => seriesColor(k, groups.shown.length);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: measureTitle(f) });
  opts.interaction = { mode: "nearest", intersect: true };
  opts.layout = { padding: { left: 30, right: 30 } };
  opts.plugins.tooltip.callbacks = { label: t => { const v = values[t.datasetIndex]; return `${t.dataset.label}: ${fmt(v[first])} → ${fmt(v[last])} (${v[first] ? signed((100 * (v[last] - v[first])) / Math.abs(v[first]), 1) + "%" : "n/a"})`; } };
  surface.chart = new Chart(surface.canvas, { type: "line", data: { labels: [cats.label(cats.keys[first]), cats.label(cats.keys[last])], datasets: groups.shown.map((gk, k) => ({
    label: String(gk), data: [values[k][first], values[k][last]], borderColor: color(k), backgroundColor: color(k), borderWidth: 2, pointRadius: 5, pointHoverRadius: 7, tension: 0, spanGaps: false })) }, options: opts });
  return { title: `${measureTitle(f)}: ${cats.label(cats.keys[first])} to ${cats.label(cats.keys[last])}, by ${splitLabel()}`, note: `${noteRows(rows.length)}${splitNote(groups)} · only the first and last of ${cats.keys.length} periods`,
    legend: groups.shown.map((gk, k) => [String(gk), color(k)]), sql: categorySql({ withSplit: true }), summaryColumns: [f.x, f.agg === "count" ? null : f.y, ...f.group].filter(Boolean), table: categoryTable(c, order) };
}
function drawBump(cols, keep) {
  const f = state.fields, c = periodCells(cols, keep), { cats, groups, rows, values } = c;
  const order = categoryOrder(cats, null, "label"), color = k => seriesColor(k, groups.shown.length);
  const ranks = groups.shown.map(() => order.map(() => null));
  order.forEach((i, j) => groups.shown.map((_, k) => k).filter(k => finite(values[k][i])).sort((a, b) => values[b][i] - values[a][i] || (String(groups.shown[a]) < String(groups.shown[b]) ? -1 : 1)).forEach((k, r) => { ranks[k][j] = r + 1; }));
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: `Rank by ${measureTitle(f).toLowerCase()} (1 is highest)` });
  Object.assign(opts.scales.y, { reverse: true, min: 0.5, max: groups.shown.length + 0.5 }); opts.scales.y.afterBuildTicks = axis => { axis.ticks = groups.shown.map((_, r) => ({ value: r + 1 })); };
  opts.interaction = { mode: "nearest", intersect: true };
  opts.plugins.tooltip.callbacks = { label: t => `${t.dataset.label}: rank ${t.raw}, ${measureTitle(f).toLowerCase()} ${fmt(values[t.datasetIndex][order[t.dataIndex]])}` };
  surface.chart = new Chart(surface.canvas, { type: "line", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets: groups.shown.map((gk, k) => ({
    label: String(gk), data: ranks[k], borderColor: color(k), backgroundColor: color(k), borderWidth: 3, pointRadius: 6, pointHoverRadius: 8, tension: 0, spanGaps: false })) }, options: opts });
  return { title: `Rank of ${splitLabel()} by ${measureTitle(f).toLowerCase()}, each ${f.x}`, note: `${noteRows(rows.length)}${splitNote(groups)} · rank 1 has the largest value in that period · ties go in name order`,
    legend: groups.shown.map((gk, k) => [String(gk), color(k)]), sql: windowStatement(categorySql({ withSplit: true }), `row_number() OVER (PARTITION BY ${q(f.x)} ORDER BY value DESC, ${splitKeySql()}) AS rank`, "ALL", ` WHERE ${splitKeySql()} IN (${groups.shown.map(g => `'${String(g).replace(/'/g, "''")}'`).join(", ")})`),
    summaryColumns: [f.x, f.agg === "count" ? null : f.y, ...f.group].filter(Boolean),
    table: () => ({ head: [f.x, splitLabel(), "rank", "value", "n"], rows: groups.shown.flatMap((gk, k) => order.map((i, j) => [cats.label(cats.keys[i]), gk, ranks[k][j], values[k][i], c.counts[k][i]]).filter(r => r[2] !== null)) }) };
}

// ---- bubble: one bubble for each category, placed by two measures and sized by a third
function drawBubble(cols, keep) {
  const f = state.fields, agg = AGGREGATIONS[f.agg], xs = cols[f.x], mx = cols[f.mx], my = cols[f.my], ms = f.ms ? cols[f.ms] : null;
  const rows = keep.filter(i => xs[i] !== null && finite(mx[i]) && finite(my[i]) && (!ms || finite(ms[i])));
  if (!rows.length) throw new ChartMessage("No rows have a category, an X value and a Y value (and a size).");
  const cats = categoryLabels(xs, rows, columnInfo(f.x).role), at = new Map(cats.keys.map((k, i) => [k, i]));
  const cells = cats.keys.map(() => ({ x: [], y: [], s: [] }));
  for (const i of rows) { const c = at.get(xs[i]); if (c === undefined) continue; cells[c].x.push(mx[i]); cells[c].y.push(my[i]); cells[c].s.push(ms ? ms[i] : 1); }
  const points = cells.map((c, i) => ({ label: cats.label(cats.keys[i]), x: agg.fn(c.x), y: agg.fn(c.y), size: c.s.reduce((s, v) => s + v, 0), n: c.x.length })).filter(p => finite(p.x) && finite(p.y) && p.size > 0);
  if (!points.length) throw new ChartMessage("No bubble has an X, a Y and a size above zero.");
  const biggest = Math.max(...points.map(p => p.size)), radius = p => chartPx(4 + 22 * Math.sqrt(p.size / biggest)), color = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: `${agg.label} of ${f.mx}`, yTitle: `${agg.label} of ${f.my}`, xType: "linear" });
  opts.interaction = { mode: "nearest", intersect: true };
  opts.plugins.tooltip.callbacks = { label: t => { const p = points[t.dataIndex]; return [p.label, `X ${fmt(p.x)}, Y ${fmt(p.y)}`, `${ms ? `Size ${fmt(p.size)}, ` : ""}n = ${p.n.toLocaleString()}`]; } };
  surface.chart = new Chart(surface.canvas, { type: "bubble", data: { datasets: [{ label: f.x, data: points.map(p => ({ x: p.x, y: p.y, r: radius(p) })), backgroundColor: alpha(color, 0.5), borderColor: color, borderWidth: 1,
    markLabels: points.length <= 25 ? points.map(p => p.label) : null, labelSide: "right" }] }, options: opts });
  const sizeSql = ms ? `sum(${q(f.ms)})` : "count(*)";
  const sql = `SELECT ${q(f.x)}, ${agg.sql(q(f.mx))} AS x, ${agg.sql(q(f.my))} AS y, ${sizeSql} AS size, count(*) AS n\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`, `${q(f.mx)} IS NOT NULL`, `${q(f.my)} IS NOT NULL`, ...(ms ? [`${q(f.ms)} IS NOT NULL`] : [])])}\nGROUP BY ALL\nORDER BY ALL;`;
  return { title: `${agg.label} of ${f.my} against ${f.mx}, a bubble for each ${f.x}`, note: `${noteRows(rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""} · area is ${ms ? `the sum of ${f.ms}` : "the row count"}`,
    legend: null, sql, summaryColumns: [f.x, f.mx, f.my, f.ms].filter(Boolean), table: () => ({ head: [f.x, "x", "y", "size", "n"], rows: points.map(p => [p.label, p.x, p.y, p.size, p.n]) }) };
}

// ---- single values: a gauge, and cards for the whole table or each value of a split
function overallValue(cols, keep, agg, ys) { return agg.fn(ys ? keep.map(i => ys[i]) : keep); }
function singleSql(f, split) {
  const agg = AGGREGATIONS[f.agg], c = f.agg === "count" ? null : q(f.y), keys = split ? `${splitSql()}, ` : "";
  return `SELECT ${keys}${agg.sql(c)} AS value, ${c ? `count(${c})` : "count(*)"} AS n\n${fromSql()}${sqlWhere(split ? f.group.map(n => `${q(n)} IS NOT NULL`) : [])}${split ? "\nGROUP BY ALL\nORDER BY ALL" : ""};`;
}
function niceCeiling(v) { const m = 10 ** Math.floor(Math.log10(Math.abs(v) || 1)); return [1, 2, 2.5, 5, 10].map(s => s * m).find(s => s >= v) || 10 * m; }
function drawGauge(cols, keep) {
  const f = state.fields, agg = AGGREGATIONS[f.agg], ys = f.agg === "count" ? null : cols[f.y];
  const value = overallValue(cols, keep, agg, ys);
  if (!finite(value)) throw new ChartMessage(`There is no ${measureTitle(f).toLowerCase()} for these rows.`);
  const max = Number(f.max) > 0 ? Number(f.max) : niceCeiling(Math.max(value, 0) * 1.05 || 1), shown = Math.min(Math.max(value, 0), max);
  const color = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  const opts = roundOptions();
  Object.assign(opts, { rotation: -90, circumference: 180, cutout: "72%" });
  opts.plugins.plotText = { center: { value: fmt(value), label: measureTitle(f) } }; opts.plugins.tooltip.enabled = false;
  surface.chart = new Chart(surface.canvas, { type: "doughnut", data: { labels: ["Value", "Rest of the scale"], datasets: [{ data: [shown, max - shown], backgroundColor: [color, token("--grid")], borderWidth: 0 }] }, options: opts });
  return { title: measureTitle(f), note: `${noteRows(keep.length)} · scale 0 to ${fmt(max)}${value > max ? " · the value is beyond the scale" : value < 0 ? " · the value is below 0, so the arc is empty" : ""}${Number(f.max) > 0 ? "" : " · automatic maximum"}`,
    legend: null, sql: singleSql(f, false), summaryColumns: [ys ? f.y : null].filter(Boolean), table: () => ({ head: ["measure", "value", "scale_max"], rows: [[measureTitle(f), value, max]] }) };
}
function drawKpi(cols, keep) {
  const f = state.fields, agg = AGGREGATIONS[f.agg], ys = f.agg === "count" ? null : cols[f.y], g = splitValues(cols);
  if (!keep.length) throw new ChartMessage("No rows pass the filters.");
  const cards = [], one = (label, rows) => cards.push({ label, value: fmt(overallValue(cols, rows, agg, ys)), n: ys ? countFinite(rows.map(i => ys[i])) : rows.length, raw: overallValue(cols, rows, agg, ys) });
  let groups = null;
  if (g) {
    const rows = keep.filter(i => g[i] !== null); groups = groupKeys(g, keep);
    for (const gk of groups.shown) one(String(gk), rows.filter(i => g[i] === gk));
  } else one(measureTitle(f), keep);
  showSurface("chart"); destroyChart();
  surface.chart = textCanvasChart({ cards: cards.map(c => ({ label: c.label, value: c.value, sub: `n = ${c.n.toLocaleString()}` })) });
  return { title: g ? `${measureTitle(f)} for each ${splitLabel()}` : measureTitle(f), note: `${noteRows(keep.length)}${g ? splitNote(groups) : ""}`, legend: null, sql: singleSql(f, !!g),
    summaryColumns: [ys ? f.y : null, ...f.group].filter(Boolean), table: () => ({ head: [...(g ? [splitLabel()] : ["measure"]), "value", "n"], rows: cards.map(c => [c.label, c.raw, c.n]) }) };
}

Object.assign(DRAW, { stacked: drawStacked, stacked100: drawStacked, lollipop: drawLollipop, pie: drawRound, donut: drawRound, polar: drawRound, funnel: drawFunnel, waterfall: drawWaterfall,
  pareto: drawPareto, combo: drawCombo, radar: drawRadar, area: drawArea, stackedArea: drawArea, area100: drawArea, stream: drawArea, step: drawArea, slope: drawSlope, bump: drawBump,
  bubble: drawBubble, gauge: drawGauge, kpi: drawKpi });

