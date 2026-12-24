/* Draws the everyday charts: histogram, scatter, line, bar, box plot, correlation and the plain list of rows. */
// ---------------------------------------------------------------- the charts
function noteRows(n) { return `n = ${counted(n, "row")}`; }

function bucketOf(role, bucket) {
  if (role === "date") {
    if (bucket === "year") return v => Date.UTC(new Date(v).getUTCFullYear(), 0, 1);
    if (bucket === "month") { return v => { const d = new Date(v); return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1); }; }
    if (bucket === "week") return v => { const d = Math.floor(v / 86400000); return (d - ((d + 3) % 7)) * 86400000; }; // Monday
    return v => Math.floor(v / 86400000) * 86400000;
  }
  return v => v;
}

function categoryLabels(values, keep, role, limit = MAX_CATEGORIES) {
  const counts = new Map();
  for (const i of keep) { const v = values[i]; if (v !== null) counts.set(v, (counts.get(v) || 0) + 1); }
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, limit).map(e => e[0]);
  return { keys: top, total: counts.size, label: k => role === "date" ? fmtDate(k) : String(k) };
}

/** Rows grouped by category (and split) with each cell's values and counts: what every bar-like chart aggregates. */
function categoryCells(cols, keep, { x = state.fields.x, y = state.fields.y, aggKey = state.fields.agg, weights = null, maxCats = MAX_CATEGORIES, splitOn = true } = {}) {
  const info = columnInfo(x), xs = cols[x], agg = AGGREGATIONS[aggKey], ys = aggKey === "count" ? null : cols[y];
  const g = splitOn ? splitValues(cols) : null;
  const rows = keep.filter(i => xs[i] !== null);
  if (!rows.length) throw new ChartMessage(`No values of ${x} pass the filters.`);
  const cats = categoryLabels(xs, rows, info.role, maxCats);
  const catIndex = new Map(cats.keys.map((k, i) => [k, i]));
  const groups = g ? groupKeys(g, rows) : { shown: [null], index: new Map([[null, 0]]) };
  const cells = groups.shown.map(() => cats.keys.map(() => []));
  const wcells = weights ? groups.shown.map(() => cats.keys.map(() => [])) : null;
  for (const i of rows) {
    const c = catIndex.get(xs[i]); if (c === undefined) continue;
    const k = g ? groups.index.get(g[i]) : 0; if (k === undefined) continue;
    cells[k][c].push(ys ? ys[i] : 1);
    if (weights) wcells[k][c].push(weights[i]);
  }
  const values = cells.map((series, k) => series.map((v, c) => (v.length ? (weights ? weightedMean(v, wcells[k][c]).value : agg.fn(v)) : null)));
  const counts = cells.map((series, k) => series.map((v, c) => (weights ? weightedMean(v, wcells[k][c]).n : ys ? countFinite(v) : v.length)));
  return { info, agg, ys, g, rows, cats, groups, cells, wcells, values, counts };
}
/** How a trend's X values are grouped: each value's key, its label, and the SQL that makes the same key. */
function timeKey(rows, xs, info, xName, bucket) {
  const distinct = new Set(rows.map(i => xs[i])).size;
  if (bucket === "bins" || (info.role === "numeric" && distinct > 400)) {
    const s = sortedNumbers((domainRows || rows).map(i => xs[i])), lo = s[0], w = (s[s.length - 1] - lo) / 40 || 1;
    return { key: v => lo + Math.min(39, Math.floor((v - lo) / w)) * w + w / 2, keyLabel: v => (info.role === "date" ? fmtDate(v) : fmt(v)),
      sqlKey: `${fmtSqlNum(lo)} + least(39, floor((${q(xName)} - ${fmtSqlNum(lo)}) / ${fmtSqlNum(w)})) * ${fmtSqlNum(w)} + ${fmtSqlNum(w / 2)}` };
  }
  if (info.role === "date") {
    const b = bucket === "auto" ? "day" : bucket;
    return { key: bucketOf("date", b), keyLabel: v => fmtDate(v, b), sqlKey: b === "day" ? `CAST(${q(xName)} AS DATE)` : `date_trunc('${b}', ${q(xName)})` };
  }
  return { key: v => v, keyLabel: v => fmt(v), sqlKey: q(xName) };
}

const DRAW = {
  histogram(cols, keep) {
    const f = state.fields, info = columnInfo(f.x), xs = cols[f.x];
    const g = splitValues(cols);
    let splitGroups = null;
    let vals = keep.filter(i => finite(xs[i]));
    if (!vals.length) throw new ChartMessage(`No values of ${f.x} pass the filters.`);
    const sorted = sortedNumbers((domainRows || vals).map(i => xs[i]));   // bins come from every panel's rows when panels share a domain
    let lo = sorted[0], hi = sorted[sorted.length - 1];
    if (f.trim) { lo = quantileSorted(sorted, 0.01); hi = quantileSorted(sorted, 0.99); vals = vals.filter(i => xs[i] >= lo && xs[i] <= hi); }
    const bins = Math.max(5, Math.min(200, Number(f.bins) || 40));
    const distinct = new Set(sorted).size;
    const integral = sorted.every(Number.isInteger) && info.role === "numeric";
    let width = (hi - lo) / bins || 1;
    if (integral) width = Math.max(1, Math.ceil(width));
    const nb = Math.max(1, Math.floor((hi - lo) / width) + 1);
    const edges = Array.from({ length: nb }, (_, k) => lo + k * width);
    const label = k => info.role === "date" ? fmtDate(edges[k]) : (integral && width === 1 ? fmt(edges[k]) : fmt(edges[k] + width / 2));
    const binOf = v => Math.min(nb - 1, Math.floor((v - lo) / width));
    const datasets = [];
    let legend = null;
    if (!g) {
      const counts = new Array(nb).fill(0);
      for (const i of vals) counts[binOf(xs[i])]++;
      datasets.push({ label: "Rows", data: counts, backgroundColor: seriesColor(0, 1), borderRadius: { topLeft: 3, topRight: 3 }, borderSkipped: "bottom", categoryPercentage: 1, barPercentage: 0.94 });
    } else {
      splitGroups = groupKeys(g, vals);
      const { shown, index, other } = splitGroups;
      const series = shown.map(() => new Array(nb).fill(0)), totals = shown.map(() => 0);
      const otherCounts = new Array(nb).fill(0); let otherTotal = 0;
      for (const i of vals) {
        const k = index.get(g[i]);
        if (k === undefined) { if (g[i] !== null) { otherCounts[binOf(xs[i])]++; otherTotal++; } continue; }
        series[k][binOf(xs[i])]++; totals[k]++;
      }
      shown.forEach((key, k) => datasets.push({ type: "line", label: String(key), data: series[k].map(c => totals[k] ? c / totals[k] : 0), borderColor: seriesColor(k, shown.length), backgroundColor: seriesColor(k, shown.length), borderWidth: 2, pointRadius: 0, stepped: "middle" }));
      if (other && otherTotal) datasets.push({ type: "line", label: "Other", data: otherCounts.map(c => c / otherTotal), borderColor: seriesColor(-1), backgroundColor: seriesColor(-1), borderWidth: 1.5, borderDash: [4, 3], pointRadius: 0, stepped: "middle" });
      legend = datasets.map(d => [d.label, d.borderColor]);
    }
    let fitted = null, fitNote = "";
    const kind = state.opts.overlay;
    if (kind !== "off" && !g && !f.trim && info.role === "numeric") {
      const values = vals.map(i => xs[i]), m = mean(values), s = sd(values);
      fitted = distributionOverlay(kind, { n: values.length, mean: m, variance: s === null ? 0 : s * s, edges, width, integral, lowest: lo });
      if (fitted.expected) {
        const name = kind === "normal" ? `Normal fit (mean ${fmt(m)}, SD ${fmt(s)})` : `Negative binomial fit (r ${fmt(fitted.params.r)}, p ${fmt(fitted.params.p)})`;
        datasets.push({ type: "line", label: name, data: fitted.expected, expected: true, borderColor: token("--ink"), backgroundColor: token("--ink"), borderWidth: 2, pointRadius: 2.5, tension: 0.25, order: -1 });
        legend = [["Rows", seriesColor(0, 1)], [name, token("--ink")]];
        fitNote = ` · ${name}`;
      } else fitNote = ` · fit not drawn: ${fitted.reason}`;
    }
    showSurface("chart"); destroyChart();
    const opts = baseOptions({ xTitle: f.x, yTitle: g ? "Share of the group's rows" : "Rows" });
    opts.interaction = { mode: "index", intersect: false };
    if (g) opts.scales.y.ticks.callback = v => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
    opts.plugins.tooltip.callbacks = { label: c => `${c.dataset.label}: ${g ? (c.parsed.y * 100).toFixed(2) + "%" : c.dataset.expected ? fmt(c.parsed.y) + " expected" : c.parsed.y.toLocaleString()}` };
    surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: edges.map((_, k) => label(k)), datasets }, options: opts });
    const sqlBin = info.role === "date"
      ? `date_trunc('day', ${q(f.x)})`
      : `${fmtSqlNum(lo)} + floor((${q(f.x)} - ${fmtSqlNum(lo)}) / ${fmtSqlNum(width)}) * ${fmtSqlNum(width)}`;
    const binTable = () => ({ head: ["bin_start", ...datasets.map(d => d.label)], rows: edges.map((e, k) => [info.role === "date" ? fmtDate(e) : e, ...datasets.map(d => d.data[k])]) });
    const xc = q(f.x), fitSql = fitted && fitted.expected ? [{ title: "Fit parameters (the page draws the curve from these)", sql: `SELECT count(${xc}) AS n, avg(${xc}) AS mean, stddev_samp(${xc}) AS sd, var_samp(${xc}) AS variance${kind === "nbinom" ? `,\n       avg(${xc}) * avg(${xc}) / (var_samp(${xc}) - avg(${xc})) AS r, avg(${xc}) / var_samp(${xc}) AS p` : ""}\n${fromSql()}${sqlWhere([`${xc} IS NOT NULL`])};` }] : [];
    return {
      sqlExtra: fitSql,
      refs: info.role === "date" ? null : { axis: "x", values: vals.map(i => xs[i]), toPos: v => (integral && width === 1 ? v - lo : (v - lo) / width - 0.5), sqlColumn: f.x },
      brush: { x: { column: f.x, role: info.role, kind: "bins", edges, width, integral } },
      table: binTable,
      title: `Distribution of ${f.x}${g ? ` by ${splitLabel()}` : ""}`,
      note: `${noteRows(vals.length)} · ${nb} bin${nb === 1 ? "" : "s"} of ${info.role === "date" ? Math.round(width / 86400000) + " days" : fmt(width)}${f.trim ? " · clipped to 1st–99th pct" : ""}${distinct < nb ? ` · ${distinct} distinct values` : ""}${splitNote(splitGroups)}${fitNote}`,
      legend,
      sql: `SELECT ${g ? splitSql() + ", " : ""}${sqlBin} AS bin_start, count(*) AS n\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`])}\nGROUP BY ALL\nORDER BY ALL;`,
      summaryColumns: [f.x, ...f.group],
    };
  },

  scatter(cols, keep) {
    const f = state.fields, xs = cols[f.x], ys = cols[f.y], g = splitValues(cols);
    let splitGroups = null;
    const xInfo = columnInfo(f.x);
    const xNum = xInfo.role === "date" ? `epoch_ms(CAST(${q(f.x)} AS TIMESTAMP))` : q(f.x);   // a date is milliseconds on the page
    const rows = keep.filter(i => finite(xs[i]) && finite(ys[i]));
    if (!rows.length) throw new ChartMessage(`No rows have both ${f.x} and ${f.y}.`);
    const cap = Math.max(200, Math.min(20000, Number(f.points) || 4000));
    let sample = rows;
    if (rows.length > cap) {           // deterministic sample: a seeded shuffle, the first `cap`
      sample = rows.slice(); let seed = 20261018;
      const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
      for (let i = sample.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [sample[i], sample[j]] = [sample[j], sample[i]]; }
      sample = sample.slice(0, cap);
    }
    const datasets = [];
    let legend = null;
    const everyPoint = state.opts.style === "canvas" && state.opts.log === "off" && surface === MAIN_SURFACE && !state.opts.facet && !state.opts.playBy;   // canvas features: a worker draws every row, the sample keeps the tooltips
    const pointStyle = c => ({ backgroundColor: alpha(c, 0.55), borderColor: token("--surface"), borderWidth: 0.5, pointRadius: everyPoint ? 0 : sample.length > 3000 ? 2.5 : 3.5, pointHoverRadius: 6, pointHitRadius: everyPoint ? 8 : 1 });
    if (g) {
      splitGroups = groupKeys(g, rows);
      const { shown, index } = splitGroups;
      const buckets = shown.map(() => []), rest = [];
      for (const i of sample) { const k = index.get(g[i]); (k === undefined ? rest : buckets[k]).push({ x: xs[i], y: ys[i] }); }
      const seriesRows = new Map();
      for (const i of rows) { const k = index.get(g[i]); if (k !== undefined) seriesRows.set(k, (seriesRows.get(k) || 0) + 1); }
      shown.forEach((key, k) => datasets.push({ label: String(key), data: buckets[k], nRows: seriesRows.get(k) || 0, ...pointStyle(seriesColor(k, shown.length)) }));
      if (rest.length) datasets.push({ label: "Other", data: rest, ...pointStyle(seriesColor(-1)) });
      legend = datasets.map(d => [d.label, d.backgroundColor]);
    } else {
      datasets.push({ label: "Rows", data: sample.map(i => ({ x: xs[i], y: ys[i] })), ...pointStyle(seriesColor(0, 1)) });
    }
    const fit = pearson(rows.map(i => xs[i]), rows.map(i => ys[i]));
    if (f.fit && fit.r !== null) {
      const s = sortedNumbers(rows.map(i => xs[i])), x0 = s[0], x1 = s[s.length - 1];
      datasets.push({ type: "line", label: "Least-squares line", data: [{ x: x0, y: fit.intercept + fit.slope * x0 }, { x: x1, y: fit.intercept + fit.slope * x1 }], borderColor: token("--ink"), borderWidth: 2, borderDash: [6, 4], pointRadius: 0, order: -1 });
    }
    const smoothed = state.opts.smooth && xInfo.role === "numeric" ? binnedMeans(rows.map(i => [xs[i], ys[i]])) : null;
    if (smoothed) datasets.push({ type: "line", label: `Binned means (${smoothed.length} equal-count bins)`, data: smoothed, borderColor: token("--ink"), borderWidth: 3, pointRadius: 3, pointBackgroundColor: token("--surface"), pointBorderColor: token("--ink"), tension: 0, order: -2 });
    showSurface("chart"); destroyChart();
    const opts = baseOptions({ xTitle: f.x, yTitle: f.y, xType: "linear" });
    if (xInfo.role === "date") opts.scales.x.ticks.callback = v => fmtDate(v);
    opts.plugins.tooltip.callbacks = { label: c => `${c.dataset.label}${c.dataset.nRows ? ` (n = ${c.dataset.nRows.toLocaleString()})` : ""}: ${fmtValue(c.parsed.x, xInfo.role)}, ${fmt(c.parsed.y)}` };
    let plugins = [];
    if (everyPoint) {
      const n = rows.length, x = new Float64Array(n), y = new Float64Array(n);
      rows.forEach((i, k) => { x[k] = xs[i]; y[k] = ys[i]; });
      let groupOf = null, colors = [token("--s1")];
      if (g) {
        groupOf = new Uint8Array(n);
        const { shown, index } = splitGroups;
        rows.forEach((i, k) => { const at = index.get(g[i]); groupOf[k] = at === undefined ? shown.length : at; });
        colors = [...shown.map((_, k) => seriesColor(k, shown.length)), seriesColor(-1)];
      } else colors = [seriesColor(0, 1)];
      plugins = [cvsScatterPlugin({ x, y, g: groupOf, n, colors })];
    }
    surface.chart = new Chart(surface.canvas, { type: "scatter", data: { datasets }, options: opts, plugins });
    const where = sqlWhere([`${q(f.x)} IS NOT NULL`, `${q(f.y)} IS NOT NULL`]);
    const sqlExtra = smoothed ? [{ title: "Binned means", sql: `SELECT bin, avg(${xNum}) AS x, avg(${q(f.y)}) AS y, count(*) AS n\nFROM (\n  SELECT ${q(f.x)}, ${q(f.y)}, ntile(${smoothed.length}) OVER (ORDER BY ${q(f.x)}, ${q(f.y)}) AS bin\n  ${fromSql().replace(/\n/g, "\n  ")}${where.replace(/\n/g, "\n  ")}\n)\nGROUP BY bin\nORDER BY bin;` }] : [];
    return {
      sqlExtra,
      notice: everyPoint ? `Every one of the ${counted(rows.length, "point")} is drawn by a canvas worker; the tooltips come from a seeded sample of ${sample.length.toLocaleString()}. The fitted line, r and the notes use all rows.`
        : rows.length > sample.length ? `Showing a random sample of ${sample.length.toLocaleString()} of ${counted(rows.length, "point")} (seeded, so the same every time). The fitted line, r${smoothed ? ", the binned means" : ""} and the notes use all ${counted(rows.length, "row")}.` : "",
      refs: { axis: "y", values: rows.map(i => ys[i]), sqlColumn: f.y },
      brush: { x: { column: f.x, role: xInfo.role, integral: false }, y: { column: f.y, role: "numeric", integral: false } },
      table: () => ({ head: [f.x, f.y, ...(g ? [splitLabel()] : [])], rows: sample.map(i => [xs[i], ys[i], ...(g ? [g[i]] : [])]) }),
      title: `${f.y} against ${f.x}${g ? `, colored by ${splitLabel()}` : ""}`,
      note: `${noteRows(rows.length)}${everyPoint ? " · every point drawn" : rows.length > sample.length ? ` · ${sample.length.toLocaleString()} drawn` : ""}${fit.r !== null ? ` · r = ${fit.r.toFixed(3)} · slope ${fmt(fit.slope)}` : ""}${splitNote(splitGroups, "put in “Other”")}${smoothed ? ` · binned means of all rows` : state.opts.smooth ? " · binned means need a number on X" : ""}`,
      legend,
      sql: `SELECT count(*) AS n, corr(${q(f.y)}, ${xNum}) AS r,\n       regr_slope(${q(f.y)}, ${xNum}) AS slope, regr_intercept(${q(f.y)}, ${xNum}) AS intercept\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`, `${q(f.y)} IS NOT NULL`])};`,
      summaryColumns: [f.x, f.y, ...f.group],
    };
  },

  line(cols, keep) {
    const f = state.fields, o = state.opts, info = columnInfo(f.x), xs = cols[f.x];
    const agg = AGGREGATIONS[f.agg], ys = f.agg === "count" ? null : cols[f.y];
    const g = splitValues(cols);
    const compareOn = !!(ys && o.compare && cols[o.compare] && !g);
    const weights = f.agg === "mean" && o.weight && cols[o.weight] ? cols[o.weight] : null;
    const rows = keep.filter(i => finite(xs[i]));
    if (!rows.length) throw new ChartMessage(`No values of ${f.x} pass the filters.`);
    const { key, keyLabel, sqlKey } = timeKey(rows, xs, info, f.x, f.bucket);
    const groups = g ? groupKeys(g, rows) : { shown: [null], index: new Map([[null, 0]]) };
    const nSeries = compareOn ? 2 : groups.shown.length;
    const cells = Array.from({ length: nSeries }, () => new Map());
    const wcells = weights ? Array.from({ length: nSeries }, () => new Map()) : null;
    const compareCol = compareOn ? cols[o.compare] : null;
    for (const i of rows) {
      const kx = key(xs[i]);
      for (const k of compareOn ? [0, 1] : [g ? groups.index.get(g[i]) : 0]) {
        if (k === undefined) continue;
        let arr = cells[k].get(kx); if (!arr) cells[k].set(kx, arr = []);
        arr.push(compareOn ? (k ? compareCol[i] : ys[i]) : ys ? ys[i] : 1);
        if (weights) { let wa = wcells[k].get(kx); if (!wa) wcells[k].set(kx, wa = []); wa.push(weights[i]); }
      }
    }
    const folded = !!g && groups.total > MAX_GROUPS;
    const wanted = o.index || compareOn ? "index" : (o.transform === "cumulative" || o.transform === "share") && hasCountOrSum() ? o.transform : "none";
    const mode = folded && wanted !== "none" && wanted !== "index" ? "none" : wanted;
    const ciKind = f.ci ? intervalKindOf(f.agg) : null;
    const reason = ciKind ? noIntervalReason({ weights, transformed: mode !== "none", kind: ciKind, rowCount: rows.length }) : "";
    const withCi = !!ciKind && !reason;
    const series = cells.map((cell, k) => [...cell.entries()].sort((a, b) => a[0] - b[0]).map(([x, v]) => {
      if (weights) { const w = weightedMean(v, wcells[k].get(x)); return { x, y: w.value, n: w.n, ci: null }; }
      return { x, y: agg.fn(v), n: ys ? countFinite(v) : v.length, ci: withCi ? intervalFor(f.agg, v) : null };
    }).filter(p => p.y !== null));
    const sizes = cells.flatMap(cell => [...cell.values()].map(v => countFinite(v)));
    const droppedSeries = transformPoints(series, mode);
    if (mode === "index" && series.every(pts => !pts.length)) throw new ChartMessage("Every series starts at 0 or has no first value, so it cannot be indexed.");
    let anyThin = false;
    const datasets = series.map((data, k) => {
      const gk = compareOn ? (k ? o.compare : f.y) : groups.shown[k];
      const color = seriesColor(k, series.length);
      const thin = data.map(p => withCi && p.n < THIN_N);
      anyThin ||= thin.some(Boolean);
      return {
        label: gk === null ? agg.label : String(gk), data,
        borderColor: color, backgroundColor: color, borderWidth: 2, tension: 0,
        pointBackgroundColor: thin.map(t => (t ? alpha(color, 0.35) : color)),
        pointBorderColor: thin.map(t => (t ? alpha(color, 0.45) : color)),
        pointRadius: ctx => (ctx.dataset.data.length > 120 && !withCi ? 0 : 3), pointHoverRadius: 5,
        errorBars: withCi ? data.map(p => (p.ci ? [p.ci.lo, p.ci.hi] : null)) : null,
      };
    });
    const legend = g || compareOn ? datasets.map(d => [d.label, d.borderColor]) : null;
    const half = Math.max(1, Math.min(20, Math.round(Number(o.smoothWidth) || 2)));
    if (o.smooth) datasets.forEach((d, k) => {
      if (!series[k].length) return;
      datasets.push({ label: `${d.label} (moving average)`, data: movingAverage(series[k], half), borderColor: d.borderColor, backgroundColor: d.borderColor, borderWidth: 3, borderDash: [7, 4], pointRadius: 0, tension: 0, order: -1 });
    });
    showSurface("chart"); destroyChart();
    const measureTitle = f.agg === "count" ? "Rows" : `${agg.label} of ${f.y}`;
    const yTitle = mode === "share" ? "Share of the plotted total (%)" : mode === "cumulative" ? `Cumulative ${f.agg === "count" ? "rows" : `${agg.label.toLowerCase()} of ${f.y}`}`
      : mode === "index" ? "Index (first value = 100)" : measureTitle;
    const opts = baseOptions({ xTitle: f.x, yTitle, xType: "linear" });
    opts.scales.x.ticks.callback = v => keyLabel(v);
    opts.interaction = { mode: g || compareOn ? "nearest" : "index", intersect: false };
    opts.plugins.tooltip.callbacks = {
      title: items => keyLabel(items[0].parsed.x),
      label: c => (c.raw.n === undefined ? `${c.dataset.label}: ${fmt(c.parsed.y)}` : `${c.dataset.label}: ${fmt(c.parsed.y)}${intervalText(c.raw.ci)}, n = ${c.raw.n.toLocaleString()}`),
    };
    if (withCi) fitIntervals(opts, datasets.map(d => d.errorBars), "y");
    surface.chart = new Chart(surface.canvas, { type: "line", data: { datasets }, options: opts });
    const points = series.reduce((s, d) => s + d.length, 0);
    // SQL: the measure per key (and split), then the window columns that turn it into cumulative, share, index or a moving average
    const splitNull = f.group.map(n => `${q(n)} IS NOT NULL`);
    const where = sqlWhere([`${q(f.x)} IS NOT NULL`, ...(mode !== "none" || o.smooth ? splitNull : [])]);
    const keys = `${sqlKey} AS x${g ? ", " + splitSql() : ""}`;
    const part = g ? `PARTITION BY ${splitSql()} ` : compareOn ? "PARTITION BY measure " : "";
    const statement = (y, label) => measureStatement({ keys: label ? `${keys}, '${label.replace(/'/g, "''")}' AS measure` : keys, from: fromSql(), where, y, aggKey: f.agg, ciKind: withCi ? ciKind : null, weight: weights ? o.weight : null, ranks: withCi && ciKind === "quantile" ? rankTable(sizes, f.agg) : [], order: "ALL" });
    const baseSql = compareOn
      ? `SELECT * FROM (\n${statement(f.y, f.y).replace(/\nORDER BY ALL;$/, "")}\nUNION ALL\n${statement(o.compare, o.compare).replace(/\nORDER BY ALL;$/, "")}\n)\nORDER BY ALL;`
      : statement(ys ? f.y : null);
    let sql = baseSql;
    if (mode === "cumulative") sql = windowStatement(sql, `sum(value) OVER (${part}ORDER BY x) AS cumulative`, "ALL");
    else if (mode === "share") sql = windowStatement(sql, "100 * value / sum(value) OVER () AS share_pct", "ALL");
    else if (mode === "index") sql = windowStatement(sql, `100 * value / first_value(value IGNORE NULLS) OVER (${part}ORDER BY x) AS indexed`, "ALL");
    const sqlExtra = [];
    if (o.smooth) sqlExtra.push({ title: "Moving average", sql: windowStatement(baseSql, `avg(value) OVER (${part}ORDER BY x ROWS BETWEEN ${half} PRECEDING AND ${half} FOLLOWING) AS moving_average`, "ALL", "\nWHERE value IS NOT NULL") });
    const notes = [];
    if (weights) notes.push(` · weighted mean (weights: ${o.weight})`);
    if (mode === "cumulative") notes.push(" · running total in X order");
    if (mode === "share") notes.push(" · each point as a share of all plotted points");
    if (mode === "index") notes.push(` · each series divided by its first value${droppedSeries ? ` (${droppedSeries} series start at 0 or have no value and are not drawn)` : ""}; one axis, not two`);
    if (wanted !== mode) notes.push(" · cumulative and share need at most 8 groups: not applied");
    if (o.compare && !compareOn) notes.push(g ? " · comparison ignored while the chart is split" : " · comparison needs a measure column");
    if (o.smooth) notes.push(` · dashed: moving average of ±${half} points`);
    const allY = rows.map(i => (ys ? ys[i] : 1));
    return {
      title: `${yTitle} by ${f.x}${g ? `, split by ${splitLabel()}` : ""}${compareOn ? `: ${f.y} and ${o.compare}` : ""}`,
      note: `${noteRows(rows.length)} · ${counted(points, "point")}${g ? splitNote(groups) : ""}${intervalNoteFor(withCi, f.ci, anyThin, reason)}${notes.join("")}`,
      legend, sql, sqlExtra,
      summaryColumns: [f.x, ys ? f.y : null, ...f.group, weights ? o.weight : null, compareOn ? o.compare : null].filter(Boolean),
      refs: { axis: "y", values: series.flat().map(p => p.y), ofPlotted: true,
        pooled: mode === "none" ? (weights ? weightedMean(allY, rows.map(i => weights[i])).value : agg.fn(allY)) : undefined,
        pooledLabel: `All rows: ${agg.label.toLowerCase()}`,
        sqlPooled: weights ? `sum(${q(o.weight)} * ${q(f.y)}) / sum(${q(o.weight)}) FILTER (WHERE ${q(f.y)} IS NOT NULL AND ${q(o.weight)} IS NOT NULL)` : agg.sql(q(f.y)),
        sqlWhere: [`${q(f.x)} IS NOT NULL`] },
      brush: gameNumberActive ? null : { x: { column: f.x, role: info.role, integral: rows.every(i => Number.isInteger(xs[i])) } },
      table: () => ({
        head: ["x", ...(g ? [splitLabel()] : compareOn ? ["measure"] : []), "value", "n", ...(withCi ? ["lo_95", "hi_95"] : [])],
        rows: series.flatMap((data, k) => data.map(p => [keyLabel(p.x), ...(g ? [groups.shown[k]] : compareOn ? [k ? o.compare : f.y] : []), p.y, p.n, ...(withCi ? [p.ci?.lo ?? null, p.ci?.hi ?? null] : [])])),
      }),
    };
  },

  bar(cols, keep) {
    const f = state.fields, o = state.opts;
    const weights = f.agg === "mean" && o.weight && cols[o.weight] ? cols[o.weight] : null;
    const { agg, ys, g, rows, cats, groups, cells, values, counts } = categoryCells(cols, keep, { weights });
    const folded = cats.total > cats.keys.length || (!!g && groups.total > MAX_GROUPS);
    const wanted = (o.transform === "cumulative" || o.transform === "share") && hasCountOrSum() ? o.transform : "none";
    const mode = folded ? "none" : wanted;
    const ciKind = f.ci ? intervalKindOf(f.agg) : null;
    const reason = ciKind ? noIntervalReason({ weights, transformed: mode !== "none", kind: ciKind, rowCount: rows.length }) : "";
    const withCi = !!ciKind && !reason;
    const intervals = cells.map(series => series.map(v => (withCi && v.length ? intervalFor(f.agg, v) : null)));
    let order = cats.keys.map((_, i) => i);
    if (f.sort === "value") order.sort((a, b) => (values[0][b] ?? -Infinity) - (values[0][a] ?? -Infinity));
    else order.sort((a, b) => compareKeys(cats.keys[a], cats.keys[b]));
    const shownPoints = values.map(series => order.map(i => ({ y: series[i], ci: null })));
    transformPoints(shownPoints, mode);
    const horizontal = cats.keys.length > 12;
    let anyThin = false;
    const datasets = groups.shown.map((gk, k) => {
      const n = order.map(i => counts[k][i]);
      const thin = n.map((count, j) => withCi && values[k][order[j]] !== null && count < THIN_N);
      anyThin ||= thin.some(Boolean);
      return {
        label: gk === null ? agg.label : String(gk),
        data: mode === "none" ? order.map(i => values[k][i]) : shownPoints[k].map(p => p.y),
        n, ci: order.map(i => intervals[k][i]),
        errorBars: withCi ? order.map(i => (intervals[k][i] ? [intervals[k][i].lo, intervals[k][i].hi] : null)) : null,
        backgroundColor: thin.map(t => (t ? alpha(seriesColor(k, groups.shown.length), 0.4) : seriesColor(k, groups.shown.length))),
        legendColor: seriesColor(k, groups.shown.length), borderRadius: 3, borderSkipped: "start",
        categoryPercentage: 0.8, barPercentage: g ? 0.92 : 0.8,
      };
    });
    showSurface("chart"); destroyChart();
    const measureTitle = f.agg === "count" ? "Rows" : `${agg.label} of ${f.y}`;
    const yTitle = mode === "share" ? "Share of the plotted total (%)" : mode === "cumulative" ? `Cumulative ${f.agg === "count" ? "rows" : `${agg.label.toLowerCase()} of ${f.y}`}` : measureTitle;
    const opts = baseOptions({ xTitle: f.x, yTitle, indexAxis: horizontal ? "y" : "x" });
    opts.interaction = { mode: "index", intersect: false, axis: horizontal ? "y" : "x" };
    opts.plugins.tooltip.callbacks = { label: c => `${c.dataset.label}: ${fmt(c.raw)}${intervalText(c.dataset.ci[c.dataIndex])}, n = ${c.dataset.n[c.dataIndex].toLocaleString()}` };
    if (withCi) fitIntervals(opts, datasets.map(d => d.errorBars), horizontal ? "x" : "y");
    const tall = order.length * chartPx(g ? 16 + 6 * groups.shown.length : 18) + 80;
    if (horizontal && tall > (surface.box.clientHeight || chartFit())) {
      surface.canvas.parentElement.style.height = `${tall}px`;
      opts.scales.x.position = "top";   // the box scrolls: the value axis stays in view
    }
    surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets }, options: opts });
    const splitNull = f.group.map(n => `${q(n)} IS NOT NULL`);
    const where = sqlWhere([`${q(f.x)} IS NOT NULL`, ...(mode !== "none" ? splitNull : [])]);
    const sizes = cells.flatMap(series => series.map(v => countFinite(v)));
    const orderSql = f.sort === "value" ? "value DESC" : "ALL";
    let sql = measureStatement({ keys: `${q(f.x)}${g ? ", " + splitSql() : ""}`, from: fromSql(), where, y: ys ? f.y : null, aggKey: f.agg, ciKind: withCi ? ciKind : null, weight: weights ? o.weight : null,
      ranks: withCi && ciKind === "quantile" ? rankTable(sizes, f.agg) : [], order: orderSql });
    const part = g ? `PARTITION BY ${splitSql()} ` : "";
    const windowOrder = f.sort === "value" ? "value DESC" : q(f.x);
    if (mode === "cumulative") sql = windowStatement(sql, `sum(value) OVER (${part}ORDER BY ${windowOrder}) AS cumulative`, orderSql);
    else if (mode === "share") sql = windowStatement(sql, "100 * value / sum(value) OVER () AS share_pct", orderSql);
    const notes = [];
    if (weights) notes.push(` · weighted mean (weights: ${o.weight})`);
    if (mode === "cumulative") notes.push(` · running total in the order shown`);
    if (mode === "share") notes.push(" · each bar as a share of all plotted bars");
    if (wanted !== "none" && mode === "none") notes.push(" · cumulative and share need every category (at most 40) and at most 8 groups: not applied");
    const allY = rows.map(i => (ys ? ys[i] : 1));
    const plotted = datasets.flatMap(d => d.data).filter(finite);
    return {
      title: `${yTitle} by ${f.x}${g ? `, split by ${splitLabel()}` : ""}`,
      note: `${noteRows(rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""}${g ? splitNote(groups) : ""}${intervalNoteFor(withCi, f.ci, anyThin, reason)}${notes.join("")}`,
      legend: g ? datasets.map(d => [d.label, d.legendColor]) : null,
      sql,
      summaryColumns: [f.x, ys ? f.y : null, ...f.group, weights ? o.weight : null].filter(Boolean),
      refs: { axis: horizontal ? "x" : "y", values: plotted, ofPlotted: true,
        pooled: mode === "none" ? (weights ? weightedMean(allY, rows.map(i => weights[i])).value : agg.fn(allY)) : undefined,
        pooledLabel: `All rows: ${agg.label.toLowerCase()}`,
        sqlPooled: weights ? `sum(${q(o.weight)} * ${q(f.y)}) / sum(${q(o.weight)}) FILTER (WHERE ${q(f.y)} IS NOT NULL AND ${q(o.weight)} IS NOT NULL)` : agg.sql(q(f.y)),
        sqlWhere: [`${q(f.x)} IS NOT NULL`] },
      table: () => ({
        head: [f.x, ...(g ? [splitLabel()] : []), "value", "n", ...(withCi ? ["lo_95", "hi_95"] : [])],
        rows: groups.shown.flatMap((gk, k) => order.map((i, j) => [cats.label(cats.keys[i]), ...(g ? [gk] : []), datasets[k].data[j], counts[k][i], ...(withCi ? [intervals[k][i]?.lo ?? null, intervals[k][i]?.hi ?? null] : [])])),
      }),
    };
  },

  box(cols, keep) {
    const f = state.fields, ys = cols[f.y], xs = f.x ? cols[f.x] : null;
    const rows = keep.filter(i => finite(ys[i]) && (!xs || xs[i] !== null));
    if (!rows.length) throw new ChartMessage(`No values of ${f.y} pass the filters.`);
    const xInfo = xs ? columnInfo(f.x) : null;
    const cats = xs ? categoryLabels(xs, rows, xInfo.role) : { keys: ["All rows"], total: 1, label: k => k };
    const index = new Map(cats.keys.map((k, i) => [k, i]));
    const buckets = cats.keys.map(() => []);
    for (const i of rows) { const c = xs ? index.get(xs[i]) : 0; if (c !== undefined) buckets[c].push(ys[i]); }
    const order = cats.keys.map((_, i) => i).sort((a, b) => compareKeys(cats.keys[a], cats.keys[b]));
    const stats = order.map(i => {
      const s = buckets[i].sort((a, b) => a - b);
      const q1 = quantileSorted(s, 0.25), med = quantileSorted(s, 0.5), q3 = quantileSorted(s, 0.75), iqr = q3 - q1;
      const lo = s.find(v => v >= q1 - 1.5 * iqr), hi = [...s].reverse().find(v => v <= q3 + 1.5 * iqr);
      return { n: s.length, q1, med, q3, lo, hi, mean: mean(s), ci: f.ci ? meanInterval(s) : null, out: s.filter(v => v < lo || v > hi).length };
    });
    const c = seriesColor(0, 1);   // one measure, box by box
    const datasets = [
      { type: "bar", label: "Whiskers (1.5 × IQR)", data: stats.map(s => [s.lo, s.hi]), backgroundColor: token("--muted"), barPercentage: 0.06, categoryPercentage: 1, grouped: false, order: 3 },
      { type: "bar", label: "Middle half (25th–75th)", data: stats.map(s => [s.q1, s.q3]), backgroundColor: alpha(c, 0.35), borderColor: c, borderWidth: 1.5, borderSkipped: false, borderRadius: 3, barPercentage: 0.55, categoryPercentage: 1, grouped: false, order: 2 },
      { type: "line", label: "Median", data: stats.map(s => s.med), showLine: false, pointStyle: "line", pointRadius: 12, pointHoverRadius: 12, borderColor: token("--ink"), borderWidth: 2.5, order: 1 },
      { type: "line", label: "Mean", data: stats.map(s => s.mean), showLine: false, pointStyle: "circle", pointRadius: 3, borderColor: token("--ink"), backgroundColor: token("--surface"), borderWidth: 1.5, order: 0,
        errorBars: f.ci ? stats.map(s => (s.ci && s.ci.lo !== null ? [s.ci.lo, s.ci.hi] : null)) : null },
    ];
    showSurface("chart"); destroyChart();
    const opts = baseOptions({ xTitle: f.x || "", yTitle: f.y });
    opts.interaction = { mode: "index", intersect: false };
    opts.plugins.tooltip.callbacks = {
      label: ctx => ctx.datasetIndex === 1 ? (() => { const s = stats[ctx.dataIndex]; return [`n ${s.n.toLocaleString()}`, `median ${fmt(s.med)} · mean ${fmt(s.mean)}${intervalText(s.ci)}`, `25th–75th ${fmt(s.q1)} – ${fmt(s.q3)}`, `whiskers ${fmt(s.lo)} – ${fmt(s.hi)} · ${s.out.toLocaleString()} beyond`]; })() : null,
    };
    surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets }, options: opts });
    return {
      refs: { axis: "y", values: rows.map(i => ys[i]), sqlColumn: f.y },
      table: () => ({ head: [f.x || "group", "n", "q1", "median", "q3", "whisker_low", "whisker_high", "mean"], rows: order.map((i, j) => [cats.label(cats.keys[i]), stats[j].n, stats[j].q1, stats[j].med, stats[j].q3, stats[j].lo, stats[j].hi, stats[j].mean]) }),
      title: `${f.y}${xs ? ` by ${f.x}` : ""}`,
      note: `${noteRows(rows.length)} · box = 25th–75th percentile, bar = median, dot = mean${f.ci ? " with its 95% interval" : ""}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""}`,
      legend: [["Middle half", alpha(c, 0.6)], ["Whiskers", token("--muted")], ["Median / mean", token("--ink")]],
      sql: `SELECT ${xs ? q(f.x) + ", " : ""}count(*) AS n, quantile_cont(${q(f.y)}, [0.25, 0.5, 0.75]) AS quartiles, avg(${q(f.y)}) AS mean\n${fromSql()}${sqlWhere([`${q(f.y)} IS NOT NULL`])}${xs ? "\nGROUP BY ALL\nORDER BY ALL" : ""};`,
      summaryColumns: [f.y, f.x].filter(Boolean),
    };
  },

  corr(cols, keep) {
    const names = state.fields.cols_corr.filter(n => cols[n]);
    if (names.length < 2) throw new ChartMessage("Choose at least two numeric columns.");
    const vecs = names.map(n => keep.map(i => cols[n][i]));
    const matrix = names.map((_, a) => names.map((_, b) => a === b ? { r: 1, n: vecs[a].filter(finite).length } : pearson(vecs[a], vecs[b])));
    const pos = token("--pos-rgb"), neg = token("--neg-rgb");
    const shaded = r => `rgba(${r >= 0 ? pos : neg}, ${Math.min(0.85, Math.abs(r) * 0.85).toFixed(3)})`;
    const cell = ({ r, n }) => r === null
      ? `<td class="cell muted" title="n = ${n}">–</td>`
      : `<td class="cell" style="background: ${shaded(r)}; color: ${textOn(shaded(r), token("--ink"), 4.5)}" title="r = ${r.toFixed(4)}, n = ${counted(n, "row")} with both">${r.toFixed(2)}</td>`;
    const head = `<tr><th class="rowh"></th>${names.map(n => `<th data-col="${esc(n)}">${esc(short(n))}</th>`).join("")}</tr>`;
    const body = names.map((n, a) => `<tr><th class="rowh" data-col="${esc(n)}">${esc(short(n))}</th>${matrix[a].map(cell).join("")}</tr>`).join("");
    surface.heat.innerHTML = `<div class="table-wrap"><table class="data heat"><thead>${head}</thead><tbody>${body}</tbody></table></div>` +
      `<div class="scale"><span>−1</span><span class="bar" style="background: linear-gradient(90deg, rgba(${neg},0.85), rgba(${neg},0) 50%, rgba(${pos},0) 50%, rgba(${pos},0.85))"></span><span>+1</span><span>Pearson r over the rows where both columns have a value (hover a cell for n).</span></div>`;
    destroyChart(); showSurface("heatmap");
    return {
      noPicture: true,
      table: () => ({ head: ["column", ...names], rows: names.map((n, a) => [n, ...matrix[a].map(c => c.r)]) }),
      title: `Correlation between ${names.length} columns`,
      note: noteRows(keep.length),
      sql: `SELECT\n${names.slice(1).map(n => `  corr(${q(names[0])}, ${q(n)}) AS "r_${names[0]}_${n}"`).join(",\n")}\n${fromSql()}${sqlWhere()};\n-- one corr() per pair; the first column against the rest shown`,
      summaryColumns: names,
    };
  },

  table(cols, keep) {
    const names = state.fields.cols_table.filter(n => cols[n]);
    const limit = state.fields.rows === "all" ? Infinity : Number(state.fields.rows) || TABLE_ROWS;
    const order = state.fields.order || "newest";
    const ordered = orderRows(keep, cols, order);
    const rows = Number.isFinite(limit) ? ordered.slice(0, limit) : ordered;
    renderGrid(surface.grid, names, cols, rows);
    destroyChart(); showSurface("table");
    const everyColumn = names.length === meta().columns.length;
    return {
      noPicture: true,
      table: () => ({ head: names, rows: rows.slice(0, 5000).map(i => names.map(n => (columnInfo(n).role === "date" && cols[n][i] !== null ? fmtDate(cols[n][i]) : cols[n][i]))) }),
      title: `${state.table}: ${everyColumn ? "every column" : `${names.length} column${names.length === 1 ? "" : "s"}`}`,
      note: `${rows.length === keep.length ? "all" : "first"} ${rows.length.toLocaleString()} of ${counted(keep.length, "row")}${orderLabel(order)} · ${names.length} column${names.length === 1 ? "" : "s"} · scroll to see more`,
      sql: `SELECT ${everyColumn ? "*" : names.map(q).join(", ")}\n${fromSql()}${sqlWhere()}${order !== "table" && orderColumn() ? `\nORDER BY ${q(orderColumn())} ${order === "newest" ? "DESC" : "ASC"} NULLS LAST` : ""}${Number.isFinite(limit) ? `\nLIMIT ${limit}` : ""};`,
      summaryColumns: names,
    };
  },
};

