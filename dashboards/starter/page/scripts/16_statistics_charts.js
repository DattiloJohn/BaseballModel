/* Draws the charts for studying data: heat map, hexagons, violin, ridgeline, regression and pivot table. */
// ---------------------------------------------------------------- charts drawn as SVG (heatmap, hexbin, violin, ridgeline)
// Drawn in the page's heat container as one standalone <svg class="plot">: colors are written in as values, so the
// same markup can be saved as an SVG file and opened anywhere.
function niceTicks(lo, hi, count = 6) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count, mag = 10 ** Math.floor(Math.log10(raw)), norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}
const svgText = (x, y, s, { anchor = "start", size = 11, fill = token("--muted"), weight = 400, family = token("--mono"), rotate = 0, baseline = "auto" } = {}) =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" dominant-baseline="${baseline}" font-family="${esc(family)}" font-size="${chartPx(size)}" font-weight="${weight}" fill="${fill}"${rotate ? ` transform="rotate(${rotate} ${x} ${y})"` : ""}>${esc(s)}</text>`;
/** A framed plot area with ticks and titles; ``body(sx, sy)`` draws inside it. Returns the SVG markup and the inner size. */
let clipCounter = 0;   // each plot's clip path needs its own id when several plots share a page
function svgPlot({ w, h, x, y, xTitle, yTitle, xFmt = fmt, yFmt = fmt, yLabels = null, body, left = 0 }) {
  const m = { l: Math.round(chartPx(64)) + left, r: 16, t: 12, b: Math.round(chartPx(48)) };
  const iw = w - m.l - m.r, ih = h - m.t - m.b;
  const sx = v => m.l + (v - x.lo) / (x.hi - x.lo) * iw, sy = v => m.t + ih - (v - y.lo) / (y.hi - y.lo) * ih;
  const grid = token("--grid"), rule = token("--rule");
  const xt = x.ticks || niceTicks(x.lo, x.hi), yt = yLabels ? [] : y.ticks || niceTicks(y.lo, y.hi);
  const parts = [`<svg class="plot" xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img">`,
    `<rect width="${w}" height="${h}" fill="${token("--surface")}"/>`];
  for (const t of xt) parts.push(`<line x1="${sx(t)}" x2="${sx(t)}" y1="${m.t}" y2="${m.t + ih}" stroke="${grid}"/>`, svgText(sx(t), m.t + ih + chartPx(15), (x.format || xFmt)(t), { anchor: "middle" }));
  for (const t of yt) parts.push(`<line x1="${m.l}" x2="${m.l + iw}" y1="${sy(t)}" y2="${sy(t)}" stroke="${grid}"/>`, svgText(m.l - 6, sy(t), (y.format || yFmt)(t), { anchor: "end", baseline: "middle" }));
  if (yLabels) for (const l of yLabels) parts.push(svgText(m.l - 6, l.y, l.text, { anchor: "end", baseline: "middle" }));
  const clipId = `plot-clip-${++clipCounter}`;
  parts.push(`<clipPath id="${clipId}"><rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}"/></clipPath>`);
  parts.push(`<g clip-path="url(#${clipId})">${body(sx, sy, { m, iw, ih })}</g>`);
  parts.push(`<rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="none" stroke="${rule}"/>`);
  if (xTitle) parts.push(svgText(m.l + iw / 2, h - 6, xTitle, { anchor: "middle", size: 12, fill: token("--ink-2"), family: token("--body") }));
  if (yTitle) parts.push(svgText(14, m.t + ih / 2, yTitle, { anchor: "middle", size: 12, fill: token("--ink-2"), family: token("--body"), rotate: -90 }));
  parts.push("</svg>");
  return { svg: parts.join(""), iw, ih, m };
}
function svgSize() {
  showSurface("heatmap");
  return { w: Math.max(320, Math.round(surface.heat.clientWidth || 900)), h: Math.round(Math.min(innerWidth <= 600 ? 420 : 460 * Math.max(1, pageSettings.scale()), chartFit())) };
}
/** Opacity of the series color for a share of the largest cell: a single hue, light to dark. */
const shade = share => alpha(token("--single"), 0.07 + 0.93 * Math.max(0, Math.min(1, share)));
function scaleBar(label, maxText) {
  return `<div class="scale"><span>0</span><span class="bar" style="background: linear-gradient(90deg, ${shade(0)}, ${shade(1)})"></span><span>${esc(maxText)}</span><span>${esc(label)}</span></div>`;
}
function placeSvg(svg, legendHtml = "") {
  surface.heat.innerHTML = svg + legendHtml;
  destroyChart(); showSurface("heatmap");
}

// -------- heatmap of two numeric columns: floor bins, shaded by rows or by the mean of a third column
DRAW.heat = function (cols, keep) {
  const f = state.fields, xs = cols[f.x], ys = cols[f.y], zs = f.z ? cols[f.z] : null;
  const rows = keep.filter(i => finite(xs[i]) && finite(ys[i]));
  if (!rows.length) throw new ChartMessage(`No rows have both ${f.x} and ${f.y}.`);
  const bins = Math.max(5, Math.min(100, Number(f.bins) || 30));
  const range = values => { let lo = Infinity, hi = -Infinity; for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; } return { lo, hi, w: +(((hi - lo) / bins) || 1).toPrecision(15) }; };
  const rx = range(rows.map(i => xs[i])), ry = range(rows.map(i => ys[i]));
  const cell = (v, r) => Math.min(bins - 1, Math.floor((v - r.lo) / r.w));
  const counts = new Map(), sums = new Map();
  for (const i of rows) {
    const key = cell(xs[i], rx) * 1000 + cell(ys[i], ry);
    counts.set(key, (counts.get(key) || 0) + 1);
    if (zs && finite(zs[i])) { const s = sums.get(key) || [0, 0]; s[0] += zs[i]; s[1]++; sums.set(key, s); }
  }
  const value = key => (zs ? (sums.has(key) ? sums.get(key)[0] / sums.get(key)[1] : null) : counts.get(key));
  const present = [...counts.keys()].filter(k => value(k) !== null);
  const lowest = Math.min(...present.map(value)), highest = Math.max(...present.map(value));
  const { w, h } = svgSize();
  const plot = svgPlot({ w, h, x: { lo: rx.lo, hi: rx.lo + rx.w * bins }, y: { lo: ry.lo, hi: ry.lo + ry.w * bins }, xTitle: f.x, yTitle: f.y,
    body: (sx, sy) => present.map(key => {
      const cx = Math.floor(key / 1000), cy = key % 1000, v = value(key);
      const x0 = rx.lo + cx * rx.w, y0 = ry.lo + cy * ry.w;
      const share = zs ? (highest > lowest ? (v - lowest) / (highest - lowest) : 1) : v / highest;
      return `<rect x="${sx(x0)}" y="${sy(y0 + ry.w)}" width="${Math.max(0.5, sx(x0 + rx.w) - sx(x0))}" height="${Math.max(0.5, sy(y0) - sy(y0 + ry.w))}" fill="${shade(share)}"><title>${esc(`${f.x} ${fmt(x0)} to ${fmt(x0 + rx.w)}, ${f.y} ${fmt(y0)} to ${fmt(y0 + ry.w)}: ${zs ? `mean ${f.z} ${fmt(v)}, ` : ""}${counts.get(key).toLocaleString()} rows`)}</title></rect>`;
    }).join("") });
  placeSvg(plot.svg, scaleBar(zs ? `Shade: mean of ${f.z}, from ${fmt(lowest)} to ${fmt(highest)}` : "Shade: rows in the cell", zs ? fmt(highest) : highest.toLocaleString()));
  const num = v => String(+v.toPrecision(15));
  const cellX = `least(${bins - 1}, floor((${q(f.x)} - ${num(rx.lo)}) / ${num(rx.w)}))`, cellY = `least(${bins - 1}, floor((${q(f.y)} - ${num(ry.lo)}) / ${num(ry.w)}))`;
  return {
    title: `${f.y} against ${f.x}, in ${bins} × ${bins} cells`,
    note: `${noteRows(rows.length)} · cell ${fmt(rx.w)} wide by ${fmt(ry.w)} tall · ${present.length.toLocaleString()} of ${(bins * bins).toLocaleString()} cells hold rows`,
    sql: `SELECT ${cellX} AS x_bin, ${cellY} AS y_bin, count(*) AS n${zs ? `, avg(${q(f.z)}) AS mean_z` : ""}\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`, `${q(f.y)} IS NOT NULL`])}\nGROUP BY ALL\nORDER BY ALL;   -- cell edge = low + bin × width; low and width are ${num(rx.lo)}, ${num(rx.w)} (X) and ${num(ry.lo)}, ${num(ry.w)} (Y)`,
    summaryColumns: [f.x, f.y, f.z].filter(Boolean),
    table: () => ({ head: ["x_bin", "y_bin", "x_start", "y_start", "n", ...(zs ? ["mean_z"] : [])], rows: [...counts.keys()].sort((a, b) => a - b).map(k => { const cx = Math.floor(k / 1000), cy = k % 1000; return [cx, cy, rx.lo + cx * rx.w, ry.lo + cy * ry.w, counts.get(k), ...(zs ? [value(k)] : [])]; }) }),
  };
};

// -------- hexagonal bins of a scatter: the grid is regular in pixels, so its size is part of the SQL
const HEX_SQRT3 = Math.sqrt(3);
/** The hexagon (column, row) of a point in plot pixels, by the nearest of two interleaved lattices (d3-hexbin's rule). */
function hexCell(ux, uy, dx, dy) {
  const py = uy / dy, pj = Math.floor(py + 0.5);
  const px = ux / dx - (pj % 2) / 2, pi = Math.floor(px + 0.5);
  const py1 = py - pj;
  if (Math.abs(py1) * 3 > 1) {
    const px1 = px - pi, pi2 = pi + (px < pi ? -0.5 : 0.5), pj2 = pj + (py < pj ? -1 : 1);
    const px2 = px - pi2, py2 = py - pj2;
    const a1 = px1 * dx, b1 = py1 * dy, a2 = px2 * dx, b2 = py2 * dy;   // in pixels, so the distances are true distances
    if (a1 * a1 + b1 * b1 > a2 * a2 + b2 * b2) return [pi2 + (pj % 2 === 1 ? 0.5 : -0.5), pj2];
  }
  return [pi, pj];
}
DRAW.hex = function (cols, keep) {
  const f = state.fields, xs = cols[f.x], ys = cols[f.y];
  const rows = keep.filter(i => finite(xs[i]) && finite(ys[i]));
  if (!rows.length) throw new ChartMessage(`No rows have both ${f.x} and ${f.y}.`);
  let xlo = Infinity, xhi = -Infinity, ylo = Infinity, yhi = -Infinity;
  for (const i of rows) { if (xs[i] < xlo) xlo = xs[i]; if (xs[i] > xhi) xhi = xs[i]; if (ys[i] < ylo) ylo = ys[i]; if (ys[i] > yhi) yhi = ys[i]; }
  if (xhi === xlo) xhi = xlo + 1;
  if (yhi === ylo) yhi = ylo + 1;
  const { w, h } = svgSize();
  const across = Math.max(8, Math.min(80, Number(state.opts.hexBins) || 30));
  const probe = svgPlot({ w, h, x: { lo: xlo, hi: xhi }, y: { lo: ylo, hi: yhi }, body: () => "" });
  // every constant is rounded to the digits the SQL prints, so the page and the query bin each row alike
  const num = v => +v.toPrecision(15);
  const W = num(probe.iw), H = num(probe.ih), r = num(W / (across * HEX_SQRT3)), dx = num(r * HEX_SQRT3), dy = num(r * 1.5);
  const xRange = num(xhi - xlo), yRange = num(yhi - ylo);
  const bins = new Map();
  for (const i of rows) {
    const [c, rw] = hexCell((xs[i] - xlo) / xRange * W, (yhi - ys[i]) / yRange * H, dx, dy);
    const key = `${c}|${rw}`;
    const b = bins.get(key); if (b) b.n++; else bins.set(key, { c, r: rw, n: 1 });
  }
  const cells = [...bins.values()].sort((a, b) => a.r - b.r || a.c - b.c);
  const biggest = Math.max(...cells.map(c => c.n));
  const corners = [[0, -r], [dx / 2, -r / 2], [dx / 2, r / 2], [0, r], [-dx / 2, r / 2], [-dx / 2, -r / 2]];
  const plot = svgPlot({ w, h, x: { lo: xlo, hi: xhi }, y: { lo: ylo, hi: yhi }, xTitle: f.x, yTitle: f.y,
    body: (sx, sy, { m }) => cells.map(cell => {
      const cx = m.l + (cell.c + (cell.r % 2) / 2) * dx, cy = m.t + cell.r * dy;
      return `<polygon points="${corners.map(([a, b]) => `${(cx + a).toFixed(2)},${(cy + b).toFixed(2)}`).join(" ")}" fill="${shade(cell.n / biggest)}" stroke="${token("--surface")}" stroke-width="0.5"><title>${esc(`${counted(cell.n, "row")}`)}</title></polygon>`;
    }).join("") });
  placeSvg(plot.svg, scaleBar("Shade: rows in the hexagon", biggest.toLocaleString()));
  const sqlWhereText = sqlWhere([`${q(f.x)} IS NOT NULL`, `${q(f.y)} IS NOT NULL`]);
  const sql = `-- Hexagons are regular in pixels: ${across} across a ${Math.round(W)} × ${Math.round(H)} px plot area (this window), radius ${num(r)} px.\nWITH p AS (\n  SELECT (${q(f.x)} - ${num(xlo)}) / ${num(xRange)} * ${num(W)} AS ux, (${num(yhi)} - ${q(f.y)}) / ${num(yRange)} * ${num(H)} AS uy\n  ${fromSql().replace(/\n/g, "\n  ")}${sqlWhereText.replace(/\n/g, "\n  ")}\n),\na AS (SELECT *, uy / ${num(dy)} AS py, floor(uy / ${num(dy)} + 0.5) AS pj FROM p),\nb AS (SELECT *, ux / ${num(dx)} - (CAST(pj AS BIGINT) % 2) / 2.0 AS px FROM a),\nc AS (SELECT *, floor(px + 0.5) AS pi, py - pj AS py1 FROM b),\nd AS (SELECT *, px - pi AS px1, pi + CASE WHEN px < pi THEN -0.5 ELSE 0.5 END AS pi2, pj + CASE WHEN py < pj THEN -1 ELSE 1 END AS pj2 FROM c),\ne AS (SELECT *, abs(py1) * 3 > 1 AND (px1 * ${num(dx)}) * (px1 * ${num(dx)}) + (py1 * ${num(dy)}) * (py1 * ${num(dy)}) > ((px - pi2) * ${num(dx)}) * ((px - pi2) * ${num(dx)}) + ((py - pj2) * ${num(dy)}) * ((py - pj2) * ${num(dy)}) AS flip FROM d)\nSELECT CASE WHEN flip THEN pi2 + CASE WHEN CAST(pj AS BIGINT) % 2 = 1 THEN 0.5 ELSE -0.5 END ELSE pi END AS hex_col,\n       CASE WHEN flip THEN pj2 ELSE pj END AS hex_row, count(*) AS n\nFROM e\nGROUP BY ALL\nORDER BY ALL;`;
  return {
    title: `${f.y} against ${f.x}, in hexagonal bins`,
    note: `${noteRows(rows.length)} · ${counted(cells.length, "hexagon")} · up to ${counted(biggest, "row")} in one · every row is counted (no sample)`,
    sql, summaryColumns: [f.x, f.y],
    table: () => ({ head: ["hex_col", "hex_row", "n"], rows: cells.map(c => [c.c, c.r, c.n]) }),
  };
};

// -------- violins and ridgelines: Gaussian kernel density with Silverman's bandwidth
const DENSITY_GRID = 80, DENSITY_MAX_ROWS = 20000, VIOLIN_MAX_GROUPS = 12;
DRAW.violin = function (cols, keep) {
  const f = state.fields, ys = cols[f.y], xs = f.x ? cols[f.x] : null;
  const rows = keep.filter(i => finite(ys[i]) && (!xs || xs[i] !== null));
  if (!rows.length) throw new ChartMessage(`No values of ${f.y} pass the filters.`);
  const xInfo = xs ? columnInfo(f.x) : null;
  const cats = xs ? categoryLabels(xs, rows, xInfo.role) : { keys: ["All rows"], total: 1, label: k => k };
  const keys = cats.keys.slice(0, VIOLIN_MAX_GROUPS).sort(compareKeys);
  const index = new Map(keys.map((k, i) => [k, i]));
  const buckets = keys.map(() => []);
  for (const i of rows) { const c = xs ? index.get(xs[i]) : 0; if (c !== undefined) buckets[c].push(ys[i]); }
  const all = sortedNumbers(buckets.flat());
  const lo = all[0], hi = all[all.length - 1] === all[0] ? all[0] + 1 : all[all.length - 1];
  const grid = Array.from({ length: DENSITY_GRID }, (_, k) => lo + (hi - lo) * k / (DENSITY_GRID - 1));
  let thinned = false;
  const shapes = buckets.map(values => {
    const sorted = sortedNumbers(values);
    let basis = sorted;
    if (sorted.length > DENSITY_MAX_ROWS) {   // a seeded thinning: every k-th value of the sorted list
      const step = sorted.length / DENSITY_MAX_ROWS;
      basis = Array.from({ length: DENSITY_MAX_ROWS }, (_, k) => sorted[Math.floor(k * step)]);
      thinned = true;
    }
    const kd = sorted.length > 1 ? kernelDensity(basis, grid) : { density: grid.map(() => 0), bandwidth: null };
    return { n: sorted.length, sorted, density: kd.density, bandwidth: kd.bandwidth, q1: quantileSorted(sorted, 0.25), med: quantileSorted(sorted, 0.5), q3: quantileSorted(sorted, 0.75), mean: mean(sorted) };
  });
  const peak = Math.max(...shapes.flatMap(s => s.density));
  const { w, h } = svgSize();
  const ridge = f.shape === "ridgeline", ink = token("--ink");
  const labels = keys.map(k => cats.label(k));
  let plot;
  if (!ridge) {
    plot = svgPlot({ w, h, x: { lo: -0.5, hi: keys.length - 0.5, ticks: keys.map((_, i) => i), format: i => short(String(labels[i])) }, y: { lo, hi }, xTitle: f.x || "", yTitle: f.y,
      body: (sx, sy) => shapes.map((s, k) => {
        const reach = d => d * 0.92 * (sx(0.5) - sx(0)) / (peak || 1), cx = sx(k), color = seriesColor(k, keys.length);
        const left = grid.map((g, i) => `${(cx - reach(s.density[i])).toFixed(2)},${sy(g).toFixed(2)}`);
        const right = grid.map((g, i) => `${(cx + reach(s.density[i])).toFixed(2)},${sy(g).toFixed(2)}`).reverse();
        return `<polygon points="${[...left, ...right].join(" ")}" fill="${alpha(color, 0.35)}" stroke="${color}" stroke-width="1.5"><title>${esc(`${labels[k]}: n ${s.n.toLocaleString()}, median ${fmt(s.med)}, mean ${fmt(s.mean)}`)}</title></polygon>`
          + `<line x1="${cx}" x2="${cx}" y1="${sy(s.q1)}" y2="${sy(s.q3)}" stroke="${ink}" stroke-width="4" stroke-linecap="round"/><circle cx="${cx}" cy="${sy(s.med)}" r="3.5" fill="${token("--surface")}" stroke="${ink}" stroke-width="1.5"/>`;
      }).join("") });
  } else {
    const inner = h - 12 - Math.round(chartPx(48)), step = inner / (keys.length + 1);   // ridge k sits on a baseline 2 + k steps down and may rise 2 steps
    plot = svgPlot({ w, h, x: { lo, hi }, y: { lo: 0, hi: 1, ticks: [] }, xTitle: f.y, yTitle: f.x || "",
      yLabels: keys.map((_, k) => ({ y: 12 + (k + 2) * step - 5, text: short(String(labels[k])) })),
      body: (sx, sy, { m }) => shapes.map((s, k) => {
        const base = m.t + (k + 2) * step, color = seriesColor(k, keys.length), rise = d => d * 2 * step / (peak || 1);
        const pts = grid.map((g, i) => `${sx(g).toFixed(2)},${(base - rise(s.density[i])).toFixed(2)}`);
        return `<polygon points="${sx(lo)},${base} ${pts.join(" ")} ${sx(hi)},${base}" fill="${alpha(color, 0.45)}" stroke="${color}" stroke-width="1.5"><title>${esc(`${labels[k]}: n ${s.n.toLocaleString()}, median ${fmt(s.med)}, mean ${fmt(s.mean)}`)}</title></polygon>`
          + `<line x1="${sx(s.med)}" x2="${sx(s.med)}" y1="${base}" y2="${base - step * 0.7}" stroke="${ink}" stroke-width="1.5"/>`;
      }).join("") });
  }
  placeSvg(plot.svg, `<div class="scale"><span>Shape: Gaussian kernel density, Silverman bandwidth (0.9 · min(SD, IQR ÷ 1.34) · n^-0.2), drawn on one scale for all groups.${ridge ? " Line: median." : " Bar: middle half; dot: median."}</span></div>`);
  const table = () => ({ head: [f.x || "group", "n", "min", "q1", "median", "q3", "max", "mean", "bandwidth"], rows: shapes.map((s, k) => [labels[k], s.n, s.sorted[0], s.q1, s.med, s.q3, s.sorted[s.sorted.length - 1], s.mean, s.bandwidth]) });
  const y = q(f.y);
  return {
    title: `${f.y}${xs ? ` by ${f.x}` : ""}, ${ridge ? "ridgeline" : "violins"}`,
    note: `${noteRows(rows.length)}${cats.total > keys.length ? ` · the ${keys.length} most common of ${cats.total.toLocaleString()} values` : ""}${thinned ? ` · densities use ${DENSITY_MAX_ROWS.toLocaleString()} evenly spaced values of each larger group` : ""}`,
    sql: `SELECT ${xs ? q(f.x) + ", " : ""}count(${y}) AS n, min(${y}) AS min, quantile_cont(${y}, [0.25, 0.5, 0.75]) AS quartiles, max(${y}) AS max, avg(${y}) AS mean, stddev_samp(${y}) AS sd,\n       0.9 * least(stddev_samp(${y}), (quantile_cont(${y}, 0.75) - quantile_cont(${y}, 0.25)) / 1.34) * pow(count(${y}), -0.2) AS bandwidth\n${fromSql()}${sqlWhere([`${y} IS NOT NULL`])}${xs ? "\nGROUP BY ALL\nORDER BY ALL" : ""};   -- the page draws a Gaussian kernel density with this bandwidth`,
    summaryColumns: [f.y, f.x].filter(Boolean), table,
  };
};

// -------- multiple regression: ordinary least squares with a coefficient table
/** Inverse of a symmetric positive-definite matrix by Gauss-Jordan elimination, or null when it is (nearly) singular. */
function invertMatrix(a) {
  const n = a.length, m = a.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  const tiny = 1e-9 * Math.max(...a.map((row, i) => Math.abs(row[i])));   // relative: the diagonal grows with the rows
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
    if (!(Math.abs(m[p][c]) > tiny)) return null;
    [m[c], m[p]] = [m[p], m[c]];
    const d = m[c][c];
    for (let j = 0; j < 2 * n; j++) m[c][j] /= d;
    for (let r = 0; r < n; r++) if (r !== c) { const k = m[r][c]; if (k) for (let j = 0; j < 2 * n; j++) m[r][j] -= k * m[c][j]; }
  }
  return m.map(row => row.slice(n));
}
const pText = p => (!Number.isFinite(p) ? "–" : p < 0.0001 ? "< 0.0001" : p.toFixed(4));
/** OLS of ``y`` on the columns ``x`` (arrays of equal length, no missing values): coefficients, errors, t, p, R². */
function olsFit(names, x, y) {
  const n = y.length, p = names.length;
  const mx = x.map(c => mean(c)), my = mean(y), sx = x.map((c, j) => Math.sqrt(c.reduce((s, v) => s + (v - mx[j]) ** 2, 0) / (n - 1)));
  if (sx.some(s => !(s > 0))) return { error: "A predictor does not vary across these rows." };
  if (!y.some(v => v !== y[0])) return { error: "The outcome does not vary across these rows, so there is nothing to explain." };
  const z = x.map((c, j) => c.map(v => (v - mx[j]) / sx[j]));   // standardized, so the matrix is well conditioned
  const A = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => { let s = 0; for (let r = 0; r < n; r++) s += z[i][r] * z[j][r]; return s; }));
  const bvec = z.map(c => { let s = 0; for (let r = 0; r < n; r++) s += c[r] * (y[r] - my); return s; });
  const inv = invertMatrix(A);
  if (!inv || inv.some((row, i) => !(row[i] > 0))) return { error: "The predictors are collinear (one is a combination of the others), so the coefficients are not defined." };
  const bz = inv.map(row => row.reduce((s, v, j) => s + v * bvec[j], 0));
  let sse = 0, sst = 0;
  for (let r = 0; r < n; r++) { let fit = my; for (let j = 0; j < p; j++) fit += bz[j] * z[j][r]; sse += (y[r] - fit) ** 2; sst += (y[r] - my) ** 2; }
  const df = n - p - 1, s2 = sse / df, tq = tQuantile975(df);
  const coef = names.map((name, j) => {
    const b = bz[j] / sx[j], se = Math.sqrt(s2 * inv[j][j]) / sx[j], t = b / se;
    return { name, b, se, t, p: tTwoSidedP(t, df), lo: b - tq * se, hi: b + tq * se };
  });
  const b0 = my - coef.reduce((s, c, j) => s + c.b * mx[j], 0);
  // variance of the intercept: s²(1/n + Σ Σ x̄ᵢ x̄ⱼ Cov), with the covariance in the original units
  let v0 = 1 / n;
  for (let i = 0; i < p; i++) for (let j = 0; j < p; j++) v0 += inv[i][j] / (sx[i] * sx[j]) * mx[i] * mx[j];
  const se0 = Math.sqrt(s2 * v0), t0 = b0 / se0;
  const intercept = { name: "(intercept)", b: b0, se: se0, t: t0, p: tTwoSidedP(t0, df), lo: b0 - tq * se0, hi: b0 + tq * se0 };
  const r2 = 1 - sse / sst;
  return { n, p, df, coef: [intercept, ...coef], r2, adj: 1 - (1 - r2) * (n - 1) / df, sigma: Math.sqrt(s2), sd_y: Math.sqrt(sst / (n - 1)) };
}
DRAW.regression = function (cols, keep) {
  const f = state.fields, ys = cols[f.y];
  const preds = (f.cols_regression || []).filter(n => n !== f.y && cols[n]);
  if (!preds.length) throw new ChartMessage("Choose at least one predictor other than the outcome.");
  const rows = keep.filter(i => finite(ys[i]) && preds.every(n => finite(cols[n][i])));
  if (rows.length <= preds.length + 1) throw new ChartMessage(`Rows with every column: ${rows.length}; a regression with ${preds.length} predictors needs more than ${preds.length + 1}.`);
  const fit = olsFit(preds, preds.map(n => rows.map(i => cols[n][i])), rows.map(i => ys[i]));
  destroyChart(); showSurface("heatmap");
  const sqlTerms = [`count(*) AS n`, `sum(${q(f.y)}) AS "sum_${f.y}"`, `sum(${q(f.y)} * ${q(f.y)}) AS "ss_${f.y}"`];
  preds.forEach((a, i) => {
    sqlTerms.push(`sum(${q(a)}) AS ${q("sum_" + a)}`, `sum(${q(a)} * ${q(f.y)}) AS ${q("xy_" + a)}`);
    preds.slice(i).forEach(b => sqlTerms.push(`sum(${q(a)} * ${q(b)}) AS ${q("xx_" + a + "_" + b)}`));
  });
  const sql = `-- The page solves the normal equations (X'X) b = X'y from these sums; the rows are those with every column present.\nSELECT ${sqlTerms.join(",\n       ")}\n${fromSql()}${sqlWhere([f.y, ...preds].map(n => `${q(n)} IS NOT NULL`))};`;
  if (fit.error) {
    surface.heat.innerHTML = `<p class="def">${esc(fit.error)}</p>`;
    return { title: `${f.y} on ${preds.length} predictor${preds.length === 1 ? "" : "s"}`, note: noteRows(rows.length), sql, summaryColumns: [f.y, ...preds], noPicture: true };
  }
  const head = ["Term", "Estimate", "Std. error", "t", "p", "95% low", "95% high", "Standardized β"];
  const sds = [null, ...preds.map(n => sd(rows.map(i => cols[n][i])))];
  const std = fit.coef.map((c, k) => (k === 0 ? null : c.b * sds[k] / fit.sd_y));
  surface.heat.innerHTML = `<div class="table-wrap"><table class="data"><thead><tr>${head.map((h, k) => `<th class="${k ? "num" : ""}">${h}</th>`).join("")}</tr></thead><tbody>`
    + fit.coef.map((c, r) => `<tr><td>${r ? `<code data-col="${esc(c.name)}">${esc(c.name)}</code>` : esc(c.name)}</td>${[c.b, c.se, c.t, c.p, c.lo, c.hi, std[r]].map((v, k) => `<td class="num">${k === 3 ? (v === null ? "–" : pText(v)) : v === null ? "–" : fmt(v)}</td>`).join("")}</tr>`).join("")
    + `</tbody></table></div><div class="scale"><span>n = ${fit.n.toLocaleString()} · R² ${fit.r2.toFixed(4)} · adjusted R² ${fit.adj.toFixed(4)} · residual SD ${fmt(fit.sigma)} on ${fit.df.toLocaleString()} degrees of freedom. Standardized β: the change in ${esc(f.y)}, in its own SDs, for one SD of the predictor.</span></div>`;
  return {
    title: `${f.y} on ${preds.length} predictor${preds.length === 1 ? "" : "s"}`,
    note: `n = ${rows.length.toLocaleString()} complete rows · R² ${fit.r2.toFixed(3)} · adjusted ${fit.adj.toFixed(3)}`,
    sql, summaryColumns: [f.y, ...preds], noPicture: true,
    table: () => ({ head, rows: fit.coef.map((c, k) => [c.name, c.b, c.se, c.t, c.p, c.lo, c.hi, std[k]]) }),
  };
};

// -------- pivot table with subtotals
const PIVOT_MAX_ROWS = 400, PIVOT_MAX_COLUMNS = 12, PIVOT_ALL = "\u0000all";
DRAW.pivot = function (cols, keep) {
  const f = state.fields, agg = AGGREGATIONS[f.agg], ys = f.agg === "count" ? null : cols[f.y];
  const rowFields = [f.r1, f.r2].filter(Boolean), across = f.c1 || "";
  const label = (name, i) => { const v = cols[name][i]; return v === null ? "(missing)" : columnInfo(name).role === "date" ? fmtDate(v) : String(v); };
  const rows = keep;
  if (!rows.length) throw new ChartMessage("No rows pass the filters.");
  const needsValues = !["count", "sum", "mean", "min", "max", "sd"].includes(f.agg);
  if (needsValues && rows.length > 500000) throw new ChartMessage(`${agg.label} needs every value kept: pick Count, Sum, Mean, Minimum, Maximum or SD for more than 500,000 rows.`);
  const stats = new Map();   // key "r1|r2|c" with PIVOT_ALL for a total -> a running summary
  const bump = (key, y) => {
    let s = stats.get(key);
    if (!s) stats.set(key, s = { n: 0, rows: 0, sum: 0, mean: 0, m2: 0, min: Infinity, max: -Infinity, vals: needsValues ? [] : null });
    s.rows++;
    if (finite(y)) {
      s.n++; s.sum += y; const d = y - s.mean; s.mean += d / s.n; s.m2 += d * (y - s.mean);
      if (y < s.min) s.min = y; if (y > s.max) s.max = y;
      if (s.vals) s.vals.push(y);
    }
  };
  const rowKeys = new Map(), colCounts = new Map();
  for (const i of rows) {
    const r1 = label(f.r1, i), r2 = f.r2 ? label(f.r2, i) : null, c = across ? label(across, i) : null, y = ys ? ys[i] : 1;
    const rk = r2 === null ? [r1] : [r1, r2];
    if (!rowKeys.has(rk.join("\u0001"))) rowKeys.set(rk.join("\u0001"), rk);
    if (c !== null) colCounts.set(c, (colCounts.get(c) || 0) + 1);
    const cs = c === null ? [PIVOT_ALL] : [c, PIVOT_ALL];
    for (const cc of cs) {
      bump(`${r1}\u0001${r2 ?? ""}\u0001${cc}`, y);
      if (f.r2) bump(`${r1}\u0001${PIVOT_ALL}\u0001${cc}`, y);
      bump(`${PIVOT_ALL}\u0001${PIVOT_ALL}\u0001${cc}`, y);
    }
  }
  const value = key => {
    const s = stats.get(key);
    if (!s) return null;
    if (f.agg === "count") return s.rows;
    if (!s.n) return null;
    if (f.agg === "sum") return s.sum;
    if (f.agg === "mean") return s.mean;
    if (f.agg === "min") return s.min;
    if (f.agg === "max") return s.max;
    if (f.agg === "sd") return s.n > 1 ? Math.sqrt(s.m2 / (s.n - 1)) : null;
    return agg.fn(s.vals);
  };
  const colKeys = across ? [...colCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, PIVOT_MAX_COLUMNS).map(e => e[0]).sort(compareKeys) : [];
  const lines = [...rowKeys.values()].sort((a, b) => compareKeys(a[0], b[0]) || (a[1] === undefined ? 0 : compareKeys(a[1], b[1])));
  if (lines.length > PIVOT_MAX_ROWS) throw new ChartMessage(`${lines.length.toLocaleString()} row groups: pick columns with fewer distinct values (at most ${PIVOT_MAX_ROWS}).`);
  const heads = [...colKeys, PIVOT_ALL];
  const fmtCell = v => (v === null ? "" : f.agg === "count" ? v.toLocaleString() : fmt(v));
  const shades = lines.flatMap(([r1, r2]) => (across ? colKeys : [PIVOT_ALL]).map(c => value(`${r1}\u0001${r2 ?? ""}\u0001${c}`))).filter(finite);
  const low = Math.min(...shades), high = Math.max(...shades);
  const cell = (r1, r2, c, cls) => {
    const v = value(`${r1}\u0001${r2}\u0001${c}`), shaded = f.shade && !cls && (c !== PIVOT_ALL || !across) && finite(v) && high > low;
    const heat = shaded ? Math.round(8 + 82 * (v - low) / (high - low)) : 0;
    const style = shaded ? ` style="--heat:${heat}%; color:${textOn(alpha(token("--single"), heat / 100), token("--ink"), 4.5)}"` : "";
    return `<td class="num${shaded ? " cell" : ""}"${style}>${fmtCell(v)}</td>`;
  };
  const tr = (labels, r1, r2, cls) => `<tr class="${cls}">${labels}${heads.map(c => cell(r1, r2, c, cls)).join("")}</tr>`;
  const out = [];
  let lastR1 = null;
  const flush = r1 => { if (f.r2 && r1 !== null) out.push(tr(`<td colspan="2"><b>${esc(r1)} total</b></td>`, r1, PIVOT_ALL, "subtotal")); };
  for (const [r1, r2] of lines) {
    if (f.r2 && lastR1 !== null && r1 !== lastR1) flush(lastR1);
    out.push(tr(f.r2 ? `<td>${r1 === lastR1 ? "" : esc(r1)}</td><td>${esc(r2)}</td>` : `<td>${esc(r1)}</td>`, r1, r2 ?? "", ""));
    lastR1 = r1;
  }
  if (f.r2) flush(lastR1);
  out.push(tr(`<td${f.r2 ? ' colspan="2"' : ""}><b>All rows</b></td>`, PIVOT_ALL, PIVOT_ALL, "grand"));
  destroyChart(); showSurface("heatmap");
  const headCells = heads.map(c => `<th class="num">${c === PIVOT_ALL ? "All" : esc(c)}</th>`).join("");
  surface.heat.innerHTML = `<div class="table-wrap"><table class="data pivot"><thead><tr>${f.r2 ? `<th>${esc(f.r1)}</th><th>${esc(f.r2)}</th>` : `<th>${esc(f.r1)}</th>`}${headCells}</tr>${across ? `<tr><th colspan="${(f.r2 ? 2 : 1)}"></th><th colspan="${heads.length}" class="num">${esc(across)}</th></tr>` : ""}</thead><tbody>${out.join("")}</tbody></table></div>`
    + `<div class="scale"><span>Subtotals and totals are computed from the rows, not from the cells above them.${colCounts.size > colKeys.length ? ` Only the ${colKeys.length} most common values of ${esc(across)} are columns; the All column still counts every row.` : ""}</span></div>`;
  const dims = [...rowFields, across].filter(Boolean).map(q);
  const sets = [];
  const rowSets = f.r2 ? [[f.r1, f.r2], [f.r1], []] : [[f.r1], []];
  for (const rs of rowSets) { sets.push([...rs, ...(across ? [across] : [])]); if (across) sets.push([...rs]); }
  const setText = sets.map(s => `(${s.map(q).join(", ")})`).join(", ");
  const sql = `SELECT ${dims.join(", ")}, ${agg.sql(ys ? q(f.y) : "")} AS value, ${ys ? `count(${q(f.y)})` : "count(*)"} AS n, grouping(${dims.join(", ")}) AS subtotal_level\n${fromSql()}${sqlWhere()}\nGROUP BY GROUPING SETS (${setText})\nORDER BY ALL;   -- NULL in a column with subtotal_level above 0 means "all values"; "(missing)" on the page is a real NULL`;
  const tableRows = [];
  for (const [r1, r2] of lines) for (const c of heads) tableRows.push([r1, r2 ?? "", c === PIVOT_ALL ? "All" : c, value(`${r1}\u0001${r2 ?? ""}\u0001${c}`)]);
  return {
    title: `${f.agg === "count" ? "Rows" : `${agg.label} of ${f.y}`} by ${rowFields.join(" and ")}${across ? `, across ${across}` : ""}`,
    note: `${noteRows(rows.length)} · ${lines.length.toLocaleString()} row group${lines.length === 1 ? "" : "s"}${f.r2 ? " with subtotals" : ""}`,
    sql, summaryColumns: [...rowFields, across, ys ? f.y : null].filter(Boolean), noPicture: true,
    table: () => ({ head: [...rowFields.length === 2 ? [f.r1, f.r2] : [f.r1, "(none)"], across || "(none)", "value"], rows: tableRows }),
  };
};

