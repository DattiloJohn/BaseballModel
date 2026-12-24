/* Draws the shape charts: treemap, sunburst, Sankey, bubbles, word cloud, Gantt, calendar and others.
   The positions come from the file before this one. */
// ---------------------------------------------------------------- a measure over several columns at once (treemap, sunburst, Sankey)
const nameOf = (name, v) => (columnInfo(name).role === "date" ? fmtDate(v) : String(v));
/** The rows that have a value in every column of `names`, and their sums (or counts) for each distinct combination. */
function pathTotals(cols, keep, names, y) {
  const ys = y ? cols[y] : null, totals = new Map(); let used = 0;
  for (const i of keep) {
    if (names.some(n => cols[n][i] === null) || (ys && !finite(ys[i]))) continue;
    used++;
    const key = names.map(n => cols[n][i]);
    const k = key.join("\u0001"), cell = totals.get(k);
    if (cell) { cell.value += ys ? ys[i] : 1; cell.n++; } else totals.set(k, { key, value: ys ? ys[i] : 1, n: 1 });
  }
  return { cells: [...totals.values()].filter(c => c.value > 0), used, skipped: keep.length - used };
}
/** A tree of those totals; each level keeps its `limit` biggest children and folds the rest into one "Other". */
function buildTree(cells, names, limit) {
  const grow = (list, depth) => {
    const byKey = new Map();
    for (const c of list) { const k = c.key[depth]; const b = byKey.get(k); if (b) { b.value += c.value; b.n += c.n; b.cells.push(c); } else byKey.set(k, { key: k, value: c.value, n: c.n, cells: [c] }); }
    const sorted = [...byKey.values()].sort((a, b) => b.value - a.value || compareKeys(a.key, b.key));
    const kept = sorted.slice(0, limit), rest = sorted.slice(limit);
    const nodes = kept.map(b => ({ label: nameOf(names[depth], b.key), value: b.value, n: b.n, children: depth + 1 < names.length ? grow(b.cells, depth + 1) : [] }));
    if (rest.length) nodes.push({ label: `Other (${rest.length.toLocaleString()})`, value: rest.reduce((s, b) => s + b.value, 0), n: rest.reduce((s, b) => s + b.n, 0), children: [], other: true });
    return nodes;
  };
  return grow(cells, 0);
}
function pathSql(names, f) {
  return measureStatement({ keys: names.map(q).join(", "), from: fromSql(), where: sqlWhere(names.map(n => `${q(n)} IS NOT NULL`)), y: f.agg === "count" ? null : f.y, aggKey: f.agg, ciKind: null, weight: null, ranks: [], order: "ALL" });
}
function pathNames(f, max) { return [f.x, ...f.group].slice(0, max); }
function pathSetup(cols, keep, max) {
  const f = state.fields, names = pathNames(f, max), { cells, used, skipped } = pathTotals(cols, keep, names, f.agg === "count" ? null : f.y);
  if (!cells.length) throw new ChartMessage(`No positive ${measureTitle(f).toLowerCase()} for ${names.join(" and ")}.`);
  return { f, names, cells, used, skipped, note: `${noteRows(used)}${skipped ? ` · ${counted(skipped, "row")} with a missing value left out` : ""}` };
}
const pathTable = (names, cells) => () => ({ head: [...names, "value", "n"], rows: cells.map(c => [...c.key.map((k, i) => nameOf(names[i], k)), c.value, c.n]) });

// ---- treemap
function drawTreemap(cols, keep) {
  const { f, names, cells, note } = pathSetup(cols, keep, 2), tree = buildTree(cells, names, Math.max(2, Math.min(40, Number(f.top) || 20)));
  const total = tree.reduce((s, n) => s + n.value, 0), split = names.length > 1;
  const allSub = [...new Set(tree.flatMap(n => n.children.filter(c => !c.other).map(c => c.label)))], subLabels = allSub.slice(0, 8);
  const color = label => (subLabels.includes(label) ? seriesColor(subLabels.indexOf(label), subLabels.length) : alpha(token("--muted"), 0.7));
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart(area => {
    const blocks = squarify(tree.map(n => n.value), area.left, area.top, area.width, area.height), items = [];
    tree.forEach((n, i) => {
      const b = blocks[i], inset = { x: b.x + 1, y: b.y + 1, w: Math.max(1, b.w - 2), h: Math.max(1, b.h - 2) };
      if (!split || !n.children.length) {
        const fill = n.other ? alpha(token("--muted"), 0.7) : alpha(seriesColor(0, 1), 0.45 + 0.5 * Math.sqrt(n.value / tree[0].value));
        items.push(rectShape(inset, fill, [n.label, fmt(n.value)], [n.label, `${measureTitle(f)}: ${fmt(n.value)}`, `${(100 * n.value / total).toFixed(1)}% of the total`]));
        return;
      }
      const head = inset.h > 40 ? 16 : 0, inner = { x: inset.x, y: inset.y + head, w: inset.w, h: inset.h - head }, rects = squarify(n.children.map(c => c.value), inner.x, inner.y, inner.w, inner.h);
      n.children.forEach((c, j) => items.push(rectShape(rects[j], c.other ? alpha(token("--muted"), 0.7) : color(c.label), [c.label, fmt(c.value)], [`${n.label} · ${c.label}`, `${measureTitle(f)}: ${fmt(c.value)}`, `${(100 * c.value / n.value).toFixed(1)}% of ${n.label}`, `${(100 * c.value / total).toFixed(1)}% of the total`])));
      if (head) items.push({ tip: null, hit: () => false, draw(ctx) { ctx.fillStyle = token("--ink"); ctx.font = `600 ${chartPx(11.5)}px ${token("--body")}`; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(`${n.label} · ${fmt(n.value)}`, inset.x + 2, inset.y + 1, inset.w - 4); } });
    });
    return items;
  });
  return { title: `${measureTitle(f)} by ${names.join(" and ")}`, note: `${note} · area is the value${split ? ` · blocks are ${f.x}, colours are ${names[1]}` : ""} · the biggest ${tree.filter(n => !n.other).length} of each level`,
    legend: split ? [...subLabels.map(l => [l, color(l)]), ...(allSub.length > subLabels.length ? [["Other values", color(null)]] : [])] : null, sql: pathSql(names, f), summaryColumns: [...names, f.agg === "count" ? null : f.y].filter(Boolean), table: pathTable(names, cells) };
}

// ---- sunburst
function drawSunburst(cols, keep) {
  const { f, names, cells, note } = pathSetup(cols, keep, 4), tree = buildTree(cells, names, Math.max(2, Math.min(12, Number(f.top) || 8)));
  const total = tree.reduce((s, n) => s + n.value, 0), rings = names.length;
  const colorOf = (i, other) => (other ? alpha(token("--muted"), 0.7) : seriesColor(i, tree.filter(n => !n.other).length));
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart(area => {
    const cx = area.left + area.width / 2, cy = area.top + area.height / 2, outer = Math.min(area.width, area.height) / 2 - 4, hole = outer * 0.18, band = (outer - hole) / rings, items = [];
    const arc = (a0, a1, depth, fill, tip, label) => items.push({ tip, hit: (x, y) => { const r = Math.hypot(x - cx, y - cy); let a = Math.atan2(y - cy, x - cx) + Math.PI / 2; if (a < 0) a += 2 * Math.PI; return r >= hole + depth * band && r < hole + (depth + 1) * band && a >= a0 && a < a1; },
      draw(ctx, hovered) {
        ctx.beginPath(); ctx.arc(cx, cy, hole + (depth + 1) * band, a0 - Math.PI / 2, a1 - Math.PI / 2); ctx.arc(cx, cy, hole + depth * band, a1 - Math.PI / 2, a0 - Math.PI / 2, true); ctx.closePath();
        ctx.fillStyle = fill; ctx.fill(); ctx.lineWidth = hovered ? 3 : 1.5; ctx.strokeStyle = hovered ? token("--ink") : token("--surface"); ctx.stroke();
        const mid = (a0 + a1) / 2 - Math.PI / 2, r = hole + (depth + 0.5) * band;
        if (label && (a1 - a0) * r > 44 && band > 22) { ctx.fillStyle = textOn(fill, "#ffffff", 4); ctx.font = `600 ${chartPx(11)}px ${token("--body")}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(label, cx + r * Math.cos(mid), cy + r * Math.sin(mid), band - 6); }
      } });
    let start = 0;
    tree.forEach((n, i) => {
      const walk = (node, a0, depth, color, path) => {
        const span = 2 * Math.PI * node.value / total, a1 = a0 + span;
        arc(a0, a1, depth, depth ? alpha(color, 0.9 - 0.18 * depth) : color, [path.concat(node.label).join(" › "), `${measureTitle(f)}: ${fmt(node.value)}`, `${(100 * node.value / total).toFixed(1)}% of the total`], node.label);
        let at = a0; for (const c of node.children) { walk(c, at, depth + 1, color, path.concat(node.label)); at += 2 * Math.PI * c.value / total; }
      };
      walk(n, start, 0, colorOf(i, n.other), []); start += 2 * Math.PI * n.value / total;
    });
    return items;
  });
  return { title: `${measureTitle(f)} by ${names.join(" › ")}`, note: `${note} · rings from the middle: ${names.join(", then ")} · the biggest ${tree.filter(n => !n.other).length} of each level`, legend: tree.map((n, i) => [n.label, colorOf(i, n.other)]), sql: pathSql(names, f),
    summaryColumns: [...names, f.agg === "count" ? null : f.y].filter(Boolean), table: pathTable(names, cells) };
}

// ---- Sankey: the flow of the measure from one column to the next
function drawSankey(cols, keep) {
  const { f, names, cells, note } = pathSetup(cols, keep, 4);
  if (names.length < 2) throw new ChartMessage("Pick at least one column under “Then to”: the flow runs from the first column to the next.");
  const limit = Math.max(2, Math.min(12, Number(f.top) || 8)), labels = names.map(() => new Map());
  names.forEach((_, c) => {
    const sums = new Map(); for (const cell of cells) sums.set(cell.key[c], (sums.get(cell.key[c]) || 0) + cell.value);
    const ranked = [...sums.entries()].sort((a, b) => b[1] - a[1] || compareKeys(a[0], b[0])), kept = ranked.slice(0, limit);
    kept.forEach(([k], i) => labels[c].set(k, i));
    if (ranked.length > limit) labels[c].other = limit;
  });
  const slot = (c, k) => (labels[c].has(k) ? labels[c].get(k) : labels[c].other);
  const names2 = names.map((n, c) => [...labels[c].keys()].map(k => nameOf(n, k)).concat(labels[c].other !== undefined ? ["Other"] : []));
  const columns = names.map((_, c) => names2[c].map(() => 0)), flows = new Map();
  for (const cell of cells) {
    names.forEach((_, c) => { columns[c][slot(c, cell.key[c])] += cell.value; });
    for (let c = 0; c + 1 < names.length; c++) { const k = `${c}|${slot(c, cell.key[c])}|${slot(c + 1, cell.key[c + 1])}`; flows.set(k, (flows.get(k) || 0) + cell.value); }
  }
  const links = [...flows].map(([k, value]) => { const [column, from, to] = k.split("|").map(Number); return { column, from, to, value }; });
  const total = columns[0].reduce((s, v) => s + v, 0), tone = c => seriesColor(c, names.length);
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart(area => {
    const pad = Math.min(chartPx(110), area.width * 0.22), { nodes, ribbons } = layoutSankey(columns, links, area.width - 2 * pad, area.height, 14, 8), items = [];
    const ox = area.left + pad, oy = area.top;
    for (const l of ribbons) {
      const from = names2[l.column][l.from], to = names2[l.column + 1][l.to], tip = [`${from} → ${to}`, `${measureTitle(f)}: ${fmt(l.value)}`, `${(100 * l.value / total).toFixed(1)}% of the total`], mid = (l.x0 + l.x1) / 2;
      items.push({ tip, hit: (x, y) => { const t = (x - ox - l.x0) / (l.x1 - l.x0); if (t < 0 || t > 1) return false; const s = t * t * (3 - 2 * t), yy = oy + l.y0 + (l.y1 - l.y0) * s; return y >= yy && y <= yy + l.h; },
        draw(ctx, hovered) { ctx.beginPath(); ctx.moveTo(ox + l.x0, oy + l.y0); ctx.bezierCurveTo(ox + mid, oy + l.y0, ox + mid, oy + l.y1, ox + l.x1, oy + l.y1); ctx.lineTo(ox + l.x1, oy + l.y1 + l.h); ctx.bezierCurveTo(ox + mid, oy + l.y1 + l.h, ox + mid, oy + l.y0 + l.h, ox + l.x0, oy + l.y0 + l.h); ctx.closePath(); ctx.fillStyle = alpha(tone(l.column), hovered ? 0.6 : 0.3); ctx.fill(); } });
    }
    nodes.forEach((col, c) => col.forEach((n, i) => items.push({ tip: [names2[c][i], `${measureTitle(f)}: ${fmt(n.value)}`, `${(100 * n.value / total).toFixed(1)}% of the total`], hit: (x, y) => x >= ox + n.x && x <= ox + n.x + 14 && y >= oy + n.y && y <= oy + n.y + n.h,
      draw(ctx, hovered) { ctx.fillStyle = hovered ? token("--ink") : tone(c); ctx.fillRect(ox + n.x, oy + n.y, 14, Math.max(1, n.h)); const left = c === nodes.length - 1; ctx.fillStyle = token("--ink"); ctx.font = `${chartPx(11.5)}px ${token("--body")}`; ctx.textBaseline = "middle"; ctx.textAlign = left ? "left" : "right"; if (n.h > 10) ctx.fillText(names2[c][i], left ? ox + n.x + 20 : ox + n.x - 6, oy + n.y + n.h / 2, pad - 8); } })));
    return items;
  });
  return { title: `${measureTitle(f)} flowing ${names.join(" → ")}`, note: `${note} · the biggest ${limit} of each column, the rest as “Other” · ribbon width is the value`, legend: names.map((n, c) => [n, tone(c)]), sql: pathSql(names, f),
    summaryColumns: [...names, f.agg === "count" ? null : f.y].filter(Boolean), table: pathTable(names, cells) };
}

// ---- packed bubbles, waffle and word cloud: one category each, sized by its total
function categoryTotals(cols, keep, limit) {
  const f = state.fields, c = categoryCells(cols, keep, { splitOn: false, maxCats: Infinity }), p = partsOf(c, limit);
  if (!p.parts.length) throw new ChartMessage(`No positive ${measureTitle(f).toLowerCase()} for the values of ${f.x}.`);
  return { f, c, p };
}
function drawPacked(cols, keep) {
  const { f, c, p } = categoryTotals(cols, keep, Math.max(3, Math.min(60, Number(state.fields.top) || 30))), parts = p.parts, first = parts[0].value, hue = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart(area => {
    const radii = parts.map(x => 6 + 60 * Math.sqrt(x.value / first)), spots = packCircles(radii);
    const minX = Math.min(...spots.map((s, i) => s.x - radii[i])), maxX = Math.max(...spots.map((s, i) => s.x + radii[i])), minY = Math.min(...spots.map((s, i) => s.y - radii[i])), maxY = Math.max(...spots.map((s, i) => s.y + radii[i]));
    const k = Math.min(area.width / (maxX - minX), area.height / (maxY - minY)), ox = area.left + (area.width - k * (maxX - minX)) / 2 - k * minX, oy = area.top + (area.height - k * (maxY - minY)) / 2 - k * minY;
    return parts.map((x, i) => { const cx = ox + k * spots[i].x, cy = oy + k * spots[i].y, r = k * radii[i];
      return { tip: [x.label, `${measureTitle(f)}: ${fmt(x.value)}`, `${(100 * x.value / p.total).toFixed(1)}% of the total`], hit: (px, py) => Math.hypot(px - cx, py - cy) <= r,
        draw(ctx, hovered) { ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); const fill = x.other ? alpha(token("--muted"), 0.6) : alpha(hue, 0.35 + 0.6 * Math.sqrt(x.value / first)); ctx.fillStyle = fill; ctx.fill(); ctx.lineWidth = hovered ? 3 : 1.5; ctx.strokeStyle = hovered ? token("--ink") : token("--surface"); ctx.stroke();
          if (r > 22) { ctx.fillStyle = textOn(fill, "#ffffff", 4); ctx.font = `600 ${chartPx(11)}px ${token("--body")}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(x.label, cx, cy - 6, 2 * r - 6); ctx.fillText(fmt(x.value), cx, cy + 8, 2 * r - 6); } } }; });
  });
  return { title: `${measureTitle(f)} by ${f.x}`, note: partsNote(c, p).replace(/ · shares need.*$/, "") + " · area is the value", legend: null, sql: categorySql(), summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean), table: partsTable(f, parts, p.total) };
}
function drawWaffle(cols, keep) {
  const { f, c, p } = categoryTotals(cols, keep, Math.max(2, Math.min(8, Number(state.fields.top) || 6))), parts = p.parts, cells = waffleCells(parts.map(x => x.value)), colors = partColors(parts);
  const owner = cells.flatMap((n, i) => Array(n).fill(i));
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart(area => {
    const size = Math.min(area.width, area.height), cell = size / 10, ox = area.left + (area.width - size) / 2, oy = area.top + (area.height - size) / 2;
    return owner.map((i, n) => { const r = { x: ox + (n % 10) * cell + 1.5, y: oy + (9 - Math.floor(n / 10)) * cell + 1.5, w: cell - 3, h: cell - 3 };
      return { tip: [parts[i].label, `${measureTitle(f)}: ${fmt(parts[i].value)}`, `${(100 * parts[i].value / p.total).toFixed(1)}% (${cells[i]} of 100 squares)`], hit: (x, y) => inRect(x, y, r),
        draw(ctx, hovered) { ctx.fillStyle = colors[i]; ctx.beginPath(); ctx.roundRect(r.x, r.y, r.w, r.h, 3); ctx.fill(); if (hovered) { ctx.lineWidth = 2.5; ctx.strokeStyle = token("--ink"); ctx.stroke(); } } }; });
  });
  return { title: `Share of ${measureTitle(f).toLowerCase()} by ${f.x}`, note: partsNote(c, p) + " · each square is 1% (largest remainders decide the rounding)", legend: parts.map((x, i) => [`${x.label} (${cells[i]})`, colors[i]]), sql: categorySql(), summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean), table: partsTable(f, parts, p.total) };
}
function drawWordCloud(cols, keep) {
  const { f, c, p } = categoryTotals(cols, keep, Math.max(5, Math.min(120, Number(state.fields.top) || 60))), parts = p.parts.filter(x => !x.other), first = parts[0].value, hue = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart((area, ctx) => {
    const shrink = Math.max(0.55, Math.min(1, area.width / 640)), font = x => chartPx(12 + 34 * Math.sqrt(x.value / first)) * shrink;
    const sizes = parts.map(x => { ctx.font = `600 ${font(x)}px ${token("--body")}`; return { w: ctx.measureText(x.label).width + 4, h: font(x) * 1.15 }; });
    const spots = placeWords(sizes, area.width, area.height);
    return parts.flatMap((x, i) => { const s = spots[i]; if (!s) return [];
      return [{ tip: [x.label, `${measureTitle(f)}: ${fmt(x.value)}`], hit: (px, py) => inRect(px, py, { x: area.left + s.x, y: area.top + s.y, w: s.w, h: s.h }),
        draw(cx2, hovered) { cx2.font = `600 ${font(x)}px ${token("--body")}`; cx2.textAlign = "left"; cx2.textBaseline = "top"; cx2.fillStyle = hovered ? token("--ink") : alpha(hue, 0.5 + 0.5 * Math.sqrt(x.value / first)); cx2.fillText(x.label, area.left + s.x + 2, area.top + s.y); } }]; });
  });
  return { title: `${measureTitle(f)} by ${f.x}`, note: `${partsNote(c, p).replace(/ · shares need.*$/, "")} · size is the value; words that do not fit are left out`, legend: null, sql: categorySql(), summaryColumns: [f.x, f.agg === "count" ? null : f.y].filter(Boolean), table: partsTable(f, parts, p.total) };
}

// ---- Marimekko: column widths are the category totals, the segments in each are shares
function drawMarimekko(cols, keep) {
  const f = state.fields, c = categoryCells(cols, keep, { maxCats: Math.max(2, Math.min(20, Number(f.top) || 12)) }), { cats, groups, g, rows, values } = c;
  if (!g) throw new ChartMessage("Pick the column that makes the segments under “Segments”.");
  const order = categoryOrder(cats, cats.keys.map((_, i) => values.reduce((s, v) => s + (finite(v[i]) ? v[i] : 0), 0)), "value");
  const totals = order.map(i => values.reduce((s, v) => s + (finite(v[i]) ? v[i] : 0), 0)).filter(t => t > 0), grand = totals.reduce((s, t) => s + t, 0), color = k => seriesColor(k, groups.shown.length);
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart(area => {
    const left = area.left + 34, bottom = area.bottom - 22, W = area.width - 34, H = bottom - area.top, items = [], longest = Math.max(...cats.keys.map(k => String(cats.label(k)).length)); let x = left, lastLabel = -Infinity;
    order.forEach((i, n) => {
      if (!totals[n]) return;
      const w = W * totals[n] / grand; let y = bottom;
      groups.shown.forEach((gk, k) => { const v = values[k][i]; if (!finite(v) || v <= 0) return; const h = H * v / totals[n]; y -= h;
        items.push(rectShape({ x, y, w, h }, color(k), h > 28 ? [`${Math.round(100 * v / totals[n])}%`] : null, [`${cats.label(cats.keys[i])} · ${gk}`, `${measureTitle(f)}: ${fmt(v)}`, `${(100 * v / totals[n]).toFixed(1)}% of ${cats.label(cats.keys[i])}`, `${(100 * v / grand).toFixed(1)}% of the total`])); });
      const centre = x + w / 2, labelled = centre - lastLabel >= chartPx(Math.max(30, 7 * longest));   // the label is drawn after x moves on; every few columns when they are thin
      if (labelled) lastLabel = centre;
      items.push({ tip: null, hit: () => false, draw(ctx) { ctx.fillStyle = token("--ink-2"); ctx.font = `${chartPx(11)}px ${token("--body")}`; ctx.textAlign = "center"; ctx.textBaseline = "top"; if (labelled) ctx.fillText(cats.label(cats.keys[i]), centre, bottom + 5, chartPx(60)); } });
      x += w;
    });
    items.push({ tip: null, hit: () => false, draw(ctx) { ctx.fillStyle = token("--muted"); ctx.font = `${chartPx(10.5)}px ${token("--mono")}`; ctx.textAlign = "right"; ctx.textBaseline = "middle"; for (const t of [0, 50, 100]) ctx.fillText(`${t}%`, left - 5, bottom - H * t / 100); } });
    return items;
  });
  return { title: `${measureTitle(f)} by ${f.x} and ${splitLabel()}`, note: `${noteRows(rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""}${splitNote(groups)} · width is the column's share of the total, height the segment's share of the column`,
    legend: groups.shown.map((gk, k) => [String(gk), color(k)]), sql: categorySql({ withSplit: true }), summaryColumns: [f.x, f.agg === "count" ? null : f.y, ...f.group].filter(Boolean), table: categoryTable(c, order) };
}

// ---- bullet: a bar for the measure, a tick for a target, on a pale track to the biggest value
function drawBullet(cols, keep) {
  const f = state.fields, y2 = f.y2 || (f.agg === "count" ? null : f.y), wantY2 = f.agg2 !== "count" && !!y2, agg2 = wantY2 ? f.agg2 : "count";
  const bars = categoryCells(cols, keep, { splitOn: false }), target = categoryCells(cols, keep, { splitOn: false, y: y2, aggKey: agg2 }), { cats } = bars;
  const order = categoryOrder(cats, bars.values[0], f.sort), name2 = wantY2 ? `${AGGREGATIONS[agg2].label} of ${y2}` : "Rows", color = seriesColor(0, 1);
  const scale = Math.max(...order.flatMap(i => [bars.values[0][i], target.values[0][i]]).filter(finite)) * 1.05 || 1;
  showSurface("chart"); destroyChart();
  const tall = order.length * chartPx(22) + 20;
  if (tall > (surface.box.clientHeight || chartFit())) { surface.canvas.parentElement.style.height = `${tall}px`; tallRows = order.length; }
  surface.chart = shapeChart(area => {
    const left = area.left + chartPx(110), W = area.width - chartPx(110) - 8, rowH = Math.min(chartPx(44), area.height / order.length);   // the box is made tall enough below
    return order.map((i, n) => { const y = area.top + n * rowH, v = bars.values[0][i], t = target.values[0][i], sx = val => left + W * Math.max(0, val) / scale;
      return { tip: [cats.label(cats.keys[i]), `${measureTitle(f)}: ${fmt(v)}`, `${name2}: ${fmt(t)}`], hit: (px, py) => py >= y && py < y + rowH && px >= left,
        draw(ctx, hovered) { ctx.fillStyle = token("--ink-2"); ctx.font = `${chartPx(11.5)}px ${token("--body")}`; ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(cats.label(cats.keys[i]), left - 8, y + rowH / 2, chartPx(104));
          ctx.fillStyle = token("--grid"); ctx.fillRect(left, y + rowH * 0.2, W, rowH * 0.6); if (finite(v)) { ctx.fillStyle = hovered ? token("--ink") : color; ctx.fillRect(left, y + rowH * 0.38, sx(v) - left, rowH * 0.24); }
          if (finite(t)) { ctx.fillStyle = token("--ink"); ctx.fillRect(sx(t) - 1.5, y + rowH * 0.22, 3, rowH * 0.56); } } }; });
  });
  return { title: `${measureTitle(f)} against ${name2.toLowerCase()}, by ${f.x}`, note: `${noteRows(bars.rows.length)}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""} · bar is ${measureTitle(f).toLowerCase()}, the black tick is ${name2.toLowerCase()}, one shared scale`,
    legend: [[measureTitle(f), color], [name2, token("--ink")]], sql: `SELECT ${q(f.x)}, ${AGGREGATIONS[f.agg].sql(f.agg === "count" ? "" : q(f.y))} AS bar_value, ${AGGREGATIONS[agg2].sql(wantY2 ? q(y2) : "")} AS target_value, ${f.agg === "count" ? "count(*)" : `count(${q(f.y)})`} AS n\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`])}\nGROUP BY ALL\nORDER BY ALL;`,
    summaryColumns: [f.x, f.agg === "count" ? null : f.y, wantY2 ? y2 : null].filter(Boolean), table: () => ({ head: [f.x, "bar_value", "target_value", "n"], rows: order.map(i => [cats.label(cats.keys[i]), bars.values[0][i], target.values[0][i], bars.counts[0][i]]) }) };
}

// ---- population pyramid and dumbbell: two or more values of one column, side by side
function sideCells(cols, keep, need) {
  const c = categoryCells(cols, keep, {});
  if (!c.g) throw new ChartMessage("Pick the column whose values become the sides under “Sides”.");
  if (c.groups.shown.length < need) throw new ChartMessage(`${splitLabel()} has only one value in these rows.`);
  return c;
}
function drawPyramid(cols, keep) {
  const f = state.fields, c = sideCells(cols, keep, 2), { cats, groups, values } = c, [left, right] = groups.shown.slice(0, 2);
  const order = categoryOrder(cats, cats.keys.map((_, i) => (values[0][i] ?? 0) + (values[1][i] ?? 0)), f.sort), color = k => seriesColor(k, 2);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: measureTitle(f), indexAxis: "y" });
  opts.scales.x.stacked = opts.scales.y.stacked = true; opts.scales.x.ticks.callback = v => fmt(Math.abs(v)); opts.interaction = { mode: "index", intersect: false, axis: "y" };
  opts.plugins.tooltip.callbacks = { label: t => `${t.dataset.label}: ${fmt(Math.abs(t.raw))}` };
  growForRows(opts, order.length, 18);
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets: [
    { label: String(left), data: order.map(i => (finite(values[0][i]) ? -values[0][i] : null)), backgroundColor: color(0), borderSkipped: false, categoryPercentage: 0.9, barPercentage: 0.95 },
    { label: String(right), data: order.map(i => values[1][i]), backgroundColor: color(1), borderSkipped: false, categoryPercentage: 0.9, barPercentage: 0.95 }] }, options: opts });
  return { title: `${measureTitle(f)} by ${f.x}: ${left} against ${right}`, note: `${noteRows(c.rows.length)}${splitNote(groups)}${groups.shown.length > 2 ? ` · only the first two of ${groups.shown.length} values are drawn` : ""}`, legend: [[String(left), color(0)], [String(right), color(1)]],
    sql: categorySql({ withSplit: true }), summaryColumns: [f.x, f.agg === "count" ? null : f.y, ...f.group].filter(Boolean), table: categoryTable(c, order) };
}
function drawDumbbell(cols, keep) {
  const f = state.fields, c = sideCells(cols, keep, 2), { cats, groups, values } = c, color = k => seriesColor(k, groups.shown.length);
  const spread = i => { const v = values.map(s => s[i]).filter(finite); return v.length ? Math.max(...v) - Math.min(...v) : -1; };
  const order = categoryOrder(cats, cats.keys.map((_, i) => spread(i)), f.sort);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: measureTitle(f), indexAxis: "y" });
  opts.interaction = { mode: "index", intersect: false, axis: "y" }; opts.plugins.tooltip.callbacks = { label: t => (t.dataset.isLink ? null : `${t.dataset.label}: ${fmt(t.raw)}`) };
  opts.plugins.tooltip.filter = t => !t.dataset.isLink;
  growForRows(opts, order.length, 18);
  const lows = order.map(i => { const v = values.map(s => s[i]).filter(finite); return v.length ? [Math.min(...v), Math.max(...v)] : null; });
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: order.map(i => cats.label(cats.keys[i])), datasets: [
    { type: "bar", label: "range", isLink: true, data: lows, backgroundColor: token("--grid"), barThickness: 3, borderSkipped: false },
    ...groups.shown.map((gk, k) => ({ type: "line", label: String(gk), data: order.map(i => values[k][i]), showLine: false, indexAxis: "y", borderColor: color(k), backgroundColor: color(k), pointRadius: chartPx(6), pointHoverRadius: chartPx(8) }))] }, options: opts });
  return { title: `${measureTitle(f)} by ${f.x}, a dot for each ${splitLabel()}`, note: `${noteRows(c.rows.length)}${splitNote(groups)} · ordered by the distance between the dots`, legend: groups.shown.map((gk, k) => [String(gk), color(k)]),
    sql: categorySql({ withSplit: true }), summaryColumns: [f.x, f.agg === "count" ? null : f.y, ...f.group].filter(Boolean), table: categoryTable(c, order) };
}

// ---- strip plot: every value as a point, spread sideways so they do not overlap
function drawStrip(cols, keep) {
  const f = state.fields, xs = cols[f.x], ys = cols[f.y], rows = keep.filter(i => xs[i] !== null && finite(ys[i]));
  if (!rows.length) throw new ChartMessage(`No rows have both a ${f.x} and a ${f.y}.`);
  const cats = categoryLabels(xs, rows, columnInfo(f.x).role, 20);
  cats.keys.sort(compareKeys);
  const at = new Map(cats.keys.map((k, i) => [k, i])), CAP = 4000, stride = Math.max(1, Math.ceil(rows.length / CAP));
  const shown = rows.filter((i, n) => n % stride === 0 && at.has(xs[i])), spreadOf = n => ((n * 2654435761) % 1000) / 1000 - 0.5;
  const points = shown.map((i, n) => ({ x: at.get(xs[i]) + 0.7 * spreadOf(i + n), y: ys[i] })), color = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: f.y, xType: "linear" });
  Object.assign(opts.scales.x, { min: -0.6, max: cats.keys.length - 0.4 }); opts.scales.x.afterBuildTicks = axis => { const every = Math.max(1, Math.ceil(cats.keys.length / Math.max(2, Math.floor(axis.width / chartPx(72))))); axis.ticks = cats.keys.flatMap((_, i) => (i % every ? [] : [{ value: i }])); }; opts.scales.x.ticks.callback = v => cats.label(cats.keys[v]);
  opts.interaction = { mode: "nearest", intersect: true }; opts.plugins.tooltip.callbacks = { title: () => "", label: t => `${cats.label(cats.keys[Math.round(t.parsed.x)])}: ${fmt(t.parsed.y)}` };
  surface.chart = new Chart(surface.canvas, { type: "scatter", data: { datasets: [{ data: points, backgroundColor: alpha(color, 0.35), borderColor: "transparent", pointRadius: chartPx(2.5), pointHoverRadius: chartPx(5) }] }, options: opts });
  return { title: `${f.y} by ${f.x}, every value`, note: `${noteRows(rows.length)}${stride > 1 ? ` · every ${stride}th row drawn (${counted(shown.length, "point")})` : ""}${cats.total > cats.keys.length ? ` · the ${cats.keys.length} most common of ${cats.total.toLocaleString()} values` : ""} · sideways spread is only to separate points`,
    legend: null, sql: `SELECT ${q(f.x)}, ${q(f.y)}\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`, `${q(f.y)} IS NOT NULL`])};`, summaryColumns: [f.x, f.y], table: () => ({ head: [f.x, f.y], rows: shown.map(i => [cats.label(xs[i]), ys[i]]) }) };
}

// ---- control chart (statistical process control) and the high-low / candlestick charts over steps of time
function steps(cols, keep, { wantOrder = false, measured = true } = {}) {
  const f = state.fields, info = columnInfo(f.x), xs = cols[f.x], ys = f.y && (!measured || f.agg !== "count") ? cols[f.y] : null, rows = keep.filter(i => finite(xs[i]));
  if (!rows.length) throw new ChartMessage(`No values of ${f.x} pass the filters.`);
  const { key, keyLabel, sqlKey } = timeKey(rows, xs, info, f.x, f.bucket), cells = new Map();
  for (const i of (wantOrder ? [...rows].sort((a, b) => xs[a] - xs[b] || ys[a] - ys[b]) : rows)) { const k = key(xs[i]); let v = cells.get(k); if (!v) cells.set(k, v = []); v.push(ys ? ys[i] : 1); }
  return { f, rows, cells, keys: [...cells.keys()].sort((a, b) => a - b), keyLabel, sqlKey, ys };
}
function drawSpc(cols, keep) {
  const { f, rows, cells, keys, keyLabel, sqlKey, ys } = steps(cols, keep), agg = AGGREGATIONS[f.agg], values = keys.map(k => agg.fn(cells.get(k)));
  if (keys.length < 8) throw new ChartMessage(`Only ${counted(keys.length, "step")}: a control chart needs at least 8. Pick a finer step.`);
  const lim = controlLimits(values), out = values.map(v => finite(v) && (v > lim.upper || v < lim.lower)), color = seriesColor(0, 1), alarm = `rgb(${token("--neg-rgb")})`;
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: measureTitle(f), xType: "linear" }); opts.scales.x.ticks.callback = v => keyLabel(v);
  opts.interaction = { mode: "index", intersect: false, axis: "x" }; opts.plugins.tooltip.filter = t => t.datasetIndex === 0; opts.plugins.tooltip.callbacks = { title: items => (items.length ? keyLabel(items[0].parsed.x) : ""), label: t => `${measureTitle(f)}: ${fmt(t.parsed.y)}${out[t.dataIndex] ? " · outside the limits" : ""}` };
  const flat = (v, dash) => ({ data: keys.map(x => ({ x, y: v })), borderColor: token("--muted"), borderDash: dash, borderWidth: 1.5, pointRadius: 0, pointHoverRadius: 0, fill: false });
  surface.chart = new Chart(surface.canvas, { type: "line", data: { datasets: [
    { label: measureTitle(f), data: keys.map((x, i) => ({ x, y: values[i] })), borderColor: color, backgroundColor: color, borderWidth: 2, tension: 0, pointRadius: out.map(o => (o ? chartPx(5) : chartPx(2.5))), pointBackgroundColor: out.map(o => (o ? alarm : color)), pointBorderColor: out.map(o => (o ? alarm : color)) },
    { label: "Centre", ...flat(lim.centre, []) }, { label: "Upper limit", ...flat(lim.upper, [6, 4]) }, { label: "Lower limit", ...flat(lim.lower, [6, 4]) }] }, options: opts });
  const base = measureStatement({ keys: `${sqlKey} AS x`, from: fromSql(), where: sqlWhere([`${q(f.x)} IS NOT NULL`]), y: ys ? f.y : null, aggKey: f.agg, ciKind: null, weight: null, ranks: [], order: "ALL" });
  const sql = `WITH plotted AS (\n${base.replace(/;\s*$/, "")}\n), ranges AS (\n  SELECT *, abs(value - lag(value) OVER (ORDER BY x)) AS moving_range FROM plotted\n)\nSELECT x, value, n,\n  avg(value) OVER () AS centre,\n  avg(value) OVER () + 3 * avg(moving_range) OVER () / 1.128 AS upper_limit,\n  avg(value) OVER () - 3 * avg(moving_range) OVER () / 1.128 AS lower_limit\nFROM ranges\nORDER BY x;`;
  return { title: `Control chart of ${measureTitle(f).toLowerCase()} by ${f.x}`, note: `${noteRows(rows.length)} · ${counted(keys.length, "step")} · centre ${fmt(lim.centre)}, limits ${fmt(lim.lower)} to ${fmt(lim.upper)} (3 sigma from the average moving range) · ${out.filter(Boolean).length} step${out.filter(Boolean).length === 1 ? "" : "s"} outside`,
    legend: [[measureTitle(f), color], ["Outside the limits", alarm]], sql, summaryColumns: [f.x, ys ? f.y : null].filter(Boolean),
    table: () => ({ head: ["x", "value", "centre", "upper_limit", "lower_limit", "outside"], rows: keys.map((k, i) => [keyLabel(k), values[i], lim.centre, lim.upper, lim.lower, out[i] ? "yes" : ""]) }) };
}
function drawHighLow(cols, keep) {
  const candle = CHARTS[state.chart].fixed.candle, { f, rows, cells, keys: allKeys, keyLabel, sqlKey } = steps(cols, keep, { wantOrder: candle, measured: false });
  const keys = allKeys.filter(k => cells.get(k).some(finite));
  const stats = keys.map(k => { const v = cells.get(k).filter(finite); return { lo: v.reduce((a, b) => Math.min(a, b), Infinity), hi: v.reduce((a, b) => Math.max(a, b), -Infinity), first: v[0], last: v.at(-1), mean: mean(v), n: v.length }; });
  const pos = `rgb(${token("--pos-rgb")})`, neg = `rgb(${token("--neg-rgb")})`, color = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: f.y, xType: "category" }); opts.scales.x.type = "category"; opts.interaction = { mode: "index", intersect: false, axis: "x" };
  opts.plugins.tooltip.callbacks = { label: t => { const s = stats[t.dataIndex]; return t.datasetIndex === 0 ? [`High ${fmt(s.hi)}, low ${fmt(s.lo)}`, ...(candle ? [`Open ${fmt(s.first)}, close ${fmt(s.last)}`] : [`Mean ${fmt(s.mean)}`]), `n = ${s.n.toLocaleString()}`] : null; } };
  opts.plugins.tooltip.filter = t => t.datasetIndex === 0;
  const body = candle ? { type: "bar", data: stats.map(s => [s.first, s.last]), backgroundColor: stats.map(s => (s.last >= s.first ? pos : neg)), barPercentage: 0.7, categoryPercentage: 0.9, borderSkipped: false } : { type: "line", data: stats.map(s => s.mean), showLine: false, borderColor: color, backgroundColor: color, pointRadius: chartPx(3.5) };
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: keys.map(keyLabel), datasets: [{ type: "bar", label: "range", data: stats.map(s => [s.lo, s.hi]), backgroundColor: candle ? token("--ink-2") : alpha(color, 0.35), barThickness: candle ? 2 : chartPx(10), borderSkipped: false, order: 2 }, { label: candle ? "open to close" : "mean", order: 1, ...body }] }, options: opts });
  const sql = `SELECT ${sqlKey} AS x, min(${q(f.y)}) AS low, max(${q(f.y)}) AS high, ${candle ? `arg_min(${q(f.y)}, {'x': ${q(f.x)}, 'y': ${q(f.y)}}) AS open, arg_max(${q(f.y)}, {'x': ${q(f.x)}, 'y': ${q(f.y)}}) AS close` : `avg(${q(f.y)}) AS mean`}, count(${q(f.y)}) AS n\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`, `${q(f.y)} IS NOT NULL`])}\nGROUP BY ALL\nORDER BY ALL;`;
  return { title: `${candle ? "Candlestick" : "High and low"} of ${f.y} by ${f.x}`, note: `${noteRows(rows.length)} · ${counted(keys.length, "step")}${candle ? " · open and close are the first and last values in each step by " + f.x + " (ties: the lowest value opens, the highest closes); closes up are the positive colour, closes down the negative one" : " · the bar runs from the lowest to the highest value, the dot is the mean"}`,
    legend: null, sql, summaryColumns: [f.x, f.y], table: () => ({ head: ["x", "low", "high", candle ? "open" : "mean", ...(candle ? ["close"] : []), "n"], rows: keys.map((k, i) => [keyLabel(k), stats[i].lo, stats[i].hi, candle ? stats[i].first : stats[i].mean, ...(candle ? [stats[i].last] : []), stats[i].n]) }) };
}

// ---- Gantt: one bar for each item, from its first start to its last end
function drawGantt(cols, keep) {
  const f = state.fields, xs = cols[f.x], starts = cols[f.start], ends = cols[f.end], rows = keep.filter(i => xs[i] !== null && finite(starts[i]) && finite(ends[i]));
  if (!rows.length) throw new ChartMessage(`No rows have a ${f.x}, a ${f.start} and a ${f.end}.`);
  const spans = new Map();
  for (const i of rows) { const s = spans.get(xs[i]); if (s) { s.start = Math.min(s.start, starts[i]); s.end = Math.max(s.end, ends[i]); s.n++; } else spans.set(xs[i], { key: xs[i], start: starts[i], end: ends[i], n: 1 }); }
  const limit = Math.max(2, Math.min(40, Number(f.top) || 25)), all = [...spans.values()].sort((a, b) => a.start - b.start || compareKeys(a.key, b.key)), list = all.slice(0, limit), color = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  const opts = baseOptions({ xTitle: f.x, yTitle: "Date", indexAxis: "y" }), span = Math.max(...list.map(s => s.end)) - Math.min(...list.map(s => s.start)) || 86400000;
  Object.assign(opts.scales.x, { min: Math.min(...list.map(s => s.start)) - span * 0.02, max: Math.max(...list.map(s => s.end)) + span * 0.02 }); opts.scales.x.ticks.callback = v => fmtDate(v); opts.scales.x.ticks.maxTicksLimit = surface.box.clientWidth < 520 ? 4 : 8; opts.interaction = { mode: "nearest", intersect: true, axis: "y" };
  opts.plugins.tooltip.callbacks = { label: t => { const s = list[t.dataIndex]; return [`${fmtDate(s.start)} to ${fmtDate(s.end)}`, `${Math.round((s.end - s.start) / 86400000).toLocaleString()} days, ${counted(s.n, "row")}`]; } };
  growForRows(opts, list.length, 20);
  surface.chart = new Chart(surface.canvas, { type: "bar", data: { labels: list.map(s => nameOf(f.x, s.key)), datasets: [{ data: list.map(s => [s.start, Math.max(s.end, s.start + 86400000)]), backgroundColor: alpha(color, 0.85), borderRadius: 3, borderSkipped: false, barPercentage: 0.7, categoryPercentage: 0.95 }] }, options: opts });
  return { title: `${f.x}: from ${f.start} to ${f.end}`, note: `${noteRows(rows.length)} · ${counted(all.length, "item")}${all.length > list.length ? `, the ${list.length} that start first` : ""} · each bar runs from the earliest start to the latest end`, legend: null,
    sql: `SELECT ${q(f.x)}, min(${q(f.start)}) AS start, max(${q(f.end)}) AS "end", count(*) AS n\n${fromSql()}${sqlWhere([...new Set([f.x, f.start, f.end])].map(n => `${q(n)} IS NOT NULL`))}\nGROUP BY ALL\nORDER BY start, 1\nLIMIT ${limit};`,
    summaryColumns: [f.x, f.start, f.end], table: () => ({ head: [f.x, "start", "end", "n"], rows: list.map(s => [nameOf(f.x, s.key), fmtDate(s.start), fmtDate(s.end), s.n]) }) };
}

// ---- calendar heatmap: a square for each day, a row of weeks for each year
function drawCalendar(cols, keep) {
  const f = state.fields, agg = AGGREGATIONS[f.agg], xs = cols[f.x], ys = f.agg === "count" ? null : cols[f.y], rows = keep.filter(i => finite(xs[i]));
  if (!rows.length) throw new ChartMessage(`No dates in ${f.x} pass the filters.`);
  const days = new Map();
  for (const i of rows) { const d = Math.floor(xs[i] / 86400000) * 86400000; let v = days.get(d); if (!v) days.set(d, v = []); v.push(ys ? ys[i] : 1); }
  const values = new Map([...days].map(([d, v]) => [d, { value: agg.fn(v), n: ys ? countFinite(v) : v.length }])), years = [...new Set([...days.keys()].map(d => new Date(d).getUTCFullYear()))].sort((a, b) => b - a).slice(0, Math.max(1, Math.min(6, Math.floor(((surface.box.clientHeight || chartFit()) - 30) / (6 * 9))))).sort((a, b) => a - b);
  const finiteValues = [...values.values()].map(v => v.value).filter(finite), top = Math.max(...finiteValues), bottom = Math.min(0, ...finiteValues), hue = seriesColor(0, 1);
  showSurface("chart"); destroyChart();
  surface.chart = shapeChart(area => {
    const cell = Math.max(3, Math.min(chartPx(18), (area.width - 40) / 54, (area.height - 30) / (years.length * 9))), rowH = cell * 9, items = [];
    years.forEach((year, row) => {
      const y0 = area.top + row * rowH + 14, jan1 = Date.UTC(year, 0, 1), shift = new Date(jan1).getUTCDay();
      items.push({ tip: null, hit: () => false, draw(ctx) { ctx.fillStyle = token("--ink"); ctx.font = `600 ${chartPx(12)}px ${token("--body")}`; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(String(year), area.left, y0 - 14);
        ctx.fillStyle = token("--muted"); ctx.font = `${chartPx(9.5)}px ${token("--body")}`; ctx.textBaseline = "middle"; ctx.textAlign = "right"; ["Mon", "Wed", "Fri"].forEach((d, i) => ctx.fillText(d, area.left + 28, y0 + (1 + 2 * i + 0.5) * cell)); } });
      for (let d = 0; d < 366; d++) {
        const t = jan1 + d * 86400000; if (new Date(t).getUTCFullYear() !== year) break;
        const col = Math.floor((d + shift) / 7), dow = (d + shift) % 7, r = { x: area.left + 34 + col * cell, y: y0 + dow * cell, w: cell - 2, h: cell - 2 }, v = values.get(t);
        items.push({ tip: [fmtDate(t), v ? `${measureTitle(f)}: ${fmt(v.value)}` : "no rows", ...(v ? [`n = ${v.n.toLocaleString()}`] : [])], hit: (x, y) => inRect(x, y, r),
          draw(ctx, hovered) { ctx.fillStyle = v && finite(v.value) ? alpha(hue, 0.15 + 0.85 * (top > bottom ? (v.value - bottom) / (top - bottom) : 1)) : token("--wash"); ctx.fillRect(r.x, r.y, r.w, r.h); if (hovered) { ctx.lineWidth = 2; ctx.strokeStyle = token("--ink"); ctx.strokeRect(r.x, r.y, r.w, r.h); } } });
      }
    });
    return items;
  });
  const cellSize = Math.max(3, Math.min(chartPx(18), (surface.box.clientWidth - 52) / 54, (surface.box.clientHeight - 30) / (years.length * 9))), chartHeight = years.length * cellSize * 9 + 30;
  if (chartHeight > surface.box.clientHeight) surface.canvas.parentElement.style.height = `${chartHeight}px`;
  return { title: `${measureTitle(f)} by day of ${f.x}`, note: `${noteRows(rows.length)} · ${counted(days.size, "day")} with rows${years.length < new Set([...days.keys()].map(d => new Date(d).getUTCFullYear())).size ? ` · the latest ${years.length} year${years.length === 1 ? "" : "s"} that fit; widen the chart or filter the dates to see more` : ""} · darker is a larger value`, legend: null,
    sql: `SELECT CAST(${q(f.x)} AS DATE) AS day, ${agg.sql(ys ? q(f.y) : "")} AS value, ${ys ? `count(${q(f.y)})` : "count(*)"} AS n\n${fromSql()}${sqlWhere([`${q(f.x)} IS NOT NULL`])}\nGROUP BY ALL\nORDER BY ALL;`, summaryColumns: [f.x, ys ? f.y : null].filter(Boolean),
    table: () => ({ head: ["day", "value", "n"], rows: [...values].sort((a, b) => a[0] - b[0]).map(([d, v]) => [fmtDate(d), v.value, v.n]) }) };
}

Object.assign(DRAW, { treemap: drawTreemap, sunburst: drawSunburst, sankey: drawSankey, packed: drawPacked, waffle: drawWaffle, wordcloud: drawWordCloud, marimekko: drawMarimekko, bullet: drawBullet,
  pyramid: drawPyramid, dumbbell: drawDumbbell, strip: drawStrip, spc: drawSpc, highlow: drawHighLow, candlestick: drawHighLow, gantt: drawGantt, calendar: drawCalendar });

/** DRAW with the viewer's options: the game-number X first, the finishing layer after. */
function drawWithOptions(cols, keep) {
  const o = state.opts, saved = state.fields;
  let drawCols = cols, asked = "";
  gameNumberActive = null;
  try {
    if (state.chart === "line" && o.gameNumber) {
      const spec = gameNumberSpec(), numbers = spec && gameNumbers(cols, spec, meta().rows);
      if (numbers) { gameNumberActive = spec; drawCols = { ...cols, game_number: numbers }; state.fields = { ...saved, x: "game_number" }; }
      else asked = " · game number needs one row per team and game: not applied";
    }
    tallRows = 0;
    const out = DRAW[state.chart === "scatter" && o.style === "hex" ? "hex" : state.chart](drawCols, keep);
    if (tallRows) out.note = `${out.note || ""} · ${counted(tallRows, "row")}: scroll inside the chart to see them all`;
    if (!MORE_CHARTS[state.chart]) decorate(out);   // log scales, reference lines and brushing read Cartesian axes
    if (asked) out.note = (out.note || "") + asked;
    out.cols = drawCols;
    return out;
  } finally { state.fields = saved; gameNumberActive = null; }
}

