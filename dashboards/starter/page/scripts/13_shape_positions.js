/* Works out where each box, circle or band goes in the shape charts (treemap, packed bubbles, Sankey and others).
   It also draws them and shows the value under the mouse. */
// ---------------------------------------------------------------- layouts for the shape charts (pure: tests run them in Node)
// layout:begin
/** Squarified treemap: rectangles for `values` (largest first, all above zero) that fill x, y, w, h. */
function squarify(values, x, y, w, h) {
  const total = values.reduce((s, v) => s + v, 0), out = [];
  let rest = values.map((v, i) => ({ v: v * w * h / total, i }));
  while (rest.length) {
    const side = Math.min(w, h), worst = (row, sum) => {
      const big = Math.max(...row.map(a => a.v)), small = Math.min(...row.map(a => a.v));
      return Math.max(side * side * big / (sum * sum), sum * sum / (side * side * small));
    };
    let row = [rest[0]], sum = rest[0].v;
    while (row.length < rest.length) {
      const next = rest[row.length];
      if (worst([...row, next], sum + next.v) > worst(row, sum)) break;
      row.push(next); sum += next.v;
    }
    const thick = sum / side;
    let at = 0;
    for (const a of row) {
      const length = a.v / thick;
      out[a.i] = w >= h ? { x, y: y + at, w: thick, h: length } : { x: x + at, y, w: length, h: thick };
      at += length;
    }
    if (w >= h) { x += thick; w -= thick; } else { y += thick; h -= thick; }
    rest = rest.slice(row.length);
  }
  return out;
}
/** Circle centres for `radii` (largest first): each circle goes at the first spot along a spiral that touches none before it. */
function packCircles(radii, gap = 2) {
  const placed = [];
  radii.forEach((r, i) => {
    if (!i) { placed.push({ x: 0, y: 0 }); return; }
    for (let t = 0; ; t += 4 / Math.max(4, 1.2 * t)) {
      const x = 1.2 * t * Math.cos(t), y = 1.2 * t * Math.sin(t);
      if (placed.every((p, j) => Math.hypot(p.x - x, p.y - y) >= radii[j] + r + gap)) { placed.push({ x, y }); return; }
    }
  });
  return placed;
}
/** Words (each {w, h}, largest first) placed on a spiral from the middle of a W x H box without overlapping; null for one that does not fit. */
function placeWords(sizes, W, H, gap = 3) {
  const placed = [];
  return sizes.map(s => {
    for (let t = 0; t < 400; t += 0.08) {
      const x = W / 2 + 2.2 * t * Math.cos(t) * 2 - s.w / 2, y = H / 2 + 2.2 * t * Math.sin(t) - s.h / 2;
      if (x < 0 || y < 0 || x + s.w > W || y + s.h > H) continue;
      if (placed.every(p => x + s.w + gap <= p.x || p.x + p.w + gap <= x || y + s.h + gap <= p.y || p.y + p.h + gap <= y)) { const spot = { x, y, w: s.w, h: s.h }; placed.push(spot); return spot; }
    }
    return null;
  });
}
/** 100 cells split in proportion to `values`: whole cells first, then the largest remainders. */
function waffleCells(values, cells = 100) {
  const total = values.reduce((s, v) => s + v, 0), exact = values.map(v => v * cells / total), out = exact.map(Math.floor);
  let left = cells - out.reduce((s, v) => s + v, 0);
  exact.map((e, i) => [e - out[i], i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).forEach(([, i]) => { if (left-- > 0) out[i]++; });
  return out;
}
/** A control chart's centre line and 3-sigma limits, sigma from the average moving range (the individuals-chart rule). */
function controlLimits(values) {
  const v = values.filter(finite), centre = v.reduce((s, x) => s + x, 0) / v.length;
  const ranges = v.slice(1).map((x, i) => Math.abs(x - v[i])), sigma = ranges.length ? ranges.reduce((s, x) => s + x, 0) / ranges.length / 1.128 : 0;
  return { centre, sigma, upper: centre + 3 * sigma, lower: centre - 3 * sigma };
}
/** Nodes and links of a left-to-right flow. `columns` is a list of node values per column, `links` {column, from, to, value}; returns boxes and ribbons. */
function layoutSankey(columns, links, width, height, nodeWidth = 14, gap = 10) {
  const room = height - Math.max(...columns.map(c => c.length - 1)) * gap;
  const scale = room / Math.max(...columns.map(c => c.reduce((s, v) => s + v, 0)));
  const step = columns.length > 1 ? (width - nodeWidth) / (columns.length - 1) : 0;
  const nodes = columns.map((col, c) => { let y = 0; return col.map((value, i) => { const n = { column: c, index: i, value, x: c * step, y, h: value * scale, out: 0, into: 0 }; y += n.h + gap; return n; }); });
  const ribbons = [...links].sort((a, b) => a.column - b.column || a.to - b.to || a.from - b.from).map(l => ({ ...l, h: l.value * scale }));
  const bySource = [...ribbons].sort((a, b) => a.to - b.to);
  for (const l of bySource) { const s = nodes[l.column][l.from]; l.y0 = s.y + s.out; s.out += l.h; }
  for (const l of [...ribbons].sort((a, b) => a.from - b.from)) { const t = nodes[l.column + 1][l.to]; l.y1 = t.y + t.into; t.into += l.h; }
  return { nodes, ribbons: ribbons.map(l => ({ ...l, x0: nodes[l.column][l.from].x + nodeWidth, x1: nodes[l.column + 1][l.to].x })) };
}
// layout:end

// ---------------------------------------------------------------- the shape chart: drawn on the canvas, with hover and the chart's own PNG download
Chart.register({
  id: "shapes",
  afterEvent(c, args) {
    const spec = c.$shapes; if (!spec) return;
    const e = args.event;
    if (e.type !== "mousemove" && e.type !== "mouseout") return;
    spec.mouse = e.type === "mouseout" ? null : { x: e.x, y: e.y };
    const hover = spec.mouse ? spec.items.findLastIndex(s => s.hit(e.x, e.y)) : -1;
    if (hover !== spec.hover || (hover >= 0 && e.type === "mousemove")) { spec.hover = hover; args.changed = true; }
  },
  afterDraw(c) {
    const spec = c.$shapes; if (!spec) return;
    const { ctx, chartArea: area } = c, key = `${Math.round(area.width)}x${Math.round(area.height)}`;
    if (spec.key !== key) { spec.key = key; spec.items = spec.build(area, ctx); spec.hover = -1; }
    ctx.save();
    spec.items.forEach((s, i) => s.draw(ctx, i === spec.hover));
    const tip = spec.hover >= 0 ? spec.items[spec.hover].tip : null;
    if (tip && spec.mouse) {
      ctx.font = `${chartPx(12)}px ${token("--body")}`; ctx.textAlign = "left"; ctx.textBaseline = "top";
      const width = Math.max(...tip.map(t => ctx.measureText(t).width)) + 16, height = tip.length * chartPx(16) + 10;
      const x = Math.min(spec.mouse.x + 14, c.width - width - 4), y = Math.min(spec.mouse.y + 14, c.height - height - 4);
      ctx.fillStyle = token("--surface"); ctx.strokeStyle = token("--rule"); ctx.beginPath(); ctx.roundRect(x, y, width, height, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = token("--ink"); tip.forEach((t, i) => ctx.fillText(t, x + 8, y + 5 + i * chartPx(16)));
    }
    ctx.restore();
  },
});
/** A chart with no axes whose marks `build(area, ctx)` returns as {draw(ctx, hovered), hit(x, y), tip: [lines]}. */
function shapeChart(build) {
  const opts = baseOptions({}); delete opts.interaction;
  for (const s of Object.values(opts.scales)) s.display = false;
  opts.plugins.tooltip.enabled = false; opts.layout = { padding: 6 };
  const chart = new Chart(surface.canvas, { type: "scatter", data: { datasets: [] }, options: opts });
  chart.$shapes = { build, items: [], hover: -1, key: "" };
  chart.update("none");
  return chart;
}
const inRect = (x, y, r) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
/** A filled rectangle that can show a label and be hovered. */
function rectShape(r, fill, label, tip) {
  return { tip, hit: (x, y) => inRect(x, y, r), draw(ctx, hovered) {
    ctx.fillStyle = fill; ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.lineWidth = hovered ? 3 : 2; ctx.strokeStyle = hovered ? token("--ink") : token("--surface"); ctx.strokeRect(r.x, r.y, r.w, r.h);
    if (label && r.w > 46 && r.h > 20) { ctx.fillStyle = textOn(fill, "#ffffff", 4); ctx.font = `600 ${chartPx(11.5)}px ${token("--body")}`; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.save(); ctx.beginPath(); ctx.rect(r.x, r.y, r.w, r.h); ctx.clip(); label.forEach((t, i) => ctx.fillText(t, r.x + 6, r.y + 5 + i * chartPx(14))); ctx.restore(); }
  } };
}

