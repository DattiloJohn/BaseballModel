/* The buttons under a chart (copy the numbers, download the picture), and dragging across a chart to filter it. */
// -------- chart tools: copy the numbers, download the picture, brush a range
let lastOut = null;   // what the chart on show returned, for the buttons under it
/** A value as CSV text. A spreadsheet runs text that starts like a formula, so that gets an apostrophe; numbers are
 *  written with the 15 digits a double holds reliably, which drops noise such as 94.37500000000001. */
function csvValue(v) {
  if (Number.isNaN(v)) return "";
  if (typeof v === "number") return String(Number.isInteger(v) ? v : Number(v.toPrecision(15)));
  const text = String(v);
  return /^[=+\-@\t\r]/.test(text) && Number.isNaN(Number(text)) ? `'${text}` : text;
}
function csvText(t) {
  const cell = v => { const s = v === null || v === undefined ? "" : csvValue(v); return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  return [t.head, ...t.rows].map(r => r.map(cell).join(",")).join("\n") + "\n";
}
function markdownText(t) {
  const cell = v => (v === null || v === undefined ? "" : String(v)).replace(/\|/g, "\\|").replace(/\n/g, " ");
  return `| ${t.head.map(cell).join(" | ")} |\n| ${t.head.map(() => "---").join(" | ")} |\n${t.rows.map(r => `| ${r.map(cell).join(" | ")} |`).join("\n")}\n`;
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch (e) {
    const box = document.createElement("textarea");
    box.value = text; box.style.position = "fixed"; box.style.opacity = "0";
    document.body.append(box); box.select();
    const ok = document.execCommand("copy");
    box.remove();
    return ok;
  }
}
const toolsNote = text => { $("tools-note").textContent = text; };
async function copyNumbers(format) {
  if (!lastOut?.table) { toolsNote("This chart has no numbers to copy."); return; }
  const t = lastOut.table();
  const ok = await copyText(format === "csv" ? csvText(t) : markdownText(t));
  toolsNote(ok ? `Copied ${t.rows.length.toLocaleString()} row${t.rows.length === 1 ? "" : "s"} as ${format === "csv" ? "CSV" : "Markdown"}.` : "The browser did not allow copying.");
}
$("copy-csv").addEventListener("click", () => copyNumbers("csv"));
$("copy-md").addEventListener("click", () => copyNumbers("markdown"));

function fileStem() { return `${state.table.replace(/\W+/g, "_")}-${state.chart}`; }
/** Words of ``text`` laid out in lines no wider than ``width`` for the context's current font. */
function wrapLines(ctx, text, width) {
  const lines = [];
  let line = "";
  for (const word of String(text).split(/\s+/)) {
    const next = line ? `${line} ${word}` : word;
    if (line && ctx.measureText(next).width > width) { lines.push(line); line = word; } else line = next;
  }
  if (line) lines.push(line);
  return lines;
}
/** The chart's picture with its title, note and legend, on the page's background: a canvas ready to save. */
function pictureCanvas(source, width, height) {
  const scale = width / Math.max(1, source.clientWidth || width) || 1;
  const px = n => n * scale, pad = px(12);
  const measure = document.createElement("canvas").getContext("2d");
  const noteFont = `${px(12)}px ${token("--body")}`;
  measure.font = noteFont;
  const noteLines = wrapLines(measure, lastOut?.note || "", width - 2 * pad);
  const legend = lastOut?.legend && lastOut.legend.length > 1 ? lastOut.legend : [];
  const head = pad + px(20) + noteLines.length * px(16) + px(6);
  const foot = legend.length ? px(26) : px(6);
  const out = document.createElement("canvas");
  out.width = width; out.height = Math.round(head + height + foot);
  const ctx = out.getContext("2d");
  ctx.fillStyle = token("--surface"); ctx.fillRect(0, 0, out.width, out.height);
  ctx.textBaseline = "top"; ctx.fillStyle = token("--ink"); ctx.font = `600 ${px(15)}px ${token("--body")}`;
  ctx.fillText($("chart-title").textContent, pad, pad);
  ctx.fillStyle = token("--muted"); ctx.font = noteFont;
  noteLines.forEach((l, i) => ctx.fillText(l, pad, pad + px(20) + i * px(16)));
  let x = pad;
  ctx.font = `${px(12)}px ${token("--body")}`;
  legend.forEach(([label, color]) => {
    ctx.fillStyle = color; ctx.fillRect(x, head + height + px(8), px(10), px(10));
    ctx.fillStyle = token("--ink-2"); ctx.fillText(label, x + px(14), head + height + px(6));
    x += px(14) + ctx.measureText(label).width + px(14);
  });
  return { canvas: out, top: head };
}
async function downloadPng() {
  const chart = surface.chart, svg = !surface.heat.hidden && surface.heat.querySelector("svg.plot");
  if (chart && !surface.box.hidden) {
    const { canvas, top } = pictureCanvas(surface.canvas, surface.canvas.width, surface.canvas.height);
    canvas.getContext("2d").drawImage(surface.canvas, 0, top);
    canvas.toBlob(blob => { saveFile(blob, `${fileStem()}.png`); toolsNote("Saved a PNG."); });
  } else if (svg) {
    const box = svg.getBoundingClientRect(), scale = 2;
    const image = new Image();
    image.onload = () => {
      const { canvas, top } = pictureCanvas(svg, Math.round(box.width * scale), Math.round(box.height * scale));
      canvas.getContext("2d").drawImage(image, 0, top, Math.round(box.width * scale), Math.round(box.height * scale));
      canvas.toBlob(blob => { saveFile(blob, `${fileStem()}.png`); toolsNote("Saved a PNG."); });
    };
    image.onerror = () => toolsNote("The browser could not draw this chart to a picture.");
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(standaloneSvg(svg))}`;
  } else toolsNote("This view has no picture to save: use Copy numbers.");
}
/** The chart's own SVG with the page's colors written into it, so it draws the same alone. */
function standaloneSvg(svg) {
  const box = svg.getBoundingClientRect();
  const clone = svg.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.setAttribute("width", Math.round(box.width)); clone.setAttribute("height", Math.round(box.height));
  return new XMLSerializer().serializeToString(clone);
}
function downloadSvg() {
  const svg = !surface.heat.hidden && surface.heat.querySelector("svg.plot");
  if (!svg) { toolsNote("Only the charts drawn as SVG can be saved as SVG."); return; }
  const box = svg.getBoundingClientRect(), w = Math.round(box.width), pad = 12;
  const lines = wrapLines(document.createElement("canvas").getContext("2d"), lastOut?.note || "", w - 2 * pad);
  const head = pad + 20 + lines.length * 16 + 6;
  const text = (t, y, size, fill, weight = 400) => `<text x="${pad}" y="${y}" font-family="${esc(token("--body"))}" font-size="${size}" font-weight="${weight}" fill="${fill}">${esc(t)}</text>`;
  const body = standaloneSvg(svg).replace(/^<svg /, `<svg x="0" y="${head}" `);
  const doc = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${Math.round(head + box.height + 6)}"><title>${esc($("chart-title").textContent)}</title><rect width="100%" height="100%" fill="${token("--surface")}"/>`
    + text($("chart-title").textContent, pad + 14, 15, token("--ink"), 600) + lines.map((l, i) => text(l, pad + 34 + i * 16, 12, token("--muted"))).join("") + body + "</svg>";
  saveFile(new Blob([doc], { type: "image/svg+xml" }), `${fileStem()}.svg`);
  toolsNote("Saved an SVG.");
}
$("dl-png").addEventListener("click", downloadPng);
$("dl-svg").addEventListener("click", downloadSvg);

// -------- brush: drag across a chart to filter to that range; the range becomes an ordinary filter
const sig = v => Number(v.toPrecision(7));
const isoDay = ms => new Date(ms).toISOString().slice(0, 10);
/** The filter ({column, min, max}) for a dragged range ``lo``..``hi`` on one axis of the chart, or null. */
function brushFilter(spec, lo, hi) {
  if (!(finite(lo) && finite(hi))) return null;
  if (lo > hi) [lo, hi] = [hi, lo];
  if (spec.kind === "bins") {
    const last = spec.edges.length - 1, i = Math.max(0, Math.min(last, Math.round(lo))), j = Math.max(0, Math.min(last, Math.round(hi)));
    const top = spec.integral ? spec.edges[j] + (spec.width === 1 ? 0 : spec.width - 1) : spec.edges[j] + spec.width * (1 - 1e-9);
    return { column: spec.column, min: spec.role === "date" ? isoDay(spec.edges[i]) : sig(spec.edges[i]), max: spec.role === "date" ? isoDay(spec.edges[j] + spec.width - 1) : sig(top) };
  }
  if (spec.role === "date") return { column: spec.column, min: isoDay(lo), max: isoDay(hi) };
  if (spec.integral) { const a = Math.ceil(lo), b = Math.floor(hi); return a <= b ? { column: spec.column, min: a, max: b } : { column: spec.column, min: Math.round((lo + hi) / 2), max: Math.round((lo + hi) / 2) }; }
  return { column: spec.column, min: sig(lo), max: sig(hi) };
}
/** Put brushed ranges into ``filters`` (a column's own filter is replaced). */
function applyBrushFilters(filters, found) {
  for (const entry of found) {
    const at = filters.findIndex(f => f.column === entry.column);
    if (at >= 0) filters[at] = { column: entry.column, min: entry.min, max: entry.max };
    else filters.push({ column: entry.column, min: entry.min, max: entry.max });
  }
}
function brushedFilters(chart, drag) {
  const spec = chart.$brushable, found = [];
  const xs = ["x", "y"].filter(a => spec[a]);
  const range = a => a === "x" ? [chart.scales.x.getValueForPixel(Math.min(drag.x0, drag.x1)), chart.scales.x.getValueForPixel(Math.max(drag.x0, drag.x1))]
    : [chart.scales.y.getValueForPixel(Math.max(drag.y0, drag.y1)), chart.scales.y.getValueForPixel(Math.min(drag.y0, drag.y1))];
  for (const a of xs) { const f = brushFilter(spec[a], ...range(a)); if (f) found.push(f); }
  return found;
}
function attachBrush(canvas, getChart, onFilters) {
  let drag = null;
  canvas.addEventListener("pointerdown", e => {
    const c = getChart();
    if (!c || !c.$brushable || e.button !== 0) return;
    const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, a = c.chartArea;
    if (x < a.left || x > a.right || y < a.top || y > a.bottom) return;
    drag = { x0: x, y0: y, x1: x, y1: y, active: false, both: !!c.$brushable.y };
    try { canvas.setPointerCapture(e.pointerId); } catch (error) { /* a synthetic pointer: the drag still works inside the canvas */ }
  });
  canvas.addEventListener("pointermove", e => {
    const c = getChart();
    if (!drag || !c) return;
    const r = canvas.getBoundingClientRect();
    drag.x1 = e.clientX - r.left; drag.y1 = e.clientY - r.top;
    if (Math.abs(drag.x1 - drag.x0) > 5 || (drag.both && Math.abs(drag.y1 - drag.y0) > 5)) drag.active = true;
    c.$brush = drag; c.draw();
  });
  const finish = e => {
    const c = getChart(), d = drag;
    drag = null;
    if (!d || !c) return;
    c.$brush = null;
    if (d.active) { const found = brushedFilters(c, d); if (found.length) { onFilters(found); return; } }
    c.draw();
  };
  canvas.addEventListener("pointerup", finish);
  canvas.addEventListener("pointercancel", finish);
}
attachBrush($("chart"), () => MAIN_SURFACE.chart, found => {
  applyBrushFilters(state.filters, found);
  renderFilters(); render();
});

