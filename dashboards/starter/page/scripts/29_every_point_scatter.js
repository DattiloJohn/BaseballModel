/* Draws every single row in a scatter chart, even millions, by sharing the work with a second helper program. */
// ---------------------------------------------------------------- the Explorer scatter with every point
const cvsScratch = (width, height) => typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(width, height)
  : Object.assign(document.createElement("canvas"), { width, height });
/** Every point of a scatter as a faint dot, in the pixel space of the chart's plotting area (`map` is the axes' range). */
function cvsScatter(ctx, width, height, data, map, colors) {
  ctx.clearRect(0, 0, width, height);
  const sx = width / (map.xmax - map.xmin), sy = height / (map.ymax - map.ymin), n = data.n;
  ctx.globalAlpha = Math.min(0.6, Math.max(0.03, 2500 / n));
  const groups = data.g ? colors.length : 1;
  for (let k = 0; k < groups; k++) {
    ctx.fillStyle = colors[k];
    for (let i = 0; i < n; i++) {
      if (data.g && data.g[i] !== k) continue;
      const px = (data.x[i] - map.xmin) * sx, py = height - (data.y[i] - map.ymin) * sy;
      if (px >= 0 && px <= width && py >= 0 && py <= height) ctx.fillRect(px - 1, py - 1, 2, 2);
    }
  }
  ctx.globalAlpha = 1;
}
const CVS_WORKER = String(cvsScatter) + `
  const stash = {};
  onmessage = ({ data }) => {
    const reply = (extra, transfer = []) => postMessage({ id: data.id, ...extra }, transfer);
    try {
      if (data.type === "store") { stash[data.key] = data.arrays; reply({ ok: true }); }
      else if (data.type === "drop") { delete stash[data.key]; reply({ ok: true }); }
      else {
        const { width, height, dpr } = data;
        const canvas = new OffscreenCanvas(Math.max(1, Math.round(width * dpr)), Math.max(1, Math.round(height * dpr)));
        const ctx = canvas.getContext("2d"), started = performance.now();
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        cvsScatter(ctx, width, height, stash[data.key], data.map, data.colors);
        const bitmap = canvas.transferToImageBitmap();
        reply({ bitmap, ms: performance.now() - started }, [bitmap]);
      }
    } catch (error) { reply({ error: error.name + ": " + error.message }); }
  };`;
let cvsWorkerInstance = null, cvsSerial = 0;
const cvsWaiting = new Map(), cvsSent = new Set();
const cvsCanWork = () => typeof Worker !== "undefined" && typeof OffscreenCanvas !== "undefined";
function cvsWorker() {
  if (!cvsWorkerInstance) {
    cvsWorkerInstance = new Worker(URL.createObjectURL(new Blob([CVS_WORKER], { type: "text/javascript" })));
    cvsWorkerInstance.onmessage = ({ data }) => {
      const pending = cvsWaiting.get(data.id);
      cvsWaiting.delete(data.id);
      if (data.error) pending?.reject(new Error(data.error)); else pending?.resolve(data);
    };
    cvsWorkerInstance.onerror = event => { for (const p of cvsWaiting.values()) p.reject(new Error(event.message)); cvsWaiting.clear(); cvsWorkerInstance = null; };
  }
  return cvsWorkerInstance;
}
const cvsAsk = (message, transfer = []) => new Promise((resolve, reject) => {
  const id = ++cvsSerial;
  cvsWaiting.set(id, { resolve, reject });
  cvsWorker().postMessage({ ...message, id }, transfer);
});
/** Hands the worker a set of typed arrays once, as copies (the page keeps its own). */
async function cvsStore(key, arrays) {
  if (cvsSent.has(key)) return;
  const copy = Object.fromEntries(Object.entries(arrays).map(([k, v]) => [k, ArrayBuffer.isView(v) ? v.slice() : v]));
  await cvsAsk({ type: "store", key, arrays: copy }, Object.values(copy).filter(ArrayBuffer.isView).map(v => v.buffer));
  cvsSent.add(key);
}
// ---- the Explorer scatter with every point: Chart.js keeps the axes, tooltips and legend, a worker draws all the rows into the plotting area
let cvsScatterSerial = 0, cvsScatterLast = "";
/** A Chart.js plugin that draws every row. `source` is { x, y, g, n, colors } (typed arrays; g is each row's colour group or null). */
function cvsScatterPlugin(source) {
  const id = `scatter${++cvsScatterSerial}`, state = { bitmap: null, key: "", asked: "", ms: null, drawn: 0 };
  if (cvsScatterLast && cvsSent.has(cvsScatterLast)) { cvsSent.delete(cvsScatterLast); cvsAsk({ type: "drop", key: cvsScatterLast }).catch(() => {}); }   // one chart's rows in the worker at a time
  cvsScatterLast = id;
  const keyOf = chart => {
    const a = chart.chartArea, x = chart.scales.x, y = chart.scales.y;
    return `${Math.round(a.width)}x${Math.round(a.height)}|${x.min}|${x.max}|${y.min}|${y.max}|${chart.currentDevicePixelRatio}|${source.colors.join()}`;
  };
  async function request(chart, key) {
    const area = chart.chartArea, dpr = chart.currentDevicePixelRatio, map = { xmin: chart.scales.x.min, xmax: chart.scales.x.max, ymin: chart.scales.y.min, ymax: chart.scales.y.max };
    const width = area.width, height = area.height, colors = source.colors;
    try {
      let bitmap, ms;
      if (cvsCanWork()) {
        await cvsStore(id, { x: source.x, y: source.y, g: source.g, n: source.n });
        ({ bitmap, ms } = await cvsAsk({ type: "scatter", key: id, width, height, dpr, map, colors }));
      } else {
        const canvas = cvsScratch(Math.max(1, Math.round(width * dpr)), Math.max(1, Math.round(height * dpr))), c = canvas.getContext("2d"), started = performance.now();
        c.setTransform(dpr, 0, 0, dpr, 0, 0);
        cvsScatter(c, width, height, source, map, colors);
        bitmap = canvas; ms = performance.now() - started;
      }
      if (!chart.ctx || state.asked !== key) return;   // the chart was destroyed, or it moved on while the worker drew
      state.bitmap = bitmap; state.key = key; state.ms = ms; state.drawn = source.n;
      chart.canvas.dataset.cvsScatter = JSON.stringify({ n: source.n, ms: Math.round(ms), where: cvsCanWork() ? "worker" : "page", key });
      chart.draw();
    } catch (error) { chart.canvas.dataset.cvsScatter = JSON.stringify({ error: error.message }); }
  }
  return {
    id: "canvasScatter", state, source,
    beforeDatasetsDraw(chart) {
      const key = keyOf(chart), area = chart.chartArea;
      if (state.bitmap && state.key === key) {
        const c = chart.ctx;
        c.save(); c.beginPath(); c.rect(area.left, area.top, area.width, area.height); c.clip();
        c.drawImage(state.bitmap, area.left, area.top, area.width, area.height);   // one pixel per device pixel
        c.restore();
      }
      if (state.asked !== key) { state.asked = key; request(chart, key); }
    },
  };
}



