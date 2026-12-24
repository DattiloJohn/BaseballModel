/* Gives every chart the same look: its colors, its text, its tooltips, and how a chart is split into
   several colors (one line for each team, for example). */
// ---------------------------------------------------------------- colors & chart.js
function token(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
const tooltipColors = () => ({ backgroundColor: token("--surface"), titleColor: token("--ink"), bodyColor: token("--ink-2"), borderColor: token("--rule"), borderWidth: 1 });
/** Series `i` of `count`; a lone series takes the theme's single-series color. */
function seriesColor(i, count) { return i < 0 ? token("--muted") : token(count === 1 ? "--single" : `--s${(i % 8) + 1}`); }
function alpha(color, a) {
  const m = color.match(/^#([0-9a-f]{6})$/i);
  if (!m) return color;
  const n = parseInt(m[1], 16);
  return `rgba(${n >> 16}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}
/** A hex or rgba() fill as the opaque hex it leaves on the surface. */
function solid(fill) {
  const [r, g, b, a = 1] = fill.startsWith("#") ? hexChannels(fill) : fill.match(/[\d.]+/g).map(Number);
  const under = hexChannels(token("--surface"));
  return "#" + [r, g, b].map((v, i) => Math.round(v * a + under[i] * (1 - a)).toString(16).padStart(2, "0")).join("");
}
/** `preferred` where it reads on the fill (at least `least` to 1), otherwise black or white, whichever reads better. */
function textOn(fill, preferred, least) {
  const under = solid(fill);
  if (contrastRatio(preferred, under) >= least) return preferred;
  return contrastRatio("#ffffff", under) > contrastRatio("#000000", under) ? "#ffffff" : "#000000";
}
// Draws ``dataset.errorBars`` ([[lo, hi] | null, ...], aligned with the data) as capped lines.
Chart.register({
  id: "errorBars",
  afterDatasetsDraw(c) {
    const { ctx, chartArea } = c;
    const horizontal = c.options.indexAxis === "y";
    const valueScale = horizontal ? c.scales.x : c.scales.y;
    ctx.save();
    ctx.beginPath();
    ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
    ctx.clip();
    ctx.strokeStyle = token("--ink-2");
    ctx.lineWidth = 1.5;
    c.data.datasets.forEach((dataset, di) => {
      if (!dataset.errorBars || !c.isDatasetVisible(di)) return;
      const elements = c.getDatasetMeta(di).data;
      dataset.errorBars.forEach((band, i) => {
        const el = elements[i];
        if (!band || band[0] === null || !el) return;
        const a = valueScale.getPixelForValue(band[0]), b = valueScale.getPixelForValue(band[1]);
        if (!Number.isFinite(a) || !Number.isFinite(b)) return;
        const at = horizontal ? el.y : el.x;
        const cap = Math.max(3, Math.min(6, ((horizontal ? el.height : el.width) || 12) / 4));
        ctx.beginPath();
        if (horizontal) {
          ctx.moveTo(a, at); ctx.lineTo(b, at);
          ctx.moveTo(a, at - cap); ctx.lineTo(a, at + cap);
          ctx.moveTo(b, at - cap); ctx.lineTo(b, at + cap);
        } else {
          ctx.moveTo(at, a); ctx.lineTo(at, b);
          ctx.moveTo(at - cap, a); ctx.lineTo(at + cap, a);
          ctx.moveTo(at - cap, b); ctx.lineTo(at + cap, b);
        }
        ctx.stroke();
      });
    });
    ctx.restore();
  },
});
// Where a chart is drawn: the page's own chart card, or (one day) a gallery card. DRAW writes to `surface`.
const MAIN_SURFACE = { box: $("chart-box"), canvas: $("chart"), heat: $("heatmap"), grid: $("table-view"), chart: null };
let surface = MAIN_SURFACE;
function destroyChart() { if (surface.chart) { surface.chart.destroy(); surface.chart = null; } }
const chartPx = px => px * pageSettings.scale();   // chart text follows the Settings text size
const chartFit = () => Math.max(260, innerHeight - chartPx(170));   // --chart-fit, for charts sized in script
function baseOptions({ xTitle, yTitle, xType = "category", yType = "linear", legend = false, indexAxis = "x" }) {
  const ink2 = token("--ink-2"), grid = token("--grid"), muted = token("--muted");
  const axis = (title, type) => ({
    type, title: { display: !!title, text: title, color: ink2, font: { family: token("--body"), size: chartPx(12) } },
    grid: { color: grid }, border: { color: token("--rule") },
    ticks: { color: muted, font: { family: token("--mono"), size: chartPx(11) }, maxRotation: 0, autoSkipPadding: 10,
      ...(type === "category" ? {} : { callback: v => fmt(v) }) },   // an explicit undefined would hide category labels
  });
  return {
    responsive: true, maintainAspectRatio: false, animation: false, indexAxis,
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: { display: legend, position: "bottom", labels: { color: ink2, boxWidth: 10, boxHeight: 10, font: { family: token("--body"), size: chartPx(12) } } },
      tooltip: { ...tooltipColors(), titleFont: { family: token("--body"), weight: "600", size: chartPx(12) }, bodyFont: { family: token("--mono"), size: chartPx(12) }, padding: 10 },
    },
    scales: indexAxis === "y"
      ? { y: axis(xTitle, xType), x: axis(yTitle, yType) }
      : { x: axis(xTitle, xType), y: axis(yTitle, yType) },
  };
}

// ---------------------------------------------------------------- split by several columns
const SPLIT_JOIN = " · ";
function splitColumns(cols) { return state.fields.group.filter(n => cols[n]); }
function splitLabel() { return state.fields.group.join(" × "); }
function splitSql() { return state.fields.group.map(q).join(", "); }
/** Each row's split key: the one column's value, or its columns' values joined ("hot · out_strong"); null when any is missing. */
function splitValues(cols) {
  const names = splitColumns(cols);
  if (!names.length) return null;
  const roles = names.map(n => columnInfo(n).role);
  if (names.length === 1 && roles[0] !== "date") return cols[names[0]];
  const parts = names.map(n => cols[n]);
  const out = new Array(parts[0].length);
  for (let i = 0; i < out.length; i++) {
    let key = "";
    for (let j = 0; j < parts.length; j++) {
      const v = parts[j][i];
      if (v === null) { key = null; break; }
      key += (j ? SPLIT_JOIN : "") + (roles[j] === "date" ? fmtDate(v) : String(v));
    }
    out[i] = key;
  }
  return out;
}
/** What a split chart does not show: values beyond the most common ones, and rows where the split column is empty. */
function splitNote(groups, emptyAre = "left out") {
  const kind = state.fields.group.length > 1 ? "combinations" : "values";
  return (groups?.total > MAX_GROUPS ? ` · the ${MAX_GROUPS} most common of ${groups.total.toLocaleString()} ${kind}` : "") +
    (groups?.empty ? ` · ${counted(groups.empty, "row")} with no ${splitLabel()} ${emptyAre}` : "");
}

function groupKeys(values, keep) {
  const counts = new Map();
  let empty = 0;
  for (const i of keep) { const v = values[i]; if (v === null) empty++; else counts.set(v, (counts.get(v) || 0) + 1); }
  const ordered = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const top = ordered.slice(0, MAX_GROUPS).map(e => e[0]);
  const shown = [...top].sort(compareKeys);
  const index = new Map(shown.map((k, i) => [k, i]));
  return { shown, index, other: ordered.length > MAX_GROUPS, total: ordered.length, empty };
}
function compareKeys(a, b) { return typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b), undefined, { numeric: true }); }

