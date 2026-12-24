/* What happens after any change on the Explorer tab: check the choices, load the columns, apply the filters,
   draw the chart, then write the summary table and the matching SQL under it. */
// ---------------------------------------------------------------- render pipeline
const ROLE_PLURAL = { numeric: "number", date: "date", category: "text" };
/** Why the chart cannot be drawn on this table (a required column kind it lacks), or "". */
function missingColumnMessage() {
  const f = state.fields;
  for (const fd of CHARTS[state.chart].fields) {
    const needsY = fd.id === "y" && USES_MEASURE.has(state.chart) && f.agg !== "count";
    if (fd.kind === "column" && (!fd.optional || needsY) && !f[fd.id]) {
      const kinds = fd.roles.map(r => ROLE_PLURAL[r]).join(" or ");
      return `${state.table} has no ${kinds} column for "${fd.label}". ${needsY ? "Choose Measure: Count of rows, or another" : "Choose another"} chart or table.`;
    }
    if (fd.kind === "columns" && state.chart === "corr" && columnsWithRole(fd.roles).length < 2) {
      return `${state.table} has fewer than two number columns, so there is nothing to correlate.`;
    }
  }
  return "";
}

let renderToken = 0;
function setStatus(text, error = false) {
  const s = $("status");
  s.hidden = !text; s.textContent = text || ""; s.classList.toggle("error", error);
}
function showSurface(kind) {
  surface.canvas.parentElement.style.height = "";   // no chart inherits a tall bar list's height
  surface.box.hidden = kind !== "chart";
  surface.heat.hidden = kind !== "heatmap";
  surface.grid.hidden = kind !== "table";
}

/** The columns the chart in ``state`` reads: its fields, filters and options. */
function neededNames() {
  const f = state.fields, needed = new Set(filterColumns());
  // Count of rows reads no Y column; skip it rather than deleting it, since X may be the same column.
  const yUnused = USES_MEASURE.has(state.chart) && f.agg === "count";
  for (const fd of CHARTS[state.chart].fields) {
    if (fd.kind === "column" && f[fd.id] && !(fd.id === "y" && yUnused)) needed.add(f[fd.id]);
    if (fd.kind === "group") for (const c of f.group) needed.add(c);
    if (fd.kind === "columns") for (const c of f[`${fd.id}_${state.chart}`]) needed.add(c);
  }
  if (state.chart === "table" && f.order !== "table" && orderColumn()) needed.add(orderColumn());
  for (const c of extraColumns()) needed.add(c);
  return [...needed].filter(n => columnInfo(n));
}

/** Why there is nothing to draw, told to the reader: not a fault, so not logged as one. */
class ChartMessage extends Error {}

async function render() {
  const token_ = renderToken + 1;
  try { await drawChart(); } finally { if (token_ === renderToken) saveState(); }   // after drawing: a choice that closes the tab is not restored
}
async function drawChart() {
  const token_ = ++renderToken;
  const m = meta();
  const names = neededNames();
  const missing = missingColumnMessage(), tooWide = missing ? "" : tooWideMessage(m, names);
  if (missing || tooWide) {
    destroyChart(); lastOut = null;
    $("chart-title").textContent = tooWide ? "Too many columns to show at once" : `${CHARTS[state.chart].label} needs a column this table does not have`;
    $("chart-note").textContent = "";
    showSql("");
    renderLegend(null);
    setStatus(missing || tooWide, true);
    return;
  }
  const files = m.files.length;
  if (files) setStatus(m.range_read
    ? `Loading ${names.length} column${names.length === 1 ? "" : "s"} of ${m.rows.toLocaleString()} rows (only those columns are read from the ${(m.bytes / 1e6).toFixed(0)} MB file)…`
    : `Loading ${names.length} column${names.length === 1 ? "" : "s"} from ${files} file${files === 1 ? "" : "s"} (${(m.bytes / 1e6).toFixed(1)} MB the first time)…`);
  if (m.spec && names.some(n => !columnCache.has(`${m.table}|${n}`))) setStatus("Running the data model in DuckDB…");
  let cols;
  try {
    cols = await loadColumns(m, names);
  } catch (e) {
    if (token_ === renderToken) { showSql(""); setStatus(e.message || String(e), true); }
    return;
  }
  if (token_ !== renderToken) return;
  setStatus("");
  const { keep, active } = rowMask(cols, m.rows);
  $("filter-note").textContent = active ? `${keep.length.toLocaleString()} of ${m.rows.toLocaleString()} rows pass the filters.` : "No filters: every row is used.";
  try {
    $("facets").hidden = true; $("play-bar").hidden = true;
    const o = state.opts;
    if (!(o.facet && FACETABLE.has(state.chart))) clearFacets();
    if (!(o.playBy && PLAYABLE.has(state.chart))) stopPlay();
    const out = o.facet && FACETABLE.has(state.chart) ? await drawFacets(keep) : o.playBy && PLAYABLE.has(state.chart) ? drawPlayFrame(cols, keep) : drawWithOptions(cols, keep);
    if (state.chart === "table" && columnCapacity(m) < m.columns.length)
      out.note = `${out.note || ""} · a table this long fits ${columnCapacity(m)} of its ${m.columns.length} columns at once, filtered ones included: choose which under “Columns”`;
    if (token_ !== renderToken) return;
    $("chart-title").textContent = out.title;
    $("chart-note").textContent = out.note || "";
    $("chart").setAttribute("aria-label", out.title);
    lastOut = out;
    $("chart-notice").hidden = !out.notice; $("chart-notice").textContent = out.notice || "";
    showSql(out.sql, out.sqlExtra);
    $("dl-svg").hidden = surface.heat.hidden || !surface.heat.querySelector("svg.plot");
    $("dl-png").hidden = !!out.noPicture;
    $("copy-csv").hidden = $("copy-md").hidden = !out.table;
    toolsNote(out.brush ? "Drag across the chart to filter to that range." : "");
    renderLegend(out.legend);
    renderSummary(out.cols || cols, keep, out.summaryColumns || names);
  } catch (e) {
    if (!(e instanceof ChartMessage)) console.error(e);
    destroyChart(); lastOut = null; $("chart-notice").hidden = true;
    showSql("");
    $("chart-title").textContent = "Nothing to draw";
    $("chart-note").textContent = "";
    renderLegend(null);
    $("summary").innerHTML = "";
    setStatus(e.message || String(e), true);
  }
}

/** Writes the chart's query under it, and keeps it for “Load the chart's query”. Empty when there is no chart. */
function showSql(sql, extra = []) {
  $("sql").textContent = sql + extra.map(e => `\n\n-- ${e.title} (run this on its own)\n${e.sql}`).join("");
  $("sql").dataset.main = sql;
}

function renderLegend(items) {
  const el = $("legend");
  if (!items || items.length < 2) { el.hidden = true; el.innerHTML = ""; return; }
  el.hidden = false;
  el.innerHTML = items.map(([label, color]) => `<span><i style="background:${color}"></i>${esc(label)}</span>`).join("");
}

function renderSummary(cols, keep, names) {
  const rows = names.filter(n => cols[n]).map(n => {
    const info = columnInfo(n), v = cols[n];
    const vals = keep.map(i => v[i]);
    const nonNull = vals.filter(x => x !== null);
    if (info.role === "category") {
      const counts = new Map(); for (const x of nonNull) counts.set(x, (counts.get(x) || 0) + 1);
      const top = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
      return `<tr><td><code data-col="${esc(n)}">${esc(n)}</code></td><td>text</td><td class="num">${nonNull.length.toLocaleString()}</td><td class="num">${(vals.length - nonNull.length).toLocaleString()}</td>` +
        `<td colspan="6">${counts.size.toLocaleString()} distinct${top ? `; most common <code>${esc(top[0])}</code> (${top[1].toLocaleString()})` : ""}</td></tr>`;
    }
    const s = sortedNumbers(nonNull);
    const show = x => fmtValue(x, info.role);
    return `<tr><td><code data-col="${esc(n)}">${esc(n)}</code></td><td>${info.role}</td><td class="num">${s.length.toLocaleString()}</td><td class="num">${(vals.length - s.length).toLocaleString()}</td>` +
      `<td class="num">${info.role === "date" ? "–" : fmt(mean(s))}</td><td class="num">${info.role === "date" ? "–" : fmt(sd(s))}</td>` +
      `<td class="num">${show(s[0])}</td><td class="num">${show(quantileSorted(s, 0.5))}</td><td class="num">${show(s[s.length - 1])}</td></tr>`;
  });
  $("summary").innerHTML = `<thead><tr><th>Column</th><th>Kind</th><th class="num">Values</th><th class="num">Missing</th><th class="num">Mean</th><th class="num">SD</th><th class="num">Min</th><th class="num">Median</th><th class="num">Max</th></tr></thead><tbody>${rows.join("")}</tbody>`;
}

