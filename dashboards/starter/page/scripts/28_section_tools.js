/* Ready-made pieces for a section of your own: askOnce() gets the numbers, dataTable() writes a table,
   mountChart() draws a chart and addTab() adds a tab. 34_my_section.js shows them in use. */
// ---- the snapshot through DuckDB, on a connection of the page's own, one query at a time
let ownEngine = null, ownConnection = null, ownQueue = Promise.resolve();
const ownCache = new Map();

/** The Arrow table for `sql`, through the page's own connection, one query at a time (columns stay typed arrays). */
function snapshotTable(sql) {
  const run = ownQueue.then(async () => {
    const code = sql.replace(SQL_PIECES, piece => (/^('|--|\/\*|\$\$)/.test(piece) ? " " : piece));   // without texts and comments
    const missing = [...code.matchAll(new RegExp(`\\b(${SCHEMAS})\\.(\\w+)`, "g"))].map(m => `${m[1]}.${m[2]}`).filter(t => !TABLES.has(t));
    if (missing.length) throw new Error(`this snapshot has no ${missing.join(", ")}`);
    await ensureTables(referencedTables(sql));
    const engine = await duckdb();
    if (ownEngine !== engine) { ownEngine = engine; ownConnection = await engine.db.connect(); }
    return ownConnection.query(sql);
  });
  ownQueue = run.catch(() => {});
  return run;
}

/** The rows `sql` gives, each as { column: value }: numbers as numbers, dates as text such as 2026-12-16. */
async function snapshotRows(sql) {
  const [query, ...more] = splitStatements(sql);
  if (!query || more.length) throw new Error("askOnce() needs exactly one SELECT.");
  const types = await describedColumns(query, snapshotTable);
  // the database's exact decimals and its dates reach the browser as raw whole numbers unless they are converted first
  const sent = (name, type, source) => castFor(name, duckRole(type) === "date" ? "TEXT" : type, source);
  const table = await snapshotTable(convertedQuery(query, types, sent));
  const value = v => (typeof v !== "bigint" ? v : Number.isSafeInteger(Number(v)) ? Number(v) : String(v));   // a long id stays exact, as text
  return table.toArray().map(row => Object.fromEntries(types.map(([name]) => [name, value(row[name])])));
}

/** `load()` once per key; a failed load is tried again next time. */
function cached(key, load) {
  if (!ownCache.has(key)) ownCache.set(key, load().catch(e => { ownCache.delete(key); throw e; }));
  return ownCache.get(key);
}


/** The rows a query gives, kept so that opening the tab again does not ask twice. */
const askOnce = sql => cached(sql, () => snapshotRows(sql));

/** A table: `head` is [[label, numeric?]], rows are arrays of cell HTML, `foot` one more row. */
function dataTable(head, rows, foot = null, extraClass = "") {
  const th = head.map(([h, n]) => `<th${n ? ' class="num"' : ""}>${h}</th>`).join("");
  const tr = cells => `<tr>${cells.map((c, k) => `<td${head[k]?.[1] ? ' class="num"' : ""}>${c}</td>`).join("")}</tr>`;
  return `<div class="table-wrap"><table class="data ${extraClass}"><thead><tr>${th}</tr></thead><tbody>${rows.map(tr).join("")}</tbody>` +
    (foot ? `<tfoot>${tr(foot)}</tfoot>` : "") + `</table></div>`;
}


// ---- charts in the page's own colors
const chartHolder = label => `<div class="own-chart-box"><canvas role="img" aria-label="${esc(label)}"></canvas></div>`;
const charts = new Map();   // tab and place -> its Chart.js chart

/** Draws a chart in a tab's first chartHolder(). For its second one, end with `place` 1, for the third 2, and so on. */
function mountChart(panel, config, place = 0) {
  const canvas = panel.querySelectorAll(".own-chart-box canvas")[place], key = `${panel.id} ${place}`;
  charts.get(key)?.destroy();
  Object.assign(Chart.defaults.font, { family: token("--body"), size: chartPx(12) });   // the font and text size chosen under Settings
  charts.set(key, new Chart(canvas, config));
}

function axis(title, extra = {}) {
  return { title: { display: true, text: title, color: token("--ink-2") }, grid: { color: token("--grid") }, ticks: { color: token("--ink-2") }, border: { color: token("--rule") }, ...extra };
}

function chartOptions(x, y, extra = {}) {
  return {
    responsive: true, maintainAspectRatio: false, animation: false, interaction: { mode: "nearest", intersect: false },
    plugins: { legend: { labels: { color: token("--ink-2"), boxWidth: 12, usePointStyle: true, filter: item => item.text !== "" } }, tooltip: { ...tooltipColors(), ...(extra.tooltip || {}) } },
    scales: { x, y },
  };
}


/** Adds a tab. `draw(panel)` fills it: called each time the tab opens, and again when the theme, fonts or text size change. */
function addTab(label, draw) {
  const words = label.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "tab";
  let name = words;
  for (let n = 2; $(`${name}-panel`); n++) name = `${words}-${n}`;   // two tabs may share a label
  $("tabs").insertAdjacentHTML("beforeend", `<button type="button" role="tab" id="tab-${name}" data-tab="${name}" aria-controls="${name}-panel"
    aria-selected="false"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/></svg>${esc(label)}</button>`);
  $("data-panel").insertAdjacentHTML("afterend", `<div id="${name}-panel" role="tabpanel" aria-labelledby="tab-${name}" hidden></div>`);
  const panel = $(`${name}-panel`);
  const show = async () => {
    if (!panel.innerHTML) panel.innerHTML = '<div class="status">Loading</div>';
    try { await draw(panel); }
    catch (error) { panel.innerHTML = `<div class="status error">This section could not be drawn: ${esc(error.message)}</div>`; }
  };
  const redraw = async () => { await pageSettings.fontsLoaded(); if (!panel.hidden) show(); };
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "style"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
  tabs.register(name, () => ({ show }));
}

