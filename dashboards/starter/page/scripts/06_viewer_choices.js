/* Remembers what the viewer picked (table, chart, columns, filters), and restores it on the next visit. */
// ---------------------------------------------------------------- state
const OPT_DEFAULTS = {
  log: "off", markers: false, refMean: false, refPcts: "", gameNumber: false,
  weight: "", transform: "none", index: false, compare: "", smooth: false, smoothWidth: 2, style: "points", hexBins: 30, overlay: "off", facet: "", playBy: "", teamColors: false,
};
const FACETABLE = new Set(["histogram", "scatter", "line"]), PLAYABLE = new Set(["histogram", "scatter"]);
let domainRows = null;   // rows whose range sets the bins of every panel or frame (null: the chart's own rows)
const FIRST_CHART = TABLES.has(SETTINGS.first_chart?.table) ? SETTINGS.first_chart : null;   // null: list the rows of the first table
const DEFAULT_STATE = {
  table: FIRST_CHART?.table ?? EXAMPLE_TABLE, chart: FIRST_CHART ? "line" : "table",
  fields: { x: FIRST_CHART?.across, y: FIRST_CHART?.up, agg: "mean", bucket: "auto", bins: 40, points: 4000, fit: true, trim: false, sort: "label", group: [] },
  filters: [],
  opts: { ...OPT_DEFAULTS },
};
function loadState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (saved && TABLES.has(saved.table) && CHARTS[saved.chart]) {
      const group = saved.fields.group;
      saved.fields.group = Array.isArray(group) ? group : group ? [group] : [];
      saved.opts = { ...OPT_DEFAULTS, ...(saved.opts || {}) };
      return saved;
    }
  } catch (e) { /* storage unavailable */ }
  return structuredClone(DEFAULT_STATE);
}
function saveState() { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch (e) { /* ignore */ } }
let state = loadState();
if (!TABLES.has(state.table)) state.table = DATA.tables[0].table;

const meta = () => TABLES.get(state.table);
const columnInfo = name => meta().columns.find(c => c.name === name) || (state.chart === "line" && state.opts?.gameNumber ? PSEUDO_COLUMNS[name] : undefined);
const defOf = (name, table = state.table) => TABLES.get(table)?.columns.find(c => c.name === name)?.definition || "";
const QUERY_TABLE = "query.result";
const columnsWithRole = roles => meta().columns.filter(c => roles.includes(c.role));

function pickDefault(field, taken) {
  const pool = columnsWithRole(field.roles);
  const measure = field.id === "y" || field.kind === "measure";
  const preferred = pool.filter(c => !ID_PATTERN.test(c.name) && !taken.includes(c.name) && !(measure && TIME_PATTERN.test(c.name)));
  const wanted = field.prefer ? preferred.find(c => c.role === field.prefer && !TIME_PATTERN.test(c.name)) : null;   // a pivot's rows start from a category, not the first date
  return (wanted || preferred[0] || pool[0] || {}).name || "";
}
const CELL_BUDGET = 40_000_000;   // values the page can hold at once: far more than this closes the tab
const columnCapacity = table => Math.max(1, Math.floor(CELL_BUDGET / Math.max(1, table.rows)));
/** How many columns Rows shows of ``table`` by default: its order column and two filters still fit beside them. */
const columnsThatFit = table => Math.max(1, columnCapacity(table) - 3);
function tooWideMessage(table, names) {
  const most = columnCapacity(table);
  return names.length > most ? `${table.table} has ${table.rows.toLocaleString()} rows: the page can read ${most} of its columns at once and this view needs ${names.length}. Choose fewer under “Columns”, remove a filter, or query it on the Data tab.` : "";
}
function ensureFields() {
  const chart = CHARTS[state.chart];
  const taken = [];
  for (const f of chart.fields) {
    const cur = state.fields[f.id];
    if (f.kind === "column") {
      const info = cur ? columnInfo(cur) : null;
      if (!info || !f.roles.includes(info.role)) state.fields[f.id] = f.optional ? "" : pickDefault(f, taken);
      if (state.fields[f.id]) taken.push(state.fields[f.id]);
    } else if (f.kind === "group") {
      const list = Array.isArray(cur) ? cur : cur ? [cur] : [];
      state.fields.group = list.filter(n => { const i = columnInfo(n); return i && f.roles.includes(i.role); }).slice(0, f.max);
    } else if (f.kind === "columns") {
      const key = `${f.id}_${state.chart}`;
      let list = (state.fields[key] || []).filter(n => { const i = columnInfo(n); return i && f.roles.includes(i.role); });
      if (f.all && (state.fields[`${key}_table`] !== state.table || !list.length)) {
        list = columnsWithRole(f.roles).map(c => c.name).slice(0, columnsThatFit(meta()));   // Rows starts with every column that fits
        state.fields[`${key}_table`] = state.table;
      } else if (list.length < 2) {
        const pool = columnsWithRole(f.roles);
        const ordered = [...pool.filter(c => !ID_PATTERN.test(c.name)), ...pool.filter(c => ID_PATTERN.test(c.name))];   // ids only to reach two
        const wanted = state.chart === "corr" ? 8 : 10;
        const nonId = pool.filter(c => !ID_PATTERN.test(c.name)).length;
        list = ordered.slice(0, Math.max(Math.min(wanted, nonId), Math.min(2, pool.length))).map(c => c.name);
      }
      state.fields[key] = list.slice(0, f.max);
    } else if (cur === undefined || cur === "" || (f.kind === "select" && !f.options.some(([v]) => v === cur))) {
      state.fields[f.id] = f.default;   // a measure another chart stored but this one cannot use is replaced
    } else if (f.kind === "number" && Number.isFinite(Number(cur))) {
      state.fields[f.id] = Math.min(f.max ?? Infinity, Math.max(f.min ?? -Infinity, Number(cur)));
    }
  }
  if (USES_MEASURE.has(state.chart) && state.fields.agg !== "count" && !state.fields.y) state.fields.y = pickDefault({ id: "y", roles: ["numeric"] }, taken);
  state.filters = state.filters.filter(f => columnInfo(f.column));
}

