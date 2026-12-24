/* Runs first. It reads the list of tables the builder put in the page, reads your choices from settings.toml,
   and fills in the line under the title (how recent the data is, how many tables, how many rows). */
import { parquetRead } from "https://cdn.jsdelivr.net/npm/hyparquet@1.31.2/+esm";

const $ = id => document.getElementById(id);
const DATA = JSON.parse($("page-data").textContent);   // the list of tables and columns, put here by the builder
const SETTINGS = DATA.settings;                        // what settings.toml says
const SHORT_NAME = SETTINGS.short_name;                // starts the name of everything this page saves in the browser
const EXAMPLE_TABLE = DATA.tables[0].table;            // shown in hints such as "name tables like gold.games"
const COMPRESSORS = { ZSTD: input => fzstd.decompress(input) };
const STORAGE_KEY = `${SHORT_NAME}-view-v1`;
const MAX_GROUPS = 8;          // series colors; the rest fold into "Other"
const MAX_CATEGORIES = 40;     // bars and boxes shown, most frequent first
const TABLE_ROWS = 500;
const ZONE = "America/New_York";   // every date and time on the page is shown in this time zone

const SCHEMAS = [...new Set(DATA.tables.map(t => t.schema))].join("|");   // the groups of tables, for finding table names in SQL
const TABLES = new Map(DATA.tables.map(t => [t.table, t]));
const MODELS_KEY = `${SHORT_NAME}-models-v1`;   // the viewer's joins and calculated columns, one table each
const dormantModels = [];   // stored models this page cannot load (damaged, or a table has gone): written back untouched
function usableModel(m) {
  try {
    return m.table.startsWith("model.") && typeof m.sql === "string" && m.columns.every(c => c.name && c.type && c.role) &&
      Array.isArray(m.spec.calcs) && m.spec.joins.every(j => Array.isArray(j.on) && Array.isArray(j.columns)) &&
      [m.spec.base, ...m.spec.joins.map(j => j.table)].every(t => TABLES.has(t));
  } catch (e) { return false; }
}
try {
  for (const m of JSON.parse(localStorage.getItem(MODELS_KEY) || "[]")) {
    if (usableModel(m)) TABLES.set(m.table, m);
    else if (m?.table) dormantModels.push(m);
  }
} catch (e) { /* storage unavailable or damaged */ }

// ---------------------------------------------------------------- masthead
(function masthead() {
  const rows = DATA.tables.reduce((s, t) => s + t.rows, 0);
  $("facts").innerHTML =
    `<div class="times">` +
    (DATA.latest ? `<span id="data-through">${esc(DATA.latest.label)} ${esc(DATA.latest.date)}</span>` : "") +
    `<span id="last-refreshed">Last refreshed ${esc(refreshedText(DATA.built))}</span>` +
    `</div>` +
    `<span><b>${DATA.tables.length}</b> table${DATA.tables.length === 1 ? "" : "s"}</span>` +
    `<span><b>${rows >= 1e6 ? `${(rows / 1e6).toFixed(1)}M` : rows.toLocaleString()}</b> rows</span>`;
  $("example-table").textContent = EXAMPLE_TABLE;
  const facts = $("facts");
  const fit = () => {
    facts.style.fontSize = "";
    const room = facts.clientWidth / facts.scrollWidth;
    if (room < 1) facts.style.fontSize = `${parseFloat(getComputedStyle(facts).fontSize) * room * 0.99}px`;
  };
  // the window's width, then the theme, fonts and text size set on the root element, then late web fonts
  new ResizeObserver(() => requestAnimationFrame(fit)).observe(facts.parentElement);
  new MutationObserver(fit).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "style", "data-text"] });
  document.fonts.addEventListener("loadingdone", fit);
  const out = DATA.left_out;
  $("left-out").hidden = !out.length;
  $("left-out").innerHTML = `<summary>Tables left out: ${out.length}</summary><ul>` +
    out.map(t => `<li><code>${esc(t.table)}</code> · ${t.rows === null ? "" : `${counted(t.rows, "row")}. `}${esc(t.reason)}</li>`).join("") + "</ul>";
})();

/** When the snapshot was exported, in Eastern time: "12/16/2026 1:35 PM EST". */
function refreshedText(built) {
  return new Date(built).toLocaleString("en-US", { timeZone: ZONE, month: "2-digit", day: "2-digit", year: "numeric",
    hour: "numeric", minute: "2-digit", timeZoneName: "short" }).replace(",", "");
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

