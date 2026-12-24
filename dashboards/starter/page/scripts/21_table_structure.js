/* The list of columns on the Data tab: each column's name, kind and description. */
// ---------------------------------------------------------------- table structure
// The columns of the tables a query uses, to check names and types against while debugging it.
const STRUCTURE_KEY = `${SHORT_NAME}-structure-v1`;
const STRUCTURE_ELSEWHERE = 12;   // other tables listed for a column search
const SIDEBAR_TABLE = "picked on the Explorer tab";
const structure = { added: [], open: new Map(), runs: 0, shown: "", needle: "" };

/** The tables the query names that the snapshot does not hold. */
function leftOutNamed(sql) {
  const written = sql.toLowerCase().replace(/"|\s*(\.)\s*/g, "$1");   // "gold" . "games" is gold.games
  return DATA.left_out.map(t => t.table)
    .filter(name => written.split(name.toLowerCase().replaceAll('"', "")).some((after, i, parts) => i && !/^\w/.test(after) && !/\w$/.test(parts[i - 1])));
}

/** What the section shows, in order, as [table, why it is there]. */
function structureTables() {
  const sql = $("query").value, found = new Map();
  const add = (name, why) => { if (!found.has(name)) found.set(name, why); };
  for (const name of [...referencedTables(sql), ...leftOutNamed(sql)]) add(name, "in your query");
  if (lastResult) add(QUERY_TABLE, "from your last run");
  for (const name of structure.added) add(name, "added");
  add(state.table, SIDEBAR_TABLE);
  if (!lastResult) found.delete(QUERY_TABLE);   // a failed run leaves no result to describe
  return [...found];
}

function structureBlock(name, why, needle, open) {
  const table = TABLES.get(name);
  const title = name === QUERY_TABLE ? "Your query result" : esc(name);
  const remove = why === "added" ? ` · <button type="button" class="link" data-remove="${esc(name)}">Remove</button>` : "";
  const block = (count, body) => `<details class="st-block" data-name="${esc(name)}"${open ? " open" : ""}><summary>${title}</summary>` +
    `<div class="table-meta">${why}${count}${remove}</div>${body}</details>`;
  if (!table) {
    const reason = DATA.left_out.find(t => t.table === name).reason;
    return block("", `<div class="table-meta">Not in the snapshot, so it cannot be queried here. ${esc(reason)}</div>`);
  }
  const columns = table.columns.map((c, i) => [c, i + 1])
    .filter(([c]) => `${c.name} ${c.definition || ""}`.toLowerCase().includes(needle));
  const count = ` · ${counted(table.rows, "row")} · ${needle ? `${columns.length} of ` : ""}${counted(table.columns.length, "column")}`;
  const rows = columns.map(([c, n]) => `<tr><td class="num">${n}</td>` +
    `<td class="st-name"><button type="button" data-insert="${esc(c.name)}" title="Add to the query">${esc(c.name).replaceAll("_", "_<wbr>")}</button></td>` +
    `<td class="st-type">${esc(c.type)}</td><td class="st-def">${esc(c.definition || "")}</td></tr>`).join("");
  const grid = columns.length
    ? `<div class="table-wrap"><table class="data st-columns"><thead><tr><th class="num">#</th><th>Column</th><th>Type</th><th>Definition</th></tr></thead><tbody>${rows}</tbody></table></div>`
    : `<div class="table-meta">No column here matches.</div>`;
  return block(count, grid);
}

/** Tables not shown that have a column whose name matches, exact names first. */
function structureElsewhere(needle, shown) {
  if (!needle) return "";
  const rank = t => t.columns.some(c => c.name.toLowerCase() === needle) ? 0 : 1;
  const found = DATA.tables.filter(t => !shown.has(t.table) && t.columns.some(c => c.name.toLowerCase().includes(needle)))
    .sort((a, b) => rank(a) - rank(b));
  if (!found.length) return "";
  const more = found.length > STRUCTURE_ELSEWHERE ? `<span>and ${found.length - STRUCTURE_ELSEWHERE} more</span>` : "";
  return `<span>Other tables with a column named like this:</span>` + found.slice(0, STRUCTURE_ELSEWHERE)
    .map(t => `<button type="button" class="link" data-show="${esc(t.table)}">${esc(t.table)}</button>`).join("") + more;
}

function renderStructure() {
  if (!$("structure-card").open) return;
  const needle = $("structure-filter").value.trim().toLowerCase();
  const tables = structureTables();
  const signature = JSON.stringify([tables, needle, structure.runs]);
  if (signature === structure.shown) return;   // typing in the query keeps every list where it was
  structure.shown = signature;
  const body = $("structure-body");
  const scrolled = needle === structure.needle
    ? new Map([...body.querySelectorAll(".st-block")].map(b => [b.dataset.name, b.querySelector(".table-wrap")?.scrollTop || 0]))
    : new Map();
  structure.needle = needle;
  body.innerHTML = tables.map(([name, why]) =>
    structureBlock(name, why, needle, structure.open.get(name) ?? (tables.length === 1 || why !== SIDEBAR_TABLE))).join("");
  for (const block of body.querySelectorAll(".st-block")) {
    const wrap = block.querySelector(".table-wrap");
    if (wrap) wrap.scrollTop = scrolled.get(block.dataset.name) || 0;
  }
  $("structure-elsewhere").innerHTML = structureElsewhere(needle, new Set(tables.map(([name]) => name)));
}

/** Adds a table to the section and brings it into view; false when there is no such table. */
function showStructureOf(name) {
  if (!isSnapshotTable(name) && !DATA.left_out.some(t => t.table === name)) return false;
  structure.added = [...structure.added.filter(n => n !== name), name];
  structure.open.set(name, true);
  structure.shown = "";
  renderStructure();
  $("structure-body").querySelector(`.st-block[data-name="${CSS.escape(name)}"]`)?.scrollIntoView({ block: "nearest" });
  return true;
}

function startStructure() {
  const card = $("structure-card");
  try { card.open = localStorage.getItem(STRUCTURE_KEY) !== "closed"; } catch (e) { /* ignore */ }
  card.addEventListener("toggle", () => {
    try { localStorage.setItem(STRUCTURE_KEY, card.open ? "open" : "closed"); } catch (e) { /* ignore */ }
    renderStructure();
  });
  $("structure-list").innerHTML = [...DATA.tables, ...DATA.left_out].map(t => `<option value="${esc(t.table)}"></option>`).join("");
  let typing = null;
  $("query").addEventListener("input", () => { clearTimeout(typing); typing = setTimeout(renderStructure, 300); });
  $("table").addEventListener("change", renderStructure);
  $("chart-query").addEventListener("click", renderStructure);
  $("structure-filter").addEventListener("input", renderStructure);
  $("structure-add").addEventListener("change", e => {
    const typed = e.target.value.trim().toLowerCase(), found = [...DATA.tables, ...DATA.left_out].find(t => t.table.toLowerCase() === typed);
    if (found && showStructureOf(found.table)) e.target.value = "";
  });
  $("structure-elsewhere").addEventListener("click", e => {
    const button = e.target.closest("[data-show]");
    if (button) showStructureOf(button.dataset.show);
  });
  $("structure-body").addEventListener("click", e => {
    const insert = e.target.closest("[data-insert]"), remove = e.target.closest("[data-remove]"), summary = e.target.closest("summary");
    if (insert) {
      const name = insert.dataset.insert;
      insertSql("query", /^[a-z_]\w*$/i.test(name) ? name : q(name));
    } else if (remove) {
      structure.added = structure.added.filter(n => n !== remove.dataset.remove);
      renderStructure();
    } else if (summary) {   // the click comes before the block flips
      structure.open.set(summary.parentElement.dataset.name, !summary.parentElement.open);
    }
  });
  renderStructure();
}

