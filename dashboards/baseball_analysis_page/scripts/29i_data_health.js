/* The Data health tab: the facts the builder read from the warehouse (dashboards/data_health.py). */
// ---- Data health: the facts the builder read from the warehouse (dashboards/data_health.py).
const HEALTH_ORDER = { missing: 0, stale: 1, legacy: 2, frozen: 3, untracked: 4, ok: 5 };   // what needs a look comes first
function buildHealth(host) {
  const h = DATA.health, snapshot = new Map(DATA.tables.map(entry => [entry.table, entry]));
  if (h.error) { host.innerHTML = `<div class="card"><h2>Data health</h2><p class="status error">The warehouse could not be read when this page was built (${esc(h.checked_at)}): ${esc(h.error)}</p></div>`; return; }
  const bad = h.tables.filter(x => x.status === "stale" || x.status === "missing");
  const behind = h.tables.filter(x => x.warehouse_rows !== null && x.warehouse_rows !== snapshot.get(x.table).rows);
  const frozen = h.tables.filter(x => x.status === "frozen").length;
  const rank = x => (behind.includes(x) ? -1 : HEALTH_ORDER[x.status] ?? 3);
  const rows = [...h.tables].sort((a, b) => rank(a) - rank(b) || a.table.localeCompare(b.table));
  const count = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;
  const text = value => (value === null || value === undefined ? "—" : esc(value));
  const tableRows = rows.map(x => {
    const rowCount = snapshot.get(x.table).rows, flag = x.status === "stale" || x.status === "missing" || behind.includes(x);
    return [`<code>${esc(x.table)}</code>`, `<span class="health-${esc(x.status)}">${esc(x.status)}</span>`, text(x.latest), text(x.latest_from), rowCount.toLocaleString(),
      x.warehouse_rows === null ? "—" : x.warehouse_rows === rowCount ? "same" : `<b class="health-stale">${x.warehouse_rows.toLocaleString()}</b>`,
      flag || x.status === "untracked" || x.status === "frozen" ? esc(x.rebuild ? `${x.reason}. Rebuild: ${x.rebuild}` : behind.includes(x) ? "the warehouse has changed since the snapshot: run a full page build" : x.reason) : ""];
  });
  host.innerHTML = `<div class="card"><h2>Data health</h2>
      <p class="table-meta">Read from the warehouse on ${esc(h.checked_at)}${DATA.games_through ? ` · games through ${esc(DATA.games_through)}` : ""}</p>
      <p class="health-summary"><b>${count(h.tables.length, "table")}</b> · <b class="${bad.length ? "health-stale" : "health-ok"}">${bad.length} stale or missing</b>${frozen ? ` · <b>${frozen} frozen</b>` : ""} · <b class="${h.failed_checks.length ? "health-stale" : "health-ok"}">${count(h.failed_checks.length, "failed check")}</b> of ${h.checks_run.toLocaleString()} · <b class="${behind.length ? "health-stale" : "health-ok"}">${behind.length} changed since the snapshot</b></p></div>
    <div class="card"><h3>Failed quality checks</h3>${h.failed_checks.length
      ? dataTable([["Table"], ["Check"], ["Detail"], ["Run on"]], h.failed_checks.map(c => [`<code>${esc(c.table)}</code>`, esc(c.check), esc(c.detail), esc(c.checked_at)]))
      : `<p class="table-meta">Every check passed the last time it ran.</p>`}
      <p class="table-meta">The latest outcome of each check still in use: one that was renamed or dropped is left out. A table whose build failed one is still recorded as fresh.</p></div>
    <div class="card"><h3>Every table</h3>
      <div class="st-controls"><input type="search" id="health-search" placeholder="Filter by table or status" aria-label="Filter the tables"></div>
      ${dataTable([["Table"], ["Status"], ["Latest in warehouse"], ["Read from"], ["Rows in snapshot", true], ["Rows now", true], ["Note"]], tableRows, null, "health-table")}
      <p class="table-meta">Status is the warehouse's freshness check: stale means a source or the code changed since the table was built; untracked means it has no build record (views and the 2020 tables); frozen means it can no longer be rebuilt and still matches its archive copy.</p></div>`;
  markSortable(host);
  const body = host.querySelector("table.health-table tbody");
  host.addEventListener("click", e => { const th = e.target.closest("th.sort"); if (th) sortTable(th); });
  host.addEventListener("keydown", e => { if ((e.key === "Enter" || e.key === " ") && e.target.matches("th.sort")) { e.preventDefault(); sortTable(e.target); } });
  host.querySelector("#health-search").addEventListener("input", e => {
    const wanted = e.target.value.trim().toLowerCase();
    for (const row of body.rows) row.hidden = !(row.cells[0].textContent + " " + row.cells[1].textContent).toLowerCase().includes(wanted);
  });
}
