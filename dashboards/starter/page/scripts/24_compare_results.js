/* Compares two query results side by side: rows added, rows gone and values that changed. */
// ---------------------------------------------------------------- compare two results
// One run's result is pinned; every later one is compared with it on the columns they share, whatever the row
// order. With key columns that pick out one row on each side, rows are matched on them and changed values shown;
// without, whole rows are counted as EXCEPT ALL does, both ways. The pin is kept in IndexedDB, so it survives
// reloading the page, for example after the snapshot is rebuilt.
const COMPARE_ROWS = 200;   // rows listed in each of the three tables
const KEY_NAMES = ["season", "week", "game_id", "game_pk", "player_id", "team_id", "team", "opponent", "stat", "game_date", "date", "is_home",
  "home_team", "away_team", "player_name", "name"];
const comparison = { pin: null, keys: null, tolerance: 0, note: "", turn: 0 };   // keys: null = chosen by the page

/** Columns paired by name (a repeated name pairs in order). */
function pairColumns(before, after) {
  const labels = columns => {
    const seen = new Map();
    return columns.map(c => { const n = seen.get(c.name) || 0; seen.set(c.name, n + 1); return `${n}:${c.name}`; });
  };
  const left = labels(before), right = new Map(labels(after).map((label, j) => [label, j]));
  const shared = [], onlyBefore = [], used = new Set();
  before.forEach((c, i) => {
    const j = right.get(left[i]);
    if (j === undefined) onlyBefore.push(c.name);
    else { used.add(j); shared.push({ name: c.name, a: c, b: after[j] }); }
  });
  return { shared, onlyBefore, onlyAfter: after.filter((c, j) => !used.has(j)).map(c => c.name) };
}
/** A value as text no other value shares: its kind and length, then itself. */
function valueKey(v) {
  if (v === null || v === undefined) return "-";
  const text = String(v);
  return `${typeof v === "number" ? "n" : "s"}${text.length}:${text}`;
}
function rowKey(columns, i) {
  let key = "";
  for (const c of columns) key += valueKey(c.values[i]);
  return key;
}
/** How many rows repeat a key an earlier row has. */
function repeatedKeys(columns, rows) {
  const seen = new Set();
  for (let i = 0; i < rows; i++) seen.add(rowKey(columns, i));
  return rows - seen.size;
}
/** The fewest likely identifier columns that pick out one row on both sides, or none. */
function suggestKeys(shared, before, after) {
  const labelLike = values => values.every(v => typeof v === "string" || Number.isInteger(v));
  const rank = (p, index) => {
    const known = KEY_NAMES.indexOf(p.name.toLowerCase());
    if (known >= 0) return known;
    if (/(_id|_pk|_code|_name)$/i.test(p.name)) return 100;
    if (index === 0 && labelLike(p.a.values) && labelLike(p.b.values)) return 200;
    return p.a.role === "numeric" || p.b.role === "numeric" ? null : 300;
  };
  const candidates = shared.map((p, i) => ({ p, rank: rank(p, i) })).filter(c => c.rank !== null)
    .sort((x, y) => x.rank - y.rank).slice(0, 8).map(c => c.p);
  const unique = set => !repeatedKeys(set.map(p => p.a), before.rows) && !repeatedKeys(set.map(p => p.b), after.rows);
  if (!candidates.length || !unique(candidates)) return [];
  let keys = candidates;
  for (let k = candidates.length - 1; k >= 0 && keys.length > 1; k--) {   // the least likely go first
    const fewer = keys.filter(p => p !== candidates[k]);
    if (unique(fewer)) keys = fewer;
  }
  return keys;
}
function sameValue(x, y, tolerance) {
  if (x === y || (Number.isNaN(x) && Number.isNaN(y))) return true;
  return tolerance > 0 && typeof x === "number" && typeof y === "number" && Math.abs(x - y) <= tolerance;
}

/**
 * Compares two results { columns, rows }. `keys` is null to let the page pick them, or the column names to match on
 * (none: whole rows). Added rows are indices into `after`, removed ones into `before`.
 */
function compareResults(before, after, keys = null, tolerance = 0) {
  const result = { ...pairColumns(before.columns, after.columns), keys: [], asked: [], single: false, problem: "", same: 0, changed: [], added: [], removed: [], differences: [] };
  const { shared } = result;
  if (!shared.length) return result;
  result.single = keys === null && before.rows === 1 && after.rows === 1;   // one row each: they are the pair
  let chosen = result.single ? [] : keys === null ? suggestKeys(shared, before, after) : shared.filter(p => keys.includes(p.name));
  result.asked = chosen.map(p => p.name);   // kept when they fail, so that more columns can be added to them
  if (chosen.length) {
    const a = repeatedKeys(chosen.map(p => p.a), before.rows), b = repeatedKeys(chosen.map(p => p.b), after.rows);
    if (a || b) {
      result.problem = `${chosen.map(p => p.name).join(" + ")} does not pick out one row (repeats: ${a.toLocaleString()} in the pinned result, ${b.toLocaleString()} in this one), so whole rows are compared. Add another column to narrow it.`;
      chosen = [];
    }
  }
  result.keys = chosen;
  const matching = chosen.length || result.single;
  const on = matching ? chosen : shared;
  const left = on.map(p => p.a), right = on.map(p => p.b);
  const waiting = new Map();   // key -> pinned rows with it that have no partner yet
  for (let i = before.rows - 1; i >= 0; i--) {
    const key = rowKey(left, i), rows = waiting.get(key);
    if (rows) rows.push(i); else waiting.set(key, [i]);
  }
  const compared = matching ? shared.filter(p => !chosen.includes(p)) : [];
  const totals = compared.map(p => ({ pair: p, rows: 0, largest: null }));
  for (let j = 0; j < after.rows; j++) {
    const i = waiting.get(rowKey(right, j))?.pop();
    if (i === undefined) { result.added.push(j); continue; }
    const differs = [];
    for (let c = 0; c < compared.length; c++) {
      const x = compared[c].a.values[i], y = compared[c].b.values[j];
      if (sameValue(x, y, tolerance)) continue;
      differs.push(compared[c]);
      totals[c].rows++;
      if (compared[c].a.role === "numeric" && typeof x === "number" && typeof y === "number") totals[c].largest = Math.max(totals[c].largest ?? 0, Math.abs(y - x));
    }
    if (differs.length) result.changed.push({ i, j, differs });
    else result.same++;
  }
  for (const rows of waiting.values()) for (const i of rows) result.removed.push(i);
  result.removed.sort((a, b) => a - b);
  result.differences = totals.filter(t => t.rows);
  return result;
}

const countOf = (n, noun) => `${n.toLocaleString()} ${noun}${n === 1 ? "" : "s"}`;
const cellClass = c => c.role === "numeric" ? "num" : "";
const plainCell = (c, i) => `<td class="${cellClass(c)}">${esc(fmtCell(c.values[i], c.role, isZoned(c.type)))}</td>`;
/** A changed value at full precision, so that no two different values print alike. */
function fullValue(c, v) {
  if (v === null || v === undefined) return "(missing)";
  if (c.role === "date" && typeof v === "number") return exportDate(v, c.type);
  return v === "" ? "(empty)" : String(v);
}
function comparisonTable(title, total, columns, rows, open) {
  if (!total) return "";
  const head = columns.map(c => `<th class="${c.numeric ? "num" : ""}">${esc(c.name)}</th>`).join("");
  const body = rows.map(row => `<tr>${columns.map(c => c.cell(row)).join("")}</tr>`).join("");
  return `<details data-part="${title}"${open ? " open" : ""}><summary>${title} (${total.toLocaleString()})</summary><div class="table-wrap"><table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>` +
    (total > rows.length ? `<div class="table-meta">The first ${rows.length} of ${total.toLocaleString()}.</div>` : "") + `</details>`;
}
function comparisonTables(d, before, after) {
  const plain = columns => columns.map(c => ({ name: c.name, numeric: c.role === "numeric", cell: i => plainCell(c, i) }));
  const differing = d.differences.map(t => t.pair);
  const changed = [
    ...d.keys.map(p => ({ name: p.name, numeric: p.b.role === "numeric", cell: row => plainCell(p.b, row.j) })),
    ...differing.map(p => ({
      name: `${p.name}: pinned → now`, numeric: false,
      cell: row => row.differs.includes(p)
        ? `<td><span class="cmp-old">${esc(fullValue(p.a, p.a.values[row.i]))}</span> → <b>${esc(fullValue(p.b, p.b.values[row.j]))}</b></td>`
        : "<td></td>",
    })),
  ];
  return comparisonTable("Changed", d.changed.length, changed, d.changed.slice(0, COMPARE_ROWS), true) +
    comparisonTable("Added", d.added.length, plain(after.columns), d.added.slice(0, COMPARE_ROWS), !d.changed.length) +
    comparisonTable("Removed", d.removed.length, plain(before.columns), d.removed.slice(0, COMPARE_ROWS), !d.changed.length);
}
function comparisonHtml(d, before, after) {
  if (!d.shared.length) return "<div>The two results have no column name in common, so there is nothing to compare. Give the columns the same names (AS) in both queries.</div>";
  const identical = !d.changed.length && !d.added.length && !d.removed.length;
  const columnsDiffer = d.onlyBefore.length || d.onlyAfter.length;
  const summary = identical
    ? `<b>${columnsDiffer ? "The shared columns match" : "Identical"}:</b> all ${countOf(d.same, "row")}${d.tolerance ? ` (numbers within ${d.tolerance})` : ""}. Row order is not compared.`
    : `<b>${countOf(d.same, "row")} the same</b> · ${d.keys.length || d.single ? `${d.changed.length.toLocaleString()} changed · ` : ""}${d.added.length.toLocaleString()} added · ${d.removed.length.toLocaleString()} removed`;
  const notes = [];
  if (d.onlyBefore.length) notes.push(`Only in the pinned result, not compared: ${d.onlyBefore.join(", ")}.`);
  if (d.onlyAfter.length) notes.push(`Only in this result, not compared: ${d.onlyAfter.join(", ")}.`);
  const retyped = d.shared.filter(p => p.a.type !== p.b.type).map(p => `${p.name} (${p.a.type} → ${p.b.type})`);
  if (retyped.length) notes.push(`Type changed: ${retyped.join(", ")}.`);
  if (before.capped || after.capped) notes.push(`Only the first rows of a longer result are kept (at most ${MAX_RESULT_ROWS.toLocaleString()}, fewer for a wide result), so rows past them are not compared.`);
  if (d.problem) notes.push(d.problem);
  const names = d.asked;
  const chips = names.map(n => `<span class="ask-chip">${esc(n)}<button type="button" data-unkey="${esc(n)}" aria-label="Stop matching on ${esc(n)}" title="Remove">×</button></span>`).join("");
  const others = d.shared.filter(p => !names.includes(p.name)).map(p => `<option value="${esc(p.name)}">${esc(p.name)}</option>`).join("");
  const how = d.single ? "<span>One row on each side, compared with each other.</span>"
    : `<span>Match rows on:</span>${chips || "<span>whole rows (a changed row counts as one removed and one added)</span>"}` +
      `<select id="compare-add" aria-label="Add a column to match rows on"><option value="">Add a column…</option>${others}</select>` +
      (comparison.keys !== null ? `<button type="button" class="link" data-compare="auto">Let the page choose</button>` : "");
  const within = d.keys.length || d.single
    ? `<label class="cmp-line">Numbers count as the same within <input type="number" id="compare-tolerance" min="0" step="any" value="${comparison.tolerance}"></label>` : "";
  const byColumn = d.differences.length
    ? `<div class="table-meta">Differences by column: ${d.differences.map(t => `${esc(t.pair.name)} in ${countOf(t.rows, "row")}${t.largest === null ? "" : ` (largest ${esc(String(+t.largest.toPrecision(6)))})`}`).join(" · ")}</div>` : "";
  return `<div>${summary}</div>` + (notes.length ? `<ul class="cmp-notes">${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>` : "") +
    `<div class="cmp-line">${how}</div>${within}${byColumn}${comparisonTables(d, before, after)}`;
}

/** Draws the comparison of the last result with the pinned one, below the buttons. */
async function showComparison() {
  const box = $("compare"), pin = comparison.pin, now = lastResult, turn = ++comparison.turn;
  box.hidden = !pin;
  $("pin-result").textContent = pin ? "Pin this result instead" : "Pin result";
  if (!pin) { box.innerHTML = ""; return; }
  const head = `<div class="cmp-line"><span><b>Pinned result:</b> ${countOf(pin.rows, "row")} × ${countOf(pin.columns.length, "column")}, run ${esc(whenText(pin.at))}</span>` +
    `<button type="button" class="link" data-compare="query">Load its query</button><button type="button" class="link" data-compare="unpin">Unpin</button></div>` +
    (comparison.note ? `<div class="table-meta">${esc(comparison.note)}</div>` : "");
  if (!now || now.at === pin.at) {
    box.innerHTML = head + `<div class="table-meta">${now ? "This is the pinned result. Change the query or the data and run again to see what differs." : "Run a query to compare its result with this one."}</div>`;
    return;
  }
  box.innerHTML = head + `<div class="table-meta">Comparing…</div>`;
  await new Promise(resolve => setTimeout(resolve, 30));   // let the line show before a large comparison
  if (turn !== comparison.turn) return;
  try {
    const d = { ...compareResults(pin, now, comparison.keys, comparison.tolerance), tolerance: comparison.tolerance };
    box.innerHTML = head + comparisonHtml(d, pin, now);
    box.dataset.keys = JSON.stringify(d.asked);
  } catch (e) {
    box.innerHTML = head + `<div class="table-meta">The comparison did not work: ${esc(e.message)}</div>`;
  }
}

/** One operation on the browser's store for the pinned result. */
function pinStore(mode, work) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(`${SHORT_NAME}-pin-v1`, 1);
    open.onupgradeneeded = () => open.result.createObjectStore("pin");
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      try {
        const transaction = db.transaction("pin", mode), request = work(transaction.objectStore("pin"));
        transaction.oncomplete = () => { db.close(); resolve(request.result); };
        transaction.onabort = () => { db.close(); reject(transaction.error); };
      } catch (e) { db.close(); reject(e); }
    };
  });
}
async function pinResult() {
  if (!lastResult) return;
  comparison.pin = { ...lastResult };
  comparison.keys = null;
  comparison.note = "";
  showComparison();
  try { await pinStore("readwrite", store => store.put(comparison.pin, "result")); }
  catch (e) {
    comparison.note = "Kept only until the page is reloaded: the browser could not store it.";
    pinStore("readwrite", store => store.delete("result")).catch(() => {});   // not the one pinned before it
    showComparison();
  }
}
function unpinResult() {
  comparison.pin = null;
  showComparison();
  pinStore("readwrite", store => store.delete("result")).catch(() => {});
}

function startCompare() {
  $("pin-result").addEventListener("click", pinResult);
  const box = $("compare");
  box.addEventListener("click", e => {
    const button = e.target.closest("button"); if (!button) return;
    const action = button.dataset.compare;
    if (action === "unpin") unpinResult();
    else if (action === "query") loadQuery(comparison.pin.sql, "the pinned result's query");
    else if (action === "auto") { comparison.keys = null; showComparison(); }
    else if (button.dataset.unkey !== undefined) {
      comparison.keys = JSON.parse(box.dataset.keys).filter(n => n !== button.dataset.unkey);
      showComparison();
    }
  });
  box.addEventListener("change", e => {
    if (e.target.id === "compare-add" && e.target.value) {
      comparison.keys = [...JSON.parse(box.dataset.keys), e.target.value];
      showComparison();
    } else if (e.target.id === "compare-tolerance") {
      comparison.tolerance = Math.max(0, Number(e.target.value) || 0);
      showComparison();
    }
  });
  pinStore("readonly", store => store.get("result")).then(pin => {
    if (pin?.columns && !comparison.pin) { comparison.pin = pin; showComparison(); }
  }).catch(() => {});
}

