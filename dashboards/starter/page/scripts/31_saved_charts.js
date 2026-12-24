/* Saves charts under a name and shows several of them together on the chart board. */
// -------- presets
/** One-click starting points for the table on show, made from the kinds of columns it has. */
function presetsFor(table) {
  const columns = TABLES.get(table).columns;
  const FLAG_LIKE = /^(is|has|no|was)_|flag|status|^era_|code$/i;   // yes/no and code columns make poor first charts
  const measures = columns.filter(c => c.role === "numeric" && !ID_PATTERN.test(c.name) && !TIME_PATTERN.test(c.name) && !FLAG_LIKE.test(c.name));
  const season = columns.find(c => c.role === "numeric" && /^(season|game_year|year)$/i.test(c.name));
  const category = columns.find(c => c.role === "category" && !/date|time|_id$|^id|name|raw|key|code|desc|note/i.test(c.name));
  const generic = [];
  if (measures[0]) generic.push({ label: `Distribution of ${measures[0].name}`, chart: "histogram", fields: { x: measures[0].name, bins: 40 } });
  if (measures[0] && season) generic.push({ label: `${measures[0].name} by ${season.name} (mean, 95% interval)`, chart: "line", fields: { x: season.name, y: measures[0].name, agg: "mean" } });
  if (season) generic.push({ label: `Rows per ${season.name}`, chart: "line", fields: { x: season.name, agg: "count" } });
  if (measures[1]) generic.push({ label: `${measures[1].name} against ${measures[0].name}`, chart: "scatter", fields: { x: measures[0].name, y: measures[1].name } });
  if (category) generic.push({ label: `Rows by ${category.name}`, chart: "bar", fields: { x: category.name, agg: "count" } });
  if (measures.length >= 3) generic.push({ label: "Correlation of the first number columns", chart: "corr", fields: {} });
  return generic.filter(p => CHARTS[p.chart]);   // a chart taken off the menu is not suggested
}
function renderPresets() {
  const list = presetsFor(state.table);
  $("presets").hidden = !list.length;
  $("presets").innerHTML = `<option value="">Start from a preset…</option>` + list.map((p, i) => `<option value="${i}">${esc(p.label)}</option>`).join("");
}
$("presets").addEventListener("change", e => {
  const preset = presetsFor(state.table)[Number(e.target.value)];
  e.target.value = "";
  if (!preset) return;
  state.chart = preset.chart;
  const cleared = Object.fromEntries(CHARTS[preset.chart].fields.filter(f => f.kind === "column" && f.optional).map(f => [f.id, ""]));   // an optional column left over from the last chart would sneak in
  state.fields = { ...state.fields, ...cleared, ...preset.fields, group: [] };
  state.filters = [];
  state.opts = { ...OPT_DEFAULTS, ...(preset.opts || {}) };
  renderControls(); render();
});

// -------- saved charts and the board
// A saved chart is its spec and a name; the list is shared like saved queries (the store's "saved-charts"). The ones
// marked "on the board" are drawn in a grid under the chart. With "link" on, brushing one card filters the others that
// read the same table (a card ignores its own brush); cards of other tables are not touched.
const board = { cards: new Map(), brushes: new Map(), removed: null };
const boardNote = html => { $("board-note").innerHTML = html; };
const describeBrush = list => list.map(f => `${esc(f.column)} ${esc(String(f.min))}–${esc(String(f.max))}`).join(", ");

function renderBoardList() {
  const list = localCharts().sort((a, b) => a.name.localeCompare(b.name));
  $("board-list").innerHTML = list.length
    ? list.map(e => `<div class="saved-row" data-name="${esc(e.name)}"><label class="check"><input type="checkbox" data-shown${e.shown ? " checked" : ""} aria-label="Show ${esc(e.name)} on the board"><b>${esc(e.name)}</b></label>` +
      `<span class="table-meta">${esc(e.spec.table)} · ${esc(CHARTS[e.spec.chart]?.label || e.spec.chart)}</span>` +
      `<button type="button" class="ghost" data-open>Open</button><button type="button" class="ghost" data-delete>Delete</button></div>`).join("")
    : `<p class="table-meta">No saved charts yet: set up a chart above, name it here and save it.</p>`;
}

function describeFilters(list) { return list.length ? ` · linked filters: ${describeBrush(list)}` : ""; }
/** Every card of the board keeps the columns it drew, so together they stay within what the page can hold. */
function admitCard(card, table, names) {
  card.cells = new Map(names.map(n => [`${table.table}|${n}`, table.rows]));
  const held = new Map([...board.cards.values()].flatMap(c => [...(c.cells || [])]));   // a column two cards draw is held once
  if ([...held.values()].reduce((sum, rows) => sum + rows, 0) <= CELL_BUDGET) return;
  card.cells = null;
  throw new ChartMessage("the other charts on the board already hold as many values as the page can. Hide one to show this.");
}
async function drawCard(card) {
  const spec = structuredClone(card.entry.spec), table = spec.table;
  spec.opts = { ...spec.opts, facet: "", playBy: "" };   // a card is one chart
  const linked = $("board-link").checked
    ? [...board.cards.values()].filter(c => c !== card && c.entry.spec.table === table).flatMap(c => board.brushes.get(c.entry.name) || [])
    : [];
  const token_ = ++card.token, own = board.brushes.get(card.entry.name) || [];
  try {
    const out = await drawSpec(spec, card.surf, { extraFilters: linked, admit: (held, names) => admitCard(card, held, names) });
    if (token_ !== card.token) { if (card.removed) disposeSurface(card.surf); return; }   // a removed card's late chart is destroyed
    card.foot.innerHTML = `${esc(out.note || "")}${describeFilters(linked)}` + (own.length ? ` · brushed here: ${describeBrush(own)} <button type="button" class="link" data-clear>clear</button>` : "");
  } catch (e) {
    if (token_ !== card.token) return;
    disposeSurface(card.surf); card.surf.box.hidden = true; card.surf.heat.hidden = true;
    card.foot.textContent = `No chart: ${e.message || e}`;
  }
}
const drawBoard = table => { for (const card of board.cards.values()) if (!table || card.entry.spec.table === table) drawCard(card); };

function makeCard(entry) {
  const figure = document.createElement("figure"), caption = document.createElement("figcaption");
  caption.innerHTML = `<span>${esc(entry.name)}</span><small><button type="button" class="link" data-card-open>Open</button> · <button type="button" class="link" data-card-hide>Hide</button></small>`;
  figure.append(caption); figure.dataset.name = entry.name;
  const surf = makeSurface(figure, "board-box"), foot = document.createElement("div");
  foot.className = "table-meta"; figure.append(foot);
  $("board-grid").append(figure);
  const card = { entry, figure, surf, foot, token: 0 };
  attachBrush(surf.canvas, () => surf.chart, found => {
    if (!$("board-link").checked) { boardNote("Turn on “Link cards on the same table” to filter the other cards by brushing."); drawCard(card); return; }
    const list = board.brushes.get(entry.name) || [];
    applyBrushFilters(list, found);
    board.brushes.set(entry.name, list);
    drawBoard(entry.spec.table);
  });
  return card;
}
function renderBoard() {
  for (const card of board.cards.values()) { card.removed = true; card.token++; disposeSurface(card.surf); card.figure.remove(); }   // a draw still in flight finds its card removed
  board.cards.clear();
  const shown = localCharts().filter(e => e.shown && TABLES.has(e.spec.table) && CHARTS[e.spec.chart]).sort((a, b) => a.name.localeCompare(b.name));
  for (const name of [...board.brushes.keys()]) if (!shown.some(e => e.name === name)) board.brushes.delete(name);
  for (const entry of shown) board.cards.set(entry.name, makeCard(entry));
  $("board-grid").hidden = !shown.length;
  drawBoard();
}
function openChart(spec) {
  if (!TABLES.has(spec.table) || !CHARTS[spec.chart]) {   // saved against a snapshot or a chart type this page no longer has
    boardNote(`Cannot open this chart: ${TABLES.has(spec.table) ? `there is no “${esc(String(spec.chart))}” chart type` : `${esc(String(spec.table))} is not in this snapshot`}.`);
    return false;
  }
  const gone = missingColumns(spec);
  if (gone.length) {
    boardNote(`Cannot open this chart: ${esc(String(gone[0]))} is no longer a column of ${esc(spec.table)}.`);
    return false;
  }
  Object.assign(state, { filters: [] }, structuredClone(spec));
  state.opts = { ...OPT_DEFAULTS, ...(spec.opts || {}) };
  for (const id of COLUMN_OPTIONS) if (state.opts[id] && !columnInfo(state.opts[id])) state.opts[id] = "";   // left over, and the column is gone
  renderControls(); render();
  return true;
}
const BOARD_FULL = "Not saved: this browser’s storage is full. Delete a saved chart or clear the query history.";
function setShown(name, shown) {
  if (!writeCharts(localCharts().map(e => (e.name === name ? { ...e, shown } : e)))) boardNote(BOARD_FULL);
  renderBoardList(); renderBoard();
}
function startBoard() {
  renderBoardList(); renderBoard();
  addEventListener("storage", e => { if (e.key === CHARTS_KEY) { renderBoardList(); renderBoard(); } });
  $("board-save").addEventListener("click", () => {
    const name = $("board-name").value.trim();
    if (!name) { boardNote("Type a name first."); return; }
    const list = localCharts(), had = list.some(e => e.name === name);
    const stored = writeCharts([...list.filter(e => e.name !== name), { name, spec: specOf(), shown: true, at: new Date().toISOString() }]);
    boardNote(!stored ? BOARD_FULL : had ? `Replaced “${esc(name)}”.` : `Saved “${esc(name)}” and put it on the board.`);
    renderBoardList(); renderBoard();
  });
  $("board-link").addEventListener("change", () => { if (!$("board-link").checked) board.brushes.clear(); drawBoard(); });
  $("board-list").addEventListener("change", e => { const row = e.target.closest(".saved-row"); if (row && e.target.matches("[data-shown]")) setShown(row.dataset.name, e.target.checked); });
  $("board-list").addEventListener("click", e => {
    const row = e.target.closest(".saved-row"); if (!row) return;
    const name = row.dataset.name, entry = localCharts().find(x => x.name === name);
    if (!entry) return;
    if (e.target.matches("[data-open]")) { if (openChart(entry.spec)) $("board-name").value = name; }   // a chart that cannot open must not be saved over by its name
    else if (e.target.matches("[data-delete]")) {
      board.removed = entry;
      const stored = writeCharts(localCharts().filter(x => x.name !== name));
      boardNote(stored ? `Deleted “${esc(name)}”. <button type="button" class="link" data-undo>Undo</button>` : "Not deleted: this browser’s storage is full.");
      renderBoardList(); renderBoard();
    }
  });
  $("board-note").addEventListener("click", e => {
    if (!e.target.matches("[data-undo]") || !board.removed) return;
    const back = board.removed; board.removed = null;
    const taken = localCharts().some(x => x.name === back.name);
    const stored = taken || writeCharts([...localCharts(), back], "restore");
    if (!stored) board.removed = back;
    const newer = `“${esc(back.name)}” has been saved again: the newer one stays.`;
    boardNote(!stored ? BOARD_FULL : taken ? newer : `Put back “${esc(back.name)}”.`);
    if (stored && !taken) noteIfNewer(localCharts, back, () => boardNote(newer));
    renderBoardList(); renderBoard();
  });
  $("board-grid").addEventListener("click", e => {
    const figure = e.target.closest("figure"); if (!figure) return;
    const name = figure.dataset.name, entry = localCharts().find(x => x.name === name);
    if (e.target.matches("[data-card-open]") && entry) {
      if (openChart(entry.spec)) { $("board-name").value = name; window.scrollTo({ top: $("chart-card").offsetTop - 12, behavior: "smooth" }); }
      else $("board-note").scrollIntoView({ block: "center", behavior: "smooth" });   // the reason it did not open
    }
    else if (e.target.matches("[data-card-hide]")) setShown(name, false);
    else if (e.target.matches("[data-clear]")) { board.brushes.delete(name); drawBoard(entry?.spec.table); }
  });
}

