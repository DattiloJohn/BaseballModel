/* Draws the “Rows” view: a table that stays quick with millions of rows, because only the rows on screen are drawn. */
// ---------------------------------------------------------------- row order (Rows chart)
const ORDER_PREFERENCE = ["game_start", "start_time", "game_date", "date"];
/** The column that says when a row happened: a preferred date name, any date, then season, then a game id. */
function orderColumn() {
  const columns = meta().columns;
  const named = name => columns.find(c => c.name === name);
  for (const name of ORDER_PREFERENCE) { const c = named(name); if (c && c.role === "date") return c.name; }
  const anyDate = columns.find(c => c.role === "date" && !c.name.startsWith("_"));
  if (anyDate) return anyDate.name;
  for (const name of ["season", "season_x"]) { const c = named(name); if (c && c.role === "numeric") return c.name; }
  return null;
}
/** ``keep`` in the chosen order; ties and missing dates keep table order (missing last). */
function orderRows(keep, cols, order) {
  if (order === "table") return keep;
  const by = orderColumn(), sign = order === "newest" ? -1 : 1;
  if (!by) return order === "newest" ? [...keep].reverse() : keep;
  const v = cols[by];
  return [...keep].sort((a, b) => {
    const x = v[a], y = v[b];
    if (x === null || y === null) return x === y ? a - b : x === null ? 1 : -1;
    return x === y ? sign * (a - b) : sign * (x - y);
  });
}
function orderLabel(order) {
  if (order === "table") return "";
  const by = orderColumn();
  return ` · ${order === "newest" ? "newest" : "oldest"} first${by ? ` by ${by}` : ""}`;
}

// ---------------------------------------------------------------- virtual grid (Rows chart)
// Draws only the cells in view, so every row and every column of the widest tables scrolls smoothly.
// Row and header heights at 100% text (the stylesheet scales .grid-head by the same amount). Rows stop growing
// where a tall table would pass the height a browser can scroll through.
const GRID_ROW = 26, GRID_HEAD = 30, GRID_MAX_HEIGHT = 33_000_000;
const gridRow = count => Math.min(GRID_ROW * pageSettings.scale(), GRID_MAX_HEIGHT / Math.max(1, count));
let gridState = null;
function renderGrid(container, names, cols, rows) {
  const infos = names.map(n => columnInfo(n));
  const natural = names.map(n => Math.min(260, Math.max(76, 7.4 * n.length + 26)) * pageSettings.scale());
  container.innerHTML =
    `<div class="grid" tabindex="0" role="grid" aria-label="Rows of ${esc(state.table)}" aria-rowcount="${rows.length + 1}" aria-colcount="${names.length}">` +
    `<div class="grid-head"></div><div class="grid-body" style="height:${rows.length * gridRow(rows.length)}px"></div></div>`;
  const viewport = container.firstChild;
  viewport.style.setProperty("--grid-row", `${gridRow(rows.length)}px`);
  gridState = { viewport, head: viewport.firstChild, body: viewport.lastChild, names, infos, natural, cols, rows, frame: 0 };
  gridResized.disconnect();
  gridResized.observe(viewport);
  fitGrid(gridState);
  viewport.addEventListener("scroll", () => {
    if (gridState?.viewport === viewport && !gridState.frame) gridState.frame = requestAnimationFrame(drawGrid);
  });
  drawGrid();
}
/** Column widths for the grid's present width: their natural ones, stretched when those stop short of the edge. */
function fitGrid(g) {
  const stretch = Math.max(1, g.viewport.clientWidth / g.natural.reduce((a, b) => a + b, 0));
  g.widths = g.natural.map(w => Math.floor(w * stretch * 100) / 100);
  g.left = [0];
  for (const w of g.widths) g.left.push(g.left[g.left.length - 1] + w);
  g.head.style.width = g.body.style.width = `${g.left[g.left.length - 1]}px`;
}
function firstAtOrAfter(edges, x) {   // index of the last edge at or before x
  let lo = 0, hi = edges.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (edges[mid] <= x) lo = mid; else hi = mid - 1; }
  return lo;
}
function drawGrid() {
  const g = gridState;
  if (!g) return;
  g.frame = 0;
  const { viewport, names, infos, widths, left, cols, rows } = g;
  const top = viewport.scrollTop, x = viewport.scrollLeft;
  const height = viewport.clientHeight || 520, span = viewport.clientWidth || 800;
  const rowHeight = gridRow(rows.length);
  const r0 = Math.max(0, Math.floor((top - GRID_HEAD * pageSettings.scale()) / rowHeight) - 4);
  const r1 = Math.min(rows.length, Math.ceil((top + height) / rowHeight) + 4);
  const c0 = Math.max(0, firstAtOrAfter(left, x) - 1);
  const c1 = Math.min(names.length, firstAtOrAfter(left, x + span) + 2);
  const cell = (j, style, cls, text, extra = "") => `<div class="gc${cls}" style="left:${left[j]}px;width:${widths[j]}px;${style}"${extra}>${text}</div>`;
  let head = "", body = "";
  for (let j = c0; j < c1; j++) {
    const num = infos[j].role === "numeric" ? " num" : "";
    head += cell(j, "", ` gh${num}`, esc(names[j]), ` role="columnheader" data-col="${esc(names[j])}"`);
  }
  for (let r = r0; r < r1; r++) {
    const i = rows[r];
    for (let j = c0; j < c1; j++) {
      const info = infos[j];
      body += cell(j, `top:${r * rowHeight}px;`, info.role === "numeric" ? " num" : "", esc(fmtCell(cols[names[j]][i], info.role, isZoned(info.type))));
    }
  }
  g.head.innerHTML = head;
  g.body.innerHTML = body;
}
// Fires when the grid is first shown and whenever its size changes after that.
const gridResized = new ResizeObserver(() => {
  if (!gridState || !gridState.viewport.isConnected) return;
  fitGrid(gridState);
  if (!gridState.frame) gridState.frame = requestAnimationFrame(drawGrid);
});

function short(n) { return n.length > 18 ? n.slice(0, 16) + "…" : n; }
function fmtCell(v, role, zoned = false) {
  if (v === null) return "";
  if (role === "date") {
    const iso = new Date(v).toISOString();
    if (iso.endsWith("T00:00:00.000Z") && !zoned) return iso.slice(0, 10);
    return `${iso.slice(0, 10)} ${iso.slice(11, iso.endsWith(":00.000Z") ? 16 : 19)}${zoned ? " ET" : ""}`;
  }
  if (typeof v === "number") {
    if (Number.isInteger(v)) return String(v);
    return Math.abs(v) >= 1 ? String(+v.toFixed(6)) : String(+v.toPrecision(8));   // keep every integer digit
  }
  return v;
}
function fmtSqlNum(v) { return Number.isInteger(v) ? String(v) : String(+v.toPrecision(10)); }

