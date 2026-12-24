/* “Join tables and add calculated columns” on the Explorer tab: combines tables into a new one to chart. */
// ---------------------------------------------------------------- data models: joins and calculated columns
// A model is a base table, up to three joins and up to eight calculated columns. It becomes a table of its own,
// "model.<name>", that every chart, filter and export reads like any other: DuckDB runs its SQL once, and the chart
// SQL wraps that same query, so the numbers can be reproduced in the warehouse.
// model:begin
const tableRef = table => { const [schema, base] = table.split("."); return `${schema}.${q(base)}`; };
/** The model's query and, for each column it returns, where it came from. `columnsOf(table)` lists a table's columns. */
function modelSql(spec, columnsOf) {
  const used = new Set(), origin = [], expression = new Map(), select = ["t.*"];
  const add = (name, table, source, sql) => { used.add(name.toLowerCase()); origin.push({ name, table, source }); expression.set(name, sql); };
  for (const name of columnsOf(spec.base)) add(name, spec.base, name, `t.${q(name)}`);
  const joins = spec.joins.map((join, i) => {
    const alias = `j${i + 1}`, short = join.table.split(".")[1];
    const on = join.on.map(([left, right]) => `${expression.get(left)} = ${alias}.${q(right)}`).join(" AND ");
    for (const source of join.columns) {
      let name = used.has(source.toLowerCase()) ? `${short}_${source}` : source;
      for (let k = 2; used.has(name.toLowerCase()); k++) name = `${short}_${source}_${k}`;
      add(name, join.table, source, `${alias}.${q(source)}`);
      select.push(name === source ? `${alias}.${q(source)}` : `${alias}.${q(source)} AS ${q(name)}`);
    }
    return `${join.how === "inner" ? "INNER" : "LEFT"} JOIN ${tableRef(join.table)} AS ${alias} ON ${on}`;
  });
  const from = `FROM ${tableRef(spec.base)} AS t${joins.map(j => `\n${j}`).join("")}`;
  let sql = `SELECT ${select.join(", ")}\n${from}`;
  // the closing bracket starts a line, so a trailing -- comment in an expression cannot swallow it
  if (spec.calcs.length) sql = `SELECT m.*, ${spec.calcs.map(c => `(${c.expr}\n) AS ${q(c.name)}`).join(", ")}\nFROM (\n${sql}\n) AS m`;
  return { sql, from, origin };
}
/** Why `spec` cannot be built, or "". */
function modelProblem(spec, columnsOf) {
  if (!/^[A-Za-z][A-Za-z0-9_ ]{0,39}$/.test(spec.name)) return "Name the model with letters, numbers, spaces and underscores, starting with a letter.";
  if (!spec.joins.length && !spec.calcs.length) return "Add a join or a calculated column first.";
  for (const [i, join] of spec.joins.entries()) {
    if (!join.table) return `Join ${i + 1}: pick a table.`;
    if (!join.on.length || join.on.some(([l, r]) => !l || !r)) return `Join ${i + 1}: pick the columns that match the two tables.`;
    if (!join.columns.length) return `Join ${i + 1}: pick at least one column to add.`;
  }
  const available = new Set(columnsOf(spec.base));
  for (const [i, join] of spec.joins.entries()) {
    if (join.on.some(([left]) => !available.has(left))) return `Join ${i + 1}: match on a column of ${spec.base} or one an earlier join adds.`;
    for (const o of modelSql({ ...spec, joins: spec.joins.slice(0, i + 1), calcs: [] }, columnsOf).origin) available.add(o.name);
  }
  const taken = new Set([...available].map(name => name.toLowerCase()));
  for (const c of spec.calcs) {
    if (!c.name.trim() || !c.expr.trim()) return "Each calculated column needs a name and an expression.";
    if (taken.has(c.name.trim().toLowerCase())) return `There is already a column called ${c.name.trim()}.`;
    if (c.expr.includes(";")) return `${c.name}: write one expression, without a semicolon.`;
    taken.add(c.name.trim().toLowerCase());
  }
  return "";
}
/** The columns two tables are most likely to be matched on: the game, then the player, then the team, else a shared id, else nothing. */
function likelyKeys(leftColumns, rightColumns) {
  const plain = name => name.replace(/_/g, "").toLowerCase(), right = new Map(rightColumns.map(n => [plain(n), n])), shared = leftColumns.filter(n => right.has(plain(n)));
  const best = ["gameid", "gamepk", "playerid", "teamid", "team"].map(k => shared.find(n => plain(n) === k)).find(Boolean) || shared.find(n => /(_id|_pk|Id|Pk)$/.test(n));
  return best ? [[best, right.get(plain(best))]] : [["", ""]];
}
// model:end

const MAX_JOINS = 3, MAX_CALCS = 8, AUTO_COLUMNS = 40;
const columnNames = table => TABLES.get(table).columns.map(c => c.name);
const modelSources = spec => [spec.base, ...spec.joins.map(j => j.table)];
// a calculated column may query a table the model does not join
const modelTables = (spec, sql) => [...new Set([...modelSources(spec), ...referencedTables(sql)])];
const materialized = new Map();   // model table -> { sql, temp: its DuckDB temp table, made: fills it }
let tempTables = 0;

const counts = async (conn, sql) => { const r = await conn.query(sql); return r.schema.fields.map((_, i) => Number(r.getChildAt(i).get(0))); };
/** Runs a model's query once into a temp table: every column then comes from the same rows in the same order. */
function materialize(meta) {
  let entry = materialized.get(meta.table);
  if (!entry || entry.sql !== meta.sql) {
    const temp = `model_${++tempTables}`;
    const made = (async () => {
      await ensureTables(modelTables(meta.spec, meta.sql));
      const { conn } = await duckdb();
      const [rows] = await counts(conn, `SELECT count(*) FROM (\n${meta.sql}\n) AS result`);
      if (rows > keptRows(meta.columns.length)) throw new Error(`${meta.spec.name} has ${rows.toLocaleString()} rows; a model of ${meta.columns.length} columns can hold at most ${keptRows(meta.columns.length).toLocaleString()}. Start from a smaller table, or use the Data tab to filter or aggregate first.`);
      await conn.query(`CREATE OR REPLACE TEMP TABLE ${temp} AS ${meta.sql}`);
      meta.rows = rows;
      return temp;
    })();
    materialized.set(meta.table, entry = { sql: meta.sql, temp, made });
    made.catch(() => materialized.delete(meta.table));
  }
  return entry.made;
}
async function loadModelColumns(meta, names) {
  const key = n => `${meta.table}|${n}`, missing = names.filter(n => !columnCache.has(key(n)));
  if (missing.length) {
    const temp = await materialize(meta);
    const { conn } = await duckdb();
    const types = new Map((await conn.query(`DESCRIBE ${temp}`)).toArray().map(r => [String(r.column_name), String(r.column_type)]));
    const table = await conn.query(`SELECT ${missing.map(n => castFor(n, types.get(n))).join(", ")} FROM ${temp}`);
    for (const c of resultColumns(table.schema, table.batches, missing.map(n => [n, types.get(n)]))) columnCache.set(key(c.name), c.values);
  }
  return Object.fromEntries(names.map(n => [n, columnCache.get(key(n))]));
}

/** What each join did to the rows: repeats (one row matching several) and rows with no match. */
async function joinWarnings(conn, spec) {
  const warnings = [], [base] = await counts(conn, `SELECT count(*) FROM ${tableRef(spec.base)}`);
  let before = base;
  for (const [i, join] of spec.joins.entries()) {
    if (join.on.some(([l]) => /date/i.test(l)) && !join.on.some(([l]) => /^game_?(id|pk)$/i.test(l)))
      warnings.push(`${join.table} is matched on a date: every game that day gets the same rows. Match on the game's id where you can.`);
    // this join as a left join, after the earlier ones as they are: rows grow only by repeats, and a blank key is no match
    const { from } = modelSql({ ...spec, joins: [...spec.joins.slice(0, i), { ...join, how: "left" }], calcs: [] }, columnNames);
    const [rows, unmatched] = await counts(conn, `SELECT count(*), count(*) FILTER (WHERE j${i + 1}.${q(join.on[0][1])} IS NULL) ${from}`);
    if (rows > before) warnings.push(`${join.table} matches several rows to one, which adds ${(rows - before).toLocaleString()} repeated rows: values then count more than once in sums and averages.`);
    if (unmatched) warnings.push(`${unmatched.toLocaleString()} rows have no match in ${join.table}: ${join.how === "inner" ? "they are left out" : "its columns are blank for them"}.`);
    before = join.how === "inner" ? rows - unmatched : rows;
  }
  return { base, warnings };
}

function storeModels() {
  const list = [...TABLES.values()].filter(t => t.spec).concat(dormantModels.filter(m => !TABLES.has(m.table)));
  try { localStorage.setItem(MODELS_KEY, JSON.stringify(list)); } catch (e) { /* storage full or blocked: the model lasts until the page closes */ }
}
function forgetModel(table) {
  const temp = materialized.get(table)?.temp;
  materialized.delete(table);
  if (temp) duckdb().then(({ conn }) => conn.query(`DROP TABLE IF EXISTS ${temp}`)).catch(() => {});
  for (const key of [...columnCache.keys()]) if (key.startsWith(`${table}|`)) columnCache.delete(key);
}
async function buildModel(spec) {
  const problem = modelProblem(spec, columnNames);
  if (problem) throw new Error(problem);
  spec = { ...spec, name: spec.name.trim(), calcs: spec.calcs.map(c => ({ name: c.name.trim(), expr: c.expr.trim() })) };
  const { sql, from: joined, origin } = modelSql(spec, columnNames);
  await ensureTables(modelTables(spec, sql));
  const { conn } = await duckdb();
  const described = (await conn.query(`DESCRIBE\n${sql}`)).toArray().map(r => [String(r.column_name), String(r.column_type)]);
  if (described.length !== origin.length + spec.calcs.length) throw new Error("Each calculated column must be a single expression.");
  const nested = described.slice(origin.length).find(([, type]) => /\[|^(STRUCT|MAP|UNION)/.test(type));
  if (nested) throw new Error(`${nested[0]} is a ${nested[1]}: a calculated column must give one value per row, not a list or a record.`);
  if (spec.calcs.length && (await counts(conn, `SELECT count(*) FROM (\n${sql}\n) AS result`))[0] !== (await counts(conn, `SELECT count(*) ${joined}`))[0]) {
    throw new Error("A calculated column changes the number of rows (unnest does): write one value per row.");
  }
  const sourceOf = new Map(origin.map(o => [o.name, o]));
  const columns = described.map(([name, type]) => {
    const o = sourceOf.get(name), calc = spec.calcs.find(c => c.name === name);
    const source = o && TABLES.get(o.table).columns.find(c => c.name === o.source);
    return { name, type, role: duckRole(type), definition: calc ? `Calculated: ${calc.expr}` : source ? `From ${o.table}: ${source.definition || "no description yet"}` : "" };
  });
  const table = `model.${spec.name}`;
  const meta = { table, schema: "model", rows: 0, bytes: 0, files: [], sql, spec, columns };
  forgetModel(table);
  await materialize(meta);
  const report = await joinWarnings(conn, spec);
  TABLES.set(table, meta);
  storeModels();
  return { table, rows: meta.rows, ...report };
}

// -------- the card that edits a model
let modelDraft = null;
const emptyDraft = base => ({ name: `${base.split(".")[1]} plus`.slice(0, 40), base, joins: [], calcs: [] });
/** The draft follows the table picker: a model opens its own definition, a plain table a fresh one. */
function syncDraft() {
  const m = meta();
  const base = m.spec ? m.spec.base : state.table;
  if (m.spec) { if (modelDraft?.table !== m.table) modelDraft = { ...structuredClone(m.spec), table: m.table }; }
  else if (!modelDraft || modelDraft.base !== base || modelDraft.table) modelDraft = emptyDraft(base);
}
const optionList = (values, chosen, blank) => (blank ? `<option value="">${blank}</option>` : "") + values.map(v => `<option value="${esc(v)}"${v === chosen ? " selected" : ""}>${esc(v)}</option>`).join("");
const joinableTables = () => [...TABLES.values()].filter(t => !t.sql && !t.spec).map(t => t.table).sort();

function renderModelCard() {
  const card = $("model-card");
  if (!card.open) return;
  const m = meta(), body = $("model-body");
  if (m.table === QUERY_TABLE) { body.innerHTML = `<p class="table-meta">A query result already is your own SQL: write the join or the column there. Pick a warehouse table to use this card.</p>`; return; }
  syncDraft();
  const d = modelDraft;
  const leftColumns = before => [...columnNames(d.base), ...(d.joins.slice(0, before).some(j => j.table) ? modelSql({ ...d, joins: d.joins.slice(0, before).filter(j => j.table), calcs: [] }, columnNames).origin.slice(columnNames(d.base).length).map(o => o.name) : [])];
  const joins = d.joins.map((join, i) => {
    const right = join.table ? columnNames(join.table) : [], left = leftColumns(i);
    const keys = join.on.map(([l, r], k) => `<div class="row model-key"><select data-join="${i}" data-key="${k}" data-side="0" aria-label="Column of the base table">${optionList(left, l, "Column here…")}</select><span>=</span>` +
      `<select data-join="${i}" data-key="${k}" data-side="1" aria-label="Column of the joined table">${optionList(right, r, "Column there…")}</select>` +
      (join.on.length > 1 ? `<button type="button" class="link" data-drop-key="${i}:${k}">Remove</button>` : "") + `</div>`).join("");
    return `<fieldset class="model-part"><legend>Join ${i + 1}</legend>
      <div class="row model-head"><select data-join="${i}" data-set="table" aria-label="Table to join">${optionList(joinableTables(), join.table, "Pick a table…")}</select>
      <select data-join="${i}" data-set="how" aria-label="Rows to keep"><option value="left"${join.how === "left" ? " selected" : ""}>Keep every row</option><option value="inner"${join.how === "inner" ? " selected" : ""}>Only rows that match</option></select>
      <button type="button" class="link" data-drop-join="${i}">Remove join</button></div>
      ${join.table ? `<div class="table-meta">Match where</div>${keys}<button type="button" class="link" data-add-key="${i}">Match on another column too</button>
      <label class="field">Columns to add (${join.columns.length} of ${right.length}; ⌘ or Ctrl click for several)<select multiple size="6" data-join="${i}" data-set="columns">${right.map(n => `<option value="${esc(n)}"${join.columns.includes(n) ? " selected" : ""}>${esc(n)}</option>`).join("")}</select></label>` : ""}</fieldset>`;
  }).join("");
  const calcs = d.calcs.map((c, i) => `<div class="row model-calc"><input type="text" data-calc="${i}" data-set="name" placeholder="New column name" aria-label="Column name" value="${esc(c.name)}" autocomplete="off">
    <input type="text" class="model-expr" data-calc="${i}" data-set="expr" placeholder="home_score - away_score" aria-label="Expression" value="${esc(c.expr)}" autocomplete="off" spellcheck="false">
    <button type="button" class="link" data-drop-calc="${i}">Remove</button></div>`).join("");
  body.innerHTML = `<p class="table-meta">Start from <code>${esc(d.base)}</code> (pick another in Table), join up to ${MAX_JOINS} tables to it and add columns computed from the others. The result is a new table under <b>your data models</b>.</p>
    <label class="field model-name">Model name<input type="text" id="model-name" value="${esc(d.name)}" autocomplete="off"></label>
    ${joins}
    ${d.calcs.length ? `<div class="table-meta">Calculated columns: any DuckDB expression over the columns above, such as <code>home_score - away_score</code> or <code>CASE WHEN home_score > away_score THEN 'home' ELSE 'away' END</code>. A later one can use an earlier one.</div>${calcs}` : ""}
    <div class="row model-actions">
      <button type="button" class="ghost" data-add-join${d.joins.length >= MAX_JOINS ? " disabled" : ""}>Join a table</button>
      <button type="button" class="ghost" data-add-calc${d.calcs.length >= MAX_CALCS ? " disabled" : ""}>Add calculated column</button>
      <button type="button" class="ghost" data-build>Build and chart</button>
      ${m.spec ? `<button type="button" class="link" data-delete-model>Delete this model</button>` : ""}
    </div>`;
}
const modelStatus = (lines, error = false) => { const s = $("model-status"); s.classList.toggle("error", error); s.innerHTML = lines.map(l => `<div>${esc(l)}</div>`).join(""); };

function useTable(table) {
  state.table = table;
  state.filters = state.filters.filter(f => columnInfo(f.column));
  renderControls(); render();
}
$("model-card").addEventListener("toggle", renderModelCard);
$("model-body").addEventListener("input", e => {
  const t = e.target;
  if (t.id === "model-name") modelDraft.name = t.value;
  else if (t.dataset.calc !== undefined) modelDraft.calcs[t.dataset.calc][t.dataset.set] = t.value;
});
$("model-body").addEventListener("change", e => {
  const t = e.target;
  if (t.dataset.join === undefined) return;
  const join = modelDraft.joins[t.dataset.join];
  if (t.dataset.side !== undefined) join.on[t.dataset.key][t.dataset.side] = t.value;
  else if (t.dataset.set === "columns") join.columns = [...t.selectedOptions].map(o => o.value);
  else if (t.dataset.set === "how") join.how = t.value;
  else {
    join.table = t.value;
    const right = t.value ? columnNames(t.value) : [];
    join.on = likelyKeys(columnNames(modelDraft.base), right);
    const keyed = new Set(join.on.map(([, r]) => r));
    join.columns = right.filter(n => !keyed.has(n)).length <= AUTO_COLUMNS ? right.filter(n => !keyed.has(n)) : [];
  }
  renderModelCard();
});
$("model-body").addEventListener("click", async e => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = modelDraft;
  if ("addJoin" in b.dataset) d.joins.push({ table: "", how: "left", on: [["", ""]], columns: [] });
  else if ("addCalc" in b.dataset) d.calcs.push({ name: "", expr: "" });
  else if (b.dataset.dropJoin !== undefined) d.joins.splice(Number(b.dataset.dropJoin), 1);
  else if (b.dataset.dropCalc !== undefined) d.calcs.splice(Number(b.dataset.dropCalc), 1);
  else if (b.dataset.addKey !== undefined) d.joins[b.dataset.addKey].on.push(["", ""]);
  else if (b.dataset.dropKey !== undefined) { const [i, k] = b.dataset.dropKey.split(":").map(Number); d.joins[i].on.splice(k, 1); }
  else if ("deleteModel" in b.dataset) {
    const gone = state.table;
    TABLES.delete(gone); forgetModel(gone); storeModels(); modelDraft = null;
    useTable(d.base); renderModelCard(); renderBoard(); modelStatus([`Deleted ${gone}.`]);
    return;
  } else if ("build" in b.dataset) {
    b.disabled = true;
    modelStatus([duck ? "Building…" : "Starting DuckDB (the first run downloads its engine, about 35 MB)…"]);
    try {
      const taken = `model.${d.name.trim()}`;
      if (d.table !== taken && [...TABLES.keys()].some(name => name.toLowerCase() === taken.toLowerCase())) throw new Error(`There is already a model called ${d.name.trim()}: pick it in Table to change it, or use another name.`);
      const { table: built, rows, base, warnings } = await buildModel({ name: d.name, base: d.base, joins: d.joins, calcs: d.calcs });
      modelDraft = null;
      useTable(built); renderModelCard(); renderBoard();
      modelStatus([`${built}: ${rows.toLocaleString()} rows; the base table has ${base.toLocaleString()}.`, ...warnings]);
    } catch (error) {
      b.disabled = false;
      modelStatus([errorText(error.message || String(error))], true);
    }
    return;
  } else return;
  renderModelCard();
});

// Hover a column name (summary, rows, correlation grid, query result) to read its definition.
const tip = Object.assign(document.createElement("div"), { id: "tip", hidden: true });
tip.setAttribute("role", "tooltip");
document.body.append(tip);
function placeTip(e) {
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = e.clientX + pad, y = e.clientY + pad;
  if (x + w > innerWidth - 8) x = e.clientX - w - pad;
  if (y + h > innerHeight - 8) y = e.clientY - h - pad;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}
/** A column's description; the page's own calculated columns have theirs, unless the table has a column of that name. */
function hoverText(name, table) {
  return TABLES.get(table)?.columns.some(c => c.name === name) ? defOf(name, table) : PSEUDO_COLUMNS[name]?.definition;
}
document.addEventListener("mouseover", e => {
  if (e.target.closest("#ask-help")) { showAskHelp(); placeTip(e); return; }
  const el = e.target.closest("[data-col]");
  const definition = el ? hoverText(el.dataset.col, el.dataset.table || state.table) : "";
  if (!el) { tip.hidden = true; return; }
  tip.innerHTML = `<b>${esc(el.dataset.col)}</b><br>${esc(definition || "No description yet: add one in column_descriptions.csv.")}`;
  tip.hidden = false;
  placeTip(e);
});
document.addEventListener("mousemove", e => { if (!tip.hidden) placeTip(e); });
document.addEventListener("scroll", () => { tip.hidden = true; }, true);

