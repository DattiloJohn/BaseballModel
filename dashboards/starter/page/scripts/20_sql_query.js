/* Runs the SQL typed on the Data tab. The database engine (DuckDB) runs inside the browser,
   so a query reads the page's copy of the data and can never change your database. */
// ---------------------------------------------------------------- SQL query (DuckDB-WASM)
const DUCKDB_WASM = "https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@1.32.0/+esm";
const MAX_RESULT_ROWS = 1000000;   // rows kept for charting
const MAX_RESULT_VALUES = 40000000;   // and values (rows × columns): a wide table at 1M rows can take gigabytes
/** Rows of a result kept: 1,000,000, or fewer for a wide result so it stays under MAX_RESULT_VALUES. */
const keptRows = columnCount => Math.min(MAX_RESULT_ROWS, Math.max(1000, Math.floor(MAX_RESULT_VALUES / Math.max(columnCount, 1))));
const RESULT_TABLE_ROWS = 200;     // rows shown under the editor
const QUERY_KEY = `${SHORT_NAME}-query-v1`;
const DEFAULT_QUERY = SETTINGS.first_query || `-- The first 100 rows of one table\nSELECT *\nFROM ${EXAMPLE_TABLE}\nLIMIT 100;`;
let duck = null;
const registered = new Set();
const registeredFiles = new Set();   // files already handed to DuckDB
/** A table's files, each with its own size and read mode (a union view's parts differ: an 800 MB file and a small one). */
const fileParts = table => table.parts || table.files.map(file => ({ file, bytes: table.bytes, range_read: table.range_read }));

function duckdb() {
  duck ||= (async () => {
    const lib = await import(DUCKDB_WASM);
    const bundle = await lib.selectBundle(lib.getJsDelivrBundles());
    const workerUrl = URL.createObjectURL(new Blob([`importScripts("${bundle.mainWorker}");`], { type: "text/javascript" }));
    const db = new lib.AsyncDuckDB(new lib.VoidLogger(), new Worker(workerUrl));
    await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
    URL.revokeObjectURL(workerUrl);
    // Read files registered by URL in byte ranges, never whole. All three settings are needed: with a filesystem
    // block DuckDB-WASM 1.32.0 takes a missing forceFullHTTPReads as true and downloads the whole file without
    // asking, reliableHeadRequests makes it check for range support, and allowFullHTTPReads false makes a server
    // without ranges an error instead of an 800 MB download.
    await db.open({ filesystem: { reliableHeadRequests: true, allowFullHTTPReads: false, forceFullHTTPReads: false } });
    return { db, conn: await db.connect(), lib };
  })().catch(e => { duck = null; throw e; });
  return duck;
}

// One editor query runs at a time, on a connection of its own, so that cancelling it leaves the cards' and the
// AI check's queries alone.
let runner = null;      // the editor's connection
let activeRun = null;   // the run in progress
class RunCancelled extends Error {}
const CANCEL_GRACE = 2000;   // milliseconds a cancelled step gets to stop before DuckDB is restarted

function editorConnection() {
  runner ||= duckdb().then(({ db }) => db.connect()).catch(e => { runner = null; throw e; });
  return runner;
}

/** A run that Cancel can stop: while it waits for the engine or a file, between two steps, or inside DuckDB. */
function newRun() {
  let stop;
  const stopped = new Promise((_, reject) => { stop = reject; });
  stopped.catch(() => {});
  const run = {
    cancelled: false,
    restarted: false,   // DuckDB had to be restarted to stop it
    stopped,            // rejects when the run is cancelled
    sending: null,      // the connection while DuckDB is working on the query
    check() { if (run.cancelled) throw new RunCancelled(); },
    async wait(promise) { const value = await Promise.race([promise, stopped]); run.check(); return value; },
    cancel() {
      if (run.cancelled) return;
      run.cancelled = true;
      stop(new RunCancelled());
      run.sending?.cancelSent().catch(() => {});
    },
  };
  return run;
}

/** Drops DuckDB, whatever it is doing; the next use starts it again and registers the tables afresh. */
async function restartEngine() {
  const engine = duck;
  if (!engine) return;
  duck = runner = null;
  registered.clear();
  registeredFiles.clear();
  materialized.clear();
  const { db } = await engine;
  const waiting = [...(db._pendingRequests?.values() ?? [])];
  await db.terminate();
  // whatever else was waiting on that engine gets an answer instead of waiting for ever
  for (const task of waiting) task.promiseRejecter(new Error("DuckDB was restarted to stop a query. Try again."));
}

/** DuckDB's work, or a restart of DuckDB if a cancel has not stopped it in time (some steps run very long). */
async function untilStopped(run, work) {
  let timer;
  const forced = run.stopped.catch(() => new Promise((_, reject) => {
    timer = setTimeout(() => { run.restarted = true; restartEngine().catch(() => {}); reject(new RunCancelled()); }, CANCEL_GRACE);
  }));
  try { return await Promise.race([work, forced]); } finally { clearTimeout(timer); }
}

function referencedTables(sql) {
  const found = new Set();
  for (const m of sql.matchAll(new RegExp(`\\b(${SCHEMAS})\\s*\\.\\s*"?([A-Za-z_]\\w*)"?`, "gi"))) {
    const name = `${m[1].toLowerCase()}.${m[2]}`;
    if (TABLES.has(name)) found.add(name);
  }
  return [...found];
}

/** Registers the tables with DuckDB. `wait` lets a cancelled run stop between two files. */
async function ensureTables(names, wait = promise => promise) {
  const { db, conn, lib } = await wait(duckdb());
  for (const name of names) {
    if (registered.has(name)) continue;
    const table = TABLES.get(name);
    for (const { file, range_read } of fileParts(table)) {
      if (registeredFiles.has(file)) continue;
      if (range_read) {
        await wait(checkRangeSupport(file));
        await db.registerFileURL(file, fileUrl(file), lib.DuckDBDataProtocol.HTTP, false);
      } else {
        const buffer = await wait(fileBuffer(file));
        await db.registerFileBuffer(file, new Uint8Array(buffer.slice(0)));   // a copy: the charts keep theirs
      }
      registeredFiles.add(file);
    }
    const [schema, base] = name.split(".");
    // a union view's files are matched by column name, as the warehouse's UNION ALL BY NAME does
    const byName = table.files.length > 1 ? ", union_by_name = true" : "";
    await conn.query(`CREATE SCHEMA IF NOT EXISTS ${schema}`);
    await conn.query(`CREATE OR REPLACE VIEW ${schema}.${q(base)} AS SELECT * FROM read_parquet([${table.files.map(f => `'${f}'`).join(", ")}]${byName})`);
    // as in the warehouse, hour() and dates of a TIMESTAMPTZ are Eastern; a failed ICU load leaves DuckDB's default
    if (table.columns.some(c => isZoned(c.type))) await conn.query(`SET GLOBAL TimeZone = '${ZONE}'`).catch(() => {});
    if (db.isDetached()) throw new Error("DuckDB was restarted while the table was loading. Try again.");
    registered.add(name);
  }
}

function duckRole(type) {
  if (type.endsWith("]")) return "category";   // a list, shown as text
  if (/^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|FLOAT|DOUBLE|REAL|DECIMAL)/.test(type)) return "numeric";
  if (/^(DATE|TIMESTAMP)/.test(type)) return "date";
  return "category";
}
/** The SQL that sends the column `source` to the page as `name`, in a form a browser can read. */
function castFor(name, type, source = q(name)) {
  const role = duckRole(type), as = `AS ${q(name)}`;
  if (role === "numeric") return /^(DECIMAL|HUGEINT|UHUGEINT)/.test(type) ? `CAST(${source} AS DOUBLE) ${as}` : `${source} ${as}`;
  if (role === "date") return `CAST(epoch_ms(${type === "DATE" ? `CAST(${source} AS TIMESTAMP)` : source}) AS DOUBLE) ${as}`;
  return type === "VARCHAR" || type === "BOOLEAN" ? `${source} ${as}` : `CAST(${source} AS VARCHAR) ${as}`;
}

/** Names with each repeat numbered (season, season_2), so that two columns of one name keep their own values. */
function distinctNames(names) {
  const key = name => name.toLowerCase(), taken = new Set(names.map(key)), given = new Set();   // DuckDB ignores capitals in names
  return names.map(name => {
    let own = name;
    for (let n = 2; given.has(key(own)) || (own !== name && taken.has(key(own))); n++) own = `${name}_${n}`;
    given.add(key(own));
    return own;
  });
}
/** `sql` with each column written by `cast(name, type, source)`. Columns are read by place, as two may share a name. */
function convertedQuery(sql, types, cast) {
  const places = types.map((_, i) => `c${i}`);
  return `SELECT ${types.map(([name, type], i) => cast(name, type, places[i])).join(", ")} FROM (\n${sql}\n) AS query(${places.join(", ")})`;
}
/** The columns `sql` gives, as [name, type, name in the query]; `ask` runs a query. */
async function describedColumns(sql, ask) {
  const found = (await ask(`DESCRIBE\n${sql}\n`)).toArray();
  const written = found.map(c => String(c.column_name)), names = distinctNames(written);
  return found.map((c, i) => [names[i], String(c.column_type), written[i]]);
}

/** The result's columns, each one's values joined across the record batches DuckDB sent. */
function resultColumns(schema, batches, types) {
  // whole numbers a browser would round, such as long ids, are kept as text
  const tooLong = v => typeof v === "bigint" && !Number.isSafeInteger(Number(v)), longNumbers = new Set();
  schema.fields.forEach((field, i) => {
    if (/BIGINT$/.test(types?.[i][1]) && batches.some(batch => { for (const v of batch.getChildAt(i) ?? []) if (tooLong(v)) return true; })) longNumbers.add(field.name);
  });
  return schema.fields.map((field, i) => {
    const type = types ? types[i][1] : String(field.type);
    const role = types ? duckRole(type) : "category";
    const zone = types ? isZoned(type) : false;
    const values = [];
    for (const batch of batches) for (const v of batch.getChildAt(i) ?? []) values.push(longNumbers.has(field.name) && v !== null ? String(v) : normalise(v, role, zone));   // iterating keeps nulls
    const sniffed = !types && values.every(v => v === null || typeof v === "number") ? "numeric" : role;
    return { name: field.name, type, role: longNumbers.has(field.name) ? "category" : sniffed, values };
  });
}

function queryDefinition(name, type, sources) {
  const owners = sources.map(table => [table, TABLES.get(table).columns.find(c => c.name === name)]).filter(([, column]) => column);
  const [table, column] = owners.find(([, column]) => column.definition) ?? owners[0] ?? [];
  return column ? `From ${table}: ${column.definition || "no description yet"}` : `A column your query computes (${type}).`;
}

// the pieces a script is made of: strings, quoted names, comments, semicolons and everything between them
const SQL_PIECES = /'(?:[^']|'')*'?|"(?:[^"]|"")*"?|\$\$[\s\S]*?(?:\$\$|$)|--[^\n]*|\/\*[\s\S]*?(?:\*\/|$)|;|[^'"$;\/-]+|[\s\S]/g;
const MAX_STATEMENTS = 10;   // each keeps its own result in memory
/** A script's statements: split at semicolons outside strings, quoted names and comments; comment-only pieces are dropped. */
function splitStatements(script) {
  const statements = [];
  let current = "", code = false;
  const end = () => { if (code) statements.push(current.trim()); current = ""; code = false; };
  for (const [piece] of script.matchAll(SQL_PIECES)) {
    if (piece === ";") { end(); continue; }
    current += piece;
    code ||= !/^(--|\/\*)/.test(piece) && /\S/.test(piece);
  }
  end();
  return statements;
}

/** What Run runs: the highlighted part of the query box if it holds a statement, else all of it. */
function editorSql() {
  const box = $("query"), view = sqlEditors.get("query")?.view;
  const range = view ? view.state.selection.main : { from: box.selectionStart, to: box.selectionEnd };
  const part = box.value.slice(range.from, range.to);
  return splitStatements(part).length ? { text: part, picked: true } : { text: box.value, picked: false };
}
function showRunLabel() { $("run-query").textContent = editorSql().picked ? "Run highlighted" : "Run"; }

/** One statement on the editor's connection: its column types (a SELECT only), batches and time. */
async function runStatement(conn, run, sql) {
  let types = null;
  try { types = await describedColumns(sql, text => conn.query(text)); }
  catch (e) { types = null; }   // not a single SELECT: run it as written
  run.check();
  const started = performance.now();
  let schema;
  const batches = [];
  if (types) {
    // sent, not queried: DuckDB then works in steps, and a cancel gets in between two of them
    run.sending = conn;
    const reader = await conn.send(`${convertedQuery(sql, types, castFor)} LIMIT ${keptRows(types.length) + 1}`);
    await reader.open();
    schema = reader.schema;   // read now: a reader forgets it once it is used up
    for await (const batch of reader) { run.check(); batches.push(batch); }
  } else {
    const table = await conn.query(sql);
    schema = table.schema;
    batches.push(...table.batches);
  }
  const ms = performance.now() - started;
  // a chart of this result asks for its columns by name, so a repeated name must be the numbered one there too
  const renamed = types?.some(([name, , written]) => name !== written);
  const chartSql = renamed ? convertedQuery(sql, types, (name, type, source) => `${source} AS ${q(name)}`) : sql;
  return { types, schema, batches, ms, chartSql };
}

function resultStatus({ columns, rows, capped, limit, ms }) {
  return `${counted(rows, "row")} · ${counted(columns.length, "column")} · ${Math.round(ms)} ms${capped ? ` · kept the first ${limit.toLocaleString()}${limit < MAX_RESULT_ROWS ? ` (at most ${(MAX_RESULT_VALUES / 1e6).toFixed(0)} million values)` : ""}` : ""}`;
}

let ran = { results: [], sources: [], at: "" };   // the statements of the last run that answered
/** Puts one statement's result in the table, and makes it the one to chart, pin and export. */
function showResult(index) {
  const { columns, rows, capped, sql, chartSql } = ran.results[index];
  [...$("result-tabs").children].forEach((tab, i) => tab.setAttribute("aria-pressed", String(i === index)));
  showQueryResult(columns, rows, chartSql, ran.sources);
  offerExport(columns.length ? { columns, rows, capped, sql, at: ran.at } : null);
}
function showResults(results, sources, at) {
  ran = { results, sources, at };
  $("result-tabs").hidden = results.length < 2;
  $("result-tabs").innerHTML = results.map((r, i) => `<button type="button" data-result="${i}">${i + 1} · ${counted(r.rows, "row")}</button>`).join("");
  showResult(results.length - 1);
}

async function runQuery() {
  const { text: typed, picked } = editorSql();
  const statements = splitStatements(typed);
  if (!statements.length || activeRun) return;
  if (statements.length > MAX_STATEMENTS) {
    $("query-status").classList.add("error");
    $("query-status").textContent = `Run at most ${MAX_STATEMENTS} statements at once: highlight part of the script.`;
    return;
  }
  const run = activeRun = newRun();
  const status = $("query-status"), button = $("run-query"), cancel = $("cancel-query");
  button.disabled = true;
  cancel.hidden = false;
  status.classList.remove("error");
  const began = performance.now(), seconds = () => (performance.now() - began) / 1000;
  let stage = "";
  const tick = () => { status.textContent = run.cancelled ? "Cancelling…" : seconds() < 2 ? stage : `${stage} ${Math.floor(seconds())} s`; };
  const say = text => { stage = text; tick(); };
  const timer = setInterval(tick, 1000);
  say(duck ? "Running…" : "Starting DuckDB (the first run downloads its engine, about 35 MB)…");
  const results = [], sources = referencedTables(typed), many = statements.length > 1;
  let sql = statements[0];
  try {
    await run.wait(duckdb());
    if (sources.length) say(`Loading ${sources.join(", ")}…`);
    await ensureTables(sources, run.wait);
    const conn = await run.wait(editorConnection());
    for (sql of statements) {
      say(many ? `Running statement ${results.length + 1} of ${statements.length}…` : "Running…");
      const { types, schema, batches, ms, chartSql } = await untilStopped(run, runStatement(conn, run, sql));
      run.check();
      run.sending = null;
      const columns = resultColumns(schema, batches, types);
      let rows = batches.reduce((n, batch) => n + batch.numRows, 0);
      const limit = keptRows(columns.length);
      const capped = rows > limit;
      if (capped) { rows = limit; columns.forEach(c => { c.values.length = limit; }); }
      results.push({ sql, chartSql, columns, rows, capped, limit, ms });
      askAfterRun(sql, rows ? null : "It ran but returned no rows.");
    }
    clearInterval(timer);
    const at = new Date().toISOString(), last = results.at(-1);
    showResults(results, sources, at);
    recordRun({ sql: typed, at, rows: last.rows, columns: last.columns.length, ms: Math.round(results.reduce((n, r) => n + r.ms, 0)), capped: results.some(r => r.capped) });
    status.textContent = `${picked ? "Ran the highlighted part · " : ""}${many ? `${results.length} statements · showing the last: ` : ""}${resultStatus(last)}`;
  } catch (e) {
    clearInterval(timer);
    if (run.cancelled) {
      // the earlier result, its export and its comparison stay as they were
      status.textContent = `Cancelled after ${seconds().toFixed(1)} s.${lastResult ? " The result shown is from an earlier run." : ""}` +
        (run.restarted ? " DuckDB did not stop by itself, so it was restarted: temporary tables are gone." : "");
    } else {
      status.classList.add("error");
      status.textContent = `${many ? `Statement ${results.length + 1} of ${statements.length} failed: ` : ""}${queryError(e, sql)}`;
      askAfterRun(sql, `Running it failed: ${queryError(e, sql)}`);
      if (results.length) showResults(results, sources, new Date().toISOString());   // the statements before it did answer
      else {
        $("query-result").innerHTML = "";
        $("result-tabs").hidden = true;
        $("chart-query").hidden = true;
        offerExport(null);
      }
    }
  } finally {
    clearInterval(timer);
    activeRun = null;
    button.disabled = false;
    cancel.hidden = true;
    structure.runs += 1;
    renderStructure();
  }
}

/** A sent query reports its errors as JSON; this words them as a query's own: "Binder Error: ...". */
function errorText(message) {
  try {
    const { exception_type: type, exception_message: text } = JSON.parse(message.slice(message.indexOf("{")));
    if (type && text) return `${type} Error: ${text}`;
  } catch (e) { /* not JSON */ }
  return message;
}

function queryError(e, sql) {
  let message = errorText((e && e.message) || String(e));
  const leftOut = DATA.left_out.find(t => sql.includes(t.table));
  if (leftOut) return `${leftOut.table} is not in the snapshot: ${leftOut.reason.toLowerCase().replace(/\.$/, "")}. Query it in the warehouse with Python instead.`;
  if (/does not exist/i.test(message)) message += ` Name tables with their schema, like ${EXAMPLE_TABLE}.`;
  if (/Failed to fetch|import/i.test(message) && !duck) message = `DuckDB could not load from the CDN (${message}). The query editor needs an internet connection the first time.`;
  return message;
}

function showQueryResult(columns, rows, sql, sources) {
  const table = {
    table: QUERY_TABLE, schema: "query", rows, bytes: 0, files: [], sql,
    columns: columns.map(c => ({ name: c.name, type: c.type, role: c.role, definition: queryDefinition(c.name, c.type, sources) })),
  };
  TABLES.set(QUERY_TABLE, table);
  for (const key of [...columnCache.keys()]) if (key.startsWith(`${QUERY_TABLE}|`)) columnCache.delete(key);
  for (const c of columns) columnCache.set(`${QUERY_TABLE}|${c.name}`, c.values);
  const head = `<tr>${columns.map(c => `<th class="${c.role === "numeric" ? "num" : ""}" data-col="${esc(c.name)}" data-table="${QUERY_TABLE}">${esc(c.name)}</th>`).join("")}</tr>`;
  const shown = Math.min(rows, RESULT_TABLE_ROWS);
  const body = Array.from({ length: shown }, (_, i) => `<tr>${columns.map(c => `<td class="${c.role === "numeric" ? "num" : ""}">${esc(fmtCell(c.values[i], c.role, isZoned(c.type)))}</td>`).join("")}</tr>`).join("");
  $("query-result").innerHTML = columns.length
    ? `<div class="table-wrap" style="max-height: 360px;"><table class="data"><thead>${head}</thead><tbody>${body}</tbody></table></div>` +
      (rows > shown ? `<p class="table-meta" style="margin: 6px 0 0;">Showing the first ${shown} of ${rows.toLocaleString()} rows. Chart this result to use all of them.</p>` : "")
    : `<p class="table-meta">The statement ran and returned no columns.</p>`;
  $("chart-query").hidden = !columns.length || !rows;
  if (state.table === QUERY_TABLE) { renderControls(); render(); }
  else renderTableSelect();
}

