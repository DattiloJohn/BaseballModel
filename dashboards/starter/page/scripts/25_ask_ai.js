/* “Ask a local AI”: turns a question in plain words into SQL. The AI is a free program (Ollama) on this computer,
   so nothing is sent out. The page works without it. It never runs a query by itself. */
// ---------------------------------------------------------------- ask a local AI for SQL (Ollama)
// A model on this computer drafts a query from a question and the descriptions of a few tables. The page checks
// the draft without running it (one SELECT, known text values, DuckDB can read it), sends a failed check back
// once, and puts the result in the editor. Nothing here runs a query: that stays with the Run button.
const OLLAMA = "http://127.0.0.1:11434";   // fixed: this computer only
const ASK_KEY = `${SHORT_NAME}-ask-v1`;
const ASK_MODEL = "qwen2.5-coder:7b";
const ASK_CONTEXT = 8192, ASK_REPLY = 600;
const ASK_BUDGET = 5500, ASK_TABLE_BUDGET = 2200;   // estimated tokens: all tables, and one table with definitions
const ASK_SCAN_ROWS = 1_000_000;
const ASK_MAX_VALUES = 50, ASK_MAX_VALUE_TEXT = 40, ASK_MAX_TABLES = 4;
// what settings.toml tells the model about the data, for example how far back it goes
const ASK_BACKGROUND = SETTINGS.ai_background;
const TABLE_NOTES = SETTINGS.table_notes;   // { "schema.table": "one row per game" }
const ASK_SYSTEM = "You write one DuckDB SELECT statement that answers the question, using only these tables and columns. " +
  "Name tables with their schema. Compare text columns only with the listed values, copied exactly. Reply with SQL only. " + ASK_BACKGROUND;
const ASK_PICK_SYSTEM = `Pick the tables a SQL query needs to answer a question about the data in ${SETTINGS.title}. ` +
  "Reply with table names from the list, one per line, at most 4, and nothing else.\n" + ASK_BACKGROUND;
const ask = {
  tables: [], manual: false, pickedBy: "", draft: null, previous: null, inserted: null, problem: null, running: null, values: new Map(), sizeToken: 0,
};
let askChoice = {};
try { askChoice = JSON.parse(localStorage.getItem(ASK_KEY)) || {}; } catch (e) { /* ignore */ }
function saveAsk() { try { localStorage.setItem(ASK_KEY, JSON.stringify(askChoice)); } catch (e) { /* ignore */ } }

const estimateTokens = text => Math.ceil(text.length / 3.7);
const isSnapshotTable = name => TABLES.has(name) && !TABLES.get(name).sql;

function suggestedTables(question) {
  const found = new Set(referencedTables(question));
  if (!found.size) {   // tables whose own name shares words with the question
    const words = new Set(question.toLowerCase().match(/[a-z]{4,}/g) || []);
    [...TABLES.keys()].filter(isSnapshotTable)
      .map(t => [t, t.split(".")[1].split("_").filter(w => words.has(w) || words.has(`${w}s`)).length])
      .filter(([, hits]) => hits).sort((a, b) => b[1] - a[1]).slice(0, 2).forEach(([t]) => found.add(t));
  }
  if (!found.size && isSnapshotTable(state.table)) found.add(state.table);
  return [...found].slice(0, ASK_MAX_TABLES);
}

/** The short text columns of a table and every value each holds: what a filter on them may say. */
function tableValues(name) {
  if (!ask.values.has(name)) {
    ask.values.set(name, (async () => {
      const meta = TABLES.get(name), text = meta.columns.filter(c => c.role === "category").map(c => c.name);
      if (meta.range_read || meta.rows > ASK_SCAN_ROWS) return distinctValues(meta, text);
      const out = {};
      for (let at = 0; at < text.length; at += 8) {
        const columns = await loadColumns(meta, text.slice(at, at + 8));
        for (const [column, values] of Object.entries(columns)) {
          const seen = new Set();
          for (const v of values) {
            if (v === null) continue;
            seen.add(String(v));
            if (seen.size > ASK_MAX_VALUES || String(v).length > ASK_MAX_VALUE_TEXT) { seen.clear(); break; }
          }
          if (seen.size) out[column] = [...seen].sort();
        }
      }
      return out;
    })().catch(e => { ask.values.delete(name); throw e; }));
  }
  return ask.values.get(name);
}

/** tableValues for a range-read table: DuckDB lists each column's distinct values, so the tab never holds the
 * whole column. Every row is read, since a list from part of the table would make the check reject real values. */
async function distinctValues(meta, text) {
  await ensureTables([meta.table]);
  const { conn } = await duckdb();
  const [schema, base] = meta.table.split(".");
  const out = {};
  for (const column of text) {
    const result = await conn.query(`SELECT DISTINCT CAST(${q(column)} AS VARCHAR) AS v FROM ${schema}.${q(base)} WHERE ${q(column)} IS NOT NULL LIMIT ${ASK_MAX_VALUES + 1}`);
    const values = result.toArray().map(row => String(row.v));
    if (values.length && values.length <= ASK_MAX_VALUES && values.every(v => v.length <= ASK_MAX_VALUE_TEXT)) out[column] = values.sort();
  }
  return out;
}

async function describeForModel(name) {
  const meta = TABLES.get(name), values = await tableValues(name);
  const listed = c => values[c.name] ? ` Values: ${values[c.name].join(", ")}` : "";
  const text = describe => [`TABLE ${name}`, ...meta.columns.map(c => `  ${c.name} ${c.type}${describe(c)}${listed(c)}`)].join("\n");
  const full = text(c => ` -- ${c.definition || ""}`);
  return estimateTokens(full) <= ASK_TABLE_BUDGET ? { text: full, trimmed: false } : { text: text(() => ""), trimmed: true };
}

async function modelPrompt(tables) {
  const described = await Promise.all(tables.map(describeForModel));
  const notes = tables.filter(t => TABLE_NOTES[t]).map(t => `- ${t}: ${TABLE_NOTES[t]}`);
  const players = tables.filter(t => ["season", "player_id"].every(n => TABLES.get(t).columns.some(c => c.name === n)));
  if (players.length > 1) notes.unshift("- Join player tables on BOTH season and player_id.");
  const text = `${ASK_SYSTEM}\n\n${described.map(d => d.text).join("\n")}` + (notes.length ? `\n\nNotes on the tables:\n${notes.join("\n")}` : "");
  return { text, tokens: estimateTokens(text), trimmed: tables.filter((_, i) => described[i].trimmed) };
}

function renderAskTables() {
  const chips = ask.tables.map(t => `<span class="ask-chip">${esc(t)}<button type="button" data-table-name="${esc(t)}" aria-label="Remove ${esc(t)}" title="Remove">×</button></span>`).join("");
  const by = ask.manual || !ask.tables.length ? "" : `<span class="table-meta">picked by ${esc(ask.pickedBy)}</span>`;
  $("ask-chips").innerHTML = chips ? chips + by : `<span class="table-meta">the model picks from all ${[...TABLES.keys()].filter(isSnapshotTable).length} when you press Write SQL</span>`;
  $("ask-suggest").hidden = !ask.manual;
  showAskSize();
}
async function showAskSize() {
  const token = ++ask.sizeToken, note = $("ask-size");
  if (!$("ask").open || !ask.tables.length) { note.textContent = ""; return; }
  try {
    const prompt = await modelPrompt(ask.tables);
    if (token !== ask.sizeToken) return;
    note.innerHTML = `<span id="ask-help" class="ask-help" tabindex="0" aria-describedby="tip">About ${prompt.tokens.toLocaleString()} of ${ASK_BUDGET.toLocaleString()} tokens</span>` + esc(
      (prompt.trimmed.length ? ` · column definitions left out for ${prompt.trimmed.join(", ")} (too wide)` : "") +
      (prompt.tokens > ASK_BUDGET ? " · too much for the model: remove a table" : ""));
  } catch (e) {
    if (token === ask.sizeToken) note.textContent = `Could not read the tables: ${e.message}`;
  }
}
// the most tokens each model can take, as Ollama reports it
const askLimits = new Map();
async function readModelLimit(name) {
  if (!name || askLimits.has(name)) return;
  try {
    const info = (await ollama("/api/show", { model: name })).model_info || {};
    const key = Object.keys(info).find(k => k.endsWith(".context_length"));
    if (key) askLimits.set(name, info[key]);
  } catch (e) { /* not running or not installed: the tooltip leaves the figure out */ }
}
/** The tooltip on the token count: what the figure limits and what it does not. */
function showAskHelp() {
  const model = $("ask-model").value, most = askLimits.get(model);
  const spare = Math.round((ASK_CONTEXT - ASK_BUDGET - ASK_REPLY) / 100) * 100;
  tip.innerHTML = [
    "<b>How much the model is given</b>",
    "A token is a piece of text, often a few characters. This count is an estimate.",
    `${ASK_BUDGET.toLocaleString()} is this page’s limit for the instructions and table descriptions, not the model’s maximum` +
      (most ? ` (${esc(model)} takes up to ${most.toLocaleString()}).` : "."),
    `The page asks for a working space of ${ASK_CONTEXT.toLocaleString()} tokens: up to ${ASK_BUDGET.toLocaleString()} for those, ` +
      `up to ${ASK_REPLY.toLocaleString()} for the reply, and about ${spare.toLocaleString()} for your question, a second try and spare room.`,
    "It is kept small to save memory and time. Give the model only the tables your question needs.",
  ].filter(Boolean).join("<br>");
  tip.hidden = false;
}
/** The tables for a question the viewer chose none for: the model picks from every name, keywords if it names none. */
async function pickTables(model, question, signal) {
  const catalog = [...TABLES.keys()].filter(isSnapshotTable).map(t => TABLE_NOTES[t] ? `${t}: ${TABLE_NOTES[t]}` : t);
  let named = [];
  try {
    const messages = [{ role: "system", content: `${ASK_PICK_SYSTEM}\n\n${catalog.join("\n")}` }, { role: "user", content: question }];
    named = (await chat(model, messages, 0, signal)).content.match(new RegExp(`\\b(?:${SCHEMAS})\\.[A-Za-z_]\\w*`, "g")) || [];
  } catch (e) { if (signal.aborted) throw e; }
  const tables = [...new Set(named)].filter(isSnapshotTable).slice(0, ASK_MAX_TABLES);
  return tables.length ? { tables, by: "the model" } : { tables: suggestedTables(question), by: "keywords" };
}

// ------------------------------------------------ talking to the model
/** A JSON request to Ollama; an answer that is not ok raises with its message. */
async function ollama(path, body, signal) {
  const url = `${OLLAMA}${path}`;
  const response = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal } : { signal });
  const reply = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(reply.error || `The model's server answered ${response.status}`);
  return reply;
}
/** One answer from the model: its text, and whether it stopped at the reply limit. */
async function chat(model, messages, temperature, signal) {
  const reply = await ollama("/api/chat", {
    model, messages, stream: false, keep_alive: "5m",
    options: { temperature, num_ctx: ASK_CONTEXT, num_predict: ASK_REPLY },
  }, signal);
  return { content: reply.message?.content || "", cut: reply.done_reason === "length" };
}
const MODEL_DOWN = "Ollama is not answering at 127.0.0.1:11434. Open the Ollama app (or run `ollama serve`), then try again.";
async function listModels() {
  const select = $("ask-model");
  const wanted = select.value || askChoice.model || ASK_MODEL;
  let installed = null;
  try { installed = (await ollama("/api/tags")).models.map(m => m.name).sort(); } catch (e) { /* not running */ }
  const names = [...new Set([...(installed || []), wanted])];
  select.innerHTML = names.map(n => `<option value="${esc(n)}">${esc(n)}${installed && !installed.includes(n) ? " (not installed)" : ""}</option>`).join("");
  select.value = wanted;
  if (!installed) return MODEL_DOWN;
  if (installed.includes(wanted)) readModelLimit(wanted);
  return installed.includes(wanted) ? "" : `${wanted} is not installed. In a terminal: ollama pull ${wanted}`;
}

// ------------------------------------------------ checking a draft (nothing is executed)
/** The reply's SQL: the first fenced block, else the whole reply, without a closing semicolon. */
function replySql(text) {
  const fenced = /```(?:sql|duckdb)?\s*\n?([\s\S]*?)```/i.exec(text);
  return (fenced ? fenced[1] : text).trim().replace(/;\s*$/, "");
}
const bareSql = sql => sql.replace(/('(?:[^']|'')*')|--[^\n]*|\/\*[\s\S]*?\*\//g, (m, text) => text || " ");
const looseText = text => text.toLowerCase().replace(/[^a-z0-9%+-]/g, "");

/** Text compared with a column of known values: fix near misses ('K%' for 'K %'), report the rest. */
async function checkValues(sql, tables) {
  const known = new Map();   // column -> its values across the query's tables, or null where one is open-ended
  for (const table of tables) {
    const values = await tableValues(table);
    for (const c of TABLES.get(table).columns.filter(c => c.role === "category")) {
      const key = c.name.toLowerCase(), before = known.get(key);
      known.set(key, before === null || !values[c.name] ? null : new Set([...(before || []), ...values[c.name]]));
    }
  }
  const fixed = new Set(), problems = new Set();
  const literal = (column, quoted) => {
    const values = known.get(column.toLowerCase()), text = quoted.slice(1, -1).replace(/''/g, "'");
    if (!values || values.has(text) || BOOLEAN_WORDS.has(text.toLowerCase())) return quoted;
    const near = [...values].filter(v => looseText(v) === looseText(text));
    if (near.length === 1) { fixed.add(`Changed ${quoted} to '${near[0]}', the value ${column} holds.`); return `'${near[0].replace(/'/g, "''")}'`; }
    problems.add(`${quoted} is not a value of ${column}. Its values are: ${[...values].join(", ")}.`);
    return quoted;
  };
  const text = "'(?:[^']|'')*'";
  const compared = new RegExp(`(\\b([A-Za-z_]\\w*)"?\\s*(?:=|!=|<>)\\s*)(${text})`, "g");
  const listed = new RegExp(`(\\b([A-Za-z_]\\w*)"?\\s+(?:NOT\\s+)?IN\\s*\\()((?:\\s*${text}\\s*,?)+)`, "gi");
  const corrected = sql
    .replace(compared, (m, head, column, quoted) => head + literal(column, quoted))
    .replace(listed, (m, head, column, list) => head + list.replace(new RegExp(text, "g"), quoted => literal(column, quoted)));
  return { sql: corrected, fixed: [...fixed], problems: [...problems] };
}
const BOOLEAN_WORDS = new Set(["true", "false"]);

/** A warning, not a failure: player tables joined without matching their seasons mix years together. */
function seasonHint(sql, tables) {
  const bare = bareSql(sql);
  const players = tables.filter(t => ["season", "player_id"].every(n => TABLES.get(t).columns.some(c => c.name === n)));
  const uses = players.reduce((n, t) => n + (bare.match(new RegExp(`\\b${t.replace(".", "\\s*\\.\\s*")}\\b`, "gi")) || []).length, 0);
  if (uses < 2 || !/\bjoin\b/i.test(bare)) return null;
  if (/\.season\s*=\s*[A-Za-z_]\w*\.season\b|using\s*\([^)]*\bseason\b/i.test(bare)) return null;
  if ((bare.match(/\bseason\s*=\s*\d{4}/gi) || []).length >= uses) return null;
  return "Player tables are joined without matching their seasons, so rows from different years can mix.";
}

async function checkDraft(reply, note) {
  let sql = replySql(reply);
  const bare = bareSql(sql).replace(/'(?:[^']|'')*'/g, "''").trim();
  if (!/^(select|with|\()/i.test(bare)) return { sql, fixed: [], hints: [], problems: ["The reply is not a SELECT query."] };
  if (bare.includes(";")) return { sql, fixed: [], hints: [], problems: ["Write one statement only."] };
  const tables = referencedTables(sql);
  const values = await checkValues(sql, tables);
  sql = values.sql;
  const problems = values.problems, hints = [];
  try {
    note("Checking the query (the first check loads DuckDB, about 35 MB)…");
    await ensureTables(tables);
    const { conn } = await duckdb();
    try { await conn.query(`DESCRIBE\n${sql}\n`); }   // reads the query against the tables without running it
    catch (e) { problems.push(queryError(e, sql)); }
  } catch (e) {
    hints.push(`Not checked against DuckDB: it did not load (${e.message}).`);
  }
  const season = seasonHint(sql, tables);
  if (season) hints.push(season);
  return { sql, fixed: values.fixed, hints, problems };
}

// ------------------------------------------------ writing a draft
/** The line under the buttons; a message that stops the work is shown in the warning colour. */
function setAskStatus(text, failed = false) {
  $("ask-status").textContent = text;
  $("ask-status").classList.toggle("failed", failed);
}
function showWarnings(items) {
  const list = $("ask-warnings");
  list.hidden = !items.length;
  list.innerHTML = items.map(t => `<li${t.startsWith("Failed a check") ? ' class="failed"' : ""}>${esc(t)}</li>`).join("");
}
/** Asks the model, checks its query, and sends a failed check back once. `follow` continues from a query that failed to run. */
async function writeSql(follow = null) {
  if (ask.running) return;
  const question = follow ? follow.question : $("ask-question").value.trim();
  const status = $("ask-status");
  if (!question) { setAskStatus("Type a question first.", true); return; }
  let tables = follow ? follow.tables : [...ask.tables];
  const controller = new AbortController();
  ask.running = controller;
  $("ask-write").disabled = true;
  $("ask-cancel").hidden = false;
  $("ask-fix").hidden = true;
  showWarnings([]);
  const started = performance.now();
  let stage = "Reading the tables…";
  status.classList.remove("failed");
  const tick = () => { status.textContent = `${stage} ${Math.round((performance.now() - started) / 1000)} s`; };
  const note = text => { stage = text; tick(); };
  const timer = setInterval(tick, 1000);
  tick();
  try {
    const unavailable = await listModels();
    if (unavailable) throw new Error(unavailable);
    const model = $("ask-model").value;
    if (!tables.length) {
      note(`${model.split("/").pop()} is picking tables…`);
      const chosen = await pickTables(model, question, controller.signal);
      tables = chosen.tables;
      if (!tables.length) throw new Error("No table matches the question: add one for the model to use.");
      ask.pickedBy = chosen.by;
      note("Reading the tables…");
    }
    let prompt = await modelPrompt(tables);
    // tables the viewer did not choose are dropped, last first, until the rest fit
    while (!follow && !ask.manual && prompt.tokens > ASK_BUDGET && tables.length > 1) {
      tables = tables.slice(0, -1);
      prompt = await modelPrompt(tables);
    }
    if (!follow && !ask.manual) { ask.tables = tables; renderAskTables(); }
    if (prompt.tokens > ASK_BUDGET) throw new Error(`These tables take about ${prompt.tokens.toLocaleString()} tokens, over the ${ASK_BUDGET.toLocaleString()} the model is given. Remove one.`);
    const messages = [{ role: "system", content: prompt.text }, { role: "user", content: question }];
    if (follow) messages.push({ role: "assistant", content: follow.sql }, { role: "user", content: `${follow.problem} Reply with the corrected SQL only.` });
    let draft = null, retried = false, firstFailure = "";
    for (;;) {
      note(retried ? "The first draft failed a check; asking again…" : `${model} is writing (the first answer also loads the model)…`);
      // a fix asked for by hand is allowed to vary, or it tends to repeat the query that failed
      const { content: text, cut } = await chat(model, messages, follow ? 0.4 : 0, controller.signal);
      draft = await checkDraft(text, note);
      if (controller.signal.aborted) throw new DOMException("Cancelled", "AbortError");
      if (cut) draft.problems.push("The reply was cut off.");
      if (!draft.problems.length || retried) break;
      retried = true;
      firstFailure = draft.problems.map(p => p.split(" Its values are:")[0]).join(" ");
      messages.push({ role: "assistant", content: text }, { role: "user", content: `That query has a problem: ${draft.problems.join(" ")} Reply with the corrected SQL only.` });
    }
    if (!draft.sql) throw new Error("The model replied with nothing.");
    const oneLine = question.replace(/\s+/g, " ");
    const full = `-- Asked: ${oneLine}\n-- Written by ${model}: check it before relying on the result.\n${draft.sql};`;
    // Restore goes back to the viewer's own query, not to an earlier draft they left as it was
    if ($("query").value !== ask.inserted) ask.previous = $("query").value;
    setSql("query", full);
    ask.inserted = $("query").value;
    ask.draft = { question, tables, sql: draft.sql, model };
    $("ask-restore").hidden = false;
    // a second try can pass the checks by swapping in something real but wrong, so say what the first one tried
    const second = retried ? [`The first draft failed a check: ${firstFailure} This is a second try: check the values and columns it chose.`] : [];
    showWarnings([...draft.problems.map(p => `Failed a check: ${p}`), ...second, ...draft.hints, ...draft.fixed]);
    const same = follow && bareSql(draft.sql).replace(/\s+/g, " ") === bareSql(follow.sql).replace(/\s+/g, " ");
    status.textContent = `${same ? "The model gave the same query again: edit it, or reword the question" : draft.problems.length ? "Put in the editor, but it still fails a check" : "In the editor: read it, then press Run"}` +
      ` (${Math.round((performance.now() - started) / 1000)} s${retried ? ", second try" : ""}).`;
    ask.problem = draft.problems.length ? `That query has a problem: ${draft.problems.join(" ")}` : null;
    $("ask-fix").hidden = !ask.problem;
  } catch (e) {
    const cancelled = e.name === "AbortError";
    setAskStatus(cancelled ? "Cancelled." : e instanceof TypeError && /fetch/i.test(e.message) ? MODEL_DOWN : e.message, !cancelled);
  } finally {
    clearInterval(timer);
    ask.running = null;
    $("ask-write").disabled = false;
    $("ask-cancel").hidden = true;
  }
}
/** After Run: offer a fix when a query the model wrote fails or finds nothing. */
function askAfterRun(sql, problem) {
  if (!ask.draft || !sql.includes(`-- Written by ${ask.draft.model}`)) return;
  ask.problem = problem;
  ask.draft.sql = sql.replace(/^(--[^\n]*\n)+/, "");
  $("ask-fix").hidden = !problem;
  if (problem) {
    $("ask").open = true;
    setAskStatus(problem.startsWith("It ran") ? "No rows: check the values, filters and joins, or let the model try again." : "The query failed: the model can try to fix it.", true);
  } else setAskStatus("It ran. Check that the result answers your question.");
}

function startAsk() {
  const box = $("ask"), question = $("ask-question");
  box.open = askChoice.open !== false;
  $("ask-table-list").innerHTML = [...TABLES.keys()].filter(isSnapshotTable).map(t => `<option value="${esc(t)}"></option>`).join("");
  const opened = () => { listModels().then(message => { if (message && !ask.running) setAskStatus(message, true); }); showAskSize(); };
  box.addEventListener("toggle", () => { askChoice.open = box.open; saveAsk(); if (box.open) opened(); });
  if (box.open) opened();
  // a new question gets a new pick; tables the viewer chose stay
  question.addEventListener("input", () => { if (!ask.manual && ask.tables.length) { ask.tables = []; renderAskTables(); } });
  question.addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); writeSql(); }
  });
  $("ask-chips").addEventListener("click", e => {
    const chip = e.target.closest("[data-table-name]"); if (!chip) return;
    ask.tables = ask.tables.filter(t => t !== chip.dataset.tableName);
    ask.manual = ask.tables.length > 0;
    renderAskTables();
  });
  $("ask-add").addEventListener("change", e => {
    const name = e.target.value.trim();
    if (!isSnapshotTable(name)) return;
    e.target.value = "";
    if (ask.tables.includes(name)) return;
    ask.manual = true;
    ask.tables = [...ask.tables, name];
    renderAskTables();
  });
  $("ask-suggest").addEventListener("click", () => { ask.manual = false; ask.tables = []; renderAskTables(); });
  $("ask-model").addEventListener("change", e => { askChoice.model = e.target.value; saveAsk(); listModels().then(m => setAskStatus(m, Boolean(m))); });
  $("ask-write").addEventListener("click", () => writeSql());
  $("ask-cancel").addEventListener("click", () => ask.running?.abort());
  $("ask-fix").addEventListener("click", () => { if (ask.draft && ask.problem) writeSql({ ...ask.draft, problem: ask.problem }); });
  $("ask-size").addEventListener("focusin", e => {
    if (e.target.id !== "ask-help") return;
    showAskHelp();
    const box = e.target.getBoundingClientRect();
    placeTip({ clientX: box.left, clientY: box.bottom });
  });
  $("ask-size").addEventListener("focusout", () => { tip.hidden = true; });
  $("ask-size").addEventListener("keydown", e => { if (e.key === "Escape") tip.hidden = true; });
  $("ask-restore").addEventListener("click", () => {
    if (ask.previous === null) return;
    setSql("query", ask.previous);
    ask.draft = null;
    ask.previous = ask.inserted = null;
    $("ask-restore").hidden = $("ask-fix").hidden = true;
    showWarnings([]);
    setAskStatus("Your previous query is back.");
  });
  renderAskTables();
}

