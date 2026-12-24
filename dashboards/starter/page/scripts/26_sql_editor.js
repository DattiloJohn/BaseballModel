/* The box for typing SQL: colors, and suggestions for table and column names while typing. */
// ---------------------------------------------------------------- SQL editor (CodeMirror)
// Both SQL boxes become CodeMirror editors that suggest the snapshot's schemas, tables and columns.
// The text areas stay the store (the editor copies into them), so a page where CodeMirror cannot
// load keeps working with plain text boxes. Write to a box through the functions here.
const SQL_BOXES = ["query"];
const sqlEditors = new Map();   // text area id -> { view, hint, placeholder, alone }

function setSql(id, text) {
  const box = $(id), editor = sqlEditors.get(id);
  // the cursor goes to the end, as it does when a text area's value is set
  // a replacement is its own undo step, so that undo brings back exactly what it replaced
  if (editor) editor.view.dispatch({ changes: { from: 0, to: editor.view.state.doc.length, insert: text }, selection: { anchor: text.length }, annotations: editor.alone });
  else { box.value = text; box.dispatchEvent(new Event("input")); }
}

function focusSql(id) {
  (sqlEditors.get(id)?.view || $(id)).focus();
}

// Types `text` over the selection, leaving the cursor after it.
function insertSql(id, text) {
  const box = $(id), editor = sqlEditors.get(id);
  focusSql(id);
  if (editor) editor.view.dispatch(editor.view.state.replaceSelection(text));
  else { box.setRangeText(text, box.selectionStart, box.selectionEnd, "end"); box.dispatchEvent(new Event("input")); }
}

// A column as a suggestion: its type beside it, its definition in the side panel.
function columnOption(column, table) {
  const plain = /^[a-z_]\w*$/i.test(column.name);
  return {
    label: column.name, apply: plain ? column.name : q(column.name), type: "property", boost: 2,
    detail: table ? `${column.type} · ${table}` : column.type, info: column.definition || undefined,
  };
}

// The snapshot as CodeMirror reads it: schema -> table -> columns (suggested after "table." or an alias).
function sqlSchema() {
  const schema = {};
  for (const t of DATA.tables) {
    const [name, base] = t.table.split(".");
    schema[name] ||= {};
    schema[name][base] = { self: { label: base, type: "type", detail: counted(t.rows, "row") }, children: t.columns.map(c => columnOption(c)) };
  }
  return schema;
}

function namedColumns(sql) {
  const found = new Map();
  for (const name of referencedTables(sql)) {
    for (const c of TABLES.get(name).columns) if (!found.has(c.name)) found.set(c.name, columnOption(c, name));
  }
  return [...found.values()];
}

// The suggestions without a prefix that CodeMirror's SQL support lacks: full table names after FROM
// or JOIN, and elsewhere the columns of the tables the box already names.
function bareCompletions(syntaxTree) {
  return context => {
    const word = context.matchBefore(/\w*/) || { from: context.pos, to: context.pos };
    if (word.from === word.to && !context.explicit) return null;
    if (/String|Comment|QuotedIdentifier/.test(syntaxTree(context.state).resolveInner(context.pos, -1).name)) return null;
    const before = context.state.sliceDoc(Math.max(0, word.from - 200), word.from);
    if (before.endsWith(".") || /^\d/.test(context.state.sliceDoc(word.from, word.to))) return null;
    const options = /\b(from|join)\s+$/i.test(before)
      ? DATA.tables.map(t => ({ label: t.table, type: "type", detail: counted(t.rows, "row"), boost: 1 }))
      : namedColumns(context.state.doc.toString());
    return options.length ? { from: word.from, options, validFor: /^\w*$/ } : null;
  };
}

async function startEditors() {
  let modules;
  try {
    modules = await Promise.all([
      import("@codemirror/state"), import("@codemirror/view"), import("@codemirror/commands"), import("@codemirror/language"),
      import("@codemirror/autocomplete"), import("@codemirror/lang-sql"), import("@lezer/highlight"),
    ]);
  } catch (e) {
    console.warn("SQL suggestions are off: CodeMirror did not load.", e);
    return;
  }
  const [{ EditorState, Prec, Compartment }, { EditorView, keymap, placeholder }, { history, historyKeymap, defaultKeymap, isolateHistory },
    { bracketMatching, syntaxHighlighting, HighlightStyle, syntaxTree },
    { autocompletion, acceptCompletion, closeBrackets, closeBracketsKeymap }, { sql, SQLDialect, PostgreSQL }, { tags }] = modules;
  // CodeMirror has no DuckDB dialect: PostgreSQL's, plus the words DuckDB adds
  const dialect = SQLDialect.define({ ...PostgreSQL.spec, caseInsensitiveIdentifiers: true, keywords: `${PostgreSQL.spec.keywords} qualify pivot unpivot asof anti semi` });
  const colors = HighlightStyle.define([
    { tag: [tags.keyword, tags.typeName], color: "var(--accent)" },
    { tag: tags.string, color: "var(--red-text)" },
    { tag: tags.special(tags.string), color: "var(--ink)" },   // "quoted" names
    { tag: [tags.number, tags.bool, tags.null], color: "var(--sql-number)" },
    { tag: tags.comment, color: "var(--muted)", fontStyle: "italic" },
  ]);
  const shared = [
    history(), bracketMatching(), closeBrackets(), autocompletion(), EditorView.lineWrapping, syntaxHighlighting(colors),
    sql({ dialect, schema: sqlSchema(), upperCaseKeywords: true }),
    dialect.language.data.of({ autocomplete: bareCompletions(syntaxTree) }),
    keymap.of([...closeBracketsKeymap, ...historyKeymap, ...defaultKeymap]),
  ];
  for (const id of SQL_BOXES) {
    const box = $(id), hint = new Compartment();
    // Tab takes the highlighted suggestion; otherwise it indents in the query box and moves on elsewhere
    const keys = [{ key: "Tab", run: view => acceptCompletion(view) || (id === "query" && (view.dispatch(view.state.replaceSelection("  ")), true)) }];
    if (id === "query") keys.push({ key: "Mod-Enter", run: () => { runQuery(); return true; } });
    const view = new EditorView({
      state: EditorState.create({
        doc: box.value,
        extensions: [
          Prec.highest(keymap.of(keys)), shared, hint.of(placeholder(box.placeholder)),
          EditorView.editorAttributes.of({ class: "sql-editor" }),   // the page's styles hang off this class
          EditorView.contentAttributes.of({ "aria-label": box.getAttribute("aria-label"), spellcheck: "false" }),
          EditorView.updateListener.of(update => {
            if (!update.docChanged) return;
            box.value = update.state.doc.toString();
            box.dispatchEvent(new Event("input"));
          }),
          EditorView.updateListener.of(update => { if (id === "query" && (update.selectionSet || update.docChanged)) showRunLabel(); }),
        ],
      }),
    });
    box.after(view.dom);
    box.hidden = true;
    sqlEditors.set(id, { view, hint, placeholder, alone: isolateHistory.of("full") });
  }
}

$("query").value = (() => { try { return localStorage.getItem(QUERY_KEY) || DEFAULT_QUERY; } catch (e) { return DEFAULT_QUERY; } })();
$("query").addEventListener("input", () => { try { localStorage.setItem(QUERY_KEY, $("query").value); } catch (e) { /* ignore */ } });
$("query").addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") { e.preventDefault(); runQuery(); }
  else if (e.key === "Tab" && !e.shiftKey) {
    e.preventDefault();
    const el = e.target, start = el.selectionStart;
    el.setRangeText("  ", start, el.selectionEnd, "end");
    el.dispatchEvent(new Event("input"));
  }
});
$("run-query").addEventListener("click", runQuery);
for (const type of ["select", "input", "keyup", "mouseup"]) $("query").addEventListener(type, showRunLabel);   // without CodeMirror
$("result-tabs").addEventListener("click", e => { const tab = e.target.closest("[data-result]"); if (tab) showResult(Number(tab.dataset.result)); });
$("cancel-query").addEventListener("click", () => {
  if (!activeRun) return;
  activeRun.cancel();
  $("query-status").textContent = "Cancelling…";
});
const queryNote = text => { $("query-status").classList.remove("error"); $("query-status").textContent = text; };
const chooseTableFirst = () => queryNote("The Explorer shows a result, not a table of the database. Choose a table there first.");
$("insert-table").addEventListener("click", () => {
  if (meta().sql) return chooseTableFirst();
  insertSql("query", state.table);
});
$("load-chart-sql").addEventListener("click", () => {
  if (state.table === QUERY_TABLE) return chooseTableFirst();
  if (!$("sql").dataset.main) return queryNote("The Explorer has no chart now. Choose one there that can be drawn.");
  setSql("query", $("sql").dataset.main);
  focusSql("query");
});
$("export-csv").addEventListener("click", e => exportResult(e.currentTarget, "csv", csvFile));
$("export-excel").addEventListener("click", e => exportResult(e.currentTarget, "xlsx", excelFile));
$("chart-query").addEventListener("click", () => {
  $("tab-explorer").click();   // the chart is on that tab; the click also writes the address, so Back returns here
  state.table = QUERY_TABLE;
  state.filters = [];
  renderControls();
  render();
  $("chart-card").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
});

