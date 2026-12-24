/* Saves queries under a name and keeps the list of past runs. serve.py keeps the saved ones in a file,
   so they are still there in another browser. */
// ---------------------------------------------------------------- saved queries and run history
// Saved queries are shared by every server and port (the shared store below); the history is kept for this address only.
const SAVED_KEY = `${SHORT_NAME}-saved-v1`;       // [{ name, sql, at }]
const HISTORY_KEY = `${SHORT_NAME}-history-v1`;   // [{ sql, at, rows, columns, ms, capped }], newest first
const LIBRARY_KEY = `${SHORT_NAME}-library-v1`;   // { open }
const HISTORY_LIMIT = 200;
const library = {
  loaded: "",       // the saved query last loaded or saved, offered as the name to save under
  saveSql: null,    // the SQL the open form saves; null for what the editor holds
  replace: "",      // the name the viewer has been asked about overwriting
  removed: null,    // { key, entries } that Undo puts back
};

// ---------------------------------------------------------------- shared store
// Saved queries and saved charts are kept by serve.py in one file
// (/__state__), so every server and port the page is opened on sees the same lists; localStorage belongs to one
// address. localStorage still holds a copy, and is all there is when the server keeps no store (Python's http.server).
// Each change is sent as a change (what was added or removed) to the store's latest lists, so a tab left open on
// another port does not put back what was since removed, nor drop what was since added.
const SHARED_MARK_KEY = `${SHORT_NAME}-shared-v2`;   // the id of the store this address's own lists went into
// One key per change the store has not taken: tabs that each rewrote a shared array would drop one another's.
const PENDING_PREFIX = `${SHORT_NAME}-pending-v2:`;   // + time, count, random: { key, list, op, name, entry, over | at, shown }
const shared = { none: false, queue: Promise.resolve() };   // none: this server keeps no store

const readJson = (key, fallback) => { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch (e) { return fallback; } };
const writeJson = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch (e) { return false; } };
const sameJson = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const queryList = list => Array.isArray(list) ? list.filter(e => e && typeof e.name === "string" && typeof e.sql === "string" && typeof e.at === "string") : [];
const CHARTS_KEY = `${SHORT_NAME}-charts-v1`;   // [{ name, spec, shown, at }]
const chartList = list => Array.isArray(list) ? list.filter(e => e && typeof e.name === "string" && e.spec && typeof e.spec === "object" && typeof e.at === "string") : [];
const localCharts = () => chartList(readJson(CHARTS_KEY, []));
/** This address's items added to the store's: the same content under its name (numbered or not) once; else a free number. */
function mergeLists(stored, own, content) {
  const out = [...stored];
  for (const entry of own) {
    if (out.some(e => (e.name === entry.name || e.name.replace(/ \(\d+\)$/, "") === entry.name) && sameJson(content(e), content(entry)))) continue;
    let name = entry.name;
    for (let n = 2; out.some(e => e.name === name); n++) name = `${entry.name} (${n})`;
    out.push({ ...entry, name });
  }
  return out;
}
const localQueries = () => queryList(readJson(SAVED_KEY, []));

async function fetchShared() {
  const answer = await fetch("/__state__", { cache: "no-store" });
  if (!answer.ok) throw Object.assign(new Error(`the store answered ${answer.status}`), { status: answer.status });
  return answer.json();
}
async function putShared(name, value) {
  const answer = await fetch(`/__state__/${name}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) });
  if (!answer.ok) throw Object.assign(new Error(`the store answered ${answer.status}`), { status: answer.status });
  return (await answer.json()).id;
}

const SHARED_LISTS = {
  "saved-queries": { key: SAVED_KEY, local: localQueries, clean: queryList, content: e => e.sql, redraw: () => renderLibrary(), note: "library-note" },
  "saved-charts": { key: CHARTS_KEY, local: localCharts, clean: chartList, content: e => e.spec, redraw: () => { renderBoardList(); renderBoard(); }, note: "board-note" },
};
const pendingChanges = () => Array.from({ length: localStorage.length }, (_, i) => localStorage.key(i))
  .filter(key => key.startsWith(PENDING_PREFIX)).sort().map(key => readJson(key, null)).filter(Boolean);
const dropChanges = changes => changes.forEach(c => localStorage.removeItem(c.key));
/** Stores every change, or none of them. */
function keepChanges(changes) {
  if (changes.every(c => writeJson(c.key, c))) return true;
  dropChanges(changes);
  return false;
}
let changeCount = 0;
/** One change to a list, and the version (``at``, or ``over`` for a put) it was made on. A delete or a hide carries no
    item, so it cannot put an older version back. */
function change(list, op, entry, over) {
  const key = `${PENDING_PREFIX}${Date.now()}-${String(++changeCount).padStart(6, "0")}-${Math.random().toString(36).slice(2, 8)}`;
  const what = op === "delete" ? { at: entry.at } : op === "show" ? { shown: entry.shown, at: entry.at } : { entry, over };
  return { key, list, op, name: entry.name, ...what };
}
const byName = list => [...list].sort((a, b) => a.name.localeCompare(b.name));
/** A list with changes applied in order: "put" saves under a name; "delete" removes the version that was deleted, not a
    newer one; "show" only shows or hides; "restore" (Undo) puts an item back unless the name has been taken again. */
function applyChanges(list, changes) {
  const items = new Map(list.map(e => [e.name, e])), unseen = new Map();   // newer items a late put went over
  for (const { op, name, entry, at, over, shown } of changes) {
    const held = items.get(name);
    if (op === "delete") {
      if (held?.at !== at) continue;
      if (unseen.has(name)) items.set(name, unseen.get(name)); else items.delete(name);   // its writer never saw that one
      unseen.delete(name);
    } else if (op === "show") { if (held) items.set(name, { ...held, shown }); }
    else if (op === "put" || !held) {
      if (held && held.at !== over && held.at !== entry.at && !unseen.has(name)) unseen.set(name, held);
      items.set(name, entry);
    }
  }
  return [...items.values()];
}
/** What writing ``after`` over ``before`` changes. ``added`` is "restore" for Undo. */
function changesBetween(list, before, after, added = "put") {
  const was = new Map(before.map(e => [e.name, e])), names = new Set(after.map(e => e.name));
  const op = (old, e) => !old ? added : sameJson({ ...old, shown: e.shown }, e) ? "show" : "put";
  return [...before.filter(e => !names.has(e.name)).map(e => change(list, "delete", e)),
    ...after.filter(e => !sameJson(was.get(e.name), e)).map(e => change(list, op(was.get(e.name), e), e, was.get(e.name)?.at))];
}
/** Writes one of the shared lists and queues what changed. False, with nothing written, if the browser cannot hold both. */
function writeShared(list, after, added) {
  const { key, local } = SHARED_LISTS[list], before = local();
  if (!writeJson(key, after)) return false;   // the list first: a deletion frees the room its change needs
  if (shared.none && readJson(SHARED_MARK_KEY, null) === null) return true;   // no store seen yet: a first visit takes the list
  if (!keepChanges(changesBetween(list, before, after, added))) { writeJson(key, before); return false; }
  sync();
  return true;
}
/** Brings the store and the page into step: reads the store, applies the queued changes and writes it back. */
async function flush(draw) {
  const state = await fetchShared();
  if (state.id === null || readJson(SHARED_MARK_KEY, null) !== state.id) {
    // A first visit: this address's own lists go in too, so nothing saved on one port alone is lost. Queued changes stay
    // for the names changed on the store's own version; the rest are dropped, and their items go in beside the store's.
    const earlier = pendingChanges(), kept = new Set(), own = [];
    for (const [list, { local, clean, content }] of Object.entries(SHARED_LISTS)) {
      const held = clean(state.values[list]), was = new Map(held.map(e => [e.name, e.at]));
      const made = earlier.filter(c => c.list === list);
      const on = new Set(made.filter(c => was.has(c.name) && was.get(c.name) === (c.op === "put" ? c.over : c.at)).map(c => c.name));
      made.filter(c => on.has(c.name)).forEach(c => kept.add(c.key));
      own.push(...mergeLists(held, local().filter(e => !on.has(e.name)), content).slice(held.length).map(e => change(list, "put", e)));
    }
    if (!keepChanges(own)) throw new Error("this browser’s storage is full");   // before any list is overwritten
    dropChanges(earlier.filter(c => !kept.has(c.key)));
    writeJson(SHARED_MARK_KEY, state.id);   // from here on the queue holds all this address adds
  }
  const sending = pendingChanges(), stored = {}, sent = [], refused = new Map();
  let id = state.id;
  for (const [list, { clean }] of Object.entries(SHARED_LISTS)) {
    const held = clean(state.values[list]), changes = sending.filter(c => c.list === list);
    const wanted = applyChanges(held, changes);
    stored[list] = held;
    try {
      if (!sameJson(wanted, held)) id = await putShared(list, wanted);
      stored[list] = wanted;
      sent.push(...changes);
    } catch (e) { refused.set(list, e.status); console.warn("The shared store was not updated.", e); }
  }
  // no await from here on: a change made while the store was being written is still queued, and goes on top
  dropChanges(sent);
  const left = pendingChanges();
  for (const [list, { key, local, redraw, note }] of Object.entries(SHARED_LISTS)) {
    const now = applyChanges(stored[list], left.filter(c => c.list === list));
    if (!sameJson(byName(now), byName(local()))) { writeJson(key, now); if (draw) redraw(); }
    if (refused.has(list)) sayUnsent(note, refused.get(list));
  }
  if (refused.size) return;
  if (id !== null) writeJson(SHARED_MARK_KEY, id);
  document.querySelectorAll(".not-sent").forEach(note => note.remove());
}
/** Runs one flush at a time, this origin's other tabs included; a failure leaves the queue and the page as they are. */
function sync(draw = true) {
  const run = () => navigator.locks ? navigator.locks.request(`${SHORT_NAME}-store`, () => flush(draw)) : flush(draw);
  shared.queue = shared.queue.then(run).then(() => { shared.none = false; }).catch(e => {
    shared.none = e.status === 404;   // no store here at all: stop asking on focus
    console.warn("The shared store was not updated.", e);
    for (const list of new Set(pendingChanges().map(c => c.list))) sayUnsent(SHARED_LISTS[list].note);
  });
  return shared.queue;
}
/** Adds one warning to a note, after what the page has written there. */
function say(noteId, text) {
  $(noteId).querySelector(".not-sent")?.remove();
  $(noteId).insertAdjacentHTML("beforeend", ` <span class="not-sent">${text}</span>`);
}
const sayUnsent = (noteId, status) => say(noteId, `Kept in this browser only: ${status === 413
  ? "the shared store is full. Delete a saved item to make room."
  : "the shared store did not take the change. It is sent once the store takes it."}`);
const writeCharts = (after, added) => writeShared("saved-charts", after, added);
/** Once Undo has reached the store: calls ``note`` if the store turned out to hold a newer item of that name. */
const noteIfNewer = (local, entry, note) => shared.queue.then(() => { if (local().some(e => e.name === entry.name && e.at !== entry.at)) note(); });
const refreshShared = () => { if (!shared.none || pendingChanges().length) sync(); };
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") refreshShared(); });
window.addEventListener("focus", refreshShared);
/** The daily update rebuilds the data under an open tab, whose row counts and cached columns are then the old ones. */
async function noticeRebuild() {
  const served = await fetch(DATA.data_file, { cache: "no-store" }).then(r => (r.ok ? r.json() : null)).catch(() => null);
  if (!served?.built || served.built === DATA.built || $("rebuilt")) return;
  document.body.insertAdjacentHTML("beforeend", `<p id="rebuilt" role="alert" style="position:fixed;right:16px;bottom:16px;z-index:100;padding:10px 14px;border-radius:8px;background:var(--accent);color:var(--on-accent)">The data was rebuilt. <button type="button" onclick="location.reload()">Reload</button></p>`);
}
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") noticeRebuild(); });
window.addEventListener("focus", noticeRebuild);
await sync(false);   // the store's lists, before the page draws them

function readStored(key) {
  try {
    const list = JSON.parse(localStorage.getItem(key));
    return Array.isArray(list) ? list.filter(e => e && typeof e.sql === "string" && typeof e.at === "string") : [];
  } catch (e) { return []; }
}
function writeStored(key, list, added) {
  return key === SAVED_KEY ? writeShared("saved-queries", queryList(list), added) : writeJson(key, list);
}
const savedQueries = () => readStored(SAVED_KEY).filter(e => typeof e.name === "string").sort((a, b) => a.name.localeCompare(b.name));
const runHistory = () => readStored(HISTORY_KEY);

/** Adds a successful run to the history; the oldest ones make room if the browser's store is full. */
function recordRun(entry) {
  const list = [entry, ...runHistory()].slice(0, HISTORY_LIMIT);
  while (list.length && !writeStored(HISTORY_KEY, list)) list.length = Math.floor(list.length / 2);
  renderLibrary();
}

const whenText = at => new Date(at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" });
const durationText = ms => ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
const oneLine = sql => sql.replace(/\s+/g, " ").trim().slice(0, 300);
const sqlPreview = sql => `<code class="lib-sql" title="${esc(sql.slice(0, 2000))}">${esc(oneLine(sql))}</code>`;
const linkButton = (data, value, label, about) => `<button type="button" class="link" data-${data}="${esc(value)}" aria-label="${esc(about)}">${label}</button>`;

function renderLibrary() {
  const saved = savedQueries(), history = runHistory();
  $("library-count").textContent = `· ${saved.length} saved · ${history.length} run${history.length === 1 ? "" : "s"}`;
  $("saved-list").innerHTML = saved.length
    ? saved.map(e => `<li><span class="lib-main"><button type="button" class="link lib-name" data-load-saved="${esc(e.name)}">${esc(e.name)}</button>${sqlPreview(e.sql)}</span>` +
        `<span class="lib-actions">${linkButton("delete-saved", e.name, "Delete", `Delete ${e.name}`)}</span></li>`).join("")
    : `<li class="table-meta">Nothing saved yet. Save query keeps what is in the editor under a name.</li>`;
  $("history-list").innerHTML = history.length
    ? history.map(e => {
        const counts = `${Number(e.rows).toLocaleString()} row${e.rows === 1 ? "" : "s"}${e.capped ? " (the first ones kept)" : ""} · ${e.columns} column${e.columns === 1 ? "" : "s"} · ${durationText(e.ms)}`;
        return `<li><span class="lib-main"><span class="table-meta">${esc(whenText(e.at))} · ${esc(counts)}</span>${sqlPreview(e.sql)}</span>` +
          `<span class="lib-actions">${linkButton("load-run", e.at, "Load", `Load the query run ${whenText(e.at)}`)}${linkButton("save-run", e.at, "Save", `Save the query run ${whenText(e.at)}`)}</span></li>`;
      }).join("")
    : `<li class="table-meta">Each run that succeeds is listed here, newest first (the last ${HISTORY_LIMIT}).</li>`;
  $("history-clear").hidden = !history.length;
}

function libraryNote(text, undo = false) {
  $("library-note").innerHTML = `${esc(text)}${undo ? ` <button type="button" class="link" id="library-undo">Undo</button>` : ""}`;
}
/** Puts a kept query in the editor; the editor's undo brings back what it replaced. */
function loadQuery(sql, what) {
  setSql("query", sql);
  focusSql("query");
  libraryNote(`Loaded ${what}. Cmd+Z in the editor brings back the query it replaced.`);
}
function openSave(sql = null, name = library.loaded) {
  library.saveSql = sql;
  library.replace = "";
  $("save-form").hidden = false;
  $("save-confirm").textContent = "Save";
  $("save-name").value = name;
  libraryNote("");
  $("save-name").focus();
  $("save-name").select();
}
function closeSave() {
  $("save-form").hidden = true;
  library.saveSql = null;
  library.replace = "";
}
function saveQuery() {
  const name = $("save-name").value.trim(), sql = library.saveSql ?? $("query").value;
  if (!name) { libraryNote("Type a name first."); return; }
  if (!sql.trim()) { libraryNote("The query box is empty."); return; }
  const saved = savedQueries(), existing = saved.find(e => e.name === name);
  if (existing && existing.sql !== sql && library.replace !== name) {
    library.replace = name;
    $("save-confirm").textContent = "Replace";
    libraryNote(`“${name}” already holds a different query. Press Replace to overwrite it, or change the name.`);
    return;
  }
  const entry = { name, sql, at: new Date().toISOString() };
  if (!writeStored(SAVED_KEY, [...saved.filter(e => e.name !== name), entry])) {
    libraryNote("The browser would not store it: its storage may be full. Clearing the history frees some.");
    return;
  }
  library.loaded = name;
  closeSave();
  renderLibrary();
  libraryNote(`Saved “${name}”.`);
}
/** Removes entries from one of the two lists, keeping them for Undo. */
function removeStored(key, gone, text) {
  const list = readStored(key);
  library.removed = { key, entries: list.filter(gone) };
  const stored = writeStored(key, list.filter(e => !gone(e)));
  renderLibrary();
  libraryNote(stored ? text : "Not deleted: the browser’s storage is full.", stored);
}
function undoRemove() {
  if (!library.removed) return;
  const { key, entries } = library.removed, now = readStored(key);
  // a query saved again under the same name since then stays as it is now
  const back = entries.filter(e => !now.some(n => key === SAVED_KEY ? n.name === e.name : n.at === e.at));
  const list = [...now, ...back];
  if (key === HISTORY_KEY) list.sort((a, b) => b.at.localeCompare(a.at));
  const stored = writeStored(key, list, "restore");
  if (stored) library.removed = null;
  renderLibrary();
  const newer = "Saved again since: the newer one stays.";
  libraryNote(!stored ? "The browser would not store it again." : back.length < entries.length ? newer : "Put back.", !stored);
  if (stored && back.length) noteIfNewer(localQueries, back[0], () => libraryNote(newer));
}

function startLibrary() {
  const box = $("library");
  try { box.open = JSON.parse(localStorage.getItem(LIBRARY_KEY))?.open === true; } catch (e) { box.open = false; }
  box.addEventListener("toggle", () => { writeStored(LIBRARY_KEY, { open: box.open }); });
  $("save-query").addEventListener("click", () => openSave());
  $("save-close").addEventListener("click", () => { closeSave(); libraryNote(""); });
  $("save-form").addEventListener("submit", e => { e.preventDefault(); saveQuery(); });
  $("save-form").addEventListener("keydown", e => { if (e.key === "Escape") { closeSave(); libraryNote(""); focusSql("query"); } });
  $("save-name").addEventListener("input", () => { library.replace = ""; $("save-confirm").textContent = "Save"; });
  $("history-clear").addEventListener("click", () => removeStored(HISTORY_KEY, () => true, "History cleared."));
  $("library-note").addEventListener("click", e => { if (e.target.id === "library-undo") undoRemove(); });
  box.addEventListener("click", e => {
    const button = e.target.closest("button"); if (!button) return;
    const { loadSaved, deleteSaved, loadRun, saveRun } = button.dataset;
    if (loadSaved !== undefined) {
      const entry = savedQueries().find(s => s.name === loadSaved);
      if (entry) { library.loaded = entry.name; closeSave(); loadQuery(entry.sql, `“${entry.name}”`); }
    } else if (deleteSaved !== undefined) {
      removeStored(SAVED_KEY, s => s.name === deleteSaved, `Deleted “${deleteSaved}”.`);
    } else if (loadRun !== undefined || saveRun !== undefined) {
      const entry = runHistory().find(h => h.at === (loadRun ?? saveRun));
      if (!entry) return;
      if (loadRun !== undefined) { library.loaded = ""; closeSave(); loadQuery(entry.sql, `the query run ${whenText(entry.at)}`); }
      else openSave(entry.sql, "");
    }
  });
  addEventListener("storage", e => { if (e.key === SAVED_KEY || e.key === HISTORY_KEY) renderLibrary(); });
  renderLibrary();
}

