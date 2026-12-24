/* Connects the Explorer's buttons to what they do, and switches between the tabs at the top. */
// ---------------------------------------------------------------- events
$("table-search").addEventListener("input", renderTableSelect);
$("table").addEventListener("change", e => {
  if (!e.target.value) return;
  state.table = e.target.value;
  state.filters = state.filters.filter(f => columnInfo(f.column));
  renderControls(); render();
});
$("chart-types").addEventListener("click", e => {
  const b = e.target.closest("button[data-chart]"); if (!b) return;
  state.chart = b.dataset.chart;
  renderControls(); render();
});
function setField(key, value) {
  state.fields[key] = value;
  const help = document.getElementById(`field-${key}-def`);
  if (help) help.textContent = defOf(value);
  const isPicker = Array.isArray(value) || document.getElementById(`field-${key}`)?.dataset.picker !== undefined;
  if (key === "agg" || isPicker) { ensureFields(); renderFields(); renderOptions(); }
  if (isPicker) document.querySelector(`[data-key="${key}"]`)?.focus();
  render();
}
$("fields").addEventListener("change", e => {
  const el = e.target, key = el.dataset.field; if (!key) return;
  if (el.multiple) {
    const max = CHARTS[state.chart].fields.find(f => `${f.id}_${state.chart}` === key)?.max ?? 40;
    state.fields[key] = [...el.selectedOptions].map(o => o.value).slice(0, max);
  } else if (el.type === "checkbox") state.fields[key] = el.checked;
  else if (el.type === "number") state.fields[key] = Number(el.value);
  else state.fields[key] = el.value;
  const help = document.getElementById(`${el.id}-def`);
  if (help) help.textContent = defOf(el.value);
  if (key === "agg") { ensureFields(); renderFields(); renderOptions(); }
  render();
});
$("add-filter").addEventListener("click", () => {
  const first = meta().columns.find(c => /season|year/i.test(c.name)) || meta().columns.find(c => c.role !== "category") || meta().columns[0];
  state.filters.push({ column: first.name });
  renderFilters();
});
let filterTimer = null;
function onFilterEdit(e) {
  const el = e.target, i = el.dataset.filter; if (i === undefined) return;
  const f = state.filters[Number(i)];
  if (el.dataset.key === "column") { state.filters[Number(i)] = { column: el.value }; renderFilters(); render(); return; }
  f[el.dataset.key] = el.value;
  clearTimeout(filterTimer); filterTimer = setTimeout(render, e.type === "input" ? 350 : 0);
}
$("filters").addEventListener("input", onFilterEdit);
$("filters").addEventListener("change", onFilterEdit);
$("filters").addEventListener("click", e => {
  const b = e.target.closest("button[data-remove]"); if (!b) return;
  state.filters.splice(Number(b.dataset.remove), 1);
  renderFilters(); render();
});
$("copy-sql").addEventListener("click", async () => {
  const text = $("sql").textContent;
  try { await navigator.clipboard.writeText(text); $("copy-note").textContent = "Copied."; }
  catch (e) {
    const r = document.createRange(); r.selectNodeContents($("sql"));
    const s = getSelection(); s.removeAllRanges(); s.addRange(r);
    $("copy-note").textContent = "Selected: press Cmd/Ctrl-C to copy.";
  }
});
// Redraw in the other theme's colors when the viewer switches; a hidden Explorer has no width to draw to, so it waits.
let redrawPending = false;
const rerender = () => {
  redrawPending = $("explorer-panel").hidden;
  if (!redrawPending) { render(); renderBoard(); }
};
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerender);
new MutationObserver(rerender).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

// ---------------------------------------------------------------- tabs
// Every tab after "Explorer" registers a build function, called the first time its tab opens. It may return
// { show, hide }, called each time the tab is shown or left. The address is #tab=<name>; the
// explorer has none.
const tabs = (() => {
  const builders = new Map(), controls = new Map();
  let current = "explorer";

  const buttons = () => Object.fromEntries([...document.querySelectorAll("#tabs [role=tab]")].map(b => [b.dataset.tab, b]));
  const panel = name => $(`${name}-panel`);
  /** The tab an address names: #tab=<name>, otherwise the explorer. */
  const named = () => {
    const name = new URLSearchParams(location.hash.slice(1)).get("tab");
    return builders.has(name) ? name : "explorer";
  };
  function show(name, writeAddress) {
    controls.get(current)?.hide?.();
    current = name;
    for (const [key, button] of Object.entries(buttons())) {
      panel(key).hidden = key !== name;
      button.setAttribute("aria-selected", String(key === name));
    }
    if (name !== "explorer" && !controls.has(name)) controls.set(name, builders.get(name)(panel(name)) ?? {});   // after unhiding: a hidden canvas has no layout to draw
    if (writeAddress) {
      const address = name === "explorer" ? "" : `#tab=${name}`;
      if (location.hash !== address) history.pushState(null, "", address || location.pathname + location.search);
    }
    if (name === "explorer") {
      window.dispatchEvent(new Event("resize"));   // charts measured while hidden
      if (redrawPending) rerender();
    } else controls.get(name).show?.();
  }
  return {
    register: (name, build) => builders.set(name, build),
    /** Wire the tab bar and open the tab the address names; call once every tab is registered. */
    start() {
      for (const [name, button] of Object.entries(buttons())) button.addEventListener("click", () => show(name, true));
      window.addEventListener("hashchange", () => { if (named() !== current) show(named(), false); });
      $("tabs").hidden = false;
      if (named() !== "explorer") show(named(), false);
    },
  };
})();

