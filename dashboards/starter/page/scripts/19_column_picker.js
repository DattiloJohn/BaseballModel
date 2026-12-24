/* The search box that opens when the viewer picks a column, with each column's description at the bottom.
   The descriptions come from column_descriptions.csv. */
// ---------------------------------------------------------------- column picker
// A searchable list in place of the browser's dropdown, so every column's definition shows
// while you hover or arrow through the choices.
function pickerButton(id, value, data) {
  const attrs = Object.entries(data).map(([k, v]) => ` data-${k}="${esc(v)}"`).join("");
  let name, role;
  if (Array.isArray(value) && data.join) { name = value.length ? value.join(data.join) : "None"; role = "choose"; }
  else if (Array.isArray(value)) { name = multiLabel(value.length, Number(data.total)); role = "choose"; }
  else if (!value) { name = "None"; role = ""; }
  else { name = value; role = roleLabel(columnInfo(value)?.role); }
  const label = ` aria-label="${esc(`${data.label || "Column"}: ${name}`)}"`;
  return `<button type="button" class="picker" id="${id}" data-picker${attrs} aria-haspopup="listbox" aria-expanded="false"${label}>` +
    `<span class="name">${esc(name)}</span><span class="role">${role} ▾</span></button>`;
}
const ROLE_NAMES = { numeric: "numbers", date: "dates", category: "text" };
const ELSEWHERE = {
  category: "Use it as Bars' category, Box plot's By category, a Split by / Color by, in Rows, or as a filter.",
  date: "Use it as Trend's or Scatter's X, in a Histogram, in Rows, or as a filter.",
  numeric: "Use it in a Histogram, Scatter, Trend, Box plot or Correlation.",
};
function unusableReason(role, roles) {
  const kind = { numeric: "A number column", date: "A date column", category: "A text column" }[role] || "This column";
  const wants = roles.map(r => ROLE_NAMES[r]).join(" or ");
  return `Not usable here: ${kind.toLowerCase()}, and this picker takes ${wants}. ${ELSEWHERE[role] || ""}`;
}
function multiLabel(count, total) {
  return total && count === total ? `All ${total} columns` : `${count} column${count === 1 ? "" : "s"} chosen`;
}
function roleLabel(role) { return role === "category" ? "text" : role || ""; }

const picker = (() => {
  const pop = document.createElement("div");
  pop.className = "picker-pop";
  pop.hidden = true;
  pop.innerHTML = `<input type="search" id="picker-search" placeholder="Search names and definitions" aria-label="Search columns" autocomplete="off">` +
    `<div class="picker-tools" id="picker-tools" hidden><button type="button" class="link" id="picker-all">Select all</button><button type="button" class="link" id="picker-none">Clear</button><span class="table-meta" id="picker-count"></span></div>` +
    `<ul role="listbox" id="picker-list"></ul><div class="picker-def" id="picker-def" aria-live="polite"></div>`;
  document.body.append(pop);
  return { pop, search: pop.querySelector("input"), list: pop.querySelector("ul"), def: pop.querySelector(".picker-def"), anchor: null, items: [], active: -1, chosen: null };
})();

function openPicker(anchor) {
  const d = anchor.dataset, roles = d.roles.split(",");
  picker.anchor = anchor;
  picker.multiple = d.kind === "multi";
  picker.max = Number(d.max || 40);
  picker.chosen = picker.multiple ? new Set(state.fields[d.key]) : null;
  picker.current = d.kind === "filter" ? state.filters[Number(d.index)].column : d.kind === "field" ? state.fields[d.key] : null;
  // Every column is listed; the ones this picker cannot use are greyed out with the reason.
  picker.all = [
    ...(d.optional ? [{ name: "", role: "", definition: "No column." }] : []),
    ...meta().columns.map(c => ({ ...c, reason: roles.includes(c.role) ? "" : unusableReason(c.role, roles) })),
  ];
  picker.usable = picker.all.filter(c => !c.reason).length;
  picker.search.value = "";
  filterPicker();
  picker.pop.hidden = false;
  anchor.setAttribute("aria-expanded", "true");
  placePicker();
  picker.search.focus();
}
function closePicker(apply = true) {
  if (picker.pop.hidden) return;
  picker.pop.hidden = true;
  const anchor = picker.anchor;
  anchor.setAttribute("aria-expanded", "false");
  if (apply && picker.multiple) {
    const chosen = [...picker.chosen];   // in the order they were picked
    if (chosen.join("|") !== state.fields[anchor.dataset.key].join("|")) setField(anchor.dataset.key, chosen);
  }
  anchor.focus();
}
function placePicker() {
  const r = picker.anchor.getBoundingClientRect();
  const width = Math.min(Math.max(r.width, 400), innerWidth - 16);
  const left = Math.min(Math.max(8, r.left), innerWidth - width - 8);
  picker.pop.style.width = `${width}px`;
  picker.pop.style.left = `${left}px`;
  const below = innerHeight - r.bottom - 8, above = r.top - 8;
  const height = Math.min(picker.pop.scrollHeight, 420);
  if (below >= Math.min(height, 300) || below >= above) { picker.pop.style.top = `${r.bottom + 4}px`; picker.pop.style.bottom = ""; picker.pop.style.maxHeight = `${below - 4}px`; }
  else { picker.pop.style.top = ""; picker.pop.style.bottom = `${innerHeight - r.top + 4}px`; picker.pop.style.maxHeight = `${above - 4}px`; }
}
function filterPicker() {
  document.getElementById("picker-tools").hidden = !picker.multiple;
  const q = picker.search.value.trim().toLowerCase();
  picker.items = q ? picker.all.filter(c => c.name.toLowerCase().includes(q) || (c.definition || "").toLowerCase().includes(q)) : picker.all;
  // name matches first, then definitions where the words come earliest
  if (q) {
    const byName = picker.items.filter(c => c.name.toLowerCase().includes(q));
    const byDefinition = picker.items.filter(c => !c.name.toLowerCase().includes(q))
      .sort((a, b) => a.definition.toLowerCase().indexOf(q) - b.definition.toLowerCase().indexOf(q));
    picker.items = [...byName, ...byDefinition];
  }
  const isChosen = c => picker.multiple ? picker.chosen.has(c.name) : c.name === (picker.current || "");
  picker.list.innerHTML = picker.items.length
    ? picker.items.map((c, i) => `<li role="option" id="picker-opt-${i}" data-i="${i}" aria-selected="${isChosen(c)}"${c.reason ? ` class="unusable" aria-disabled="true"` : ""}><span>${esc(c.name || "None")}</span><span class="role">${roleLabel(c.role)}</span></li>`).join("")
    : `<li class="empty" aria-disabled="true">No column matches “${esc(picker.search.value)}”.</li>`;
  if (picker.multiple) {
    const usable = picker.all.filter(c => !c.reason && c.name).length;
    document.getElementById("picker-count").textContent = `${picker.chosen.size} of ${usable} chosen`;
  }
  const chosenAt = picker.items.findIndex(isChosen);
  const firstUsable = picker.items.findIndex(c => !c.reason);
  setActive(chosenAt >= 0 ? chosenAt : Math.max(0, firstUsable), true);
  picker.search.placeholder = `Search ${picker.all.length} columns (${picker.usable} usable here)`;
}
function setActive(i, scroll) {
  picker.list.querySelector(".active")?.classList.remove("active");
  picker.active = picker.items.length ? Math.max(0, Math.min(i, picker.items.length - 1)) : -1;
  const c = picker.items[picker.active];
  if (!c) { picker.def.innerHTML = ""; return; }
  const li = picker.list.querySelector(`[data-i="${picker.active}"]`);
  li.classList.add("active");
  picker.search.setAttribute("aria-activedescendant", li.id);
  if (scroll) li.scrollIntoView({ block: "nearest" });
  picker.def.innerHTML = c.name
    ? `<b>${esc(c.name)}</b>${esc(c.definition || "")}${c.reason ? `<span class="why">${esc(c.reason)}</span>` : ""}`
    : "No column.";
}
function choose(i) {
  const c = picker.items[i]; if (!c || c.reason) return;   // a greyed-out column only explains itself
  const d = picker.anchor.dataset;
  if (picker.multiple) {
    if (picker.chosen.has(c.name)) picker.chosen.delete(c.name);
    else if (picker.chosen.size < picker.max) picker.chosen.add(c.name);
    picker.list.querySelector(`[data-i="${i}"]`).setAttribute("aria-selected", picker.chosen.has(c.name));
    const joiner = picker.anchor.dataset.join;
    picker.anchor.querySelector(".name").textContent = joiner
      ? ([...picker.chosen].join(joiner) || "None")
      : multiLabel(picker.chosen.size, Number(picker.anchor.dataset.total));
    const usable = picker.all.filter(x => !x.reason && x.name).length;
    document.getElementById("picker-count").textContent = `${picker.chosen.size} of ${usable} chosen`;
    return;
  }
  closePicker(false);
  if (d.kind === "filter") {
    state.filters[Number(d.index)] = { column: c.name };
    renderFilters();
    document.getElementById(`filter-${d.index}-column`)?.focus();
    render();
  }
  else setField(d.key, c.name);
}
picker.search.addEventListener("input", filterPicker);
picker.search.addEventListener("keydown", e => {
  if (e.key === "ArrowDown") { e.preventDefault(); setActive(picker.active + 1, true); }
  else if (e.key === "ArrowUp") { e.preventDefault(); setActive(picker.active - 1, true); }
  else if (e.key === "PageDown") { e.preventDefault(); setActive(picker.active + 10, true); }
  else if (e.key === "PageUp") { e.preventDefault(); setActive(picker.active - 10, true); }
  else if (e.key === "Enter") { e.preventDefault(); choose(picker.active); }
  else if (e.key === "Escape") { e.preventDefault(); closePicker(); }
  else if (e.key === "Tab") closePicker();
});
picker.list.addEventListener("mousemove", e => {
  const li = e.target.closest("li[data-i]");
  if (li && Number(li.dataset.i) !== picker.active) setActive(Number(li.dataset.i), false);
});
picker.list.addEventListener("click", e => { const li = e.target.closest("li[data-i]"); if (li) choose(Number(li.dataset.i)); });
// Select all / Clear act on the columns the search shows (usable ones only), up to the picker's maximum.
function bulkChoose(select) {
  for (const c of picker.items) {
    if (c.reason || !c.name) continue;
    if (select && picker.chosen.size < picker.max) picker.chosen.add(c.name);
    if (!select) picker.chosen.delete(c.name);
  }
  const keepSearch = picker.search.value;
  filterPicker();
  picker.search.value = keepSearch;
  const joiner = picker.anchor.dataset.join;
  picker.anchor.querySelector(".name").textContent = joiner
    ? ([...picker.chosen].join(joiner) || "None")
    : multiLabel(picker.chosen.size, Number(picker.anchor.dataset.total));
  picker.search.focus();
}
document.getElementById("picker-all").addEventListener("click", () => bulkChoose(true));
document.getElementById("picker-none").addEventListener("click", () => bulkChoose(false));
document.addEventListener("mousedown", e => {
  if (!picker.pop.hidden && !picker.pop.contains(e.target) && !picker.anchor.contains(e.target)) closePicker();
});
document.addEventListener("click", e => {
  const anchor = e.target.closest("button[data-picker]");
  if (!anchor) return;
  if (!picker.pop.hidden && picker.anchor === anchor) closePicker(); else { closePicker(); openPicker(anchor); }
});
addEventListener("resize", () => { if (!picker.pop.hidden) placePicker(); });
document.addEventListener("scroll", e => { if (!picker.pop.hidden && !picker.pop.contains(e.target)) closePicker(); }, true);

