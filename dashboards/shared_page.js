/* ---------- shared by the feature-power and win-explainer pages ---------- */
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const isNil = (v) => v === null || v === undefined || (typeof v === "number" && Number.isNaN(v));

/* One definition bubble for the page: shown on hover or keyboard focus of any [data-defn]. */
const defnTip = document.createElement("div");
defnTip.id = "defn";
defnTip.setAttribute("role", "tooltip");
defnTip.hidden = true;
document.body.append(defnTip);
function showDefn(target) {
  defnTip.textContent = target.dataset.defn;
  defnTip.hidden = false;
  const box = target.getBoundingClientRect();
  const tip = defnTip.getBoundingClientRect();
  const left = Math.max(16, Math.min(box.left, window.innerWidth - tip.width - 16));
  const below = box.bottom + 6;
  defnTip.style.left = `${left}px`;
  defnTip.style.top = `${below + tip.height > window.innerHeight ? Math.max(8, box.top - tip.height - 6) : below}px`;
}
const hideDefn = () => { defnTip.hidden = true; };
document.addEventListener("pointerover", (event) => { const t = event.target.closest && event.target.closest("[data-defn]"); if (t) showDefn(t); });
document.addEventListener("pointerout", (event) => { if (event.target.closest && event.target.closest("[data-defn]")) hideDefn(); });
document.addEventListener("focusin", (event) => { const t = event.target.closest && event.target.closest("[data-defn]"); if (t) showDefn(t); });
document.addEventListener("focusout", hideDefn);
document.addEventListener("scroll", hideDefn, true);

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function compareValues(a, b) {
  const na = isNil(a), nb = isNil(b);
  if (na || nb) return (na ? 1 : 0) - (nb ? 1 : 0);
  if (typeof a === "string") return a.localeCompare(b);
  return a - b;
}

/* A sortable table. Columns: {id, label, num, mono, get(row), text(row), fmt(value, row), heat(value)} */
function table(columns, rows, options = {}) {
  let data = rows;
  const thead = el("thead");
  const tbody = el("tbody");
  let key = options.sort ? options.sort.id : null;
  let direction = options.sort ? options.sort.dir : -1;
  const headers = columns.map((column) => {
    const th = el("th", { scope: "col", class: column.num ? "num" : "" }, [column.label]);
    if (column.sortable !== false) {
      th.classList.add("sortable");
      th.tabIndex = 0;
      const activate = () => {
        if (key === column.id) direction = -direction;
        else { key = column.id; direction = -1; }
        draw();
      };
      th.addEventListener("click", activate);
      th.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); activate(); }
      });
    }
    return th;
  });
  thead.append(el("tr", {}, headers));
  const valueOf = (row, column) => (column.get ? column.get(row) : row[column.id]);
  function draw() {
    const sortColumn = columns.find((column) => column.id === key);
    const ordered = sortColumn
      ? [...data].sort((a, b) => {
          const va = valueOf(a, sortColumn), vb = valueOf(b, sortColumn);
          if (isNil(va) || isNil(vb)) return compareValues(va, vb);
          return direction * compareValues(va, vb);
        })
      : data;
    tbody.replaceChildren(
      ...ordered.map((row) =>
        el("tr", {}, columns.map((column) => {
          const value = valueOf(row, column);
          let content;
          if (column.text) content = column.text(row);
          else if (column.fmt) content = column.fmt(value, row);
          else content = isNil(value) ? "–" : String(value);
          const cell = el("td", { class: [column.num ? "num" : "", column.mono ? "mono" : "", column.heat ? "heat" : ""].join(" ").trim() }, [content]);
          if (column.defn) {
            const text = column.defn(row);
            if (text) { cell.dataset.defn = text; cell.tabIndex = 0; }
          }
          if (column.heat) {
            const color = column.heat(value);
            if (color) cell.style.background = color;
          }
          return cell;
        })),
      ),
    );
    headers.forEach((th, index) => {
      const column = columns[index];
      if (column.sortable === false) return;
      th.setAttribute("aria-sort", column.id === key ? (direction === 1 ? "ascending" : "descending") : "none");
    });
  }
  const wrap = el("div", { class: "table-wrap" });
  wrap.append(el("table", { class: "data" }, [thead, tbody]));
  draw();
  return {
    node: wrap,
    setRows(newRows) {
      data = newRows;
      draw();
    },
  };
}

const charts = new Map();
function chartOn(canvasId, config) {
  if (charts.has(canvasId)) charts.get(canvasId).destroy();
  const chart = new Chart(document.getElementById(canvasId), config);
  charts.set(canvasId, chart);
  return chart;
}

function applyChartDefaults() {
  Chart.defaults.font.family = css("--body") || "sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.color = css("--ink-2");
  Chart.defaults.borderColor = css("--grid");
}
