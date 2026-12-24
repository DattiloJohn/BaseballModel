/* Runs a built dashboard page's scripts in Node, with a stand-in for the browser, then an expression of the test's.
   node run_dashboard_page.mjs <page.html> <expression>: prints the expression's value as JSON. An error stops it. */
import { readFileSync } from "node:fs";

const [, , file, expression] = process.argv;
const page = readFileSync(file, "utf8");
const [, themes] = page.match(/<script>\n([\s\S]*?)<\/script>/);
const [, scripts] = page.match(/<script type="module">\n([\s\S]*?)<\/script>/);

let written = page.replace(scripts, "");   // the HTML so far: the page's own, then what its scripts add
/** Answers anything: every property, call and "new" gives another stand-in, unless `start` or an assignment set it. */
function standIn(start = {}) {
  const known = { length: 0, textContent: "", innerHTML: "", value: "", id: "", hidden: false, then: undefined, dataset: {},
    scrollWidth: 1, clientWidth: 1, [Symbol.iterator]: () => [].values(), [Symbol.toPrimitive]: () => "",
    insertAdjacentHTML: (_, html) => { written += html; }, ...start };
  return new Proxy(function () {}, {
    get: (_, key) => (key in known ? known[key] : (known[key] = standIn())),
    set: (_, key, value) => { known[key] = value; if (key === "innerHTML") written += value; return true; },
    apply: () => standIn(),
    construct: () => standIn(),
  });
}
const elements = {};
const textOf = id => page.match(new RegExp(`id="${id}">(.*?)</script>`))?.[1] ?? "";
const getElementById = id => (written.includes(`id="${id}"`) ? (elements[id] ??= standIn({ id, textContent: textOf(id) })) : null);
const [, dashboard, theme, size] = page.match(/<html[^>]*data-dashboard="([^"]*)"[^>]*data-first-theme="([^"]*)"[^>]*data-first-text-size="([^"]*)"/);
const stored = new Map();
const storage = { getItem: key => stored.get(key) ?? null, setItem: (key, text) => { stored.set(key, text); }, removeItem: key => { stored.delete(key); } };
Object.assign(globalThis, {
  window: globalThis, localStorage: storage, sessionStorage: storage, location: new URL("http://127.0.0.1/"),
  document: standIn({ getElementById, querySelectorAll: () => [], documentElement: standIn({ dataset: { dashboard, firstTheme: theme, firstTextSize: size } }) }),
  matchMedia: standIn(), getComputedStyle: standIn(), requestAnimationFrame() {}, addEventListener() {}, innerWidth: 1000, innerHeight: 800,
  Chart: standIn(), ResizeObserver: standIn(), MutationObserver: standIn(), IntersectionObserver: standIn(), parquetRead() {},
  fetch: async () => ({ ok: true, status: 200, json: async () => ({ id: "store", values: {} }) }),
});
console.error = (...problem) => { throw new Error(problem.join(" ")); };
(0, eval)(themes);
const AsyncFunction = (async () => {}).constructor;
const value = await new AsyncFunction(`${scripts.replace(/^import .*$/gm, "")}\nreturn (${expression});`)();
process.stdout.write(JSON.stringify(value, (_, v) => (typeof v === "bigint" ? `${v}n` : v)));
process.exit(0);
