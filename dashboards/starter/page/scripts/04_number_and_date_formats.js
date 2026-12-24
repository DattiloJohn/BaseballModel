/* Decides how a number or a date is written on the page, for example 1234.5, 12,345 or 2026-12-16. */
// ---------------------------------------------------------------- formatting
function fmt(v) {
  if (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v))) return "–";
  if (typeof v !== "number") return String(v);
  const a = Math.abs(v);
  if (a >= 1e5) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (a >= 100) return v.toLocaleString(undefined, { maximumFractionDigits: 1, useGrouping: a >= 10000 });   // 2021, not 2,021
  if (a >= 1) return v.toLocaleString(undefined, { maximumFractionDigits: 3 });
  return v.toLocaleString(undefined, { maximumSignificantDigits: 4 });
}
function fmtDate(ms, bucket) {
  const d = new Date(ms);
  const iso = d.toISOString();
  if (bucket === "year") return iso.slice(0, 4);
  if (bucket === "month") return iso.slice(0, 7);
  return iso.slice(0, 10);
}
/** A number with its sign: +1.25, −0.40. */
const signed = (v, d = 2) => finite(v) ? `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(d)}` : "–";
function fmtValue(v, role) { return role === "date" && finite(v) ? fmtDate(v) : fmt(v); }
/** A number with its word: 1 row, 2,000 rows. */
function counted(n, word) { return `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`; }

