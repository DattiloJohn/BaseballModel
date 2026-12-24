/* Fetches the numbers. Each table is a separate data file; this file reads only the columns a chart needs,
   so a big table opens quickly, and it says so on the page when something cannot be read. */
// ---------------------------------------------------------------- data loading
const fileCache = new Map();
const columnCache = new Map();
/** Puts ``used`` last in the cache and drops the least recently used other columns until the cache fits ``budget``. */
function keepRecent(cache, used, budget, droppable) {
  for (const [key, values] of used) { cache.delete(key); cache.set(key, values); }
  let cells = 0;
  for (const values of cache.values()) cells += values.length;
  for (const [key, values] of cache) {
    if (cells <= budget) break;
    if (used.has(key) || !droppable(key)) continue;
    cache.delete(key); cells -= values.length;
  }
}

const fileUrl = name => new URL(`${DATA.folder}/${encodeURIComponent(name)}`, location.href).href;

// A new build replaces the files, so a page opened before it can ask for one that is no longer there.
const fileError = (what, name, status) => new Error(status === 404
  ? `${what} ${name}: the data was updated after this page was opened. Reload the page.`
  : `${what} ${name} (HTTP ${status}).`);

// A file marked range_read (tables too large to load whole) is never loaded whole: hyparquet and
// DuckDB ask the server for the byte ranges of the columns they need. That needs a server that answers
// Range requests (serve.py, next to the page); Python's http.server sends the whole file instead.
let rangeSupport = null;
function checkRangeSupport(name) {
  rangeSupport ||= fetch(fileUrl(name), { headers: { Range: "bytes=0-3" }, cache: "no-store" }).then(async r => {
    if (r.status === 206) { await r.arrayBuffer(); return; }
    r.body?.cancel();   // a server without ranges is sending the whole file: stop it
    if (r.status === 404) throw fileError("Could not load", name, r.status);
    throw new Error("The largest tables are read a piece at a time, which this web server does not support. Open the page through its own server, serve.py (START_HERE.md shows the command).");
  }).catch(e => { rangeSupport = null; throw e; });
  return rangeSupport;
}

/** hyparquet's AsyncBuffer over HTTP byte ranges: only the slices it asks for are fetched. */
async function rangeBuffer(name, byteLength) {
  await checkRangeSupport(name);
  const url = fileUrl(name);
  return {
    byteLength,
    async slice(start, end = byteLength) {
      const r = await fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` } });
      if (r.status !== 206) throw fileError("Could not read part of", name, r.status);
      return r.arrayBuffer();
    },
  };
}

function fileBuffer(name) {
  if (!fileCache.has(name)) {
    fileCache.set(name, fetch(`${DATA.folder}/${encodeURIComponent(name)}`).then(r => {
      if (!r.ok) throw fileError("Could not load", name, r.status);
      return r.arrayBuffer();
    }).catch(e => { fileCache.delete(name); throw e; }));
  }
  return fileCache.get(name);
}

// Times with a zone (true UTC instants) are
// read as Eastern wall-clock time, the project's convention and the warehouse's DuckDB TimeZone, so a
// day, month or date filter on them agrees with the generated SQL. Dates and naive timestamps
// already hold wall-clock time and are kept as they are.
const zoneParts = new Intl.DateTimeFormat("en-US", {
  timeZone: ZONE, hourCycle: "h23", year: "numeric", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit",
});
const zoneOffsets = new Map();   // UTC hour -> Eastern offset (ms); offsets only change on the hour
function easternWallClock(ms) {
  const hour = Math.floor(ms / 3600000);
  let offset = zoneOffsets.get(hour);
  if (offset === undefined) {
    const p = Object.fromEntries(zoneParts.formatToParts(new Date(hour * 3600000)).map(x => [x.type, x.value]));
    offset = Date.UTC(+p.year, +p.month - 1, +p.day, +p.hour, +p.minute, +p.second) - hour * 3600000;
    zoneOffsets.set(hour, offset);
  }
  return ms + offset;
}
const isZoned = type => /^TIMESTAMP(_[A-Z]+)? WITH TIME ZONE|^TIMESTAMPTZ/.test(type || "");

function normalise(v, role, zoned = false) {
  if (v === null || v === undefined) return null;
  if (typeof v === "bigint") return Number(v);
  if (v instanceof Date) return role === "date" ? (zoned ? easternWallClock(v.getTime()) : v.getTime()) : v.toISOString();
  if (typeof v === "number") return Number.isFinite(v) ? (role === "date" && zoned ? easternWallClock(v) : v) : null;
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "object") return JSON.stringify(v, (_, x) => typeof x === "bigint" ? Number(x) : x);
  return v;
}

async function loadColumns(meta, names) {
  if (meta.spec) return loadModelColumns(meta, names);
  const key = n => `${meta.table}|${n}`;
  // held here: another draw may drop one from the cache while this one waits for its file
  const held = new Map(names.filter(n => columnCache.has(key(n))).map(n => [n, columnCache.get(key(n))]));
  const missing = names.filter(n => !held.has(n));
  if (missing.length) {
    const roles = Object.fromEntries(meta.columns.map(c => [c.name, c.role]));
    const zoned = Object.fromEntries(meta.columns.map(c => [c.name, isZoned(c.type)]));
    const out = Object.fromEntries(missing.map(n => [n, []]));
    for (const { file, bytes, range_read } of fileParts(meta)) {
      const buffer = range_read ? await rangeBuffer(file, bytes) : await fileBuffer(file);
      // Column chunks, never row objects: reading all 540 columns of a table as rows built
      // millions of objects and could run the tab out of memory.
      const chunks = Object.fromEntries(missing.map(n => [n, []]));
      await parquetRead({
        file: buffer, columns: missing, compressors: COMPRESSORS,
        onChunk: chunk => { chunks[chunk.columnName]?.push(chunk); },
      });
      for (const n of missing) {
        const col = out[n], role = roles[n], zone = zoned[n];
        for (const chunk of chunks[n].sort((x, y) => x.rowStart - y.rowStart)) {
          for (const v of chunk.columnData) col.push(normalise(v, role, zone));
        }
        chunks[n] = null;   // let the decoded chunk go as soon as it is copied
      }
    }
    for (const n of missing) {
      if (out[n].length !== meta.rows) throw new Error(`${meta.table}.${n}: read ${out[n].length.toLocaleString()} values for ${meta.rows.toLocaleString()} rows.`);
      held.set(n, out[n]);
    }
  }
  keepRecent(columnCache, new Map([...held].map(([n, values]) => [key(n), values])), CELL_BUDGET,
    k => TABLES.get(k.split("|")[0])?.files?.length > 0);   // a query's columns cannot be read again
  return Object.fromEntries(names.map(n => [n, held.get(n)]));
}

