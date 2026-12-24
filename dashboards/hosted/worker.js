// Cloudflare Worker that serves the Baseball Analysis page and its Parquet snapshot from an R2 bucket, and
// runs the model behind the page's "Ask AI" box on Workers AI (/api/ask).
//
// It is the hosted counterpart of dashboards/serve.py: GET and HEAD only, single byte ranges answered with
// 206 (the page reads the large pitch tables a piece at a time), Cache-Control: no-store (a browser-cached copy
// of a whole file once answered DuckDB's range check), and no /__state__ store, so the page keeps each viewer's
// saved queries and charts in their own browser. Every request must carry a valid Cloudflare Access token for
// this application (signature, issuer, audience and expiry are checked here), so a Worker whose Access
// application is missing or switched off refuses everyone (fail closed).
//
// The snapshot lives in one folder per upload, baseball_analysis_parquet/v<12 hex>/ (dashboards/publish_hosted.py
// writes the page last, pointing at its folder), so a file is never replaced in place and an open tab keeps
// reading the version it was loaded with.
//
// Bindings (wrangler.toml): DATA = the R2 bucket; AI = Workers AI; ACCESS_TEAM_DOMAIN = "<team>" of <team>.cloudflareaccess.com;
// ACCESS_AUD = the Access application's audience tag.

const PAGE_KEY = "baseball_analysis_dashboard.html";
const FILE_KEY = /^baseball_analysis_parquet\/v[0-9a-f]{12}\/[A-Za-z0-9_.-]+\.parquet$/;
const RANGE_PATTERN = /^bytes=(\d*)-(\d*)$/;
const TEAM_PATTERN = /^[a-z0-9-]+$/;
const SEGMENT_PATTERN = /^[A-Za-z0-9_-]+$/;
const KEYS_TTL_MS = 10 * 60 * 1000;
const KEYS_REFRESH_MS = 60 * 1000;   // an unknown key id refetches the keys, at most this often
const ASK_PATH = "/api/ask";
// A request can only pick a model listed here (the first is the page's default), and its reply limit and the
// size limits below bound what one question can cost. `use` is the page's tooltip.
export const ASK_MODELS = [
  {
    id: "@cf/qwen/qwen3.8-27b",
    use: "General-purpose model that reasons before it answers: try it for questions with several steps or joins. Usually uses more of the free daily allowance.",
    request: { max_completion_tokens: 2000, reasoning_effort: "low" },   // its reasoning counts toward the limit
  },
  {
    id: "@cf/qwen/qwen2.5-coder-32b-instruct",
    use: "Model built for writing code, SQL included: a direct answer, for simple questions.",
    request: { max_tokens: 600 },
  },
];
const ASK_BODY_LIMIT = 60_000, ASK_MESSAGES = 6;
const ASK_ROLES = ["system", "user", "assistant"];

/**
 * The inclusive [first, last] bytes a single-range Range header asks for, or null when it is not one byte range
 * this Worker answers (several ranges, another unit, malformed): the whole object is sent then. Throws a
 * RangeError for a range starting past the end of an object of `size` bytes (answered with 416).
 * Same rules as byte_range in sports_core.dashboard_server.
 */
export function byteRange(header, size) {
  const match = RANGE_PATTERN.exec(header.trim());
  if (!match) return null;
  const [, first, last] = match;
  if (!first && !last) return null;
  if (!first) {
    const length = Number(last);
    if (length === 0) throw new RangeError("empty suffix range");
    return [Math.max(size - length, 0), size - 1];
  }
  const start = Number(first), end = last ? Math.min(Number(last), size - 1) : size - 1;
  if (start >= size || (last && Number(last) < start)) throw new RangeError(`range ${header} outside ${size} bytes`);
  return [start, end];
}

/** The R2 key a URL path names, or null: only the page and the snapshot's Parquet files are served. */
export function keyOf(pathname) {
  if (pathname === "/" || pathname === `/${PAGE_KEY}`) return PAGE_KEY;
  let key;
  try { key = decodeURIComponent(pathname.slice(1)); } catch { return null; }
  return FILE_KEY.test(key) ? key : null;
}

const b64urlBytes = text => {
  if (!SEGMENT_PATTERN.test(text)) throw new Error("not base64url");   // no padding, no standard alphabet
  return Uint8Array.from(atob(text.replace(/-/g, "+").replace(/_/g, "/")), c => c.charCodeAt(0));
};
const b64urlJson = text => JSON.parse(new TextDecoder().decode(b64urlBytes(text)));

let keyCache = { at: 0, team: "", keys: [], loading: null };

/** The team's signing keys: cached, fetched once at a time, never cached when the answer is not a list of keys. */
async function accessKeys(team, fetchKeys, now, { refresh = false } = {}) {
  const stale = keyCache.team !== team || now - keyCache.at > KEYS_TTL_MS || (refresh && now - keyCache.at > KEYS_REFRESH_MS);
  if (!stale) return keyCache.keys;
  if (keyCache.team === team && keyCache.loading) return keyCache.loading;
  const loading = (async () => {
    try {
      const keys = await Promise.resolve().then(() => fetchKeys(team));   // a throw before the first await too
      if (!Array.isArray(keys)) throw new Error("the certs answer holds no keys");
      keyCache = { at: now, team, keys, loading: null };
      return keys;
    } finally {
      if (keyCache.loading === loading) keyCache = { ...keyCache, loading: null };
    }
  })();
  keyCache = keyCache.team === team ? { ...keyCache, loading } : { at: 0, team, keys: [], loading };   // never another team's keys
  return loading;
}

const defaultFetchKeys = async team => {
  const answer = await fetch(`https://${team}.cloudflareaccess.com/cdn-cgi/access/certs`);
  if (!answer.ok) throw new Error(`certs answered ${answer.status}`);
  return (await answer.json()).keys;
};

/** The team name from ACCESS_TEAM_DOMAIN: lower case, a pasted "https://" and ".cloudflareaccess.com" dropped; null if not a name. */
export function teamOf(setting) {
  const team = String(setting ?? "").trim().toLowerCase().replace(/^https:\/\//, "").replace(/\/$/, "").replace(/\.cloudflareaccess\.com$/, "");
  return TEAM_PATTERN.test(team) ? team : null;
}

/** The audience tag from ACCESS_AUD with pasted whitespace dropped; "" when unset. */
const audOf = setting => String(setting ?? "").trim();

/** Whether the request carries a valid Cloudflare Access token for this application. */
export async function accessAllowed(request, env, { fetchKeys = defaultFetchKeys, now = Date.now() } = {}) {
  const team = teamOf(env.ACCESS_TEAM_DOMAIN), expectedAud = audOf(env.ACCESS_AUD);
  if (!team || !expectedAud) return false;
  const cookie = /(?:^|;\s*)CF_Authorization=([^;]+)/.exec(request.headers.get("Cookie") || "")?.[1];
  const token = request.headers.get("Cf-Access-Jwt-Assertion") || cookie;
  const parts = token?.split(".");
  if (parts?.length !== 3) return false;
  try {
    const header = b64urlJson(parts[0]), claims = b64urlJson(parts[1]);
    if (header.alg !== "RS256" || typeof header.kid !== "string") return false;
    const audience = Array.isArray(claims.aud) ? claims.aud : [claims.aud];
    const seconds = now / 1000;
    if (!audience.includes(expectedAud) || claims.iss !== `https://${team}.cloudflareaccess.com`) return false;
    if (typeof claims.exp !== "number" || !(claims.exp > seconds)) return false;
    if (claims.nbf !== undefined && (typeof claims.nbf !== "number" || claims.nbf > seconds)) return false;
    let jwk = (await accessKeys(team, fetchKeys, now)).find(k => k.kid === header.kid);
    jwk ||= (await accessKeys(team, fetchKeys, now, { refresh: true })).find(k => k.kid === header.kid);   // after a key rotation
    if (!jwk) return false;
    const key = await crypto.subtle.importKey("jwk", jwk, { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" }, false, ["verify"]);
    return await crypto.subtle.verify("RSASSA-PKCS1-v1_5", key, b64urlBytes(parts[2]), new TextEncoder().encode(`${parts[0]}.${parts[1]}`));
  } catch {
    return false;
  }
}

const reply = (status, body, headers = {}) => new Response(body, {
  status,
  headers: {
    "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Robots-Tag": "noindex", "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY", "Cross-Origin-Resource-Policy": "same-origin", "Strict-Transport-Security": "max-age=31536000",
    ...headers,
  },
});

const json = (status, value) => reply(status, JSON.stringify(value), { "Content-Type": "application/json" });

/** The listed model the body names and its input, or null when the body is not a short chat for one of them. */
export function askInput(text) {
  if (text.length > ASK_BODY_LIMIT) return null;
  let body;
  try { body = JSON.parse(text); } catch { return null; }
  const chosen = ASK_MODELS.find(m => m.id === body?.model), messages = body?.messages;
  if (!chosen || !Array.isArray(messages) || !messages.length || messages.length > ASK_MESSAGES) return null;
  if (!messages.every(m => ASK_ROLES.includes(m?.role) && typeof m.content === "string")) return null;
  const temperature = Math.min(Math.max(Number(body.temperature) || 0, 0), 1);
  return { model: chosen.id, input: { messages: messages.map(({ role, content }) => ({ role, content })), temperature, ...chosen.request } };
}

/** GET lists the models; POST asks one of them. Only reached with a valid Access token. */
async function answer(request, env, origin) {
  if (!env.AI) return json(503, { error: "No model is set up on the server" });
  if (request.method === "GET") return json(200, { models: ASK_MODELS.map(({ id, use }) => ({ id, use })) });
  if (request.method !== "POST") return reply(405, "Ask with POST", { Allow: "GET, POST" });
  // the Access cookie goes with any request to this host, so only this page's own request may spend the model
  if (request.headers.get("Origin") !== origin || !request.headers.get("Content-Type")?.startsWith("application/json")) {
    return json(403, { error: "Not sent by this page" });
  }
  const asked = askInput(await request.text());
  if (!asked) return json(400, { error: "The question is not in a form the model takes, or is too long" });
  try {
    const out = await env.AI.run(asked.model, asked.input);
    const choice = out.choices?.[0];
    // a reasoning model may write its thinking into the reply: the answer is what follows it
    const content = String(out.response ?? choice?.message?.content ?? "").replace(/^[\s\S]*<\/think>/, "").trim();
    const limit = asked.input.max_completion_tokens ?? asked.input.max_tokens;
    return json(200, { content, cut: choice?.finish_reason === "length" || (out.usage?.completion_tokens ?? 0) >= limit });
  } catch (e) {
    return json(502, { error: `The model did not answer: ${e.message}` });   // e.g. the day's free use is spent
  }
}

/**
 * The body of `key` as it was when `head` was read: a get that only answers while the object still has that
 * ETag. Returns undefined when the object is gone and null when it changed in between (the caller retries).
 */
async function bodyOf(env, key, head, range) {
  const part = await env.DATA.get(key, { ...(range ? { range } : {}), onlyIf: { etagMatches: head.etag } });
  if (part === null) return undefined;
  return part.body ?? null;
}

export async function handle(request, env, options = {}) {
  if (!(await accessAllowed(request, env, options))) {
    const configured = teamOf(env.ACCESS_TEAM_DOMAIN) && audOf(env.ACCESS_AUD);
    return reply(configured ? 403 : 503, configured ? "Sign in required" : "Access is not configured");
  }
  const url = new URL(request.url);
  if (url.pathname === ASK_PATH) return answer(request, env, url.origin);
  if (request.method !== "GET" && request.method !== "HEAD") return reply(405, "Read only", { Allow: "GET, HEAD" });
  const key = keyOf(url.pathname);
  if (!key) return reply(404, "Not found");   // includes /__state__: the page then keeps its lists in the browser
  const head = await env.DATA.head(key);
  if (!head) return reply(404, "Not found");
  const type = key.endsWith(".html") ? "text/html; charset=utf-8" : "application/octet-stream";
  const base = { "Content-Type": type, "Accept-Ranges": "bytes", ETag: head.httpEtag };
  const asked = request.headers.get("Range");
  let range = null;
  if (asked !== null) {
    try { range = byteRange(asked, head.size); } catch {
      return reply(416, null, { "Content-Range": `bytes */${head.size}`, "Content-Length": "0" });
    }
  }
  const headers = range
    ? { ...base, "Content-Range": `bytes ${range[0]}-${range[1]}/${head.size}`, "Content-Length": String(range[1] - range[0] + 1) }
    : { ...base, "Content-Length": String(head.size) };
  const status = range ? 206 : 200;
  if (request.method === "HEAD") return reply(status, null, headers);
  const body = await bodyOf(env, key, head, range ? { offset: range[0], length: range[1] - range[0] + 1 } : null);
  if (body === undefined) return reply(404, "Not found");
  if (body === null) return reply(503, "The file was replaced while it was read: try again", { "Retry-After": "1" });
  return reply(status, body, headers);
}

export default {
  async fetch(request, env) {
    try {
      return await handle(request, env);
    } catch {
      return reply(502, "Storage error");   // an R2 or network failure: no stack, no names
    }
  },
};
