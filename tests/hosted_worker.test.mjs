// Tests for dashboards/hosted/worker.js, run by tests/test_hosted_worker.py with `node --test`.
import assert from "node:assert/strict";
import test from "node:test";
import worker, { ASK_MODELS, accessAllowed, askInput, byteRange, handle, keyOf, teamOf } from "../dashboards/hosted/worker.js";

const TEAM = "acme", AUD = "aud-123", NOW = 1_800_000_000_000;
const ENV_BASE = { ACCESS_TEAM_DOMAIN: TEAM, ACCESS_AUD: AUD };
const FILE = "/baseball_analysis_parquet/v0123456789ab/f.parquet";
const FILE_KEY = FILE.slice(1);
const enc = new TextEncoder();
const b64 = bytes => Buffer.from(bytes).toString("base64url");
const RSA = { name: "RSASSA-PKCS1-v1_5", modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: "SHA-256" };

const pair = await crypto.subtle.generateKey(RSA, true, ["sign", "verify"]);
const otherPair = await crypto.subtle.generateKey(RSA, true, ["sign", "verify"]);
const publicJwk = { ...(await crypto.subtle.exportKey("jwk", pair.publicKey)), kid: "k1", alg: "RS256", use: "sig" };
const otherJwk = { ...(await crypto.subtle.exportKey("jwk", otherPair.publicKey)), kid: "k2", alg: "RS256", use: "sig" };

async function token({ claims = {}, header = {}, privateKey = pair.privateKey, drop = [] } = {}) {
  const head = b64(enc.encode(JSON.stringify({ alg: "RS256", kid: "k1", ...header })));
  const all = { aud: [AUD], iss: `https://${TEAM}.cloudflareaccess.com`, exp: NOW / 1000 + 3600, ...claims };
  for (const name of drop) delete all[name];
  const body = b64(enc.encode(JSON.stringify(all)));
  const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", privateKey, enc.encode(`${head}.${body}`));
  return `${head}.${body}.${b64(new Uint8Array(sig))}`;
}

const CONTENT = Uint8Array.from({ length: 1000 }, (_, i) => i % 256);
function makeBucket() {
  return {
    objects: new Map([
      ["baseball_analysis_dashboard.html", enc.encode("<html>page</html>")],
      [FILE_KEY, CONTENT],
    ]),
    versions: new Map(),   // key -> a number that changes when the object is replaced
    onHead: null,          // called after head() answers: lets a test replace or delete the object in between
    async head(key) {
      const o = this.objects.get(key);
      const answer = o ? { size: o.length, etag: `e${o.length}-${this.versions.get(key) ?? 0}`, httpEtag: `"e${o.length}-${this.versions.get(key) ?? 0}"` } : null;
      if (this.onHead) { const hook = this.onHead; this.onHead = null; hook(); }
      return answer;
    },
    async get(key, options) {
      const o = this.objects.get(key);
      if (!o) return null;
      const etag = `e${o.length}-${this.versions.get(key) ?? 0}`;
      if (options?.onlyIf?.etagMatches && options.onlyIf.etagMatches !== etag) return { size: o.length, etag };   // an object with no body
      const slice = options?.range ? o.slice(options.range.offset, options.range.offset + options.range.length) : o;
      return { body: new Blob([slice]).stream(), size: o.length, etag };
    },
  };
}
let bucket = makeBucket();
let envForTests = { ...ENV_BASE, DATA: bucket };
const options = { fetchKeys: async () => [publicJwk], now: NOW };

async function ask(path, { method = "GET", headers = {}, signed = true, env = envForTests } = {}) {
  const all = { ...headers };
  if (signed) all["Cf-Access-Jwt-Assertion"] = await token();
  return handle(new Request(`https://example.org${path}`, { method, headers: all }), env, options);
}
const bytesOf = async response => new Uint8Array(await response.arrayBuffer());
const allowed = async (headers, env = envForTests, opts = options) => accessAllowed(new Request("https://x/", { headers }), env, opts);
const withToken = async extra => allowed({ "Cf-Access-Jwt-Assertion": await token(extra) });

test("byteRange follows the same rules as sports_core.dashboard_server", () => {
  assert.deepEqual(byteRange("bytes=0-9", 100), [0, 9]);
  assert.deepEqual(byteRange("bytes=90-", 100), [90, 99]);
  assert.deepEqual(byteRange("bytes=-8", 100), [92, 99]);
  assert.deepEqual(byteRange("bytes=-500", 100), [0, 99]);
  assert.deepEqual(byteRange("bytes=95-500", 100), [95, 99]);
  for (const header of ["bytes=0-1,5-6", "items=0-1", "bytes=-", "nonsense"]) assert.equal(byteRange(header, 100), null, header);
  for (const header of ["bytes=100-", "bytes=150-160", "bytes=9-3", "bytes=-0"]) assert.throws(() => byteRange(header, 100), RangeError, header);
});

test("only the page and a version folder's Parquet files have a key", () => {
  assert.equal(keyOf("/"), "baseball_analysis_dashboard.html");
  assert.equal(keyOf("/baseball_analysis_dashboard.html"), "baseball_analysis_dashboard.html");
  assert.equal(keyOf(FILE), FILE_KEY);
  for (const path of ["/__state__", "/__state__/saved-queries", "/baseball_analysis_parquet/", "/baseball_analysis_parquet/silver.games.parquet",
    "/baseball_analysis_parquet/v0123456789ab/a/b.parquet", "/baseball_analysis_parquet/v0123456789ab/../x.parquet",
    "/baseball_analysis_parquet/v0123456789ab/%2e%2e/x.parquet", "/baseball_analysis_parquet/v0123456789ab/x.txt",
    "/baseball_analysis_parquet/v0123456789ab/%zz.parquet", "/baseball_analysis_parquet/V0123456789AB/f.parquet",
    "/baseball_analysis_parquet/v0123456789a/f.parquet", "/baseball_analysis_parquet/v0123456789abc/f.parquet",
    "/x/baseball_analysis_parquet/v0123456789ab/f.parquet", "/baseball_analysis_parquet/v0123456789ab/f.parquet/x",
    "/baseball_analysis_data.json", "/serve.py", "/wrangler.toml"]) assert.equal(keyOf(path), null, path);
});

test("the team name is lower-cased, a pasted domain is shortened and anything else is refused", () => {
  assert.equal(teamOf("Acme"), "acme");
  assert.equal(teamOf("acme.cloudflareaccess.com"), "acme");
  assert.equal(teamOf(" my-team "), "my-team");
  for (const bad of ["", undefined, null, "evil.com/x?", "evil.com#", "a b", "a.b", "a/b"]) assert.equal(teamOf(bad), null, String(bad));
});

test("a request is refused without a valid Access token and fails closed when Access is not set up", async () => {
  assert.equal((await ask("/", { signed: false })).status, 403);
  assert.equal((await handle(new Request("https://example.org/"), { DATA: bucket }, options)).status, 503);   // not configured
  const noAud = { ACCESS_TEAM_DOMAIN: TEAM, DATA: bucket };   // a token with no audience must not match an unset one
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": await token({ drop: ["aud"] }) }, noAud), false);
  assert.equal((await ask("/", { env: noAud })).status, 503);
  const good = await token();
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": good }), true);
  assert.equal(await allowed({ Cookie: `a=b; CF_Authorization=${good}` }), true);
  assert.equal(await allowed({ Cookie: `xCF_Authorization=${good}` }), false);   // the name must match whole
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": "a.b.c", Cookie: `CF_Authorization=${good}` }), false);   // the header wins
  assert.equal(await withToken({ claims: { aud: ["other"] } }), false);
  assert.equal(await withToken({ claims: { aud: AUD } }), true);   // a single audience string
  assert.equal(await withToken({ claims: { aud: null } }), false);
  for (const iss of ["https://evil.cloudflareaccess.com", `https://${TEAM}.cloudflareaccess.com/`, `https://${TEAM}.cloudflareaccess.com.evil.com`, `http://${TEAM}.cloudflareaccess.com`]) {
    assert.equal(await withToken({ claims: { iss } }), false, iss);
  }
  assert.equal(await withToken({ claims: { exp: NOW / 1000 - 1 } }), false);
  assert.equal(await withToken({ drop: ["exp"] }), false);   // a token that never expires
  assert.equal(await withToken({ claims: { exp: String(NOW / 1000 + 100) } }), false);
  assert.equal(await withToken({ claims: { nbf: NOW / 1000 + 60 } }), false);
  assert.equal(await withToken({ claims: { nbf: null } }), false);
  assert.equal(await withToken({ claims: { nbf: NOW / 1000 - 60 } }), true);
  assert.equal(await withToken({ header: { kid: "unknown" } }), false);
  assert.equal(await withToken({ header: { kid: undefined } }), false);
  const { kid: _unused, ...keyWithoutId } = publicJwk;   // a certs entry with no id must not match a token with no id
  const noKidTeam = { ACCESS_TEAM_DOMAIN: "nokid", ACCESS_AUD: AUD };   // its own team: the key cache is per team
  const noKidToken = await token({ claims: { iss: "https://nokid.cloudflareaccess.com" }, header: { kid: undefined } });
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": noKidToken }, noKidTeam, { ...options, fetchKeys: async () => [keyWithoutId] }), false);
  assert.equal(await withToken({ header: { alg: "none" } }), false);
  assert.equal(await withToken({ header: { alg: "HS256" } }), false);
  assert.equal(await withToken({ privateKey: otherPair.privateKey }), false);   // signed by another key
  const parts = good.split(".");
  const forged = b64(enc.encode(JSON.stringify({ aud: [AUD], iss: `https://${TEAM}.cloudflareaccess.com`, exp: 9e9, email: "x@y.z" })));
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": `${parts[0]}.${forged}.${parts[2]}` }), false);
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": `${parts[0]}.${parts[1]}.${parts[2]}=` }), false);   // padded signature
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": `${parts[0]}.${parts[1]}.${parts[2].replace(/-/g, "+").replace(/_/g, "/")}` }), parts[2].includes("-") || parts[2].includes("_") ? false : true);
  for (const junk of ["", "a.b", "a.b.c", "not a token", `${good}.x`]) assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": junk }), false, junk);
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": good }, { ...ENV_BASE, ACCESS_TEAM_DOMAIN: "Acme" }), true);   // case-insensitive name
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": good }, { ...ENV_BASE, ACCESS_TEAM_DOMAIN: "https://acme.cloudflareaccess.com/" }), true);   // a pasted address
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": good }, { ...ENV_BASE, ACCESS_AUD: ` ${AUD}\n` }), true);   // a pasted tag with whitespace
  assert.equal(await allowed({ "Cf-Access-Jwt-Assertion": good }, { ...ENV_BASE, ACCESS_AUD: "   " }), false);
});

test("the signing keys are cached, refetched once for an unknown key id, and never cached when they are junk", async () => {
  const headers = value => ({ "Cf-Access-Jwt-Assertion": value });
  let calls = 0, answer = [publicJwk];
  const fetchKeys = async () => { calls++; if (answer === "junk") return { nokeys: true }; if (answer === "throw") throw new Error("down"); return answer; };
  const at = now => ({ fetchKeys, now });
  const team = "cache-team", env = { ACCESS_TEAM_DOMAIN: team, ACCESS_AUD: AUD };
  const mint = async (extra = {}, key = {}, name = team) => {
    const head = b64(enc.encode(JSON.stringify({ alg: "RS256", kid: "k1", ...extra.header })));
    const body = b64(enc.encode(JSON.stringify({ aud: [AUD], iss: `https://${name}.cloudflareaccess.com`, exp: NOW / 1000 + 9999 })));
    const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", key.privateKey ?? pair.privateKey, enc.encode(`${head}.${body}`));
    return `${head}.${body}.${b64(new Uint8Array(sig))}`;
  };
  const t1 = await mint(), t2 = await mint({ header: { kid: "k2" } }, otherPair);
  answer = "junk";
  assert.equal(await accessAllowed(new Request("https://x/", { headers: headers(t1) }), env, at(NOW)), false);   // not a list: refused, not cached
  answer = [publicJwk];
  assert.equal(await accessAllowed(new Request("https://x/", { headers: headers(t1) }), env, at(NOW + 1)), true);
  const afterFirst = calls;
  assert.equal(await accessAllowed(new Request("https://x/", { headers: headers(t1) }), env, at(NOW + 2)), true);
  assert.equal(calls, afterFirst, "a second request reuses the cached keys");
  answer = [publicJwk, otherJwk];   // a key rotation
  assert.equal(await accessAllowed(new Request("https://x/", { headers: headers(t2) }), env, at(NOW + 5_000)), false);   // too soon to refetch
  assert.equal(calls, afterFirst, "an unknown key id does not refetch within a minute");
  assert.equal(await accessAllowed(new Request("https://x/", { headers: headers(t2) }), env, at(NOW + 61_000)), true);
  assert.equal(calls, afterFirst + 1);
  answer = "throw";
  assert.equal(await accessAllowed(new Request("https://x/", { headers: headers(t1) }), env, at(NOW + 61_000 + 11 * 60_000)), false);   // certs down: closed
  const other = { ACCESS_TEAM_DOMAIN: "another", ACCESS_AUD: AUD };
  answer = [publicJwk];
  const before = calls;
  const anotherToken = await mint({}, {}, "another");
  assert.equal(await accessAllowed(new Request("https://x/", { headers: headers(anotherToken) }), other, at(NOW + 61_000 + 11 * 60_000 + 1)), true);
  assert.equal(calls, before + 1, "another team's keys are fetched, not served from the first team's cache");
});

test("a team whose certs cannot be fetched never borrows another team's cached keys", async () => {
  const mint = async name => {
    const head = b64(enc.encode(JSON.stringify({ alg: "RS256", kid: "k1" })));
    const body = b64(enc.encode(JSON.stringify({ aud: [AUD], iss: `https://${name}.cloudflareaccess.com`, exp: NOW / 1000 + 9999 })));
    const sig = await crypto.subtle.sign("RSASSA-PKCS1-v1_5", pair.privateKey, enc.encode(`${head}.${body}`));
    return `${head}.${body}.${b64(new Uint8Array(sig))}`;
  };
  const ask = async (name, fetchKeys) => accessAllowed(new Request("https://x/", { headers: { "Cf-Access-Jwt-Assertion": await mint(name) } }), { ACCESS_TEAM_DOMAIN: name, ACCESS_AUD: AUD }, { fetchKeys, now: NOW });
  assert.equal(await ask("teama", async () => [publicJwk]), true);
  let calls = 0;
  const down = async () => { calls++; throw new Error("down"); };
  assert.equal(await ask("teamb", down), false);
  assert.equal(await ask("teamb", down), false);   // the first team's keys are not left behind under the new name
  assert.equal(calls, 2);
});

test("a range is answered with 206 and only its bytes; every answer carries the safety headers", async () => {
  const response = await ask(FILE, { headers: { Range: "bytes=10-19" } });
  assert.equal(response.status, 206);
  assert.equal(response.headers.get("Content-Range"), "bytes 10-19/1000");
  assert.equal(response.headers.get("Content-Length"), "10");
  assert.equal(response.headers.get("Accept-Ranges"), "bytes");
  assert.match(response.headers.get("ETag"), /^"e1000-0"$/);
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.equal(response.headers.get("X-Content-Type-Options"), "nosniff");
  assert.equal(response.headers.get("X-Frame-Options"), "DENY");
  assert.equal(response.headers.get("Cross-Origin-Resource-Policy"), "same-origin");
  assert.match(response.headers.get("Strict-Transport-Security"), /max-age=/);
  assert.deepEqual([...(await bytesOf(response))], [...CONTENT.slice(10, 20)]);
  const footer = await ask(FILE, { headers: { Range: "bytes=-8" } });
  assert.equal(footer.headers.get("Content-Range"), "bytes 992-999/1000");
  assert.deepEqual([...(await bytesOf(footer))], [...CONTENT.slice(992)]);
  const open = await ask(FILE, { headers: { Range: "bytes=990-" } });
  assert.deepEqual([...(await bytesOf(open))], [...CONTENT.slice(990)]);
});

test("no range, several ranges or a HEAD get the whole object or its headers", async () => {
  const whole = await ask(FILE);
  assert.equal(whole.status, 200);
  assert.equal(whole.headers.get("Accept-Ranges"), "bytes");
  assert.deepEqual([...(await bytesOf(whole))], [...CONTENT]);
  const several = await ask(FILE, { headers: { Range: "bytes=0-1,5-6" } });
  assert.equal(several.status, 200);
  assert.equal((await bytesOf(several)).length, 1000);
  const ranged = await ask(FILE, { method: "HEAD", headers: { Range: "bytes=0-" } });
  assert.equal(ranged.status, 206);
  assert.equal(ranged.headers.get("Content-Length"), "1000");
  assert.equal((await bytesOf(ranged)).length, 0);
  const head = await ask(FILE, { method: "HEAD" });
  assert.equal(head.status, 200);
  assert.equal(head.headers.get("Content-Length"), "1000");
  assert.equal((await bytesOf(head)).length, 0);
  const page = await ask("/");
  assert.equal(page.headers.get("Content-Type"), "text/html; charset=utf-8");
  assert.equal(await page.text(), "<html>page</html>");
});

test("a range past the end is 416; missing files, the store and other methods are refused", async () => {
  const past = await ask(FILE, { headers: { Range: "bytes=1000-" } });
  assert.equal(past.status, 416);
  assert.equal(past.headers.get("Content-Range"), "bytes */1000");
  assert.equal((await ask("/baseball_analysis_parquet/v0123456789ab/missing.parquet")).status, 404);
  assert.equal((await ask("/__state__")).status, 404);   // the page falls back to the browser's own storage
  for (const method of ["PUT", "POST", "DELETE"]) {
    const response = await ask("/__state__/saved-queries", { method });
    assert.equal(response.status, 405, method);
    assert.equal(response.headers.get("Allow"), "GET, HEAD");
  }
  const refused = await ask(FILE, { signed: false });
  assert.equal(refused.status, 403);
  assert.equal(refused.headers.get("X-Robots-Tag"), "noindex");
  assert.equal(refused.headers.get("Cache-Control"), "no-store");
});

test("an object replaced or deleted between the size check and the read is never served with the old size", async () => {
  bucket = makeBucket(); envForTests = { ...ENV_BASE, DATA: bucket };
  bucket.onHead = () => { bucket.objects.set(FILE_KEY, new Uint8Array(1500)); bucket.versions.set(FILE_KEY, 1); };
  const changed = await ask(FILE, { headers: { Range: "bytes=0-9" } });
  assert.equal(changed.status, 503);
  assert.equal(changed.headers.get("Retry-After"), "1");
  bucket.onHead = () => bucket.versions.set(FILE_KEY, 2);
  assert.equal((await ask(FILE)).status, 503);   // the whole object too
  bucket.onHead = () => bucket.objects.delete(FILE_KEY);
  assert.equal((await ask(FILE)).status, 404);   // gone in between
  bucket = makeBucket(); envForTests = { ...ENV_BASE, DATA: bucket };
  assert.equal((await ask(FILE)).status, 200);
});

test("a storage failure is a bare 502 and the body is streamed, not read into memory", async () => {
  bucket = makeBucket(); envForTests = { ...ENV_BASE, DATA: bucket };
  const broken = { ...ENV_BASE, DATA: { head: async () => { throw new Error("secret bucket detail"); } } };
  const request = new Request("https://example.org/", { headers: { "Cf-Access-Jwt-Assertion": await token() } });
  const originalNow = Date.now; Date.now = () => NOW;
  const originalFetch = globalThis.fetch; globalThis.fetch = async () => Response.json({ keys: [publicJwk] });
  try {
    const response = await worker.fetch(request, broken);
    assert.equal(response.status, 502);
    assert.equal(await response.text(), "Storage error");
  } finally { Date.now = originalNow; globalThis.fetch = originalFetch; }
  let pulled = 0;
  const big = { ...ENV_BASE, DATA: { ...makeBucket(),
    async head() { return { size: 1e9, etag: "e", httpEtag: '"e"' }; },
    async get() { return { body: new ReadableStream({ pull(c) { pulled++; c.enqueue(new Uint8Array(1024)); } }, { highWaterMark: 0 }) }; } } };
  const response = await ask(FILE, { env: big });
  assert.equal(response.status, 200);
  assert.equal(pulled, 0, "handle() returned before reading any of a 1 GB object");
  await response.body.cancel();
});

const QUESTION = { model: "@cf/qwen/qwen3.8-27b", messages: [{ role: "system", content: "tables" }, { role: "user", content: "longest games?" }], temperature: 0 };
function makeModel(answer = { response: "SELECT 1", usage: { completion_tokens: 3 } }) {
  const calls = [];
  return { calls, run: async (model, input) => { calls.push({ model, input }); if (answer instanceof Error) throw answer; return answer; } };
}
async function post(body, { AI = makeModel(), origin = "https://example.org", type = "application/json", signed = true, method = "POST" } = {}) {
  const headers = {};
  if (origin) headers.Origin = origin;
  if (type) headers["Content-Type"] = type;
  if (signed) headers["Cf-Access-Jwt-Assertion"] = await token();
  const sent = method === "POST" ? { body: typeof body === "string" ? body : JSON.stringify(body) } : {};
  const response = await handle(new Request("https://example.org/api/ask", { method, headers, ...sent }), { ...ENV_BASE, AI }, options);
  return { status: response.status, body: await response.text(), calls: AI?.calls };
}

test("a listed model answers a signed-in question from this page, with its reply length fixed here", async () => {
  const [thinker, coder] = ASK_MODELS;
  for (const [model, limits] of [[thinker, { max_completion_tokens: 2000, reasoning_effort: "low" }], [coder, { max_tokens: 600 }]]) {
    const asked = await post({ ...QUESTION, model: model.id, max_tokens: 99_999, reasoning_effort: "xhigh" });
    assert.equal(asked.status, 200);
    assert.deepEqual(JSON.parse(asked.body), { content: "SELECT 1", cut: false });
    assert.deepEqual(asked.calls, [{ model: model.id, input: { messages: QUESTION.messages, temperature: 0, ...limits } }]);
  }
  const answered = async (out, model = thinker) => JSON.parse((await post({ ...QUESTION, model: model.id }, { AI: makeModel(out) })).body);
  assert.equal((await answered({ response: "SELECT", usage: { completion_tokens: 600 } }, coder)).cut, true);
  assert.equal((await answered({ choices: [{ message: { content: "SELECT" }, finish_reason: "length" }] })).cut, true);
  assert.deepEqual(await answered({ choices: [{ message: { content: "<think>\nSELECT 9\n</think>\n\nSELECT 2" } }], usage: { completion_tokens: 600 } }),
    { content: "SELECT 2", cut: false });
  const named = await post(null, { method: "GET", origin: null, type: null });
  assert.deepEqual(JSON.parse(named.body), { models: ASK_MODELS.map(({ id, use }) => ({ id, use })) });
  assert.equal(thinker.id, "@cf/qwen/qwen3.8-27b");   // the page's default
});

test("the model is never run for a stranger, another site, or a body that is not a short chat", async () => {
  for (const [options_, status] of [[{ signed: false }, 403], [{ origin: "https://evil.example" }, 403], [{ origin: null }, 403],
    [{ type: "text/plain" }, 403], [{ method: "PUT" }, 405]]) {
    const refused = await post(QUESTION, options_);
    assert.equal(refused.status, status, JSON.stringify(options_));
    assert.deepEqual(refused.calls, [], JSON.stringify(options_));
  }
  const many = Array.from({ length: 7 }, () => ({ role: "user", content: "x" }));
  const chat = messages => ({ model: QUESTION.model, messages });
  for (const body of ["not json", "null", {}, chat([]), chat(many), chat([{ role: "tool", content: "x" }]),
    chat([{ role: "user", content: 5 }]), chat([{ role: "user", content: "x".repeat(60_000) }]),
    { messages: QUESTION.messages }, { ...QUESTION, model: "@cf/dearer/model" }]) {
    const refused = await post(body);
    assert.equal(refused.status, 400, JSON.stringify(body).slice(0, 60));
    assert.deepEqual(refused.calls, []);
  }
  assert.equal(askInput(JSON.stringify({ ...QUESTION, temperature: 7 })).input.temperature, 1);
});

test("a model failure says why and a Worker without the model says so", async () => {
  const spent = await post(QUESTION, { AI: makeModel(new Error("daily allocation used up")) });
  assert.equal(spent.status, 502);
  assert.match(JSON.parse(spent.body).error, /daily allocation used up/);
  assert.equal((await post(QUESTION, { AI: null })).status, 503);
});
