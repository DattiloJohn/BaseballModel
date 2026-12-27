/* Drawings made pixel by pixel: the card as an image, the spray field, the pitch flight video and the league pitch map. */
// ================================================================ canvas features: begin
// Five uses of the canvas, each opt-in and each in its own part below (cut from "begin" to "end" to remove them all):
//   1 the card as a share image   2 the spray field   3 pitch flight animation   4 the league pitch map   5 every point of the Explorer scatter
// The drawing functions that a worker runs (cvsPlot, cvsLayer, cvsScatter) are self-contained: the worker is built from their source text, so the
// page and the worker run exactly the same code. `window.canvasFx` is the hook that tests and the console use.
let canvasTheme = null;   // redraws the canvas view on screen when the theme changes
afterRedraw.push(() => canvasTheme?.());
let canvasWatch = null;   // the ResizeObserver of the canvas view on screen

// ---- shared: files, the clipboard, colours, a canvas that fits its container
function cvsFile(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob); link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
const cvsBlob = canvas => new Promise(resolve => canvas.toBlob(resolve, "image/png"));
/** Copies the canvas as a PNG; a refused permission is the browser asking, not a failure. */
async function cvsCopy(canvas) {
  if (typeof ClipboardItem === "undefined" || !navigator.clipboard?.write) return { ok: false, text: "this browser cannot copy images" };
  try {
    const encoding = cvsBlob(canvas);   // handed over as a promise so the click's permission outlasts the encoding
    await navigator.clipboard.write([new ClipboardItem({ "image/png": encoding })]);
    return { ok: true, text: `copied (${Math.round((await encoding).size / 1024)} KB)` };
  } catch (error) {
    return { ok: false, text: error.name === "NotAllowedError" ? "the browser blocked it: allow clipboard access for this site and click again" : error.message };
  }
}
function cvsRgb(color) {
  const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  probe.fillStyle = color; probe.fillRect(0, 0, 1, 1);
  return [...probe.getImageData(0, 0, 1, 1).data.slice(0, 3)];
}
const cvsSlug = text => String(text).normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/[^A-Za-z0-9]+/g, "-").replace(/^-|-$/g, "").toLowerCase();
/** A canvas `aspect` (height / width) tall that fills `host` up to `max` CSS pixels, with one pixel per device pixel. */
function cvsFit(host, aspect, max = 720) {
  const dpr = window.devicePixelRatio || 1, width = Math.max(280, Math.floor(Math.min(max, host.clientWidth || max, chartFit() / aspect))), height = Math.round(width * aspect);
  const canvas = host.querySelector("canvas") || host.appendChild(document.createElement("canvas"));
  canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
  canvas.style.cssText = `width:${width}px;height:${height}px;max-width:100%`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { canvas, ctx, dpr, width, height };
}
/** Runs `redraw` when `host` changes width, one watcher at a time (the next panel replaces it). */
function cvsWatch(host, redraw) {
  canvasWatch?.disconnect();
  let width = host.clientWidth, queued = 0;
  canvasWatch = new ResizeObserver(() => {
    if (host.clientWidth === width) return;
    width = host.clientWidth;
    cancelAnimationFrame(queued);
    queued = requestAnimationFrame(() => { if (host.isConnected) redraw(); });
  });
  canvasWatch.observe(host);
  canvasTheme = () => { if (host.isConnected) redraw(); };
}
const cvsWait = ms => new Promise(resolve => setTimeout(resolve, ms));
function cvsPixels(image) {
  const copy = cvsScratch(image.width, image.height), c = copy.getContext("2d");
  c.drawImage(image, 0, 0);
  return c.getImageData(0, 0, image.width, image.height);
}

// ---- shared: recording a canvas to a WebM, and playing the file back to check what it holds
async function cvsRecord(canvas, play) {
  const type = typeof MediaRecorder === "undefined" ? null : ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find(t => MediaRecorder.isTypeSupported(t));
  if (!type || !("captureStream" in canvas)) throw new Error("this browser cannot record video from a canvas");
  const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 3000000 }), chunks = [];
  recorder.ondataavailable = e => e.data.size && chunks.push(e.data);
  recorder.start(250);
  await cvsWait(100);
  await play();
  await cvsWait(400);   // hold the last frame
  const stopped = new Promise(resolve => { recorder.onstop = resolve; });
  recorder.stop(); await stopped;
  return new Blob(chunks, { type: recorder.mimeType });
}
/** Plays the recording, grabs one frame early and one late, and returns what share of each is not the background. */
async function cvsVideoCoverage(blob, background) {
  const video = Object.assign(document.createElement("video"), { muted: true, playsInline: true, src: URL.createObjectURL(blob) });
  const once = name => new Promise((resolve, reject) => { video.addEventListener(name, resolve, { once: true }); video.addEventListener("error", () => reject(new Error("the recording would not play back")), { once: true }); });
  await once("loadedmetadata");
  if (!Number.isFinite(video.duration)) { video.currentTime = 1e9; await once("seeked").catch(() => {}); }   // a MediaRecorder file has no length until it is read to the end
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  const grab = async at => {
    video.currentTime = at; await once("seeked");
    const frame = cvsScratch(video.videoWidth, video.videoHeight), c = frame.getContext("2d", { willReadFrequently: true });
    c.drawImage(video, 0, 0);
    const data = c.getImageData(0, 0, frame.width, frame.height).data;
    let inked = 0;
    for (let i = 0; i < data.length; i += 4) if (Math.abs(data[i] - background[0]) + Math.abs(data[i + 1] - background[1]) + Math.abs(data[i + 2] - background[2]) > 30) inked++;
    return inked / (data.length / 4);
  };
  const early = await grab(duration * 0.12), late = await grab(duration * 0.97);
  URL.revokeObjectURL(video.src);
  return { early, late, duration };
}

// ---- shared: the drawing a worker runs. x and z are feet from the catcher's view, `geo` is the window shown.
/** Draws pitches [from, to) as faint dots. */
function cvsPlot(ctx, geo, x, z, from, to) {
  for (let i = from; i < to; i++) {
    const px = (x[i] - geo.left) * geo.scale, py = geo.height - (z[i] - geo.bottom) * geo.scale;
    if (px >= 0 && px < geo.width && py >= 0 && py < geo.height) ctx.fillRect(px - 0.7, py - 0.7, 1.4, 1.4);
  }
}
/** The pitch layer on a transparent canvas (its context scaled to CSS pixels): dots, or a smoothed density. */
function cvsLayer(ctx, width, height, pts, geo, style, palette) {
  ctx.clearRect(0, 0, width, height);
  if (style === "points") { ctx.fillStyle = palette.dot; cvsPlot(ctx, geo, pts.x, pts.z, 0, pts.n); return; }
  const cell = 4, columns = Math.ceil(geo.width / cell), rows = Math.ceil(geo.height / cell), bins = new Uint32Array(columns * rows);
  let top = 1;
  for (let i = 0; i < pts.n; i++) {
    const cx = Math.floor((pts.x[i] - geo.left) * geo.scale / cell), cy = Math.floor((geo.height - (pts.z[i] - geo.bottom) * geo.scale) / cell);
    if (cx >= 0 && cx < columns && cy >= 0 && cy < rows && ++bins[cy * columns + cx] > top) top = bins[cy * columns + cx];
  }
  const image = new ImageData(columns, rows);
  bins.forEach((count, k) => { image.data.set([palette.rgb[0], palette.rgb[1], palette.rgb[2], Math.round(255 * Math.sqrt(count / top))], 4 * k); });
  const small = new OffscreenCanvas(columns, rows);
  small.getContext("2d").putImageData(image, 0, 0);
  ctx.imageSmoothingQuality = "high"; ctx.filter = "blur(3px)";
  ctx.drawImage(small, 0, 0, columns * cell, rows * cell);
  ctx.filter = "none";
}
function cvsPalette() {
  const ink = cvsRgb(token("--ink-2"));
  return { bg: token("--surface"), ink: token("--ink"), rgb: ink, dot: `rgba(${ink.join(",")},0.035)`, font: token("--mono") || "monospace",
    key: `${token("--surface")}|${ink}` };
}

// ---- 1. the card as a share image: drawn from the rows the card shows, so it follows whatever view the card is in
function cardShape() {
  const items = [], name = $("pc-player").value, compare = $("pc-body").classList.contains("compare");
  for (const node of $("pc-body").querySelectorAll(".pc-title, .pc-section, .pc-row, .pu-head, .pu-row")) {
    // the image's header says what the card's own heading says, except for a split's; side by side, each player's panel keeps its name
    if (node.classList.contains("pc-title") && !node.hasAttribute("data-split") && (compare ? /percentile rankings/.test(node.textContent) : name && node.textContent.includes(name))) continue;
    if (node.classList.contains("pu-head")) { items.push({ kind: "usage-head", text: [...node.children].map(e => e.textContent.trim()) }); continue; }
    if (node.classList.contains("pu-row")) {
      const side = edge => ({ share: node.querySelector(`.pu-share.${edge}`).textContent.trim(), runs: node.querySelector(`.pu-runs.${edge}`).textContent.trim(), width: parseFloat(node.querySelector(`.pu-track.${edge} span`)?.style.width) || 0 });
      items.push({ kind: "usage", name: node.querySelector(".pu-name").textContent.trim(), color: node.querySelector(".pu-name i").style.background, left: side("left"), right: side("right") });
      continue;
    }
    if (!node.classList.contains("pc-row")) { items.push({ kind: node.classList.contains("pc-title") ? "title" : "section", text: node.textContent.trim() }); continue; }
    const bar = node.querySelector(".pc-bar"), none = node.querySelector(".pc-none"), value = node.querySelector(".pc-value");
    items.push({ kind: "row", label: compare ? node.querySelector(".pc-label").textContent.replace(/[†×]/g, "").trim() : node.dataset.tipTitle || node.querySelector(".pc-label").textContent.trim(), value: value?.childNodes[0]?.textContent.trim() || "",
      pct: bar ? parseFloat(bar.style.width) : null, color: bar ? getComputedStyle(bar).backgroundColor : null, faded: Boolean(bar?.classList.contains("faded")),
      qualified: Boolean(node.querySelector(".pc-dot")), none: none?.textContent.trim() || "" });
  }
  return items;
}
/** The line under the name: the season, the hand every column is against (side by side) and the player's facts. */
function cardSubtitle(facts) {
  const against = $("pc-body").querySelector("[data-against]")?.dataset.against ?? "";
  return `${$("pc-season").value} percentile rankings${against}${facts ? "   ·   " + facts : ""}`.slice(0, 120);
}
/** The card drawn as an image (one column of rows, two when there are many). Returns the canvas and where each row's bar sits, for checking. */
function cardImage() {
  const items = cardShape(), rowCount = items.filter(i => i.kind === "row").length;
  if (!rowCount) throw new Error("the card has no rows to draw yet");
  const scale = Math.max(2, window.devicePixelRatio || 1), colW = 560, gap = 56, pad = 48, headerH = 132, footerH = 52;
  const heightOf = i => i.kind === "row" || i.kind === "usage" ? 30 : i.kind === "usage-head" ? 24 : i.kind === "section" ? 38 : 42;
  const total = items.reduce((s, i) => s + heightOf(i), 0), columns = rowCount > 22 ? 2 : 1;
  let split = items.length, acc = 0;
  if (columns === 2) { split = items.findIndex(i => { const hit = acc >= total / 2 && i.kind !== "row"; if (!hit) acc += heightOf(i); return hit; }); if (split < 0) split = Math.ceil(items.length / 2); }
  const place = [], used = [0, 0];
  items.forEach((item, k) => { const col = k < split ? 0 : 1; place.push({ item, col, y: headerH + used[col] }); used[col] += heightOf(item); });
  const width = pad * 2 + colW * columns + gap * (columns - 1), height = headerH + Math.max(...used) + footerH;
  const canvas = Object.assign(document.createElement("canvas"), { width: width * scale, height: height * scale }), ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const ink = token("--ink"), ink2 = token("--ink-2"), body = token("--body") || "sans-serif", display = token("--display") || body;
  ctx.fillStyle = token("--surface"); ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = ink; ctx.font = `700 30px ${display}`; ctx.textBaseline = "alphabetic";
  const compare = $("pc-body").classList.contains("compare") && $("pc-other").value;
  ctx.fillText(compare ? `${$("pc-player").value} and ${$("pc-other").value}` : $("pc-player").value || "Player card", pad, 58);
  ctx.fillStyle = ink2; ctx.font = `500 15px ${body}`;
  const facts = [...$("pp-head").children].map(e => { const copy = e.cloneNode(true); copy.querySelectorAll(".muted").forEach(m => m.remove()); return copy.textContent.trim().replace(/\s+/g, " "); })
    .filter(text => !compare && /^(Throws|Bats|Age|Role|Teams|Pos)/.test(text)).join("   ·   ");   // the facts are the first player's only
  ctx.fillText(cardSubtitle(facts), pad, 88);
  ctx.strokeStyle = token("--rule"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, 108); ctx.lineTo(width - pad, 108); ctx.stroke();
  const layout = [];
  for (const { item, col, y } of place) {
    const x = pad + col * (colW + gap);
    if (item.kind === "title") { ctx.fillStyle = ink; ctx.font = `600 17px ${display}`; ctx.textAlign = "left"; ctx.fillText(item.text, x, y + 26); continue; }
    if (item.kind === "section") {
      ctx.fillStyle = ink; ctx.font = `600 14px ${display}`; ctx.textAlign = "left"; ctx.fillText(item.text, x, y + 26);
      ctx.strokeStyle = token("--rule"); ctx.beginPath(); ctx.moveTo(x, y + 32); ctx.lineTo(x + colW, y + 32); ctx.stroke(); continue;
    }
    if (item.kind === "usage-head") {
      ctx.fillStyle = ink2; ctx.font = `500 11px ${body}`; ctx.textAlign = "left"; ctx.fillText(item.text[0].toUpperCase(), x, y + 16);
      ctx.textAlign = "center"; ctx.fillText(item.text[1].toUpperCase(), x + colW / 2, y + 16); ctx.textAlign = "right"; ctx.fillText(item.text[2].toUpperCase(), x + colW, y + 16); continue;
    }
    if (item.kind === "usage") {
      const mid = y + 15, centre = x + colW / 2, reach = 150;
      ctx.fillStyle = ink; ctx.font = `600 12px ${body}`; ctx.textAlign = "left"; ctx.fillText(item.left.share, x, mid + 4);
      ctx.fillStyle = ink2; ctx.font = `500 12px ${body}`; ctx.textAlign = "right"; ctx.fillText(item.left.runs, centre - 50, mid + 4);
      ctx.textAlign = "left"; ctx.fillText(item.right.runs, centre + 50, mid + 4);
      ctx.fillStyle = ink; ctx.font = `600 12px ${body}`; ctx.textAlign = "right"; ctx.fillText(item.right.share, x + colW, mid + 4);
      ctx.fillStyle = item.color;
      ctx.beginPath(); ctx.roundRect(x + 40 + reach - reach * item.left.width / 100, mid - 6, reach * item.left.width / 100, 12, [4, 0, 0, 4]); ctx.fill();
      ctx.beginPath(); ctx.roundRect(x + colW - 40 - reach, mid - 6, reach * item.right.width / 100, 12, [0, 4, 4, 0]); ctx.fill();
      ctx.fillStyle = ink; ctx.font = `600 13px ${body}`; ctx.textAlign = "center"; ctx.fillText(item.name, centre, mid + 4);
      continue;
    }
    const label = { right: x + 168 }, track = { x: x + 184, w: 280 }, mid = y + 15;
    ctx.fillStyle = ink2; ctx.font = `500 13px ${body}`; ctx.textAlign = "right"; ctx.fillText(item.label.slice(0, 34), label.right, mid + 4);
    ctx.fillStyle = token("--grid"); ctx.beginPath(); ctx.roundRect(track.x, mid - 2, track.w, 4, 2); ctx.fill();
    ctx.fillStyle = token("--rule"); ctx.fillRect(track.x + track.w / 2 - 0.5, mid - 11, 1, 22);
    const bar = item.pct === null ? null : { x: track.x, y: mid - 8, w: track.w * item.pct / 100, h: 16 };
    if (bar) {
      ctx.save(); ctx.globalAlpha = item.faded ? 0.55 : 1; ctx.fillStyle = item.color;
      ctx.beginPath(); ctx.roundRect(bar.x, bar.y, Math.max(bar.w, 1), bar.h, [0, 4, 4, 0]); ctx.fill(); ctx.restore();
      if (item.qualified) {
        const cx = Math.min(Math.max(bar.x + bar.w, track.x + 12), track.x + track.w - 12);
        ctx.fillStyle = token("--surface"); ctx.strokeStyle = item.color; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx, mid, 11, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        ctx.fillStyle = ink; ctx.font = `700 11px ${body}`; ctx.textAlign = "center"; ctx.fillText(String(item.pct), cx, mid + 4);
      }
    } else { ctx.fillStyle = ink2; ctx.font = `italic 500 12px ${body}`; ctx.textAlign = "left"; ctx.fillText(item.none || "not ranked", track.x + 6, mid + 4); }
    ctx.fillStyle = ink; ctx.font = `600 13px ${body}`; ctx.textAlign = "right"; ctx.fillText(item.value || "—", x + colW, mid + 4);
    layout.push({ label: item.label, value: item.value, pct: item.pct, color: item.color, faded: item.faded, bar });
  }
  ctx.textAlign = "left"; ctx.fillStyle = ink2; ctx.font = `500 12px ${body}`;
  ctx.fillText(`Baseball Analysis · ${DATA.games_through ? "games through " + DATA.games_through + " · " : ""}percentiles in the pool chosen on the card`, pad, height - 22);
  return { canvas, layout, scale, width, height, rows: rowCount };
}
function startCardShare() {
  const note = $("pc-share-note");
  const run = async make => {
    try { note.textContent = make(); note.dataset.ok = "1"; }
    catch (error) { note.textContent = error.message; note.dataset.ok = ""; }
  };
  $("pc-share-png").addEventListener("click", () => run(() => {
    const { canvas, rows } = cardImage();
    note.textContent = "Encoding the image…";
    canvas.toBlob(blob => { cvsFile(blob, `baseball-card-${cvsSlug($("pc-player").value || "player")}-${$("pc-season").value}.png`); note.textContent = `saved a card image of ${rows} rows (${Math.round(blob.size / 1024)} KB)`; }, "image/png");
    return "Encoding the image…";
  }));
  $("pc-share-copy").addEventListener("click", async () => {
    note.textContent = "Encoding the image…";
    try { const result = await cvsCopy(cardImage().canvas); note.textContent = result.text; note.dataset.ok = result.ok ? "1" : ""; }
    catch (error) { note.textContent = error.message; note.dataset.ok = ""; }
  });
}

// ---- 2. the spray field: the same filtered balls as the chart, on a drawn field, with the ball under the pointer described
/** The field in feet from home plate (x toward right field, y toward centre), the window the chart's axes show. */
const SPRAY_WINDOW = { left: -300, right: 300, bottom: -20, top: 480 };
function drawSprayField(ctx, shown, point, park) {
  const holder = $("cv-spray-host"), tip = $("cv-spray-tip");
  const balls = shown.map(r => ({ r, ...point(r), kind: BASES[r.events] ? r.events : "out" }));
  const colors = Object.fromEntries(OUTCOMES.map(([key, , color]) => [key, token(color)]));
  let fit = null, hover = -1;
  const paint = () => {
    fit = cvsFit(holder, (SPRAY_WINDOW.top - SPRAY_WINDOW.bottom) / (SPRAY_WINDOW.right - SPRAY_WINDOW.left), 760);
    const { canvas, ctx: c, width, height } = fit, s = width / (SPRAY_WINDOW.right - SPRAY_WINDOW.left);
    const X = x => (x - SPRAY_WINDOW.left) * s, Y = y => height - (y - SPRAY_WINDOW.bottom) * s;
    c.fillStyle = token("--surface"); c.fillRect(0, 0, width, height);
    const grass = cvsRgb(token("--pc-low")), dirt = cvsRgb(token("--pc-high"));
    const fence = park ? fencePoints(park) : Array.from({ length: 61 }, (_, i) => feetAt(420, -45 + 1.5 * i));
    c.beginPath(); c.moveTo(X(0), Y(0));   // fair territory: inside the foul lines and the fence (420 ft when no park is known)
    for (const p of fence) c.lineTo(X(p.x), Y(p.y));
    c.closePath(); c.fillStyle = `rgba(${grass.join(",")},0.10)`; c.fill();
    c.strokeStyle = token(park ? "--ink-2" : "--rule"); c.lineWidth = 1.5; c.stroke();
    c.save(); c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(-420 * Math.SQRT1_2), Y(420 * Math.SQRT1_2)); c.lineTo(X(420 * Math.SQRT1_2), Y(420 * Math.SQRT1_2)); c.closePath(); c.clip();
    c.beginPath(); c.arc(X(0), Y(60.5), 95 * s, 0, 2 * Math.PI); c.fillStyle = `rgba(${dirt.join(",")},0.14)`; c.fill(); c.restore();   // the infield dirt: 95 ft around the mound
    c.strokeStyle = token("--ink-2"); c.lineWidth = 1; c.beginPath();   // the bases, 90 ft apart
    const base = 90 / Math.SQRT2;
    c.moveTo(X(0), Y(0)); c.lineTo(X(base), Y(base)); c.lineTo(X(0), Y(2 * base)); c.lineTo(X(-base), Y(base)); c.closePath(); c.stroke();
    c.fillStyle = token("--ink");
    for (const b of BASES_XY) { c.save(); c.translate(X(b.x), Y(b.y)); c.rotate(Math.PI / 4); c.fillRect(-4, -4, 8, 8); c.restore(); }
    c.setLineDash([3, 5]); c.strokeStyle = token("--muted"); c.fillStyle = token("--muted"); c.font = `${11}px ${token("--mono") || "monospace"}`;   // reference distances from home plate, not park walls
    for (const feet of park ? [] : [250, 300, 350, 400]) {
      c.beginPath();
      for (let a = -45; a <= 45; a += 1.5) { const px = X(feet * Math.sin(a * Math.PI / 180)), py = Y(feet * Math.cos(a * Math.PI / 180)); if (a === -45) c.moveTo(px, py); else c.lineTo(px, py); }
      c.stroke();
      c.fillText(`${feet} ft`, X(0) + 4, Y(feet) - 3);
    }
    c.setLineDash([]);
    if (park) {   // each listed distance beside its point of the fence
      c.fillStyle = token("--ink-2"); c.textAlign = "center";
      for (const p of fence) c.fillText(`${p.feet} ft`, X(p.x * 1.07), Y(p.y * 1.07));
      c.textAlign = "left";
    }
    let inside = 0;
    balls.forEach((b, k) => {
      const px = X(b.x), py = Y(b.y);
      if (px < 0 || px > width || py < 0 || py > height) return;
      inside++;
      c.beginPath(); c.arc(px, py, k === hover ? 6 : 3.4, 0, 2 * Math.PI);
      c.fillStyle = alpha(colors[b.kind], b.kind === "out" ? 0.6 : 0.92); c.fill();
      c.lineWidth = k === hover ? 2 : 0.8; c.strokeStyle = k === hover ? token("--ink") : token("--surface"); c.stroke();
    });
    canvas.dataset.result = JSON.stringify({ drawn: balls.length, inside, width, height, scale: s });
    canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", `Spray field: ${balls.length} balls in play`);
  };
  paint();
  const near = event => {
    const box = fit.canvas.getBoundingClientRect(), s = fit.width / (SPRAY_WINDOW.right - SPRAY_WINDOW.left);
    const mx = event.clientX - box.left, my = event.clientY - box.top;
    let best = -1, bestDistance = 11;
    balls.forEach((b, k) => { const d = Math.hypot((b.x - SPRAY_WINDOW.left) * s - mx, fit.height - (b.y - SPRAY_WINDOW.bottom) * s - my); if (d < bestDistance) { best = k; bestDistance = d; } });
    return best;
  };
  holder.addEventListener("pointermove", event => {
    const k = near(event);
    if (k === hover) return;
    hover = k;
    if (k < 0) tip.textContent = "Hover a ball for its detail.";
    else {
      const { r, x, y } = balls[k];
      tip.textContent = `${r.date} · ${(BASES[r.events] ? r.events : r.events || "out").replaceAll("_", " ")} · ${r.launch_speed ? r.launch_speed.toFixed(1) + " mph" : "no exit velocity"}` +
        `${isNum(r.launch_angle) ? `, ${Math.round(r.launch_angle)}°` : ""} · about ${Math.round(Math.hypot(x, y))} ft · xwOBA ${isNum(r.xwoba) ? r.xwoba.toFixed(3) : "n/a"}`;
    }
    paint();
  });
  holder.addEventListener("pointerleave", () => { if (hover >= 0) { hover = -1; tip.textContent = "Hover a ball for its detail."; paint(); } });
  cvsWatch(holder, paint);
  window.canvasFx = { ...window.canvasFx, sprayBalls: balls, sprayHost: holder };
}

// ---- 3. pitch flight animation: each pitch type's average flight, from release to the front of the plate, played in slow motion
/** Where a flight `path` (points with y, x, z and t, the seconds since release) is at time `t`; held at the plate after it arrives. */
function flightAt(path, t) {
  if (t <= 0) return { ...path[0] };
  const last = path.length - 1;
  if (t >= path[last].t) return { ...path[last] };
  let k = 0;
  while (path[k + 1].t < t) k++;
  const f = (t - path[k].t) / (path[k + 1].t - path[k].t);
  return { y: path[k].y + f * (path[k + 1].y - path[k].y), x: path[k].x + f * (path[k + 1].x - path[k].x), z: path[k].z + f * (path[k + 1].z - path[k].z), t };
}
const FLIGHT_SPEEDS = [["0.1", "0.1× (very slow)"], ["0.25", "0.25×"], ["0.5", "0.5×"], ["1", "Real time"]];
async function drawFlight(ctx) {
  const rows = await needPitches(ctx, "flight animation");
  if (!rows) return;
  const types = [...groupBy(rows, r => r.pitch_type)].filter(([type, list]) => type && list.length >= 25).sort((a, b) => b[1].length - a[1].length).slice(0, 6)
    .map(([type, list]) => {
      const shape = meanShape(list), path = flightPath(shape, 80);
      const speeds = list.map(r => r.velo).filter(isNum);
      return path && { type, name: list[0].pitch_name || type, path, duration: path.at(-1).t, n: list.length, velo: speeds.length ? speeds.reduce((s, v) => s + v, 0) / speeds.length : null,
        color: PITCH_COLORS[type] || "#999999", shape };
    }).filter(Boolean);
  if (!types.length) { setBody(ctx, `<div class="status">${esc(ctx.name)} has no pitch type with 25 pitches and full flight data in ${ctx.season}.</div>`); return; }
  const speed = Number(ppOption("flight.speed", "0.25"));
  setControls(ctx, optionField("flight.speed", "Speed", FLIGHT_SPEEDS, "0.25"));
  const zoneBottom = rows.map(r => r.sz_bot).filter(isNum), zoneTop = rows.map(r => r.sz_top).filter(isNum);
  const mean = list => list.reduce((s, v) => s + v, 0) / (list.length || 1), zone = { bottom: mean(zoneBottom) || 1.6, top: mean(zoneTop) || 3.5 };
  if (!setBody(ctx, `<div class="cv-actions"><button type="button" class="ghost" id="cv-flight-play">Pause</button><button type="button" class="ghost" id="cv-flight-restart">Restart</button>` +
    `<button type="button" class="ghost" id="cv-flight-record">Record WebM</button><button type="button" class="ghost" id="cv-flight-save" hidden>Download recording</button>` +
    `<span class="def" id="cv-flight-note" role="status"></span></div><div class="cv-host" id="cv-flight-host"><canvas role="img" aria-label="${esc(`${ctx.name}'s average pitch flights, ${ctx.season}`)}"></canvas></div>` +
    notes(`Each pitch type’s average flight in ${ctx.season}, from its release point to the front of the plate, from the Statcast release point, velocity and acceleration (constant acceleration, as the Tunnels panel draws it); ` +
      `the strike-zone box is the average zone. Slow motion by default: a pitch takes about ${(mean(types.map(t => t.duration)) * 1000).toFixed(0)} ms. Types with fewer than 25 pitches are left out.`,
      "Table: <code>silver.pitches</code>"))) return;
  const host = $("cv-flight-host"), play = $("cv-flight-play"), note = $("cv-flight-note");
  const longest = Math.max(...types.map(t => t.duration)), hold = 0.5;
  let fit = null, clock = 0, running = true, recording = false, last = performance.now(), frame = 0, blob = null;
  const side = { x: 46, r: 14 };
  function paint() {
    const { ctx: c, width, height } = fit, plotW = width - side.x - side.r;
    const X = y => side.x + (56 - y) / 56 * plotW;   // y is feet from the front of the plate
    const top = 38, bottom = height - 44, Z = z => bottom - z / 7 * (bottom - top);
    c.fillStyle = token("--surface"); c.fillRect(0, 0, width, height);
    c.strokeStyle = token("--grid"); c.lineWidth = 1; c.fillStyle = token("--ink-2"); c.font = `11px ${token("--mono") || "monospace"}`; c.textAlign = "right";
    for (const z of [0, 1, 2, 3, 4, 5, 6, 7]) { c.beginPath(); c.moveTo(side.x, Z(z)); c.lineTo(side.x + plotW, Z(z)); c.stroke(); c.fillText(`${z} ft`, side.x - 6, Z(z) + 4); }
    c.textAlign = "center";
    for (const y of [50, 40, 30, 20, 10, 0]) c.fillText(`${y}`, X(y), bottom + 18);
    c.fillText("feet from the front of the plate", side.x + plotW / 2, height - 6);
    c.strokeStyle = token("--ink-2"); c.lineWidth = 1.5;
    c.strokeRect(X(0) - 1, Z(zone.top), 2, Z(zone.bottom) - Z(zone.top));   // the zone at the front of the plate
    for (const t of types) {
      const now = flightAt(t.path, clock), upto = t.path.filter(p => p.t < clock);
      c.lineWidth = 2; c.strokeStyle = t.color; c.globalAlpha = 0.7;
      c.beginPath();
      upto.forEach((p, k) => { if (k === 0) c.moveTo(X(p.y), Z(p.z)); else c.lineTo(X(p.y), Z(p.z)); });
      c.lineTo(X(now.y), Z(now.z)); c.stroke();
      c.globalAlpha = 1; c.fillStyle = t.color;
      c.beginPath(); c.arc(X(now.y), Z(now.z), 4.5, 0, 2 * Math.PI); c.fill(); c.strokeStyle = token("--surface"); c.lineWidth = 1.2; c.stroke();
    }
    c.textAlign = "left"; c.font = `600 12px ${token("--mono") || "monospace"}`;
    types.forEach((t, k) => { c.fillStyle = t.color; c.fillRect(side.x + k * 128, 12, 10, 10); c.fillStyle = token("--ink"); c.fillText(`${t.name.slice(0, 11)} ${t.velo ? Math.round(t.velo) : ""}`, side.x + 15 + k * 128, 21); });
    c.font = `11px ${token("--mono") || "monospace"}`; c.fillStyle = token("--ink-2");
    c.textAlign = "right"; c.fillText(`${speed}× · ${(Math.min(clock, longest) * 1000).toFixed(0)} ms`, width - side.r, 21);
    fit.canvas.dataset.result = JSON.stringify({ types: types.map(t => t.type), clock, speed });
  }
  function layout() { fit = cvsFit(host, 0.42, 860); paint(); }
  function tick(now) {
    frame = requestAnimationFrame(tick);
    if (!host.isConnected) { cancelAnimationFrame(frame); return; }
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (running && !recording) { clock += dt * speed; if (clock > longest + hold * speed) clock = 0; }
    paint();
  }
  layout();
  cvsWatch(host, layout);
  frame = requestAnimationFrame(tick);
  play.addEventListener("click", () => { running = !running; play.textContent = running ? "Pause" : "Play"; });
  $("cv-flight-restart").addEventListener("click", () => { clock = 0; });
  $("cv-flight-record").addEventListener("click", async () => {
    if (recording) return;
    recording = true; note.textContent = "Recording one flight…"; clock = 0;
    try {
      const started = performance.now(), seconds = longest / speed + 0.3;
      blob = await cvsRecord(fit.canvas, async () => {
        await new Promise(resolve => {
          const step = now => { clock = Math.min(longest, (now - started) / 1000 * speed); if (now - started < seconds * 1000) requestAnimationFrame(step); else resolve(); };
          requestAnimationFrame(step);
        });
      });
      const seen = await cvsVideoCoverage(blob, cvsRgb(token("--surface")));
      note.textContent = `recorded ${Math.round(blob.size / 1024)} KB ${blob.type}, ${seen.duration.toFixed(1)} s; ${(100 * seen.early).toFixed(1)}% of an early frame is ink against ${(100 * seen.late).toFixed(1)}% of a late one` +
        ` (${seen.late > seen.early * 1.15 ? "the flights build up, as they should" : "the frames look alike: check the recording"})`;
      note.dataset.coverage = JSON.stringify(seen);
      $("cv-flight-save").hidden = false;
    } catch (error) { note.textContent = `could not record: ${error.message}`; }
    recording = false; clock = 0;
  });
  $("cv-flight-save").addEventListener("click", () => { if (blob) cvsFile(blob, `flight-${cvsSlug(ctx.name)}-${ctx.season}.webm`); });
  window.canvasFx = { ...window.canvasFx, flight: { types, flightAt, zone, setClock: t => { clock = t; running = false; paint(); }, get canvas() { return fit.canvas; } } };
}

// ---- 4. the league pitch map: every located pitch of the season behind the player's own, the league layer drawn by a worker
/** A season's located pitches for everyone: typed arrays x and z (feet from the catcher's view, front of the plate), sorted by month. */
function cvsLeague(season) {
  return cached(`cvs-league|${season}`, async () => {
    const started = performance.now();
    const table = await snapshotTable(gtSql(`SELECT CAST(x AS FLOAT) AS x, CAST(z AS FLOAT) AS z FROM (
  SELECT ${plateAtFront("p", "x")} AS x, ${plateAtFront("p", "z")} AS z FROM silver.pitches AS p
  WHERE p.game_year = ${season} AND coalesce(p.description, '') NOT IN ('automatic_ball', 'automatic_strike') AND p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL)
WHERE x IS NOT NULL AND z IS NOT NULL`));
    return { x: table.getChild("x").toArray(), z: table.getChild("z").toArray(), n: table.numRows, season, loadMs: performance.now() - started };
  });
}
/** The player's located pitches that season at the front of the plate, with what happened. */
function cvsPlayerPitches(role, id, season) {
  const column = role === "hitters" ? "batter" : "pitcher";
  return cached(`cvs-player|${role}|${id}|${season}`, () => gtRows(`SELECT CAST(${plateAtFront("p", "x")} AS DOUBLE) AS x, CAST(${plateAtFront("p", "z")} AS DOUBLE) AS z,
  strftime(p.game_date, '%Y-%m-%d') AS date, p.pitch_type, p.pitch_name, p.release_speed AS velo, p.description, p.events, p.stand, p.p_throws
FROM silver.pitches AS p
WHERE p.game_year = ${season} AND p.${column} = ${id} AND coalesce(p.description, '') NOT IN ('automatic_ball', 'automatic_strike') AND p.plate_x IS NOT NULL AND p.plate_z IS NOT NULL
ORDER BY p.game_date, p.game_pk, p.at_bat_number, p.pitch_number`).then(rows => rows.filter(r => isNum(r.x) && isNum(r.z))));
}
const PITCH_RESULTS = [["ball", "Ball", "--muted"], ["called", "Called strike", "--s3"], ["whiff", "Swinging strike", "--s8"], ["foul", "Foul", "--s4"], ["play", "In play", "--s1"]];
function pitchResult(description) {
  if (WHIFFS.has(description)) return "whiff";
  if (description === "called_strike") return "called";
  if (description === "foul" || description === "foul_bunt" || description === "bunt_foul_tip" || description === "foul_pitchout") return "foul";
  if (typeof description === "string" && description.startsWith("hit_into_play")) return "play";
  return "ball";
}
/** The map's window: x from -2.4 to 2.4 ft, z from 0.2 to 5.0 ft, square, `width` CSS pixels across; the strike zone in it. */
const cvsMapGeo = width => ({ width, height: width, scale: width / 4.8, left: -2.4, bottom: 0.2, zone: { left: -17 / 24, right: 17 / 24, bottom: 1.6, top: 3.5 } });
/** The league layer as an ImageBitmap (or canvas), from a worker or the page; cached per size, style and theme. */
function cvsLeagueLayer(season, style, geo, dpr, where) {
  const palette = cvsPalette(), key = `${season}|${style}|${geo.width}|${dpr}|${palette.key}|${where}`;
  return cached(`cvs-layer|${key}`, async () => {
    const league = await cvsLeague(season), started = performance.now();
    if (where === "worker" && cvsCanWork()) {
      await cvsStore(`league${season}`, { x: league.x, z: league.z, n: league.n });
      const { bitmap } = await cvsAsk({ type: "draw", how: "cvsLayer", key: `league${season}`, width: geo.width, height: geo.height, dpr, args: [geo, style, palette] });
      return { image: bitmap, ms: performance.now() - started, where, n: league.n };
    }
    const canvas = cvsScratch(Math.round(geo.width * dpr), Math.round(geo.height * dpr)), c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    cvsLayer(c, geo.width, geo.height, league, geo, style, palette);
    return { image: canvas, ms: performance.now() - started, where: "page", n: league.n };
  });
}
/** Counts of the pitches in the nine zone cells, top row first (row-major), left to right as the catcher sees it. */
function cvsZoneCounts(geo, points) {
  const { left, right, bottom, top } = geo.zone, counts = new Array(9).fill(0);
  for (const p of points) {
    if (p.x < left || p.x >= right || p.z < bottom || p.z >= top) continue;
    counts[Math.floor((top - p.z) / ((top - bottom) / 3)) * 3 + Math.floor((p.x - left) / ((right - left) / 3))]++;
  }
  return counts;
}
const CELL_NAMES = ["upper left", "upper middle", "upper right", "middle left", "middle", "middle right", "lower left", "lower middle", "lower right"];

async function drawPitchMap(ctx) {
  const league = ppOption("pitchmap.league", "off"), colorBy = ppOption("pitchmap.color", "result"), where = "worker";
  setControls(ctx, optionField("pitchmap.league", "League backdrop", [["off", "Off"], ["density", "Density of every pitch"], ["points", "Dots of every pitch"]], "off") +
    optionField("pitchmap.color", "Color the player’s pitches by", [["result", "Result"], ["type", "Pitch type"]], "result"));
  setBody(ctx, `<div class="status" role="status">Reading ${esc(ctx.name)}’s ${ctx.season} pitch locations…</div>`);
  const mine = await cvsPlayerPitches(ctx.role, ctx.id, ctx.season);
  if (!ctx.live()) return;
  if (!mine.length) { setBody(ctx, `<div class="status">No located pitches held for ${esc(ctx.name)} in ${ctx.season}.</div>`); return; }
  const types = [...groupBy(mine, r => r.pitch_type)].filter(([t]) => t).sort((a, b) => b[1].length - a[1].length);
  const legendItems = colorBy === "result" ? PITCH_RESULTS.map(([k, label, color]) => [label, token(color), mine.filter(r => pitchResult(r.description) === k).length])
    : types.slice(0, 8).map(([t, list]) => [list[0].pitch_name || t, PITCH_COLORS[t] || "#999999", list.length]);
  if (!setBody(ctx, `<div class="cv-legend">${legendItems.map(([label, color, n]) => `<span><i style="background:${color}"></i>${esc(label)} ${n.toLocaleString()}</span>`).join("")}</div>` +
    `<div class="cv-host" id="cv-map-host"><canvas></canvas></div><div class="cv-tip" id="cv-map-tip" role="status">Hover a pitch, or a cell of the zone.</div><div class="cv-tip" id="cv-map-note" role="status"></div>` +
    notes(`Every located ${ctx.season} pitch ${ctx.role === "hitters" ? "seen by" : "thrown by"} ${esc(ctx.name)} (${mine.length.toLocaleString()}), the catcher’s view, at the front of the plate (2026 locations are moved there along each pitch’s flight). ` +
      "The box is a typical strike zone, 17 inches wide and 1.6 to 3.5 ft high; the batter’s own zone differs. The league backdrop is every pitch of the season, drawn by a worker so the page stays responsive; it reads about 700,000 locations the first time.",
      "Table: <code>silver.pitches</code>"))) return;
  const host = $("cv-map-host"), tip = $("cv-map-tip"), noteLine = $("cv-map-note");
  const counts = cvsZoneCounts(cvsMapGeo(480), mine), inZone = counts.reduce((a, b) => a + b, 0);
  let fit = null, hover = -1, layer = null, token0 = 0;
  let resultColors = {};
  const colorOf = r => colorBy === "result" ? resultColors[pitchResult(r.description)] : PITCH_COLORS[r.pitch_type] || "#999999";
  async function paint() {
    const mark = ++token0;
    fit = cvsFit(host, 1, 560);
    resultColors = Object.fromEntries(PITCH_RESULTS.map(([k, , color]) => [k, token(color)]));
    const geo = cvsMapGeo(fit.width), { ctx: c, width, dpr } = fit, s = geo.scale;
    const X = x => (x - geo.left) * s, Y = z => geo.height - (z - geo.bottom) * s;
    if (league !== "off") {
      noteLine.textContent = `Loading the league’s ${ctx.season} pitches (about 4 s the first time)…`;
      try {
        layer = await cvsLeagueLayer(ctx.season, league, geo, dpr, where);
        noteLine.textContent = `League layer: ${layer.n.toLocaleString()} pitches, ${Math.round(layer.ms)} ms (${layer.where === "worker" ? "in a worker" : "on the page"}).`;
      } catch (error) { layer = null; noteLine.textContent = `The league layer did not draw: ${error.message}`; }
      if (mark !== token0 || !ctx.live()) return;
    } else { layer = null; noteLine.textContent = ""; }
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.fillStyle = token("--surface"); c.fillRect(0, 0, width, geo.height);
    if (layer) c.drawImage(layer.image, 0, 0, width, geo.height);   // one pixel per device pixel
    c.strokeStyle = token("--ink"); c.lineWidth = 1; c.globalAlpha = 0.85;
    const { left, right, bottom, top } = geo.zone;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const x0 = left + j * (right - left) / 3, z1 = top - i * (top - bottom) / 3;
      if (i * 3 + j === hover) { c.fillStyle = alpha(token("--accent"), 0.3); c.fillRect(X(x0), Y(z1), (right - left) / 3 * s, (top - bottom) / 3 * s); }
      c.strokeRect(X(x0), Y(z1), (right - left) / 3 * s, (top - bottom) / 3 * s);
    }
    c.globalAlpha = 1;
    for (const r of mine) {
      const px = X(r.x), py = Y(r.z);
      if (px < 0 || px > width || py < 0 || py > geo.height) continue;
      c.beginPath(); c.arc(px, py, 2.6, 0, 2 * Math.PI); c.fillStyle = alpha(colorOf(r), 0.8); c.fill();
    }
    fit.canvas.dataset.result = JSON.stringify({ player: mine.length, inZone, cells: counts, league: layer ? { n: layer.n, ms: layer.ms, where: layer.where } : null, width });
    fit.canvas.setAttribute("role", "img"); fit.canvas.setAttribute("aria-label", `Pitch map: ${mine.length} pitches`);
  }
  host.addEventListener("pointermove", event => {
    if (!fit) return;
    const box = fit.canvas.getBoundingClientRect(), geo = cvsMapGeo(fit.width), mx = event.clientX - box.left, my = event.clientY - box.top;
    let best = null, bestDistance = 9;
    for (const r of mine) { const d = Math.hypot((r.x - geo.left) * geo.scale - mx, geo.height - (r.z - geo.bottom) * geo.scale - my); if (d < bestDistance) { best = r; bestDistance = d; } }
    const x = mx / geo.scale + geo.left, z = (geo.height - my) / geo.scale + geo.bottom, { left, right, bottom, top } = geo.zone;
    const cell = x >= left && x < right && z >= bottom && z < top ? Math.floor((top - z) / ((top - bottom) / 3)) * 3 + Math.floor((x - left) / ((right - left) / 3)) : -1;
    tip.textContent = best ? `${best.date} · ${best.pitch_name || best.pitch_type || "pitch"}${best.velo ? ` ${best.velo.toFixed(1)} mph` : ""} · ${(best.description || "").replaceAll("_", " ")}${best.events ? ` (${best.events.replaceAll("_", " ")})` : ""}`
      : cell >= 0 ? `${CELL_NAMES[cell]}: ${counts[cell].toLocaleString()} of ${mine.length.toLocaleString()} pitches (${(100 * counts[cell] / mine.length).toFixed(1)}%)` : "Hover a pitch, or a cell of the zone.";
    if (cell !== hover) { hover = cell; paint(); }
  });
  cvsWatch(host, paint);
  await paint();
  window.canvasFx = { ...window.canvasFx, pitchMap: { mine, counts, geo: cvsMapGeo, league: cvsLeague, layer: cvsLeagueLayer, pixels: cvsPixels, get canvas() { return fit.canvas; } } };
}

window.canvasFx = { ...window.canvasFx, cardImage, cardShape, cvsScatterPlugin, cvsLeague, cvsLeagueLayer, cvsPixels, cvsMapGeo, cvsZoneCounts, flightAt, workerKeys: cvsSent };
