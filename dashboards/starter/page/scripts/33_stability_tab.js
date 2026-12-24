/* The optional “Stat stability” tab: shows another finished page inside this one.
   It appears only when settings.toml names that page under stability_page. */
// ---- Stat stability: the stability dashboard's own page in a frame, so its scripts and styles stay apart from this page's.
const stabilityPage = JSON.parse($("stability-page").textContent);
function buildStability(host) {
  const frame = document.createElement("iframe");
  frame.className = "stability-frame";
  frame.title = "Stat stability";
  frame.scrolling = "no";
  /** Make the frame as tall as the stability page, so the page scrolls and the frame does not. */
  function fit() {
    const doc = frame.contentDocument, page = doc?.querySelector(".page");
    if (!page || host.hidden) return;
    const below = parseFloat(doc.defaultView.getComputedStyle(doc.body).marginBottom) || 0;
    frame.style.height = `${Math.ceil(page.offsetTop + page.offsetHeight + below)}px`;
  }
  // One of each control, never shown: whatever the theme does to these, the frame takes. So a new theme needs nothing here.
  const probes = document.createElement("div");
  probes.hidden = true;
  probes.innerHTML = `<h1></h1><h2></h2><h3></h3><span class="eyebrow"></span><label class="field"></label><div class="card"></div>
    <select></select><div class="segments"><button></button><button aria-pressed="true"></button></div><button class="ghost"></button>
    <table class="data"><tr><th></th></tr></table>`;
  host.append(probes);
  const TYPE = ["font-family", "font-weight", "letter-spacing"], LABEL = [...TYPE, "font-size", "text-transform"];
  const BOX = ["background-color", "border-color", "border-radius"];
  // [elements in the frame, the probe they copy, the properties they take from it]
  const LOOKS = [
    ["h1", "h1", [...TYPE, "color"]],
    ["h2", "h2", [...TYPE, "color", "font-size"]],
    ["h3", "h3", [...TYPE, "color", "font-size"]],
    [".eyebrow", ".eyebrow", [...LABEL, "color"]],
    [":is(.field > label, .field > span.lab)", ".field", [...LABEL, "color"]],
    ["th button", "th", LABEL],   // not its color, which marks the sorted column
    ["th", "th", ["background-color"]],
    [".panel", ".card", [...BOX, "background-image"]],
    [":is(select, input[type=number])", "select", BOX],
    [".seg button", ".segments button", [...BOX, "color", "font-family", "font-weight"]],
    ['.seg button[aria-pressed="true"]', '.segments [aria-pressed="true"]', [...BOX, "color"]],
    [".plotbtn", ".ghost", [...BOX, "color"]],
  ];
  /** Give the frame this page's look, whichever theme, fonts and text size are chosen. */
  function syncTheme() {
    const doc = frame.contentDocument, root = doc?.documentElement;
    if (!root) return;
    const names = ["--surface", "--wash", "--rule", "--grid", "--ink", "--ink-2", "--muted", "--accent", "--on-accent",
      "--ref", "--body", "--display", "--mono", "--text-scale", ...Array.from({ length: 8 }, (_, i) => `--s${i + 1}`)];
    for (const name of names) root.style.setProperty(name, token(name));
    for (const link of document.querySelectorAll('link[href*="fonts.googleapis.com"]'))   // a frame loads its own fonts
      if (!doc.querySelector(`link[href="${link.href}"]`)) doc.head.append(link.cloneNode());
    let look = doc.getElementById("page-look");
    if (!look) { look = doc.createElement("style"); look.id = "page-look"; doc.head.append(look); }
    look.textContent = [":root body { background: transparent; }",   // so this page's own background shows through
      ...LOOKS.map(([inFrame, probe, properties]) => {
        const style = getComputedStyle(probes.querySelector(probe));
        return `:root ${inFrame} { ${properties.map(p => `${p}: ${style.getPropertyValue(p)};`).join(" ")} }`;
      })].join("\n");
    const mode = getComputedStyle(document.documentElement).colorScheme.includes("dark") ? "dark" : "light";
    root.style.setProperty("color-scheme", mode);
    root.setAttribute("data-theme", mode);   // last: the frame redraws its charts when this is set
  }
  frame.addEventListener("load", () => {
    const page = frame.contentDocument.querySelector(".page");
    Object.assign(page.style, { maxWidth: "none", paddingInline: "0" });   // as wide as the other tabs
    frame.contentDocument.body.style.margin = "0";
    new frame.contentWindow.ResizeObserver(fit).observe(page);
    syncTheme(); fit();
  });
  // theme, fonts and text size are set on the root element; "Match the computer" changes nothing there
  new MutationObserver(syncTheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "style", "data-text"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncTheme);
  frame.srcdoc = stabilityPage;
  host.append(frame);
  return { show: fit };
}
if (stabilityPage) tabs.register("stability", buildStability);
else { $("tab-stability").remove(); $("stability-panel").remove(); }

