/* Themes, fonts and text sizes: the lists the viewer chooses from in the “Settings” box. This runs before the rest
   of the page appears, so the page never flashes in the wrong colors. The first choices come from settings.toml. */
window.pageSettings = (() => {
  const page = document.documentElement.dataset;   // what settings.toml says, written on the <html> tag
  const KEY = `${page.dashboard}-settings-v1`;
  /* Each option is [name shown, CSS value, Google Fonts family to load]. The page always loads IBM Plex and Archivo; a
     Google font is loaded only when it is chosen, and fonts without one are those a computer already has. */
  const SANS = {
    plex: ["IBM Plex Sans", '"IBM Plex Sans", -apple-system, "Segoe UI", sans-serif'],
    system: ["System", '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'],
    arial: ["Arial", "Arial, Helvetica, sans-serif"],
    helvetica: ["Helvetica", '"Helvetica Neue", Helvetica, Arial, sans-serif'],
    verdana: ["Verdana", "Verdana, Geneva, sans-serif"],
    tahoma: ["Tahoma", "Tahoma, Verdana, sans-serif"],
    trebuchet: ["Trebuchet MS", '"Trebuchet MS", Helvetica, sans-serif'],
    roboto: ["Roboto", 'Roboto, Arial, sans-serif', "Roboto:wght@400;500;600;700"],
    opensans: ["Open Sans", '"Open Sans", Arial, sans-serif', "Open+Sans:wght@400;500;600;700"],
    lato: ["Lato", 'Lato, Arial, sans-serif', "Lato:wght@400;700"],
    montserrat: ["Montserrat", 'Montserrat, Arial, sans-serif', "Montserrat:wght@400;500;600;700"],
    poppins: ["Poppins", 'Poppins, Arial, sans-serif', "Poppins:wght@400;500;600;700"],
    inter: ["Inter", 'Inter, Arial, sans-serif', "Inter:wght@400;500;600;700"],
    noto: ["Noto Sans", '"Noto Sans", Arial, sans-serif', "Noto+Sans:wght@400;500;600;700"],
    raleway: ["Raleway", 'Raleway, Arial, sans-serif', "Raleway:wght@400;500;600;700"],
    nunito: ["Nunito", 'Nunito, Arial, sans-serif', "Nunito:wght@400;500;600;700"],
    georgia: ["Georgia", 'Georgia, "Times New Roman", serif'],
    times: ["Times New Roman", '"Times New Roman", Times, serif'],
    palatino: ["Palatino", 'Palatino, "Palatino Linotype", "Book Antiqua", serif'],
    merriweather: ["Merriweather", 'Merriweather, Georgia, serif', "Merriweather:wght@400;700"],
  };
  /* A theme sets the page's colors; the chart series, percentile and diverging colors are the light or dark set the
     page was designed with (picked by the theme's mode), so a color means the same thing in every theme. */
  const MODE = {
    light: { "--pos-rgb": "42, 120, 214", "--neg-rgb": "200, 50, 47",
      "--sql-number": "#6250d6", "--red-text": "#a82523",
      "--s1": "#2a78d6", "--s2": "#eb6834", "--s3": "#1baf7a", "--s4": "#eda100", "--s5": "#e87ba4", "--s6": "#008300",
      "--s7": "#6250d6", "--s8": "#e34948" },
    dark: { "--pos-rgb": "57, 135, 229", "--neg-rgb": "230, 103, 103",
      "--sql-number": "#b0a7f5", "--red-text": "#f2a5a5",
      "--s1": "#3987e5", "--s2": "#d95926", "--s3": "#199e70", "--s4": "#c98500", "--s5": "#d55181", "--s6": "#00a300",
      "--s7": "#9085e9", "--s8": "#e66767" },
  };
  // [name, mode, surface, wash, rule, grid, ink, ink-2, muted, accent, text on accent, reference line]
  const THEMES = {
    "parchment": ["Parchment", "light", "#f2f3c3", "#e9dc9c", "#cdb565", "#e2dc9f", "#100e00", "#3f3200", "#66571c", "#7a5009", "#fffbe0", "#b3261e"],
    "parchment-dark": ["Parchment dark", "dark", "#272112", "#332a16", "#6a5828", "#4a3e1e", "#fbf3d9", "#eadfb5", "#c9b98c", "#eeb347", "#1a1200", "#ff8a7a"],
    "ember": ["Ember", "dark", "#191613", "#231f1b", "#322c26", "#262220", "#f5f1ec", "#c9c2ba", "#8f877e", "#fd761b", "#1a0d03", "#ff5c7a"],
    "solarized-light": ["Solarized Light", "light", "#fdf6e3", "#eee8d5", "#d9d2bd", "#ece6d2", "#073642", "#4f646b", "#546d72", "#1d6aa7", "#fff", "#dc322f"],
    "github-light": ["GitHub Light", "light", "#ffffff", "#eff2f5", "#d0d7de", "#eaeef2", "#1f2328", "#59636e", "#686f78", "#0969da", "#fff", "#cf222e"],
    "gruvbox-light": ["Gruvbox Light", "light", "#fbf1c7", "#f2e5bc", "#d5c4a1", "#ebdbb2", "#3c3836", "#5f5650", "#6f655c", "#076678", "#fff", "#9d0006"],
    "catppuccin-latte": ["Catppuccin Latte", "light", "#eff1f5", "#e6e9ef", "#ccd0da", "#e1e4eb", "#4c4f69", "#5c5f77", "#65687e", "#1c5ee1", "#fff", "#d20f39"],
    "high-contrast-light": ["High contrast light", "light", "#ffffff", "#ededed", "#5c5c5c", "#c4c4c4", "#000000", "#1a1a1a", "#454545", "#0040c0", "#fff", "#b00000"],
    "solarized-dark": ["Solarized Dark", "dark", "#002b36", "#0d3f4c", "#24525e", "#0f3e49", "#eee8d5", "#a3b0b0", "#99a5a3", "#63abdf", "#00141a", "#e0524f"],
    "nord": ["Nord", "dark", "#2e3440", "#3b4252", "#4c566a", "#3a4150", "#eceff4", "#d8dee9", "#a6aebc", "#88c0d0", "#2e3440", "#e0838c"],
    "dracula": ["Dracula", "dark", "#282a36", "#383a4a", "#4b4e63", "#373949", "#f8f8f2", "#d9d9e3", "#9ca3cb", "#bd93f9", "#282a36", "#ff6e6e"],
    "monokai": ["Monokai", "dark", "#272822", "#3a3b33", "#4e4d43", "#383932", "#f8f8f2", "#d4d4c8", "#a7a492", "#66d9ef", "#272822", "#f92672"],
    "one-dark": ["One Dark", "dark", "#282c34", "#2f343f", "#3e4451", "#323741", "#e6e9ef", "#b9bfca", "#969ca7", "#61afef", "#21252b", "#e06c75"],
    "github-dark": ["GitHub Dark", "dark", "#0d1117", "#1c2128", "#30363d", "#21262d", "#e6edf3", "#c0c8d1", "#8b949e", "#4493f8", "#0d1117", "#f85149"],
    "gruvbox-dark": ["Gruvbox Dark", "dark", "#282828", "#3c3836", "#504945", "#3a3735", "#fbf1c7", "#d5c4a1", "#afa089", "#89aa9d", "#282828", "#fb4934"],
    "tokyo-night": ["Tokyo Night", "dark", "#1a1b26", "#292e42", "#3b4261", "#2a2e42", "#c0caf5", "#a9b1d6", "#8e94b7", "#7aa2f7", "#1a1b26", "#f7768e"],
    "catppuccin-mocha": ["Catppuccin Mocha", "dark", "#1e1e2e", "#2c2c3f", "#45475a", "#313244", "#cdd6f4", "#bac2de", "#9399b2", "#89b4fa", "#1e1e2e", "#f38ba8"],
    "high-contrast-dark": ["High contrast dark", "dark", "#000000", "#1c1c1c", "#9e9e9e", "#3a3a3a", "#ffffff", "#f0f0f0", "#c8c8c8", "#6cb4ff", "#000000", "#ff6b6b"],
  };
  const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)).join(", ");
  function themeRule(id, [, mode, surface, wash, rule, grid, ink, ink2, muted, accent, onAccent, ref]) {
    const tokens = { "--surface": surface, "--wash": wash, "--rule": rule, "--grid": grid, "--ink": ink,
      "--ink-2": ink2, "--muted": muted, "--accent": accent, "--accent-rgb": rgb(accent), "--on-accent": onAccent,
      "--ref": ref, ...MODE[mode] };
    const body = Object.entries(tokens).map(([k, v]) => `${k}: ${v};`).join(" ");
    return `:root[data-theme="${id}"] { ${body} color-scheme: ${mode}; }`;
  }
  const style = document.createElement("style");
  style.id = "theme-colors";
  style.textContent = Object.entries(THEMES).map(([id, t]) => themeRule(id, t)).join("\n");
  document.head.append(style);

  const SIZE = { min: 70, max: 200, step: 5 };   // text size in percent
  const CHOICES = {
    font: { label: "Font", variable: "--body", fallback: "plex", options: SANS },
    heading: { label: "Heading font", variable: "--display", fallback: "archivo",
      options: { archivo: ["Theme’s own", '"Archivo", "Helvetica Neue", Arial, sans-serif'], ...SANS } },
    mono: { label: "Code and label font", variable: "--mono", fallback: "plex",
      options: {
        plex: ["IBM Plex Mono", '"IBM Plex Mono", ui-monospace, Menlo, monospace'],
        menlo: ["Menlo", "Menlo, Consolas, monospace"],
        monaco: ["Monaco", "Monaco, Consolas, monospace"],
        courier: ["Courier New", '"Courier New", Courier, monospace'],
        robotomono: ["Roboto Mono", '"Roboto Mono", Menlo, monospace', "Roboto+Mono:wght@400;500;600;700"],
        jetbrains: ["JetBrains Mono", '"JetBrains Mono", Menlo, monospace', "JetBrains+Mono:wght@400;500;600;700"],
        firacode: ["Fira Code", '"Fira Code", Menlo, monospace', "Fira+Code:wght@400;500;600;700"],
        sourcecode: ["Source Code Pro", '"Source Code Pro", Menlo, monospace', "Source+Code+Pro:wght@400;500;600;700"],
      } },
    size: { label: "Text size (%)", variable: "--text-scale", fallback: Number(page.firstTextSize), number: SIZE },
    theme: { label: "Theme", fallback: page.firstTheme,
      options: { system: ["Match the computer", ""], light: ["Light", "light"], dark: ["Dark", "dark"],
        ...Object.fromEntries(Object.entries(THEMES).map(([id, [name]]) => [id, [name, id]])) } },
  };
  /** A typed size as a whole step within the limits, or null when it is not a number. */
  function cleanSize(value) {
    if (typeof value === "string") value = value.trim().replace(/%$/, "");
    const n = typeof value === "number" ? value : value === "" ? NaN : Number(value);
    if (!Number.isFinite(n)) return null;
    return Math.min(SIZE.max, Math.max(SIZE.min, Math.round(n / SIZE.step) * SIZE.step));
  }
  const valid = (name, value) => name === "size" ? cleanSize(value) : Object.hasOwn(CHOICES[name].options, value) ? value : null;
  const defaults = () => Object.fromEntries(Object.entries(CHOICES).map(([name, c]) => [name, c.fallback]));
  function load() {
    const chosen = defaults();
    try {
      const saved = JSON.parse(localStorage.getItem(KEY)) || {};
      for (const name of Object.keys(CHOICES)) { const v = valid(name, saved[name]); if (v !== null) chosen[name] = v; }
    } catch (e) { /* storage unavailable or unreadable: the defaults */ }
    return chosen;
  }
  let current = load();
  const scale = () => current.size / 100;

  /* Google fonts are added on first use; fontsLoaded() settles once their stylesheets and the chosen fonts are in. */
  const added = new Map();   // Google family spec -> promise of its stylesheet
  function loadGoogle(spec) {
    if (!added.has(spec)) {
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = `https://fonts.googleapis.com/css2?family=${spec}&display=swap`;
      added.set(spec, new Promise(done => { link.onload = link.onerror = done; }));
      document.head.append(link);
    }
    return added.get(spec);
  }
  function chosenFonts() {
    return ["font", "heading", "mono"].map(name => CHOICES[name].options[current[name]]);
  }
  async function fontsLoaded() {
    const fonts = chosenFonts().filter(option => option[2]);
    await Promise.all(fonts.map(option => loadGoogle(option[2])));
    await Promise.all(fonts.flatMap(option => [400, 600].map(weight =>
      document.fonts.load(`${weight} 16px ${option[1].split(",")[0]}`).catch(() => null))));
    await document.fonts.ready;
  }
  function apply() {
    const root = document.documentElement;
    for (const [name, c] of Object.entries(CHOICES)) {
      if (!c.variable) continue;
      if (name !== "size" && current[name] === c.fallback) root.style.removeProperty(c.variable);
      else root.style.setProperty(c.variable, name === "size" ? String(scale()) : c.options[current[name]][1]);
    }
    for (const option of chosenFonts()) if (option[2]) loadGoogle(option[2]);
    const step = scale() >= 1.25 ? "large" : scale() > 1 ? "medium" : "";   // layouts that need more than font sizes
    if (step) root.setAttribute("data-text", step); else root.removeAttribute("data-text");
    const theme = CHOICES.theme.options[current.theme][1];
    if (theme) root.setAttribute("data-theme", theme); else root.removeAttribute("data-theme");
  }
  /** Keep a choice; returns the value kept (a typed size is rounded and held within its limits), or null if refused. */
  function set(name, value) {
    const v = valid(name, value);
    if (v === null) return null;
    current = { ...current, [name]: v };
    try { localStorage.setItem(KEY, JSON.stringify(current)); } catch (e) { /* ignore */ }
    apply();
    return v;
  }
  function reset() {
    current = defaults();
    try { localStorage.removeItem(KEY); } catch (e) { /* ignore */ }
    apply();
  }
  apply();
  const usesGoogleFonts = () => chosenFonts().some(option => option[2]);
  return { CHOICES, scale, set, reset, fontsLoaded, usesGoogleFonts, value: name => current[name] };
})();
