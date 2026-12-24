/* The “Settings” box under the title: theme, fonts and text size. The choices themselves are listed
   in 00_theme_and_fonts.js. */
// ---------------------------------------------------------------- settings section
function renderSettings() {
  const box = $("settings-fields"), reset = $("settings-reset");
  for (const [name, choice] of Object.entries(pageSettings.CHOICES)) {
    const field = document.createElement("label");
    field.className = "field";
    if (choice.number) {
      const { min, max, step } = choice.number;
      field.innerHTML = `${esc(choice.label)}<input type="number" id="set-${name}" min="${min}" max="${max}" step="${step}" inputmode="numeric"
        title="${min} to ${max}, in steps of ${step}">`;
    } else {
      const options = Object.entries(choice.options).map(([key, [text]]) => `<option value="${key}">${esc(text)}</option>`);
      field.innerHTML = `${esc(choice.label)}<select id="set-${name}">${options.join("")}</select>`;
    }
    box.insertBefore(field, reset);
    const input = field.querySelector("input, select");
    // A number box takes effect on Enter, on leaving it or on its arrows ("change"), not on every keystroke.
    input.addEventListener("change", () => {
      const kept = pageSettings.set(name, input.value);
      input.value = pageSettings.value(name);   // a size out of range or between steps shows what was kept
      if (kept !== null) redrawForSettings(name);
    });
  }
  showSettings();
  reset.addEventListener("click", () => { pageSettings.reset(); showSettings(); redrawForSettings(); });
}
function showSettings() {
  for (const name of Object.keys(pageSettings.CHOICES)) $(`set-${name}`).value = pageSettings.value(name);
}
/** CSS follows by itself; the chart, the rows grid and the editors measure text, so they are redrawn. */
async function redrawForSettings(name) {
  if (name === "theme") return;   // the theme watcher above redraws
  await pageSettings.fontsLoaded();
  render(); renderBoard();
  for (const editor of sqlEditors.values()) editor.view.requestMeasure();
}

