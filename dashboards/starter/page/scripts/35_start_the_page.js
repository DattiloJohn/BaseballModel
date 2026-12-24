/* Runs last: starts every part of the page, now that all of them have been read. */
// ---------------------------------------------------------------- start
renderSettings();
if (pageSettings.usesGoogleFonts()) redrawForSettings();   // a saved web font may arrive after the first drawing
startAsk();
renderControls();
render();
startBoard();
startStructure();
startLibrary();
startCompare();
tabs.register("data", () => ({}));
startEditors();
tabs.start();   // last: a tab the address names opens now, and needs everything above
