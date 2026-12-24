/* Adds this dashboard's own tabs to the bar at the top. */
if (Object.values(ROLES).some(r => TABLES.has(r.table))) {
  tabs.register("card", () => { startCard(); return {}; }, {
    owns: params => params.has("player"),
    address: () => $("pc-season").value && cardAddress(),   // it has no season until its players have loaded
  });
  tabs.register("leaderboard", () => { startLeaderboard(); return {}; });
} else for (const id of ["tab-card", "tab-leaderboard", "leaderboard-panel"]) $(id).remove();
if (DATA.health) tabs.register("health", buildHealth);
else { $("tab-health").remove(); $("health-panel").remove(); }
startCardShare();
tabs.register("explorer", () => { startGames(); return {}; });   // its files would hold up the other tabs' queries
