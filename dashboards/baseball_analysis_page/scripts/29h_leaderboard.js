/* The Leaderboard tab: every player of a season ranked by a statistic of the card. */
// ================================================================ the leaderboard: every statistic on the cards, ranked
const leaders = { role: "hitters", season: null, stat: "", qualified: false, limit: 0, token: 0 };   // season 0 = all seasons, limit 0 = every row
const OVERVIEW_ALL_SEASONS_ROWS = 100;   // every season of every statistic at once is too much for one page

/** Every row of each statistic (or of one), or its first `limit`, best first: a lower-is-better statistic starts at its smallest value. */
function leaderSql({ table, season, stat, qualified, limit }) {
  const where = [season ? `season = ${season}` : null, stat ? `stat = '${stat.replaceAll("'", "''")}'` : null,
    qualified ? "qualified" : null, "value IS NOT NULL"].filter(Boolean).join(" AND ");
  const same = "round(value, 9)";   // equal rates share a place whatever their last bits
  const order = `CASE WHEN direction = 'lower' THEN ${same} ELSE -${same} END`;
  return `SELECT * FROM (
      SELECT stat, CAST(season AS INTEGER) AS season, CAST(player_id AS INTEGER) AS id, player_name AS name, CAST(pa AS INTEGER) AS pa,
             ${same} AS value, display, CAST(percentile AS INTEGER) AS percentile, qualified,
             CAST(rank() OVER (PARTITION BY stat ORDER BY ${order}) AS INTEGER) AS place,
             row_number() OVER (PARTITION BY stat ORDER BY ${order}, season DESC, player_name, player_id) AS line,
             CAST(count(*) OVER (PARTITION BY stat, ${same}) AS INTEGER) AS level
      FROM ${table} WHERE ${where}) ranked
    ${limit ? `WHERE line <= ${limit}` : ""} ORDER BY stat, line`;
}

// the cards' statistics in card order, and the seasons they cover
const leaderStats = role => cached(`lb-stats|${role}`, () => snapshotRows(
  `SELECT stat, any_value(section) AS section, any_value(direction) AS direction FROM ${ROLES[role].table} GROUP BY stat ORDER BY min(stat_order)`));
const leaderSeasons = role => cached(`lb-seasons|${role}`, async () => (await snapshotRows(
  `SELECT DISTINCT CAST(season AS INTEGER) AS season FROM ${ROLES[role].table} ORDER BY season DESC`)).map(r => r.season));

function startLeaderboard() {
  const roles = Object.keys(ROLES).filter(name => TABLES.has(ROLES[name].table));
  $("lb-role").innerHTML = roles.map(name => `<option value="${name}">${ROLES[name].label}</option>`).join("");
  leaders.role = roles[0];
  $("lb-controls").addEventListener("change", e => {
    Object.assign(leaders, { role: $("lb-role").value, stat: $("lb-stat").value, season: Number($("lb-season").value),
      limit: Number($("lb-limit").value), qualified: $("lb-qualified").checked });
    if (e.target.id === "lb-role") leaders.stat = "";
    showBoard();
  });
  $("lb-body").addEventListener("click", e => {
    const button = e.target.closest("button[data-stat]");
    if (button) { leaders.stat = button.dataset.stat; showBoard(); }
  });
  showBoard();
}

async function showBoard() {
  const turn = ++leaders.token;
  const stale = () => turn !== leaders.token;
  $("lb-status").textContent = "Loading…";
  try {
    const [stats, seasons] = await Promise.all([leaderStats(leaders.role), leaderSeasons(leaders.role)]);
    if (stale()) return;
    const one = stats.find(s => s.stat === leaders.stat);
    leaders.stat = one?.stat ?? "";                      // another card may not have the statistic
    if (leaders.season === null || (leaders.season && !seasons.includes(leaders.season))) leaders.season = seasons[0];
    $("lb-role").value = leaders.role;
    $("lb-stat").innerHTML = `<option value="">All statistics</option>` + [...Map.groupBy(stats, s => s.section)].map(([title, part]) =>
      `<optgroup label="${esc(title)}">${part.map(s => `<option value="${esc(s.stat)}">${esc(s.stat)}</option>`).join("")}</optgroup>`).join("");
    $("lb-stat").value = leaders.stat;
    $("lb-season").innerHTML = `<option value="0">All seasons</option>` + seasons.map(s => `<option value="${s}">${s}</option>`).join("");
    $("lb-season").value = leaders.season;
    const cap = one || leaders.season ? 0 : OVERVIEW_ALL_SEASONS_ROWS;
    const capped = cap > 0 && (!leaders.limit || leaders.limit > cap);
    const rows = await snapshotRows(leaderSql({ ...leaders, table: ROLES[leaders.role].table, limit: capped ? cap : leaders.limit }));
    if (stale()) return;
    $("lb-body").innerHTML = one ? leaderTable(one, rows) : leaderOverview(stats, Map.groupBy(rows, r => r.stat));
    const pool = leaders.qualified ? "Qualified players only" : "All players, qualified or not";
    const marked = leaders.qualified ? "" : " · † below the qualifying minimum";
    const cut = capped ? ` · first ${cap} of each here: choose a statistic for all of them` : "";
    $("lb-status").textContent = `${pool} · percentiles rank within each season${marked}${cut}`;
  } catch (error) {
    if (!stale()) { $("lb-body").innerHTML = ""; $("lb-status").textContent = `The leaderboard could not be read: ${error.message}`; }
  }
}

const leaderName = row => `<a href="#player=${row.id}&role=${leaders.role}&season=${row.season}">${esc(row.name)}</a>` +
  (row.qualified ? "" : ` <small title="Below the qualifying minimum">†</small>`);
const nobody = stat => `<p class="status">No ${leaders.season || ""} ${ROLES[leaders.role].noun} has a value for ${esc(stat.stat)}.</p>`;

// a list cut by the row limit says how many more share its last value
function tiedNote(rows) {
  const last = rows.at(-1);
  const more = last ? last.level - rows.filter(r => r.value === last.value).length : 0;
  return more > 0 ? `<p class="status">${more.toLocaleString()} more tied at ${esc(last.display)}.</p>` : "";
}

/** One statistic in full. */
function leaderTable(stat, rows) {
  if (!rows.length) return nobody(stat);
  const kind = ROLES[leaders.role], all = !leaders.season;
  const order = stat.direction === "lower" ? "lowest first (lower is better)" : "highest first";
  const head = [["#", true], ["Player"], ...(all ? [["Season", true]] : []), [kind.short, true], [esc(stat.stat), true], ["Percentile"]];
  const cells = rows.map(r => [r.place, leaderName(r), ...(all ? [r.season] : []), r.pa.toLocaleString(), esc(r.display),
    r.percentile === null ? "—" : `<div class="pc-track lb-track">${percentileTrack(r.percentile, stat.direction === "neutral", r.qualified)}</div>`]);
  const count = `${rows.length.toLocaleString()} ${kind.noun}${all ? " season" : ""}${rows.length === 1 ? "" : "s"}`;
  return `<p class="status">${esc(stat.stat)}, ${order} · ${count}.</p>${dataTable(head, cells)}${tiedNote(rows)}`;
}

/** Every statistic of the card with its first rows, grouped as on the card. */
function leaderOverview(stats, byStat) {
  const block = stat => {
    const rows = byStat.get(stat.stat) ?? [];
    const table = rows.length ? dataTable([["#", true], ["Player"], ["Value", true]], rows.map(r =>
      [r.place, `${leaderName(r)}${leaders.season ? "" : ` <small>${r.season}</small>`}`, esc(r.display)]))
      + tiedNote(rows) : nobody(stat);
    return `<section class="lb-block"><h4><button type="button" class="link" data-stat="${esc(stat.stat)}">${esc(stat.stat)}</button>` +
      `${stat.direction === "lower" ? " <small>lowest first</small>" : ""}</h4>${table}</section>`;
  };
  return [...Map.groupBy(stats, s => s.section)].map(([title, part]) =>
    `<div class="pc-section">${esc(title)}</div><div class="lb-grid">${part.map(block).join("")}</div>`).join("");
}
