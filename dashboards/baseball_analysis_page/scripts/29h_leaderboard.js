/* The Leaderboard tab: where the shared leaderboard (sports-core's 28b_leaderboard.js) finds this project's cards. */
const sqlText = text => `'${String(text).replaceAll("'", "''")}'`;

/** SQL with one row per value of the card table: a season's, or every season's. */
function cardCells({ table, season, stats }) {
  const where = ["value IS NOT NULL", season && `season = ${season}`, stats && `stat IN (${stats.map(sqlText).join(", ")})`];
  return `SELECT CAST(season AS INTEGER) AS season, CAST(player_id AS INTEGER) AS id, player_name AS name, CAST(pa AS INTEGER) AS pa, stat, direction,
    value, display, CAST(percentile AS INTEGER) AS percentile, qualified, false AS aside FROM ${table} WHERE ${where.filter(Boolean).join(" AND ")}`;
}

const startLeaderboard = () => leaderboard({
  kinds: Object.keys(ROLES).filter(name => TABLES.has(ROLES[name].table)).map(name => [name, ROLES[name].label]),
  stats: role => cached(`lb-stats|${role}`, () => snapshotRows(`SELECT stat, stat AS label, any_value(section) AS section, any_value(direction) AS direction
    FROM ${ROLES[role].table} GROUP BY stat ORDER BY min(stat_order)`)),
  seasons: role => cached(`lb-seasons|${role}`, async () => (await snapshotRows(
    `SELECT DISTINCT CAST(season AS INTEGER) AS season FROM ${ROLES[role].table} ORDER BY season DESC`)).map(r => r.season)),
  cells: ({ kind, ...choice }) => cardCells({ table: ROLES[kind].table, ...choice }),
  facts: role => [[ROLES[role].short, true, row => row.pa.toLocaleString()]],
  link: (row, role) => `<a href="#player=${row.id}&role=${role}&season=${row.season}">${esc(row.name)}</a>`,
  write: row => row.display,
  noun: (role, many) => ROLES[role].noun + (many ? "s" : ""),
  everyone: () => false,
});
