/* What the shared “Stat stability” page needs to know about baseball. The page is in sports-core
   (dashboard_page/page/stability); the numbers come from build_stat_stability_dashboard.py. */
const SPORT = {
  name: "MLB",
  entities: [{ id: "batter", label: "Batters" }, { id: "pitcher", label: "Pitchers" }],
  units: {
    pa: "Plate appearances", ab: "At-bats", bip: "Batted balls", pitch: "Pitches", swing: "Swings", taken: "Taken pitches",
    in_zone: "In-zone pitches", out_zone: "Out-of-zone pitches", first_pitch: "First pitches", game: "Games",
  },
  games: { pitcher: "appearances" },   // what one of a pitcher's games is called
  // the two stats shown first, by kind of player and what the sample is counted in
  defaults: {
    batter: { pa: ["k_pct", "woba"], bip: ["launch_speed", "babip"], swing: ["bat_speed", "whiff_pct"], pitch: ["swing_pct", "swstr_pct"] },
    pitcher: { pa: ["k_pct", "woba"], bip: ["gb_pct", "babip"], pitch: ["release_speed", "csw_pct"], swing: ["whiff_pct", "bat_speed"] },
  },
  allowed: { pitcher: ["woba", "xwoba", "wobacon", "xwobacon", "obp", "avg", "slg", "iso", "babip"] },   // a pitcher's are results allowed
  reading: ["A full season is counted in each stat's own unit (300 plate appearances, 1,500 pitches, 200 batted balls, 20 starts and so on), both for the stat that predicts and for the one predicted. For results a pitcher allows, lower is better, so a stronger minus can mean a better guide."],
};
