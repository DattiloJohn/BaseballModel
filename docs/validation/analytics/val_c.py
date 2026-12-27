import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from val_common import *
from src.analysis.analytics_data import PITCHING_COLUMNS, PitchQuery, load_pitches
from src.analysis.metrics.pitch_flags import add_pitch_flags
from src.analysis.metrics.hitting import group_counts
c = con()
SEASONS = list(range(2016, 2027))
frames = []
for y in SEASONS:
    p = load_pitches(PitchQuery(seasons=(y,), columns=PITCHING_COLUMNS))
    p["side"] = np.where(p["inning_topbot"] == "Top", "away", "home")
    frames.append(group_counts(add_pitch_flags(p), ["game_pk", "side"]).assign(season=y))
lib = pd.concat(frames, ignore_index=True)
lib["bb_all"] = lib["ubb"] + lib["ibb"]
lib.to_pickle("/tmp/analytics_validation/team_counts.pkl")

# ---------- Retrosheet (independent of Statcast): team batting per game ----------
# Retrosheet calls the park's club home; MLB keeps the scheduled home team when a game moves to the other
# club's park (33 games, 28 of them in 2020). A game whose Retrosheet home code is not its MLB home team's usual
# one that season has its sides swapped, so each side is the same club in both sources.
rs = c.execute("""with sides as (
                  select x.retrosheet_game_id, g.game_pk,
                         x.home_team <> mode(x.home_team) over (partition by g.season, g.home_team_id) as moved
                  from silver.game_crosswalk x join silver.games g on g.game_pk = x.mlb_gamepk where g.season >= 2016)
                  select x.game_pk, case when not x.moved then b.team_side when b.team_side = 'home' then 'away' else 'home' end as side, b.AB ab, b.H hit, b."2B" AS "double", b."3B" AS "triple", b.HR home_run,
                  b.SH sh, b.SF sf, b.HBP hbp, b.BB bb_all, b.IBB ibb, b.SO strikeout, b.CI catcher_interference
                  from bronze.retro_batting b join sides x using(retrosheet_game_id)
                  where b.level = 'team'""").df()
print("retrosheet team-game rows", len(rs), "games", rs.game_pk.nunique())
cols = ["ab", "hit", "double", "triple", "home_run", "sh", "sf", "hbp", "bb_all", "ibb", "strikeout", "catcher_interference"]
mine = lib.copy()
only, bad = compare("C1 library team-game batting == Retrosheet team batting (12 stats, every game 2016-2026)", mine, rs, ["game_pk", "side"], cols, known="C1_retrosheet")
n_games = rs.merge(mine[["game_pk", "side"]], on=["game_pk", "side"]).shape[0]
if len(bad):
    print(bad.groupby("column").size().to_string())
    print(bad.head(15).to_string())
if len(only):
    print("keys only on one side:", only["_merge"].value_counts().to_dict()); print(only.head(10)[["game_pk", "side", "_merge"]])

# ---------- MLB Stats API box score ----------
bx = c.execute("select game_pk, away_score, home_score, awayBattingAB, awayBattingH, awayBattingK, awayBattingBB, awayBatting2B, awayBatting3B, awayBattingHR, homeBattingAB, homeBattingH, homeBattingK, homeBattingBB, homeBatting2B, homeBatting3B, homeBattingHR from bronze.mlb_boxscore where game_pk in (select game_pk from silver.games where season >= 2016)").df()
rows = []
for side in ("away", "home"):
    rows.append(pd.DataFrame({"game_pk": bx.game_pk, "side": side, "ab": bx[f"{side}BattingAB"], "hit": bx[f"{side}BattingH"], "strikeout": bx[f"{side}BattingK"],
                              "bb_all": bx[f"{side}BattingBB"], "double": bx[f"{side}Batting2B"], "triple": bx[f"{side}Batting3B"], "home_run": bx[f"{side}BattingHR"]}))
bxl = pd.concat(rows, ignore_index=True)
mine_all = lib.copy()
only, bad = compare("C2 library team-game batting == MLB Stats API box score (AB,H,2B,3B,HR,BB,K; every game 2016-2026)", mine_all, bxl, ["game_pk", "side"], ["ab", "hit", "strikeout", "bb_all", "double", "triple", "home_run"], known="C2_boxscore")
if len(bad):
    print(bad.groupby("column").size().to_string()); print(bad.head(12).to_string())
if len(only):
    print(only["_merge"].value_counts().to_dict()); print(only.head(10)[["game_pk", "side", "_merge"]])
fails = [r for r in RESULTS if not r[1]]
print("FAILED", len(fails), "of", len(RESULTS))
