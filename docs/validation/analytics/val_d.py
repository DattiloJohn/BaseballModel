import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from val_common import *
from src.analysis.analytics_data import PITCHING_COLUMNS, PitchQuery, load_pitches
from src.analysis.metrics.pitch_flags import add_pitch_flags
from src.analysis.metrics.pitching import add_pitching_context
from src.analysis.metrics.hitting import group_counts
c = con()
SEASONS = list(range(2016, 2027))
team, starters = [], []
for y in SEASONS:
    p = load_pitches(PitchQuery(seasons=(y,), columns=PITCHING_COLUMNS))
    f = add_pitching_context(add_pitch_flags(p))
    f["pitch_row"] = 1
    f["side"] = np.where(f["inning_topbot"] == "Top", "home", "away")      # the side that is PITCHING
    t = group_counts(f, ["game_pk", "side"]).assign(season=y)
    t["pitches_all"] = f.groupby(["game_pk", "side"])["pitch_row"].sum().to_numpy()
    team.append(t)
    sp = f[f.role == "SP"]
    s = group_counts(sp, ["game_pk", "side", "pitcher"])
    s["pitches_all"] = sp.groupby(["game_pk", "side", "pitcher"])["pitch_row"].sum().to_numpy()
    s["strikes_thrown"] = sp.assign(k=(sp["type"].isin(["S", "X"]) & (sp["pitch"] == 1)).astype(int)).groupby(["game_pk", "side", "pitcher"])["k"].sum().to_numpy()
    starters.append(s)
T = pd.concat(team, ignore_index=True); T["bb_all"] = T.ubb + T.ibb
SPL = pd.concat(starters, ignore_index=True); SPL["bb_all"] = SPL.ubb + SPL.ibb
bx = c.execute("select * from bronze.mlb_boxscore where game_pk in (select game_pk from silver.games where season >= 2016)").df()
def outs(ip):
    w = np.floor(ip); return (w * 3 + np.round((ip - w) * 10)).astype(float)
rows = []
for side, opp in (("away", "home"), ("home", "away")):
    rows.append(pd.DataFrame({"game_pk": bx.game_pk, "side": side, "outs": outs(bx[f"{side}PitchingIP"].astype(float)), "hit": bx[f"{side}PitchingH"], "bb_all": bx[f"{side}PitchingBB"],
                              "strikeout": bx[f"{side}PitchingK"], "home_run": bx[f"{side}PitchingHR"], "runs_allowed": bx[f"{opp}_score"]}))
B = pd.concat(rows, ignore_index=True)
only, bad = compare("D1 team pitching: outs, H, BB, K, HR, runs allowed == MLB box score (every game 2016-2026, both sides)", T, B, ["game_pk", "side"], ["outs", "hit", "bb_all", "strikeout", "home_run", "runs_allowed"], known="D1_team_pitching")
if len(bad): print(bad.groupby("column").size().to_string()); print(bad.head(12).to_string())
# runs vs the independent silver.team_game score table too
tg = c.execute("select game_pk, case when is_home then 'home' else 'away' end side, runs_allowed from silver.team_game where game_pk in (select game_pk from silver.games where season >= 2016)").df()
only, bad = compare("D2 runs allowed == silver.team_game.runs_allowed", T, tg, ["game_pk", "side"], ["runs_allowed"], known="D2_runs")
# starters
sp = []
for side in ("away", "home"):
    sp.append(pd.DataFrame({"game_pk": bx.game_pk, "side": side, "pitcher": bx[f"{side}SP_ID"], "outs": outs(bx[f"{side}SP_IP"].astype(float)), "hit": bx[f"{side}SP_H"], "bb_all": bx[f"{side}SP_BB"],
                            "strikeout": bx[f"{side}SP_K"], "home_run": bx[f"{side}SP_HR"], "pitch": bx[f"{side}SP_PC"], "strikes_thrown": bx[f"{side}SP_STR"], "runs_allowed": bx[f"{side}SP_R"]}))
SPB = pd.concat(sp, ignore_index=True)
only, bad = compare("D3 starter identity: pitcher id who threw his side's first pitch == box score starter", SPL, SPB, ["game_pk", "side", "pitcher"], ["outs"], tol=1e9)
only, bad = compare("D4 starter line: outs, H, BB, K, HR == box score (starter chosen by the library, joined on id)", SPL, SPB, ["game_pk", "side", "pitcher"], ["outs", "hit", "bb_all", "strikeout", "home_run"], known="D4_starter_line")
if len(bad): print(bad.groupby("column").size().to_string()); print(bad.head(10).to_string())
only, bad = compare("D5 starter pitch count and strikes (automatic balls/strikes excluded) == box score PC / STR", SPL, SPB, ["game_pk", "side", "pitcher"], ["pitch", "strikes_thrown"], known="D5_starter_pitches")
if len(bad): print(bad.groupby("column").size().to_string()); print(bad.head(10).to_string())
j = SPL.merge(SPB, on=["game_pk", "side", "pitcher"], suffixes=("_lib", "_box"))
d = (j.runs_allowed_lib - j.runs_allowed_box)
print("D6 starter runs: library minus box score R -> distribution", d.value_counts().sort_index().to_dict(), "; library never exceeds the box score:", bool((d <= 0).all()))
T.to_pickle("/tmp/analytics_validation/team_pitch.pkl")
fails = [r for r in RESULTS if not r[1]]
print("FAILED", len(fails), "of", len(RESULTS))
SPL.to_pickle(f"{'/tmp/analytics_validation'}/spl.pkl"); SPB.to_pickle("/tmp/analytics_validation/spb.pkl"); B.to_pickle("/tmp/analytics_validation/boxteam.pkl")
