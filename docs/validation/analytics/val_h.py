"""Mutation self-test: the tie-out checkers must catch deliberately planted errors in the library."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import os
from unittest import mock
from val_common import *
import src.analysis.metrics.pitch_flags as pf
import src.analysis.metrics.pitching as pg
from src.analysis.analytics_data import PITCHING_COLUMNS, PitchQuery, load_pitches
from src.analysis.metrics.hitting import group_counts
c = con()
Y = 2024
raw_sql = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val_a_b.py")).read().split('raw_sql = f"""')[1].split('"""')[0]
SW = "('bunt_foul_tip','foul','foul_bunt','foul_pitchout','foul_tip','hit_into_play','hit_into_play_no_out','hit_into_play_score','missed_bunt','swinging_pitchout','swinging_strike','swinging_strike_blocked')"
WH = "('bunt_foul_tip','foul_tip','missed_bunt','swinging_pitchout','swinging_strike','swinging_strike_blocked')"
P = "description NOT IN ('automatic_ball','automatic_strike')"
PA = "(events IS NOT NULL AND events NOT IN ('truncated_pa','game_advisory'))"
NOTAB = "('walk','intent_walk','hit_by_pitch','sac_fly','sac_bunt','sac_fly_double_play','sac_bunt_double_play','catcher_interf')"
BIP = "(description = 'hit_into_play' AND type = 'X')"
RAW = c.execute(eval('f"""' + raw_sql + '"""'), [Y]).df()
COLS = [x for x in RAW.columns if x not in ("batter", "game_year")]
PITCHES = load_pitches(PitchQuery(seasons=(Y,), columns=PITCHING_COLUMNS))
def b_mismatches(mutate_output=None):
    try:
        return _b(mutate_output)
    except Exception:
        return 10**6
def _b(mutate_output=None):
    lib = group_counts(pf.add_pitch_flags(PITCHES), ["batter", "game_year"])
    if mutate_output: lib = mutate_output(lib)
    j = lib[["batter"] + COLS].merge(RAW[["batter"] + COLS], on="batter", suffixes=("_l", "_r"))
    return int(sum(((j[x + "_l"].astype(float) - j[x + "_r"].astype(float)).abs() > 1e-9).sum() for x in COLS))
bx = c.execute("select game_pk, awayPitchingIP, homePitchingIP, away_score, home_score from bronze.mlb_boxscore").df()
def outs(ip): w = np.floor(ip); return w * 3 + np.round((ip - w) * 10)
BOX = pd.concat([pd.DataFrame({"game_pk": bx.game_pk, "side": s, "outs": outs(bx[f"{s}PitchingIP"].astype(float)), "runs": bx[f"{o}_score"]}) for s, o in (("away", "home"), ("home", "away"))])
def d_mismatches():
    f = pg.add_pitching_context(pf.add_pitch_flags(PITCHES))
    f["side"] = np.where(f["inning_topbot"] == "Top", "home", "away")
    t = f.groupby(["game_pk", "side"])[["outs", "runs_allowed"]].sum().reset_index().merge(BOX, on=["game_pk", "side"])
    return int(((t.outs != t.outs_y if "outs_y" in t else t.outs_x != t.outs) | (t.runs_allowed != t.runs)).sum()) if False else int(((t["outs_x"] != t["outs_y"]) | (t["runs_allowed"] != t["runs"])).sum())
base_b, base_d = b_mismatches(), d_mismatches()
record("H0 controls: unmutated library has 0 mismatched cells vs raw SQL (2024) and the known small baseline vs box scores", base_b == 0, f"B {base_b}; D baseline {base_d} team-games")
def corrupt_one_hr(lib):
    lib = lib.copy(); lib.loc[lib.index[0], "home_run"] += 1; return lib
def caught(name, n, expect_at_least=1, expect_exact=None):
    ok = (n == expect_exact) if expect_exact is not None else n >= expect_at_least
    record(name, ok, f"mismatched cells {n}" if n >= 0 else "the library refused to run (a required column vanished)")
caught("H1 planted error: one batter's HR count +1 -> exactly 1 cell reported", b_mismatches(corrupt_one_hr), expect_exact=1)
with mock.patch.object(pf, "HARD_HIT_MPH", 94.0): caught("H2 mutant: hard-hit threshold 94 mph instead of 95", b_mismatches())
with mock.patch.object(pf, "BARREL_CODE", 5): caught("H3 mutant: barrel code 5 instead of 6", b_mismatches())
with mock.patch.object(pf, "SACRIFICE_FLIES", frozenset({"sac_fly"})): caught("H4 mutant: sac_fly_double_play not a sacrifice fly", b_mismatches())
with mock.patch.object(pf, "AUTOMATIC", frozenset({"automatic_strike"})): caught("H5 mutant: automatic balls counted as pitches", b_mismatches())
with mock.patch.object(pf, "SWEET_SPOT_HIGH", 33): caught("H6 mutant: sweet spot upper edge 33 instead of 32", b_mismatches())
with mock.patch.object(pf, "HIT_EVENTS", ("single", "double", "home_run")): caught("H7 mutant: triples not hits", b_mismatches())
with mock.patch.object(pf, "STRIKEOUTS", frozenset({"strikeout"})): caught("H8 mutant: strikeout double plays not strikeouts", b_mismatches())
mut = dict(pg.OUTS_BY_EVENT); mut["grounded_into_double_play"] = 1
with mock.patch.object(pg, "OUTS_BY_EVENT", mut): n = d_mismatches(); record("H9 equivalent mutant (expected to survive): a double play worth one out in OUTS_BY_EVENT. That table only prices a game's unfinished final play, and no 2024 game ended there on a double play", n == base_d, f"{n} team-games vs baseline {base_d}")
with mock.patch.object(pg, "_runs_after_each_pitch", lambda frame: pd.Series(0, index=frame.index, dtype="int64")): n = d_mismatches(); record("H10 mutant: no runs counted -> runs disagree for nearly every team-game", n > 4000, f"{n} team-games")
with mock.patch.object(pg, "REGULATION_INNINGS", 99): n = d_mismatches(); record("H11 mutant: every game treated as ended early (event outs in the last half) -> outs disagree above baseline", n > base_d, f"{n} vs baseline {base_d}")
fails = [r for r in RESULTS if not r[1]]
print("FAILED", len(fails), "of", len(RESULTS))
