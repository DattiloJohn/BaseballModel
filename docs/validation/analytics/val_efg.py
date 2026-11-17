import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from val_common import *
from src.analysis.analytics_data import PITCHING_COLUMNS, PitchQuery, load_pitches
from src.analysis.metrics.pitch_flags import add_pitch_flags
from src.analysis.metrics.hitting import group_counts, hitting_rates
from src.analysis.metrics.pitch_shape import add_pitch_shape
from src.analysis.metrics.rolling import rolling_rate
from src.analysis.stat_stability import WOBA_WEIGHTS
from src.players.player_features import LEAGUE_SEASON_CONSTANTS
c = con()
SEASONS = [2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025]

# ---------------- E. constants tied to raw data -----------------------------------------
lg = []
for y in SEASONS:
    p = load_pitches(PitchQuery(seasons=(y,), columns=PITCHING_COLUMNS))
    r = hitting_rates(group_counts(add_pitch_flags(p), ["game_year"])).iloc[0]
    cnt = group_counts(add_pitch_flags(p), ["game_year"]).iloc[0]
    lg.append(dict(season=y, woba=r.woba, obp=r.obp, hr=cnt.home_run, hr_fb=cnt.home_run / (cnt.fb + cnt.pu) if (cnt.fb + cnt.pu) else np.nan))
lg = pd.DataFrame(lg)
lg["gap"] = lg.woba - lg.obp
record("E1 league wOBA (season weights) within 0.006 of league OBP every season, the scale the weights are built to", lg.gap.abs().max() < 0.006, f"max |wOBA - OBP| = {lg.gap.abs().max():.4f}; per season {lg.set_index('season').gap.round(4).to_dict()}")
w_ok = all(w.walk < w.single < w.double < w.triple and w.double < w.home_run and w.hit_by_pitch > w.walk * 0.95 for y, w in WOBA_WEIGHTS.items())
record("E2 wOBA weights are ordered walk < single < double < triple, double < HR in every season", w_ok)
# FIP constant from Retrosheet (ER) and Retrosheet counts (HR, BB-IBB, HBP, K) and putouts (outs)
ret = c.execute("""
 with b as (select substr(retrosheet_game_id, 4, 4)::int season, sum(HR) hr, sum(BB) ubb, sum(HBP) hbp, sum(SO) so from bronze.retro_batting where level='team' group by 1),
      p as (select substr(retrosheet_game_id, 4, 4)::int season, sum(team_ER) er from bronze.retro_pitching where level='team' group by 1),
      f as (select substr(retrosheet_game_id, 4, 4)::int season, sum(PO) outs from bronze.retro_fielding where level='team' group by 1)
 select season, hr, ubb, hbp, so, er, outs from b join p using(season) join f using(season) where season between 2016 and 2025 order by 1""").df()
ret["ip"] = ret.outs / 3
ret["cfip"] = ret.er * 9 / ret.ip - (13 * ret.hr + 3 * (ret.ubb + ret.hbp) - 2 * ret.so) / ret.ip
ret["project"] = ret.season.map(lambda y: LEAGUE_SEASON_CONSTANTS[y].fip_constant if y in LEAGUE_SEASON_CONSTANTS else np.nan)
ret = ret[ret.season != 2020]
ret["diff"] = ret.cfip - ret.project
record("E3 project FIP constants == constants re-derived from Retrosheet league totals (ER, HR, all BB, HBP, K, putouts) 2016-2025 within 0.012", ret["diff"].abs().max() < 0.012, f"max |diff| {ret['diff'].abs().max():.3f}; per season {ret.set_index('season')['diff'].round(3).to_dict()}")
from src.analysis.metrics.pitching import pitching_rates, league_hr_per_fly_ball
T = pd.read_pickle("/tmp/analytics_validation/team_pitch.pkl").rename(columns={"season": "game_year"})
league = T.groupby("game_year")[[c_ for c_ in T.columns if c_ not in ("game_pk", "side", "game_year")]].sum().reset_index()
rates = pitching_rates(league, league_hr_fb=league_hr_per_fly_ball(league))
rates = rates[rates.game_year <= 2025].set_index("game_year")
era = (ret.set_index("season").er * 9 / ret.set_index("season").ip)
d5 = (rates.fip - era).dropna()
record("E4 league FIP of the library (all walks, project constants, outs from pitch data) == Retrosheet league ERA each season 2016-2025 within 0.03", d5.abs().max() < 0.03, f"diffs {d5.round(3).to_dict()}")
d6 = (rates.xfip - rates.fip)
record("E5 league xFIP == league FIP when the league HR/FB is computed from the same ball-type labels (within 0.01)", d6.abs().max() < 0.01, f"diffs {d6.round(4).to_dict()}; HR/FB {pd.Series(league_hr_per_fly_ball(league)).round(3).to_dict()}")

# ---------------- F. trajectory physics from scratch (numeric roots, not the closed form) --------
p = load_pitches(PitchQuery(seasons=(2024,), columns=PITCHING_COLUMNS))
q = p.dropna(subset=["vx0", "vy0", "vz0", "ax", "ay", "az", "release_pos_x", "release_pos_y", "release_pos_z", "plate_x", "plate_z"]).sample(4000, random_state=3).reset_index(drop=True)
sh = add_pitch_shape(q)
vaa_ref, plate_err_x, plate_err_z = [], [], []
for r in q.itertuples():
    # y(t) = 50 + vy0 t + ay t^2 / 2   (Statcast: the fit's reference plane is y = 50 ft)
    def roots(y_target):
        rt = np.roots([r.ay / 2, r.vy0, 50 - y_target]); rt = rt[np.isreal(rt)].real; return rt
    t_plate = min(t for t in roots(1.417) if t > 0)   # the repo's plate-front constant; 17 in = 1.41667 ft differs by 3e-4 ft (~2e-4 degrees)
    t_rel = max(t for t in roots(r.release_pos_y) if t < 5 and t > -1)    # release is at y > 50: the earliest root
    x0 = r.release_pos_x - r.vx0 * t_rel - r.ax * t_rel**2 / 2
    z0 = r.release_pos_z - r.vz0 * t_rel - r.az * t_rel**2 / 2
    vy = r.vy0 + r.ay * t_plate; vz = r.vz0 + r.az * t_plate
    vaa_ref.append(np.degrees(np.arctan(vz / -vy)))
    plate_err_x.append(x0 + r.vx0 * t_plate + r.ax * t_plate**2 / 2 - r.plate_x)
    plate_err_z.append(z0 + r.vz0 * t_plate + r.az * t_plate**2 / 2 - r.plate_z)
d = np.abs(np.array(vaa_ref) - sh.vaa_deg.to_numpy())
record("F1 vertical approach angle == angle from numerically solved flight time (4,000 pitches)", d.max() < 1e-9, f"max |diff| {d.max():.2e} degrees")
record("F2 the trajectory model reproduces the stored plate location (x and z) to a median 0.01 ft, so the physics and constants are right", np.median(np.abs(plate_err_x)) < 0.01 and np.median(np.abs(plate_err_z)) < 0.01, f"median |err| x {np.median(np.abs(plate_err_x)):.4f} ft, z {np.median(np.abs(plate_err_z)):.4f} ft")
record("F3 movement in inches: ivb = 12 x pfx_z; arm-side = 12 x api_break_x_arm exactly", np.allclose(sh.ivb_in, q.pfx_z * 12) and np.allclose(sh.arm_side_break_in, q.api_break_x_arm * 12))

# ---------------- G. rolling vs brute force and vs raw SQL; no look-ahead -------------------
def brute(values, window, lag):
    out = []
    for i in range(len(values)):
        end = i if lag else i + 1
        w = values[max(0, end - window):end]
        out.append(np.mean(w) if len(w) == window else np.nan)
    return np.array(out)
b = load_pitches(PitchQuery(seasons=(2024,), batters=(592450, 665742, 660271), columns=PITCHING_COLUMNS))
f = add_pitch_flags(b)
ok_all, ok_lag, ok_raw = True, True, True
for batter, g in f.groupby("batter"):
    pa = g[g.woba_pa == 1]
    vals = pa.xwoba_value.to_numpy()
    for window in (20, 50, 100):
        lib = rolling_rate(g, "xwoba_value", "woba_pa", window, by=["batter"]).loc[pa.index].to_numpy()
        ok_all &= np.allclose(lib, brute(vals, window, False), equal_nan=True)
        libl = rolling_rate(g, "xwoba_value", "woba_pa", window, by=["batter"], lag_one=True).loc[pa.index].to_numpy()
        ok_lag &= np.allclose(libl, brute(vals, window, True), equal_nan=True)
    # raw SQL: xwOBA of the last 100 PAs, computed from the bronze table with window functions
    raw = c.execute("""
        with pa as (select game_pk, at_bat_number, case when type='X' and description='hit_into_play' and estimated_woba_using_speedangle is not null then estimated_woba_using_speedangle
                      else case events when 'walk' then ? when 'hit_by_pitch' then ? when 'single' then ? when 'double' then ? when 'triple' then ? when 'home_run' then ? else 0 end end v,
                    (select g.game_date from silver.games g where g.game_pk = p.game_pk) gs
                    from bronze.statcast_pitches p where batter=? and game_year=2024 and game_pk in (select game_pk from silver.games)
                      and events is not null and events not in ('truncated_pa','game_advisory','intent_walk','sac_bunt','sac_bunt_double_play','catcher_interf')),
        o as (select v, row_number() over (order by gs, game_pk, at_bat_number) rn from pa)
        select avg(v) from o where rn > (select max(rn) from o) - 100""", [WOBA_WEIGHTS[2024].walk, WOBA_WEIGHTS[2024].hit_by_pitch, WOBA_WEIGHTS[2024].single, WOBA_WEIGHTS[2024].double, WOBA_WEIGHTS[2024].triple, WOBA_WEIGHTS[2024].home_run, int(batter)]).fetchone()[0]
    mine = rolling_rate(g, "xwoba_value", "woba_pa", 100, by=["batter"]).loc[pa.index].iloc[-1]
    ok_raw &= abs(raw - mine) < 1e-12
record("G1 rolling xwOBA (20/50/100 PA, 3 hitters) == brute-force loop, current event included", ok_all)
record("G2 lagged rolling xwOBA == brute-force loop ending at the previous PA", ok_lag)
record("G3 last-100-PA xwOBA == independent window query on the raw bronze table", ok_raw)
# look-ahead: scramble everything after the 200th PA of a hitter: lagged values up to and including PA 200 must not move
g = f[f.batter == 592450].copy(); pa = g[g.woba_pa == 1]; cut = pa.index[200]
base = rolling_rate(g, "xwoba_value", "woba_pa", 50, by=["batter"], lag_one=True)
h = g.copy(); rng = np.random.default_rng(0); after = h.index > cut
h.loc[after, "xwoba_value"] = rng.permutation(h.loc[after, "xwoba_value"].to_numpy()) * 7
scr = rolling_rate(h, "xwoba_value", "woba_pa", 50, by=["batter"], lag_one=True)
before = base.index[base.index <= cut]
record("G4 look-ahead: scrambling all later PAs leaves every lagged value up to the cut unchanged", np.allclose(base.loc[before], scr.loc[before], equal_nan=True) and not np.allclose(base.loc[base.index > cut], scr.loc[scr.index > cut], equal_nan=True))
fails = [r for r in RESULTS if not r[1]]
print("FAILED", len(fails), "of", len(RESULTS))
