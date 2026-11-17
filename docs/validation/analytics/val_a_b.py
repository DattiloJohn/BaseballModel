import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from val_common import *
from src.analysis.analytics_data import PITCHING_COLUMNS, PitchQuery, load_pitches
from src.analysis.metrics.pitch_flags import add_pitch_flags
from src.analysis.metrics.hitting import group_counts
c = con()
SEASONS = [2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026]

# ---- A. raw -> silver -> loader --------------------------------------------------
a = c.execute("""select count(*) from (select * from bronze.statcast_pitches b semi join silver.games g using(game_pk)
                 except select * exclude(_ingested_at) replace(_game_date as _game_date) from silver.pitches)""").fetchone() if False else None
cols = [r[0] for r in c.execute("select column_name from information_schema.columns where table_schema='silver' and table_name='pitches' and column_name not in ('_ingested_at')").fetchall()]
cl = ", ".join(cols)
n1 = c.execute(f"select count(*) from (select {cl} from bronze.statcast_pitches where game_pk in (select game_pk from silver.games) except select {cl} from silver.pitches)").fetchone()[0]
n2 = c.execute(f"select count(*) from (select {cl} from silver.pitches except select {cl} from bronze.statcast_pitches where game_pk in (select game_pk from silver.games))").fetchone()[0]
record("A1 silver.pitches == bronze.statcast_pitches restricted to regular-season spine games (all columns, both directions)", n1 == 0 and n2 == 0, f"bronze-only {n1}, silver-only {n2}")
tot = 0
for y in SEASONS:
    p = load_pitches(PitchQuery(seasons=(y,), columns=PITCHING_COLUMNS))
    raw = c.execute("select count(*) from bronze.statcast_pitches where game_year=? and game_pk in (select game_pk from silver.games)", [y]).fetchone()[0]
    ok = len(p) == raw
    order_ok = (p[["game_start", "game_pk", "at_bat_number", "pitch_number"]].apply(tuple, axis=1).is_monotonic_increasing) if False else None
    key = p[["game_start", "game_pk", "at_bat_number", "pitch_number"]].reset_index(drop=True)
    sorted_ok = key.equals(key.sort_values(list(key.columns), kind="stable").reset_index(drop=True))
    dup = int(p.duplicated(["game_pk", "at_bat_number", "pitch_number"]).sum())
    record(f"A2 loader {y}: rows == raw rows in spine games, ordered by first pitch/game/at-bat/pitch, no duplicate keys", ok and sorted_ok and dup == 0, f"{len(p):,} rows; sorted {sorted_ok}; dups {dup}")
    tot += len(p)
    # plate location: stored for <2026, moved to the front for 2026
    stored = c.execute("select plate_x, plate_z from bronze.statcast_pitches b join silver.games g using(game_pk) where b.game_year=? order by g.game_date, b.game_pk, b.at_bat_number, b.pitch_number", [y]).df()
    if y < 2026:
        same = np.array_equal(p["plate_x"].fillna(-99).to_numpy(), stored["plate_x"].fillna(-99).to_numpy()) and np.array_equal(p["plate_z"].fillna(-99).to_numpy(), stored["plate_z"].fillna(-99).to_numpy())
        record(f"A3 plate_x/plate_z {y} equal the raw stored values", same)
    else:
        d = (p["plate_z"] - stored["plate_z"]).dropna()
        record("A3 2026 plate_z moved to plate front: mean shift +0.96 in as in README", abs(d.mean() * 12 - 0.96) < 0.1, f"mean shift {d.mean()*12:.2f} in; plate_x max |shift| {(p['plate_x']-stored['plate_x']).abs().max():.3f} ft")
record("A4 loader returned every pitch", tot == c.execute("select count(*) from silver.pitches").fetchone()[0], f"{tot:,}")

# ---- B. independent SQL recomputation of every count vs library -----------------------
SW = "('bunt_foul_tip','foul','foul_bunt','foul_pitchout','foul_tip','hit_into_play','hit_into_play_no_out','hit_into_play_score','missed_bunt','swinging_pitchout','swinging_strike','swinging_strike_blocked')"
WH = "('bunt_foul_tip','foul_tip','missed_bunt','swinging_pitchout','swinging_strike','swinging_strike_blocked')"
P = "description NOT IN ('automatic_ball','automatic_strike')"
PA = "(events IS NOT NULL AND events NOT IN ('truncated_pa','game_advisory'))"
NOTAB = "('walk','intent_walk','hit_by_pitch','sac_fly','sac_bunt','sac_fly_double_play','sac_bunt_double_play','catcher_interf')"
BIP = "(description = 'hit_into_play' AND type = 'X')"
raw_sql = f"""
SELECT batter, game_year,
 count(*) FILTER (WHERE {P}) AS pitch,
 count(*) FILTER (WHERE {P} AND description IN {SW}) AS swing,
 count(*) FILTER (WHERE {P} AND description IN {WH}) AS whiff,
 count(*) FILTER (WHERE {P} AND description IN {SW} AND description NOT IN {WH}) AS contact,
 count(*) FILTER (WHERE {P} AND description = 'called_strike') AS called_strike,
 count(*) FILTER (WHERE {P} AND description IN ('called_strike','ball','blocked_ball')) AS taken,
 count(*) FILTER (WHERE {P} AND (description = 'called_strike' OR description IN {WH})) AS csw,
 count(*) FILTER (WHERE {P} AND zone BETWEEN 1 AND 9) AS in_zone,
 count(*) FILTER (WHERE {P} AND zone BETWEEN 11 AND 14) AS out_zone,
 count(*) FILTER (WHERE {P} AND zone BETWEEN 1 AND 9 AND description IN {SW}) AS zone_swing,
 count(*) FILTER (WHERE {P} AND zone BETWEEN 11 AND 14 AND description IN {SW}) AS chase,
 count(*) FILTER (WHERE {P} AND zone BETWEEN 1 AND 9 AND description IN {SW} AND description NOT IN {WH}) AS zone_contact,
 count(*) FILTER (WHERE {P} AND zone BETWEEN 11 AND 14 AND description IN {SW} AND description NOT IN {WH}) AS out_zone_contact,
 count(*) FILTER (WHERE {P} AND balls = 0 AND strikes = 0) AS first_pitch,
 count(*) FILTER (WHERE {P} AND balls = 0 AND strikes = 0 AND description IN {SW}) AS first_pitch_swing,
 count(*) FILTER (WHERE {P} AND balls = 0 AND strikes = 0 AND type IN ('S','X')) AS first_pitch_strike,
 count(*) FILTER (WHERE {P} AND strikes = 2) AS two_strike_pitch,
 count(*) FILTER (WHERE {P} AND strikes = 2 AND description IN {WH}) AS two_strike_whiff,
 count(*) FILTER (WHERE {PA}) AS pa,
 count(*) FILTER (WHERE {PA} AND events NOT IN {NOTAB}) AS ab,
 count(*) FILTER (WHERE events IN ('single','double','triple','home_run')) AS hit,
 count(*) FILTER (WHERE events = 'single') AS single,
 count(*) FILTER (WHERE events = 'double') AS double,
 count(*) FILTER (WHERE events = 'triple') AS triple,
 count(*) FILTER (WHERE events = 'home_run') AS home_run,
 count(*) FILTER (WHERE events = 'walk') AS ubb,
 count(*) FILTER (WHERE events = 'intent_walk') AS ibb,
 count(*) FILTER (WHERE events = 'hit_by_pitch') AS hbp,
 count(*) FILTER (WHERE events IN ('sac_fly','sac_fly_double_play')) AS sf,
 count(*) FILTER (WHERE events IN ('sac_bunt','sac_bunt_double_play')) AS sh,
 count(*) FILTER (WHERE events = 'catcher_interf') AS catcher_interference,
 count(*) FILTER (WHERE events IN ('strikeout','strikeout_double_play')) AS strikeout,
 count(*) FILTER (WHERE {PA} AND events NOT IN ('intent_walk','sac_bunt','sac_bunt_double_play','catcher_interf')) AS woba_pa,
 count(*) FILTER (WHERE {BIP}) AS bip,
 count(*) FILTER (WHERE {BIP} AND bb_type = 'ground_ball') AS gb,
 count(*) FILTER (WHERE {BIP} AND bb_type = 'line_drive') AS ld,
 count(*) FILTER (WHERE {BIP} AND bb_type = 'fly_ball') AS fb,
 count(*) FILTER (WHERE {BIP} AND bb_type = 'popup') AS pu,
 count(*) FILTER (WHERE {BIP} AND bb_type IS NOT NULL) AS bb_type_known,
 count(*) FILTER (WHERE {BIP} AND launch_speed >= 95) AS hard_hit,
 count(*) FILTER (WHERE {BIP} AND launch_speed_angle IS NOT NULL) AS barrel_known,
 count(*) FILTER (WHERE {BIP} AND launch_speed_angle = 6) AS barrel,
 count(*) FILTER (WHERE {BIP} AND estimated_woba_using_speedangle IS NOT NULL) AS has_expected,
 count(*) FILTER (WHERE {BIP} AND hc_x IS NOT NULL AND hc_y IS NOT NULL AND launch_angle IS NOT NULL) AS tracked_bip,
 sum(CASE WHEN {BIP} THEN CASE WHEN launch_angle BETWEEN 9 AND 31 THEN 1.0 WHEN launch_angle IN (8,32) THEN 0.5 ELSE 0.0 END ELSE 0.0 END) AS sweet_spot,
 sum(CASE events WHEN 'single' THEN 1 WHEN 'double' THEN 2 WHEN 'triple' THEN 3 WHEN 'home_run' THEN 4 ELSE 0 END) AS total_bases
FROM bronze.statcast_pitches
WHERE game_pk IN (SELECT game_pk FROM silver.games) AND game_year = ?
GROUP BY batter, game_year
"""
total_cells = 0
for y in SEASONS:
    p = load_pitches(PitchQuery(seasons=(y,), columns=PITCHING_COLUMNS))
    lib = group_counts(add_pitch_flags(p), ["batter", "game_year"])
    raw = c.execute(raw_sql, [y]).df()
    cols = [x for x in raw.columns if x not in ("batter", "game_year")]
    only, bad = compare(f"B1 {y}: all {len(cols)} count columns per batter equal raw SQL", lib, raw, ["batter", "game_year"], cols, tol=1e-9)
    if len(bad): print(bad.head())
    total_cells += len(raw) * len(cols)
print("B total cells compared", f"{total_cells:,}")
fails = [r for r in RESULTS if not r[1]]
print("FAILED", len(fails), "of", len(RESULTS))
