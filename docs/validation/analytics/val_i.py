import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from val_common import *
from src.analysis.analytics_data import PITCHING_COLUMNS, PitchQuery, load_pitches
from src.analysis.metrics.pitch_flags import add_pitch_flags
from src.analysis.metrics.pitch_shape import add_pitch_shape
from src.analysis.metrics.location import location_grid
from src.analysis.metrics.batted_ball import classify_batted_balls
from src.analysis.metrics.arsenal import arsenal_table
from src.analysis.charts.hitting import spray_chart
c = con()
# I1 location grid vs raw binning
p = load_pitches(PitchQuery(pitchers=(669373,), seasons=(2024,), columns=PITCHING_COLUMNS))
fp = add_pitch_flags(p)
grid = location_grid(fp, "whiff", "swing", step_ft=0.25)
raw = c.execute("""select (floor((plate_x + 1.5) / 0.25) + 0.5) * 0.25 - 1.5 as plate_x_bin, (floor((plate_z - 0.5) / 0.25) + 0.5) * 0.25 + 0.5 as plate_z_bin,
   count(*) as events, count(*) filter (where description in ('bunt_foul_tip','foul_tip','missed_bunt','swinging_pitchout','swinging_strike','swinging_strike_blocked')) as total
   from bronze.statcast_pitches where pitcher=669373 and game_year=2024 and game_pk in (select game_pk from silver.games) and plate_x between -1.5 and 1.5 and plate_z between 0.5 and 4.5
   and description in ('bunt_foul_tip','foul','foul_bunt','foul_pitchout','foul_tip','hit_into_play','hit_into_play_no_out','hit_into_play_score','missed_bunt','swinging_pitchout','swinging_strike','swinging_strike_blocked')
   group by 1, 2""").df()
grid["k"] = grid.plate_x_bin.round(6).astype(str) + "|" + grid.plate_z_bin.round(6).astype(str); raw["k"] = raw.plate_x_bin.round(6).astype(str) + "|" + raw.plate_z_bin.round(6).astype(str)
compare("I1 location_grid whiffs and swings per plate cell (Skubal 2024) == raw SQL binning", grid.rename(columns={}), raw, ["k"], ["events", "total"])
# I2 spray chart
b = load_pitches(PitchQuery(batters=(592450,), seasons=(2024,), columns=PITCHING_COLUMNS))
balls = classify_batted_balls(add_pitch_flags(b))
fig = spray_chart(balls)
pts = sorted((round(x, 6), round(y, 6)) for t in fig.data if t.name in {"weak", "topped", "under", "flare burner", "solid contact", "barrel"} for x, y in zip(t.x, t.y))
rawb = c.execute("""select hc_x, hc_y from bronze.statcast_pitches where batter=592450 and game_year=2024 and game_pk in (select game_pk from silver.games) and description='hit_into_play' and type='X'
                    and hc_x is not null and hc_y is not null and launch_speed_angle is not null""").df()
exp = sorted((round(2.5 * (x - 125.42), 6), round(2.5 * (198.27 - y), 6)) for x, y in zip(rawb.hc_x, rawb.hc_y))
record("I2 spray chart (Judge 2024): every plotted point is a raw ball in play at 2.5 ft per pixel about home plate, and no ball with coordinates is missing", pts == exp, f"{len(pts)} plotted, {len(exp)} expected from raw; left out: {[a.text for a in fig.layout.annotations]}")
# I3 landing spot vs hit distance
hr = c.execute("select hc_x, hc_y, hit_distance_sc d from bronze.statcast_pitches where game_year=2024 and events='home_run' and hc_x is not null and hit_distance_sc is not null and game_pk in (select game_pk from silver.games)").df()
ratio = np.hypot(2.5 * (hr.hc_x - 125.42), 2.5 * (198.27 - hr.hc_y)) / hr.d
record("I3 landing distance (an ESTIMATE from pixels) vs Statcast's hit distance, 2024 home runs: median ratio within 1.5% of 1", abs(ratio.median() - 1) < 0.015, f"median ratio {ratio.median():.4f}; within 3%: {(ratio.sub(1).abs() < 0.03).mean():.3f}; within 5%: {(ratio.sub(1).abs() < 0.05).mean():.3f}; n {len(hr)}")
# I4 arsenal pitch counts == raw per pitcher x pitch type
fa = add_pitch_shape(add_pitch_flags(p))
a = arsenal_table(fa)[["pitcher", "pitch_type", "pitches"]]
rawa = c.execute("select pitcher, pitch_type, count(*) pitches from bronze.statcast_pitches where pitcher=669373 and game_year=2024 and game_pk in (select game_pk from silver.games) and description not in ('automatic_ball','automatic_strike') group by 1,2").df()
compare("I4 arsenal pitches per pitch type == raw SQL (Skubal 2024)", a, rawa, ["pitcher", "pitch_type"], ["pitches"])
fails = [r for r in RESULTS if not r[1]]
print("FAILED", len(fails), "of", len(RESULTS))
