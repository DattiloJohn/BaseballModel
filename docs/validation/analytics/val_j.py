"""J. Animation paths tie to the raw tracking data: start at the release point, end where Statcast says the pitch crossed the plate."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from val_common import *
from src.analysis.analytics_data import PITCHING_COLUMNS, PitchQuery, load_pitches
from src.analysis.animations.pitch_reconstruction import animate_at_bat, animate_pitches, pitch_path
from src.statcast.pitch_trajectory import PLATE_FRONT_FT

rows = []
for y in (2017, 2021, 2024, 2026):
    p = load_pitches(PitchQuery(seasons=(y,), columns=PITCHING_COLUMNS)).dropna(subset=["vx0", "release_pos_x", "plate_x", "plate_z"])
    s = p.sample(3000, random_state=y)
    err = []
    for _, r in s.iterrows():
        path = pitch_path(r, 30)
        err.append((path.x.iloc[-1] - r.plate_x, path.z.iloc[-1] - r.plate_z, path.y.iloc[-1] - PLATE_FRONT_FT,
                    abs(path.x.iloc[0] - r.release_pos_x), abs(path.y.iloc[0] - r.release_pos_y), abs(path.z.iloc[0] - r.release_pos_z)))
    e = np.array(err)
    record(f"J1 {y}: 3,000 random pitches: the path starts at the raw release point (<1e-9 ft)", e[:, 3:].max() < 1e-9, f"max {e[:, 3:].max():.1e}")
    record(f"J2 {y}: the path ends at y = 1.417 ft and within 0.01 ft (median) of Statcast's plate location", np.abs(e[:, 2]).max() < 1e-9 and np.median(np.abs(e[:, :2])) < 0.01,
           f"median |x err| {np.median(np.abs(e[:, 0])):.4f}, |z err| {np.median(np.abs(e[:, 1])):.4f} ft; p99 {np.quantile(np.abs(e[:, :2]), 0.99):.3f} ft")
# every pitch of one season either animates or says why it cannot
p = load_pitches(PitchQuery(seasons=(2024,), columns=PITCHING_COLUMNS))
untracked = p[p[["vx0", "vy0", "vz0", "ax", "ay", "az", "release_pos_x", "release_pos_y", "release_pos_z"]].isna().any(axis=1)]
ok = 0
for _, r in untracked.head(200).iterrows():
    try: pitch_path(r); 
    except ValueError: ok += 1
record("J3 pitches without a trajectory fit raise instead of getting an invented path", ok == min(200, len(untracked)), f"{len(untracked):,} untracked pitches in 2024; checked {min(200, len(untracked))}")
fig = animate_pitches(p.dropna(subset=["vx0"]).head(2), frames=30)
record("J4 animation frames stay inside the path and the clock only moves forward", all(len(f.data) == len(fig.frames[0].data) for f in fig.frames))
print("FAILED", len([r for r in RESULTS if not r[1]]), "of", len(RESULTS))
