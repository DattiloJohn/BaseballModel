# `src/notebooks/PitchTunnelViz.ipynb`

## Purpose

# Pitch Tunneling — Visual Validation

Six interactive views of the tunneling metric built by `src/pitch_tunnel.py`, all
sourced live from `data/warehouse.duckdb`. Trajectories are reconstructed from the
Statcast 9-parameter fit (the same closed-form kinematics the SQL uses). Hover,
rotate the 3D plot, and zoom — every figure is interactive.

1. 3D trajectory overlays 2. Release-point clusters 3. Tunnel-divergence
4. Pitch-pair heatmap 5. Pitcher percentile distribution 6. Year-over-year trends

## Cells

### Cell 0 (code)

```python
# Make the repo root importable regardless of where Jupyter set the working
# directory (this notebook lives in src/notebooks/, two levels below the root).
import sys
from pathlib import Path

_repo_root = Path.cwd()
while not (_repo_root / "src").is_dir() and _repo_root != _repo_root.parent:
    _repo_root = _repo_root.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
```

### Cell 1 (markdown)

# Pitch Tunneling — Visual Validation

Six interactive views of the tunneling metric built by `src/pitch_tunnel.py`, all
sourced live from `data/warehouse.duckdb`. Trajectories are reconstructed from the
Statcast 9-parameter fit (the same closed-form kinematics the SQL uses). Hover,
rotate the 3D plot, and zoom — every figure is interactive.

1. 3D trajectory overlays 2. Release-point clusters 3. Tunnel-divergence
4. Pitch-pair heatmap 5. Pitcher percentile distribution 6. Year-over-year trends

### Cell 2 (code)

```python
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from src import pitch_tunnel
from src.pitch_trajectory import PLATE_FRONT_FT, REFERENCE_PLANE_FT
from src.warehouse import connect

pio.renderers.default = "notebook"  # embed interactive figures in the notebook
connection = connect(read_only=True)
COMMIT_POINT_FT = pitch_tunnel.COMMIT_POINT_FT

PITCH_NAMES = {
    "FF": "4-Seam",
    "SI": "Sinker",
    "FC": "Cutter",
    "SL": "Slider",
    "ST": "Sweeper",
    "SV": "Slurve",
    "CH": "Changeup",
    "FS": "Splitter",
    "CU": "Curve",
    "KC": "Knuckle-Curve",
}
PITCH_COLORS = {
    "FF": "#d62728",
    "SI": "#ff7f0e",
    "FC": "#8c564b",
    "SL": "#1f77b4",
    "ST": "#17becf",
    "SV": "#7f7f7f",
    "CH": "#2ca02c",
    "FS": "#bcbd22",
    "CU": "#9467bd",
    "KC": "#e377c2",
}


def flight_time(shape: pd.Series, distance_ft: float | np.ndarray) -> np.ndarray:
    """Seconds from the 50 ft reference plane to ``distance_ft`` (the SQL's closed form)."""
    velocity, acceleration = shape["vy0"], shape["ay"]
    discriminant = velocity * velocity - 2 * acceleration * (
        REFERENCE_PLANE_FT - np.asarray(distance_ft, float)
    )
    return (-velocity - np.sqrt(np.maximum(discriminant, 0))) / acceleration


def position_at(shape: pd.Series, distance_ft: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(x, z) of an average pitch shape at ``distance_ft`` from the plate (constant acceleration)."""
    time_to_release = flight_time(shape, shape["ry"])
    x_at_reference = shape["rx"] - (
        shape["vx0"] * time_to_release + 0.5 * shape["ax"] * time_to_release**2
    )
    z_at_reference = shape["rz"] - (
        shape["vz0"] * time_to_release + 0.5 * shape["az"] * time_to_release**2
    )
    time_to_target = flight_time(shape, distance_ft)
    return (
        x_at_reference + shape["vx0"] * time_to_target + 0.5 * shape["ax"] * time_to_target**2,
        z_at_reference + shape["vz0"] * time_to_target + 0.5 * shape["az"] * time_to_target**2,
    )


# Demo pitcher: Blake Snell 2021 (four clear pitch types, an elite tunneler).
DEMO_PITCHER_ID, DEMO_SEASON = 605483, 2021
shapes = connection.execute(
    """
    SELECT pitch_type, count(*) n,
           avg(release_pos_x) rx, avg(release_pos_y) ry, avg(release_pos_z) rz,
           avg(vx0) vx0, avg(vy0) vy0, avg(vz0) vz0, avg(ax) ax, avg(ay) ay, avg(az) az,
           avg(plate_x) plate_x, avg(plate_z) plate_z, any_value(player_name) player_name
    FROM silver.pitches
    WHERE pitcher=? AND game_year=? AND pitch_type IS NOT NULL AND vy0 IS NOT NULL
    GROUP BY 1 HAVING count(*)>=30 ORDER BY n DESC""",
    [DEMO_PITCHER_ID, DEMO_SEASON],
).df()
DEMO_NAME = shapes["player_name"].iloc[0]
print(f"Demo pitcher: {DEMO_NAME} ({DEMO_SEASON}) — pitch types: {list(shapes.pitch_type)}")
```

### Cell 3 (markdown)

## 1. 3D trajectory overlays

Each pitch type's **average** flight path from release to the plate. The dashed marker
plane is the **23.8 ft commit point** — where the hitter must decide. Notice the paths
stay bunched through the commit point, then fan out. Drag to rotate.

### Cell 4 (code)

```python
trajectory_figure = go.Figure()
distances = np.linspace(float(shapes.ry.max()), PLATE_FRONT_FT, 80)
for _, shape in shapes.iterrows():
    pitch_type = shape.pitch_type
    x, z = position_at(shape, distances)
    trajectory_figure.add_trace(
        go.Scatter3d(
            x=x,
            y=distances,
            z=z,
            mode="lines",
            name=PITCH_NAMES.get(pitch_type, pitch_type),
            line=dict(width=7, color=PITCH_COLORS.get(pitch_type, "#333")),
            hovertemplate=f"{PITCH_NAMES.get(pitch_type, pitch_type)}<br>%{{y:.0f}} ft out<extra></extra>",
        )
    )
    commit_x, commit_z = position_at(shape, COMMIT_POINT_FT)
    trajectory_figure.add_trace(
        go.Scatter3d(
            x=[commit_x],
            y=[COMMIT_POINT_FT],
            z=[commit_z],
            mode="markers",
            marker=dict(size=5, color=PITCH_COLORS.get(pitch_type, "#333"), symbol="x"),
            showlegend=False,
            hovertemplate="commit point<extra></extra>",
        )
    )
trajectory_figure.update_layout(
    title=f"{DEMO_NAME} {DEMO_SEASON} — average pitch trajectories (commit point = 23.8 ft)",
    scene=dict(
        xaxis_title="Horizontal (ft)",
        yaxis_title="Distance from plate (ft)",
        zaxis_title="Height (ft)",
        yaxis=dict(autorange="reversed"),
        aspectmode="manual",
        aspectratio=dict(x=1, y=3, z=1),
        camera=dict(eye=dict(x=1.6, y=-1.9, z=0.5)),
    ),
    height=600,
    legend=dict(orientation="h"),
)
trajectory_figure
```

### Cell 5 (markdown)

## 2. Release-point clusters

Where each pitch leaves the hand. Tight overlap across pitch types = the hitter gets
no pre-release tell. Points are individual pitches (sampled).

### Cell 6 (code)

```python
release_points = connection.execute(
    """
    SELECT release_pos_x, release_pos_z, pitch_type FROM silver.pitches
    WHERE pitcher=? AND game_year=? AND pitch_type IS NOT NULL
      AND release_pos_x IS NOT NULL
    ORDER BY random() LIMIT 2000""",
    [DEMO_PITCHER_ID, DEMO_SEASON],
).df()
release_points["Pitch"] = release_points.pitch_type.map(lambda code: PITCH_NAMES.get(code, code))
release_figure = px.scatter(
    release_points,
    x="release_pos_x",
    y="release_pos_z",
    color="Pitch",
    color_discrete_map={PITCH_NAMES.get(code, code): color for code, color in PITCH_COLORS.items()},
    opacity=0.5,
    title=f"{DEMO_NAME} {DEMO_SEASON} — release points",
    labels={"release_pos_x": "Release side (ft)", "release_pos_z": "Release height (ft)"},
)
release_figure.update_traces(marker=dict(size=5))
release_figure.update_yaxes(scaleanchor="x", scaleratio=1)
release_figure.update_layout(height=560)
release_figure
```

### Cell 7 (markdown)

## 3. Tunnel-divergence

Separation of each secondary from the fastball vs distance to the plate. Good tunnels
sit near zero through the **commit point** (dashed) and then shoot up — late break the
hitter can't adjust to. Curves that rise early are recognizable sooner.

### Cell 8 (code)

```python
anchor_shape = shapes[shapes.pitch_type.isin(pitch_tunnel.PRIMARY_FASTBALL_TYPES)].iloc[0]
distances = np.linspace(float(shapes.ry.max()), PLATE_FRONT_FT, 80)
anchor_x, anchor_z = position_at(anchor_shape, distances)
divergence_figure = go.Figure()
for _, shape in shapes.iterrows():
    if shape.pitch_type == anchor_shape.pitch_type:
        continue
    x, z = position_at(shape, distances)
    separation = np.sqrt((x - anchor_x) ** 2 + (z - anchor_z) ** 2)
    divergence_figure.add_trace(
        go.Scatter(
            x=distances,
            y=separation,
            mode="lines",
            name=PITCH_NAMES.get(shape.pitch_type, shape.pitch_type),
            line=dict(width=3, color=PITCH_COLORS.get(shape.pitch_type, "#333")),
        )
    )
divergence_figure.add_vline(
    x=COMMIT_POINT_FT, line_dash="dash", line_color="grey", annotation_text="commit (23.8 ft)"
)
divergence_figure.update_layout(
    title=f"{DEMO_NAME} {DEMO_SEASON} — separation from the {PITCH_NAMES.get(anchor_shape.pitch_type)}",
    xaxis=dict(title="Distance from plate (ft)", autorange="reversed"),
    yaxis_title="Separation from fastball (ft)",
    height=520,
    legend=dict(orientation="h"),
)
divergence_figure
```

### Cell 9 (markdown)

## 4. Pitch-pair tunnel heatmap (league-wide)

Average **late break** (ft gained from commit point to plate) for each fastball → secondary
pairing, over all pitcher-seasons. Higher = the pair separates later = better tunneling.

### Cell 10 (code)

```python
commit_x_sql, commit_z_sql = pitch_tunnel.position_at_commit_point_sql("s")
league_pairs = connection.execute(f"""
    WITH raw_shape AS (
        SELECT pitcher, game_year AS season, pitch_type, count(*) n,
               avg(release_pos_x) rx, avg(release_pos_y) ry, avg(release_pos_z) rz,
               avg(vx0) vx0, avg(vy0) vy0, avg(vz0) vz0, avg(ax) ax, avg(ay) ay, avg(az) az,
               avg(plate_x) plate_x, avg(plate_z) plate_z
        FROM silver.pitches
        WHERE pitch_type IS NOT NULL AND vy0 IS NOT NULL AND plate_x IS NOT NULL
        GROUP BY 1,2,3 HAVING count(*)>=50),
    shape AS (SELECT s.*, {commit_x_sql} AS xc, {commit_z_sql} AS zc FROM raw_shape s)
    SELECT a.pitch_type anchor, b.pitch_type secondary, a.season,
           sqrt((a.rx-b.rx)^2+(a.rz-b.rz)^2) release_dist,
           sqrt((a.xc-b.xc)^2+(a.zc-b.zc)^2) commit_dist,
           sqrt((a.plate_x-b.plate_x)^2+(a.plate_z-b.plate_z)^2) plate_dist
    FROM shape a JOIN shape b
      ON a.pitcher=b.pitcher AND a.season=b.season AND a.pitch_type<>b.pitch_type
    WHERE a.pitch_type IN ('FF','SI','FC')""").df()
league_pairs["late_break"] = league_pairs.plate_dist - league_pairs.commit_dist

secondary_order = ["SL", "ST", "SV", "CH", "FS", "CU", "KC", "FC", "SI", "FF"]
late_break_by_pair = (
    league_pairs[league_pairs.secondary.isin(secondary_order)]
    .groupby(["anchor", "secondary"])
    .late_break.mean()
    .unstack()
    .reindex(index=["FF", "SI", "FC"], columns=secondary_order)
    .rename(index=PITCH_NAMES, columns=PITCH_NAMES)
)
heatmap_figure = px.imshow(
    late_break_by_pair,
    text_auto=".2f",
    color_continuous_scale="Viridis",
    aspect="auto",
    labels=dict(x="Secondary", y="Fastball", color="Late break (ft)"),
    title="League late break by pitch pair (ft)",
)
heatmap_figure.update_layout(height=380)
heatmap_figure
```

### Cell 11 (markdown)

## 5. Pitcher tunneling distribution

Season-average overall tunnel score across all qualifying pitcher-seasons (≥15 starts).
The metric is scaled to 50 = league average; the marker shows the demo pitcher.

### Cell 12 (code)

```python
season_scores = connection.execute("""
    SELECT pitcher_id, season, avg(overall_tunnel_score) score, count(*) starts
    FROM gold.pitch_tunnel_game GROUP BY 1,2 HAVING count(*)>=15""").df()
demo_scores = season_scores[
    (season_scores.pitcher_id == DEMO_PITCHER_ID) & (season_scores.season == DEMO_SEASON)
].score
demo_score = float(demo_scores.iloc[0]) if len(demo_scores) else None
distribution_figure = px.histogram(
    season_scores,
    x="score",
    nbins=45,
    title="Distribution of season tunnel scores",
    labels={"score": "Overall tunnel score (season avg, 50 = league avg)"},
    color_discrete_sequence=["#1f77b4"],
)
if demo_score is not None:
    percentile = round(100 * (season_scores.score < demo_score).mean(), 0)
    distribution_figure.add_vline(
        x=demo_score,
        line_color="#d62728",
        line_width=3,
        annotation_text=f"{DEMO_NAME} {DEMO_SEASON}: {demo_score:.0f} ({percentile:.0f}th pct)",
    )
distribution_figure.update_layout(height=460, bargap=0.05)
distribution_figure
```

### Cell 13 (markdown)

## 6. Year-over-year league trends

Average tunneling physics by season (feet). Release and commit-point separation are
flat, but **late break has climbed** — the rise of late-moving sliders/sweepers.

### Cell 14 (code)

```python
league_trends = (
    league_pairs.groupby("season")[["release_dist", "commit_dist", "late_break"]]
    .mean()
    .reset_index()
)
trend_figure = go.Figure()
for column, label, color in [
    ("late_break", "Late break", "#d62728"),
    ("commit_dist", "Commit-point separation", "#1f77b4"),
    ("release_dist", "Release separation", "#2ca02c"),
]:
    trend_figure.add_trace(
        go.Scatter(
            x=league_trends.season,
            y=league_trends[column],
            mode="lines+markers",
            name=label,
            line=dict(width=3, color=color),
        )
    )
trend_figure.update_layout(
    title="League tunneling physics by season",
    xaxis_title="Season",
    yaxis_title="Feet",
    height=460,
    legend=dict(orientation="h"),
)
trend_figure
```

### Cell 15 (markdown)

## Export — self-contained interactive HTML

Writes all six figures to `pitch_tunnel_viz.html` (Plotly.js inlined, so it opens
offline and is fully interactive).

### Cell 16 (code)

```python
figures = [
    ("3D trajectory overlays", trajectory_figure),
    ("Release-point clusters", release_figure),
    ("Tunnel-divergence", divergence_figure),
    ("Pitch-pair heatmap", heatmap_figure),
    ("Pitcher distribution", distribution_figure),
    ("Year-over-year trends", trend_figure),
]
sections = [
    f"<h2>{number + 1}. {title}</h2>"
    + pio.to_html(figure, include_plotlyjs=(number == 0), full_html=False)
    for number, (title, figure) in enumerate(figures)
]
html = (
    "<html><head><meta charset='utf-8'><title>Pitch Tunneling</title></head>"
    "<body style='font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto'>"
    f"<h1>Pitch Tunneling — {DEMO_NAME} {DEMO_SEASON} & league</h1>"
    + "<hr>".join(sections)
    + "</body></html>"
)
_output_path = _repo_root / "docs" / "html" / "pitch_tunnel_viz.html"
with open(_output_path, "w") as handle:
    handle.write(html)
print(f"wrote {_output_path}")
connection.close()
```
