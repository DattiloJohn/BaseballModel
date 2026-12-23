"""Written reports: a pitcher's or a hitter's sequencing profile as one self-contained HTML page.

In plain words: turns a player's pitch habits into a web page.

:func:`write_pitcher_report` and :func:`write_hitter_report` load the data, build the profile
(:mod:`src.sequencing.profiles`), draw its charts (:mod:`src.analysis.charts.sequencing`) and
write a single file with the figures and tables. :func:`write_interactive_explorer` writes a
filterable page (season, pitcher, hitter, pitch class, count, batter side, pitcher hand, game,
sequence length, result): the pitches are embedded, and the location map, usage bars and
transition heat map redraw in the browser when a filter changes.

CLI
---
    python -m src.sequencing.reports pitcher 657277 --seasons 2024 --out docs/html/p.html
    python -m src.sequencing.reports hitter 665742 --seasons 2024 --out docs/html/h.html
    python -m src.sequencing.reports explorer --seasons 2024 --out docs/html/explorer.html
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import duckdb
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from src.analysis.charts import sequencing as charts
from src.sequencing.data import AnalysisFilter, load_pitch_sequences
from src.sequencing.features import create_pitch_transition_features
from src.sequencing.profiles import (
    HitterSequenceReport,
    PitcherSequenceReport,
    generate_hitter_sequence_report,
    generate_pitcher_sequence_report,
)
from src.sequencing.transitions import calculate_markov_transition_matrix
from src.warehouse.warehouse import connect

PAGE_STYLE: Final[str] = (
    "body{font-family:Helvetica,Arial,sans-serif;max-width:1100px;margin:24px auto;color:#333}"
    "h1{margin-bottom:0}h2{margin-top:36px;border-bottom:1px solid #ddd}"
    "table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:3px 8px;"
    "text-align:right}th{background:#f5f5f5}.note{color:#777;font-size:12px}"
)
CAVEATS: Final[str] = (
    "Sequence effects are associations: pitchers choose their sequences by hitter and count. "
    "Rates marked low_sample (under 100 pitches) are noisy; shrunk values are pulled toward the "
    "group mean. Leverage index is not in Statcast: 'late and close' (inning 7+, within two runs) "
    "stands in for it. Pitch classes follow src/sequencing/pitch_types.py (sweepers are not sliders)."
)


def _table(frame: pd.DataFrame, columns: Sequence[str] | None = None, digits: int = 3) -> str:
    shown = frame[list(columns)] if columns else frame
    return shown.round(digits).to_html(
        index=False, border=0, na_rep="", float_format=lambda v: f"{v:.{digits}f}"
    )


def _figure(fig: go.Figure, first: bool) -> str:
    page: str = fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False)
    return page


def _page(title: str, sections: Sequence[tuple[str, str]], note: str = CAVEATS) -> str:
    body = "".join(f"<h2>{html.escape(name)}</h2>{content}" for name, content in sections)
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<style>{PAGE_STYLE}</style></head><body><h1>{html.escape(title)}</h1>"
        f"<p class='note'>{html.escape(note)}</p>{body}</body></html>"
    )


def pitcher_report_html(report: PitcherSequenceReport, pitches: pd.DataFrame) -> str:
    """The pitcher report page. ``pitches`` are his rows (for the transition matrix)."""
    matrix = calculate_markov_transition_matrix(create_pitch_transition_features(pitches), 1)
    figures = [
        charts.plot_usage_by_count(report.usage_by_count, f"{report.name}: usage by count"),
        charts.plot_pitch_transition_heatmap(matrix, f"{report.name}: next pitch after each pitch"),
        charts.plot_sequence_frequency(report.common_sequences, f"{report.name}: common sequences"),
    ]
    effects = pd.concat([report.effective_sequences, report.ineffective_sequences])
    if len(effects):
        figures.append(
            charts.plot_sequence_rate_difference(effects.drop_duplicates("sequence"), "csw_rate", 8)
        )
    sections = [
        (
            "Summary",
            f"<p>{report.pitches:,} pitches, seasons {', '.join(map(str, report.seasons))}."
            f" Next-pitch entropy inside a count and previous-pitch context: {report.predictability_bits:.2f}"
            f" bits (whole mix: {report.marginal_bits:.2f}); the gap is what context tells a hitter.</p>",
        ),
        (
            "Arsenal",
            _table(
                report.arsenal,
                [
                    "cur_class",
                    "pitches",
                    "share",
                    "mean_speed",
                    "swing_rate",
                    "whiff_per_swing_shrunk",
                    "chase_rate_shrunk",
                    "csw_rate_shrunk",
                    "low_sample",
                ],
            ),
        ),
    ]
    sections += [("Charts", "".join(_figure(fig, index == 0) for index, fig in enumerate(figures)))]
    sections += [
        ("Usage by batter side", _table(report.usage_by_batter_side)),
        ("Usage by previous pitch", _table(report.usage_by_previous_pitch)),
        ("Usage by situation", _table(report.usage_by_situation)),
        ("Most predictable contexts", _table(report.predictable_contexts)),
        ("Unusual transitions against the league", _table(report.unusual_transitions)),
        (
            "Most effective sequences",
            _table(
                report.effective_sequences,
                [
                    "sequence",
                    "pitches",
                    "csw_rate",
                    "csw_rate_baseline",
                    "csw_rate_shrunk_diff",
                    "csw_rate_q",
                    "low_sample",
                ],
            ),
        ),
        (
            "Least effective sequences",
            _table(
                report.ineffective_sequences,
                [
                    "sequence",
                    "pitches",
                    "csw_rate",
                    "csw_rate_baseline",
                    "csw_rate_shrunk_diff",
                    "csw_rate_q",
                    "low_sample",
                ],
            ),
        ),
    ]
    return _page(f"Pitch sequencing profile: {report.name}", sections)


def hitter_report_html(report: HitterSequenceReport) -> str:
    """The hitter report page."""
    shown = [
        "pitches",
        "whiff_per_swing_shrunk",
        "whiff_per_swing_vs_league",
        "chase_rate_shrunk",
        "chase_rate_vs_league",
        "hard_hit_per_bip_shrunk",
        "low_sample",
    ]
    figures = [
        charts.plot_hitter_vulnerability(report.by_pitch_class, "cur_class", "whiff_per_swing"),
        charts.plot_hitter_vulnerability(report.by_pitch_class, "cur_class", "chase_rate"),
        charts.plot_hitter_vulnerability(report.by_velocity, "speed_band", "whiff_per_swing"),
    ]
    tables = {
        "By pitch class": ("by_pitch_class", "cur_class"),
        "By pitcher hand": ("by_pitcher_hand", "p_throws"),
        "By count": ("by_count", "count_label"),
        "By location": ("by_location", "zone_label"),
        "By velocity": ("by_velocity", "speed_band"),
        "By movement": ("by_movement", "break_band"),
        "By previous pitch": ("by_previous_pitch", "prev1_class"),
        "By previous location": ("by_previous_location", "prev_zone_label"),
    }
    sections = [
        (
            "Summary",
            f"<p>{report.pitches:,} pitches seen, seasons {', '.join(map(str, report.seasons))}.</p>",
        ),
        ("Charts", "".join(_figure(fig, index == 0) for index, fig in enumerate(figures))),
    ]
    for heading, (attribute, key) in tables.items():
        sections.append((heading, _table(getattr(report, attribute), [key, *shown])))
    combo = ["combination", "pitches", "whiff_per_swing_shrunk", "chase_rate_shrunk", "low_sample"]
    sections += [
        (
            "Best two-pitch setups (by shrunk whiff rate)",
            _table(report.two_pitch_combinations.head(10), combo),
        ),
        ("Best three-pitch setups", _table(report.three_pitch_combinations.head(10), combo)),
    ]
    return _page(f"Hitter vulnerability profile: {report.name}", sections)


def write_pitcher_report(
    pitcher: int,
    seasons: Sequence[int],
    path: Path,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> Path:
    """Build and write the pitcher report; returns ``path``."""
    own = connection is None
    conn = connection or connect(read_only=True)
    try:
        report = generate_pitcher_sequence_report(pitcher, seasons, conn)
        pitches = load_pitch_sequences(
            AnalysisFilter(pitchers=(pitcher,), seasons=tuple(seasons)), connection=conn
        )
    finally:
        if own:
            conn.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pitcher_report_html(report, pitches), encoding="utf-8")
    return path


def write_hitter_report(
    batter: int,
    seasons: Sequence[int],
    path: Path,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> Path:
    """Build and write the hitter report; returns ``path``."""
    own = connection is None
    conn = connection or connect(read_only=True)
    try:
        report = generate_hitter_sequence_report(batter, seasons, conn)
    finally:
        if own:
            conn.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(hitter_report_html(report), encoding="utf-8")
    return path


EXPLORER_COLUMNS: Final[tuple[str, ...]] = (
    "season", "game_pk", "pitcher", "batter", "stand", "p_throws", "balls", "strikes",
    "pitch_in_seq", "cur_class", "prev1_class", "cur_result", "cur_plate_x", "cur_plate_z",
)  # fmt: skip
EXPLORER_FILTERS: Final[tuple[tuple[str, str], ...]] = (
    ("season", "Season"), ("pitcher", "Pitcher"), ("batter", "Hitter"), ("cur_class", "Pitch type"),
    ("count", "Count"), ("stand", "Hitter side"), ("p_throws", "Pitcher hand"),
    ("game_pk", "Game"), ("pitch_in_seq", "Pitch # in plate appearance"), ("cur_result", "Result"),
)  # fmt: skip
EXPLORER_SCRIPT: Final[str] = """
const D = DATA, F = FILTERS, CL = CLASSES, COLORS = COLORS_JS;
const sel = {};
function opts(key){ return [...new Set(D.rows.map(r => r[key]))].sort((a,b)=>a>b?1:-1); }
const box = document.getElementById('controls');
F.forEach(([key,label]) => { const s = document.createElement('select'); s.id = 'f_'+key;
  s.innerHTML = '<option value="">'+label+': all</option>' + opts(key).map(v=>'<option>'+v+'</option>').join('');
  s.onchange = draw; box.appendChild(s); });
function filtered(){ return D.rows.filter(r => F.every(([key]) => { const v = document.getElementById('f_'+key).value; return v==='' || String(r[key])===v; })); }
function draw(){
  const rows = filtered(); document.getElementById('n').textContent = rows.length.toLocaleString()+' pitches';
  const traces = CL.map(c => { const g = rows.filter(r => r.cur_class===c && r.cur_plate_x!==null);
    return {type:'scattergl', mode:'markers', name:c, x:g.map(r=>r.cur_plate_x), y:g.map(r=>r.cur_plate_z),
            marker:{size:4, opacity:0.5, color:COLORS[c]||'#999'}}; });
  Plotly.react('loc', traces, {title:'Locations (catcher view)', xaxis:{range:[-2,2]}, yaxis:{range:[0.4,4.8], scaleanchor:'x'},
    shapes:[{type:'rect', x0:-0.83, x1:0.83, y0:1.6, y1:3.4, line:{color:'#444'}}], height:520, margin:{t:40}});
  const use = CL.map(c => rows.filter(r => r.cur_class===c).length);
  Plotly.react('use', [{type:'bar', x:CL, y:use.map(v=>v/Math.max(rows.length,1)), marker:{color:CL.map(c=>COLORS[c]||'#999')}}],
    {title:'Usage', yaxis:{tickformat:'.0%'}, height:320, margin:{t:40}});
  const z = CL.map(a => { const g = rows.filter(r => r.prev1_class===a); return CL.map(b => g.length ? g.filter(r=>r.cur_class===b).length/g.length : null); });
  Plotly.react('trans', [{type:'heatmap', x:CL, y:CL, z:z, colorscale:'Blues', zmin:0, zmax:1}],
    {title:'Next pitch after each previous pitch', yaxis:{autorange:'reversed'}, height:420, margin:{t:40}});
}
draw();
"""  # noqa: E501


def write_interactive_explorer(
    pitches: pd.DataFrame, path: Path, max_rows: int = 80_000, seed: int = 0
) -> Path:
    """Write a self-contained page that filters ``pitches`` in the browser.

    At most ``max_rows`` pitches are embedded (a random sample, said on the page): a season of
    the league is 700,000 and would make the file unusable. Filter the data first (one pitcher,
    one team's season) to embed every pitch of interest.
    """
    frame = pitches.copy()
    sampled = len(frame) > max_rows
    if sampled:
        frame = frame.sample(max_rows, random_state=seed)
    frame["count"] = frame["balls"].astype(str) + "-" + frame["strikes"].astype(str)
    columns = [*dict.fromkeys([*EXPLORER_COLUMNS, "count"])]
    rows = json.loads(frame[columns].round(3).to_json(orient="records"))
    classes = [name for name in charts.PITCH_CLASSES if name in set(frame["cur_class"])]
    note = f"Showing a random {max_rows:,} of {len(pitches):,} pitches." if sampled else ""
    script = (
        EXPLORER_SCRIPT.replace("DATA", json.dumps({"rows": rows}))
        .replace("FILTERS", json.dumps(EXPLORER_FILTERS))
        .replace("CLASSES", json.dumps(classes))
        .replace("COLORS_JS", json.dumps(charts.CLASS_COLORS))
    )
    page = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Pitch sequencing explorer</title>"
        f"<style>{PAGE_STYLE}#controls select{{margin:2px}}</style><script>{get_plotlyjs()}</script></head>"
        "<body><h1>Pitch sequencing explorer</h1>"
        f"<p class='note'>Filter any combination; every chart redraws. {html.escape(note)} "
        "<span id='n'></span></p><div id='controls'></div>"
        "<div id='loc'></div><div id='use'></div><div id='trans'></div>"
        f"<script>{script}</script></body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Write one report from the command line."""
    parser = argparse.ArgumentParser(description="Pitch sequencing reports")
    parser.add_argument("kind", choices=["pitcher", "hitter", "explorer"])
    parser.add_argument("player", nargs="?", type=int, help="MLBAM id (pitcher/hitter)")
    parser.add_argument("--seasons", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.kind == "pitcher" and arguments.player:
        write_pitcher_report(arguments.player, arguments.seasons, arguments.out)
    elif arguments.kind == "hitter" and arguments.player:
        write_hitter_report(arguments.player, arguments.seasons, arguments.out)
    elif arguments.kind == "explorer":
        filters = AnalysisFilter(seasons=tuple(arguments.seasons))
        if arguments.player:
            filters = AnalysisFilter(seasons=tuple(arguments.seasons), pitchers=(arguments.player,))
        write_interactive_explorer(load_pitch_sequences(filters), arguments.out)
    else:
        parser.error("pitcher and hitter reports need a player id")
    return 0


if __name__ == "__main__":
    sys.exit(main())
