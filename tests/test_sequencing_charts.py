"""Tests for the model-chart tables (``chart_data``) and figures (``sequencing_model``)."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from src.analysis.charts import sequencing_model as charts
from src.sequencing import chart_data as data
from src.sequencing.pitch_types import PITCH_CLASSES


def _scored() -> pd.DataFrame:
    """Six pitches: two pitchers, two counts, known losses and ranks."""
    return pd.DataFrame(
        {
            "pitcher": [1, 1, 1, 2, 2, 2],
            "balls": [0, 0, 1, 1, 0, 0],
            "strikes": [0, 1, 0, 0, 0, 1],
            "pitch_in_seq": [1, 2, 3, 1, 2, 12],
            "season": [2024] * 6,
            "y": [0, 1, 2, 3, 4, 5],
            "loss_model": np.array([0.5, 1.0, 1.5, 0.5, 1.0, 1.5], dtype=np.float32),
            "loss_base": np.array([1.0, 1.5, 2.0, 1.0, 1.5, 2.0], dtype=np.float32),
            "rank_model": np.array([1, 2, 3, 1, 2, 3], dtype=np.int8),
            "rank_base": np.array([2, 3, 4, 2, 3, 4], dtype=np.int8),
        }
    )


def test_the_score_cache_is_dropped_when_a_newer_run_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA meta")
    connection.execute(
        "CREATE TABLE meta.next_pitch_runs AS "
        "SELECT 'first' AS run_id, 'confirmation' AS name, TIMESTAMP '2026-11-24' AS run_at"
    )
    scored: list[str] = []

    def score(season: int, _connection: duckdb.DuckDBPyConnection, run_id: str) -> pd.DataFrame:
        scored.append(run_id)
        return _scored().assign(season=season)

    monkeypatch.setattr(data, "score_season", score)
    cache = tmp_path / "scored.parquet"
    fresh = data.load_scored_pitches(connection, (2024,), cache)
    pd.testing.assert_frame_equal(data.load_scored_pitches(connection, (2024,), cache), fresh)
    assert scored == ["first"]  # the second call read the cache
    connection.execute(
        "INSERT INTO meta.next_pitch_runs VALUES ('second', 'confirmation', '2026-12-26')"
    )
    data.load_scored_pitches(connection, (2024,), cache)
    assert scored == ["first", "second"]
    _scored().to_parquet(cache)  # a cache from before the run was stored
    data.load_scored_pitches(connection, (2024,), cache)
    assert scored == ["first", "second", "second"]


def test_true_class_rank_counts_classes_above_the_true_one() -> None:
    proba = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7]])
    ranks = data.true_class_rank(np.array([0, 0]), proba)
    assert ranks.tolist() == [1, 3]


def test_scores_by_pitcher_gain_and_minimum() -> None:
    table = data.scores_by_pitcher(_scored(), min_pitches=3)
    assert set(table["pitcher"]) == {1, 2}
    assert table["gain"].round(6).tolist() == [0.5, 0.5]
    assert data.scores_by_pitcher(_scored(), min_pitches=4).empty


def test_scores_by_count_has_one_row_per_count() -> None:
    table = data.scores_by_count(_scored())
    assert len(table) == 3
    first = table[(table["balls"] == 0) & (table["strikes"] == 0)].iloc[0]
    assert first["pitches"] == 2
    assert first["accuracy"] == pytest.approx(1 / 2)


def test_gain_by_pitch_number_pools_the_tail() -> None:
    table = data.gain_by_pitch_number(_scored(), max_pitch=3)
    assert table["pitch_number"].tolist() == [1, 2, 3]
    assert table["pitches"].tolist() == [2, 2, 2]  # pitch 12 is pooled with pitch 3
    assert (table["low"] <= table["gain"]).all()


def test_top_k_curve_is_monotone_and_ends_at_one() -> None:
    curve = data.top_k_curve(_scored())
    assert curve["k"].tolist() == list(range(1, len(PITCH_CLASSES) + 1))
    assert curve["model"].is_monotonic_increasing
    assert curve["model"].iloc[0] == pytest.approx(2 / 6)
    assert curve["baseline"].iloc[-1] == 1.0


def test_ablation_steps_weights_seasons_by_rows(tmp_path: Path) -> None:
    records = [
        {"blocks": "situation", "season": 2017, "rows": 100, "log_loss": 1.8},
        {"blocks": "situation", "season": 2018, "rows": 300, "log_loss": 1.6},
        {"blocks": "situation+sequence", "season": 2017, "rows": 100, "log_loss": 1.5},
        {"blocks": "situation+sequence", "season": 2018, "rows": 100, "log_loss": 1.3},
    ]
    path = tmp_path / "ablation.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    steps = data.ablation_steps(path)
    assert steps["log_loss"].round(4).tolist() == [1.65, 1.4]
    assert steps["delta"].iloc[1] == pytest.approx(-0.25)
    assert steps["added"].tolist() == ["situation", "sequence"]


def test_missing_results_file_names_the_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="next_pitch"):
        data.ablation_steps(tmp_path / "absent.json")


def test_pitcher_transition_table_masks_thin_rows() -> None:
    rows = [("FF", "SL")] * 40 + [("FF", "FF")] * 40 + [("SL", "FF")] * 10 + [("SL", "SL")] * 10
    pitches = pd.DataFrame(rows, columns=["prev1_class", "cur_class"])
    pitches["pitcher"] = 7
    table = data.pitcher_transition_table(pitches, 7, min_row=30)
    assert table.loc["FF", "SL"] == pytest.approx(0.5)
    assert table.loc["SL"].isna().all()  # 20 pitches: too few to draw


def test_tunnel_grid_uses_swings_only() -> None:
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame(
        {
            "release_sep": rng.uniform(0, 2, n),
            "plate_sep": rng.uniform(0, 6, n),
            "cur_swing": rng.integers(0, 2, n).astype(bool),
            "cur_whiff": rng.integers(0, 2, n).astype(bool),
        }
    )
    grid = data.tunnel_grid(frame, bins=4)
    assert grid["swings"].sum() == int(frame["cur_swing"].sum())
    assert grid["whiff_rate"].between(0, 1).all()


def _at_bat() -> pd.DataFrame:
    probabilities = np.full((3, len(PITCH_CLASSES)), 1 / len(PITCH_CLASSES))
    table = pd.DataFrame(probabilities, columns=[f"p_{n.lower()}" for n in PITCH_CLASSES])
    table.insert(0, "pitch_number", [1, 2, 3])
    table["thrown"] = ["FF", "SL", "CH"]
    return table


def test_every_chart_builds_a_figure_with_data() -> None:
    scored = _scored()
    names = {1: "Pat One", 2: "Sam Two"}
    by_count = pd.DataFrame(
        [(b, s, 1.0 + b * 0.01 + s * 0.02, 0.2) for b in range(4) for s in range(3)],
        columns=["balls", "strikes", "model", "gain"],
    )
    steps = pd.DataFrame(
        {
            "label": ["Count", "+ sequence"],
            "log_loss": [1.7, 1.5],
            "delta": [np.nan, -0.2],
        }
    )
    seasons = pd.DataFrame(
        {
            "model": ["lightgbm"] * 2 + ["rolling_pitcher"] * 2,
            "season": [2021, 2022] * 2,
            "log_loss": [1.1, 1.12, 1.3, 1.32],
            "period": ["selection", "confirmation"] * 2,
        }
    )
    fingerprint = pd.DataFrame(
        [[0.6, 0.4], [np.nan, np.nan]], index=["FF", "SL"], columns=["FF", "SL"]
    )
    effect = pd.DataFrame(
        {
            "sequence": ["FF>SL", "FF>FF", "SI>CH"],
            "pitches": [1000, 5000, 300],
            "csw_rate_excess_ipw": [-0.02, 0.01, 0.03],
            "csw_rate_q": [0.01, 0.2, 0.5],
        }
    )
    grid = pd.DataFrame(
        {
            "release_bin": [0.1, 0.1, 0.5, 0.5],
            "plate_bin": [1.0, 3.0, 1.0, 3.0],
            "swings": [10, 10, 10, 10],
            "whiff_rate": [0.2, 0.3, 0.2, 0.3],
        }
    )
    figures = [
        charts.plot_predictability_by_pitcher(data.scores_by_pitcher(scored, 3), names, top=1),
        charts.plot_predictability_by_count(by_count),
        charts.plot_ablation_waterfall(steps),
        charts.plot_at_bat_predictions(_at_bat()),
        charts.plot_season_drift(seasons, {2022: "note"}),
        charts.plot_gain_by_pitch_number(data.gain_by_pitch_number(scored)),
        charts.plot_pitcher_fingerprints({"Pat One": fingerprint, "Sam Two": fingerprint}),
        charts.plot_sequence_volcano(effect),
        charts.plot_tunnel_plane(grid),
        charts.plot_top_k_curve(data.top_k_curve(scored)),
    ]
    for figure in figures:
        assert isinstance(figure, go.Figure)
        assert len(figure.data) > 0
