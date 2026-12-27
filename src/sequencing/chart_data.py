"""Data behind the model charts: per-pitch scores, ablation steps, season scores, at-bat views.

In plain words: prepares the numbers behind the next-pitch charts.

The charts of :mod:`src.analysis.charts.sequencing_model` draw small tables. This module builds
them from what is already stored: the recorded run (``meta.next_pitch_predictions``, the
LightGBM class probabilities of 2022-2026), the pitcher's trailing mix (the ``rolling_pitcher``
baseline, rebuilt from ``gold.pitcher_pitch_mix_prior``) and the JSON the selection runs wrote
(``data/research/pitch_sequencing``). Nothing here fits a model or writes the warehouse.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.core.config import get_logger
from src.sequencing.evaluation import row_log_loss
from src.sequencing.next_pitch import CONFIRMATION_SEASONS
from src.sequencing.next_pitch_data import LOWER, load_league_rates, load_season_matrix
from src.sequencing.pitch_types import PITCH_CLASSES

logger = get_logger(__name__)

RESEARCH_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "data/research/pitch_sequencing"
SCORED_CACHE: Final[Path] = RESEARCH_DIR / "scored_pitches.parquet"
KEYS: Final[tuple[str, ...]] = ("game_pk", "at_bat_number", "pitch_number")
PROBABILITY_COLUMNS: Final[tuple[str, ...]] = tuple(f"p_{name}" for name in LOWER)
BLOCK_LABELS: Final[dict[str, str]] = {
    "situation": "Count and situation",
    "sequence": "+ earlier pitches in the at-bat",
    "game": "+ the pitcher's mix so far today",
    "pitcher_prior": "+ his trailing 40-game mix",
    "batter_prior": "+ the batter's history",
    "tunnel": "+ tunneling geometry",
}
"""Chart label of each feature block (the ablation adds them one at a time, in this order)."""
Matrix = NDArray[np.float64]


# ---------------------------------------------------------------------------
# Per-pitch scores: the model against the pitcher's trailing mix
# ---------------------------------------------------------------------------
def latest_run_id(connection: duckdb.DuckDBPyConnection, name_prefix: str = "confirmation") -> str:
    """The newest recorded run whose name starts with ``name_prefix``."""
    row = connection.execute(
        "SELECT run_id FROM meta.next_pitch_runs WHERE name LIKE ? ORDER BY run_at DESC LIMIT 1",
        [f"{name_prefix}%"],
    ).fetchone()
    if row is None:
        raise ValueError(f"no recorded next-pitch run named '{name_prefix}*'")
    return str(row[0])


def true_class_rank(y: NDArray[np.int64], proba: Matrix) -> NDArray[np.int64]:
    """Rank (1 is the most probable class) of each row's true class."""
    true = proba[np.arange(len(y)), y]
    ranks: NDArray[np.int64] = 1 + (proba > true[:, None]).sum(axis=1).astype(np.int64)
    return ranks


def score_season(season: int, connection: duckdb.DuckDBPyConnection, run_id: str) -> pd.DataFrame:
    """One season's pitches with the recorded model's and the trailing mix's per-pitch scores.

    Returns the keys, ``pitcher``, ``count_group``, ``balls``, ``strikes``, ``pitch_in_seq``,
    ``y``, ``loss_model`` / ``loss_base`` (log loss of the true class) and ``rank_model`` /
    ``rank_base`` (rank of the true class, 1 is the top guess).
    """
    league = load_league_rates(connection)
    frame = load_season_matrix(
        season, connection, league, ("situation", "sequence", "pitcher_prior")
    )
    base = frame[[f"pm_all_{name}" for name in LOWER]].to_numpy(dtype=np.float64)
    base = base / base.sum(axis=1, keepdims=True)
    mine = pd.DataFrame(base, columns=list(PROBABILITY_COLUMNS))
    mine[list(KEYS)] = frame[list(KEYS)].to_numpy()
    columns = ", ".join([*KEYS, "y", *PROBABILITY_COLUMNS])
    recorded = connection.execute(
        f"SELECT {columns} FROM meta.next_pitch_predictions WHERE run_id = ? AND season = ?",
        [run_id, season],
    ).df()
    scored = recorded.merge(
        frame[[*KEYS, "pitcher", "count_group", "balls", "strikes", "pitch_in_seq"]],
        on=list(KEYS),
        how="inner",
    )
    base_aligned = scored[list(KEYS)].merge(mine, on=list(KEYS), how="left")
    y = scored["y"].to_numpy(dtype=np.int64)
    model = scored[list(PROBABILITY_COLUMNS)].to_numpy(dtype=np.float64)
    trailing = base_aligned[list(PROBABILITY_COLUMNS)].to_numpy(dtype=np.float64)
    out = scored[[*KEYS, "pitcher", "count_group", "balls", "strikes", "pitch_in_seq"]].copy()
    out["season"] = season
    out["y"] = y.astype(np.int8)
    out["loss_model"] = row_log_loss(y, model).astype(np.float32)
    out["loss_base"] = row_log_loss(y, trailing).astype(np.float32)
    out["rank_model"] = true_class_rank(y, model).astype(np.int8)
    out["rank_base"] = true_class_rank(y, trailing).astype(np.int8)
    return out


def load_scored_pitches(
    connection: duckdb.DuckDBPyConnection,
    seasons: Sequence[int] = CONFIRMATION_SEASONS,
    cache: Path | None = SCORED_CACHE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Per-pitch scores for ``seasons`` (a few minutes the first time, then read from ``cache``).

    The cache is used only while its ``run_id`` is the newest recorded confirmation run.
    """
    run_id = latest_run_id(connection)
    if cache is not None and cache.exists() and not refresh:
        cached = pd.read_parquet(cache)
        same_run = "run_id" in cached and cached["run_id"].eq(run_id).all()
        if same_run and set(seasons) <= set(cached["season"].unique()):
            wanted = cached[cached["season"].isin(list(seasons))]
            return wanted.drop(columns="run_id").reset_index(drop=True)
    parts = []
    for season in seasons:
        logger.info("scoring %d", season)
        parts.append(score_season(season, connection, run_id))
    table = pd.concat(parts, ignore_index=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.assign(run_id=run_id).to_parquet(cache, index=False)
    return table


def pitcher_names(connection: duckdb.DuckDBPyConnection) -> dict[int, str]:
    """Pitcher id to ``"First Last"`` (Statcast stores ``"Last, First"``), over every season."""
    rows = connection.execute(
        "SELECT pitcher, any_value(player_name) FROM silver.pitches GROUP BY pitcher"
    ).fetchall()
    names: dict[int, str] = {}
    for pitcher, raw in rows:
        last, _, first = str(raw or "").partition(", ")
        names[int(pitcher)] = f"{first} {last}".strip() or str(pitcher)
    return names


def scores_by_pitcher(scored: pd.DataFrame, min_pitches: int = 2000) -> pd.DataFrame:
    """Per pitcher: pitches, the model's and the trailing mix's log loss, and the gain."""
    table = scored.groupby("pitcher").agg(
        pitches=("y", "size"), model=("loss_model", "mean"), baseline=("loss_base", "mean")
    )  # fmt: skip
    table = table[table["pitches"] >= min_pitches].reset_index()
    table["gain"] = table["baseline"] - table["model"]
    return table.sort_values("gain", ascending=False).reset_index(drop=True)


def scores_by_count(scored: pd.DataFrame) -> pd.DataFrame:
    """Per ball-strike count: pitches, log loss of both, accuracy of the model, and the gain."""
    table = scored.groupby(["balls", "strikes"]).agg(
        pitches=("y", "size"),
        model=("loss_model", "mean"),
        baseline=("loss_base", "mean"),
        accuracy=("rank_model", lambda ranks: float((ranks == 1).mean())),
    )  # fmt: skip
    table = table.reset_index()
    table["gain"] = table["baseline"] - table["model"]
    return table


def gain_by_pitch_number(scored: pd.DataFrame, max_pitch: int = 9) -> pd.DataFrame:
    """Log-loss gain (trailing mix minus model) by pitch number in the plate appearance.

    The last row pools every later pitch. ``low`` and ``high`` are 95% normal intervals of the
    mean difference (pitches of one at-bat are not independent, so they are a little narrow).
    """
    number = scored["pitch_in_seq"].clip(upper=max_pitch)
    difference = scored["loss_base"].astype(np.float64) - scored["loss_model"].astype(np.float64)
    grouped = difference.groupby(number)
    table = pd.DataFrame(
        {
            "pitches": grouped.size(),
            "gain": grouped.mean(),
            "se": grouped.std() / np.sqrt(grouped.size()),
        }
    ).reset_index()
    table = table.rename(columns={"pitch_in_seq": "pitch_number"})
    table["low"] = table["gain"] - 1.96 * table["se"]
    table["high"] = table["gain"] + 1.96 * table["se"]
    return table


def top_k_curve(scored: pd.DataFrame) -> pd.DataFrame:
    """Share of pitches whose true class is among the ``k`` most probable, for k = 1..9."""
    rows = []
    for k in range(1, len(PITCH_CLASSES) + 1):
        rows.append(
            {
                "k": k,
                "model": float((scored["rank_model"] <= k).mean()),
                "baseline": float((scored["rank_base"] <= k).mean()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ablation and season scores (from the selection runs' JSON)
# ---------------------------------------------------------------------------
def _read_records(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: rerun `python -m src.sequencing.next_pitch --json {path}` "
            "(add --ablate for the ablation)"
        )
    with path.open(encoding="utf-8") as handle:
        return pd.DataFrame(json.load(handle))


def ablation_steps(path: Path = RESEARCH_DIR / "ablation_selection.json") -> pd.DataFrame:
    """Log loss as feature blocks are added, over the selection seasons (row-weighted).

    Returns one row per step with ``step``, ``label``, ``log_loss``, and ``delta`` (the change
    from the step before; the first is the starting point).
    """
    records = _read_records(path)
    rows = []
    for blocks, part in records.groupby("blocks", sort=False):
        weight = part["rows"].to_numpy(dtype=np.float64)
        loss = float(np.average(part["log_loss"].to_numpy(dtype=np.float64), weights=weight))
        rows.append({"blocks": str(blocks), "added": str(blocks).split("+")[-1], "log_loss": loss})
    table = pd.DataFrame(rows)
    table["label"] = table["added"].map(BLOCK_LABELS)
    table["delta"] = table["log_loss"].diff()
    return table


def season_scores(
    connection: duckdb.DuckDBPyConnection,
    path: Path = RESEARCH_DIR / "models_selection.json",
    models: Sequence[str] = ("lightgbm", "rolling_pitcher", "rolling_pitcher_side"),
) -> pd.DataFrame:
    """Log loss by season for the chosen models: selection seasons (JSON) then confirmation."""
    selection = _read_records(path)
    selection = selection[selection["model"].isin(list(models))].assign(period="selection")
    run_id = latest_run_id(connection)
    confirmation = connection.execute(
        "SELECT model, season, rows, log_loss FROM meta.next_pitch_seasons WHERE run_id = ?",
        [run_id],
    ).df()
    confirmation = confirmation[confirmation["model"].isin(list(models))].assign(
        period="confirmation"
    )
    columns = ["model", "season", "rows", "log_loss", "period"]
    table = pd.concat([selection[columns], confirmation[columns]], ignore_index=True)
    return table.sort_values(["model", "season"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# One at-bat, one pitcher's habits, the tunnel plane
# ---------------------------------------------------------------------------
def find_long_at_bat(
    connection: duckdb.DuckDBPyConnection, pitcher: int, season: int, min_pitches: int = 7
) -> tuple[int, int]:
    """``(game_pk, at_bat_number)`` of the pitcher's first at-bat of ``min_pitches`` or more."""
    row = connection.execute(
        "SELECT game_pk, at_bat_number FROM meta.next_pitch_predictions "
        "WHERE pitcher = ? AND season = ? GROUP BY 1, 2 HAVING max(pitch_number) >= ? "
        "ORDER BY game_pk, at_bat_number LIMIT 1",
        [pitcher, season, min_pitches],
    ).fetchone()
    if row is None:
        raise ValueError(f"pitcher {pitcher} has no recorded at-bat of {min_pitches}+ pitches")
    return int(row[0]), int(row[1])


def at_bat_predictions(
    connection: duckdb.DuckDBPyConnection, game_pk: int, at_bat_number: int
) -> pd.DataFrame:
    """The recorded model's class probabilities for each pitch of one at-bat, with the pitch thrown.

    Columns: ``pitch_number``, ``thrown`` (class name), and ``p_<class>`` for every class.
    """
    run_id = latest_run_id(connection)
    columns = ", ".join(["pitch_number", "y", *PROBABILITY_COLUMNS])
    table = connection.execute(
        f"SELECT {columns} FROM meta.next_pitch_predictions "
        "WHERE run_id = ? AND game_pk = ? AND at_bat_number = ? ORDER BY pitch_number",
        [run_id, game_pk, at_bat_number],
    ).df()
    table["thrown"] = np.array(PITCH_CLASSES)[table["y"].to_numpy(dtype=np.int64)]
    return table.drop(columns="y")


def pitcher_transition_table(
    pitches: pd.DataFrame, pitcher: int, min_row: int = 30, min_share: float = 0.03
) -> pd.DataFrame:
    """One pitcher's raw next-pitch shares after each previous class.

    Rows are the previous class and columns the next class, both limited to classes he throws
    at least ``min_share`` of the time; a row with fewer than ``min_row`` pitches is left empty
    rather than drawn from a handful of pitches.
    """
    own = pitches[pitches["pitcher"] == pitcher]
    usage = own["cur_class"].value_counts(normalize=True)
    keep = [name for name in PITCH_CLASSES if usage.get(name, 0.0) >= min_share]
    pairs = own[own["prev1_class"].isin(keep) & own["cur_class"].isin(keep)]
    counts = pd.crosstab(pairs["prev1_class"], pairs["cur_class"]).reindex(
        index=keep, columns=keep, fill_value=0
    )
    totals = counts.sum(axis=1)
    shares = counts.div(totals.replace(0, np.nan), axis=0)
    shares[totals < min_row] = np.nan
    return shares


def tunnel_grid(pitches: pd.DataFrame, bins: int = 8) -> pd.DataFrame:
    """Whiff rate per swing on a grid of release separation by plate separation (quantile bins).

    ``pitches`` carry the pair geometry (:func:`attach_pair_geometry`) and ``cur_swing`` /
    ``cur_whiff``. Returns ``release_bin``, ``plate_bin`` (bin midpoints in feet), ``swings`` and
    ``whiff_rate``.
    """
    frame = pitches.dropna(subset=["release_sep", "plate_sep", "cur_swing", "cur_whiff"])
    frame = frame[frame["cur_swing"].astype(bool)].copy()
    frame["release_bin"] = pd.qcut(frame["release_sep"], bins, duplicates="drop")
    frame["plate_bin"] = pd.qcut(frame["plate_sep"], bins, duplicates="drop")
    grid = frame.groupby(["release_bin", "plate_bin"], observed=True).agg(
        swings=("cur_whiff", "size"), whiff_rate=("cur_whiff", "mean")
    )  # fmt: skip
    grid = grid.reset_index()
    grid["release_bin"] = grid["release_bin"].map(lambda interval: float(interval.mid))
    grid["plate_bin"] = grid["plate_bin"].map(lambda interval: float(interval.mid))
    grid["whiff_rate"] = grid["whiff_rate"].astype(float)
    return grid
