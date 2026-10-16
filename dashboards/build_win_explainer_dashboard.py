"""Compute the win-explainer results and build ``win_explainer_dashboard.html``.

Reads the warehouse through ``src.win_explainer`` (read-only), embeds the results in
``win_explainer_template.html`` and writes one self-contained page:

* **One game**: any game's margin as its largest pieces, from the winner's side.
* **All games**: how much of the margin's variation each piece carries.
* **Improvement finder**: for each piece, how well the model's pre-game inputs predict it,
  how well its own lag-1 history does, and what the history would add. Run against both input
  sets: the adopted V2 baseline and V2 plus the player groups.
* **Model misses**: which pieces account for what the recorded walk-forward run did not see
  coming.

Everything on the page describes finished games. Nothing here is a model input, and the
finder is a screen with plain linear models, not the pre-registered adoption test.

    python -m dashboards.build_win_explainer_dashboard            # compute and build (~1 minute)
    python -m dashboards.build_win_explainer_dashboard --reuse    # rebuild the page from the data
"""

from __future__ import annotations

import argparse
import datetime
import json
import warnings
from pathlib import Path
from typing import Any, Final

import duckdb
import numpy as np
import pandas as pd

from dashboards.build_feature_power_dashboard import clean, table_exists
from src import model_experiments as me
from src import win_explainer as we
from src.warehouse import connect

HERE = Path(__file__).parent
TEMPLATE = HERE / "win_explainer_template.html"
OUTPUT = HERE / "win_explainer_dashboard.html"
DATA_FILE = HERE / "win_explainer_data.json"

BASELINE_RUN_ID: Final[str] = "cdbae570196a48fba78acc2a798d0cf9"
"""The recorded walk-forward run of the adopted V2 model. Pinned by id: a later run saved
under the same name must not change what this page calls the model."""
RUNS_SCALE: Final[int] = 100
"""Per-game pieces are stored as whole hundredths of a run to keep the page small."""
EPOCH: Final[datetime.date] = datetime.date(2016, 1, 1)
BASE_NAMES: Final[tuple[str, ...]] = (
    "empty",
    "1st",
    "2nd",
    "1st 2nd",
    "3rd",
    "1st 3rd",
    "2nd 3rd",
    "loaded",
)
"""Run-expectancy rows in the order of the warehouse's base code (1 first, 2 second, 4 third)."""
HOME_WIN: Final[str] = "home_win"
PROBABILITY_RANGE: Final[tuple[float, float]] = (0.01, 0.99)
"""A linear model of the 0/1 label can stray outside (0, 1); its predictions are kept here."""
INPUT_SETS: Final[tuple[tuple[str, str], ...]] = (
    ("baseline", "V2 baseline"),
    ("player", "V2 + player groups"),
)


def counterpart(name: str) -> str:
    """The piece ``name`` becomes when a game is seen from the other team's side."""
    if name.startswith("hit_"):
        return "pit_" + name.removeprefix("hit_")
    if name.startswith("pit_"):
        return "hit_" + name.removeprefix("pit_")
    return name


def piece_rows() -> list[dict[str, Any]]:
    """Every piece's label, group, nature and definition, with its counterpart's position."""
    names = list(we.PIECE_NAMES)
    return [
        {
            "name": piece.name,
            "group": piece.group,
            "label": piece.label,
            "nature": piece.nature,
            "definition": piece.definition,
            "swap": names.index(counterpart(piece.name)),
        }
        for piece in we.PIECES
    ]


def encode_games(pieces: pd.DataFrame, probability: pd.Series[float]) -> dict[str, Any]:
    """Every game, column by column, for the page's game picker.

    Team and starter names are stored once and referred to by position; dates are days since
    :data:`EPOCH`; pieces are hundredths of a run from the home side, 24 per game in
    :data:`src.win_explainer.PIECE_NAMES` order; ``probability`` is the model's home-win
    probability in thousandths, where the recorded run has one.
    """
    teams = sorted(set(pieces["home_team"]) | set(pieces["away_team"]))
    starters = sorted(
        set(pieces["home_starter"].fillna("")) | set(pieces["away_starter"].fillna(""))
    )
    team_index = {name: position for position, name in enumerate(teams)}
    starter_index = {name: position for position, name in enumerate(starters)}
    days = (pd.to_datetime(pieces["local_date"]) - pd.Timestamp(EPOCH)).dt.days
    known = probability.reindex(pieces.index)
    values = np.rint(pieces[list(we.PIECE_NAMES)].to_numpy(float) * RUNS_SCALE).astype(int)
    return {
        "epoch": EPOCH.isoformat(),
        "scale": RUNS_SCALE,
        "teams": teams,
        "starters": starters,
        "pk": [int(value) for value in pieces.index],
        "season": [int(value) for value in pieces["season"]],
        "day": [int(value) for value in days],
        "home": [team_index[name] for name in pieces["home_team"]],
        "away": [team_index[name] for name in pieces["away_team"]],
        "home_score": [int(value) for value in pieces["home_score"]],
        "away_score": [int(value) for value in pieces["away_score"]],
        "home_starter": [starter_index[name] for name in pieces["home_starter"].fillna("")],
        "away_starter": [starter_index[name] for name in pieces["away_starter"].fillna("")],
        "probability": [None if pd.isna(p) else round(float(p) * 1000) for p in known],
        "values": values.ravel().tolist(),
    }


def importance_rows(pieces: pd.DataFrame) -> list[dict[str, Any]]:
    """:func:`src.win_explainer.importance` as one record per piece."""
    table = we.importance(pieces)
    return [
        {"name": name, **{column: clean(table.loc[name, column]) for column in table.columns}}
        for name in table.index
    ]


def finder_set(
    inputs: pd.DataFrame, histories: pd.DataFrame, targets: pd.DataFrame, data: me.ExperimentData
) -> dict[str, Any]:
    """How well one input set predicts every piece, the margin and the winner.

    Each target is predicted three times, season by season from earlier seasons only: from the
    inputs, from the histories, and from both.

    Args:
        inputs: The model's pre-game inputs, one row per game.
        histories: :func:`src.win_explainer.history_features` for the same games.
        targets: The play pieces, ``margin`` and :data:`HOME_WIN`, aligned to ``inputs``.
        data: The model frame the rows come from (seasons, dates, labels, game ids).

    Returns:
        ``pieces`` (one record per play piece), ``margin`` (the same R² figures for the margin
        itself), ``totals`` (the shares summed over the pieces) and ``win`` (the Brier
        screen). R² figures are out-of-sample; shares are parts of the margin's out-of-sample
        variation.
    """
    seasons, dates = data.seasons, data.dates
    base, reference = we.walk_forward_ridge(inputs, targets, seasons)
    history, _ = we.walk_forward_ridge(histories, targets, seasons)
    both, _ = we.walk_forward_ridge(pd.concat([inputs, histories], axis=1), targets, seasons)
    scores = pd.DataFrame(
        {
            "r2_inputs": we.out_of_sample_r2(targets, base, reference),
            "r2_history": we.out_of_sample_r2(targets, history, reference),
            "r2_both": we.out_of_sample_r2(targets, both, reference),
        }
    )
    gain = we.paired_gain(targets, base, both, reference, dates).add_prefix("gain_")
    scored = base.notna().all(axis=1)
    play = list(we.PLAY_PIECES)
    truth, expected = targets.loc[scored, play], reference.loc[scored, play]
    margin, margin_reference = targets.loc[scored, we.MARGIN], reference.loc[scored, we.MARGIN]
    with_inputs, with_both = base.loc[scored, play], both.loc[scored, play]
    shares = pd.DataFrame(
        {
            "share": we.margin_share(truth, expected, margin, margin_reference),
            "anticipated": we.margin_share(with_inputs, expected, margin, margin_reference),
            "anticipated_both": we.margin_share(with_both, expected, margin, margin_reference),
        }
    )
    extra = we.margin_share_gain(
        with_inputs, with_both, margin, margin_reference, dates[scored]
    ).add_prefix("extra_")
    rows = []
    for name in play:
        record = {"name": name}
        for frame in (shares, scores, gain, extra):
            record.update({column: clean(frame.loc[name, column]) for column in frame.columns})
        rows.append(record)
    margin_row = {column: clean(scores.loc[we.MARGIN, column]) for column in scores.columns}
    margin_row.update({column: clean(gain.loc[we.MARGIN, column]) for column in gain.columns})
    return {
        "inputs": int(inputs.shape[1]),
        "games": int(scored.sum()),
        "pieces": rows,
        "margin": margin_row,
        "totals": {column: clean(shares[column].sum()) for column in shares.columns},
        "win": win_screen(base[HOME_WIN], both[HOME_WIN], data),
    }


def win_screen(
    base: pd.Series[float], candidate: pd.Series[float], data: me.ExperimentData
) -> dict[str, dict[str, Any]]:
    """Walk-forward Brier of two sets of home-win predictions, scored as experiments are.

    The predictions are a linear model of the home-win label (the same ridge as the pieces),
    kept inside :data:`PROBABILITY_RANGE`. Scoring is the project's protocol
    (:func:`src.model_experiments.score_experiment`): June to September, the selection and
    confirmation periods, a day-block interval and the adoption rule. It screens the
    histories as a block; it is not the registered test.
    """

    def scored(probability: pd.Series[float]) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "label": data.labels,
                "probability": probability.clip(*PROBABILITY_RANGE),
                "date": data.dates,
                "season": data.seasons,
            }
        )
        return frame.set_index(data.game_ids.to_numpy()).dropna(subset=["probability"])

    baseline = scored(base)
    base_scores = me.score_experiment(baseline, baseline)
    results: dict[str, dict[str, Any]] = {}
    for period, result in me.score_experiment(scored(candidate), baseline).items():
        results[period] = {
            "games": result.games,
            "brier_inputs": clean(base_scores[period].brier),
            "brier_both": clean(result.brier),
            "difference": clean(result.brier_difference),
            "ci_low": clean(result.ci_low),
            "ci_high": clean(result.ci_high),
            "seasons_improved": result.seasons_improved,
            "seasons": result.seasons,
            "meets_rule": result.meets_rule,
        }
    return results


def finder(
    connection: duckdb.DuckDBPyConnection, pieces: pd.DataFrame, histories: pd.DataFrame
) -> dict[str, Any]:
    """The improvement finder for both input sets, on the model frame's games."""
    data = me.v2_data(connection, False, extra_columns=me.PLAYER_FAMILY.columns)
    player = [column for column in me.PLAYER_FAMILY.columns if column in data.features.columns]
    bookkeeping = {*player, *me.BOOKKEEPING_COLUMNS}
    baseline = [column for column in data.features.columns if column not in bookkeeping]
    columns = {"baseline": baseline, "player": [*baseline, *player]}
    game_ids = data.game_ids.to_numpy()
    targets = (
        pieces.loc[game_ids, [*we.PLAY_PIECES, we.MARGIN]]
        .astype(float)
        .set_axis(data.features.index, axis=0)
    )
    targets[HOME_WIN] = data.labels.astype(float)
    aligned = histories.reindex(game_ids).set_axis(data.features.index, axis=0)
    sets = []
    for key, label in INPUT_SETS:
        result = finder_set(data.features[columns[key]], aligned, targets, data)
        result.update({"key": key, "label": label})
        sets.append(result)
        print(f"finder: {label} done", flush=True)
    seasons = sorted(int(season) for season in data.seasons.unique())
    return {
        "sets": sets,
        "games": len(data.features),
        "first_season": seasons[0],
        "scored_seasons": seasons[1:],
        "histories": len(aligned.columns),
        "windows": we.WINDOWS.model_dump(),
    }


def recorded_probabilities(
    connection: duckdb.DuckDBPyConnection,
) -> tuple[str, pd.Series[float]] | None:
    """The pinned run's name and its home-win probabilities by ``game_pk``, if it is recorded."""
    if not table_exists(connection, "meta", "model_runs"):
        return None
    row = connection.execute(
        "SELECT name FROM meta.model_runs WHERE run_id = ?", [BASELINE_RUN_ID]
    ).fetchone()
    if row is None:
        return None
    predictions = connection.execute(
        "SELECT game_pk, probability FROM meta.model_run_predictions WHERE run_id = ?",
        [BASELINE_RUN_ID],
    ).df()
    return str(row[0]), predictions.set_index("game_pk")["probability"]


def misses(pieces: pd.DataFrame, run: str, probability: pd.Series[float]) -> dict[str, Any]:
    """Which pieces account for what the recorded run did not see coming."""
    table = we.surprise_shares(pieces, probability)
    return {
        "run": run,
        "games": int(pieces.index.isin(probability.dropna().index).sum()),
        "rows": [
            {
                "name": name,
                "surprise_share": clean(table.loc[name, "surprise_share"]),
                "variance_share": clean(table.loc[name, "variance_share"]),
            }
            for name in table.index
        ],
    }


def reference_tables(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Each season's run expectancy and event values: the numbers the pieces are built on."""
    expectancy = connection.execute(we.run_expectancy_sql()).df()
    events = connection.execute(we.event_value_sql()).df()
    return {
        "bases": list(BASE_NAMES),
        "run_expectancy": {
            str(season): [
                [
                    clean(rows.set_index(["bases", "outs"])["expected_runs"].get((base, outs)))
                    for outs in range(3)
                ]
                for base in range(8)
            ]
            for season, rows in expectancy.groupby("season")
        },
        "event_values": {
            str(season): {
                str(outcome): clean(value)
                for outcome, value in zip(rows["outcome"], rows["event_value"], strict=True)
            }
            for season, rows in events.groupby("season")
        },
    }


def compute() -> dict[str, Any]:
    """Compute every number the page shows, from the warehouse."""
    warnings.filterwarnings("ignore")
    with connect(read_only=True) as connection:
        team_games, games = we.load_team_games(connection), we.load_games(connection)
        pieces = we.game_pieces(team_games, games)
        worst = we.check_identity(pieces)
        print(f"{len(pieces):,} games split into pieces; largest gap {worst:.1e} runs", flush=True)
        recorded = recorded_probabilities(connection)
        probability = recorded[1] if recorded else pd.Series(dtype=float)
        histories = we.history_features(team_games, games)
        data: dict[str, Any] = {
            "built": datetime.date.today().isoformat(),
            "pieces": piece_rows(),
            "kpi": {
                "games": len(pieces),
                "seasons": sorted(int(season) for season in pieces["season"].unique()),
                "largest_gap": clean(worst),
                "untracked_games": int((pieces["untracked"].abs() > 1e-9).sum()),
                "home_win_share": clean((pieces[we.MARGIN] > 0).mean()),
                "mean_margin": clean(pieces[we.MARGIN].mean()),
                "margin_sd": clean(pieces[we.MARGIN].std()),
            },
            "games": encode_games(pieces, probability),
            "importance": importance_rows(pieces),
            "finder": finder(connection, pieces, histories),
            "misses": misses(pieces, recorded[0], probability) if recorded else None,
            "reference": reference_tables(connection),
        }
    return data


def build(data: dict[str, Any]) -> None:
    """Write the page from the template and the computed data."""
    page = TEMPLATE.read_text(encoding="utf-8").replace(
        "__DATA__", json.dumps(data, separators=(",", ":"))
    )
    OUTPUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUTPUT} ({len(page) // 1024} KB)")


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="rebuild the page from the saved data")
    arguments = parser.parse_args()
    if arguments.reuse:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    else:
        data = compute()
        DATA_FILE.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    build(data)


if __name__ == "__main__":
    main()
