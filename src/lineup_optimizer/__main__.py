"""The best batting order of nine hitters, and the models behind it. Read-only on the warehouse.

The order of nine hitters against a starter (names or MLB ids; quote each name)::

    python -m src.lineup_optimizer order --hitters "Name 1" ... "Name 9" --starter "Name" --side away
    # optional: --park "Fenway Park" --date 2026-09-15

Building and checking the models, in this order (``N_JOBS`` processes at most)::

    python -m src.lineup_optimizer spreads
    python -m src.lineup_optimizer pymc --step extra
    python -m src.lineup_optimizer score --seasons 2017 2021 --models static drift
    python -m src.lineup_optimizer score --seasons 2022 2026 --models <the chosen one>
    python -m src.lineup_optimizer shifts
    python -m src.lineup_optimizer engine
    python -m src.lineup_optimizer recovery
    python -m src.lineup_optimizer recovery --worlds 0    # the search against every order
    python -m src.lineup_optimizer backtest --output <file>.parquet
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger
from src.lineup_optimizer import (
    backtest,
    count_rates,
    engine_checks,
    evaluation,
    hitter_model,
    inputs,
    recommend,
    recovery,
    transitions,
)
from src.lineup_optimizer.hitter_model import Spreads
from src.modeling.run_models import N_JOBS, SEED
from src.warehouse.warehouse import connect

logger = get_logger(__name__)

SPREADS_PATH: Final[Path] = Path(__file__).with_name("learned_spreads.json")
SHIFTS_PATH: Final[Path] = Path(__file__).with_name("learned_shifts.json")
SHIFT_SEASONS: Final[tuple[int, int]] = (2017, 2021)
CHECK_SEASONS: Final[range] = range(2022, 2027)
CHECK_LINEUPS: Final[int] = 20
CHECK_CUTOFF: Final[pd.Timestamp] = pd.Timestamp("2026-09-01")
SPREAD_SEASONS: Final[tuple[int, int]] = (2014, 2016)
THIN_HISTORY_PA: Final[int] = 300


class Learned(BaseModel):
    """Everything learned on :data:`SPREAD_SEASONS` and frozen."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    static: dict[str, Spreads]
    drift: dict[str, Spreads]
    strengths: dict[str, dict[str, float]]


def load_learned() -> Learned:
    """The frozen spreads and strengths."""
    return Learned.model_validate_json(SPREADS_PATH.read_text())


def learn(rows: pd.DataFrame) -> Learned:
    """The spreads of both models and the prior strengths of the simple one."""
    rows = rows[rows["counted"] & rows["season"].between(*SPREAD_SEASONS)]
    cells = hitter_model.group_cells(rows)
    wanted = [(drift, step) for drift in (False, True) for step in inputs.STEPS]
    fitted = Parallel(n_jobs=N_JOBS)(
        delayed(hitter_model.learn_spreads)(cells, step, drift) for drift, step in wanted
    )
    found = dict(zip(wanted, fitted, strict=True))
    histories = {player: count_rates.daily_counts(rows, player) for player in count_rates.ROLES}
    return Learned(
        static={step: found[False, step] for step in inputs.STEPS},
        drift={step: found[True, step] for step in inputs.STEPS},
        strengths=count_rates.fit_strengths(histories),
    )


def score(
    rows: pd.DataFrame, seasons: tuple[int, int], models: list[str], learned: Learned
) -> pd.DataFrame:
    """Per scored plate appearance: each method's log loss, with the game, season and history size."""
    rows = evaluation.with_cutoffs(rows)
    scored = rows[rows["season"].between(*seasons)].reset_index(drop=True)
    chances, triple = evaluation.count_methods(rows, scored, learned.strengths)
    wanted = range(seasons[0], seasons[1] + 1)
    for model in models:
        steps = evaluation.model_steps(
            rows, wanted, getattr(learned, model), model == "drift", N_JOBS
        )
        chances[model] = inputs.outcome_probabilities(steps, triple)
    outcome = scored["outcome"].to_numpy(np.int64)
    losses = scored[["game_pk", "season", "batter_id", "outcome"]].copy()
    losses["prior_pa"] = evaluation.prior_pa(rows, scored)
    for method, values in chances.items():
        losses[method] = evaluation.log_loss(values, outcome)
        for code, name in enumerate(inputs.OUTCOMES):
            losses[f"{method}_{name}"] = values[:, code].astype(np.float32)
    return losses


def report(losses: pd.DataFrame, models: list[str]) -> None:
    """Print the comparisons, by season and by size of the hitter's history."""
    methods = ["existing", "existing_daily", "simple", *models]
    print((losses.groupby("season")[methods].mean()).round(5).to_string())
    pairs = [(method, "existing") for method in methods[1:]]
    pairs += [(model, other) for model in models for other in ("existing_daily", "simple")]
    if len(models) == 2:
        pairs.append((models[1], models[0]))
    thin = losses["prior_pa"] < THIN_HISTORY_PA
    for label, part in (("all", losses), ("thin", losses[thin]), ("thick", losses[~thin])):
        for method, against in pairs:
            print(label, evaluation.compare(part, method, against))


def interval_coverage(
    rows: pd.DataFrame, seasons: tuple[int, int], model: str, learned: Learned
) -> pd.DataFrame:
    """Coverage of the 80% intervals per season and step, from fits before opening day."""
    rows = evaluation.with_cutoffs(rows)
    table = {}
    for season in range(seasons[0], seasons[1] + 1):
        scored = rows[rows["season"] == season]
        past = hitter_model.window(rows, scored["day"].min(), evaluation.WINDOW_YEARS[model])
        fits = hitter_model.fit_all(
            hitter_model.group_cells(past), getattr(learned, model), model == "drift", inputs.STEPS
        )
        table[season] = evaluation.coverage(evaluation.season_ranks(fits, scored))
    return pd.DataFrame(table).T


def learn_shifts(learned: Learned) -> engine_checks.Shifts:
    """The engine's shifts, from the hitter model's monthly predictions of :data:`SHIFT_SEASONS`."""
    rows = evaluation.with_cutoffs(load(SHIFT_SEASONS[1]))
    seasons = range(SHIFT_SEASONS[0], SHIFT_SEASONS[1] + 1)
    steps = evaluation.model_steps(rows, seasons, learned.drift, drift=True, jobs=N_JOBS)
    return engine_checks.learn_shifts(
        rows[rows["season"].isin(seasons)], steps, load_plays(*SHIFT_SEASONS)
    )


def save_shifts(learned: Learned) -> None:
    """Learn and save the engine's shifts."""
    found = learn_shifts(learned)
    text = json.dumps({"state": found.state.tolist(), "order": found.order.tolist()})
    SHIFTS_PATH.write_text(text + "\n")


def september(learned: Learned) -> recovery.September:
    """The five years before :data:`CHECK_CUTOFF`, the model fitted to them, and later lineups."""
    rows = load(CHECK_CUTOFF.year)
    past = hitter_model.window(rows, CHECK_CUTOFF, evaluation.WINDOW_YEARS["drift"])
    cells = hitter_model.group_cells(past)
    return recovery.September(
        cells=cells,
        fits=hitter_model.fit_all(cells, learned.drift, True, inputs.STEPS),
        lineups=recovery.real_lineups(rows, CHECK_CUTOFF, set(cells["batter_id"])),
    )


def check_lineups(learned: Learned) -> evaluation.Floats:
    """Outcome chances of :data:`CHECK_LINEUPS` real starting nines after the cutoff."""
    month = september(learned)
    return np.stack(
        [
            engine_checks.lineup_chances(
                month.fits, nine, bool(nine["throws_left"].iloc[0]), recovery.TRIPLE_SHARE
            )
            for nine in month.lineups[:CHECK_LINEUPS]
        ]
    )


def load_shifts() -> engine_checks.Shifts:
    """The frozen shifts."""
    saved = json.loads(SHIFTS_PATH.read_text())
    return engine_checks.Shifts(np.array(saved["state"]), np.array(saved["order"]))


def study_recovery(learned: Learned, worlds: int, seed: int, output: Path | None) -> None:
    """Run and print the recovery study, or with no ``worlds`` check the search on all orders."""
    season = CHECK_CUTOFF.year
    plays = load_plays(season - engine_checks.MEASURE_YEARS, season - 1)
    rules = engine_checks.season_rules(plays, season, load_shifts())
    month = september(learned)
    if not worlds:
        print(recovery.search_gaps(month, rules).round(6).to_string())
        return
    results = recovery.run_worlds(month, learned.drift, rules, worlds, seed)
    if output:
        results.to_parquet(output)
    print(recovery.summary(results).round(5).to_string())
    print(recovery.readings(results).round(4).to_string())


def check_engine(learned: Learned) -> None:
    """Print the three checks of the run engine."""
    shifts = load_shifts()
    plays = load_plays(CHECK_SEASONS[0] - engine_checks.MEASURE_YEARS, CHECK_SEASONS[-1])
    expectancy = engine_checks.run_expectancy(plays, CHECK_SEASONS, shifts)
    print(expectancy.round(3).to_string(index=False))
    weighted, passes = engine_checks.expectancy_passes(expectancy)
    print(f"weighted error {weighted:.4f}, passes {passes}")

    connection = connect(read_only=True)
    try:
        visitors = connection.execute(
            engine_checks.visitor_runs_sql(), [CHECK_SEASONS[0], CHECK_SEASONS[-1]]
        ).df()
    finally:
        connection.close()
    totals = engine_checks.game_runs(plays, visitors, CHECK_SEASONS, shifts)
    print(totals.head(13).round(3).T.to_string())
    print("mean runs", totals.mul(totals.index, axis=0).sum().round(3).to_dict())

    recent = plays[plays["season"] >= CHECK_SEASONS[-1] - engine_checks.MEASURE_YEARS]
    recent = recent[recent["season"] < CHECK_SEASONS[-1]]
    rules = engine_checks.season_rules(plays, CHECK_SEASONS[-1], shifts)
    compared = engine_checks.simulation_check(check_lineups(learned), rules, recent)
    print(compared.round(4).to_string())
    print(f"largest gap {compared['z'].abs().max():.2f} standard errors")
    print(f"chi-square chance {engine_checks.chi_square_chance(compared['z']):.3f}")


def backtest_games(learned: Learned, lineups: int) -> pd.DataFrame:
    """The backtest on ``lineups`` random team-games a month."""
    first, last = CHECK_SEASONS[0], CHECK_SEASONS[-1]
    connection = connect(read_only=True)
    try:
        rows = evaluation.with_cutoffs(
            inputs.load_plate_appearances(
                connection, first - evaluation.WINDOW_YEARS["drift"], last
            )
        )
        games = backtest.load_lineups(connection, rows, first, last)
    finally:
        connection.close()
    plays, shifts = load_plays(first - engine_checks.MEASURE_YEARS, last), load_shifts()
    rules = {season: engine_checks.season_rules(plays, season, shifts) for season in CHECK_SEASONS}
    spreads = {"static": learned.static, "drift": learned.drift}
    return backtest.run_backtest(rows, games, spreads, rules, lineups)


def report_backtest(results: pd.DataFrame) -> None:
    """Print the backtest's tables."""
    counted = backtest.scored(results)
    print(f"{len(counted)} of {len(results)} lineups count")
    print(backtest.summary(counted).round(4).to_string(index=False))
    print(backtest.by_group(counted, "season").round(4).to_string())
    print("every lineup")
    print(backtest.summary(results).round(4).to_string(index=False))


def load_plays(first: int, last: int) -> pd.DataFrame:
    """:func:`transitions.load_plays` on its own read-only connection."""
    connection = connect(read_only=True)
    try:
        return transitions.load_plays(connection, first, last)
    finally:
        connection.close()


def best_order(matchup: recommend.Matchup, learned: Learned) -> recommend.Recommendation:
    """The recommendation for ``matchup``, from games before its day."""
    season, years = matchup.day.year, evaluation.WINDOW_YEARS["drift"]
    connection = connect(read_only=True)
    try:
        names = recommend.load_names(connection, season - years, season)
        players = recommend.find_players(matchup, names)
        rows = inputs.load_plate_appearances(connection, season - years, season)
        plays = transitions.load_plays(connection, season - engine_checks.MEASURE_YEARS, season - 1)
    finally:
        connection.close()
    past = hitter_model.window(rows, pd.Timestamp(matchup.day), years)
    nine = recommend.lineup_rows(past, players, matchup.at_home, season)
    draws = recommend.chance_draws(hitter_model.group_cells(past), nine, learned.drift)
    rules = engine_checks.season_rules(plays, season, load_shifts())
    found = recommend.recommend(draws, nine, rules)
    return recommend.add_players(found, names, past)


def load(last_season: int) -> pd.DataFrame:
    """Plate appearances from the longest window of the first scored season on."""
    connection: duckdb.DuckDBPyConnection = connect(read_only=True)
    try:
        return inputs.load_plate_appearances(connection, 2012, last_season)
    finally:
        connection.close()


def learn_or_sample(step: str | None) -> None:
    """Learn and save the spreads, or sample one ``step`` with PyMC."""
    rows = load(SPREAD_SEASONS[1])
    if step is None:
        SPREADS_PATH.write_text(learn(rows).model_dump_json(indent=2) + "\n")
        return
    from src.lineup_optimizer import pymc_check

    rows = rows[rows["counted"] & rows["season"].between(*SPREAD_SEASONS)]
    for spread in pymc_check.sample_spreads(hitter_model.group_cells(rows), step):
        print(spread, "healthy" if spread.healthy() else "NOT HEALTHY")


def read_matchup(arguments: argparse.Namespace) -> recommend.Matchup:
    """The matchup entered on the command line."""
    return recommend.Matchup(
        hitters=tuple(arguments.hitters),
        starter=arguments.starter,
        at_home=arguments.side == "home",
        park=arguments.park,
        day=arguments.date,
    )


def print_order(
    arguments: argparse.Namespace, learned: Learned, parser: argparse.ArgumentParser
) -> None:
    """Print the best order, or what is wrong with the names entered."""
    try:
        matchup = read_matchup(arguments)
        print(recommend.describe(best_order(matchup, learned), matchup))
    except ValueError as problem:
        parser.error(str(problem))


def build_parser() -> argparse.ArgumentParser:
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("spreads", "shifts", "engine"):
        commands.add_parser(name)
    order = commands.add_parser("order")
    order.add_argument("--hitters", nargs="+", required=True, help="nine names or MLB ids")
    order.add_argument("--starter", required=True, help="the opposing starter")
    order.add_argument("--side", choices=["home", "away"], required=True, help="your team's side")
    order.add_argument("--park", help="left out: an average park")
    order.add_argument("--date", type=date.fromisoformat, default=date.today())
    games = commands.add_parser("backtest")
    games.add_argument("--lineups", type=int, default=backtest.LINEUPS_A_MONTH, help="a month")
    games.add_argument("--output", type=Path, required=True)
    study = commands.add_parser("recovery")
    study.add_argument("--worlds", type=int, default=recovery.WORLDS)
    study.add_argument("--seed", type=int, default=SEED)
    study.add_argument("--output", type=Path)
    commands.add_parser("pymc").add_argument("--step", choices=inputs.STEPS, required=True)
    for name in ("score", "coverage"):
        command = commands.add_parser(name)
        command.add_argument("--seasons", type=int, nargs=2, required=True)
        command.add_argument("--models", nargs="+", choices=["static", "drift"], required=True)
        command.add_argument("--output", type=Path)
    return parser


def main() -> None:
    """Run one command."""
    parser = build_parser()
    arguments = parser.parse_args()
    if arguments.command in ("spreads", "pymc"):
        learn_or_sample(getattr(arguments, "step", None))
        return
    learned = load_learned()
    if arguments.command == "order":
        print_order(arguments, learned, parser)
        return
    if arguments.command == "shifts":
        save_shifts(learned)
        return
    if arguments.command == "backtest":
        results = backtest_games(learned, arguments.lineups)
        results.to_parquet(arguments.output)
        report_backtest(results)
        return
    if arguments.command == "engine":
        check_engine(learned)
        return
    if arguments.command == "recovery":
        study_recovery(learned, arguments.worlds, arguments.seed, arguments.output)
        return
    seasons = (arguments.seasons[0], arguments.seasons[1])
    rows = load(seasons[1])
    if arguments.command == "coverage":
        for model in arguments.models:
            print(model)
            print(interval_coverage(rows, seasons, model, learned).round(3).to_string())
        return
    losses = score(rows, seasons, arguments.models, learned)
    if arguments.output:
        losses.to_parquet(arguments.output)
    report(losses, arguments.models)


if __name__ == "__main__":
    main()
