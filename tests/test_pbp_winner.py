"""The play-by-play-only winner model, on a small synthetic league."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.pbp_winner import model
from src.pbp_winner.features import (
    FEATURES,
    SETTINGS,
    UPCOMING_GAME_PK,
    UpcomingGame,
    build_features,
)

TEAMS = {1: "Alphas", 2: "Bravos", 3: "Charlies", 4: "Deltas"}
EVENTS = ("single", "double", "home_run", "walk", "strikeout", "field_out")
OUTS = ("strikeout", "field_out")
STARTER_BATTERS, RELIEF_BATTERS = 6, 3
GAMES_PER_SEASON = 12
CUT_GAME = 20


def starter_of(team: int, game: int) -> int:
    """Two starters per team, taking turns."""
    return 100 * team + (game % 2)


def league(seed: int = 3) -> dict[str, pd.DataFrame]:
    """Two seasons of two games a day, with a starter and a reliever on each side."""
    rng = np.random.default_rng(seed)
    games, plays, events, runners = [], [], [], []
    for number in range(2 * GAMES_PER_SEASON * 2):
        season = 2023 + number // (2 * GAMES_PER_SEASON)
        day = (number % (2 * GAMES_PER_SEASON)) // 2
        start = datetime(season, 6, 1, 13) + timedelta(days=day)
        order = [1, 2, 3, 4] if day % 2 == 0 else [2, 3, 4, 1]
        home, away = order[2 * (number % 2)], order[2 * (number % 2) + 1]
        game_pk = 1000 + number
        games.append(
            {"game_pk": game_pk, "game_date": start, "local_date": start.date(), "season": season,
             "home_team_id": home, "away_team_id": away, "home_team": TEAMS[home]}
        )  # fmt: skip
        score = {True: 0, False: 0}  # keyed by "is the top of the inning"
        at_bat = 0
        for top, pitching in ((True, home), (False, away)):
            for turn in range(STARTER_BATTERS + RELIEF_BATTERS):
                pitcher = (
                    starter_of(pitching, number) if turn < STARTER_BATTERS else 100 * pitching + 9
                )
                event = str(rng.choice(EVENTS))
                scored = event == "home_run"
                score[top] += scored
                plays.append(
                    {"game_pk": game_pk, "at_bat_index": at_bat, "is_top_inning": top,
                     "pitcher_id": pitcher, "pitcher_name": f"Pitcher {pitcher}",
                     "event_type": event, "away_score": score[True], "home_score": score[False]}
                )  # fmt: skip
                events.append(
                    {"game_pk": game_pk, "at_bat_index": at_bat, "event_index": 0,
                     "event_type": None, "is_pitch": True, "replaced_player_id": None}
                )  # fmt: skip
                runners.append(
                    {"game_pk": game_pk, "at_bat_index": at_bat, "is_out": event in OUTS,
                     "out_number": 1 if event in OUTS else None, "is_scoring_event": scored,
                     "responsible_pitcher_id": pitcher if scored else None}
                )  # fmt: skip
                at_bat += 1
    return {
        "silver.games": pd.DataFrame(games),
        "silver.finished_later": pd.DataFrame({"game_pk": pd.Series([], dtype="int64")}),
        "bronze.mlb_pbp_plays": pd.DataFrame(plays),
        "bronze.mlb_pbp_events": pd.DataFrame(events).astype(
            {"event_type": "string", "replaced_player_id": "Int64"}
        ),
        "bronze.mlb_pbp_runners": pd.DataFrame(runners).astype(
            {"out_number": "Int64", "responsible_pitcher_id": "Int64"}
        ),
    }


def warehouse(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("CREATE SCHEMA bronze; CREATE SCHEMA silver")
    for name, frame in tables.items():
        connection.register("incoming", frame)
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM incoming")
        connection.unregister("incoming")
    return connection


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    return league()


@pytest.fixture
def connection(tables: dict[str, pd.DataFrame]) -> Iterator[duckdb.DuckDBPyConnection]:
    with warehouse(tables) as opened:
        yield opened


def values(frame: pd.DataFrame, game_pks: list[int]) -> pd.DataFrame:
    return frame.set_index("game_pk").loc[game_pks, list(FEATURES)].astype(float)


def scrambled(tables: dict[str, pd.DataFrame], games: list[int]) -> dict[str, pd.DataFrame]:
    """Different results for ``games``; the pitchers stay."""
    plays = tables["bronze.mlb_pbp_plays"].copy()
    changed = plays["game_pk"].isin(games)
    plays.loc[changed, "event_type"] = "home_run"
    plays.loc[changed, ["home_score", "away_score"]] = [17, 0]
    runners = tables["bronze.mlb_pbp_runners"].copy()
    runners.loc[runners["game_pk"].isin(games), "is_out"] = True
    runners.loc[runners["game_pk"].isin(games), "out_number"] = 2
    return tables | {"bronze.mlb_pbp_plays": plays, "bronze.mlb_pbp_runners": runners}


def test_no_feature_sees_its_own_or_a_later_result(tables: dict[str, pd.DataFrame]) -> None:
    cut_pk = 1000 + CUT_GAME
    full = build_features(warehouse(tables))
    other = build_features(
        warehouse(
            scrambled(tables, [pk for pk in tables["silver.games"]["game_pk"] if pk >= cut_pk])
        )
    )
    cut_start = full.set_index("game_pk").loc[cut_pk, "game_start"]
    known = full.loc[full["game_start"] <= cut_start, "game_pk"].tolist()
    later = full.loc[full["game_start"] > cut_start, "game_pk"].tolist()
    pd.testing.assert_frame_equal(values(full, known), values(other, known))
    assert not values(full, later).equals(values(other, later))


def test_predicting_from_truncated_data_equals_the_backtest(
    tables: dict[str, pd.DataFrame],
) -> None:
    cut_pk = 1000 + CUT_GAME
    full = build_features(warehouse(tables))
    game = full.set_index("game_pk").loc[cut_pk]
    earlier = set(full.loc[full["game_start"] < game["game_start"], "game_pk"])
    truncated = {
        name: frame[frame["game_pk"].isin(earlier)] if name.startswith("bronze") else frame
        for name, frame in tables.items()
    }
    upcoming = UpcomingGame(
        game_start=game["game_start"].to_pydatetime(),
        home_team_id=int(game["home_team_id"]),
        away_team_id=int(game["away_team_id"]),
        home_starter_id=starter_of(int(game["home_team_id"]), CUT_GAME),
        away_starter_id=starter_of(int(game["away_team_id"]), CUT_GAME),
    )
    predicted = build_features(warehouse(truncated), upcoming=upcoming)
    row = predicted[predicted["game_pk"] == UPCOMING_GAME_PK].assign(game_pk=cut_pk)
    pd.testing.assert_frame_equal(values(full, [cut_pk]), values(row, [cut_pk]))
    assert row["home_win"].isna().all()


@pytest.mark.parametrize("flagged", [True, False])
def test_a_game_finished_later_enters_no_history(
    tables: dict[str, pd.DataFrame], flagged: bool
) -> None:
    """Its results move later games only when it is not flagged."""
    suspended = 1000 + CUT_GAME
    if flagged:
        tables = tables | {"silver.finished_later": pd.DataFrame({"game_pk": [suspended]})}
    full = build_features(warehouse(tables))
    other = build_features(warehouse(scrambled(tables, [suspended])))
    games = full["game_pk"].tolist()
    assert values(full, games).equals(values(other, games)) is flagged


def test_first_game_values_are_the_priors(connection: duckdb.DuckDBPyConnection) -> None:
    first = build_features(connection).iloc[0]
    assert first["bat_woba_diff"] == 0
    assert first["sp_rest_days_diff"] == 0
    assert first["bp_recent_load_diff"] == 0


def test_starter_woba_is_his_earlier_batters_shrunk_to_the_league(
    tables: dict[str, pd.DataFrame], connection: duckdb.DuckDBPyConnection
) -> None:
    build_features(connection)
    pitcher = starter_of(1, 0)
    plays = tables["bronze.mlb_pbp_plays"]
    first_start = plays[(plays["pitcher_id"] == pitcher) & (plays["game_pk"] == 1000)]
    points = first_start["event_type"].map(
        {"walk": 69, "single": 89, "double": 127, "home_run": 210}
    )
    expected = (points.fillna(0).sum() + SETTINGS.league_woba * 100 * 300) / (6 + 300) / 100
    second = connection.execute(
        """SELECT f.sp_woba FROM pbp_starter_features f
           JOIN pbp_pitcher_games g USING (game_pk, home_pitching)
           WHERE g.pitcher_id = ? AND g.is_starter ORDER BY g.game_start LIMIT 1 OFFSET 1""",
        [pitcher],
    ).fetchone()
    assert second is not None
    assert second[0] == pytest.approx(expected)


@pytest.mark.parametrize(("pitches_first", "expected_replaced"), [(True, True), (False, False)])
def test_the_starter_is_whoever_threw_first(
    tables: dict[str, pd.DataFrame], pitches_first: bool, expected_replaced: bool
) -> None:
    announced = 555
    events = tables["bronze.mlb_pbp_events"]
    substitution = pd.DataFrame(
        {"game_pk": [1000], "at_bat_index": [0], "event_index": [1 if pitches_first else -1],
         "event_type": ["pitching_substitution"], "is_pitch": [False],
         "replaced_player_id": [announced]}
    ).astype({"event_type": "string", "replaced_player_id": "Int64"})  # fmt: skip
    changed = tables | {"bronze.mlb_pbp_events": pd.concat([events, substitution])}
    opened = warehouse(changed)
    build_features(opened)
    starter = opened.execute(
        "SELECT pitcher_id FROM pbp_starters WHERE game_pk = 1000 AND home_pitching"
    ).fetchone()
    assert starter is not None
    assert (starter[0] == announced) is expected_replaced


def test_labels_drop_ties_unplayed_games_and_sealed_seasons() -> None:
    frame = pd.DataFrame(
        {"season": [2024, 2024, 2025], "home_win": [1.0, np.nan, 0.0], "game_pk": [1, 2, 3]}
    )
    assert model.labelled_games(frame)["game_pk"].tolist() == [1]


def test_the_model_is_chosen_on_the_selection_seasons_only() -> None:
    outcomes = [1, 0, 1, 0]
    predictions = pd.DataFrame(
        {"season": [2017, 2017, 2023, 2023], "home_win": outcomes, "home_rate": 0.5, "elo": 0.5}
    )
    for name in model.CANDIDATES:
        # Wrong in 2017 and perfect in 2023, so looking at 2023 would pick it.
        predictions[name] = [0.4, 0.6, 1.0, 0.0]
    predictions["boosted_stumps"] = [0.8, 0.2, 0.0, 1.0]
    assert model.choose_model(predictions) == "boosted_stumps"


def test_fit_and_predict_an_unplayed_game(connection: duckdb.DuckDBPyConnection) -> None:
    games = model.labelled_games(build_features(connection))
    predictions = model.walk_forward(games)
    assert set(predictions["season"]) == {2024}
    fitted = model.fit_final(games, "logistic_c0.01")
    upcoming = UpcomingGame(
        game_start=datetime(2025, 4, 1, 19),
        home_team_id=1,
        away_team_id=2,
        home_starter_id=100,
        away_starter_id=200,
    )
    assert 0 < model.predict_game(connection, upcoming, fitted) < 1


def test_names_resolve_to_one_team_and_pitcher(connection: duckdb.DuckDBPyConnection) -> None:
    assert model.resolve_team(connection, "bravo") == 2
    assert model.resolve_pitcher(connection, "pitcher 101") == 101
    assert model.resolve_pitcher(connection, "101") == 101
    with pytest.raises(LookupError):
        model.resolve_team(connection, "a")
    with pytest.raises(LookupError):
        model.resolve_pitcher(connection, "Nobody")
