"""Tests for src.modeling.searches: how the games are cut and what counts as already saved."""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sports_core.run_models import list_tried, run_job

from src.modeling import model_store, searches
from src.modeling.run_models import SEARCH_SETTINGS, build_model_registry
from src.spreads.spread_models import build_spread_registry
from src.strikeouts.strikeout_models import build_strikeout_registry
from src.totals.total_models import build_total_registry


@pytest.fixture
def games() -> searches.Games:
    frame = pd.DataFrame(
        {
            "season": [2016] * 5 + [2017] * 5,
            "skill": [1.0, np.nan, 3.0, 5.0, 7.0, 9.0, np.nan, 900.0, 900.0, 900.0],
            "never_known": [np.nan] * 10,
            "won": [0, 1] * 5,
        }
    )
    return searches.cut_games(frame, ["skill", "never_known"], "won", "season")


def test_the_latest_games_are_kept_for_testing(games: searches.Games) -> None:
    assert games.x_train.index.tolist() == [0, 1, 2, 3, 4, 5]
    assert games.x_test.index.tolist() == games.y_test.index.tolist() == [6, 7, 8, 9]
    assert games.training_seasons == "2016-2017"


def test_gaps_are_filled_from_the_training_games_only(games: searches.Games) -> None:
    assert games.x_train.loc[1, "skill"] == games.x_test.loc[6, "skill"] == 5.0
    assert (games.x_test["never_known"] == 0).all()
    assert games.features["skill"].isna().sum() == 2  # saved searches are found by the raw inputs


def test_every_search_uses_its_projects_list() -> None:
    lists = {
        "win": build_model_registry(),
        "totals": build_total_registry(),
        "spread": build_spread_registry(),
        "strikeouts": build_strikeout_registry(),
    }
    assert list(searches.SEARCHES) == list(lists)
    for name, job in searches.SEARCHES.items():
        assert repr(job.models()) == repr(lists[name])


@pytest.mark.parametrize("name", list(searches.SEARCHES))
def test_nothing_saved_yet(name: str, games: searches.Games) -> None:
    # a made-up set of games has no saved search, whatever is on this computer
    job = searches.SEARCHES[name]
    assert job.saved(games) is None
    assert not job.path(games).exists()


def test_the_search_is_saved_before_the_warehouse_is_touched(
    games: searches.Games, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.totals import total_models

    done: list[str] = []

    def locked(**_: object) -> None:
        done.append("warehouse")
        raise OSError("locked")

    def save(*_: object) -> Path:
        done.append("search file")
        return Path("x")

    class Result:
        best_estimator = None
        best_model_name = "Ridge"

    monkeypatch.setattr(total_models, "save_total_search", save)
    monkeypatch.setattr(searches, "connect", locked)
    with pytest.raises(OSError, match="locked"):
        searches.SEARCHES["totals"].save(games, Result())
    assert done == ["search file", "warehouse"]


def test_a_winner_the_warehouse_missed_is_stored_by_the_next_run(
    games: searches.Games, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src.totals import total_models, total_store

    searched: list[object] = []

    def search(*given: object) -> SimpleNamespace:
        searched.append(given)
        return SimpleNamespace(
            best_model_name="Ridge", best_estimator=None, training_mean=9.0,
            test_metrics={"Ridge": None},
        )  # fmt: skip

    def locked(**_: object) -> None:
        raise OSError("locked")

    job = searches.TotalSearch()
    in_tmp = total_models.total_search_path(games.features, games.labels, tmp_path)
    for name, stand_in in {
        "load": lambda: games,
        "path": lambda _: in_tmp,
        "search": search,
        "scores": lambda *_: pd.DataFrame(),
    }.items():
        monkeypatch.setattr(job, name, stand_in)
    for name in ("save_total_search", "load_total_search"):
        kept = partial(getattr(total_models, name), directory=tmp_path)
        monkeypatch.setattr(total_models, name, kept)
    stored: list[object] = []
    monkeypatch.setattr(
        total_store, "save_total_model", lambda *_, **given: stored.append(given["name"])
    )
    monkeypatch.setattr(searches, "connect", locked)
    with pytest.raises(OSError, match="locked"):
        run_job(job, check=False, again=False)
    monkeypatch.setattr(searches, "connect", lambda **_: nullcontext())
    assert run_job(job, check=False, again=False).startswith("finished saving")
    assert run_job(job, check=False, again=False).startswith("already saved")
    assert stored == ["total Ridge (model search winner)"] and len(searched) == 1

    in_tmp.write_bytes(in_tmp.read_bytes()[:-5])  # a damaged file is searched again, not a crash
    assert job.saved(games) is None


def test_an_untrusted_search_is_not_reused(
    games: searches.Games, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: object) -> None:
        raise model_store.ModelLoadError("saved with other library versions")

    monkeypatch.setattr(model_store, "load_search", refuse)
    assert searches.SEARCHES["win"].saved(games) is None


def test_the_models_settings_and_seed_are_the_agreed_ones() -> None:
    # Changed on purpose, or a library now names its settings differently? Copy the new values.
    tried = {name: list_tried(job.models())[:16] for name, job in searches.SEARCHES.items()}
    assert tried == {
        "win": "cde31bf09c0274af",
        "totals": "d3e5272e20fc3065",
        "spread": "590bd780de6b4cf1",
        "strikeouts": "063a2953fe05bcb1",
    }
    assert SEARCH_SETTINGS.seed == 2025
