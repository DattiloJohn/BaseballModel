"""The model searches this project can run from the shared command.

In plain words: for each question (who wins, how many runs, by how much, how many strikeouts) this
file says which games to learn from and where the result is kept. The models, their settings and
the search are shared code (``sports_core``). Run them with::

    python -m sports_core.run_models BaseballModel
    python -m sports_core.run_models BaseballModel:totals --check

Each search reads the same games and columns as its notebook, so the notebook finds the search
saved here, and the other way round.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, NamedTuple

import duckdb
import pandas as pd
from sklearn.model_selection import train_test_split
from sports_core.model_lists import ModelSpec
from sports_core.model_search import CV_SPLITS
from sports_core.run_models import SearchJob, SearchResult

from src.features import feature_sets
from src.features.data_pipeline import build_game_features
from src.modeling import model_store, reporting
from src.modeling.run_models import (
    SEARCH_SETTINGS,
    SEED,
    ModelSearchResult,
    ProbabilityModel,
    build_model_registry,
    home_win_probability,
    run_all_models,
)
from src.players import bullpen_availability
from src.spreads import spread_features, spread_models, spread_reporting, spread_store
from src.strikeouts import strikeout_features, strikeout_models
from src.totals import total_features, total_models, total_reporting, total_store
from src.warehouse.warehouse import connect

BULLPEN_GROUPS: Final = ("rest", "roster", "available")
STARTER_GROUPS: Final = ("starter_recent", "starter_contact")
TEST_SHARE: Final[float] = 0.4
"""Share of the games, the latest ones, kept aside for testing."""


class Games(NamedTuple):
    """One search's games in time order: all of them, and cut into training and test games."""

    features: pd.DataFrame
    labels: pd.Series[int]
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series[int]
    y_test: pd.Series[int]
    train_medians: pd.Series[float]
    training_seasons: str

    def split(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series[int], pd.Series[int]]:
        """Training and test inputs, then training and test results."""
        return self.x_train, self.x_test, self.y_train, self.y_test


def cut_games(frame: pd.DataFrame, columns: list[str], label: str, season: str) -> Games:
    """Keep the latest 40% of the games for testing; fill gaps with the training medians."""
    features, labels = frame[columns], frame[label]
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=TEST_SHARE, random_state=SEED, shuffle=False
    )
    medians = x_train.median()
    seasons = frame.loc[x_train.index, season]
    return Games(
        features,
        labels,
        x_train.fillna(medians).fillna(0),
        x_test.fillna(medians).fillna(0),
        y_train,
        y_test,
        medians,
        f"{int(seasons.min())}-{int(seasons.max())}",
    )


class _GamesJob[Result: SearchResult](SearchJob[Games, Result]):
    """What the four searches share: a read-only look at the warehouse, and no old result reused."""

    def load(self) -> Games:
        """The games and inputs of the question's notebook."""
        with connect(read_only=True) as connection:
            return self.read(connection)

    @abstractmethod
    def read(self, connection: duckdb.DuckDBPyConnection) -> Games:
        """Read and check the inputs."""

    def saved(self, data: Games) -> Result | None:
        """The search saved for these games, unless it is missing or no longer trusted."""
        try:
            return self.read_saved(data)
        except model_store.ModelLoadError:
            return None

    @abstractmethod
    def read_saved(self, data: Games) -> Result:
        """Read the search saved for these games."""


class WinSearch(_GamesJob[ModelSearchResult]):
    """Who wins? The ``v2`` inputs of ``BaseballModel.ipynb``."""

    question = "Will the home team win?"

    def models(self) -> dict[str, ModelSpec]:
        """Ten kinds of win/lose model."""
        return build_model_registry()

    def read(self, connection: duckdb.DuckDBPyConnection) -> Games:
        """The notebook's ``v2`` model frame and columns."""
        lineups = connection.execute("SELECT * FROM platinum.lineup_features").df()
        lineup_columns = feature_sets.lineup_feature_columns(lineups)
        frame = feature_sets.prepare_model_frame(
            build_game_features(connection=connection).game_features,
            lineups,
            bullpen_features=bullpen_availability.load_game_features(connection),
        )
        feature_set = feature_sets.build_feature_set(
            "v2",
            lineup_columns,
            include_team_strength=True,
            bullpen_groups=BULLPEN_GROUPS,
            player_groups=STARTER_GROUPS,
        )
        from_other_tables = [
            *lineup_columns,
            *(c for g in STARTER_GROUPS for c in feature_sets.PLAYER_GROUP_COLUMNS[g]),
            *(c for g in BULLPEN_GROUPS for c in feature_sets.BULLPEN_GROUP_COLUMNS[g]),
        ]
        feature_sets.require_pre_game_features(
            feature_set, feature_sets.load_allowed_feature_columns(connection), from_other_tables
        )
        return cut_games(
            frame, list(feature_set.columns), feature_sets.LABEL_COLUMN, feature_sets.SEASON_COLUMN
        )

    def search(self, data: Games, models: Mapping[str, ModelSpec]) -> ModelSearchResult:
        """Try every model."""
        return run_all_models(*data.split(), registry=models)

    def path(self, data: Games) -> Path:
        """Where the home-win search of these games is kept."""
        return model_store.search_path(data.features, data.labels)

    def read_saved(self, data: Games) -> ModelSearchResult:
        """The saved home-win search."""
        return model_store.load_search(data.features, data.labels)

    def save(self, data: Games, result: ModelSearchResult) -> None:
        """Save the search, then its winner as a model of its own."""
        model_store.save_search(result, data.features, data.labels)
        winner = result.best_estimator
        assert isinstance(winner, ProbabilityModel)
        fitted = model_store.FittedModel(winner, tuple(data.features.columns), data.train_medians)
        with connect() as connection:
            model_store.save_model(
                connection,
                fitted,
                name=f"v2 {result.best_model_name} (model search winner)",
                training_seasons=data.training_seasons,
                training_rows=len(data.x_train),
                base_rate=result.base_rate,
                holdout=model_store.holdout_metrics(
                    data.y_test, home_win_probability(winner, data.x_test)
                ),
            )

    def scores(self, data: Games, result: ModelSearchResult) -> pd.DataFrame:
        """Every model by its error on the test games."""
        deployed: dict[str, Any] = result.deployed_models
        return reporting.model_leaderboard(deployed, data.x_test, data.y_test)


class TotalSearch(_GamesJob[total_models.TotalSearchResult]):
    """How many runs? The inputs of ``BaseballModelTotal.ipynb``."""

    question = "How many runs will be scored?"

    def models(self) -> dict[str, ModelSpec]:
        """Eight kinds of model for a game's total runs."""
        return total_models.build_total_registry()

    def read(self, connection: duckdb.DuckDBPyConnection) -> Games:
        """The notebook's model frame and columns."""
        inputs = total_features.load_total_inputs(connection)
        v2_columns = feature_sets.build_feature_set(
            "v2",
            feature_sets.lineup_feature_columns(inputs.lineup_features),
            include_team_strength=True,
            bullpen_groups=BULLPEN_GROUPS,
        ).columns
        frame = total_features.prepare_total_frame(inputs)
        feature_set = total_features.build_total_feature_set(v2_columns, list(frame.columns))
        total_features.require_pre_game_total_features(
            feature_set,
            feature_sets.load_allowed_feature_columns(connection),
            total_features.exempt_columns(inputs),
        )
        return cut_games(
            frame,
            list(feature_set.columns),
            total_features.TOTAL_COLUMN,
            feature_sets.SEASON_COLUMN,
        )

    def search(
        self, data: Games, models: Mapping[str, ModelSpec]
    ) -> total_models.TotalSearchResult:
        """Try every model."""
        return total_models.run_total_models(*data.split(), registry=models)

    def path(self, data: Games) -> Path:
        """Where the totals search of these games is kept."""
        return total_models.total_search_path(data.features, data.labels)

    def read_saved(self, data: Games) -> total_models.TotalSearchResult:
        """The saved totals search."""
        return total_models.load_total_search(data.features, data.labels)

    def save(self, data: Games, result: total_models.TotalSearchResult) -> None:
        """Save the search, then its winner as a model of its own."""
        total_models.save_total_search(result, data.features, data.labels)
        fitted = total_store.FittedTotalModel(
            result.best_estimator, tuple(data.features.columns), data.train_medians
        )
        with connect() as connection:
            total_store.save_total_model(
                connection,
                fitted,
                name=f"total {result.best_model_name} (model search winner)",
                training_seasons=data.training_seasons,
                training_rows=len(data.x_train),
                training_mean=result.training_mean,
                holdout=result.test_metrics[result.best_model_name],
            )

    def scores(self, data: Games, result: total_models.TotalSearchResult) -> pd.DataFrame:
        """Every model by its error on the test games."""
        return total_reporting.total_leaderboard(result, *data.split())


class SpreadSearch(_GamesJob[spread_models.SpreadSearchResult]):
    """By how much? The inputs of ``BaseballModelSpread.ipynb``."""

    question = "By how many runs will the home team win?"

    def models(self) -> dict[str, ModelSpec]:
        """Eight kinds of model for the winning margin."""
        return spread_models.build_spread_registry()

    def read(self, connection: duckdb.DuckDBPyConnection) -> Games:
        """The notebook's model frame and columns."""
        inputs = spread_features.load_spread_inputs(connection)
        frame = spread_features.prepare_spread_frame(inputs)
        feature_set = spread_features.build_spread_feature_set(
            spread_features.v2_feature_columns(inputs), spread_features.SPREAD_GROUPS
        )
        spread_features.require_pre_game_spread_features(
            feature_set,
            feature_sets.load_allowed_feature_columns(connection),
            spread_features.exempt_columns(inputs),
        )
        return cut_games(
            frame,
            list(feature_set.columns),
            spread_features.MARGIN_COLUMN,
            feature_sets.SEASON_COLUMN,
        )

    def search(
        self, data: Games, models: Mapping[str, ModelSpec]
    ) -> spread_models.SpreadSearchResult:
        """Try every model."""
        return spread_models.run_spread_models(*data.split(), registry=models)

    def path(self, data: Games) -> Path:
        """Where the spread search of these games is kept."""
        return spread_models.spread_search_path(data.features, data.labels)

    def read_saved(self, data: Games) -> spread_models.SpreadSearchResult:
        """The saved spread search."""
        return spread_models.load_spread_search(data.features, data.labels)

    def save(self, data: Games, result: spread_models.SpreadSearchResult) -> None:
        """Save the search, then its winner as a model of its own."""
        spread_models.save_spread_search(result, data.features, data.labels)
        fitted = spread_store.FittedSpreadModel(
            result.best_estimator, tuple(data.features.columns), data.train_medians
        )
        with connect() as connection:
            spread_store.save_spread_model(
                connection,
                fitted,
                name=f"spread {result.best_model_name} (model search winner)",
                training_seasons=data.training_seasons,
                training_rows=len(data.x_train),
                training_mean=result.training_mean,
                holdout=result.test_metrics[result.best_model_name],
            )

    def scores(self, data: Games, result: spread_models.SpreadSearchResult) -> pd.DataFrame:
        """Every model by its error on the test games."""
        return spread_reporting.spread_leaderboard(result, *data.split())


class StrikeoutSearch(_GamesJob[strikeout_models.StrikeoutSearchResult]):
    """How many strikeouts? The inputs of ``BaseballModelStrikeouts.ipynb``.

    The adopted strikeout model is the two-part one, which that notebook fits and saves; this
    search is its comparison, so its winner is kept inside the saved search only.
    """

    question = "How many strikeouts for the starter?"

    def models(self) -> dict[str, ModelSpec]:
        """Eight kinds of model for a starter's strikeouts."""
        return strikeout_models.build_strikeout_registry()

    def read(self, connection: duckdb.DuckDBPyConnection) -> Games:
        """The notebook's model frame and columns."""
        frame = strikeout_features.prepare_strikeout_frame(
            strikeout_features.load_strikeout_inputs(connection)
        )
        feature_set = strikeout_features.build_strikeout_feature_set()
        strikeout_features.require_pre_game_strikeout_features(
            feature_set, feature_sets.load_allowed_feature_columns(connection)
        )
        return cut_games(
            frame,
            list(feature_set.columns),
            strikeout_features.STRIKEOUT_COLUMN,
            strikeout_features.SEASON_COLUMN,
        )

    def search(
        self, data: Games, models: Mapping[str, ModelSpec]
    ) -> strikeout_models.StrikeoutSearchResult:
        """Try every model."""
        return strikeout_models.run_strikeout_models(*data.split(), registry=models)

    def path(self, data: Games) -> Path:
        """Where the strikeout search of these starts is kept."""
        return strikeout_models.strikeout_search_path(data.features, data.labels)

    def read_saved(self, data: Games) -> strikeout_models.StrikeoutSearchResult:
        """The saved strikeout search."""
        return strikeout_models.load_strikeout_search(data.features, data.labels)

    def save(self, data: Games, result: strikeout_models.StrikeoutSearchResult) -> None:
        """Save the search, with every fitted model in it."""
        strikeout_models.save_strikeout_search(result, data.features, data.labels)

    def scores(self, data: Games, result: strikeout_models.StrikeoutSearchResult) -> pd.DataFrame:
        """Every model by its error on the test starts."""
        return total_reporting.total_leaderboard(result, *data.split())


SEARCHES: Final[dict[str, SearchJob[Any, Any]]] = {
    "win": WinSearch(),
    "totals": TotalSearch(),
    "spread": SpreadSearch(),
    "strikeouts": StrikeoutSearch(),
}
"""Every search ``sports_core.run_models`` can run here, by name."""
CHOICES: Final[dict[str, object]] = {"seed": SEARCH_SETTINGS.seed, "time-ordered folds": CV_SPLITS}
"""Settings all of them share. A test checks these and every model against ``agreed_models.json``."""
