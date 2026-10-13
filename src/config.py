"""Project-wide settings: filesystem locations, resource limits and logging.

Every path is derived from the repository root (the parent of ``src/``), never from
the current working directory, so the pipeline behaves identically whether it is run
from the repo root, a notebook, or an IDE.

Three environment variables tune a run without code changes:

``BASEBALL_N_JOBS``
    CPU parallelism for model search and grader training (default 4; ``-1`` = all
    cores). Kept low by default because the machine is shared with other work.
``BASEBALL_DUCKDB_THREADS``
    DuckDB worker threads (default: DuckDB's own choice). Set to ``1`` for bit-for-bit
    reproducible SQL builds — parallel float aggregation can otherwise round a handful
    of values differently from run to run.
``BASEBALL_WAREHOUSE``
    Alternative warehouse file, e.g. a scratch copy for experiments.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, field_validator

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

N_JOBS_VARIABLE: Final[str] = "BASEBALL_N_JOBS"
DUCKDB_THREADS_VARIABLE: Final[str] = "BASEBALL_DUCKDB_THREADS"
WAREHOUSE_VARIABLE: Final[str] = "BASEBALL_WAREHOUSE"
DEFAULT_N_JOBS: Final[int] = 4


class SettingsError(ValueError):
    """Raised when an environment variable holds a value the pipeline cannot use."""


class ProjectPaths(BaseModel):
    """Every filesystem location the pipeline reads from or writes to."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    project_root: Path
    data_dir: Path
    warehouse_path: Path
    statcast_landing_dir: Path
    retrosheet_raw_dir: Path
    retrosheet_processed_dir: Path
    odds_feed_path: Path
    odds_market_feed_path: Path

    @classmethod
    def for_project_root(
        cls, project_root: Path, warehouse_path: Path | None = None
    ) -> ProjectPaths:
        """Build the standard layout under ``project_root``.

        Args:
            project_root: Repository root directory.
            warehouse_path: Optional replacement for ``data/warehouse.duckdb``.

        Returns:
            The resolved project paths.
        """
        data_dir = project_root / "data"
        return cls(
            project_root=project_root,
            data_dir=data_dir,
            warehouse_path=warehouse_path or data_dir / "warehouse.duckdb",
            statcast_landing_dir=data_dir / "raw" / "statcast",
            retrosheet_raw_dir=data_dir / "raw" / "retrosheet",
            retrosheet_processed_dir=data_dir / "processed" / "retrosheet",
            odds_feed_path=project_root / "mlb-odds-scraper" / "my_data.json",
            odds_market_feed_path=project_root / "mlb-odds-scraper" / "my_data_spread_total.json",
        )


class RuntimeSettings(BaseModel):
    """Resource limits applied to model training and DuckDB."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    n_jobs: int = DEFAULT_N_JOBS
    duckdb_threads: int | None = None

    @field_validator("n_jobs")
    @classmethod
    def _n_jobs_is_positive_or_all_cores(cls, value: int) -> int:
        if value == -1 or value >= 1:
            return value
        raise ValueError("n_jobs must be -1 (all cores) or a positive integer")

    @field_validator("duckdb_threads")
    @classmethod
    def _duckdb_threads_is_positive(cls, value: int | None) -> int | None:
        if value is None or value >= 1:
            return value
        raise ValueError("duckdb_threads must be a positive integer")


class ProjectSettings(BaseModel):
    """Paths plus runtime limits — the single configuration object for a run."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    paths: ProjectPaths
    runtime: RuntimeSettings

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None) -> ProjectSettings:
        """Read settings from environment variables (see the module docstring).

        Args:
            environment: Variables to read; defaults to ``os.environ``.

        Returns:
            Validated project settings.

        Raises:
            SettingsError: If a variable is set to an unusable value.
        """
        variables = os.environ if environment is None else environment
        warehouse_override = variables.get(WAREHOUSE_VARIABLE)
        paths = ProjectPaths.for_project_root(
            PROJECT_ROOT,
            warehouse_path=Path(warehouse_override) if warehouse_override else None,
        )
        configured_n_jobs = _read_integer(variables, N_JOBS_VARIABLE)
        n_jobs = DEFAULT_N_JOBS if configured_n_jobs is None else configured_n_jobs
        duckdb_threads = _read_integer(variables, DUCKDB_THREADS_VARIABLE)
        try:
            runtime = RuntimeSettings(n_jobs=n_jobs, duckdb_threads=duckdb_threads)
        except ValueError as error:
            raise SettingsError(str(error)) from error
        return cls(paths=paths, runtime=runtime)


def _read_integer(variables: Mapping[str, str], name: str) -> int | None:
    raw_value = variables.get(name)
    if raw_value is None or raw_value.strip() == "":
        return None
    try:
        return int(raw_value)
    except ValueError as error:
        raise SettingsError(f"{name} must be an integer, got {raw_value!r}") from error


@cache
def get_settings() -> ProjectSettings:
    """Return the process-wide settings, read from the environment on first use."""
    return ProjectSettings.from_environment()


def get_logger(name: str, *, timestamped: bool = False) -> logging.Logger:
    """Return a logger that writes to the console.

    Pipeline progress lines use a bare message format on stdout so they read like the
    rest of the command output; the Retrosheet ETL keeps its timestamped format on
    stderr because its runs are long and restartable.

    Args:
        name: Logger name, conventionally the module name.
        timestamped: Use the ``time | level | name | message`` format on stderr.

    Returns:
        A configured logger (handlers are attached only once per name).
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    if timestamped:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
    else:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
