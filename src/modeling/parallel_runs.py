"""Run independent model fits in several processes without going over the CPU cap.

In plain words: runs several calculations at once without slowing the computer down for everything
else.

A walk-forward fit normally gives its boosters ``BASEBALL_N_JOBS`` threads. Scoring many
candidates one after another that way leaves most of the allowance idle between the threaded
parts, so :func:`map_single_threaded` instead starts up to ``BASEBALL_N_JOBS`` worker processes
and gives each model **one** thread (and the maths libraries one thread each): the same
number of busy cores, and close to twice the candidates per minute once the workers have
loaded their data (a totals test takes 11.5 s alone with four threads and 23 s in one of four
workers, so four finish in 23 s instead of 46 s).

The predictions do not depend on the thread count: the totals, spread and strikeout
walk-forwards are bit-identical with one thread and with four, and an 11-test totals run
gave identical scores serially and in four workers (checked 2026-11-10).
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Final

from src.core.config import N_JOBS_VARIABLE, get_settings

MATHS_THREAD_VARIABLES: Final[tuple[str, ...]] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
)
"""Thread counts of the linear-algebra libraries, read when a process first loads them. Left
alone, each worker's library takes several cores and the workers together pass the cap."""


def default_workers() -> int:
    """The CPU cap (``BASEBALL_N_JOBS``), or every core when it is -1."""
    n_jobs = get_settings().runtime.n_jobs
    return (os.cpu_count() or 1) if n_jobs == -1 else n_jobs


def _run_with_one_thread[Task, Result](function: Callable[[Task], Result], task: Task) -> Result:
    """Run ``function`` in a worker, after checking that the worker's models get one thread."""
    n_jobs = get_settings().runtime.n_jobs
    if n_jobs != 1:
        raise RuntimeError(
            f"a worker process has {N_JOBS_VARIABLE}={n_jobs}, not 1: "
            "its models would use more cores than the cap allows"
        )
    return function(task)


def map_single_threaded[Task, Result](
    function: Callable[[Task], Result], tasks: Sequence[Task], workers: int
) -> Iterator[Result]:
    """``function(task)`` for every task, in task order, each yielded as soon as it is ready.

    With one worker (or one task) the tasks run in this process, with its usual thread count.
    Otherwise they run in ``min(workers, len(tasks))`` freshly started processes whose models
    get one thread each. A worker imports the project anew, so ``function`` must be a
    module-level function and a task plain data; anything expensive that every task of a
    worker shares (the loaded frame, the fitted baseline) belongs in a module-level cache
    that ``function`` fills on first use.

    Args:
        function: A picklable, module-level function.
        tasks: Its arguments, one per call.
        workers: The most processes to run at once.

    Raises:
        RuntimeError: If a worker did not start with one thread per model.
    """
    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield function(task)
        return
    single_thread = dict.fromkeys((N_JOBS_VARIABLE, *MATHS_THREAD_VARIABLES), "1")
    previous = {name: os.environ.get(name) for name in single_thread}
    os.environ.update(single_thread)  # each worker reads these as it starts
    try:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            yield from executor.map(partial(_run_with_one_thread, function), tasks)
    finally:
        for name, value in previous.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
