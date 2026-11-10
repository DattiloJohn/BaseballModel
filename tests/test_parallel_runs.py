import os
import unittest
from unittest import mock

from src.core.config import N_JOBS_VARIABLE, get_settings
from src.modeling import parallel_runs
from src.modeling.parallel_runs import MATHS_THREAD_VARIABLES, map_single_threaded


def square(value: int) -> int:
    return value * value


def worker_thread_settings(_: int) -> dict[str, str | None]:
    names = (N_JOBS_VARIABLE, *MATHS_THREAD_VARIABLES)
    return {name: os.environ.get(name) for name in names} | {
        "n_jobs": str(get_settings().runtime.n_jobs)
    }


def fail_on_three(value: int) -> int:
    if value == 3:
        raise ValueError("three")
    return value


class TestMapSingleThreaded(unittest.TestCase):
    def test_one_worker_runs_in_this_process_in_order(self) -> None:
        calls: list[int] = []

        def record(value: int) -> int:  # a local function: it could not be sent to a worker
            calls.append(value)
            return -value

        self.assertEqual(list(map_single_threaded(record, [1, 2, 3], workers=1)), [-1, -2, -3])
        self.assertEqual(calls, [1, 2, 3])

    def test_a_single_task_never_starts_a_worker(self) -> None:
        with mock.patch.object(parallel_runs, "ProcessPoolExecutor") as pool:
            self.assertEqual(list(map_single_threaded(square, [4], workers=8)), [16])
        pool.assert_not_called()

    def test_workers_return_results_in_task_order(self) -> None:
        tasks = list(range(12))
        self.assertEqual(
            list(map_single_threaded(square, tasks, workers=3)), [value * value for value in tasks]
        )

    def test_each_worker_gives_its_models_and_maths_libraries_one_thread(self) -> None:
        with mock.patch.dict(os.environ, {N_JOBS_VARIABLE: "4"}):
            settings = list(map_single_threaded(worker_thread_settings, [0, 1], workers=2))
        for seen in settings:
            self.assertEqual(seen["n_jobs"], "1")
            for name in (N_JOBS_VARIABLE, *MATHS_THREAD_VARIABLES):
                self.assertEqual(seen[name], "1", name)

    def test_the_environment_is_put_back_afterwards(self) -> None:
        names = (N_JOBS_VARIABLE, *MATHS_THREAD_VARIABLES)
        with mock.patch.dict(os.environ, {N_JOBS_VARIABLE: "3"}):
            os.environ.pop("OMP_NUM_THREADS", None)
            before = {name: os.environ.get(name) for name in names}
            list(map_single_threaded(square, [1, 2], workers=2))
            self.assertEqual({name: os.environ.get(name) for name in names}, before)

    def test_the_environment_is_put_back_when_a_task_fails(self) -> None:
        with mock.patch.dict(os.environ, {N_JOBS_VARIABLE: "3"}):
            with self.assertRaisesRegex(ValueError, "three"):
                list(map_single_threaded(fail_on_three, [1, 2, 3, 4], workers=2))
            self.assertEqual(os.environ[N_JOBS_VARIABLE], "3")

    def test_a_worker_with_more_than_one_thread_is_refused(self) -> None:
        with (
            mock.patch.object(parallel_runs, "get_settings") as settings,
            self.assertRaisesRegex(RuntimeError, "not 1"),
        ):
            settings.return_value.runtime.n_jobs = 4
            parallel_runs._run_with_one_thread(square, 2)


class TestDefaultWorkers(unittest.TestCase):
    def test_it_is_the_cpu_cap_or_every_core(self) -> None:
        with mock.patch.object(parallel_runs, "get_settings") as settings:
            settings.return_value.runtime.n_jobs = 3
            self.assertEqual(parallel_runs.default_workers(), 3)
            settings.return_value.runtime.n_jobs = -1
            self.assertEqual(parallel_runs.default_workers(), os.cpu_count() or 1)
