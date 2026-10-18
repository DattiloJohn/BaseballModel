"""Tests for src/core/http_client.py: the retry policy and the retry loop."""

from __future__ import annotations

import unittest
from unittest import mock

from pydantic import ValidationError

from src.core.http_client import RetryPolicy, with_retries


class TestRetryPolicy(unittest.TestCase):
    def test_exponential_waits_double_and_stop_at_the_cap(self) -> None:
        policy = RetryPolicy(
            attempts=9, first_wait_seconds=1.0, growth="exponential", max_wait_seconds=60.0
        )
        waits = [policy.wait_after(attempt) for attempt in range(1, 9)]
        self.assertEqual(waits, [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0])

    def test_linear_waits_grow_by_the_first_wait(self) -> None:
        policy = RetryPolicy(attempts=4, first_wait_seconds=3.0, growth="linear")
        self.assertEqual([policy.wait_after(attempt) for attempt in (1, 2, 3)], [3.0, 6.0, 9.0])

    def test_a_policy_needs_one_attempt_and_a_positive_wait(self) -> None:
        with self.assertRaises(ValidationError):
            RetryPolicy(attempts=0, first_wait_seconds=1.0, growth="linear")
        with self.assertRaises(ValidationError):
            RetryPolicy(attempts=2, first_wait_seconds=0.0, growth="linear")


class TestWithRetries(unittest.TestCase):
    POLICY = RetryPolicy(attempts=3, first_wait_seconds=1.0, growth="exponential")

    def test_a_success_after_failures_is_returned_with_waits_between(self) -> None:
        outcomes: list[Exception | str] = [OSError("first"), OSError("second"), "body"]
        attempts_seen: list[int] = []

        def operation(attempt: int) -> str:
            attempts_seen.append(attempt)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        sleep = mock.Mock()
        retried = mock.Mock()
        result = with_retries(operation, self.POLICY, (OSError,), on_retry=retried, sleep=sleep)
        self.assertEqual(result, "body")
        self.assertEqual(attempts_seen, [1, 2, 3])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.0, 2.0])
        self.assertEqual([call.args[0] for call in retried.call_args_list], [1, 2])
        self.assertEqual([call.args[2] for call in retried.call_args_list], [1.0, 2.0])

    def test_the_last_error_is_raised_with_no_wait_after_the_last_attempt(self) -> None:
        def operation(attempt: int) -> str:
            raise OSError(f"attempt {attempt}")

        sleep = mock.Mock()
        with self.assertRaisesRegex(OSError, "attempt 3"):
            with_retries(operation, self.POLICY, (OSError,), sleep=sleep)
        self.assertEqual(sleep.call_count, 2)

    def test_an_error_not_worth_retrying_is_raised_at_once(self) -> None:
        calls = mock.Mock(side_effect=KeyError("bad request"))
        sleep = mock.Mock()
        with self.assertRaises(KeyError):
            with_retries(calls, self.POLICY, (OSError,), sleep=sleep)
        self.assertEqual((calls.call_count, sleep.call_count), (1, 0))

    def test_the_default_wait_is_time_sleep_looked_up_at_call_time(self) -> None:
        outcomes: list[Exception | str] = [OSError("first"), "body"]

        def operation(_attempt: int) -> str:
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with mock.patch("time.sleep") as sleep:
            self.assertEqual(with_retries(operation, self.POLICY, (OSError,)), "body")
        sleep.assert_called_once_with(1.0)


if __name__ == "__main__":
    unittest.main()
