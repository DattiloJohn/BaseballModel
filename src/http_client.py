"""Shared download plumbing: retrying a request, and what the code needs from a response.

:func:`with_retries` runs a request again after a failure, waiting as a :class:`RetryPolicy`
says; every downloader (MLB Stats API, Retrosheet, Baseball Savant, The Odds API) uses it.

Functions that download take a ``get`` callable (``requests.get`` by default). Typing it as
returning ``requests.Response`` would force every test fake to be a real response; the
protocols below name only the members the code reads, which ``requests.Response`` also satisfies.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class RetryPolicy(BaseModel):
    """How many times to try a request and how long to wait between failed tries."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    attempts: int = Field(ge=1)
    """Tries in all, the first included."""
    first_wait_seconds: float = Field(gt=0)
    """The wait after the first failed try."""
    growth: Literal["exponential", "linear"]
    """``exponential`` doubles the wait after each failure; ``linear`` adds the first wait."""
    max_wait_seconds: float | None = None
    """The longest single wait (no limit when None)."""

    def wait_after(self, failed_attempt: int) -> float:
        """Seconds to wait after the ``failed_attempt``-th try (1 is the first) failed."""
        if self.growth == "exponential":
            wait = self.first_wait_seconds * float(2 ** (failed_attempt - 1))
        else:
            wait = self.first_wait_seconds * failed_attempt
        return wait if self.max_wait_seconds is None else min(wait, self.max_wait_seconds)


RetryCallback = Callable[[int, Exception, float], None]
"""Called before each wait with the failed attempt's number, its error and the wait in seconds."""


def with_retries[Result](
    operation: Callable[[int], Result],
    policy: RetryPolicy,
    retry_on: tuple[type[Exception], ...],
    *,
    on_retry: RetryCallback | None = None,
    sleep: Callable[[float], None] | None = None,
) -> Result:
    """Run ``operation`` until it succeeds or ``policy.attempts`` tries have failed.

    Args:
        operation: The request; it receives the attempt number (1 is the first).
        policy: How many tries and how long to wait between them.
        retry_on: The errors worth another try; any other error is raised at once.
        on_retry: Called before each wait (for logging).
        sleep: The wait itself (``time.sleep`` when None, looked up at call time so a test can
            patch it).

    Raises:
        Exception: The last attempt's error, when every attempt failed. There is no wait after
            the last attempt.
    """
    for attempt in range(1, policy.attempts + 1):
        try:
            return operation(attempt)
        except retry_on as error:
            if attempt == policy.attempts:
                raise
            wait = policy.wait_after(attempt)
            if on_retry is not None:
                on_retry(attempt, error, wait)
            (sleep or time.sleep)(wait)
    raise AssertionError("unreachable: the last attempt either returns or raises")


class JsonResponse(Protocol):
    """A response whose status can be checked and whose body is JSON."""

    def json(self) -> Any:
        """The body decoded from JSON."""
        ...

    def raise_for_status(self) -> None:
        """Raise when the status is an HTTP error (4xx or 5xx)."""
        ...


class StatusResponse(JsonResponse, Protocol):
    """A JSON response whose status code, text and headers are also read."""

    @property
    def status_code(self) -> int:
        """The HTTP status code."""
        ...

    @property
    def text(self) -> str:
        """The body as text."""
        ...

    @property
    def headers(self) -> Mapping[str, str]:
        """The response headers."""
        ...


JsonGetter = Callable[..., JsonResponse]
"""``requests.get`` or a stand-in: ``get(url, params=..., timeout=...)`` returning a JSON response."""
StatusGetter = Callable[..., StatusResponse]
"""A getter whose responses' status codes, text and headers are read as well."""
