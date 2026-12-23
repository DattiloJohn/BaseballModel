"""Downloads that try again after a failure (shared code, kept in ``sports_core.downloads``)."""

from __future__ import annotations

from sports_core.downloads import (
    JsonGetter,
    JsonResponse,
    RetryCallback,
    RetryPolicy,
    StatusGetter,
    StatusResponse,
    with_retries,
)

__all__ = [
    "JsonGetter",
    "JsonResponse",
    "RetryCallback",
    "RetryPolicy",
    "StatusGetter",
    "StatusResponse",
    "with_retries",
]
