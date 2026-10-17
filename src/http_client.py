"""What the HTTP-fetching code needs from a response, so tests can pass a small fake.

Functions that download take a ``get`` callable (``requests.get`` by default). Typing it as
returning ``requests.Response`` would force every test fake to be a real response; these
protocols name only the members the code reads, which ``requests.Response`` also satisfies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol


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
