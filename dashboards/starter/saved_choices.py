"""Keeps the queries and charts that visitors save on the page.

In plain words: they go into one small file, dashboard_state/dashboard_state.json, so they are still there in
another browser. A damaged file is moved aside, never overwritten.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

STATE_FILE: Final[str] = "dashboard_state.json"
LOCK_FILE: Final[str] = "dashboard_state.lock"
STATE_LOCK: Final[threading.Lock] = threading.Lock()


def storable_text(value: object) -> str:
    """``value`` as the JSON text the store keeps; ``ValueError`` if it cannot be held.

    Refuses a string that is not UTF-8 (a lone surrogate), ``NaN`` and infinities (not JSON), and
    nesting too deep for the JSON module (its ``RecursionError`` is raised as a ``ValueError``).
    """
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
        text.encode("utf-8")
    except RecursionError as error:
        raise ValueError("nested too deeply") from error
    return text


def read_state(directory: Path, *, set_aside_damaged: bool = False) -> dict[str, Any]:
    """The store as ``{"id": str | None, "values": dict}``; empty when there is no usable file.

    A file that is not valid JSON, not ``{"id": str, "values": dict}``, or holding what the store
    could not write itself (see :func:`storable_text`) reads as empty. With
    ``set_aside_damaged`` it is first moved to ``dashboard_state.corrupt-<time>.json`` (the next
    write would otherwise overwrite it).
    """
    path = directory / STATE_FILE
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(stored["id"], str) and isinstance(stored["values"], dict):
            storable_text(stored)
            return {"id": stored["id"], "values": stored["values"]}
    except FileNotFoundError:
        return {"id": None, "values": {}}
    except (ValueError, KeyError, TypeError, RecursionError):  # UnicodeDecodeError is a ValueError
        pass
    if set_aside_damaged:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        with contextlib.suppress(FileNotFoundError):  # another server moved it aside first
            os.replace(path, directory / f"dashboard_state.corrupt-{stamp}.json")
    return {"id": None, "values": {}}


@contextlib.contextmanager
def folder_lock(directory: Path) -> Iterator[None]:
    """Hold an exclusive lock on the store's folder, so servers on other ports take turns."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / LOCK_FILE, "w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def write_state_value(directory: Path, name: str, value: object) -> str:
    """Store one value (``None`` removes it) and return the store's id, made with the file."""
    with STATE_LOCK, folder_lock(directory):
        state = read_state(directory, set_aside_damaged=True)
        state["id"] = state["id"] or uuid.uuid4().hex
        if value is None:
            state["values"].pop(name, None)
        else:
            state["values"][name] = value
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
        ) as file:
            try:
                json.dump(state, file, ensure_ascii=False, indent=1, allow_nan=False)
            except BaseException:
                file.close()
                os.unlink(file.name)  # no half-written file is left behind
                raise
        os.replace(file.name, directory / STATE_FILE)  # a reader never sees half a file
        return str(state["id"])
