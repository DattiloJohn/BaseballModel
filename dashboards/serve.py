"""A local web server for the dashboards that answers byte-range requests.

Baseball Analysis reads its largest Parquet files (the pitch-level tables, hundreds of MB each) a
piece at a time: hyparquet and DuckDB-WASM ask for byte ranges (``Range: bytes=a-b``) and read
only the columns a chart or query needs. Python's ``http.server`` ignores ``Range`` and sends the
whole file, so the page would download every byte. This server is ``http.server``'s static file
server with single byte ranges added (``206 Partial Content``, ``Accept-Ranges: bytes``, ``416``
for a range past the end) on a threaded server, since DuckDB makes many small requests. A request
for several ranges at once gets the whole file, which HTTP allows.

It also keeps the page's shared choices (``/__state__``): Baseball Analysis's saved queries and
the statistics added to its percentile cards are written to one JSON file
(``data/dashboard_state/dashboard_state.json`` by default), so every server and port the page is
opened on sees the same lists, where the browser's own storage belongs to one address. ``GET
/__state__`` returns ``{"id": ..., "values": {...}}``; ``PUT /__state__/<name>`` stores one value
(names in ``STATE_NAMES``) and returns the store's id, which is made with the file. A request
from another web page (an ``Origin`` other than this server) is refused.

Every response says ``Cache-Control: no-store``. Python's server sends no caching headers, so a
browser keeps files by its own rule; a cached copy of a whole Parquet file then answered DuckDB's
range check without asking the server, and a rebuilt snapshot or page could be read stale.

    python -m dashboards.serve                 # http://127.0.0.1:8765, serving dashboards/
    python -m dashboards.serve --port 8766
    python -m dashboards.serve --state-dir /tmp/state  # another store, for trying things out
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
import threading
import uuid
from email.utils import formatdate
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO, Final

from dashboards.page_builder import DASHBOARD_DIRECTORY
from src.core.config import get_settings

DEFAULT_PORT: Final[int] = 8765
RANGE_PATTERN: Final[re.Pattern[str]] = re.compile(r"bytes=(\d*)-(\d*)")
STATE_PATH: Final[str] = "/__state__"
STATE_FILE: Final[str] = "dashboard_state.json"
STATE_NAMES: Final[frozenset[str]] = frozenset({"saved-queries", "card-statistics"})
MAX_STATE_BYTES: Final[int] = 5_000_000
STATE_LOCK: Final[threading.Lock] = threading.Lock()  # one writer at a time on a threaded server


def default_state_directory() -> Path:
    """Where the shared choices are kept: ``data/dashboard_state`` (gitignored with ``data/``)."""
    return get_settings().paths.data_dir / "dashboard_state"


def read_state(directory: Path) -> dict[str, Any]:
    """The store as ``{"id": str | None, "values": dict}``; empty when there is no file yet."""
    try:
        stored = json.loads((directory / STATE_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"id": None, "values": {}}
    return {"id": stored["id"], "values": stored["values"]}


def write_state_value(directory: Path, name: str, value: object) -> str:
    """Store one value (``None`` removes it) and return the store's id, made with the file."""
    with STATE_LOCK:
        state = read_state(directory)
        state["id"] = state["id"] or uuid.uuid4().hex
        if value is None:
            state["values"].pop(name, None)
        else:
            state["values"][name] = value
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, suffix=".tmp", delete=False
        ) as file:
            json.dump(state, file, ensure_ascii=False, indent=1)
        os.replace(file.name, directory / STATE_FILE)  # a reader never sees half a file
        return str(state["id"])


def byte_range(header: str, size: int) -> tuple[int, int] | None:
    """The inclusive ``(first, last)`` bytes a single-range ``Range`` header asks for.

    ``None`` when the header is not one byte range this server answers (several ranges, another
    unit, or malformed): the whole file is sent then. Raises ``ValueError`` for a range that
    starts past the end of a file of ``size`` bytes (answered with 416).
    """
    match = RANGE_PATTERN.fullmatch(header.strip())
    if match is None:
        return None
    first, last = match.groups()
    if not first and not last:
        return None
    if not first:  # the last N bytes
        length = int(last)
        if length == 0:
            raise ValueError("empty suffix range")
        return max(size - length, 0), size - 1
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    if start >= size or (last and int(last) < start):
        raise ValueError(f"range {header!r} outside {size} bytes")
    return start, end


_INVALID: Final[object] = object()  # a body that was refused (its error is already sent)


class LimitedReader:
    """The next ``remaining`` bytes of an open file, for ``copyfile``; closes the file."""

    def __init__(self, file: BinaryIO, remaining: int) -> None:
        """Read from ``file``'s current position."""
        self.file = file
        self.remaining = remaining

    def read(self, size: int = -1) -> bytes:
        """Up to ``size`` bytes, never past the range."""
        if self.remaining <= 0:
            return b""
        wanted = self.remaining if size < 0 else min(size, self.remaining)
        data = self.file.read(wanted)
        self.remaining -= len(data)
        return data

    def close(self) -> None:
        """Close the file."""
        self.file.close()


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """``SimpleHTTPRequestHandler`` that answers a single byte range with 206, and the store.

    Without a ``state_dir`` the store is not offered (``/__state__`` is 404).
    """

    def __init__(self, *args: Any, state_dir: Path | None = None, **kwargs: Any) -> None:
        """Set the store's folder before the base class handles the request."""
        self.state_dir = state_dir
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        """The store, or a file."""
        if self.path.split("?")[0] == STATE_PATH:
            self.answer_state_get()
        else:
            super().do_GET()

    def do_PUT(self) -> None:
        """Store one value: ``PUT /__state__/<name>`` with a JSON body."""
        name = self.path.split("?")[0].removeprefix(STATE_PATH + "/")
        if not self.path.startswith(STATE_PATH + "/") or name not in STATE_NAMES:
            self.send_error(HTTPStatus.NOT_FOUND, "No such stored value")
            return
        if self.state_dir is None or not self.same_origin():
            self.send_error(HTTPStatus.FORBIDDEN if self.state_dir else HTTPStatus.NOT_FOUND)
            return
        value = self.read_json_body()
        if value is not _INVALID:
            self.send_json({"id": write_state_value(self.state_dir, name, value)})

    def answer_state_get(self) -> None:
        """``{"id", "values"}`` to a page of this server."""
        if self.state_dir is None:
            self.send_error(HTTPStatus.NOT_FOUND, "This server keeps no store")
        elif not self.same_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
        else:
            self.send_json(read_state(self.state_dir))

    def same_origin(self) -> bool:
        """Whether the request comes from this server's own pages (or names no origin)."""
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host', '')}"

    def read_json_body(self) -> object:
        """The request's JSON body, or ``_INVALID`` once an error has been sent."""
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_error(HTTPStatus.LENGTH_REQUIRED)
            return _INVALID
        if length > MAX_STATE_BYTES:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return _INVALID
        try:
            return json.loads(self.rfile.read(length))
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST, "The body is not JSON")
            return _INVALID

    def send_json(self, payload: object) -> None:
        """A 200 JSON answer."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        """Say that byte ranges are accepted, and that nothing is to be cached."""
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_head(self) -> BinaryIO | LimitedReader | None:  # type: ignore[override]
        """The whole file as ``http.server`` sends it, or the asked-for range of it."""
        header = self.headers.get("Range")
        path = self.translate_path(self.path)
        if header is None or not os.path.isfile(path):
            return super().send_head()
        try:
            file = open(path, "rb")  # noqa: SIM115 (closed by copyfile's caller)
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None
        stat = os.fstat(file.fileno())
        try:
            asked = byte_range(header, stat.st_size)
        except ValueError:
            file.close()
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{stat.st_size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if asked is None:
            file.close()
            return super().send_head()
        start, end = asked
        file.seek(start)
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{stat.st_size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Last-Modified", formatdate(stat.st_mtime, usegmt=True))
        self.end_headers()
        return LimitedReader(file, end - start + 1)


def main(argv: list[str] | None = None) -> int:
    """Serve ``dashboards/`` until interrupted."""
    parser = argparse.ArgumentParser(description="Serve the dashboards with byte-range support")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument(
        "--state-dir", type=Path, default=None, help="where saved queries and card statistics live"
    )
    arguments = parser.parse_args(argv)
    state_dir = arguments.state_dir or default_state_directory()
    handler = partial(RangeRequestHandler, directory=str(DASHBOARD_DIRECTORY), state_dir=state_dir)
    with ThreadingHTTPServer((arguments.bind, arguments.port), handler) as server:
        print(f"Serving {DASHBOARD_DIRECTORY} at http://{arguments.bind}:{arguments.port}/")
        print(f"Saved queries and card statistics: {state_dir / STATE_FILE}")
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
