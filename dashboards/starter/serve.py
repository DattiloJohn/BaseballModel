"""Shows the dashboard on this computer. START_HERE.md has the exact command.

In plain words: it makes the page available at an address that only this computer can open. It can send a
piece of a large file instead of all of it, and it keeps the queries and charts saved on the page.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from email.utils import formatdate
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO, Final

from .export_tables import PARQUET_FOLDER, SNAPSHOT_FILE
from .saved_choices import read_state, storable_text, write_state_value
from .settings import DASHBOARD_FOLDER, SHORT_NAME, load_settings

THIS_COMPUTER: Final[str] = "127.0.0.1"
PAGE_NAME: Final[str] = f"{SHORT_NAME}_dashboard.html"
SHOWN: Final[frozenset[str]] = frozenset({PAGE_NAME, PARQUET_FOLDER, SNAPSHOT_FILE.name})
"""All that the page needs from this folder; a request for anything else is refused."""
STATE_FOLDER: Final[Path] = DASHBOARD_FOLDER / "dashboard_state"
STATE_PATH: Final[str] = "/__state__"
STATE_NAMES: Final[frozenset[str]] = frozenset({"saved-queries", "saved-charts"})
MAX_STATE_BYTES: Final[int] = 5_000_000
RANGE_PATTERN: Final[re.Pattern[str]] = re.compile(r"bytes=(\d*)-(\d*)")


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


class DashboardHandler(SimpleHTTPRequestHandler):
    """Answers the page: its files, a piece of a file, and the saved queries and charts."""

    def __init__(self, *args: Any, state_folder: Path = STATE_FOLDER, **kwargs: Any) -> None:
        """Set the saved choices' folder before the base class handles the request."""
        self.state_folder = state_folder
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        """The saved choices, or a file. The bare address goes to the page."""
        if self.path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", f"/{PAGE_NAME}")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path.split("?")[0] == STATE_PATH:
            self.answer_state_get()
        else:
            super().do_GET()

    def do_PUT(self) -> None:
        """Store one value: ``PUT /__state__/<name>`` with a JSON body."""
        name = self.path.split("?")[0].removeprefix(STATE_PATH + "/")
        if not self.path.startswith(STATE_PATH + "/") or name not in STATE_NAMES:
            self.send_error(HTTPStatus.NOT_FOUND, "No such stored value")
            return
        if not self.same_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        value = self.read_json_body()
        if value is _INVALID:
            return
        try:
            stored_id = write_state_value(self.state_folder, name, value)
        except (ValueError, RecursionError):  # nested just under the limit: the writer's encoder is
            self.send_error(HTTPStatus.BAD_REQUEST, "The body is not JSON the store can hold")
            return  # stricter than the check's, and the store is left as it was
        self.send_json({"id": stored_id})

    def answer_state_get(self) -> None:
        """``{"id", "values"}`` to a page of this server."""
        if not self.same_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
        else:
            self.send_json(read_state(self.state_folder))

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
        if length < 0:
            self.send_error(HTTPStatus.BAD_REQUEST, "Content-Length must not be negative")
            return _INVALID
        if length > MAX_STATE_BYTES:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return _INVALID
        try:
            value = json.loads(self.rfile.read(length))
            storable_text(value)
        except (ValueError, RecursionError):  # not JSON, or not storable (surrogate, NaN, depth)
            self.send_error(HTTPStatus.BAD_REQUEST, "The body is not JSON the store can hold")
            return _INVALID
        return value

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
        if not SHOWN.intersection(Path(path).relative_to(self.directory).parts[:1]):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None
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


def main() -> int:
    """Show the page until Control-C is pressed."""
    if not (DASHBOARD_FOLDER / PAGE_NAME).exists():
        raise SystemExit("There is no page yet. Run the full build first.")
    port = load_settings().port
    handler = partial(DashboardHandler, directory=str(DASHBOARD_FOLDER))
    try:
        server = ThreadingHTTPServer((THIS_COMPUTER, port), handler)
    except OSError as error:
        raise SystemExit(
            f"Port {port} is in use. Is the dashboard already open? "
            "Otherwise choose another port in settings.toml."
        ) from error
    with server, contextlib.suppress(KeyboardInterrupt):
        print(f"Open http://{THIS_COMPUTER}:{port}/", flush=True)
        print("Press Control-C here to stop.", flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
