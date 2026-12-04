"""A local web server for the dashboards that answers byte-range requests.

Baseball Analysis reads its largest Parquet files (the pitch-level tables, hundreds of MB each) a
piece at a time: hyparquet and DuckDB-WASM ask for byte ranges (``Range: bytes=a-b``) and read
only the columns a chart or query needs. Python's ``http.server`` ignores ``Range`` and sends the
whole file, so the page would download every byte. This server is ``http.server``'s static file
server with single byte ranges added (``206 Partial Content``, ``Accept-Ranges: bytes``, ``416``
for a range past the end) on a threaded server, since DuckDB makes many small requests. A request
for several ranges at once gets the whole file, which HTTP allows.

Every response says ``Cache-Control: no-store``. Python's server sends no caching headers, so a
browser keeps files by its own rule; a cached copy of a whole Parquet file then answered DuckDB's
range check without asking the server, and a rebuilt snapshot or page could be read stale.

    python -m dashboards.serve                 # http://127.0.0.1:8765, serving dashboards/
    python -m dashboards.serve --port 8766
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import sys
from email.utils import formatdate
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import BinaryIO, Final

from dashboards.page_builder import DASHBOARD_DIRECTORY

DEFAULT_PORT: Final[int] = 8765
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
    """``SimpleHTTPRequestHandler`` that answers a single byte range with 206."""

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
    arguments = parser.parse_args(argv)
    handler = partial(RangeRequestHandler, directory=str(DASHBOARD_DIRECTORY))
    with ThreadingHTTPServer((arguments.bind, arguments.port), handler) as server:
        print(f"Serving {DASHBOARD_DIRECTORY} at http://{arguments.bind}:{arguments.port}/")
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
