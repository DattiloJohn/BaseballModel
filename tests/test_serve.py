"""Tests for dashboards/serve.py: byte ranges, whole files and the no-store header."""

from __future__ import annotations

import http.client
import tempfile
import threading
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

from dashboards import serve

CONTENT = bytes(range(256)) * 4  # 1,024 bytes


class TestByteRange(unittest.TestCase):
    def test_closed_open_and_suffix_ranges(self) -> None:
        self.assertEqual(serve.byte_range("bytes=0-9", 100), (0, 9))
        self.assertEqual(serve.byte_range("bytes=90-", 100), (90, 99))
        self.assertEqual(serve.byte_range("bytes=-8", 100), (92, 99))
        self.assertEqual(serve.byte_range("bytes=-500", 100), (0, 99))
        self.assertEqual(serve.byte_range("bytes=95-500", 100), (95, 99))  # cut at the end

    def test_headers_this_server_does_not_answer_mean_the_whole_file(self) -> None:
        for header in ("bytes=0-1,5-6", "items=0-1", "bytes=-", "nonsense"):
            self.assertIsNone(serve.byte_range(header, 100), header)

    def test_a_range_past_the_end_is_unsatisfiable(self) -> None:
        for header in ("bytes=100-", "bytes=150-160", "bytes=9-3", "bytes=-0"):
            with self.assertRaises(ValueError, msg=header):
                serve.byte_range(header, 100)


class TestServer(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "f.parquet").write_bytes(CONTENT)
        handler = partial(serve.RangeRequestHandler, directory=folder.name)
        handler.log_message = lambda *args: None  # type: ignore[attr-defined]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(
        self, method: str, headers: dict[str, str] | None = None, path: str = "/f.parquet"
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1])
        self.addCleanup(connection.close)
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()

    def test_a_range_is_answered_with_206_and_only_its_bytes(self) -> None:
        status, headers, body = self.request("GET", {"Range": "bytes=10-19"})
        self.assertEqual(status, 206)
        self.assertEqual(body, CONTENT[10:20])
        self.assertEqual(headers["Content-Range"], f"bytes 10-19/{len(CONTENT)}")
        self.assertEqual(headers["Content-Length"], "10")

    def test_the_footer_can_be_read_from_the_end(self) -> None:
        status, _, body = self.request("GET", {"Range": "bytes=-8"})
        self.assertEqual((status, body), (206, CONTENT[-8:]))

    def test_head_with_an_open_range_gives_the_size_duckdb_reads(self) -> None:
        status, headers, body = self.request("HEAD", {"Range": "bytes=0-"})
        self.assertEqual(status, 206)
        self.assertEqual(headers["Content-Length"], str(len(CONTENT)))
        self.assertEqual(body, b"")

    def test_no_range_gets_the_whole_file_and_every_answer_says_no_store(self) -> None:
        status, headers, body = self.request("GET")
        self.assertEqual((status, body), (200, CONTENT))
        self.assertEqual(headers["Accept-Ranges"], "bytes")
        self.assertEqual(headers["Cache-Control"], "no-store")

    def test_a_range_past_the_end_is_416(self) -> None:
        status, headers, _ = self.request("GET", {"Range": f"bytes={len(CONTENT)}-"})
        self.assertEqual(status, 416)
        self.assertEqual(headers["Content-Range"], f"bytes */{len(CONTENT)}")

    def test_a_missing_file_is_404_with_or_without_a_range(self) -> None:
        self.assertEqual(self.request("GET", {"Range": "bytes=0-1"}, "/nope.parquet")[0], 404)
        self.assertEqual(self.request("GET", path="/nope.parquet")[0], 404)


if __name__ == "__main__":
    unittest.main()
