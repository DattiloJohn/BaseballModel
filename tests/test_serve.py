"""Tests for dashboards/serve.py: byte ranges, whole files and the no-store header."""

from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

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
    state_dir: Path | None = None

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "f.parquet").write_bytes(CONTENT)
        self.folder = Path(folder.name)
        state_dir = self.folder / "state" if self.state_dir is None else self.state_dir
        handler = partial(serve.RangeRequestHandler, directory=folder.name, state_dir=state_dir)
        handler.log_message = lambda *args: None  # type: ignore[attr-defined]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(
        self,
        method: str,
        headers: dict[str, str] | None = None,
        path: str = "/f.parquet",
        body: bytes | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1])
        self.addCleanup(connection.close)
        connection.request(method, path, body=body, headers=headers or {})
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


class TestStore(TestServer):
    def put(self, name: str, value: object, headers: dict[str, str] | None = None) -> int:
        body = json.dumps(value).encode()
        return self.request("PUT", headers or {}, f"/__state__/{name}", body)[0]

    def get(self) -> dict[str, Any]:
        status, _, body = self.request("GET", path="/__state__")
        self.assertEqual(status, 200)
        return dict(json.loads(body))

    def test_an_empty_store_has_no_id_and_no_values(self) -> None:
        self.assertEqual(self.get(), {"id": None, "values": {}})

    def test_values_round_trip_and_the_id_stays_with_the_file(self) -> None:
        queries = [{"name": "ü", "sql": "SELECT 1", "at": "2026-12-02T00:00:00Z"}]
        self.assertEqual(self.put("saved-queries", queries), 200)
        first = self.get()
        self.assertEqual(first["values"], {"saved-queries": queries})
        self.assertEqual(self.put("card-statistics", {"extras": ["xBA"]}), 200)
        second = self.get()
        self.assertEqual(second["id"], first["id"])
        self.assertEqual(len(second["values"]), 2)
        self.assertEqual(self.put("saved-queries", None), 200)  # null removes it
        self.assertNotIn("saved-queries", self.get()["values"])
        self.assertFalse(list((self.folder / "state").glob("*.tmp")))

    def test_unknown_names_bad_bodies_and_other_sites_are_refused(self) -> None:
        self.assertEqual(self.put("anything", []), 404)
        bad = self.request("PUT", {}, "/__state__/saved-queries", b"{not json")
        self.assertEqual(bad[0], 400)
        too_big = {"Content-Length": str(serve.MAX_STATE_BYTES + 1)}  # refused before it is read
        status = self.request("PUT", too_big, "/__state__/saved-queries")[0]
        self.assertEqual(status, 413)
        other = {"Origin": "http://example.com"}
        self.assertEqual(self.put("saved-queries", [], other), 403)
        self.assertEqual(self.request("GET", other, "/__state__")[0], 403)
        port = self.server.server_address[1]
        own = {"Origin": f"http://127.0.0.1:{port}"}
        self.assertEqual(self.put("saved-queries", [], own), 200)
        self.assertEqual(self.get()["values"], {"saved-queries": []})


class TestWithoutStore(TestServer):
    state_dir = Path("/nonexistent-never-used")

    def setUp(self) -> None:
        super().setUp()
        self.server.RequestHandlerClass = partial(
            serve.RangeRequestHandler, directory=str(self.folder), state_dir=None
        )

    def test_a_server_without_a_store_answers_404(self) -> None:
        self.assertEqual(self.request("GET", path="/__state__")[0], 404)
        self.assertEqual(self.request("PUT", {}, "/__state__/saved-queries", b"[]")[0], 404)


if __name__ == "__main__":
    unittest.main()
