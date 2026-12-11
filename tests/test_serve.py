"""Tests for dashboards/serve.py: byte ranges, whole files and the no-store header."""

from __future__ import annotations

import http.client
import json
import multiprocessing
import sys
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

    def test_saved_charts_are_kept_like_saved_queries(self) -> None:
        charts = [
            {
                "name": "Length",
                "spec": {"table": "bronze.retro_games"},
                "shown": True,
                "at": "2026-12-05T00:00:00Z",
            }
        ]
        self.assertEqual(self.put("saved-charts", charts), 200)
        self.assertEqual(self.get()["values"], {"saved-charts": charts})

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

    def test_a_negative_length_or_a_lone_surrogate_is_a_400_and_leaves_nothing_behind(self) -> None:
        negative = self.request("PUT", {"Content-Length": "-1"}, "/__state__/saved-queries")
        self.assertEqual(negative[0], 400)
        surrogate = json.dumps([{"name": "\ud800"}]).encode("ascii")  # JSON \ud800, not UTF-8
        status = self.request("PUT", {}, "/__state__/saved-queries", surrogate)[0]
        self.assertEqual(status, 400)
        self.assertEqual(self.get(), {"id": None, "values": {}})
        state = self.folder / "state"
        self.assertFalse(state.exists() and list(state.iterdir()))

    def test_a_damaged_store_reads_as_empty_and_is_set_aside_by_the_next_write(self) -> None:
        state = self.folder / "state"
        state.mkdir()
        for damaged in (b"{not json", b"[1, 2]", b'{"id": 5, "values": {}}', b"\xff\xfe"):
            (state / serve.STATE_FILE).write_bytes(damaged)
            self.assertEqual(self.get(), {"id": None, "values": {}}, damaged)
        (state / serve.STATE_FILE).write_bytes(b"{not json")
        self.assertEqual(self.put("saved-queries", [{"name": "kept"}]), 200)
        aside = list(state.glob("dashboard_state.corrupt-*.json"))
        self.assertEqual([path.read_bytes() for path in aside], [b"{not json"])
        stored = self.get()
        self.assertEqual(stored["values"], {"saved-queries": [{"name": "kept"}]})
        self.assertTrue(stored["id"])

    def test_a_body_the_store_cannot_hold_is_a_400(self) -> None:
        limit = sys.getrecursionlimit()  # other test modules raise it, so the depth follows it
        deep = b"[" * (20 * limit) + b"]" * (20 * limit)
        for body in (b"[NaN]", b"[Infinity]", deep):
            status = self.request("PUT", {}, "/__state__/saved-queries", body)[0]
            self.assertEqual(status, 400, body[:12])
        self.assertEqual(self.get(), {"id": None, "values": {}})

    def test_a_body_nested_near_the_recursion_limit_is_answered_never_dropped(self) -> None:
        # the JSON reader, the check and the file writer give up at slightly different depths
        limit = sys.getrecursionlimit()
        for depth in (limit - 100, limit - 20, limit - 5, limit + 5):
            body = b"[" * depth + b"]" * depth
            status = self.request("PUT", {}, "/__state__/saved-queries", body)[0]
            self.assertIn(status, (200, 400), depth)
        self.assertEqual(self.request("GET", path="/__state__")[0], 200)

    def test_a_file_the_store_could_not_have_written_reads_as_damaged(self) -> None:
        state = self.folder / "state"
        state.mkdir()
        unencodable = '{"id": "abc", "values": {"saved-queries": [{"name": "\\ud800"}]}}'
        for damaged in (unencodable.encode(), b"[" * 100_000, b'{"id": "abc", "values": [NaN]}'):
            (state / serve.STATE_FILE).write_bytes(damaged)
            self.assertEqual(self.get(), {"id": None, "values": {}}, damaged[:20])
        self.assertEqual(self.put("saved-queries", [{"name": "ok"}]), 200)
        self.assertEqual(self.get()["values"], {"saved-queries": [{"name": "ok"}]})
        self.assertEqual(len(list(state.glob("dashboard_state.corrupt-*.json"))), 1)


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


def _write_in_another_process(directory: str, name: str) -> str:
    """Run in a worker process: one store write, as another server port would make it."""
    return serve.write_state_value(Path(directory), name, [name])


class TestSeveralServers(unittest.TestCase):
    def test_processes_sharing_a_damaged_folder_set_it_aside_once_and_lose_no_write(self) -> None:
        names = ["saved-queries", "saved-charts", "card-statistics"] * 4
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / serve.STATE_FILE).write_bytes(b"{broken")
            with multiprocessing.get_context("spawn").Pool(4) as pool:
                ids = pool.starmap(_write_in_another_process, [(folder, name) for name in names])
            aside = list(Path(folder).glob("dashboard_state.corrupt-*.json"))
            self.assertEqual([path.read_bytes() for path in aside], [b"{broken"])
            self.assertEqual(len(set(ids)), 1)  # every write kept the one store id
            values = serve.read_state(Path(folder))["values"]
            self.assertEqual(sorted(values), ["card-statistics", "saved-charts", "saved-queries"])

    def test_a_write_waits_while_another_server_holds_the_folder(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            pool = multiprocessing.get_context("spawn").Pool(1)
            self.addCleanup(pool.terminate)
            with serve.folder_lock(Path(folder)):
                result = pool.apply_async(_write_in_another_process, (folder, "saved-queries"))
                result.wait(1.5)
                self.assertFalse(result.ready(), "the write did not wait for the lock")
            self.assertTrue(result.get(timeout=30))
            self.assertEqual(
                serve.read_state(Path(folder))["values"], {"saved-queries": ["saved-queries"]}
            )


if __name__ == "__main__":
    unittest.main()
