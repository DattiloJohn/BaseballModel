"""Pull historical odds from The Odds API for the books in our feed.

For every MLB game day since ``--start``, requests the snapshot at each 15-minute instant of
the New York day. A historical request returns the snapshot at or before the instant, so the
grid samples the market every quarter hour.

Markets: ``--markets`` picks moneyline (h2h, the default), spreads (run line), totals, or any
combination. Spreads and totals requested together come back from the same snapshot, so one
request per instant covers both.

Credits: a historical request costs 10 per region per market requested. The bookmaker filter
counts every 10 bookmakers as one region, so the default seven books cost 10 credits a request
for moneyline and 20 for spreads and totals together.

The default books are the seven in our SBR feed that have a US key in The Odds API. bet365
has no US key (only Bet365 AU), so it is left out. Pass ``--books`` to change the list.

Set the key in your terminal, never in a file:

    export ODDS_API_KEY=...
    python -m src.odds.odds_api.pull --dry-run
    python -m src.odds.odds_api.pull --max-requests 2
    python -m src.odds.odds_api.pull
    python -m src.odds.odds_api.pull --markets spreads,totals

Output is JSON Lines under ``data/raw/odds_api/`` (gitignored), one line per instant. The file
name follows the markets: ``h2h_moneyline_since_2024.jsonl`` or ``spreads_totals_since_2024.jsonl``.
A rerun skips instants already in the file, so an interrupted pull resumes where it stopped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Final, Protocol, TextIO
from zoneinfo import ZoneInfo

import requests

from src.core.config import get_logger, get_settings
from src.core.http_client import JsonGetter, RetryPolicy, StatusGetter, StatusResponse, with_retries
from src.mlb.mlb_api import SCHEDULE_URL

logger = get_logger(__name__, timestamped=True)

API_ROOT: Final[str] = "https://api.the-odds-api.com/v4"
SPORT: Final[str] = "baseball_mlb"
ALL_MARKETS: Final[tuple[str, ...]] = ("h2h", "spreads", "totals")
"""Market keys the pull accepts, in the order they appear in file names."""
DEFAULT_MARKETS: Final[tuple[str, ...]] = ("h2h",)
MARKET_FILE_LABEL: Final[dict[str, str]] = {
    "h2h": "h2h_moneyline",
    "spreads": "spreads",
    "totals": "totals",
}
REGION: Final[str] = "us"
GAME_TYPES: Final[frozenset[str]] = frozenset({"R", "F", "D", "L", "W"})
"""Regular season and postseason. Spring training (S) and exhibitions are left out."""

PARK_TIME: Final[ZoneInfo] = ZoneInfo("America/New_York")
SLOT: Final[dt.timedelta] = dt.timedelta(minutes=15)
CREDITS_PER_MARKET_REGION: Final[int] = 10
BOOKS_PER_REGION: Final[int] = 10
MAX_ATTEMPTS: Final[int] = 5
RETRY_POLICY: Final[RetryPolicy] = RetryPolicy(
    attempts=MAX_ATTEMPTS, first_wait_seconds=1.0, growth="exponential", max_wait_seconds=60.0
)
"""Five tries for a snapshot, waiting 1, 2, 4 and 8 seconds (at most 60)."""
REQUEST_TIMEOUT_SECONDS: Final[int] = 60
IN_FLIGHT_PER_WORKER: Final[int] = 2
"""Requests queued per worker. A fatal error or a low reserve stops new requests, so at most
this many are left running and billed after the stop."""
BLOCK_BYTES: Final[int] = 1 << 16
"""Read size when searching a file backwards for its last newline."""

DEFAULT_START: Final[dt.date] = dt.date(2024, 1, 1)
DEFAULT_END: Final[dt.date] = dt.date(2026, 9, 30)
DEFAULT_BOOKS: Final[tuple[str, ...]] = (
    "draftkings",
    "fanduel",
    "betmgm",
    "williamhill_us",
    "betrivers",
    "fanatics",
    "hardrockbet",
)
"""DraftKings, FanDuel, BetMGM, Caesars (williamhill_us), BetRivers, Fanatics and Hard Rock.

Hard Rock is in the ``us2`` region; a bookmaker list may mix regions."""

RECORD_START: Final[re.Pattern[str]] = re.compile(r'^\{"requested": "([^"]+)"')
"""Start of one output line; used to read the completed instants cheaply."""

Snapshot = tuple[dict[str, object], str | None]
"""The response body and the remaining-credits header of one historical request."""


class OddsApiError(RuntimeError):
    """A request the pull cannot recover from. Messages never contain the API key."""


def iso_utc(instant: dt.datetime) -> str:
    """ISO 8601 UTC text, as the ``date`` parameter expects."""
    return instant.astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def day_instants(day: dt.date) -> list[dt.datetime]:
    """Every 15-minute instant from New York midnight to the next New York midnight.

    The count is 96 on an ordinary day, 92 on the spring-forward day and 100 on fall-back.
    """
    start = dt.datetime.combine(day, dt.time(0), tzinfo=PARK_TIME).astimezone(dt.UTC)
    end = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0), tzinfo=PARK_TIME)
    end = end.astimezone(dt.UTC)
    instants: list[dt.datetime] = []
    current = start
    while current < end:
        instants.append(current)
        current += SLOT
    return instants


def request_plan(dates: Iterable[dt.date]) -> list[dt.datetime]:
    """Sorted, de-duplicated instants for every date."""
    return sorted({instant for day in dates for instant in day_instants(day)})


def game_dates(start: dt.date, end: dt.date, get: JsonGetter) -> list[dt.date]:
    """Dates with at least one regular-season or postseason game, from the MLB Stats API.

    The schedule is requested one calendar year at a time to keep each response small.
    """
    found: set[dt.date] = set()
    for year in range(start.year, end.year + 1):
        window_start = max(start, dt.date(year, 1, 1))
        window_end = min(end, dt.date(year, 12, 31))
        response = get(
            SCHEDULE_URL,
            params={
                "sportId": 1,
                "startDate": window_start.isoformat(),
                "endDate": window_end.isoformat(),
            },
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        for entry in response.json().get("dates", []):
            games = entry.get("games", [])
            if any(game.get("gameType") in GAME_TYPES for game in games):
                found.add(dt.date.fromisoformat(entry["date"]))
    return sorted(found)


def books_regions(books: Sequence[str]) -> int:
    """Region equivalents the bookmaker list is billed as: one per 10 books, at least one."""
    return max(1, math.ceil(len(books) / BOOKS_PER_REGION))


def credits_per_request(books: Sequence[str], markets: Sequence[str] = DEFAULT_MARKETS) -> int:
    """Credits one historical request costs: 10 x markets x region equivalents."""
    return CREDITS_PER_MARKET_REGION * len(markets) * books_regions(books)


def parse_markets(text: str) -> tuple[str, ...]:
    """Market keys from a comma-separated list, in ``ALL_MARKETS`` order, without repeats."""
    chosen = {part.strip() for part in text.split(",") if part.strip()}
    unknown = chosen - set(ALL_MARKETS)
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown market(s): {', '.join(sorted(unknown))}; choose from {', '.join(ALL_MARKETS)}"
        )
    if not chosen:
        raise argparse.ArgumentTypeError("name at least one market")
    return tuple(market for market in ALL_MARKETS if market in chosen)


def default_output_name(markets: Sequence[str]) -> str:
    """File name for a pull, such as ``spreads_totals_since_2024.jsonl``."""
    label = "_".join(MARKET_FILE_LABEL[market] for market in markets)
    return f"{label}_since_2024.jsonl"


def completed_records(path: Path, record_start: re.Pattern[str] = RECORD_START) -> set[str]:
    """What the requests already written are known by: the text ``record_start`` captures.

    A line counts only if it is a complete record, ended by its newline, the rule
    :func:`drop_partial_last_line` cuts by: a cut record that happens to end in ``}`` is not done.
    """
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as handle:
        for line in handle:
            match = record_start.match(line)
            if match and line.endswith("}\n"):
                done.add(match.group(1))
    return done


def drop_partial_last_line(path: Path) -> int:
    """Cut the unfinished last line a killed run can leave behind. Returns the bytes removed.

    Every complete record ends in a newline, so bytes after the last newline are a fragment.
    Cutting them lets the next append start on a line of its own.
    """
    if not path.exists():
        return 0
    with path.open("rb+") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size == 0:
            return 0
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return 0
        cut = 0
        end = size
        while end > 0:
            start = max(0, end - BLOCK_BYTES)
            handle.seek(start)
            index = handle.read(end - start).rfind(b"\n")
            if index != -1:
                cut = start + index + 1
                break
            end = start
        handle.truncate(cut)
    return size - cut


def redact(text: str, api_key: str) -> str:
    """Remove the key from any text that might be logged or raised."""
    return text.replace(api_key, "***") if api_key else text


class _TransientRequestError(Exception):
    """A failure worth another try: a network error, a 429 (rate limit) or a 5xx."""


def request_odds[Result](
    get: StatusGetter,
    url: str,
    params: dict[str, str],
    where: str,
    read: Callable[[StatusResponse], Result],
    accepted: tuple[int, ...] = (200,),
) -> Result:
    """One request, read by ``read`` when its status is in ``accepted``.

    Retries 429, 5xx and network errors with a growing pause. Any other error raises at once.
    ``where`` names the request in messages, such as ``at 2024-06-01T04:00:00Z``.
    """
    api_key = params["apiKey"]

    def request_once(_attempt: int) -> Result:
        try:
            response = get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            # the error text can carry the request URL, and the URL carries the key
            raise _TransientRequestError(
                redact(f"{type(error).__name__}: {error}", api_key)
            ) from None
        if response.status_code in accepted:
            return read(response)
        if response.status_code != 429 and response.status_code < 500:
            detail = redact(response.text[:200], api_key)
            raise OddsApiError(f"HTTP {response.status_code} {where}: {detail}")
        raise _TransientRequestError(f"HTTP {response.status_code}")

    def log_retry(_attempt: int, failure: Exception, wait_seconds: float) -> None:
        logger.warning("%s %s; retrying in %ds", failure, where, wait_seconds)

    try:
        return with_retries(
            request_once, RETRY_POLICY, (_TransientRequestError,), on_retry=log_retry
        )
    except _TransientRequestError as failure:
        raise OddsApiError(f"no success after {MAX_ATTEMPTS} attempts {where}: {failure}") from None


def fetch_snapshot(
    get: StatusGetter,
    api_key: str,
    instant: dt.datetime,
    books: Sequence[str],
    markets: Sequence[str] = DEFAULT_MARKETS,
) -> Snapshot:
    """One historical request. Returns the body and the remaining-credits header.

    A 200 whose body is not a snapshot raises at once, so no error text is stored as data.
    """
    params: dict[str, str] = {
        "apiKey": api_key,
        "regions": REGION,
        "bookmakers": ",".join(books),
        "markets": ",".join(markets),
        "oddsFormat": "american",
        "date": iso_utc(instant),
    }
    return request_odds(
        get,
        f"{API_ROOT}/historical/sports/{SPORT}/odds",
        params,
        f"at {iso_utc(instant)}",
        lambda response: _snapshot(response, instant, api_key),
    )


def _snapshot(response: StatusResponse, instant: dt.datetime, api_key: str) -> Snapshot:
    """The body and remaining-credits header of a 200 response that holds a snapshot."""
    try:
        body = response.json()
    except ValueError as error:
        detail = redact(str(error), api_key)
        raise OddsApiError(f"unreadable 200 body at {iso_utc(instant)}: {detail}") from None
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        detail = redact(response.text[:200], api_key)
        raise OddsApiError(f"200 without a snapshot at {iso_utc(instant)}: {detail}")
    return body, response.headers.get("x-requests-remaining")


@dataclass
class _Progress:
    """Running totals for one pull: records written and the lowest credit count seen."""

    fetched: int = 0
    remaining: int | None = None

    def below(self, reserve: int) -> bool:
        """True once the credits left are under the reserve, so no new request should start."""
        return self.remaining is not None and self.remaining < reserve

    def add(self, sink: TextIO, instant: dt.datetime, snapshot: Snapshot) -> None:
        """Write one finished request as a JSON Lines record and update the totals."""
        body, header = snapshot
        record = {"requested": iso_utc(instant), "remaining": header, "snapshot": body}
        sink.write(json.dumps(record) + "\n")
        self.fetched += 1
        if header is not None:
            seen = int(header)
            self.remaining = seen if self.remaining is None else min(self.remaining, seen)
        if self.fetched % 500 == 0:
            logger.info("%d fetched, %s credits remaining", self.fetched, self.remaining)


class PullProgress[Item, Result](Protocol):
    """What :func:`drain` needs from a pull's running totals."""

    def below(self, reserve: int) -> bool:
        """True once the credits left are under the reserve, so no new request should start."""
        ...

    def add(self, sink: TextIO, item: Item, result: Result, /) -> None:
        """Write one finished request and update the totals."""
        ...


def drain[Item, Result](
    pending: Sequence[Item],
    fetch: Callable[[Item], Result],
    progress: PullProgress[Item, Result],
    *,
    out: Path,
    workers: int,
    reserve: int,
) -> None:
    """Run the pending requests with a bounded window, writing each one as it lands.

    New requests stop once the credits fall below the reserve. An error from a request
    propagates, and requests still queued at that point are cancelled so they are not billed.
    """
    window = max(1, workers) * IN_FLIGHT_PER_WORKER
    queue = iter(pending)
    in_flight: dict[Future[Result], Item] = {}
    with out.open("a") as sink, ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            while True:
                if not progress.below(reserve):
                    for item in islice(queue, window - len(in_flight)):
                        in_flight[pool.submit(fetch, item)] = item
                if not in_flight:
                    break
                finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                # submission order, so the file is written in a stable order
                for future in [f for f in in_flight if f in finished]:
                    progress.add(sink, in_flight.pop(future), future.result())
                sink.flush()
        finally:
            for future in in_flight:
                future.cancel()


def run_pull(
    *,
    dates: Sequence[dt.date],
    books: Sequence[str],
    markets: Sequence[str] = DEFAULT_MARKETS,
    out: Path,
    api_key: str,
    get: StatusGetter,
    workers: int,
    reserve: int,
    max_requests: int,
) -> int:
    """Fetch every pending instant and append it to ``out``. Returns a process exit code."""
    plan = request_plan(dates)
    done = completed_records(out)
    already = sum(1 for instant in plan if iso_utc(instant) in done)
    pending = [instant for instant in plan if iso_utc(instant) not in done]
    if max_requests:
        pending = pending[:max_requests]
    logger.info(
        "%d game days | %d instants in the plan | %d already done | %d to fetch",
        len(dates),
        len(plan),
        already,
        len(pending),
    )
    logger.info("books: %s", ", ".join(books))
    logger.info("markets: %s", ", ".join(markets))
    cost = len(pending) * credits_per_request(books, markets)
    logger.info("expected cost: %s credits", f"{cost:,}")
    if not pending:
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    cut = drop_partial_last_line(out)
    if cut:
        logger.warning("removed %d bytes of an unfinished record from %s", cut, out)
    progress = _Progress()
    drain(
        pending,
        lambda instant: fetch_snapshot(get, api_key, instant, books, markets),
        progress,
        out=out,
        workers=workers,
        reserve=reserve,
    )
    if progress.below(reserve) and progress.fetched < len(pending):
        logger.error(
            "stopping: %d credits remain, below the reserve of %d. Rerun to resume.",
            progress.remaining,
            reserve,
        )
        return 2
    logger.info("done: %d fetched, %s credits remaining", progress.fetched, progress.remaining)
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options; ``argv=None`` reads ``sys.argv``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--start", type=dt.date.fromisoformat, default=DEFAULT_START)
    parser.add_argument("--end", type=dt.date.fromisoformat, default=DEFAULT_END)
    parser.add_argument(
        "--books",
        type=lambda text: tuple(part.strip() for part in text.split(",") if part.strip()),
        default=DEFAULT_BOOKS,
        help="comma-separated Odds API bookmaker keys (default: the seven mapped books)",
    )
    parser.add_argument(
        "--markets",
        type=parse_markets,
        default=DEFAULT_MARKETS,
        help="comma-separated markets from h2h (moneyline), spreads, totals (default: h2h)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output file (default: named after the markets, under data/raw/odds_api/)",
    )
    parser.add_argument("--workers", type=int, default=4, help="parallel requests (default 4)")
    parser.add_argument(
        "--reserve", type=int, default=1000, help="stop when this many credits remain"
    )
    parser.add_argument(
        "--max-requests", type=int, default=0, help="cap the run, for a test (0 = no cap)"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan; no odds calls")
    return parser.parse_args(argv)


def output_path(args: argparse.Namespace) -> Path:
    """The ``--out`` file, or the default file for the chosen markets."""
    if args.out is not None:
        return Path(args.out)
    return get_settings().paths.data_dir / "raw" / "odds_api" / default_output_name(args.markets)


def main(argv: Sequence[str] | None = None) -> int:
    """Pull the historical odds snapshots still missing from the output file.

    ``--dry-run`` only prints the plan and its credit cost; no odds request is made.
    """
    args = parse_args(argv)
    dates = game_dates(args.start, args.end, requests.get)
    if args.dry_run:
        plan = request_plan(dates)
        cost = credits_per_request(args.books, args.markets)
        logger.info("dry run: %d game days, %d instants", len(dates), len(plan))
        logger.info(
            "books: %s (%d region equivalent)", ", ".join(args.books), books_regions(args.books)
        )
        logger.info("markets: %s", ", ".join(args.markets))
        logger.info("credits per request: %d", cost)
        logger.info("full pull: %s credits", f"{len(plan) * cost:,}")
        logger.info("output: %s", output_path(args))
        return 0

    api_key = os.environ.get("ODDS_API_KEY", "")
    if not api_key:
        print("Set ODDS_API_KEY in this terminal first: export ODDS_API_KEY=...", file=sys.stderr)
        return 1
    try:
        return run_pull(
            dates=dates,
            books=args.books,
            markets=args.markets,
            out=output_path(args),
            api_key=api_key,
            get=requests.get,
            workers=args.workers,
            reserve=args.reserve,
            max_requests=args.max_requests,
        )
    except OddsApiError as error:
        logger.error("%s", redact(str(error), api_key))
        return 1


if __name__ == "__main__":
    sys.exit(main())
