"""Pull historical pitcher prop odds from The Odds API, one game at a time.

Props come only from the historical event-odds endpoint, which covers one event per request.
For every game with an Odds API closing line (``gold.odds_api_close_by_game``, 2024 on), the
pull takes the snapshot at seven points before the game's cutoff (its actual first pitch, or
the scheduled start when the first pitch is suspect): 0 (the close: the last 5-minute snapshot
strictly before the cutoff), 30, 60, 90, 120, 150 and 180 minutes. The event is the one the
game's closing moneyline came from (the run line's or total's when no moneyline closed).

Requests run closes first, for every game, and then each earlier offset in turn, so a pull
that stops at the credit reserve leaves complete layers rather than a few complete games.

Markets: the six standard pitcher markets (``PITCHER_MARKETS``). Books: the same seven as the
moneyline, spread and total pulls.

Credits: a historical event-odds request costs 10 per region per market, so the six markets at
seven books cost at most 60 a request. Each record keeps the ``x-requests-last`` header, the
credits the request was actually billed, which may be lower when markets come back empty.

Set the key in your terminal, never in a file:

    export ODDS_API_KEY=...
    python -m src.odds.odds_api.props_pull --dry-run
    python -m src.odds.odds_api.props_pull --max-requests 2
    python -m src.odds.odds_api.props_pull

Output is JSON Lines in ``data/raw/odds_api/pitcher_props_since_2024.jsonl`` (gitignored), one
line per (event, offset). A rerun skips requests already in the file, so an interrupted pull
resumes where it stopped. An event the API does not have at a requested time (HTTP 404) is
written as a record with status 404 and no snapshot, and is not requested again.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO

import duckdb
import requests
from pydantic import BaseModel, ConfigDict

from src.core.config import get_logger, get_settings
from src.core.http_client import StatusGetter, StatusResponse, with_retries
from src.odds.odds_api.pull import (
    API_ROOT,
    CREDITS_PER_MARKET_REGION,
    DEFAULT_BOOKS,
    IN_FLIGHT_PER_WORKER,
    MAX_ATTEMPTS,
    REGION,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_POLICY,
    SPORT,
    OddsApiError,
    books_regions,
    drop_partial_last_line,
    iso_utc,
    redact,
)
from src.warehouse.warehouse import connect

logger = get_logger(__name__, timestamped=True)

PITCHER_MARKETS: Final[tuple[str, ...]] = (
    "pitcher_strikeouts",
    "pitcher_record_a_win",
    "pitcher_hits_allowed",
    "pitcher_walks",
    "pitcher_earned_runs",
    "pitcher_outs",
)
"""The six standard pitcher prop markets. The ``_alternate`` versions are left out."""

OFFSETS_MINUTES: Final[tuple[int, ...]] = (0, 30, 60, 90, 120, 150, 180)
"""Minutes before the cutoff of each snapshot, in request order (the close first)."""

CLOSE_NUDGE: Final[dt.timedelta] = dt.timedelta(seconds=1)
"""The close is requested this long before the cutoff, so a snapshot taken exactly at first
pitch is not used (a historical request returns the snapshot at or before the time asked)."""

NOT_FOUND: Final[int] = 404
OUTPUT_NAME: Final[str] = "pitcher_props_since_2024.jsonl"
CLOSE_TABLE: Final[str] = "gold.odds_api_close_by_game"

RECORD_START: Final[re.Pattern[str]] = re.compile(r'^\{"key": "([^"]+)"')
"""Start of one output line; used to read the completed requests cheaply."""


class PropRequest(BaseModel):
    """One planned request: a game's event at one offset before the game's cutoff."""

    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    game_pk: int
    event_id: str
    cutoff: dt.datetime
    offset_minutes: int

    @property
    def key(self) -> str:
        """The identity written at the start of each record, ``event_id|offset``."""
        return f"{self.event_id}|{self.offset_minutes}"

    @property
    def instant(self) -> dt.datetime:
        """The ``date`` the request asks for."""
        if self.offset_minutes == 0:
            return self.cutoff - CLOSE_NUDGE
        return self.cutoff - dt.timedelta(minutes=self.offset_minutes)


@dataclass(frozen=True)
class PropResponse:
    """What one request returned: the HTTP status, body (None for a 404) and credit headers."""

    status: int
    body: dict[str, object] | None
    remaining: str | None
    last_cost: str | None


class _TransientRequestError(Exception):
    """A failure worth another try: a network error, a 429 (rate limit) or a 5xx."""


def close_games(connection: duckdb.DuckDBPyConnection) -> list[tuple[int, str, dt.datetime]]:
    """``(game_pk, event_id, cutoff)`` for every game with a closing line, in cutoff order."""
    rows = connection.execute(f"""
        SELECT game_pk,
               coalesce(h2h_event_id, spread_event_id, total_event_id) AS event_id,
               cutoff_ts
        FROM {CLOSE_TABLE}
        WHERE coalesce(h2h_event_id, spread_event_id, total_event_id) IS NOT NULL
        ORDER BY cutoff_ts, game_pk
    """).fetchall()
    return [
        (int(game_pk), str(event_id), cutoff.astimezone(dt.UTC))
        for game_pk, event_id, cutoff in rows
    ]


def request_plan(
    games: Sequence[tuple[int, str, dt.datetime]], offsets: Sequence[int] = OFFSETS_MINUTES
) -> list[PropRequest]:
    """Every request, grouped by offset in ``offsets`` order and by cutoff within an offset."""
    return [
        PropRequest(game_pk=game_pk, event_id=event_id, cutoff=cutoff, offset_minutes=offset)
        for offset in offsets
        for game_pk, event_id, cutoff in games
    ]


def credits_per_request(books: Sequence[str], markets: Sequence[str] = PITCHER_MARKETS) -> int:
    """The most one event-odds request can cost: 10 x markets x region equivalents."""
    return CREDITS_PER_MARKET_REGION * len(markets) * books_regions(books)


def parse_offsets(text: str) -> tuple[int, ...]:
    """Offsets in minutes from a comma-separated list, kept in the order given, without repeats."""
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"offsets must be whole minutes: {text}") from None
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError("name at least one offset, none negative")
    return tuple(dict.fromkeys(values))


def completed_keys(path: Path) -> set[str]:
    """Request keys already written. A line counts only if it is a complete record.

    Complete means ended by its newline, the rule :func:`drop_partial_last_line` cuts by: a cut
    record that happens to end in ``}`` is not done.
    """
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as handle:
        for line in handle:
            match = RECORD_START.match(line)
            if match and line.endswith("}\n"):
                done.add(match.group(1))
    return done


def fetch_event_odds(
    get: StatusGetter,
    api_key: str,
    request: PropRequest,
    books: Sequence[str],
    markets: Sequence[str] = PITCHER_MARKETS,
) -> PropResponse:
    """One historical event-odds request.

    A 404 (the event is not in the snapshot asked for) is returned as a result. 429, 5xx and
    network errors are retried with a growing pause. Any other error raises at once, and so
    does a 200 whose body is not an event snapshot, so no error text is stored as data.
    """
    params: dict[str, str] = {
        "apiKey": api_key,
        "regions": REGION,
        "bookmakers": ",".join(books),
        "markets": ",".join(markets),
        "oddsFormat": "american",
        "date": iso_utc(request.instant),
    }
    url = f"{API_ROOT}/historical/sports/{SPORT}/events/{request.event_id}/odds"
    where = f"{request.event_id} at {iso_utc(request.instant)}"

    def request_once(_attempt: int) -> PropResponse:
        try:
            response = get(url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            # the error text can carry the request URL, and the URL carries the key
            raise _TransientRequestError(
                redact(f"{type(error).__name__}: {error}", api_key)
            ) from None
        if response.status_code in (200, NOT_FOUND):
            return _prop_response(response, where, api_key)
        if response.status_code != 429 and response.status_code < 500:
            detail = redact(response.text[:200], api_key)
            raise OddsApiError(f"HTTP {response.status_code} for {where}: {detail}")
        raise _TransientRequestError(f"HTTP {response.status_code}")

    def log_retry(_attempt: int, failure: Exception, wait_seconds: float) -> None:
        logger.warning("%s for %s; retrying in %ds", failure, where, wait_seconds)

    try:
        return with_retries(
            request_once, RETRY_POLICY, (_TransientRequestError,), on_retry=log_retry
        )
    except _TransientRequestError as failure:
        raise OddsApiError(
            f"no success after {MAX_ATTEMPTS} attempts for {where}: {failure}"
        ) from None


def _prop_response(response: StatusResponse, where: str, api_key: str) -> PropResponse:
    """The result of a 200 holding an event snapshot, or of a 404."""
    remaining = response.headers.get("x-requests-remaining")
    last_cost = response.headers.get("x-requests-last")
    if response.status_code == NOT_FOUND:
        return PropResponse(NOT_FOUND, None, remaining, last_cost)
    try:
        body = response.json()
    except ValueError as error:
        raise OddsApiError(
            f"unreadable 200 body for {where}: {redact(str(error), api_key)}"
        ) from None
    if not isinstance(body, dict) or not isinstance(body.get("data"), dict):
        detail = redact(response.text[:200], api_key)
        raise OddsApiError(f"200 without an event snapshot for {where}: {detail}")
    return PropResponse(200, body, remaining, last_cost)


@dataclass
class _Progress:
    """Running totals for one pull: records written, 404s, credits billed and credits left."""

    fetched: int = 0
    not_found: int = 0
    billed: int = 0
    remaining: int | None = None

    def below(self, reserve: int) -> bool:
        """True once the credits left are under the reserve, so no new request should start."""
        return self.remaining is not None and self.remaining < reserve

    def add(self, sink: TextIO, request: PropRequest, result: PropResponse) -> None:
        """Write one finished request as a JSON Lines record and update the totals."""
        record = {
            "key": request.key,
            "game_pk": request.game_pk,
            "event_id": request.event_id,
            "offset_minutes": request.offset_minutes,
            "cutoff": iso_utc(request.cutoff),
            "requested": iso_utc(request.instant),
            "status": result.status,
            "remaining": result.remaining,
            "last_cost": result.last_cost,
            "snapshot": result.body,
        }
        sink.write(json.dumps(record) + "\n")
        self.fetched += 1
        self.not_found += result.status == NOT_FOUND
        if result.last_cost is not None:
            self.billed += int(result.last_cost)
        if result.remaining is not None:
            seen = int(result.remaining)
            self.remaining = seen if self.remaining is None else min(self.remaining, seen)
        if self.fetched % 500 == 0:
            logger.info(
                "%d fetched (%d not found), %d credits billed, %s remaining",
                self.fetched,
                self.not_found,
                self.billed,
                self.remaining,
            )


@dataclass(frozen=True)
class _PullSettings:
    """What every request of one pull shares."""

    get: StatusGetter
    api_key: str
    books: Sequence[str]
    markets: Sequence[str]
    workers: int
    reserve: int


def _drain(pending: Sequence[PropRequest], out: Path, settings: _PullSettings) -> _Progress:
    """Run the pending requests with a bounded window, writing each one as it lands.

    New requests stop once the credits fall below the reserve. An error from a request
    propagates, and requests still queued at that point are cancelled so they are not billed.
    """
    window = max(1, settings.workers) * IN_FLIGHT_PER_WORKER
    queue: Iterator[PropRequest] = iter(pending)
    in_flight: dict[Future[PropResponse], PropRequest] = {}
    progress = _Progress()
    with out.open("a") as sink, ThreadPoolExecutor(max_workers=settings.workers) as pool:
        try:
            while True:
                while not progress.below(settings.reserve) and len(in_flight) < window:
                    request = next(queue, None)
                    if request is None:
                        break
                    future = pool.submit(
                        fetch_event_odds,
                        settings.get,
                        settings.api_key,
                        request,
                        settings.books,
                        settings.markets,
                    )
                    in_flight[future] = request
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
    return progress


def run_pull(
    *, plan: Sequence[PropRequest], out: Path, settings: _PullSettings, max_requests: int
) -> int:
    """Fetch every pending request and append it to ``out``. Returns a process exit code."""
    done = completed_keys(out)
    pending = [request for request in plan if request.key not in done]
    already = len(plan) - len(pending)
    if max_requests:
        pending = pending[:max_requests]
    logger.info(
        "%d requests in the plan | %d already done | %d to fetch", len(plan), already, len(pending)
    )
    logger.info("books: %s", ", ".join(settings.books))
    logger.info("markets: %s", ", ".join(settings.markets))
    cost = len(pending) * credits_per_request(settings.books, settings.markets)
    logger.info("most it can cost: %s credits", f"{cost:,}")
    if not pending:
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    cut = drop_partial_last_line(out)
    if cut:
        logger.warning("removed %d bytes of an unfinished record from %s", cut, out)
    progress = _drain(pending, out, settings)
    if progress.below(settings.reserve) and progress.fetched < len(pending):
        logger.error(
            "stopping: %d credits remain, below the reserve of %d. Rerun to resume.",
            progress.remaining,
            settings.reserve,
        )
        return 2
    logger.info(
        "done: %d fetched (%d not found), %d credits billed, %s remaining",
        progress.fetched,
        progress.not_found,
        progress.billed,
        progress.remaining,
    )
    return 0


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Command-line options; ``argv=None`` reads ``sys.argv``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--offsets",
        type=parse_offsets,
        default=OFFSETS_MINUTES,
        help="comma-separated minutes before the cutoff, in request order (default: 0,30,...,180)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"output file (default: data/raw/odds_api/{OUTPUT_NAME})",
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
    """The ``--out`` file, or the default pitcher props file."""
    if args.out is not None:
        return Path(args.out)
    return get_settings().paths.data_dir / "raw" / "odds_api" / OUTPUT_NAME


def main(argv: Sequence[str] | None = None) -> int:
    """Pull the pitcher prop snapshots still missing from the output file.

    ``--dry-run`` only prints the plan and its most possible credit cost; no odds request is made.
    """
    args = parse_args(argv)
    with connect(read_only=True) as connection:
        games = close_games(connection)
    plan = request_plan(games, args.offsets)
    out = output_path(args)
    if args.dry_run:
        cost = credits_per_request(DEFAULT_BOOKS)
        pending = len(plan) - len(completed_keys(out) & {request.key for request in plan})
        logger.info(
            "dry run: %d games x %d offsets = %d requests", len(games), len(args.offsets), len(plan)
        )
        logger.info("offsets (minutes before the cutoff): %s", ", ".join(map(str, args.offsets)))
        logger.info("books: %s", ", ".join(DEFAULT_BOOKS))
        logger.info("markets: %s", ", ".join(PITCHER_MARKETS))
        logger.info("most a request can cost: %d credits", cost)
        logger.info("full pull: at most %s credits", f"{len(plan) * cost:,}")
        logger.info(
            "still to fetch: %d requests, at most %s credits", pending, f"{pending * cost:,}"
        )
        logger.info("output: %s", out)
        return 0

    api_key = os.environ.get("ODDS_API_KEY", "")
    if not api_key:
        print("Set ODDS_API_KEY in this terminal first: export ODDS_API_KEY=...", file=sys.stderr)
        return 1
    settings = _PullSettings(
        get=requests.get,
        api_key=api_key,
        books=DEFAULT_BOOKS,
        markets=PITCHER_MARKETS,
        workers=args.workers,
        reserve=args.reserve,
    )
    try:
        return run_pull(plan=plan, out=out, settings=settings, max_requests=args.max_requests)
    except OddsApiError as error:
        logger.error("%s", redact(str(error), api_key))
        return 1


if __name__ == "__main__":
    sys.exit(main())
