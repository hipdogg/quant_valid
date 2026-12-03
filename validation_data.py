"""Public daily bars, frozen-input cache and quote quality checks."""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from market_filter import MARKETS
from quant_valid import Bar, Stock, fetch, listed_stocks

SOURCE = "https://api.finance.naver.com/siseJson.naver"
CODE = re.compile(r"[0-9][0-9A-Z]{5}")
DISCONTINUITY = 0.35


def write_cache(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        name = Path(temporary.name)
    try:
        with gzip.open(name, "wb") as stream:
            stream.write(data)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def read_cache(path):
    with gzip.open(path, "rb") as stream:
        return stream.read()


def source_rows(symbol, start, end):
    raw = fetch(SOURCE, symbol=symbol, requestType=1, timeframe="day",
                startTime=start.strftime("%Y%m%d"), endTime=end.strftime("%Y%m%d")).strip()
    if raw == "[]":
        return []
    head, separator, rest = raw.partition("]")
    if not separator or not head.startswith("[[") or "날짜" not in head:
        raise ValueError(f"{symbol}: 제공자 일봉 형식 오류")
    rest = rest.strip()
    if rest == "]":
        return []
    if not rest.startswith(","):
        raise ValueError(f"{symbol}: 제공자 일봉 본문 오류")
    rows = json.loads("[" + rest[1:])
    if not isinstance(rows, list):
        raise ValueError(f"{symbol}: 제공자 일봉 목록 오류")
    return rows


def collect(cache, start, end, workers):
    if not start <= end < datetime.now(ZoneInfo("Asia/Seoul")).date():
        raise ValueError("종료일은 한국시간 기준 어제까지 지정할 수 있습니다.")
    folder = cache / f"naver-v1-{start}-{end}"
    folder.mkdir(parents=True, exist_ok=True)
    universe_file = folder / "universe.json.gz"
    if universe_file.exists():
        snapshot = json.loads(read_cache(universe_file))
    else:
        listings = [stock for market in MARKETS for stock in listed_stocks(market)]
        counts = Counter(stock.code for stock in listings)
        snapshot = {
            "captured": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
            "duplicate_listings": sum(count - 1 for count in counts.values() if count > 1),
            "stocks": [stock for stock in listings if counts[stock.code] == 1],
        }
        write_cache(universe_file, json.dumps(snapshot, ensure_ascii=False).encode())

    symbols = [*MARKETS, *(row[0] for row in snapshot["stocks"])]
    if any(not CODE.fullmatch(symbol) for symbol in symbols[2:]):
        raise ValueError("캐시 종목코드 오류")

    def download(symbol):
        path = folder / f"{symbol}.json.gz"
        if not path.exists():
            rows = source_rows(symbol, start, end)
            write_cache(path, json.dumps(rows, separators=(",", ":")).encode())

    failures = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(download, symbol): symbol for symbol in set(symbols)}
        for count, result in enumerate(as_completed(jobs), 1):
            symbol = jobs[result]
            try:
                result.result()
            except (OSError, ValueError) as error:
                failures[symbol] = str(error)
            if count % 500 == 0 or count == len(jobs):
                print(f"일봉 캐시 {count:,}/{len(jobs):,} · 실패 {len(failures):,}",
                      file=sys.stderr, flush=True)
    return folder


@dataclass
class Dataset:
    stocks: dict
    quotes: dict
    blocked: dict
    indices: dict
    quality: dict


def row_date(value):
    if isinstance(value, str) and len(value) == 8 and value.isascii() and value.isdigit():
        return date(int(value[:4]), int(value[4:6]), int(value[6:]))
    raise ValueError("날짜 오류")


def clean_stock(rows, dates, quality):
    """Keep explicit zero-volume bars on their actual day and quarantine conflicts."""
    observations, invalid = {}, set()
    first, last = dates[0], dates[-1]
    calendar = set(dates)
    for row in rows:
        if not isinstance(row, (list, tuple)):
            quality["invalid_rows"] += 1
            continue
        try:
            day = row_date(row[0])
        except (ValueError, IndexError, TypeError):
            quality["invalid_rows"] += 1
            continue
        if day not in calendar:
            if first <= day <= last:
                quality["outside_calendar"] += 1
            continue
        values = row[1:6]
        if len(values) != 5 or any(type(value) is not int for value in values):
            quality["invalid_rows"] += 1
            invalid.add(day)
            continue
        opening, high, low, close, volume = values
        if volume < 0 or not 0 < low <= min(opening, close) <= max(opening, close) <= high:
            # Some suspended sessions have a reference close but no OHLC.
            if volume == 0 and close > 0 and opening == high == low == 0:
                quality["zero_no_ohlc"] += 1
            else:
                quality["invalid_rows"] += 1
            invalid.add(day)
            continue
        bar = Bar(day, *values)
        existing = observations.get(day)
        if existing is not None:
            quality["duplicate_rows"] += 1
            if bar != existing:
                quality["conflicting_rows"] += 1
                invalid.add(day)
        else:
            observations[day] = bar

    clean, suspect = {}, set()
    previous = None
    for day, bar in sorted(observations.items()):
        if day in invalid:
            continue
        if previous is not None and any(
            abs(price / previous - 1) > DISCONTINUITY for price in (bar.open, bar.close)
        ):
            suspect.add(day)
            quality["suspect_discontinuities"] += 1
        else:
            clean[day] = bar
            quality["zero_volume_valid"] += bar.volume == 0
        # Start a new scale after a suspect jump. The suspect day itself cannot trade.
        previous = bar.close
    if observations:
        begin = min(observations)
        quality["missing_after_first"] += sum(
            day >= begin and day not in observations and day not in invalid for day in dates
        )
    return clean, suspect


def index_closes(rows, start, end):
    prices, conflicts = {}, set()
    for row in rows:
        if not isinstance(row, (list, tuple)):
            continue
        try:
            day, close = row_date(row[0]), row[4]
        except (IndexError, ValueError, TypeError):
            continue
        if not (start <= day <= end and type(close) in (float, int) and isfinite(close) and close > 0):
            continue
        if day in prices and prices[day] != close:
            conflicts.add(day)
        prices[day] = close
    return {day: value for day, value in prices.items() if day not in conflicts}


def read_dataset(folder, start, end):
    snapshot_raw = read_cache(folder / "universe.json.gz")
    snapshot = json.loads(snapshot_raw)
    digest = hashlib.sha256(snapshot_raw)
    indices = {}
    for market in MARKETS:
        path = folder / f"{market}.json.gz"
        raw = read_cache(path) if path.exists() else b"[]"
        digest.update(raw)
        indices[market] = index_closes(json.loads(raw), start, end)
    dates = sorted(set().union(*(set(series) for series in indices.values())))
    if len(dates) < 62:
        raise ValueError("공식 지수 시세로 거래일 62개 이상을 확인할 수 없습니다.")

    quality = Counter()
    stocks, quotes, blocked = {}, {day: {} for day in dates}, defaultdict(set)
    failed, excluded = [], []
    for code, name, market, _ in sorted(snapshot["stocks"]):
        path = folder / f"{code}.json.gz"
        digest.update(code.encode())
        try:
            raw = read_cache(path)
            digest.update(raw)
            rows = json.loads(raw)
            if not isinstance(rows, list):
                raise ValueError("일봉 목록 형식 오류")
        except (OSError, ValueError):
            failed.append(code)
            continue
        bars, suspect = clean_stock(rows, dates, quality)
        if not bars:
            excluded.append(code)
            continue
        stocks[code] = Stock(code, name, market, True)
        for day, bar in bars.items():
            quotes[day][code] = bar
        for day in suspect:
            blocked[day].add(code)

    if not stocks:
        raise ValueError("사용할 수 있는 종목 일봉이 없습니다.")
    metadata = dict(quality)
    metadata.update({
        "source": SOURCE,
        "requested_start": str(start), "requested_end": str(end),
        "listing_snapshot": snapshot["captured"],
        "listed": len(snapshot["stocks"]), "usable": len(stocks),
        "duplicate_listings": snapshot["duplicate_listings"],
        "failed_symbols": failed, "excluded_symbols": excluded,
        "index_day_counts": {market: len(series) for market, series in indices.items()},
        "input_sha256": digest.hexdigest(),
    })
    return Dataset(stocks, quotes, blocked, indices, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="검증용 공공 시세 캐시 수집")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".validation-cache"))
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    args = parser.parse_args()
    print(collect(args.cache, args.start, args.end, args.workers))
