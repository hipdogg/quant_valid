"""Build a U.S. daily quant report for Nasdaq and NYSE stocks."""
import argparse
import csv
import gzip
import io
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import fields
from datetime import datetime, time as midnight_time, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from quant_valid import (
    RECENT_RANKING, RECOMMENDATION_COUNT, Analysis, Bar, Plan, ReportPresentation,
    Stock, rank_by_recent_strength, rank_by_trend_efficiency, save_csv, save_report, screen,
)

MARKETS = {"Q": "NASDAQ", "N": "NYSE"}
API = "https://api.nasdaq.com/api"
CHART = "https://query1.finance.yahoo.com/v8/finance/chart"
DEFAULT_PER_EXCHANGE = 100
UNIVERSE_SNAPSHOT = Path(__file__).with_name("usa-universe.json")
SOURCE_NAMES = {"yahoo": "Yahoo Finance", "nasdaq": "Nasdaq"}
DIRECTORY = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt"
NY = ZoneInfo("America/New_York")
SEOUL = ZoneInfo("Asia/Seoul")
SCALE = 10_000
ORDER_TICK = SCALE // 100
MIN_TURNOVER = 2_000_000 * SCALE
SYMBOL = re.compile(r"[A-Z0-9]+(?:\.[A-Z0-9]+)?")
OTHER_SECURITY = re.compile(
    r"\b(?:warrants?|rights?|preferred|preference|notes?|debentures?|funds?|nextshares)\b"
    r"|\bunits(?:\s*(?:,|\(|$))",
    re.IGNORECASE,
)
HEADERS = {
    "Accept": "application/json,text/plain,*/*",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}


class SourceUnavailable(OSError):
    """A network or coverage failure that another provider may recover from."""


class SourceLimited(SourceUnavailable):
    def __init__(self, host, code, retry_after=None):
        message = f"{host} 요청 제한 (HTTP {code})"
        if retry_after:
            message += f" · 제공처 Retry-After {retry_after}"
        super().__init__(message)


class Pacer:
    def __init__(self, interval=0.4):
        self.interval = interval
        self.next_request = 0.0
        self.lock = Lock()
        self.stopped = Event()
        self.error = None

    def wait(self):
        with self.lock:
            self.stopped.wait(max(0, self.next_request - time.monotonic()))
            if self.error is not None:
                raise self.error
            self.next_request = time.monotonic() + self.interval

    def block(self, error):
        self.error = error
        self.stopped.set()


def fetch(url, *, pacer=None, **params):
    address = f"{url}?{urlencode(params)}" if params else url
    request = Request(address, headers=HEADERS)
    host = urlsplit(url).hostname
    for attempt in range(2):
        if pacer is not None:
            pacer.wait()
        try:
            with urlopen(request, timeout=20) as response:
                return response.read().decode("utf-8-sig")
        except OSError as error:
            if isinstance(error, HTTPError) and error.code in (403, 429):
                limited = SourceLimited(host, error.code,
                                        error.headers.get("Retry-After") if error.headers else None)
                if pacer is not None:
                    pacer.block(limited)
                raise limited from error
            if isinstance(error, HTTPError) and error.code < 500 and error.code != 408:
                raise
            if attempt == 1:
                reason = getattr(error, "reason", error)
                description = "응답 시간 초과" if isinstance(reason, TimeoutError) else f"연결 또는 응답 실패 ({reason})"
                raise SourceUnavailable(f"{host} {description}") from error
            time.sleep(1)


def parse_nasdaq(raw, path):
    payload = json.loads(raw)
    status = payload.get("status") if isinstance(payload, dict) else None
    if not isinstance(status, dict) or status.get("rCode") != 200:
        raise ValueError(f"{path}: Nasdaq 응답 상태 오류")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError(f"{path}: Nasdaq 데이터 누락")
    return data


def api_data(path, **params):
    return parse_nasdaq(fetch(f"{API}/{path}", **params), path)


def write_cache(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        with gzip.open(temp_path, "wt", encoding="utf-8") as output:
            output.write(raw)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def official_stocks(text):
    rows = csv.DictReader(io.StringIO(text), delimiter="|")
    stocks = {}
    for row in rows:
        market = MARKETS.get(row["Listing Exchange"])
        if market is None:
            continue
        code, name = row["Symbol"], row["Security Name"]
        if (row["Test Issue"] != "N" or row["ETF"] != "N" or row["NextShares"] != "N"
                or (market == "NASDAQ" and row["Financial Status"] != "N")
                or not SYMBOL.fullmatch(code) or OTHER_SECURITY.search(name)):
            continue
        stocks[code] = Stock(code, name, market, True)
    if not stocks:
        raise ValueError("미국 종목 목록이 비어 있습니다.")
    return stocks


def take_universe(stocks, per_exchange):
    selected = []
    for market in MARKETS.values():
        data = api_data("screener/stocks", exchange=market.lower(), tableonly="true",
                        sortColumn="marketCap", sortOrder="desc", limit=per_exchange + 75)
        caps = {}
        for row in data["table"]["rows"] or []:
            code = row["symbol"]
            if code not in stocks or stocks[code].market != market:
                continue
            value = str(row["marketCap"]).replace(",", "")
            if value.isdigit() and int(value) > 0:
                caps[code] = int(value)
        if len(caps) < per_exchange:
            raise ValueError(f"{market} 시가총액 목록 부족 ({len(caps)}/{per_exchange})")
        codes = sorted(caps, key=lambda code: (-caps[code], code))[:per_exchange]
        selected.extend(stocks[code] for code in codes)
    return selected



def snapshot_stocks(raw, per_exchange):
    snapshot = json.loads(raw)
    collected = []
    for market in MARKETS.values():
        stocks = [Stock(*row) for row in snapshot["stocks"] if row[2] == market]
        if len(stocks) < per_exchange:
            raise ValueError("보관 종목 목록으로 요청한 거래소별 조회 수를 채울 수 없습니다.")
        collected.extend(stocks[:per_exchange])
    return collected, snapshot["as_of"]


def load_universe(cache_dir, end, per_exchange):
    current = cache_dir / f"universe-{end}-{per_exchange}.json.gz"
    if current.exists():
        try:
            with gzip.open(current, "rt", encoding="utf-8") as source:
                return snapshot_stocks(source.read(), per_exchange)
        except (OSError, ValueError, TypeError, KeyError):
            pass
    try:
        stocks = take_universe(official_stocks(fetch(DIRECTORY)), per_exchange)
    except SourceUnavailable as error:
        for path in sorted(cache_dir.glob("universe-*.json.gz"), reverse=True):
            try:
                with gzip.open(path, "rt", encoding="utf-8") as source:
                    prior, as_of = snapshot_stocks(source.read(), per_exchange)
            except (OSError, ValueError, TypeError, KeyError):
                continue
            print(f"{error} · {as_of} 종목 목록 캐시 사용", file=sys.stderr)
            return prior, as_of
        try:
            stocks, as_of = snapshot_stocks(UNIVERSE_SNAPSHOT.read_text(encoding="utf-8"), per_exchange)
        except (OSError, ValueError, TypeError, KeyError):
            raise error
        print(f"{error} · {as_of} 기본 종목 목록 사용", file=sys.stderr)
        return stocks, as_of
    as_of = datetime.now(NY).date().isoformat()
    write_cache(current, json.dumps({"as_of": as_of, "stocks": stocks}, ensure_ascii=False))
    return stocks, as_of


def price_units(value):
    return int((Decimal(value) * SCALE).to_integral_value(rounding=ROUND_HALF_UP))


def add_bar(bars, day, opening, high, low, close, volume):
    bar = Bar(day, *(price_units(value) for value in (opening, high, low, close)), volume)
    if type(volume) is not int or volume < 0 or not (
        0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
    ):
        raise ValueError(f"{day} OHLCV 오류")
    if day in bars and bars[day] != bar:
        raise ValueError(f"{day} 일봉 중복 충돌")
    bars[day] = bar


def parse_chart(raw, expected_type, start, end):
    payload = json.loads(raw, parse_float=Decimal)
    chart = payload["chart"]
    if chart.get("error") or not chart.get("result"):
        raise ValueError("Yahoo Finance 차트 응답 오류")
    result = chart["result"][0]
    meta = result["meta"]
    if meta["currency"] != "USD" or meta["instrumentType"] != expected_type:
        raise ValueError("USD 주식·거래일 자료 확인 실패")
    timestamps = result.get("timestamp") or []
    if not timestamps:
        return {}
    quotes = result["indicators"]["quote"][0]
    columns = [quotes[name] for name in ("open", "high", "low", "close", "volume")]
    if any(len(column) != len(timestamps) for column in columns):
        raise ValueError("일봉 배열 길이 불일치")

    bars = {}
    for timestamp, opening, high, low, close, volume in zip(timestamps, *columns):
        day = datetime.fromtimestamp(timestamp, NY).date()
        if not start <= day <= end or None in (opening, high, low, close, volume):
            continue
        add_bar(bars, day, opening, high, low, close, volume)
    return bars


def parse_nasdaq_history(raw, start, end):
    data = parse_nasdaq(raw, "일봉")
    bars = {}
    for row in (data.get("tradesTable") or {}).get("rows") or []:
        day = datetime.strptime(row["date"], "%m/%d/%Y").date()
        if start <= day <= end:
            values = [row[key].strip().replace("$", "").replace(",", "")
                      for key in ("open", "high", "low", "close", "volume")]
            add_bar(bars, day, *values[:4], int(values[4]))
    return bars


def history(symbol, start, end, cache_dir, *, expected_type="EQUITY", source="yahoo", pacer=None):
    # Nasdaq uses a dot for class shares, while Yahoo uses a hyphen.
    provider_code = symbol.replace(".", "-") if source == "yahoo" else symbol
    folder = cache_dir if source == "yahoo" else cache_dir / source
    cache_path = folder / f"{provider_code}-{start}-{end}.json.gz"

    def parse(raw):
        if source == "yahoo":
            return parse_chart(raw, expected_type, start, end)
        return parse_nasdaq_history(raw, start, end)

    if cache_path.exists():
        try:
            with gzip.open(cache_path, "rt", encoding="utf-8") as stored:
                return parse(stored.read())
        except (OSError, ValueError, TypeError, KeyError, InvalidOperation, OverflowError):
            pass

    if source == "yahoo":
        after = end + timedelta(days=1)
        first = int(datetime.combine(start, midnight_time(), tzinfo=NY).timestamp())
        stop = int(datetime.combine(after, midnight_time(), tzinfo=NY).timestamp())
        raw = fetch(f"{CHART}/{quote(provider_code, safe='-')}", pacer=pacer, period1=first, period2=stop,
                    interval="1d", events="splits")
    else:
        raw = fetch(f"{API}/quote/{quote(provider_code, safe='.')}/historical", pacer=pacer,
                    assetclass="etf" if expected_type == "ETF" else "stocks",
                    fromdate=start.isoformat(), todate=end.isoformat(), limit=150)

    bars = parse(raw)
    # Avoid freezing an incomplete final session in the cache.
    if (end in bars and bars[end].volume > 0
            or expected_type == "ETF" and bars and (end - max(bars)).days <= 3):
        write_cache(cache_path, raw)
    return bars


def usd_tick(_price):
    return ORDER_TICK


def completed_sessions(start, end, cache_dir, source, pacer):
    bars = history("SPY", start, end, cache_dir, expected_type="ETF", source=source, pacer=pacer)
    dates = sorted(day for day, bar in bars.items() if bar.volume > 0)
    if len(dates) < 61 or (end - dates[-1]).days > 7:
        raise SourceUnavailable(f"{SOURCE_NAMES[source]} SPY 일봉에서 최신 미국 거래일 확인 부족")
    return dates


def screen_usa(stocks, data, dates):
    plans, inputs = [], {}
    missing_history = large_jumps = 0
    session = dates[-1]
    for stock in stocks:
        available = data.get(stock)
        if available is None:
            continue
        bars = [available.get(day) for day in dates[-61:]]
        if any(bar is None or bar.volume == 0 for bar in bars):
            missing_history += 1
            continue
        if bars[-1].close < SCALE:
            continue
        # The source does not identify corporate actions in these rows.
        if any(abs(price / previous.close - 1) > .4 for previous, bar in zip(bars, bars[1:])
               for price in (bar.open, bar.close)):
            large_jumps += 1
            continue
        plan = screen(stock, bars, session, min_turnover=MIN_TURNOVER, price_tick=usd_tick)
        if plan:
            plans.append(plan)
            inputs[stock] = bars
    ranked = rank_by_recent_strength(rank_by_trend_efficiency(plans, inputs))
    picks = sorted(ranked, key=lambda plan: (-plan.score, plan.stock.code))[:RECOMMENDATION_COUNT]
    return len(plans), picks, missing_history, large_jumps


def dollars(value):
    return format(Decimal(value) / SCALE, "f")


def save_pick_csv(path, report):
    price_fields = {"close", "entry", "stop", "target", "turnover20_krw"}
    columns = [field.name for field in fields(Plan) if field.name != "stock"]
    save_csv(path, ("rank", *Stock._fields,
                    *("turnover20_usd" if key == "turnover20_krw" else key for key in columns)),
             ((index, *plan.stock,
               *(dollars(getattr(plan, key)) if key in price_fields else getattr(plan, key)
                 for key in columns)) for index, plan in enumerate(report.picks, 1)))


def analyze_source(end, stocks, workers, bars_csv, cache_dir, source):
    pacer = Pacer()
    dates = completed_sessions(end - timedelta(days=126), end, cache_dir, source, pacer)
    start = dates[-1] - timedelta(days=119)
    dates = [day for day in dates if day >= start]

    data, failures = {}, Counter()
    per_exchange = len(stocks) // len(MARKETS)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(history, stock.code, start, dates[-1], cache_dir,
                            source=source, pacer=pacer): stock for stock in stocks}
        try:
            for count, job in enumerate(as_completed(jobs), 1):
                stock = jobs[job]
                try:
                    data[stock] = job.result()
                except SourceLimited:
                    raise
                except (OSError, ValueError, TypeError, KeyError, InvalidOperation, OverflowError) as error:
                    failures[stock.market] += 1
                    if sum(failures.values()) <= 10:
                        print(f"{stock.code}: {error}", file=sys.stderr)
                    if failures[stock.market] / per_exchange > .05:
                        raise SourceUnavailable(
                            f"{SOURCE_NAMES[source]} {stock.market} 일봉 수집 실패율 5% 초과"
                            f" ({failures[stock.market]}/{per_exchange}) · {error}"
                        ) from error
                if count % 100 == 0 or count == len(jobs):
                    print(f"{SOURCE_NAMES[source]} 일봉 {count:,}/{len(jobs):,} · "
                          f"수집 실패 {sum(failures.values()):,}", file=sys.stderr, flush=True)
        except SourceUnavailable as error:
            pacer.block(error)
            for pending in jobs:
                pending.cancel()
            raise

    for market in MARKETS.values():
        current = sum(stock.market == market and dates[-1] in bars and bars[dates[-1]].volume > 0
                      for stock, bars in data.items())
        if current / per_exchange < .8:
            raise SourceUnavailable(
                f"{SOURCE_NAMES[source]} {market} 기준 거래일 확인 부족"
                f" ({current}/{per_exchange}, 수집 실패 {failures[market]})"
            )

    if bars_csv:
        save_csv(bars_csv, (*Stock._fields, *Bar._fields),
                 ((*stock, bar.day, *(dollars(price) for price in bar[1:5]), bar.volume)
                  for stock, bars in sorted(data.items()) for bar in sorted(bars.values())))

    eligible, picks, missing, jumps = screen_usa(stocks, data, dates)
    print(f"연속 유효 일봉 부족 {missing}종목 · 가격 단절 추가 제외 {jumps}종목", file=sys.stderr)
    report = Analysis(start, dates[-1], dates[-1], len(stocks), len(data), eligible, picks, ranking=RECENT_RANKING)
    return report, missing, jumps


def analyze(end, per_exchange, workers, bars_csv, cache_dir, source="auto"):
    stocks, as_of = load_universe(cache_dir, end, per_exchange)
    errors = []
    available = ("yahoo", "nasdaq") if source == "auto" else (source,)
    for provider in available:
        print(f"{SOURCE_NAMES[provider]} 일봉 확인 중", file=sys.stderr, flush=True)
        try:
            result = analyze_source(end, stocks, workers, bars_csv, cache_dir, provider)
            return (*result, provider, as_of)
        except SourceUnavailable as error:
            errors.append(str(error))
            print(str(error), file=sys.stderr)
    raise ValueError(" / ".join(errors) + " · 새 보고서를 생성하지 못했습니다.")


def main():
    parser = argparse.ArgumentParser(description="NASDAQ·NYSE 미국 일일 퀀트 투자 보고서")
    parser.add_argument("--per-exchange", type=int, default=DEFAULT_PER_EXCHANGE, metavar="1–1000",
                        help=f"거래소별 시가총액 상위 조회 수 (기본값 {DEFAULT_PER_EXCHANGE})")
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=6, metavar="1–32")
    parser.add_argument("--source", choices=("auto", "yahoo", "nasdaq"), default="auto",
                        help="일봉 제공처 (기본값 auto: Yahoo 제한 시 Nasdaq)")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".quant-usa-cache"))
    parser.add_argument("--csv", type=Path, help="후보 CSV (가격·추정 거래대금 USD)")
    parser.add_argument("--bars-csv", type=Path, help="일봉 CSV (가격 USD)")
    args = parser.parse_args()
    if not 1 <= args.per_exchange <= 1000:
        parser.error("--per-exchange는 1~1000이어야 합니다.")
    if args.csv and args.bars_csv and args.csv.resolve() == args.bars_csv.resolve():
        parser.error("후보 CSV와 일봉 CSV는 서로 다른 경로를 지정하세요.")

    try:
        end = datetime.now(NY).date() - timedelta(days=1)
        report, missing, jumps, provider, universe_date = analyze(
            end, args.per_exchange, args.workers, args.bars_csv, args.cache_dir, args.source,
        )
        title = f"미국주식 · NASDAQ / NYSE 거래소별 시가총액 상위 {args.per_exchange}개"
        presentation = ReportPresentation(
            market=title, liquidity="200만 달러", price_scale=SCALE,
            source=f"Nasdaq 종목 목록·시가총액 및 {SOURCE_NAMES[provider]} 일봉",
            validation="국내 전략과 동일한 점수·보유 규칙을 적용했으며, 미국 시장의 과거 수익성은 별도로 검증하지 않았습니다.",
            note=f"미국 동부시간 전날까지 조회한 완료 일봉을 사용합니다. 기준일은 SPY 일봉의 최근 거래일입니다. "
                 f"종목 목록 수집일 {universe_date}. 종가 1달러 이상, 연속 61거래일 일봉을 사용합니다. 이력 부족 {missing}종목, 가격 단절 {jumps}종목.",
        )
        path = args.report_dir / f"quant-usa-report-{report.session}.html"
        save_report(path, report, datetime.now(SEOUL), presentation)
        if args.csv:
            save_pick_csv(args.csv, report)
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation, OverflowError) as error:
        parser.exit(1, f"미국 분석 실패: {error}\n")

    print(f"미국 기준 거래일 {report.session} · 수집 성공 {report.received:,}/{report.total:,}종목 · "
          f"조건 충족 {report.eligible}종목 · 선정 {len(report.picks)}종목")
    for number, plan in enumerate(report.picks, 1):
        prices = " / ".join(presentation.price(price) for price in (plan.entry, plan.stop, plan.target))
        print(f"{number:2} {plan.stock.market:6} {plan.stock.code:7} {prices} · 점수 {plan.score:.2f}")
    print(f"보고서 저장: {path.resolve()}")


if __name__ == "__main__":
    main()
