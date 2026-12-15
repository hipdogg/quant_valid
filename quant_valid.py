"""Screen KOSPI and KOSDAQ stocks using completed daily bars."""
import argparse
import ast
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields, replace
from datetime import date, datetime, timedelta
from html import escape
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple, Optional
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from market_filter import MARKET_SMA, MARKETS, market_trends

RECENT_RANKING = "recent-strength"
TREND_RANKING = "trend-efficiency"
BASELINE_RANKING = "baseline"
MULTIFACTOR_RANKING = "multifactor"
VOLATILITY_BREAKOUT_RANKING = "volatility-breakout"
DEFAULT_MARKETS = ("KOSPI",)
RECOMMENDATION_COUNT = 10
VOLATILITY_BREAKOUT_COUNT = 5
VOLATILITY_BREAKOUT_K = 0.5
VOLATILITY_BREAKOUT_MIN_TURNOVER = 5_000_000_000
VOLATILITY_BREAKOUT_MAX_CLOSE = 100_000
VOLATILITY_BREAKOUT_COST = 0.003
MAX_HOLD_SESSIONS = 10
HOLD_HORIZONS = (10, 20)
DEFAULT_KR_HOLD_DAYS = 20
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "kospi-ridge-20.json"
RECENT_WEIGHT = 0.2


class Stock(NamedTuple):
    code: str
    name: str
    market: str
    tradable: bool


class Bar(NamedTuple):
    day: date
    open: int
    high: int
    low: int
    close: int
    volume: int


@dataclass(frozen=True)
class Plan:
    stock: Stock
    day: date
    close: int
    entry: int
    stop: int
    target: int
    score: float
    return20_pct: float
    return60_pct: float
    atr14_pct: float
    turnover20_krw: int
    reward_risk: float
    trend_efficiency: Optional[float] = None
    momentum_percentile: Optional[float] = None
    efficiency_percentile: Optional[float] = None
    return5_pct: Optional[float] = None
    return5_percentile: Optional[float] = None
    forecast_return: Optional[float] = None
    forecast_downside: Optional[float] = None
    forecast_net: Optional[float] = None
    execution_policy: Optional[str] = None
    execution_odds: Optional[tuple] = None
    regime: Optional[str] = None
    breakout_add: Optional[float] = None
    previous_range: Optional[int] = None
    noise20: Optional[float] = None
    past_breakout_return_pct: Optional[float] = None
    relative_volume: Optional[float] = None
    trend_ok: Optional[bool] = None


def fetch(url, **params):
    request = Request(
        f"{url}?{urlencode(params)}",
        headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=12) as response:
                data = response.read()
                try:
                    return data.decode("utf-8-sig")
                except UnicodeDecodeError:
                    charset = response.headers.get_content_charset()
                    if charset not in ("euc-kr", "cp949"):
                        raise
                    return data.decode(charset)
        except OSError as error:
            if attempt == 2 or (
                isinstance(error, HTTPError) and error.code < 500
                and error.code not in (408, 429)
            ):
                raise
            time.sleep(2 ** attempt)


def listed_stocks(market):
    endpoint = f"https://m.stock.naver.com/api/stocks/marketValue/{market}"
    def fetch_page(page):
        payload = json.loads(fetch(endpoint, page=page, pageSize=100))
        if not payload["stocks"] or payload["page"] != page:
            raise ValueError(f"{market} 목록 페이지 {page} 누락")
        return payload

    first = fetch_page(1)
    total = int(first["totalCount"])
    page_count = math.ceil(total / first["pageSize"])
    with ThreadPoolExecutor(max_workers=6) as pool:
        remaining_pages = list(pool.map(fetch_page, range(2, page_count + 1)))
    rows = {row["itemCode"]: row for payload in (first, *remaining_pages)
            for row in payload["stocks"]}
    if len(rows) < total * 0.98:
        raise ValueError(f"{market} 목록이 수집 중 변경되었습니다")
    if len(rows) < total:
        print(f"{market} 목록 중복 또는 변경: {len(rows):,}/{total:,}건 확인",
              file=sys.stderr, flush=True)
    return [
        Stock(code, row["stockName"], market, row["tradableStatusCode"] == "ok")
        for code, row in rows.items()
        if row["stockEndType"] == "stock" and re.fullmatch(r"[0-9][0-9A-Z]{5}", code)
    ]


def history(stock, start, end, calendar=None):
    if calendar is not None:
        from validation_data import clean_stock, source_rows

        bars, _ = clean_stock(source_rows(stock.code, start, end), calendar, Counter())
        return list(bars.values())
    raw = fetch(
        "https://api.finance.naver.com/siseJson.naver",
        symbol=stock.code, requestType=1, timeframe="day",
        startTime=start.strftime("%Y%m%d"), endTime=end.strftime("%Y%m%d"),
    )
    # The provider uses Python-style quoted strings in its header.
    rows = ast.literal_eval(raw.strip())
    if not isinstance(rows, list) or (rows and rows[0][0] != "날짜"):
        raise ValueError("일봉 응답 형식이 변경되었습니다")
    bars = {}
    for day, opening, high, low, close, volume, *_ in rows[1:]:
        session = datetime.strptime(day, "%Y%m%d").date()
        if not start <= session <= end:
            continue
        bar = Bar(session, *map(int, (opening, high, low, close, volume)))
        if bar.volume == 0:
            continue
        if not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high:
            raise ValueError(f"{session} OHLC 오류")
        if bar.volume < 0:
            raise ValueError(f"{session} 거래량 오류")
        bars[session] = bar
    return sorted(bars.values())


def tick(price):
    for ceiling, step in ((2000, 1), (5000, 5), (20000, 10),
                          (50000, 50), (200000, 100), (500000, 500)):
        if price < ceiling:
            return step
    return 1000


def atr14(bars):
    return statistics.mean(
        max(bar.high - bar.low, abs(bar.high - previous.close), abs(bar.low - previous.close))
        for previous, bar in zip(bars[-15:-1], bars[-14:])
    )


def trade_levels(high, atr, price_tick=tick):
    # Buy only on a break above the most recent session high.
    step = price_tick(high)
    entry = (high // step + 1) * step
    raw_stop = entry - 1.5 * atr
    step = price_tick(raw_stop)
    stop = math.floor(raw_stop / step) * step
    raw_target = entry + 2 * (entry - stop)
    step = price_tick(raw_target)
    target = math.ceil(raw_target / step) * step
    return entry, stop, target


def screen(stock, bars, session, *, min_turnover=2_000_000_000, price_tick=tick,
           require_trend=True):
    if not stock.tradable or len(bars) < 61 or bars[-1].day != session:
        return None
    close = bars[-1].close
    sma20 = statistics.mean(bar.close for bar in bars[-20:])
    sma60 = statistics.mean(bar.close for bar in bars[-60:])
    momentum20 = close / bars[-21].close - 1
    momentum60 = close / bars[-61].close - 1
    turnover = int(statistics.median(bar.close * bar.volume for bar in bars[-20:]))
    atr = atr14(bars)
    volatility = atr / close
    trend_ok = close > sma20 > sma60 and momentum20 > 0 and momentum60 > 0
    if not ((trend_ok or not require_trend)
            and turnover >= min_turnover and 0.005 <= volatility <= 0.07):
        return None

    entry, stop, target = trade_levels(bars[-1].high, atr, price_tick)
    score = (0.6 * momentum20 + 0.4 * momentum60) / volatility
    return Plan(stock, session, close, entry, stop, target, score, 100 * momentum20,
                100 * momentum60, 100 * volatility, turnover, (target - entry) / (entry - stop),
                trend_ok=trend_ok)


def percentiles(values):
    """Assign 0–1 ranks with tied values receiving their average rank."""
    ranked = sorted(values.items(), key=lambda item: item[1])
    scores = {}
    lower = 0
    for _, group in groupby(ranked, key=lambda item: item[1]):
        ties = list(group)
        rank = (lower + (len(ties) - 1) / 2) / (len(ranked) - 1) if len(ranked) > 1 else 0.5
        for code, _ in ties:
            scores[code] = rank
        lower += len(ties)
    return scores


def rank_by_trend_efficiency(plans, bars_by_stock):
    momentum = {}
    efficiency = {}
    recent = {}
    for plan in plans:
        bars = bars_by_stock[plan.stock]
        closes = [bar.close for bar in bars if bar.day <= plan.day][-21:]
        if len(closes) != 21:
            raise ValueError(f"{plan.stock.code}: 추세 효율 계산에 일봉 21개가 필요합니다.")
        movement = sum(abs(current - previous) for previous, current in zip(closes, closes[1:]))
        momentum[plan.stock.code] = 0.6 * plan.return20_pct + 0.4 * plan.return60_pct
        efficiency[plan.stock.code] = (closes[-1] - closes[0]) / movement if movement else 0
        recent[plan.stock.code] = (closes[-1] / closes[-6] - 1) * 100

    momentum_ranks = percentiles(momentum)
    efficiency_ranks = percentiles(efficiency)
    return [
        replace(
            plan,
            score=0.7 * momentum_ranks[plan.stock.code] + 0.3 * efficiency_ranks[plan.stock.code],
            trend_efficiency=efficiency[plan.stock.code],
            momentum_percentile=momentum_ranks[plan.stock.code],
            efficiency_percentile=efficiency_ranks[plan.stock.code],
            return5_pct=recent[plan.stock.code],
        )
        for plan in plans
    ]


def rank_by_recent_strength(trend_scored):
    recent_ranks = percentiles({plan.stock.code: plan.return5_pct for plan in trend_scored})
    return [
        replace(plan, score=(1 - RECENT_WEIGHT) * plan.score + RECENT_WEIGHT * recent_ranks[plan.stock.code],
                return5_percentile=recent_ranks[plan.stock.code])
        for plan in trend_scored
    ]


def breakout_add(bar):
    """Amount to add to the next session's open for a volatility-breakout order."""
    return (bar.high - bar.low) * VOLATILITY_BREAKOUT_K


def rank_by_volatility_breakout(plans, bars_by_stock):
    """Rank candidates for: buy open + 0.5 * previous range, sell next open.

    Percentiles are calculated over the liquid basic-screen universe before the
    trend and 5bn-KRW turnover eligibility filters are applied in ``analyze``.
    The past-performance factor replays the same order over the latest 60 buy
    sessions whose next-open exit is already known on the signal day.  An
    unfilled order contributes zero and a filled order is charged a 0.3%
    round-trip cost assumption.
    """
    if not plans:
        return []
    trend_scored = rank_by_trend_efficiency(plans, bars_by_stock)
    features = {}
    for plan in trend_scored:
        bars = [bar for bar in bars_by_stock[plan.stock] if bar.day <= plan.day]
        if len(bars) < 62:
            raise ValueError(f"{plan.stock.code}: 변동성 돌파 계산에 일봉 62개가 필요합니다.")
        noise = statistics.mean(
            1 - abs(bar.close - bar.open) / max(1, bar.high - bar.low)
            for bar in bars[-20:]
        )
        past_returns = []
        for buy_index in range(len(bars) - 61, len(bars) - 1):
            previous, buy, sell = bars[buy_index - 1], bars[buy_index], bars[buy_index + 1]
            trigger = buy.open + breakout_add(previous)
            past_returns.append(
                sell.open / trigger - 1 - VOLATILITY_BREAKOUT_COST
                if buy.high >= trigger else 0.0
            )
        relative_volume = (
            statistics.mean(bar.volume for bar in bars[-5:])
            / max(1, statistics.median(bar.volume for bar in bars[-20:]))
        )
        features[plan.stock.code] = {
            "noise": noise,
            "past_return": statistics.mean(past_returns),
            "relative_volume": relative_volume,
            "last": bars[-1],
        }

    past_ranks = percentiles({code: value["past_return"] for code, value in features.items()})
    noise_ranks = percentiles({code: -value["noise"] for code, value in features.items()})
    volume_ranks = percentiles({code: value["relative_volume"] for code, value in features.items()})
    ranked = []
    for plan in trend_scored:
        code = plan.stock.code
        value = features[code]
        add = breakout_add(value["last"])
        ranked.append(replace(
            plan,
            # The executable trigger cannot be fixed before the next open.
            # Keep entry only as a close-based reference and clear the old
            # stop/target plan, which this strategy does not use.
            entry=math.ceil(plan.close + add),
            stop=0,
            target=0,
            reward_risk=0.0,
            score=(0.35 * past_ranks[code] + 0.30 * plan.score
                   + 0.20 * noise_ranks[code] + 0.15 * volume_ranks[code]),
            breakout_add=add,
            previous_range=value["last"].high - value["last"].low,
            noise20=value["noise"],
            past_breakout_return_pct=100 * value["past_return"],
            relative_volume=value["relative_volume"],
        ))
    return ranked


def save_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


@dataclass(frozen=True)
class Analysis:
    start: date
    end: date
    session: date
    total: int
    received: int
    eligible: int
    picks: list[Plan]
    market_states: Optional[dict[str, Optional[bool]]] = None
    ranking: str = BASELINE_RANKING
    markets: tuple = DEFAULT_MARKETS
    trained_through: Optional[date] = None
    hold_days: int = MAX_HOLD_SESSIONS
    model_kind: Optional[str] = None


def analyze(end, workers, bars_csv=None, market_filter=False, ranking=RECENT_RANKING,
            markets=DEFAULT_MARKETS, model=None):
    if ranking == VOLATILITY_BREAKOUT_RANKING and (markets != DEFAULT_MARKETS or market_filter):
        raise ValueError("변동성 돌파 모드는 코스피 전용이며 자체 20일 시장 필터를 사용합니다.")
    start = end - timedelta(days=199 if ranking == VOLATILITY_BREAKOUT_RANKING else 119)
    stocks = []
    calendar = None
    if ranking == MULTIFACTOR_RANKING:
        from validation_data import index_closes, source_rows

        if markets != DEFAULT_MARKETS or model is None or market_filter:
            raise ValueError("멀티팩터 모드는 코스피 전용 모델과 자체 시장 국면을 사용합니다.")
        index = index_closes(source_rows("KOSPI", start, end), start, end)
        calendar = sorted(index)
        if len(calendar) < 61:
            raise ValueError("코스피 지수 일봉이 61개 미만입니다.")
    for market in markets:
        listed = sorted(listed_stocks(market))
        stocks.extend(listed)
        print(f"{market} {len(listed):,}종목", file=sys.stderr, flush=True)

    data, failures = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        requests = {pool.submit(history, stock, start, end, *([calendar] if calendar is not None else [])): stock
                    for stock in stocks}
        for count, result in enumerate(as_completed(requests), 1):
            stock = requests[result]
            try:
                data[stock] = result.result()
            except (OSError, ValueError, SyntaxError, TypeError, IndexError) as error:
                failures.append((stock, str(error)))
            if count % 250 == 0 or count == len(stocks):
                print(f"일봉 수집 {count:,}/{len(stocks):,} (실패 {len(failures):,})",
                      file=sys.stderr, flush=True)

    if bars_csv:
        save_csv(bars_csv, (*Stock._fields, *Bar._fields),
                 ((*stock, *bar) for stock in sorted(data) for bar in data[stock]))
    for stock, error in failures[:10]:
        print(f"수집 실패 {stock.code} {stock.name}: {error}", file=sys.stderr)
    for market in markets:
        total = sum(stock.market == market for stock in stocks)
        missing = sum(stock.market == market for stock, _ in failures)
        if not total or missing / total > 0.05:
            raise ValueError(f"{market} 일봉 수집 실패율이 5%를 초과했습니다")

    sessions = Counter(bars[-1].day for bars in data.values() if bars)
    if not sessions:
        raise ValueError("수집된 유효 일봉이 없습니다")
    session, count = sessions.most_common(1)[0]
    if (end - session).days > 7 or count < 0.8 * len(stocks):
        raise ValueError(f"최신 거래일을 충분히 확인할 수 없습니다 ({session}, {count}종목)")

    if ranking == MULTIFACTOR_RANKING:
        from multifactor_features import factor_rows, levels, market_breadth
        from multifactor_model import forecast

        if session != calendar[-1] or session <= model.trained_through:
            raise ValueError("지수와 종목의 기준 거래일이 일치하고 학습 종료일보다 뒤여야 합니다.")
        dates = calendar[-61:]
        aligned = {stock.code: bars[-61:] for stock, bars in data.items()
                   if [bar.day for bar in bars[-61:]] == dates}
        # Breadth only needs the same two dated endpoints used in the backtest.
        past = {stock.code: bar for stock, bars in data.items()
                for bar in bars if bar.day == dates[-21]}
        current = {stock.code: bars[-1] for stock, bars in data.items() if bars and bars[-1].day == session}
        plans = [plan for stock in data if stock.code in aligned and current[stock.code].volume
                 and (plan := screen(stock, aligned[stock.code], session))]
        x, regime = factor_rows(plans, aligned, [index[day] for day in dates], market_breadth(current, past))
        menus = [levels(plan, aligned[plan.stock.code]) for plan in plans]
        scored = forecast(x, menus, regime, model)
        picks = sorted((p for p in scored if p.score > 0),
                       key=lambda p: (-p.score, p.stock.code))[:RECOMMENDATION_COUNT]
        return Analysis(start, end, session, len(stocks), len(data), len(plans), picks, ranking=ranking,
                        markets=markets, trained_through=model.trained_through, hold_days=model.horizon,
                        model_kind=model.order.kind)
    if ranking == VOLATILITY_BREAKOUT_RANKING:
        basic = [plan for stock, bars in data.items()
                 if (plan := screen(stock, bars, session, require_trend=False))]
        ranked = rank_by_volatility_breakout(basic, data)
        eligible = [plan for plan in ranked if plan.trend_ok
                    and plan.close <= VOLATILITY_BREAKOUT_MAX_CLOSE
                    and plan.turnover20_krw >= VOLATILITY_BREAKOUT_MIN_TURNOVER]
        picks = sorted(eligible, key=lambda plan: (-plan.score, plan.stock.code))[
            :VOLATILITY_BREAKOUT_COUNT]
        states = {"KOSPI": kospi_above_sma20(start, session)}
        return Analysis(start, end, session, len(stocks), len(data), len(eligible), picks,
                        states, ranking, markets, hold_days=1)
    plans = [plan for stock, bars in data.items() if (plan := screen(stock, bars, session))]
    if ranking != BASELINE_RANKING:
        plans = rank_by_trend_efficiency(plans, data)
    if ranking == RECENT_RANKING:
        plans = rank_by_recent_strength(plans)
    states = None
    if market_filter:
        dates = {bar.day for bars in data.values() for bar in bars if bar.day <= session}
        states = current_market_states(start, session, dates, markets)
        plans = [plan for plan in plans if states[plan.stock.market] is True]
    picks = sorted(plans, key=lambda plan: (-plan.score, plan.stock.code))[:RECOMMENDATION_COUNT]
    return Analysis(start, end, session, len(stocks), len(data), len(plans), picks, states, ranking, markets,
                    hold_days=DEFAULT_KR_HOLD_DAYS)


def kospi_above_sma20(start, session):
    """Return whether the signal-day KOSPI close is above its 20-session mean."""
    from validation_data import index_closes, source_rows

    try:
        index = index_closes(source_rows("KOSPI", start, session), start, session)
    except (OSError, ValueError) as error:
        print(f"KOSPI 지수 조회 실패: {error}", file=sys.stderr)
        return None
    dates = sorted(day for day in index if day <= session)
    if not dates or dates[-1] != session or len(dates) < 20:
        return None
    closes = [index[day] for day in dates[-20:]]
    return closes[-1] > statistics.mean(closes)


def current_market_states(start, session, observed_days, markets=MARKETS):
    from validation_data import index_closes, source_rows

    indices = {}
    for market in markets:
        try:
            indices[market] = index_closes(source_rows(market, start, session), start, session)
        except (OSError, ValueError) as error:
            print(f"{market} 지수 조회 실패: {error}", file=sys.stderr)
    dates = {session, *observed_days}
    for values in indices.values():
        dates.update(values)
    return list(market_trends(indices, sorted(dates)))[-1]


@dataclass(frozen=True)
class ReportPresentation:
    market: str = "코스피"
    liquidity: str = "20억 원"
    source: str = "네이버 금융"
    note: str = ""
    price_scale: int = 1
    validation: str = (
        "80:20과 최대 10일 보유는 비교 설정입니다. 코스피·코스닥 3년 표본의 후반 "
        "267거래일에서 기본 비용 수익률은 +1.89%, 비용 스트레스에서는 −8.78%였습니다. "
        "새 기간의 수익성은 확인되지 않았습니다."
    )

    def price(self, value):
        if self.price_scale == 1:
            return f"{value:,}원"
        return f"${value / self.price_scale:,.2f}"


def display_score(value, use_model):
    if use_model:
        return f"{value * 100:+.4g}%"
    return f"{value:.2f}"


def save_report(path, report, generated_at, presentation=ReportPresentation()):
    use_model = report.ranking == MULTIFACTOR_RANKING
    use_breakout = report.ranking == VOLATILITY_BREAKOUT_RANKING
    use_recent = report.ranking == RECENT_RANKING
    use_efficiency = use_recent or report.ranking == TREND_RANKING
    display_count = VOLATILITY_BREAKOUT_COUNT if use_breakout else RECOMMENDATION_COUNT
    if use_breakout:
        ranking_label = "변동성 돌파 · 과거 60일 성과 35% + 추세 30% + 저노이즈 20% + 상대거래량 15%"
        ranking_rule = """
    <p>과거 60일 성과는 같은 종목에 시가 + 전일 변동폭 × 0.5 매수, 다음날 시가 매도를
       적용한 주문당 평균 수익률입니다. 미체결은 0%, 체결 주문에는 왕복 비용 0.3%를 차감합니다.</p>
    <p>추세 점수는 모멘텀 백분위 × 0.7 + 추세 효율 백분위 × 0.3입니다.
       노이즈는 최근 20거래일 평균 1 − |종가−시가| ÷ (고가−저가)로, 낮을수록 높은 점수를 받습니다.
       상대거래량은 최근 5거래일 평균 거래량 ÷ 최근 20거래일 거래량 중앙값입니다.</p>
    <p>2024-06-03~2026-12-10 신호일의 탐색 백테스트에서 시장 필터와 아래 조건을 적용한
       5종목 동일비중 누적 수익률은 비용 0.3% 가정 시 +25.5%였습니다. 같은 표본에서 규칙을
       비교해 고른 결과이며 현재 상장종목 기준 생존편향과 체결 가격 차이가 있어 미래 수익을 보장하지 않습니다.
       비용 가정을 두 배로 하면 성과가 크게 낮아졌습니다.</p>"""
    elif use_model:
        model_name = {"ridge": "Ridge", "lgbm": "LightGBM"}.get(report.model_kind, "멀티팩터")
        ranking_label = f"{model_name} · 비용 차감 기대수익과 하방 위험"
        ranking_rule = f"""
    <p>학습 라벨 종료일 {report.trained_through} · 기대 순수익은 비용 스트레스와 미체결을 포함합니다.
       예상 순수익에서 {report.hold_days}거래일 예상 하방폭의 10%를 뺀 점수가 양수일 때만 표시합니다.</p>
    <p>목표 익절과 손절의 빈도는 학습 구간에서 같은 주문 규칙과 시장 국면을 공유한 주문의 관측 비율입니다.
       두 가격에 같은 날 도달하면 손절을 우선하며, 시가가 진입가보다 높으면 진입을 건너뜁니다.</p>"""
    elif use_efficiency:
        ranking_label = "모멘텀 70% + 추세 효율 30%"
        ranking_rule = """
    <p>모멘텀 = 20거래일 수익률 × 0.6 + 60거래일 수익률 × 0.4</p>
    <p>추세 효율 = 최근 20개 종가 변화 구간의 순상승폭 ÷ 일별 종가 변화 절댓값 합계</p>
    <p>중기 점수 = 모멘텀 백분위 × 0.7 + 추세 효율 백분위 × 0.3.
       백분위는 같은 날 분석 범위에서 기본 조건을 통과한 모든 후보로 계산하며 0~1로 표시합니다.</p>
    """
        if use_recent:
            ranking_label = "중기 점수 80% + 5일 수익률 백분위 20%"
            ranking_rule += f"""
    <p>5일 수익률 = 최신 종가 ÷ 5개 일봉 이전 종가 − 1.
       선정 점수 = 중기 점수 × 0.8 + 5일 수익률 백분위 × 0.2.</p>
    <p>{escape(presentation.validation)}</p>"""
        else:
            ranking_rule += "<p>중기 점수를 그대로 최종 순위에 사용합니다.</p>"
    else:
        ranking_label = "기존 모멘텀 ÷ ATR"
        ranking_rule = """
    <p>선정 점수 = (20거래일 수익률 × 0.6 + 60거래일 수익률 × 0.4) ÷ (14일 ATR ÷ 종가)</p>"""
    scope_note = f'<p class="meta">{escape(presentation.note)}</p>' if presentation.note else ""
    market_note = ""
    if report.market_states is not None:
        labels = {True: "진입 허용", False: "진입 보류", None: "자료 부족"}
        states = " · ".join(f"{market} {labels[report.market_states[market]]}" for market in report.markets)
        if use_breakout:
            market_note = (f'<p class="strategy">시장 필터 · {states}<br>'
                           '기준일 코스피 종가가 20거래일 평균을 웃돌 때만 신규 진입합니다. '
                           '진입 보류여도 감시용 5종목은 표시합니다.</p>')
        else:
            market_note = (f'<p class="strategy">시장 필터 · {states}<br>'
                           f'신호일 지수 종가가 {MARKET_SMA}거래일 평균을 웃도는 시장의 종목만 표시합니다. '
                           '이 설정은 비교 검증용입니다.</p>')
    cards = []
    for rank, plan in enumerate(report.picks, 1):
        market = {"KOSPI": "코스피", "KOSDAQ": "코스닥"}.get(plan.stock.market, plan.stock.market)
        factors = ""
        if use_efficiency and plan.trend_efficiency is not None:
            factors = (f'<p class="meta">추세 효율 {plan.trend_efficiency:.2f} · '
                       f'모멘텀 백분위 {plan.momentum_percentile:.2f} · '
                       f'추세 효율 백분위 {plan.efficiency_percentile:.2f}</p>')
        if use_recent and plan.return5_percentile is not None:
            factors = (f'<p class="meta">5거래일 수익률 {plan.return5_pct:+.2f}% · '
                       f'5일 수익률 백분위 {plan.return5_percentile:.2f}</p>') + factors
        score = f"선정 점수 {display_score(plan.score, use_model)}"
        if use_breakout:
            factors = (f'<p class="meta">과거 60일 변동성 돌파 주문당 평균 '
                       f'{plan.past_breakout_return_pct:+.3f}% · 노이즈 {plan.noise20:.2f} · '
                       f'상대거래량 {plan.relative_volume:.2f}배</p>')
        if use_model:
            policies = {"fixed": "기준 돌파", "early": "이른 진입", "confirmed": "3일 고점 돌파"}
            score = f"위험 반영 점수 {display_score(plan.score, use_model)}"
            factors = (f'<p class="meta">주문당 예상 순수익 {plan.forecast_net:+.2%} · '
                       f'{report.hold_days}거래일 예상 수익률 {plan.forecast_return:+.2%} · '
                       f'예상 최대 하방폭 {plan.forecast_downside:.2%}</p>'
                       f'<p class="meta">{policies[plan.execution_policy]} · 코스피 {escape(plan.regime)}</p>')
            if plan.execution_odds:
                fill, target, stop, expiry, sample = plan.execution_odds
                factors += (f'<p class="meta">과거 주문 {sample}건 · 체결 {fill:.0%} · 목표 선도달 {target:.0%} · '
                            f'손절 선도달 {stop:.0%} · 기간 청산 {expiry:.0%}</p>')
        if use_breakout:
            add = plan.breakout_add or 0
            levels = f"""
          <dl>
            <div class="target"><dt>시가에 더할 값</dt><dd>+{add:,.0f}원</dd></div>
            <div><dt>기준일 고가−저가</dt><dd>{plan.previous_range:,}원</dd></div>
            <div><dt>매도</dt><dd>다음 거래일 시가</dd></div>
          </dl>
          <p class="meta">매수가 = 다음 거래일 시가 + {add:,.0f}원
             (기준일 종가 대비 {100 * add / plan.close:.2f}%, 호가 단위로 올림)</p>"""
            score_line = score
        else:
            levels = f"""
          <dl>
            <div><dt>진입가</dt><dd>{presentation.price(plan.entry)}</dd></div>
            <div class="stop"><dt>손절가</dt><dd>{presentation.price(plan.stop)}</dd></div>
            <div class="target"><dt>익절가</dt><dd>{presentation.price(plan.target)}</dd></div>
          </dl>"""
            score_line = f"{score} · 계획 손익비 {plan.reward_risk:.2f} 대 1"
        cards.append(f"""
        <article>
          <h2>{rank}. {escape(plan.stock.name)}</h2>
          <p class="meta">{market} · {escape(plan.stock.code)} · 기준일 종가 {presentation.price(plan.close)}</p>
          {levels}
          <p class="meta">{score_line}</p>
          <p class="meta">20거래일 수익률 {plan.return20_pct:+.1f}% ·
             60거래일 수익률 {plan.return60_pct:+.1f}% · ATR 비율 {plan.atr14_pct:.2f}%</p>
          {factors}
        </article>""")
    content = "".join(cards) if cards else "<p>선정 조건을 충족한 종목이 없습니다.</p>"
    if use_breakout:
        strategy = ("다음 거래일 시가가 확정되면 종목별 가산값을 더해 매수가를 계산합니다. "
                    "장중 그 가격에 도달하면 매수하고, 체결된 종목은 그다음 거래일 시가에 매도합니다. "
                    "시장 필터가 진입 보류이면 5종목 모두 매수하지 않습니다.")
        conditions = """
      <li>코스피 거래 가능 종목 중 기준 거래일 일봉이 있고 유효 일봉이 62개 이상인 종목을 검사합니다.</li>
      <li>종가 &gt; 20일 이동평균 &gt; 60일 이동평균이고, 20·60거래일 수익률이 각각 0%를 넘어야 합니다.</li>
      <li>기준일 종가는 100,000원 이하여야 합니다.</li>
      <li>최근 20거래일 추정 거래대금 중앙값은 50억 원 이상,
          종가 대비 14일 평균 실제 변동폭(ATR)은 0.5~7%여야 합니다.</li>"""
        footer_note = "백테스트의 체결 가격은 목표가 도달 시 해당 가격 체결을 가정하며 호가 잔량과 슬리피지는 반영하지 않습니다."
    else:
        strategy = (f"다음 거래일에 진입가까지 상승해 해당 가격에 체결할 수 있을 때 매수를 검토합니다. "
                    f"손절가 또는 익절가에 먼저 도달하면 청산을 검토합니다. "
                    f"둘 다 닿지 않으면 진입일을 1일째로 세어 {report.hold_days}거래일째 종가 청산을 기준으로 봅니다.")
        conditions = f"""
      <li>거래 가능 종목 중 기준 거래일 일봉이 있고 유효 일봉이 61개 이상인 종목을 검사합니다.</li>
      <li>종가 &gt; 20일 이동평균 &gt; 60일 이동평균이고, 20·60거래일 수익률이 각각 0%를 넘어야 합니다.</li>
      <li>최근 20거래일 추정 거래대금 중앙값은 {escape(presentation.liquidity)} 이상,
          종가 대비 14일 평균 실제 변동폭(ATR)은 0.5~7%여야 합니다.</li>"""
        footer_note = "계획 손익비에는 수수료, 세금, 체결 가격 차이가 반영되지 않습니다."
    page = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(presentation.market)} 퀀트 투자 보고서 · {report.session}</title>
<style>
body {{ margin: 0; color: #14243b; background: #f2f5f9;
        font-family: -apple-system, BlinkMacSystemFont, sans-serif; line-height: 1.55; }}
header {{ background: #101c2e; color: #f7faff; }}
.wrap {{ width: min(100% - 2rem, 46rem); margin: auto; padding: 1.25rem 0; }}
h1, h2, p {{ margin: 0; }}
h1 {{ font-size: 1.65rem; margin-bottom: .5rem; }}
h2 {{ font-size: 1.2rem; }}
article {{ padding: 1rem; margin-top: .75rem; border-radius: .75rem;
           background: white; border: 1px solid #dce4ef; break-inside: avoid; }}
article p {{ margin-top: .4rem; }}
.meta {{ color: #4d6079; font-size: .9rem; }}
header .meta {{ color: #c7d6e8; }}
dl {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: .5rem; margin: .8rem 0; padding: .75rem 0; border-block: 1px solid #e0e8f1; }}
dt {{ font-size: .875rem; }}
dd {{ margin: 0; font-weight: 700; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }}
.stop dd {{ color: #a22b3e; }}
.target dd {{ color: #076b5d; }}
footer, .strategy {{ padding-top: 1rem; }}
details {{ margin-top: 1rem; }}
details p {{ margin-top: .5rem; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>퀀트 투자 보고서</h1>
    <p><strong>기준 거래일 <time datetime="{report.session}">{report.session}</time></strong></p>
    <p class="meta">생성 {generated_at:%Y-%m-%d %H:%M} KST ·
       수집 기간 {report.start} ~ {report.end}</p>
    <p class="meta">순위 기준 {ranking_label}</p>
  </div>
</header>
<main class="wrap">
  <p class="meta">{escape(presentation.market)} | 수집 성공 {report.received:,}/{report.total:,}종목 ·
     조건 충족 {report.eligible:,}종목 · 선정 {len(report.picks)}종목</p>
  {scope_note}
  {market_note}
  <p class="strategy">{strategy}</p>
  {content}
  <details>
    <summary>선정 조건과 점수 계산</summary>
    <ul>{conditions}
    </ul>
    {ranking_rule}
    <p>조건을 충족한 종목을 점수순으로 최대 {display_count}개 선정합니다. 동점이면 종목코드 오름차순입니다.</p>
  </details>
  <footer class="meta">
    <p>시세 출처는 {escape(presentation.source)}입니다. {footer_note}</p>
  </footer>
</main>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(page)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(args):
    seoul = ZoneInfo("Asia/Seoul")
    end = datetime.now(seoul).date() - timedelta(days=1)
    kwargs = {}
    if args.universe == "both":
        kwargs["markets"] = MARKETS
    bundled_model = args.ranking == MULTIFACTOR_RANKING and args.model is None
    if args.ranking == VOLATILITY_BREAKOUT_RANKING and args.hold_days is not None:
        raise ValueError("변동성 돌파 모드의 보유기간은 다음 거래일 시가 청산으로 고정됩니다.")
    if args.ranking == MULTIFACTOR_RANKING:
        from multifactor_model import load_model

        kwargs["model"] = load_model(args.model or DEFAULT_MODEL)
        if args.hold_days is not None and args.hold_days != kwargs["model"].horizon:
            raise ValueError("보유기간이 모델의 학습 기간과 다릅니다.")
    report = analyze(end, args.workers, args.bars_csv, market_filter=args.market_filter,
                     ranking=args.ranking, **kwargs)
    if args.ranking not in (MULTIFACTOR_RANKING, VOLATILITY_BREAKOUT_RANKING) and args.hold_days is not None:
        report = replace(report, hold_days=args.hold_days)
    variant = "" if bundled_model or args.ranking == VOLATILITY_BREAKOUT_RANKING else f"-{args.ranking}"
    if args.market_filter:
        variant += "-market-filter"
    if args.universe == "both":
        variant += "-both"
    if args.hold_days is not None and report.hold_days != DEFAULT_KR_HOLD_DAYS:
        variant += f"-{report.hold_days}d"
    elif args.model is not None and report.hold_days != MAX_HOLD_SESSIONS:
        variant += f"-{report.hold_days}d"
    report_path = args.report_dir / f"quant-report-{report.session}{variant}.html"
    presentation = ReportPresentation()
    if args.universe == "both":
        presentation = replace(presentation, market="코스피 · 코스닥")
    save_report(report_path, report, datetime.now(seoul), presentation)
    picks = report.picks
    if bundled_model:
        print(f"분석 방식 Ridge · 코스피 · 최대 {report.hold_days}거래일")
    if report.ranking == VOLATILITY_BREAKOUT_RANKING:
        state = {True: "진입 허용", False: "진입 보류", None: "자료 부족"}[
            (report.market_states or {}).get("KOSPI")]
        print(f"분석 방식 변동성 돌파 · 코스피 5종목 · 시장 필터 {state}")
    print(f"수집 기간 {report.start} ~ {report.end} | 기준 거래일 {report.session}")
    print(f"수집 성공 {report.received:,}/{report.total:,} | "
          f"조건 충족 {report.eligible:,} | 선정 {len(picks)}")
    use_model = report.ranking == MULTIFACTOR_RANKING
    score_label = "위험 반영 점수" if use_model else "점수"
    if report.ranking == VOLATILITY_BREAKOUT_RANKING:
        print(f"순위  시장  코드    종목명  종가  시가에 더할 값  {score_label}")
        for rank, plan in enumerate(picks, 1):
            print(f"{rank:>4}  {plan.stock.market}  {plan.stock.code}  {plan.stock.name}  "
                  f"{plan.close:,}  +{plan.breakout_add:,.0f}  "
                  f"{display_score(plan.score, use_model)}")
    else:
        print(f"순위  시장  코드    종목명  종가  진입가  손절가  익절가  {score_label}")
        for rank, plan in enumerate(picks, 1):
            print(f"{rank:>4}  {plan.stock.market}  {plan.stock.code}  {plan.stock.name}  "
                  f"{plan.close:,}  {plan.entry:,}  {plan.stop:,}  {plan.target:,}  "
                  f"{display_score(plan.score, use_model)}")

    print(f"보고서 저장: {report_path.resolve()}")

    if args.csv:
        columns = tuple(field.name for field in fields(Plan) if field.name != "stock")
        save_csv(args.csv, ("rank", *Stock._fields, *columns, "ranking", "hold_days"),
                 ((rank, *plan.stock, *(getattr(plan, key) for key in columns), report.ranking, report.hold_days)
                  for rank, plan in enumerate(picks, 1)))


def main():
    parser = argparse.ArgumentParser(description="코스피 퀀트 전략 후보 분석")
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12, metavar="1–32")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"),
                        help="HTML 보고서 저장 폴더 (기본값: reports)")
    parser.add_argument("--ranking", choices=(VOLATILITY_BREAKOUT_RANKING, RECENT_RANKING, TREND_RANKING, BASELINE_RANKING, MULTIFACTOR_RANKING),
                        default=VOLATILITY_BREAKOUT_RANKING,
                        help="후보 순위 방식 (기본값: 코스피 변동성 돌파 5종목)")
    parser.add_argument("--market-filter", action="store_true",
                        help="신호일 소속 지수가 60거래일 평균 위에 있을 때만 후보 선정")
    parser.add_argument("--csv", type=Path, help="후보와 선정 지표를 CSV에 저장")
    parser.add_argument("--bars-csv", type=Path, help="수집 일봉을 CSV에 저장")
    parser.add_argument("--universe", choices=("kospi", "both"), default="kospi",
                        help="분석 종목 범위 (기본값: kospi)")
    parser.add_argument("--model", type=Path, help="기본 Ridge 모델을 대체할 멀티팩터 JSON")
    parser.add_argument("--hold-days", type=int, choices=HOLD_HORIZONS,
                        help="최대 보유 거래일 (기존 순위 기본 20일, 멀티팩터는 모델의 기간)")
    args = parser.parse_args()
    if args.model is not None and args.ranking != MULTIFACTOR_RANKING:
        parser.error("--model은 멀티팩터 순위에 사용할 수 있습니다.")
    if args.ranking == MULTIFACTOR_RANKING and (args.universe != "kospi" or args.market_filter):
        parser.error("Ridge는 코스피 전용입니다. 시장 범위나 시장 필터 변경은 --ranking recent-strength를 지정하세요.")
    if args.ranking == VOLATILITY_BREAKOUT_RANKING and (args.universe != "kospi" or args.market_filter):
        parser.error("변동성 돌파는 코스피 전용이며 자체 20일 시장 필터를 사용합니다.")
    if args.csv and args.bars_csv and args.csv.resolve() == args.bars_csv.resolve():
        parser.error("후보 CSV와 일봉 CSV는 서로 다른 경로를 지정하세요.")
    try:
        run(args)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"분석 실패: {error}\n")


if __name__ == "__main__":
    main()
