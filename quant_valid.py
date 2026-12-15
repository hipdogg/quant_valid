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
RECOMMENDATION_COUNT = 10
MAX_HOLD_SESSIONS = 10
HOLD_CHOICES = (5, 10, 15, 20)
TRAILING_ATR = 1.5
TRAILING_HOLD_CHOICES = (10, 20)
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


def fetch(url, **params):
    request = Request(
        f"{url}?{urlencode(params)}",
        headers={"User-Agent": "Mozilla/5.0", "Accept": "*/*"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=12) as response:
                return response.read().decode("utf-8-sig")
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


def history(stock, start, end):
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


def screen(stock, bars, session, *, min_turnover=2_000_000_000, price_tick=tick):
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
    if not (close > sma20 > sma60 and momentum20 > 0 and momentum60 > 0
            and turnover >= min_turnover and 0.005 <= volatility <= 0.07):
        return None

    entry, stop, target = trade_levels(bars[-1].high, atr, price_tick)
    score = (0.6 * momentum20 + 0.4 * momentum60) / volatility
    return Plan(stock, session, close, entry, stop, target, score, 100 * momentum20,
                100 * momentum60, 100 * volatility, turnover, (target - entry) / (entry - stop))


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


def analyze(end, workers, bars_csv=None, market_filter=False, ranking=RECENT_RANKING):
    start = end - timedelta(days=119)
    stocks = []
    for market in ("KOSPI", "KOSDAQ"):
        listed = sorted(listed_stocks(market))
        stocks.extend(listed)
        print(f"{market} {len(listed):,}종목", file=sys.stderr, flush=True)

    data, failures = {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        requests = {pool.submit(history, stock, start, end): stock for stock in stocks}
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
    for market in ("KOSPI", "KOSDAQ"):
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

    plans = [plan for stock, bars in data.items() if (plan := screen(stock, bars, session))]
    if ranking != BASELINE_RANKING:
        plans = rank_by_trend_efficiency(plans, data)
    if ranking == RECENT_RANKING:
        plans = rank_by_recent_strength(plans)
    states = None
    if market_filter:
        dates = {bar.day for bars in data.values() for bar in bars if bar.day <= session}
        states = current_market_states(start, session, dates)
        plans = [plan for plan in plans if states[plan.stock.market] is True]
    picks = sorted(plans, key=lambda plan: (-plan.score, plan.stock.code))[:RECOMMENDATION_COUNT]
    return Analysis(start, end, session, len(stocks), len(data), len(plans), picks, states, ranking)


def current_market_states(start, session, observed_days):
    from validation_data import index_closes, source_rows

    indices = {}
    for market in MARKETS:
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
    market: str = "코스피 · 코스닥"
    liquidity: str = "20억 원"
    source: str = "네이버 금융"
    note: str = ""
    price_scale: int = 1
    validation: str = (
        "동시 최대 10종목을 적용한 과거 비교에서 최대 5·10·15·20일의 고정 익절 전략과 "
        "최대 10·20일의 추적 손절 전략은 모두 시간순 평가 구간에서 비용 차감 후 손실을 기록했습니다."
    )
    hold_sessions: int = MAX_HOLD_SESSIONS
    trailing_atr: float = 0

    def price(self, value):
        if self.price_scale == 1:
            return f"{value:,}원"
        return f"${value / self.price_scale:,.2f}"


def save_report(path, report, generated_at, presentation=ReportPresentation()):
    use_recent = report.ranking == RECENT_RANKING
    use_efficiency = use_recent or report.ranking == TREND_RANKING
    if use_efficiency:
        ranking_label = "모멘텀 70% + 추세 효율 30%"
        ranking_rule = """
    <p>모멘텀 = 20거래일 수익률 × 0.6 + 60거래일 수익률 × 0.4</p>
    <p>추세 효율 = 최근 20개 종가 변화 구간의 순상승폭 ÷ 일별 종가 변화 절댓값 합계</p>
    <p>중기 점수 = 모멘텀 백분위 × 0.7 + 추세 효율 백분위 × 0.3.
       백분위는 같은 날 기본 조건을 통과한 두 시장의 후보를 합쳐 계산하며 0~1로 표시합니다.</p>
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
        states = " · ".join(f"{market} {labels[report.market_states[market]]}" for market in MARKETS)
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
        stop_label = "초기 손절가" if presentation.trailing_atr else "손절가"
        target = (f'<div class="target"><dt>익절가</dt><dd>{presentation.price(plan.target)}</dd></div>'
                  if not presentation.trailing_atr else "")
        reward = f" · 계획 손익비 {plan.reward_risk:.2f} 대 1" if not presentation.trailing_atr else ""
        cards.append(f"""
        <article>
          <h2>{rank}. {escape(plan.stock.name)}</h2>
          <p class="meta">{market} · {escape(plan.stock.code)} · 기준일 종가 {presentation.price(plan.close)}</p>
          <dl>
            <div><dt>진입가</dt><dd>{presentation.price(plan.entry)}</dd></div>
            <div class="stop"><dt>{stop_label}</dt><dd>{presentation.price(plan.stop)}</dd></div>
            {target}
          </dl>
          <p class="meta">선정 점수 {plan.score:.2f}{reward}</p>
          <p class="meta">20거래일 수익률 {plan.return20_pct:+.1f}% ·
             60거래일 수익률 {plan.return60_pct:+.1f}% · ATR 비율 {plan.atr14_pct:.2f}%</p>
          {factors}
        </article>""")
    content = "".join(cards) if cards else "<p>선정 조건을 충족한 종목이 없습니다.</p>"
    exit_rule = "손절가 또는 익절가에 먼저 도달하면 청산을 검토합니다."
    if presentation.trailing_atr:
        exit_rule = (f"고정 익절가 없이 추적 손절을 사용합니다. 매일 장 마감 후 보유 중 최고가에서 "
                     f"{presentation.trailing_atr:g} ATR을 뺀 값으로 손절선을 높일 수 있으며, "
                     "갱신된 손절선은 다음 거래일부터 적용합니다.")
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
  <p class="strategy">다음 거래일에 진입가까지 상승해 해당 가격에 체결할 수 있을 때 매수를 검토합니다.
     {exit_rule}
     앞서 청산되지 않으면 진입일을 1일째로 세어 {presentation.hold_sessions}거래일째 종가 청산을 기준으로 봅니다.</p>
  {content}
  <details>
    <summary>선정 조건과 점수 계산</summary>
    <ul>
      <li>거래 가능 종목 중 기준 거래일 일봉이 있고 유효 일봉이 61개 이상인 종목을 검사합니다.</li>
      <li>종가 &gt; 20일 이동평균 &gt; 60일 이동평균이고, 20·60거래일 수익률이 각각 0%를 넘어야 합니다.</li>
      <li>최근 20거래일 추정 거래대금 중앙값은 {escape(presentation.liquidity)} 이상,
          종가 대비 14일 평균 실제 변동폭(ATR)은 0.5~7%여야 합니다.</li>
    </ul>
    {ranking_rule}
    <p>조건을 충족한 종목을 점수순으로 최대 {RECOMMENDATION_COUNT}개 선정합니다. 동점이면 종목코드 오름차순입니다.</p>
  </details>
  <footer class="meta">
    <p>시세 출처는 {escape(presentation.source)}입니다.
       계획 손익비에는 수수료, 세금, 체결 가격 차이가 반영되지 않습니다.</p>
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
    report = analyze(end, args.workers, args.bars_csv, market_filter=args.market_filter,
                     ranking=args.ranking)
    variant = "" if args.ranking == RECENT_RANKING else f"-{args.ranking}"
    if args.market_filter:
        variant += "-market-filter"
    if args.hold_days != MAX_HOLD_SESSIONS:
        variant += f"-{args.hold_days}d"
    if args.trailing_stop:
        variant += "-trailing"
    report_path = args.report_dir / f"quant-report-{report.session}{variant}.html"
    presentation = ReportPresentation(hold_sessions=args.hold_days,
                                      trailing_atr=TRAILING_ATR if args.trailing_stop else 0)
    save_report(report_path, report, datetime.now(seoul), presentation)
    picks = report.picks
    print(f"수집 기간 {report.start} ~ {report.end} | 기준 거래일 {report.session}")
    print(f"수집 성공 {report.received:,}/{report.total:,} | "
          f"조건 충족 {report.eligible:,} | 선정 {len(picks)}")
    exit_column = "청산 방식" if args.trailing_stop else "익절가"
    print(f"순위  시장  코드    종목명  종가  진입가  손절가  {exit_column}  점수")
    for rank, plan in enumerate(picks, 1):
        print(f"{rank:>4}  {plan.stock.market}  {plan.stock.code}  {plan.stock.name}  "
              f"{plan.close:,}  {plan.entry:,}  {plan.stop:,}  "
              f"{'추적 손절' if args.trailing_stop else format(plan.target, ',')}  {plan.score:.2f}")

    print(f"보고서 저장: {report_path.resolve()}")

    if args.csv:
        columns = tuple(field.name for field in fields(Plan) if field.name != "stock")
        save_csv(args.csv, ("rank", *Stock._fields, *columns, "ranking", "hold_sessions", "trailing_atr"),
                 ((rank, *plan.stock, *(None if args.trailing_stop and key in ("target", "reward_risk")
                                       else getattr(plan, key) for key in columns),
                   report.ranking, args.hold_days, presentation.trailing_atr)
                  for rank, plan in enumerate(picks, 1)))


def main():
    parser = argparse.ArgumentParser(description="코스피·코스닥 모멘텀 전략 후보 분석")
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12, metavar="1–32")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"),
                        help="HTML 보고서 저장 폴더 (기본값: reports)")
    parser.add_argument("--ranking", choices=(RECENT_RANKING, TREND_RANKING, BASELINE_RANKING),
                        default=RECENT_RANKING, help="후보 순위 방식 (기본값: recent-strength)")
    parser.add_argument("--market-filter", action="store_true",
                        help="신호일 소속 지수가 60거래일 평균 위에 있을 때만 후보 선정")
    parser.add_argument("--csv", type=Path, help="후보와 선정 지표를 CSV에 저장")
    parser.add_argument("--hold-days", type=int, choices=HOLD_CHOICES, default=MAX_HOLD_SESSIONS,
                        help="최대 보유 거래일")
    parser.add_argument("--trailing-stop", action="store_true", help="고정 익절 대신 1.5 ATR 추적 손절")
    parser.add_argument("--bars-csv", type=Path, help="수집 일봉을 CSV에 저장")
    args = parser.parse_args()
    if args.trailing_stop and args.hold_days not in TRAILING_HOLD_CHOICES:
        parser.error("추적 손절 비교 설정의 최대 보유기간은 10일 또는 20일입니다.")
    if args.csv and args.bars_csv and args.csv.resolve() == args.bars_csv.resolve():
        parser.error("후보 CSV와 일봉 CSV는 서로 다른 경로를 지정하세요.")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"분석 실패: {error}\n")


if __name__ == "__main__":
    main()
