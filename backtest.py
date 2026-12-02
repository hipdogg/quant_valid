"""Compare four daily-bar entry signals on a quant_valid OHLCV export."""
import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple

from quant_valid import Bar, Stock, atr14, screen, trade_levels


STRATEGIES = ("기존 모멘텀", "20일 고점 돌파", "상승 추세 눌림목", "시장 대비 상대강도")
BUY_COST = 0.0005
SELL_COST = 0.0025
INITIAL_CASH = 10_000_000
SLOTS = 5
HOLD_SESSIONS = 5


class Signal(NamedTuple):
    code: str
    score: float
    entry: int
    stop: int
    target: int


@dataclass
class Position:
    signal: Signal
    shares: int
    entered: int
    paid: float
    last: int


@dataclass
class Portfolio:
    cash: float = INITIAL_CASH
    peak: float = INITIAL_CASH
    equity: float = INITIAL_CASH
    drawdown: float = 0
    trades: int = 0
    wins: int = 0
    invested_days: int = 0
    submitted: int = 0
    fills: int = 0

    def __post_init__(self):
        self.positions = {}
        self.orders = []

    def trade(self, index, quotes, final):
        # Use cash available before today's exits because the ordering of intraday events is unknown.
        for signal in self.orders:
            bar = quotes.get(signal.code)
            if not bar or not bar.open <= signal.entry <= bar.high:
                continue
            unit_cost = signal.entry * (1 + BUY_COST)
            shares = int(min(self.cash, self.equity / SLOTS) // unit_cost)
            if shares <= 0:
                continue
            paid = shares * unit_cost
            self.cash -= paid
            self.positions[signal.code] = Position(signal, shares, index, paid, signal.entry)
            self.fills += 1

        self.invested_days += bool(self.positions)
        for code, position in list(self.positions.items()):
            bar = quotes.get(code)
            if not bar:
                continue
            position.last = bar.close
            price = exit_price(position, bar, index, final)
            if price is not None:
                proceeds = position.shares * price * (1 - SELL_COST)
                self.cash += proceeds
                self.trades += 1
                self.wins += proceeds > position.paid
                del self.positions[code]

        marked = sum(pos.shares * pos.last * (1 - SELL_COST) for pos in self.positions.values())
        self.equity = self.cash + marked
        self.peak = max(self.equity, self.peak)
        self.drawdown = max(self.drawdown, 1 - self.equity / self.peak)

    def queue(self, ranked):
        available = SLOTS - len(self.positions)
        self.orders = [signal for signal in ranked if signal.code not in self.positions][:available]
        self.submitted += len(self.orders)


def exit_price(position, bar, index, final):
    _, _, _, stop, target = position.signal
    if index > position.entered:
        if bar.open <= stop:
            return bar.open
        if bar.open >= target:
            return target
    # The low may precede entry on the same bar. Assume the adverse ordering.
    if bar.low <= stop:
        return stop
    if bar.high >= target:
        return target
    if final or index - position.entered + 1 >= HOLD_SESSIONS:
        return bar.close
    return None


def load_bars(path):
    stocks, quotes = {}, defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            code, name, market = (row[key] for key in ("code", "name", "market"))
            # A flag from today's listing would leak into past signals.
            stocks[code] = Stock(code, name, market, True)
            day = date.fromisoformat(row["day"])
            bar = Bar(day, *(int(row[key]) for key in ("open", "high", "low", "close", "volume")))
            quotes[day][code] = bar
    return stocks, quotes


def rank_signals(stocks, history, current_quotes, session):
    ranked = {name: [] for name in STRATEGIES}
    relative, returns = [], defaultdict(list)
    for code, today in current_quotes.items():
        bars = history[code]
        if len(bars) < 61:
            continue
        stock = stocks[code]
        return20 = today.close / bars[-21].close - 1
        return60 = today.close / bars[-61].close - 1
        returns[stock.market].append((return20, return60))

        existing = screen(stock, bars, session)
        if existing:
            ranked["기존 모멘텀"].append(
                Signal(code, existing.score, existing.entry, existing.stop, existing.target)
            )

        turnover = median(bar.close * bar.volume for bar in bars[-20:])
        atr = atr14(bars)
        volatility = atr / today.close
        if turnover < 2_000_000_000 or not 0.005 <= volatility <= 0.07:
            continue
        previous20 = bars[-21:-1]
        sma20 = mean(bar.close for bar in bars[-20:])
        sma60 = mean(bar.close for bar in bars[-60:])
        entry, stop, target = trade_levels(today.high, atr)

        high20 = max(bar.high for bar in previous20)
        volume_ratio = today.volume / median(bar.volume for bar in previous20)
        if today.close > high20 and volume_ratio >= 1.5:
            breakout = (today.close / high20 - 1) * volume_ratio / volatility
            ranked["20일 고점 돌파"].append(Signal(code, breakout, entry, stop, target))

        yesterday = bars[-2].close
        dip = 1 - yesterday / mean(bar.close for bar in previous20)
        if (sma20 > sma60 and today.close > sma60 and return60 > 0
                and 0.005 <= dip <= 0.05 and yesterday < today.close <= 1.01 * sma20):
            score = dip * return60 / volatility
            ranked["상승 추세 눌림목"].append(Signal(code, score, entry, stop, target))

        if today.close > sma60:
            relative.append((stock, return20, return60, (entry, stop, target)))

    market_medians = {
        market: (median(value[0] for value in observations), median(value[1] for value in observations))
        for market, observations in returns.items()
    }
    for stock, return20, return60, levels in relative:
        market20, market60 = market_medians[stock.market]
        excess20, excess60 = return20 - market20, return60 - market60
        if excess20 > 0 and excess60 > 0:
            score = 0.6 * excess20 + 0.4 * excess60
            ranked["시장 대비 상대강도"].append(Signal(stock.code, score, *levels))
    for signals in ranked.values():
        signals.sort(key=lambda signal: (-signal.score, signal.code))
    return ranked


def simulate(stocks, quotes):
    sessions = sorted(quotes)
    if len(sessions) < 62:
        raise ValueError("지표 계산과 다음 거래일 체결에 최소 62거래일이 필요합니다.")
    if (sessions[-1] - sessions[0]).days >= 120:
        raise ValueError("입력 CSV는 최대 120일(달력 기준)이어야 합니다.")
    history = defaultdict(list)
    portfolios = {name: Portfolio() for name in STRATEGIES}
    for index, session in enumerate(sessions):
        current = quotes[session]
        for code, bar in current.items():
            history[code].append(bar)
        final = index == len(sessions) - 1
        if index >= 61:
            for portfolio in portfolios.values():
                portfolio.trade(index, current, final)
        if index >= 60 and not final:
            ranked = rank_signals(stocks, history, current, session)
            for name, portfolio in portfolios.items():
                portfolio.queue(ranked[name])
    return sessions, portfolios


def main():
    parser = argparse.ArgumentParser(description="동일 기간 4개 퀀트 전략의 비용 차감 수익률 비교")
    parser.add_argument("bars_csv", type=Path, help="quant_valid.py --bars-csv로 수집한 일봉")
    args = parser.parse_args()
    try:
        stocks, quotes = load_bars(args.bars_csv)
        sessions, portfolios = simulate(stocks, quotes)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"백테스트 실패: {error}\n")

    print(f"일봉 {sessions[0]} ~ {sessions[-1]} | {len(stocks):,}종목 · {len(sessions)}거래일")
    print(f"실제 매매 평가 {sessions[61]} ~ {sessions[-1]} | {len(sessions) - 61}거래일")
    print("전략 | 순수익률 | 최대 낙폭 | 체결/주문 | 청산 | 승률 | 투자일 | 미청산")
    for name, p in portfolios.items():
        win_rate = f"{p.wins / p.trades:.1%}" if p.trades else "–"
        print(f"{name} | {p.equity / INITIAL_CASH - 1:+.2%} | {p.drawdown:.2%} | "
              f"{p.fills}/{p.submitted} | {p.trades} | {win_rate} | {p.invested_days} | {len(p.positions)}")


if __name__ == "__main__":
    main()
