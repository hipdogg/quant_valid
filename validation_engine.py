"""Run the unchanged entry signal against explicit daily execution policies."""
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from statistics import mean
from typing import NamedTuple

from market_filter import market_trends
from quant_valid import Plan, atr14, screen, tick

INITIAL_CASH = 10_000_000
SLOTS = 5
CAP = 1 / SLOTS
WARMUP = 61


@dataclass(frozen=True)
class Costs:
    buy_fee: float = 0.0005
    sell_fee: float = 0.0005
    tax: float = 0.002
    slip: float = 0

    @property
    def buy_rate(self):
        return self.buy_fee + self.slip

    @property
    def sell_rate(self):
        return self.sell_fee + self.tax + self.slip


@dataclass(frozen=True)
class Setup:
    name: str
    hold: int = 5
    trailing: float = 0
    risk: float = 0
    costs: Costs = field(default_factory=Costs)
    favorable_order: bool = False
    market_filter: bool = False
    use_stop: bool = True
    use_target: bool = True


@dataclass
class Position:
    plan: Plan
    entered: int
    shares: int
    paid: float
    last: int
    stop: int
    high: int
    ambiguous: bool = False
    blocked: bool = False
    fill: int = 0

    @property
    def entry_price(self):
        return self.fill or self.plan.entry


class Window(NamedTuple):
    name: str
    start: int
    stop: int  # exclusive


@dataclass
class Result:
    window: Window
    setup: Setup
    cash: float = INITIAL_CASH
    trades: list = field(default_factory=list)
    daily: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    orders: Counter = field(default_factory=Counter)


def ranked_days(dataset, sessions):
    buffers, last_seen = defaultdict(lambda: deque(maxlen=WARMUP)), {}
    for index, day in enumerate(sessions):
        plans = []
        for code, bar in dataset.quotes[day].items():
            bars = buffers[code]
            if last_seen.get(code) != index - 1:
                bars.clear()
            bars.append(bar)
            last_seen[code] = index
            if (len(bars) == WARMUP and bar.volume > 0
                    and bar.close > bars[-21].close and bar.close > bars[0].close):
                plan = screen(dataset.stocks[code], list(bars), day)
                if plan:
                    plans.append(plan)
        yield sorted(plans, key=lambda plan: (-plan.score, plan.stock.code))


def entry_decision(plan, bar):
    if bar is None or not bar.volume:
        return None, "no_tradable_bar"
    limit = plan.entry if plan.max_entry is None else plan.max_entry
    if bar.open > limit:
        return None, "gap_up"
    if bar.high < plan.entry:
        return None, "not_reached"
    return max(plan.entry, bar.open), None


def order_quantity(plan, equity, cash, setup):
    cost = setup.costs
    unit = (plan.max_entry or plan.entry) * (1 + cost.buy_rate)
    quantity = math.floor(min(cash, equity * CAP) / unit)
    if setup.risk:
        estimated_loss = unit - plan.stop * (1 - cost.sell_rate)
        quantity = min(quantity, math.floor(equity * setup.risk / estimated_loss))
    return max(0, quantity)


def exit_decision(position, bar, index, final, setup):
    """Return (price, reason, ambiguity). The bar's open precedes its extrema."""
    stop = position.stop if setup.use_stop else None
    target = position.plan.target if setup.use_target and not setup.trailing else None
    entered_today = position.entered == index
    if not entered_today:
        if stop is not None and bar.open <= stop:
            return bar.open, "갭 손절" if bar.open < stop else "손절", False
        if target is not None and bar.open >= target:
            return target, "익절", False
        if index - position.entered >= setup.hold:
            return bar.open, "거래 재개·기간 청산", False

    stop_hit = stop is not None and bar.low <= stop
    target_hit = target is not None and bar.high >= target
    entry_time_unknown = entered_today and bar.open < position.entry_price
    ambiguous = stop_hit and (target_hit or (entry_time_unknown and bar.close > stop))
    if stop_hit:
        if not (ambiguous and setup.favorable_order):
            return stop, "손절", ambiguous
        if target_hit:
            return target, "익절", True
    elif target_hit:
        return target, "익절", False
    if final or index - position.entered + 1 >= setup.hold:
        return bar.close, "구간 종료" if final else "보유기간 만료", ambiguous
    return None, None, ambiguous


def trailing_stop(position, dataset, sessions, index, bar, multiplier):
    position.high = max(position.high, bar.high)
    code = position.plan.stock.code
    lookback = [dataset.quotes[day].get(code) for day in sessions[index-14:index+1]]
    if len(lookback) == 15 and all(item is not None for item in lookback):
        candidate = position.high - multiplier * atr14(lookback)
        step = tick(candidate)
        position.stop = max(position.stop, math.floor(candidate / step) * step)


def record_trade(position, bar, index, price, reason, sessions, setup):
    plan = position.plan
    buy, sell = position.entry_price * position.shares, price * position.shares
    costs = setup.costs
    buy_fee = buy * costs.buy_fee
    sell_fee = sell * costs.sell_fee
    tax = sell * costs.tax
    slip = (buy + sell) * costs.slip
    pnl = sell - buy - buy_fee - sell_fee - tax - slip
    return {
        "code": plan.stock.code, "name": plan.stock.name, "score": round(plan.score, 8),
        "signal_day": plan.day, "entry_day": sessions[position.entered], "exit_day": bar.day,
        "entry": position.entry_price, "exit": price, "shares": position.shares,
        "initial_stop": plan.stop, "exit_stop": position.stop if setup.use_stop else None,
        "target": plan.target if setup.use_target and not setup.trailing else None,
        "trailing_atr": setup.trailing or None,
        "buy_fee": round(buy_fee, 6), "sell_fee": round(sell_fee, 6),
        "sell_tax": round(tax, 6), "slippage": round(slip, 6),
        "net_pnl": pnl, "net_return": pnl / position.paid,
        "reason": reason, "ambiguous": position.ambiguous,
        "sessions": index - position.entered + 1,
    }


def run_window(dataset, sessions, ranks, window, setup):
    result = Result(window, setup)
    positions = {}
    equity = peak = INITIAL_CASH
    trends = list(market_trends(dataset.indices, sessions)) if setup.market_filter else None
    for index in range(window.start, window.stop):
        day = sessions[index]
        today = dataset.quotes[day]
        suspect = dataset.blocked.get(day, ())
        final = index == window.stop - 1

        # Orders expire today. No reuse of same-day sale proceeds.
        orders = [plan for plan in ranks[index-1] if plan.stock.code not in positions]
        if trends is not None and len(positions) < SLOTS:
            # The condition is evaluated at the signal close, never on the fill day's close.
            permitted = []
            for plan in orders:
                state = trends[index-1][plan.stock.market]
                if state is True:
                    permitted.append(plan)
                else:
                    reason = "index_unavailable" if state is None else "market_filter_paused"
                    result.orders[reason] += 1
            orders = permitted
        for plan in orders[:SLOTS - len(positions)]:
            result.orders["submitted"] += 1
            code = plan.stock.code
            bar = today.get(code)
            fill, rejection = entry_decision(plan, bar)
            if rejection is not None:
                result.orders[rejection] += 1
                continue
            quantity = order_quantity(plan, equity, result.cash, setup)
            if not quantity:
                result.orders["insufficient_cash_or_budget"] += 1
                continue
            paid = quantity * fill * (1 + setup.costs.buy_rate)
            result.cash -= paid
            positions[code] = Position(plan, index, quantity, paid, fill, plan.stop, fill, fill=fill)
            result.orders["filled"] += 1

        for code, position in list(positions.items()):
            if code in suspect:
                position.blocked = True
            bar = today.get(code)
            if position.blocked or bar is None or bar.volume == 0:
                continue
            position.last = bar.close
            price, reason, ambiguous = exit_decision(position, bar, index, final, setup)
            position.ambiguous |= ambiguous
            if ambiguous:
                result.orders["ambiguous_bars"] += 1
            if price is not None:
                result.cash += position.shares * price * (1 - setup.costs.sell_rate)
                result.trades.append(record_trade(position, bar, index, price, reason, sessions, setup))
                del positions[code]
            elif setup.trailing and setup.use_stop:
                # The new stop is only available after today's close.
                trailing_stop(position, dataset, sessions, index, bar, setup.trailing)

        invested = sum(pos.last * pos.shares * (1 - setup.costs.sell_rate) for pos in positions.values())
        equity = result.cash + invested
        peak = max(peak, equity)
        stale = sum(pos.blocked or code not in today or today[code].volume == 0
                    for code, pos in positions.items())
        result.daily.append({
            "day": day, "cash": result.cash, "equity": equity, "investment": invested,
            "exposure": invested / equity, "drawdown": 1 - equity / peak,
            "open_positions": len(positions), "stale_positions": stale,
        })

    for code, position in positions.items():
        result.unresolved.append({
            "code": code, "name": position.plan.stock.name, "entry_day": sessions[position.entered],
            "entry": position.entry_price, "shares": position.shares, "last_price": position.last,
            "marked_value": position.last * position.shares * (1 - setup.costs.sell_rate),
            "at_cost": position.paid, "ambiguous": position.ambiguous,
            "reason": "가격 단절 이후 동결" if position.blocked else "구간 종료일 거래 불가",
        })
    return result


def metrics(result):
    pnl = [trade["net_pnl"] for trade in result.trades]
    gains = [value for value in pnl if value > 0]
    losses = [value for value in pnl if value < 0]
    last = result.daily[-1]
    return {
        "net_return": last["equity"] / INITIAL_CASH - 1,
        "max_drawdown": max(row["drawdown"] for row in result.daily),
        "trades": len(pnl), "win_rate": len(gains) / len(pnl) if pnl else None,
        "average_gain": mean(gains) if gains else None, "average_loss": mean(losses) if losses else None,
        "expectancy": mean(pnl) if pnl else None,
        "profit_factor": sum(gains) / -sum(losses) if losses else None,
        "average_hold": mean(trade["sessions"] for trade in result.trades) if pnl else None,
        "average_exposure": mean(row["exposure"] for row in result.daily),
        "unresolved": len(result.unresolved),
        "ambiguous_trades": sum(item["ambiguous"] for item in (*result.trades, *result.unresolved)),
        "submitted": result.orders["submitted"], "fills": result.orders["filled"],
    }
