"""Point-in-time price and volume factors for the Korean equity screen."""
from dataclasses import replace
from math import ceil, floor, fsum, isfinite, log, nan, sqrt
from statistics import mean, median, pstdev

from quant_valid import atr14, percentiles, tick

FACTORS = (
    "return5", "return20", "return60", "efficiency20", "relative20", "residual20",
    "rsi14", "z20", "distance5", "drawdown20", "rebound",
    "relative_volume", "turnover", "signed_volume",
    "atr_pct", "realized20", "downside20", "volatility_ratio",
)
REVERSION = frozenset(("rsi14", "z20", "distance5", "drawdown20", "rebound"))
MARKET_FIELDS = ("market_trend", "market_volatility", "market_vol_ratio", "breadth",
                 "relative20_absolute", "relative_x_trend", "rebound_x_vol")
FEATURES = (*FACTORS, *MARKET_FIELDS)
EXECUTION = ("entry_distance", "risk_distance", "is_early", "is_confirmed")
POLICIES = ("fixed", "early", "confirmed")


def levels(plan, bars):
    """Predefined order menu sharing tick rules, next-session entry and minimum 2R."""
    atr = atr14(bars)
    levels_by_policy = [plan]
    for trigger, span in (((plan.close + bars[-1].high) / 2, 1.25),
                          (max(bar.high for bar in bars[-3:]), 1.75)):
        step = tick(trigger)
        entry = (floor(trigger / step) + 1) * step
        support = min(bar.low for bar in bars[-5:])
        raw_stop = max(entry - span * atr, min(support, entry - atr))
        step = tick(raw_stop)
        stop = floor(raw_stop / step) * step
        raw_target = entry + 2 * (entry - stop)
        step = tick(raw_target)
        target = ceil(raw_target / step) * step
        levels_by_policy.append(replace(plan, entry=entry, stop=stop, target=target,
                                       reward_risk=(target - entry) / (entry - stop)))
    return tuple(levels_by_policy)


def market_state(index, breadth):
    """Use a dated market index and contemporaneous breadth, including screen failures."""
    returns = [right / left - 1 for left, right in zip(index, index[1:])]
    trend = index[-1] / mean(index[-60:]) - 1
    vol = sqrt(mean(r * r for r in returns[-20:]))
    vol_ratio = vol / max(1e-9, sqrt(mean(r * r for r in returns)))
    regime = ("상승" if trend > 0 else "하락") + ("·고변동" if vol_ratio > 1 else "·저변동")
    return returns, (trend, vol, vol_ratio, breadth), regime


def raw_factors(plan, bars, market_returns, market_return20):
    prices = [bar.close for bar in bars]
    volumes = [bar.volume for bar in bars]
    daily = [right / left - 1 for left, right in zip(prices, prices[1:])]
    later = daily[-20:]
    # Estimate beta on the 40 sessions before the 20-session residual window.
    market_mean = mean(market_returns[:40])
    stock_mean = mean(daily[:40])
    prior = [r - market_mean for r in market_returns[:40]]
    variance = fsum(delta * delta for delta in prior)
    covariance = fsum((r - stock_mean) * delta for r, delta in zip(daily[:40], prior))
    beta = max(-3., min(3., covariance / variance)) if variance > 1e-12 else 0.
    changes = [right - left for left, right in zip(prices[-21:], prices[-20:])]
    gains = sum(max(change, 0) for change in changes[-14:])
    losses = sum(-min(change, 0) for change in changes[-14:])
    average = 100 * gains / (gains + losses) if gains + losses else 50.
    atr = plan.atr14_pct / 100
    vol = sqrt(mean(r * r for r in later))
    total_vol = max(1e-9, sqrt(mean(r * r for r in daily)))
    signed_volume = sum(((r > 0) - (r < 0)) * volume for r, volume in zip(later, volumes[-20:]))
    return (
        prices[-1] / prices[-6] - 1, plan.return20_pct / 100, plan.return60_pct / 100,
        sum(changes) / max(1e-9, sum(map(abs, changes))),
        plan.return20_pct / 100 - market_return20,
        fsum(r - beta * m for r, m in zip(later, market_returns[-20:])),
        average, (prices[-1] - mean(prices[-20:])) / max(1e-9, pstdev(prices[-20:])),
        (prices[-1] / mean(prices[-5:]) - 1) / atr,
        prices[-1] / max(bar.high for bar in bars[-20:]) - 1, fsum(daily[-3:]) / atr,
        log((1 + mean(volumes[-5:])) / (1 + median(volumes[-20:]))),
        log(plan.turnover20_krw),
        signed_volume / max(1, sum(volumes[-20:])),
        atr, vol, sqrt(mean(min(r, 0) ** 2 for r in later)), vol / total_vol,
    )


def market_breadth(current, past):
    moves = [bar.close > past[code].close for code, bar in current.items()
             if bar.volume and code in past and past[code].volume]
    return sum(moves) / len(moves) if moves else nan


def factor_rows(plans, bars_by_code, index, breadth):
    if not plans:
        return [], ""
    market_returns, context, regime = market_state(index, breadth)
    market_return20 = index[-1] / index[-21] - 1
    raw = [raw_factors(plan, bars_by_code[plan.stock.code], market_returns, market_return20) for plan in plans]
    ranked_columns = []
    for column in zip(*raw):
        ranks = percentiles({i: value for i, value in enumerate(column) if isfinite(value)})
        count = len(ranks)
        ranked_columns.append([((ranks[i] * (count - 1) + .5) / count - .5) if i in ranks else nan
                               for i in range(len(column))])
    trend, vol, _, _ = context
    relative = [max(-.5, min(.5, row[4])) for row in raw]
    rows = [(*ranks, *context, rs, rs * trend, ranks[10] * vol)
            for ranks, rs in zip(zip(*ranked_columns), relative)]
    return rows, regime


def execution_row(features, plan, policy):
    return (*features, plan.entry / plan.close - 1, (plan.entry - plan.stop) / plan.entry,
            float(policy == "early"), float(policy == "confirmed"))
