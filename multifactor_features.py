"""Point-in-time price and volume factors for the Korean equity screen."""
from dataclasses import replace
from math import ceil, floor

import numpy as np
from scipy.stats import rankdata

from quant_valid import atr14, tick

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
    index = np.asarray(index, dtype=float)
    returns = index[1:] / index[:-1] - 1
    trend = index[-1] / index[-60:].mean() - 1
    vol = np.sqrt(np.mean(returns[-20:] ** 2))
    vol_ratio = vol / max(1e-9, np.sqrt(np.mean(returns ** 2)))
    regime = ("상승" if trend > 0 else "하락") + ("·고변동" if vol_ratio > 1 else "·저변동")
    return returns, (trend, vol, vol_ratio, breadth), regime


def raw_factors(plan, bars, market_returns):
    prices = np.asarray([bar.close for bar in bars], dtype=float)
    volumes = np.asarray([bar.volume for bar in bars], dtype=float)
    daily = prices[1:] / prices[:-1] - 1
    later = daily[-20:]
    # Estimate beta on the 40 sessions before the 20-session residual window.
    prior = market_returns[:40]
    prior = prior - prior.mean()
    variance = prior @ prior
    beta = ((daily[:40] - daily[:40].mean()) @ prior / variance) if variance > 1e-12 else 0.
    beta = np.clip(beta, -3, 3)
    changes = np.diff(prices[-21:])
    gains, losses = np.maximum(changes[-14:], 0).sum(), -np.minimum(changes[-14:], 0).sum()
    average = 100 * gains / (gains + losses) if gains + losses else 50.
    atr = plan.atr14_pct / 100
    vol = np.sqrt(np.mean(later ** 2))
    total_vol = max(1e-9, np.sqrt(np.mean(daily ** 2)))
    return np.asarray((
        prices[-1] / prices[-6] - 1, plan.return20_pct / 100, plan.return60_pct / 100,
        changes.sum() / max(1e-9, np.abs(changes).sum()),
        plan.return20_pct / 100 - (np.prod(1 + market_returns[-20:]) - 1),
        (later - beta * market_returns[-20:]).sum(),
        average, (prices[-1] - prices[-20:].mean()) / max(1e-9, prices[-20:].std()),
        (prices[-1] / prices[-5:].mean() - 1) / atr,
        prices[-1] / max(bar.high for bar in bars[-20:]) - 1, daily[-3:].sum() / atr,
        np.log((1 + volumes[-5:].mean()) / (1 + np.median(volumes[-20:]))),
        np.log(plan.turnover20_krw),
        np.dot(np.sign(later), volumes[-20:]) / max(1, volumes[-20:].sum()),
        atr, vol, np.sqrt(np.mean(np.minimum(later, 0) ** 2)), vol / total_vol,
    ))


def market_breadth(current, past):
    moves = [bar.close > past[code].close for code, bar in current.items()
             if bar.volume and code in past and past[code].volume]
    return sum(moves) / len(moves) if moves else np.nan


def factor_rows(plans, bars_by_code, index, breadth):
    if not plans:
        return np.empty((0, len(FEATURES))), ""
    market_returns, context, regime = market_state(index, breadth)
    raw = np.stack([raw_factors(plan, bars_by_code[plan.stock.code], market_returns) for plan in plans])
    ranked = np.full(raw.shape, np.nan)
    for j, column in enumerate(raw.T):
        good = np.isfinite(column)
        count = np.count_nonzero(good)
        if count:
            ranked[good, j] = (rankdata(column[good]) - .5) / count - .5
    trend, vol, _, _ = context
    state = np.tile(context, (len(plans), 1))
    absolute_relative = np.clip(raw[:, 4], -.5, .5)
    return np.column_stack((ranked, state, absolute_relative, absolute_relative * trend,
                            ranked[:, 10] * vol)), regime


def execution_row(features, plan, policy):
    return (*features, plan.entry / plan.close - 1, (plan.entry - plan.stop) / plan.entry,
            float(policy == "early"), float(policy == "confirmed"))
