"""The optional market filter uses only completed index closes."""
from collections import deque
from math import isfinite

MARKET_SMA = 60
MARKETS = ("KOSPI", "KOSDAQ")


def market_trends(indices, sessions):
    """Return True (open to entries), False (paused), or None (insufficient data)."""
    closes = {market: deque(maxlen=MARKET_SMA) for market in MARKETS}
    for day in sessions:
        states = {}
        for market, window in closes.items():
            close = indices.get(market, {}).get(day)
            if close is None or not isfinite(close) or close <= 0:
                window.clear()
            else:
                window.append(close)
            states[market] = close > sum(window) / MARKET_SMA if len(window) == MARKET_SMA else None
        yield states
