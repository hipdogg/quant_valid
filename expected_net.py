"""Forecast next-session orders from information available at the signal close."""
import json
from dataclasses import dataclass, replace
from datetime import date
from math import ceil, floor, isfinite, log, sqrt
from statistics import mean, median

from quant_valid import atr14, tick

FACTORS = ("20일 시장 대비 수익률", "20일 추세 효율", "5일선 이격(ATR)",
           "5일 거래량 강도", "20일 거래대금", "20일 하방 변동성",
           "지수 60일선 이격", "지수 단기 변동성 비율",
           "진입 트리거 거리(ATR)", "허용 매수 폭(ATR)")
POLICIES = ("rank-only", "adaptive")
MODEL_VERSION = 1


@dataclass(frozen=True)
class Market:
    relative_base: float
    trend: float
    volatility: float

    @property
    def defensive(self):
        return self.trend <= 0 or self.volatility > 1


def markets_at(indices, dates):
    if len(dates) != 61:
        return {}
    result = {}
    for market, series in indices.items():
        closes = [series.get(day) for day in dates]
        if any(value is None for value in closes):
            continue
        returns = [right / left - 1 for left, right in zip(closes, closes[1:])]
        long_var = mean(r * r for r in returns)
        short_var = mean(r * r for r in returns[-20:])
        result[market] = Market(closes[-1] / closes[-21] - 1,
                                closes[-1] / mean(closes[-60:]) - 1,
                                sqrt(short_var / long_var) if long_var else 1)
    return result


def align(price, rounder):
    step = tick(price)
    return rounder(price / step) * step


def candidate(plan, bars, market, policy):
    atr = atr14(bars)
    entry, stop, target = plan.entry, plan.stop, plan.target
    if policy == "adaptive":
        resistance = max(bar.high for bar in bars[-(5 if market.defensive else 3):])
        entry = align(resistance + tick(resistance), ceil)
        cap = align(entry + (.15 if market.defensive else .35) * atr, floor)
        support = min(bar.low for bar in bars[-5:]) - .1 * atr
        stop = align(max(entry - 2 * atr, min(support, entry - atr)), floor)
        target = align(max(max(bar.high for bar in bars[-20:]),
                           cap + (1.5 if market.defensive else 2) * atr), ceil)
    else:
        cap = entry
    recent = bars[-21:]
    changes = [right.close - left.close for left, right in zip(recent, recent[1:])]
    movement = sum(map(abs, changes))
    downside = sqrt(mean(min(0, dx / bar.close) ** 2 for dx, bar in zip(changes, recent)))
    features = (
        plan.return20_pct / 100 - market.relative_base,
        sum(changes) / movement if movement else 0,
        (plan.close - mean(bar.close for bar in bars[-5:])) / atr,
        log((1 + mean(bar.volume for bar in bars[-5:])) /
            (1 + median(bar.volume for bar in bars[-20:]))),
        log(plan.turnover20_krw), downside, market.trend, market.volatility,
        (entry - plan.close) / atr, (cap - entry) / atr,
    )
    return replace(plan, entry=entry, stop=stop, target=target, max_entry=cap,
                   reward_risk=(target - cap) / (cap - stop),
                   market_regime="방어" if market.defensive else "추세"), features


def normalize(features, centers, scales):
    return tuple(max(-4, min(4, (x - c) / s)) for x, c, s in zip(features, centers, scales))


@dataclass(frozen=True)
class Model:
    policy: str
    through: date
    centers: tuple
    scales: tuple
    net: tuple
    fill: tuple

    def score(self, plan, features):
        values = normalize(features, self.centers, self.scales)
        contributions = [x * w for x, w in zip(values, self.net[1:])]
        probability = self.fill[0] + sum(x * w for x, w in zip(values, self.fill[1:]))
        drivers = sorted(zip(contributions, FACTORS), key=lambda item: -abs(item[0]))[:3]
        reason = " · ".join(f"{name} {value * 100:+.2f}%p" for value, name in drivers if value)
        return replace(plan, score=self.net[0] + sum(contributions),
                       fill_probability=max(0, min(1, probability)), signal_reason=reason)


def read_model(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("version") != MODEL_VERSION
            or data.get("factors") != list(FACTORS) or data.get("policy") not in POLICIES
            or not isinstance(data.get("through"), str)):
        raise ValueError("기대수익 모델 버전 또는 설정 오류")
    size = len(FACTORS)
    for key, length in (("centers", size), ("scales", size), ("net", size + 1), ("fill", size + 1)):
        values = data.get(key)
        if not isinstance(values, list) or len(values) != length or not all(
            type(value) in (int, float) and isfinite(value) for value in values
        ):
            raise ValueError(f"기대수익 모델 {key} 값 오류")
    if min(data["scales"]) <= 0:
        raise ValueError("기대수익 모델 표준화 값 오류")
    return Model(data["policy"], date.fromisoformat(data["through"]), tuple(data["centers"]),
                 tuple(data["scales"]), tuple(data["net"]), tuple(data["fill"]))


def rank_candidates(candidates, model, limit):
    scored = [model.score(plan, values) for plan, values in candidates]
    return sorted((plan for plan in scored if plan.score > 0),
                  key=lambda plan: (-plan.score, plan.stock.code))[:limit]
