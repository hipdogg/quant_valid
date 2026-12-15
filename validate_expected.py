"""Compare the existing Korean strategy with two frozen order-return models."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

from ablation import COSTS, paired_month_range
from expected_net import (FACTORS, MODEL_VERSION, POLICIES, Model, candidate, markets_at,
                          normalize, rank_candidates)
from quant_valid import (MAX_HOLD_SESSIONS, RECOMMENDATION_COUNT, rank_by_recent_strength,
                         rank_by_trend_efficiency)
from validate import version
from validation_data import collect, read_dataset
from validation_engine import (
    Position, Setup, WARMUP, Window, entry_decision, exit_decision, metrics, ranked_days, run_window,
)

HOLD = MAX_HOLD_SESSIONS
RIDGE = .1
MIN_ORDERS = 300
MIN_FILLS = 50
BASE = "recent-strength"


def order_outcome(dataset, dates, plan, entry, stop, setup):
    """Return (net per order, filled). None marks a filled but unresolved order."""
    code = plan.stock.code
    bar = dataset.quotes[dates[entry]].get(code)
    fill, rejection = entry_decision(plan, bar)
    if rejection is not None:
        return 0., 0
    paid = fill * (1 + setup.costs.buy_rate)
    position = Position(plan, entry, 1, paid, fill, plan.stop, fill, fill=fill)
    for index in range(entry, stop):
        day = dates[index]
        if code in dataset.blocked.get(day, ()):
            break
        quote = dataset.quotes[day].get(code)
        if quote is not None and quote.volume:
            price, _, _ = exit_decision(position, quote, index, False, setup)
            if price is not None:
                return price * (1 - setup.costs.sell_rate) / paid - 1, 1
    return None, 1


def signal_days(dataset, dates):
    base = []
    variants = {policy: [] for policy in POLICIES}
    for index, plans in enumerate(ranked_days(dataset, dates)):
        back = dates[index - 60:index + 1] if plans else []
        market = markets_at(dataset.indices, back)
        bars = {plan.stock: [dataset.quotes[day][plan.stock.code] for day in back] for plan in plans}
        scored = rank_by_recent_strength(rank_by_trend_efficiency(plans, bars))
        base.append(sorted(scored, key=lambda plan: (-plan.score, plan.stock.code))[:RECOMMENDATION_COUNT])
        for policy in POLICIES:
            variants[policy].append([
                candidate(plan, bars[plan.stock], market[plan.stock.market], policy)
                for plan in plans if plan.stock.market in market
            ])
    return base, variants


def fit(dataset, dates, candidates, split, policy):
    setup = Setup(policy, hold=HOLD, costs=COSTS["스트레스"])
    examples, unresolved = [], 0
    for entry in range(WARMUP, split - HOLD + 1):
        for plan, features in candidates[entry - 1]:
            net, fill = order_outcome(dataset, dates, plan, entry, split, setup)
            if net is None:
                unresolved += 1
            else:
                examples.append((features, net, fill))
    if len(examples) < MIN_ORDERS or sum(row[2] for row in examples) < MIN_FILLS:
        raise ValueError(f"{policy}: 개발 구간 주문·체결 표본 부족")
    columns = list(zip(*(row[0] for row in examples)))
    centers = tuple(map(mean, columns))
    scales = tuple(pstdev(col) or 1 for col in columns)
    width = len(centers) + 1
    matrix = [[0.] * (width + 2) for _ in range(width)]
    for features, net, fill in examples:
        row = (1., *normalize(features, centers, scales))
        for i, x in enumerate(row):
            for j in range(i, width):
                matrix[i][j] += x * row[j]
            matrix[i][-2] += x * net
            matrix[i][-1] += x * fill
    for i in range(1, width):
        matrix[i][i] += RIDGE * len(examples)
        for j in range(i):
            matrix[i][j] = matrix[j][i]
    # Positive definite after the ridge penalty. Solve both targets with one elimination.
    for i in range(width):
        pivot = matrix[i][i]
        matrix[i] = [value / pivot for value in matrix[i]]
        for j in range(width):
            if i != j:
                factor = matrix[j][i]
                matrix[j] = [value - factor * subtract for value, subtract in zip(matrix[j], matrix[i])]
    model = Model(policy, dates[split - 1], centers, scales,
                  tuple(row[-2] for row in matrix), tuple(row[-1] for row in matrix))
    return model, {"resolved_orders": len(examples), "unresolved_orders": unresolved,
                   "filled_resolved": sum(row[2] for row in examples)}


def portfolio_returns(result):
    from validation_engine import INITIAL_CASH

    previous, series = INITIAL_CASH, {}
    for row in result.daily:
        series[row["day"]] = row["equity"] / previous - 1
        previous = row["equity"]
    return series


def order_metrics(dataset, dates, ranks, window, setup):
    values, fills, unresolved = [], 0, 0
    for entry in range(window.start, window.stop - HOLD + 1):
        for plan in ranks[entry - 1]:
            net, fill = order_outcome(dataset, dates, plan, entry, window.stop, setup)
            fills += fill
            if net is None:
                unresolved += 1
            else:
                values.append(net)
    count = len(values) + unresolved
    return {"signals": count, "signal_fill_rate": fills / count if count else None,
            "signal_net_per_order": mean(values) if values else None, "signal_unresolved": unresolved}


def compare(dataset, dates, ranks, windows):
    for window in windows:
        for cost, rates in COSTS.items():
            reference = None
            for name, orders in ranks.items():
                # Keep a full standard holding horizon in each isolated evaluation window.
                bounded = orders[:window.stop - HOLD] + [()] * HOLD
                setup = Setup(name, hold=HOLD, costs=rates)
                result = run_window(dataset, dates, bounded, window, setup)
                series = portfolio_returns(result)
                if reference is None:
                    reference = series
                _, low, high, _ = paired_month_range(reference, series)
                yield {"window": window.name, "start": dates[window.start], "end": dates[window.stop - 1],
                       "cost": cost, "strategy": name, **metrics(result),
                       **order_metrics(dataset, dates, orders, window, setup),
                       "paired_daily_low": low, "paired_daily_high": high}


def historical_gate(rows, policy):
    stats = {(row["window"], row["cost"], row["strategy"]): row for row in rows}
    for window in ("전체 평가", "평가 전반", "평가 후반"):
        for cost in COSTS:
            old = stats[window, cost, BASE]
            new = stats[window, cost, policy]
            if (min(old["trades"], new["trades"]) < 30 or old["unresolved"] or new["unresolved"]
                    or new["net_return"] <= old["net_return"]):
                return False
    stress = stats["전체 평가", "스트레스", policy]
    old = stats["전체 평가", "스트레스", BASE]
    return (stress["net_return"] > 0 and stress["max_drawdown"] <= old["max_drawdown"]
            and stress["paired_daily_low"] is not None and stress["paired_daily_low"] > 0)


def run(args):
    folder = args.cache / f"naver-v1-{args.start}-{args.end}"
    if not args.offline:
        folder = collect(args.cache, args.start, args.end, args.workers)
    dataset = read_dataset(folder, args.start, args.end)
    dates = sorted(dataset.quotes)
    coverage = dataset.quality
    if (sum(len(series) == len(dates) for series in dataset.indices.values()) != 2
            or len(coverage["failed_symbols"]) > .05 * coverage["listed"]):
        raise ValueError("지수 또는 종목 캐시 누락이 커서 비교 불가")
    split = WARMUP + int((len(dates) - WARMUP) * .6)
    middle = split + (len(dates) - split) // 2
    if min(split - WARMUP, middle - split, len(dates) - middle) < 63:
        raise ValueError("개발 구간 또는 순차 평가 구간 63거래일 미만")
    base, candidates = signal_days(dataset, dates)
    ranks, training, models = {BASE: base}, {}, {}
    for policy in POLICIES:
        model, training[policy] = fit(dataset, dates, candidates[policy], split, policy)
        models[policy] = model
        ranks[policy] = [rank_candidates(day, model, RECOMMENDATION_COUNT) for day in candidates[policy]]
    windows = (Window("전체 평가", split + 1, len(dates)),
               Window("평가 전반", split + 1, middle), Window("평가 후반", middle, len(dates)))
    rows = list(compare(dataset, dates, ranks, windows))
    gate = {policy: historical_gate(rows, policy) for policy in POLICIES}
    args.output.mkdir(parents=True, exist_ok=True)
    for policy, model in models.items():
        metadata = {"version": MODEL_VERSION, "factors": FACTORS, **asdict(model)}
        (args.output / f"{policy}.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with (args.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"data": coverage, "development": [dates[WARMUP], dates[split - 1]],
                "training": training, "historical_gate": gate,
                "adoption": "기본 전략 유지 · 독립적인 후속 표본 필요",
                "costs": {key: asdict(cost) for key, cost in COSTS.items()}, "ridge": RIDGE,
                "code": version(), "experiment_sha256": hashlib.sha256(
                    Path(__file__).read_bytes() + Path(__file__).with_name("expected_net.py").read_bytes()
                ).hexdigest()}
    (args.output / "run.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"데이터 {dates[0]} ~ {dates[-1]} · {len(dates)}거래일 · {len(dataset.stocks)}종목")
    for row in rows:
        print(f"{row['window']} | {row['cost']} | {row['strategy']} | "
              f"순수익 {row['net_return']:+.2%} | 낙폭 {row['max_drawdown']:.2%} | "
              f"거래 {row['trades']} | 투자 비중 {row['average_exposure']:.2%}")
    print(f"과거 표본 채택 기준 {gate} · {metadata['adoption']}")


def main():
    today = datetime.now(ZoneInfo("Asia/Seoul")).date()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=today - timedelta(days=1096))
    parser.add_argument("--end", type=date.fromisoformat, default=today - timedelta(days=1))
    parser.add_argument("--cache", type=Path, default=Path(".validation-cache"))
    parser.add_argument("--output", type=Path, default=Path("reports/expected-validation"))
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not args.start <= args.end < today:
        parser.error("종료일은 한국시간 기준 어제까지입니다.")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"기대수익 검증 실패 · 판단 불가: {error}\n")


if __name__ == "__main__":
    main()
