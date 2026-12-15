"""Diagnostics on the day’s top five, with one component removed at a time."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import date, datetime
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

from quant_valid import (MAX_HOLD_SESSIONS, RECOMMENDATION_COUNT, rank_by_recent_strength,
                         rank_by_trend_efficiency)
from validate import version
from validation_data import collect, read_dataset
from validation_engine import (
    Costs, Position, Setup, WARMUP, Window, exit_decision, metrics, ranked_days, run_window, trailing_stop,
)

BASE = "현재 기준"
NO_MOMENTUM = "모멘텀 점수 제외"
NO_EFFICIENCY = "추세 효율 점수 제외"
NO_STOP = "손절 제외"
NO_TARGET = "익절 제외"
TIME_ONLY = "손절·익절 제외"
CONTROL = "현재 점수 6~10위"
COSTS = {"기본": Costs(), "스트레스": Costs(.001, .001, .002, .001)}
WIDE_TREND = "중기 순위 10후보"
WIDE_RECENT = "5일 가중 순위 10후보"


def select_cohorts(dataset, sessions, recent_ten_day=False):
    names = (BASE, WIDE_TREND, WIDE_RECENT) if recent_ten_day else (BASE, NO_MOMENTUM, NO_EFFICIENCY, CONTROL)
    cohorts = {name: [] for name in names}
    for index, plans in enumerate(ranked_days(dataset, sessions)):
        dates = sessions[index - 20:index + 1] if plans else ()
        bars = {plan.stock: [dataset.quotes[day][plan.stock.code] for day in dates] for plan in plans}
        scored = rank_by_trend_efficiency(plans, bars)
        ordered = sorted(scored, key=lambda plan: (-plan.score, plan.stock.code))
        cohorts[BASE].append(ordered[:5])
        if recent_ten_day:
            recent = sorted(rank_by_recent_strength(scored), key=lambda plan: (-plan.score, plan.stock.code))
            cohorts[WIDE_TREND].append(ordered[:RECOMMENDATION_COUNT])
            cohorts[WIDE_RECENT].append(recent[:RECOMMENDATION_COUNT])
            continue
        cohorts[CONTROL].append(ordered[5:10])
        for name, field in ((NO_MOMENTUM, "efficiency_percentile"), (NO_EFFICIENCY, "momentum_percentile")):
            cohorts[name].append(sorted(scored, key=lambda plan: (-getattr(plan, field), plan.stock.code))[:5])
    return cohorts


def individual_orders(dataset, sessions, ranks, window, setup, minimum_horizon=0):
    """One normalized order per candidate. Keep unresolved orders explicitly missing."""
    orders = []
    horizon = max(setup.hold, minimum_horizon)
    for entry in range(window.start, window.stop - horizon + 1):
        for plan in ranks[entry - 1]:
            code = plan.stock.code
            bar = dataset.quotes[sessions[entry]].get(code)
            if not bar or not bar.volume or not bar.open <= plan.entry <= bar.high:
                orders.append((plan.day, code, "미체결", 0.0))
                continue
            paid = plan.entry * (1 + setup.costs.buy_rate)
            position = Position(plan, entry, 1, paid, plan.entry, plan.stop, plan.entry)
            price = None
            for index in range(entry, window.stop):
                day = sessions[index]
                if code in dataset.blocked.get(day, ()):
                    break
                quote = dataset.quotes[day].get(code)
                if not quote or not quote.volume:
                    continue
                price, _, _ = exit_decision(position, quote, index, False, setup)
                if price is not None:
                    orders.append((plan.day, code, "완료", price * (1 - setup.costs.sell_rate) / paid - 1))
                    break
                if setup.trailing and setup.use_stop:
                    trailing_stop(position, dataset, sessions, index, quote, setup.trailing)
            if price is None:
                orders.append((plan.day, code, "미해결", None))
    return orders


def order_statistics(orders):
    completed = [row[3] for row in orders if row[2] == "완료"]
    observed = [row[3] for row in orders if row[3] is not None]
    missing = len(orders) - len(observed)
    return {
        "diagnostic_orders": len(orders), "diagnostic_fills": len(completed) + missing,
        "diagnostic_unresolved": missing,
        "diagnostic_fill_rate": (len(completed) + missing) / len(orders) if orders else None,
        "net_per_order": mean(observed) if observed else None,
        "net_per_fill": mean(completed) if completed else None,
    }


def daily_order_means(orders):
    observations = defaultdict(list)
    for day, _, _, value in orders:
        observations[day].append(value)
    return {day: mean(values) for day, values in observations.items() if None not in values}


def paired_month_range(base, altered):
    months = defaultdict(list)
    for day in sorted(base.keys() & altered.keys()):
        months[day.strftime("%Y-%m")].append(altered[day] - base[day])
    if not months:
        return None, None, None, 0
    blocks = [(sum(values), len(values)) for values in months.values()]
    count = sum(rows for _, rows in blocks)
    delta = sum(total for total, _ in blocks) / count
    if len(blocks) < 6:
        return delta, None, None, count
    rng = random.Random(20261205)
    draws = []
    for _ in range(3000):
        sample = rng.choices(blocks, k=len(blocks))
        draws.append(sum(total for total, _ in sample) / sum(rows for _, rows in sample))
    draws.sort()
    return delta, draws[75], draws[2924], count


def compare(dataset, sessions, cohorts, windows, recent_ten_day=False):
    for window in windows:
        for cost_name, costs in COSTS.items():
            base = Setup(BASE, costs=costs)
            variants = [
                (base, BASE), (replace(base, name=NO_MOMENTUM), NO_MOMENTUM),
                (replace(base, name=NO_EFFICIENCY), NO_EFFICIENCY),
                (replace(base, name=NO_STOP, use_stop=False), BASE),
                (replace(base, name=NO_TARGET, use_target=False), BASE),
                (replace(base, name=TIME_ONLY, use_stop=False, use_target=False), BASE),
                (replace(base, name=CONTROL), CONTROL),
            ]
            minimum_horizon = 0
            if recent_ten_day:
                minimum_horizon = MAX_HOLD_SESSIONS
                variants = [
                    (replace(base, name="중기 순위 · 5후보·5일"), BASE),
                    (replace(base, name="중기 순위 · 5후보·10일", hold=MAX_HOLD_SESSIONS), BASE),
                    (replace(base, name=f"{WIDE_TREND}·10일", hold=MAX_HOLD_SESSIONS), WIDE_TREND),
                    (replace(base, name=f"{WIDE_RECENT}·5일"), WIDE_RECENT),
                    (replace(base, name=f"{WIDE_RECENT}·10일", hold=MAX_HOLD_SESSIONS), WIDE_RECENT),
                ]
            reference = None
            for setup, key in variants:
                ranks = cohorts[key]
                aggregate = metrics(run_window(dataset, sessions, ranks, window, setup))
                orders = individual_orders(dataset, sessions, ranks, window, setup, minimum_horizon)
                by_day = daily_order_means(orders)
                if reference is None:
                    reference = by_day
                delta, low, high, days = paired_month_range(reference, by_day)
                yield {
                    "window": window.name, "start": sessions[window.start], "end": sessions[window.stop - 1],
                    "cost": cost_name, "strategy": setup.name, **aggregate, **order_statistics(orders),
                    "paired_delta": delta, "paired_low": low, "paired_high": high, "paired_days": days,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".validation-cache"))
    parser.add_argument("--output", type=Path, default=Path("reports/ablation"))
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--recent-ten-day", action="store_true",
                        help="5일 가중 순위, 후보 10개, 최대 10거래일을 따로 비교")
    args = parser.parse_args()
    if not args.start <= args.end < datetime.now(ZoneInfo("Asia/Seoul")).date():
        parser.error("종료일은 한국시간 기준 어제까지 지정할 수 있습니다.")

    folder = args.cache / f"naver-v1-{args.start}-{args.end}"
    try:
        if not args.offline:
            folder = collect(args.cache, args.start, args.end, args.workers)
        dataset = read_dataset(folder, args.start, args.end)
        sessions = sorted(dataset.quotes)
        split = WARMUP + int((len(sessions) - WARMUP) * .6)
        horizon = MAX_HOLD_SESSIONS if args.recent_ten_day else Setup(BASE).hold
        if min(split - WARMUP, len(sessions) - split) < horizon:
            raise ValueError(f"준비 기간 이후 각 구간에 최소 {horizon}거래일이 필요합니다.")
        cohorts = select_cohorts(dataset, sessions, args.recent_ten_day)
        windows = (Window("개발", WARMUP, split), Window("후반", split, len(sessions)))
        rows = list(compare(dataset, sessions, cohorts, windows, args.recent_ten_day))
        args.output.mkdir(parents=True, exist_ok=True)
        output = Path(mkdtemp(prefix=f"{args.end}-", dir=args.output))
        with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=tuple(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        check = version()
        check["ablation_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        metadata = {
            "input": dataset.quality, "version": check, "costs": {key: asdict(x) for key, x in COSTS.items()},
            "data_start": sessions[0], "data_end": sessions[-1], "sessions": len(sessions),
            "development_fraction": .6, "hold_sessions": horizon,
            "top_n": RECOMMENDATION_COUNT if args.recent_ten_day else 5,
            "experiment": "recent-ten-day" if args.recent_ten_day else "ablation",
        }
        (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"비교 실패: {error}\n")

    for row in rows:
        per_order = row["net_per_order"]
        order_text = f"{per_order:+.3%}" if per_order is not None else "표본 없음"
        print(f"{row['window']} | {row['cost']} | {row['strategy']} | "
              f"계좌 {row['net_return']:+.2%} | 낙폭 {row['max_drawdown']:.2%} | 주문당 {order_text}")
    print(f"비교 저장: {output.resolve()}")


if __name__ == "__main__":
    main()
