"""Compare holding periods for the same daily top-10 Korean stock signals."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

from ablation import (COSTS, WIDE_RECENT, daily_order_means, individual_orders,
                      order_statistics, paired_month_range, select_cohorts)
from quant_valid import HOLD_CHOICES, RECOMMENDATION_COUNT, TRAILING_ATR, TRAILING_HOLD_CHOICES
from validate import version
from validation_data import collect, read_dataset
from validation_engine import Setup, WARMUP, Window, metrics, run_window

MAX_HORIZON = max(HOLD_CHOICES)
MIN_TRADES = 30
EQUAL_SLOTS = RECOMMENDATION_COUNT
REFERENCE = "fixed-10"


def setups():
    fixed = [Setup(f"fixed-{days}", hold=days, slots=EQUAL_SLOTS) for days in HOLD_CHOICES]
    trailing = [Setup(f"trailing-{days}", hold=days, trailing=TRAILING_ATR, slots=EQUAL_SLOTS)
                for days in TRAILING_HOLD_CHOICES]
    return [*fixed, *trailing]


def windows_for(sessions):
    split = WARMUP + int((len(sessions) - WARMUP) * .6)
    middle = split + (len(sessions) - split) // 2
    if min(split - WARMUP, middle - split, len(sessions) - middle) < 63:
        raise ValueError("개발 및 평가의 각 구간에 최소 63거래일 필요")
    return (Window("개발", WARMUP, split), Window("평가", split, len(sessions)),
            Window("평가 전반", split, middle), Window("평가 후반", middle, len(sessions)))


def compare(dataset, dates, ranks, window):
    # Give every submitted order the same 20-session opportunity to close within the window.
    last_signal = window.stop - MAX_HORIZON - 1
    bounded = ranks[:last_signal + 1] + [[] for _ in range(len(ranks) - last_signal - 1)]
    candidates = setups()
    for name, costs in COSTS.items():
        reference_orders = individual_orders(
            dataset, dates, ranks, window, replace(next(x for x in candidates if x.name == REFERENCE),
                                                  costs=costs), MAX_HORIZON)
        reference_days = daily_order_means(reference_orders)
        for setup in candidates:
            setup = replace(setup, costs=costs)
            account = metrics(run_window(dataset, dates, bounded, window, setup))
            orders = reference_orders if setup.name == REFERENCE else individual_orders(
                dataset, dates, ranks, window, setup, MAX_HORIZON)
            delta, low, high, paired_days = paired_month_range(reference_days, daily_order_means(orders))
            yield {"window": window.name, "start": dates[window.start], "end": dates[window.stop - 1],
                   "cost": name, "strategy": setup.name, **account, **order_statistics(orders),
                   "paired_order_delta": delta, "paired_order_low": low,
                   "paired_order_high": high, "paired_days": paired_days}


def select(development):
    """Freeze the selection using development portfolio returns only."""
    rows = {(row["strategy"], row["cost"]): row for row in development}
    eligible = [setup.name for setup in setups() if all(
        rows[setup.name, cost]["trades"] >= MIN_TRADES and not rows[setup.name, cost]["unresolved"]
        for cost in COSTS
    )]
    return max(eligible, key=lambda name: (min(rows[name, cost]["net_return"] for cost in COSTS),
                                           name == REFERENCE), default=REFERENCE)


def confirmation(chosen, rows):
    if chosen == REFERENCE:
        return False
    stats = {(row["window"], row["strategy"], row["cost"]): row for row in rows}
    for window in ("평가", "평가 전반", "평가 후반"):
        for cost in COSTS:
            old = stats[window, REFERENCE, cost]
            new = stats[window, chosen, cost]
            if (min(old["trades"], new["trades"]) < MIN_TRADES or old["unresolved"] or new["unresolved"]
                    or new["net_return"] <= old["net_return"]):
                return False
    row = stats["평가", chosen, "스트레스"]
    return (row["net_return"] > 0 and not row["diagnostic_unresolved"]
            and row["paired_order_low"] is not None and row["paired_order_low"] > 0)


def run(args):
    folder = args.cache / f"naver-v1-{args.start}-{args.end}"
    if not args.offline:
        folder = collect(args.cache, args.start, args.end, args.workers)
    dataset = read_dataset(folder, args.start, args.end)
    dates = sorted(dataset.quotes)
    if (any(len(values) != len(dates) for values in dataset.indices.values())
            or len(dataset.quality["failed_symbols"]) > .05 * dataset.quality["listed"]):
        raise ValueError("가격 데이터 누락이 커서 검증할 수 없습니다.")
    windows = windows_for(dates)
    print(f"일봉 {dates[0]}~{dates[-1]} · {len(dates)}일 · {len(dataset.stocks):,}종목", flush=True)
    ranks = select_cohorts(dataset, dates, recent_ten_day=True)[WIDE_RECENT]
    development = list(compare(dataset, dates, ranks, windows[0]))
    chosen = select(development)
    print(f"개발 구간 선택: {chosen}", flush=True)
    evaluation = [row for window in windows[1:] for row in compare(dataset, dates, ranks, window)]
    passed = confirmation(chosen, evaluation)
    rows = [*development, *evaluation]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    source = Path(__file__).resolve().parent
    settings = {"input_start": dates[0], "input_end": dates[-1], "data": dataset.quality,
                "source": version(), "holding_sha256": hashlib.sha256(
                    (source / "holding_validation.py").read_bytes() + (source / "ablation.py").read_bytes()
                ).hexdigest(), "costs": {key: asdict(cost) for key, cost in COSTS.items()},
                "top_n": RECOMMENDATION_COUNT, "slots": EQUAL_SLOTS, "common_horizon": MAX_HORIZON,
                "candidates": [asdict(setup) for setup in setups()], "development_pick": chosen,
                "passes_historical_gate": passed}
    (args.output / "run.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    for row in rows:
        if row["window"] in ("개발", "평가") or row["strategy"] in (chosen, REFERENCE):
            value = row["net_per_order"]
            order_text = f"{value:+.3%}" if value is not None else "표본 없음"
            print(f"{row['window']} | {row['cost']} | {row['strategy']} | 계좌 {row['net_return']:+.2%} | "
                  f"낙폭 {row['max_drawdown']:.2%} | 비중 {row['average_exposure']:.2%} | "
                  f"거래 {row['trades']}건 | 주문당 {order_text}")
    print(f"채택 기준 통과: {passed} · 저장: {args.output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".validation-cache"))
    parser.add_argument("--output", type=Path, default=Path("reports/holding-validation"))
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"보유기간 검증 실패 · 판단 불가: {error}\n")


if __name__ == "__main__":
    main()
