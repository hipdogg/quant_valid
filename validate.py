"""Reproducible exit, sizing and cost validation for the baseline momentum strategy."""
import argparse
import hashlib
import math
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from market_filter import MARKET_SMA
from validation_data import DISCONTINUITY, collect, read_dataset
from validation_engine import CAP, INITIAL_CASH, SLOTS, Costs, Setup, WARMUP, Window, metrics, ranked_days, run_window

FOLD_DAYS = 63
MIN_PRIOR_DAYS = 126
MIN_TRADES = 30


def version():
    digest = hashlib.sha256()
    directory = Path(__file__).resolve().parent
    for name in ("quant_valid.py", "validation_data.py", "validation_engine.py", "validation_report.py",
                 "validate.py", "market_filter.py"):
        digest.update((directory / name).read_bytes())
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=directory, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "Git unavailable"
    return {"git_head": revision, "source_sha256": digest.hexdigest(), "python": sys.version.split()[0]}


def run(args):
    from validation_report import write_results

    folder = args.cache / f"naver-v1-{args.start}-{args.end}"
    if not args.offline:
        folder = collect(args.cache, args.start, args.end, args.workers)
    dataset = read_dataset(folder, args.start, args.end)
    sessions = sorted(dataset.quotes)
    print(f"데이터 {sessions[0]}~{sessions[-1]} · {len(sessions)}거래일 · "
          f"{len(dataset.stocks):,}종목", file=sys.stderr, flush=True)
    ranks = list(ranked_days(dataset, sessions))
    print("기준 신호 계산 완료", file=sys.stderr, flush=True)
    test_days = len(sessions) - WARMUP
    development_days = min(max(int(test_days * 0.6), 1), test_days - 1)
    split = WARMUP + development_days
    windows = [Window("미사용 평가", split, len(sessions))]
    if development_days:
        windows.insert(0, Window("개발", WARMUP, split))

    costs = Costs(args.buy_fee, args.sell_fee, args.tax, args.slippage)
    stress = replace(costs, buy_fee=costs.buy_fee + 0.0005,
                     sell_fee=costs.sell_fee + 0.0005, slip=costs.slip + 0.001)
    a = Setup("A 기준", costs=costs)
    exits = [a, replace(a, name="B 10일", hold=10),
             replace(a, name="C ATR 추적", trailing=args.trailing_atr)]
    risk = replace(a, name="A 위험비중", risk=args.risk)
    market = replace(a, name="A 시장 필터", market_filter=True)
    comparisons = [*exits, risk, market]
    all_setups = [
        *comparisons,
        *(replace(setup, name=setup.name + " 비용↑", costs=stress) for setup in comparisons),
        *(replace(setup, name=setup.name + " 순서 민감도", favorable_order=True) for setup in exits),
    ]
    results = [run_window(dataset, sessions, ranks, window, setup)
               for window in windows for setup in all_setups]

    folds = []
    if development_days >= MIN_PRIOR_DAYS and len(sessions) - split >= 2 * FOLD_DAYS:
        starts = list(range(split, len(sessions) - FOLD_DAYS + 1, FOLD_DAYS))
        for number, start in enumerate(starts, 1):
            stop = starts[number] if number < len(starts) else len(sessions)
            prior = Window(f"순차 {number} 선택 구간", WARMUP, start)
            candidates = []
            for setup in exits:
                result = run_window(dataset, sessions, ranks, prior, setup)
                stats = metrics(result)
                if stats["trades"] >= MIN_TRADES and not stats["unresolved"]:
                    candidates.append((stats["net_return"], setup))
            selected = max(candidates, key=lambda candidate: candidate[0])[1] if candidates else a
            fold = Window(f"순차 {number} 평가", start, stop)
            folds.append({
                "window": fold.name, "prior_start": sessions[WARMUP], "prior_end": sessions[start - 1],
                "selected": selected.name, "selection_available": bool(candidates),
            })
            results.extend(run_window(dataset, sessions, ranks, fold, setup)
                           for setup in (selected, replace(a, name="A 비교 기준")))

    settings = {
        "start": args.start, "end": args.end, "initial_cash": INITIAL_CASH,
        "max_positions": SLOTS, "position_cap": CAP, "warmup_sessions": WARMUP,
        "development_fraction": 0.6, "min_evaluation_sessions": MIN_PRIOR_DAYS,
        "min_completed_trades": MIN_TRADES, "fold_sessions": FOLD_DAYS,
        "price_discontinuity_threshold": DISCONTINUITY,
        "market_filter_sessions": MARKET_SMA,
        "generated_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "configurations": [asdict(setup) for setup in all_setups],
    }
    output = write_results(args.output, dataset, sessions, ranks, results, folds, settings, version())
    print(f"검증 보고서 저장: {output.resolve()}")
    for result in results:
        if result.window.name == "미사용 평가" and result.setup in comparisons:
            stats = metrics(result)
            print(f"{result.setup.name} | 순수익률 {stats['net_return']:+.2%} | "
                  f"최대낙폭 {stats['max_drawdown']:.2%} | 완료 {stats['trades']}건")
    print("수익성 판정: 판단 불가 (과거 종목 구성 및 기업행동 조정 미검증)")


def main():
    today = datetime.now(ZoneInfo("Asia/Seoul")).date()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=today - timedelta(days=1096))
    parser.add_argument("--end", type=date.fromisoformat, default=today - timedelta(days=1))
    parser.add_argument("--cache", type=Path, default=Path(".validation-cache"))
    parser.add_argument("--output", type=Path, default=Path("reports/validation"))
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    parser.add_argument("--offline", action="store_true", help="기존 시세 캐시만 사용")
    parser.add_argument("--buy-fee", type=float, default=0.0005)
    parser.add_argument("--sell-fee", type=float, default=0.0005)
    parser.add_argument("--tax", type=float, default=0.002)
    parser.add_argument("--slippage", type=float, default=0)
    parser.add_argument("--risk", type=float, default=0.005)
    parser.add_argument("--trailing-atr", type=float, default=1.5)
    args = parser.parse_args()
    rates = (args.buy_fee, args.sell_fee, args.tax, args.slippage)
    if not (all(math.isfinite(value) and 0 <= value <= 0.1 for value in rates)
            and 0 < args.risk <= 0.2 and 0 < args.trailing_atr <= 20):
        parser.error("비용은 각각 0~10%, 위험 비율은 0 초과 20% 이하, 추적 ATR 배수는 0 초과 20 이하입니다.")
    if not args.start <= args.end < today:
        parser.error("기간을 확인하세요. 종료일은 한국시간 기준 어제까지입니다.")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"검증 실패 · 수익성 판단 불가: {error}\n")


if __name__ == "__main__":
    main()
