"""Purged walk-forward comparison of the KOSPI multi-factor order models."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from html import escape
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import rankdata

from ablation import COSTS, paired_month_range
from multifactor_features import (EXECUTION, FEATURES, POLICIES, execution_row, factor_rows, levels, market_breadth)
from multifactor_model import RISK_PENALTY, Model, fit_predictor, forecast
from quant_valid import (HOLD_HORIZONS, MAX_HOLD_SESSIONS, RECOMMENDATION_COUNT,
                         rank_by_recent_strength, rank_by_trend_efficiency)
from validate import version
from validation_data import collect, read_dataset
from validation_engine import INITIAL_CASH, WARMUP, Position, Setup, Window, exit_decision, ranked_days, run_window

HORIZON = MAX_HOLD_SESSIONS
EMBARGO = 10
FOLD = 100
MIN_FOLD = 63
BASE = "recent-strength"
BENCH = "코스닥 동일 전략"
LEARNERS = ("ridge", "lightgbm", "ridge-no-reversion", "lightgbm-adaptive")
SENSITIVITY = ("lightgbm-risk-0", "lightgbm-risk-0.2")
UNCERTAIN = "미해결"


@dataclass
class Day:
    baseline: list
    kosdaq: list
    x: np.ndarray
    menus: list
    regime: str
    prediction_targets: np.ndarray
    order_targets: list


def sort_plans(plans, positive=False):
    return sorted((plan for plan in plans if not positive or plan.score > 0),
                  key=lambda plan: (-plan.score, plan.stock.code))[:RECOMMENDATION_COUNT]


def signal_bars(dataset, dates, plans):
    return {plan.stock.code: [dataset.quotes[day][plan.stock.code] for day in dates] for plan in plans}


def order_label(plan, future, start, setup):
    first = future[0]
    if first is None or not first.volume:
        return 0., "거래 불가"
    if first.open > plan.entry:
        return 0., "갭 상승"
    if first.high < plan.entry:
        return 0., "미도달"
    paid = plan.entry * (1 + setup.costs.buy_rate)
    position = Position(plan, start, 1, paid, plan.entry, plan.stop, plan.entry)
    for offset, bar in enumerate(future):
        if bar is not None and bar.volume:
            price, reason, _ = exit_decision(position, bar, start + offset, False, setup)
            if price is not None:
                return price * (1 - setup.costs.sell_rate) / paid - 1, reason
    return np.nan, UNCERTAIN


def labels(dataset, dates, index, menus, setup):
    targets, order_targets = [], []
    future_days = dates[index + 1:index + 1 + setup.hold]
    for menu in menus:
        code = menu[0].stock.code
        future = [dataset.quotes[day].get(code) for day in future_days]
        if len(future) != setup.hold or any(code in dataset.blocked.get(day, ()) for day in future_days):
            targets.append((np.nan, np.nan))
            order_targets.append([(np.nan, UNCERTAIN)] * len(POLICIES))
            continue
        if all(bar is not None and bar.volume for bar in future):
            targets.append((future[-1].close / future[0].open - 1,
                            max(0., 1 - min(bar.low for bar in future) / future[0].open)))
        else:
            targets.append((np.nan, np.nan))
        order_targets.append([order_label(plan, future, index + 1, setup) for plan in menu])
    return np.asarray(targets).reshape(-1, 2), order_targets


def daily_signals(dataset, dates, horizon=HORIZON):
    setup = Setup("학습 라벨", hold=horizon, costs=COSTS["스트레스"])
    for index, all_plans in enumerate(ranked_days(dataset, dates)):
        lookback = dates[index - 60:index + 1]
        bars = signal_bars(dataset, lookback, all_plans)
        markets = {}
        for market in ("KOSPI", "KOSDAQ"):
            plans = [plan for plan in all_plans if plan.stock.market == market]
            scored = rank_by_trend_efficiency(plans, {p.stock: bars[p.stock.code] for p in plans})
            markets[market] = rank_by_recent_strength(scored)
        plans = markets["KOSPI"]
        reference = dataset.indices["KOSPI"]
        if plans and all(day in reference for day in lookback):
            current = {code: bar for code, bar in dataset.quotes[dates[index]].items()
                       if dataset.stocks[code].market == "KOSPI"}
            breadth = market_breadth(current, dataset.quotes[dates[index - 20]])
            x, regime = factor_rows(plans, bars, [reference[day] for day in lookback], breadth)
            menus = [levels(plan, bars[plan.stock.code]) for plan in plans]
            target, order_targets = labels(dataset, dates, index, menus, setup)
        else:
            # Comparison uses the same signals whenever KOSPI features are available.
            plans, x, menus, regime = [], np.empty((0, len(FEATURES))), [], ""
            target, order_targets = np.empty((0, 2)), []
        yield Day(plans, markets["KOSDAQ"], np.asarray(x).reshape(-1, len(FEATURES)), menus,
                  regime, target, order_targets)


def training_indices(first_signal, horizon=HORIZON):
    """Disjoint holding-period labels, with the last outcome before the embargo."""
    return range(WARMUP - 1, first_signal - EMBARGO - horizon, horizon)


def train(days, dates, first_signal, kind, omit=False, adaptive=False, predictions=None, horizon=HORIZON):
    indices = training_indices(first_signal, horizon)
    training = [days[i] for i in indices]
    through = dates[indices[-1] + horizon]
    x = np.concatenate([d.x for d in training])
    y = np.concatenate([d.prediction_targets for d in training])
    if predictions is None:
        future = fit_predictor(kind, x, y[:, 0], FEATURES, omit, clip_labels=True)
        adverse = fit_predictor(kind, x, y[:, 1], FEATURES, omit, clip_labels=True)
    else:
        future, adverse = predictions
    width = len(POLICIES) if adaptive else 1
    orders, outcomes = [], []
    counts = defaultdict(Counter)
    for day in training:
        for features, menu, target in zip(day.x, day.menus, day.order_targets):
            for plan, policy, (value, event) in zip(menu[:width], POLICIES, target):
                orders.append(execution_row(features, plan, policy))
                outcomes.append(value)
                counts[f"{policy}/{day.regime}"][event] += 1
    probabilities = {}
    for key, count in counts.items():
        total = sum(count.values())
        if total >= 50:
            fill = count["익절"] + count["손절"] + count["갭 손절"] + count["보유기간 만료"]
            # With unknown filled status in unresolved paths, show lower-bound rates over all orders.
            probabilities[key] = [fill / total, count["익절"] / total,
                                  (count["손절"] + count["갭 손절"]) / total,
                                  count["보유기간 만료"] / total, total]
    order = fit_predictor(kind, np.asarray(orders), np.asarray(outcomes), (*FEATURES, *EXECUTION), omit)
    model = Model(through, future, adverse, order, adaptive, probabilities, horizon)
    return model, {"sample_dates": len(indices), "first_signal": dates[indices[0]],
                   "last_label": through, "raw_signal_count": len(x),
                   "order_labels": len(outcomes), "valid_order_labels": int(np.isfinite(outcomes).sum()),
                   "factors": {key: [names[i] for i in getattr(model, key).transform.indices]
                               for key, names in (("future", FEATURES), ("adverse", FEATURES),
                                                  ("order", (*FEATURES, *EXECUTION)))}}


def predictions_at(days, models, start, stop):
    by_model = {name: {} for name in (BASE, BENCH, *models)}
    sensitivity = SENSITIVITY if "lightgbm" in models else ()
    by_model.update((name, {}) for name in sensitivity)
    for index in range(start, stop):
        day = days[index]
        by_model[BASE][index] = day.baseline
        by_model[BENCH][index] = day.kosdaq
        for name, model in models.items():
            by_model[name][index] = forecast(day.x, day.menus, day.regime, model)
        for name, penalty in zip(sensitivity, (0., 2 * RISK_PENALTY)):
            by_model[name][index] = [replace(p, score=p.forecast_net - penalty * p.forecast_downside)
                                     for p in by_model["lightgbm"][index]]
    return by_model


def rank_statistics(days, predictions, *, baseline=False, horizon=HORIZON):
    ics, prediction_ics, top, bottom, errors, risk_errors = [], [], [], [], [], []
    observations = 0
    for index in list(predictions)[::horizon]:
        day = days[index]
        plans = predictions[index]
        realized, risk = day.prediction_targets.T
        valid = np.isfinite(realized)
        if np.count_nonzero(valid) < 5:
            continue
        actual = realized[valid]
        scores = np.asarray([p.score for p in plans])[valid]
        observations += len(actual)
        ranked_actual = rankdata(actual)
        if np.ptp(scores) and np.ptp(actual):
            ics.append(float(np.corrcoef(rankdata(scores), ranked_actual)[0, 1]))
        order = sorted(range(len(actual)), key=lambda i: (-scores[i], i))
        top.append(float(np.mean(actual[order[:RECOMMENDATION_COUNT]])))
        width = max(1, len(actual) // 5)
        bottom.append((float(np.mean(actual[order[:width]])), float(np.mean(actual[order[-width:]]))))
        if not baseline:
            expected = np.asarray([p.forecast_return for p in plans])[valid]
            adverse = np.asarray([p.forecast_downside for p in plans])[valid]
            errors.extend(abs(expected - actual))
            risk_errors.extend(abs(adverse - risk[valid]))
            if np.ptp(expected) and np.ptp(actual):
                prediction_ics.append(float(np.corrcoef(rankdata(expected), ranked_actual)[0, 1]))
    return {"rank_ic": mean(ics) if ics else None,
            "icir": mean(ics) / stdev(ics) if len(ics) > 1 and stdev(ics) else None,
            "return_forecast_ic": mean(prediction_ics) if prediction_ics else None,
            "top10_forward": mean(top) if top else None, "q5_forward": mean(v[0] for v in bottom) if bottom else None,
            "q1_forward": mean(v[1] for v in bottom) if bottom else None,
            "return_mae": mean(errors) if errors else None, "downside_mae": mean(risk_errors) if risk_errors else None,
            "rank_days": len(ics), "rank_rows": observations}


def evaluate(dataset, dates, window, scores, cost, name, horizon=HORIZON):
    ranks = [[] for _ in dates]
    for index, plans in scores.items():
        ranks[index] = sort_plans(plans, positive=name not in (BASE, BENCH))
    return run_window(dataset, dates, ranks, window, Setup(name, hold=horizon, costs=cost))


def summarize(results, days, dates):
    returns, phases = {}, defaultdict(list)
    equity = peak = 1.
    drawdown = 0.
    pnl, exposure = [], []
    signal_indices = {day: i for i, day in enumerate(dates)}
    for result in results:
        previous = INITIAL_CASH
        for row in result.daily:
            value = row["equity"] / previous - 1
            returns[row["day"]] = value
            previous = row["equity"]
            equity *= 1 + value
            peak = max(peak, equity)
            drawdown = max(drawdown, 1 - equity / peak)
            exposure.append(row["exposure"])
        for trade in result.trades:
            pnl.append(trade["net_pnl"])
            index = signal_indices[trade["signal_day"]]
            phases[days[index].regime or "자료 부족"].append(trade["net_return"])
    submitted = sum(result.orders["submitted"] for result in results)
    fills = sum(result.orders["filled"] for result in results)
    positives = sum(value for value in pnl if value > 0)
    negatives = -sum(value for value in pnl if value < 0)
    volatility = stdev(returns.values()) if len(returns) > 1 else 0
    return {"net_return": equity - 1, "max_drawdown": drawdown, "trades": len(pnl),
            "net_expectancy_krw": mean(pnl) if pnl else None,
            "profit_factor": positives / negatives if negatives else None,
            "sharpe": mean(returns.values()) / volatility * sqrt(252) if volatility else None,
            "annual_volatility": volatility * sqrt(252),
            "average_exposure": mean(exposure), "fill_rate": fills / submitted if submitted else None,
            "submitted": submitted, "fills": fills, "unresolved": sum(len(r.unresolved) for r in results),
            "ambiguous": sum(r.orders["ambiguous_bars"] for r in results),
            "regimes": {phase: {"trades": len(values), "net_per_trade": mean(values)}
                        for phase, values in phases.items()}}, returns


def index_risk(values, start, end):
    prices = [value for day, value in sorted(values.items()) if start <= day <= end]
    peak = prices[0]
    drawdowns = []
    for price in prices:
        peak = max(peak, price)
        drawdowns.append(1 - price / peak)
    changes = [right / left - 1 for left, right in zip(prices, prices[1:])]
    return {"return": prices[-1] / prices[0] - 1, "volatility": stdev(changes) * sqrt(252),
            "max_drawdown": max(drawdowns), "sessions": len(prices)}


def folds_for(length):
    first = WARMUP + int((length - WARMUP) * .40)
    while length - first >= MIN_FOLD:
        stop = first + FOLD if length - first >= FOLD + MIN_FOLD else length
        yield Window(f"순차 {first}", first, stop)
        first = stop


def choose(rows, learners=LEARNERS):
    """Promotion preconditions across folds and stress, with a paired month-block interval."""
    lookup = {(r["fold"], r["cost"], r["model"]): r for r in rows}
    folds = sorted({r["fold"] for r in rows if r["fold"] != "전체"})
    passed = {}
    for name in learners:
        support = 0
        adequate = True
        for fold in folds:
            base = lookup[fold, "스트레스", BASE]
            trial = lookup[fold, "스트레스", name]
            adequate &= trial["trades"] >= 20 and not trial["unresolved"]
            support += trial["net_return"] > base["net_return"]
        all_base = lookup["전체", "스트레스", BASE]
        all_trial = lookup["전체", "스트레스", name]
        standard = lookup["전체", "기본", name]
        standard_base = lookup["전체", "기본", BASE]
        passed[name] = bool(len(folds) >= 3 and adequate and support >= len(folds) - 1
                            and all_trial["rank_ic"] is not None and all_base["rank_ic"] is not None
                            and all_trial["rank_ic"] > max(0, all_base["rank_ic"])
                            and all_trial["net_return"] > max(0, all_base["net_return"])
                            and standard["net_return"] > standard_base["net_return"]
                            and all_trial["max_drawdown"] <= all_base["max_drawdown"]
                            and all_trial["paired_daily_low"] is not None and all_trial["paired_daily_low"] > 0)
    return passed


def model_bundle(days, dates, first_signal, horizon=HORIZON, learners=LEARNERS):
    models, provenance = {}, {}
    for name, kind, omit, adapt in ((LEARNERS[0], "ridge", False, False),
                                    (LEARNERS[1], "lgbm", False, False),
                                    (LEARNERS[2], "ridge", True, False),
                                    (LEARNERS[3], "lgbm", False, True)):
        if name not in learners:
            continue
        reuse = (models["lightgbm"].future, models["lightgbm"].adverse) if adapt else None
        models[name], provenance[name] = train(days, dates, first_signal, kind, omit, adapt, reuse, horizon)
    return models, provenance


def record(rows, risk, audit, checks, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({**row, "regimes": json.dumps(row["regimes"], ensure_ascii=False)} for row in rows)
    (output / "run.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def fmt(value, spec=".2%"):
        return format(value, spec) if value is not None else "—"

    summary = []
    for row in rows:
        if row["fold"] != "전체":
            continue
        costs = {"기본": "평소 비용", "스트레스": "더 높은 비용"}
        summary.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in (
            row["model"], costs[row["cost"]], fmt(row["net_return"]), fmt(row["max_drawdown"]),
            str(row["trades"]),
        )) + "</tr>")
    market = " / ".join(f"{key} 변동성 {fmt(item['volatility'])}, 최대낙폭 {fmt(item['max_drawdown'])}"
                        for key, item in risk.items())
    checks_text = ", ".join(f"{key} {'통과' if value else '미통과'}" for key, value in checks.items())
    (output / "report.html").write_text(f"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>코스피 멀티팩터 순차 검증</title>
<style>
body {{ margin: auto; padding: 1rem; max-width: 54rem; font: 1rem/1.55 system-ui; color: #162b40; }}
table {{ border-collapse: collapse; width: 100%; font-size: .88rem; }}
th,td {{ padding: .35rem; border-bottom: 1px solid #dce5ee; text-align: right; }}
th:first-child,td:first-child {{ text-align:left; overflow-wrap:anywhere; }}
section {{ overflow-x:auto; }}
</style>
<h1>코스피 멀티팩터 순차 검증</h1>
<p>입력 {audit['data_start']} ~ {audit['data_end']} · {audit['fold_count']}개 평가 구간 · 최대 {audit['horizon']}거래일</p>
<p>{escape(market)}</p>
<section><table><thead><tr><th>전략</th><th>거래비용</th><th>비용 차감 수익률</th><th>최대 손실폭</th>
<th>완료 거래</th></tr></thead><tbody>{''.join(summary)}</tbody></table></section>
<p>평소 비용은 기본 수수료와 세금을, 더 높은 비용은 추가 수수료와 체결 가격 차이까지 반영합니다.</p>
<p>기본값 채택 기준 {escape(checks_text)}. 시간순 구간별로 계좌를 초기화하고 일별 수익률을 연결했습니다.</p>
<p>추천 대상은 코스피입니다. 코스닥은 같은 기준 전략의 시장 비교에 사용했습니다.</p>
<p>예측 지표는 {audit['horizon']}거래일 간격으로 계산했습니다. 과거 상장·상장폐지 이력, 업종 및 상장주식수, 호가 시계열은
사용하지 않았습니다. 같은 일봉에서 손절과 익절의 순서가 불명확하면 손절을 우선합니다.</p>
<p>워크포워드, 국면별 거래당 수익, 거래비용 민감도, 분위별 수익과 데이터 지문은 CSV와 JSON에서 확인할 수 있습니다.</p>
</html>""", encoding="utf-8")


def run(args):
    folder = args.cache / f"naver-v1-{args.start}-{args.end}"
    if not args.offline:
        folder = collect(args.cache, args.start, args.end, args.workers)
    dataset = read_dataset(folder, args.start, args.end)
    dates = sorted(dataset.quotes)
    if (any(len(series) != len(dates) for series in dataset.indices.values())
            or len(dataset.quality["failed_symbols"]) > .05 * dataset.quality["listed"]):
        raise ValueError("시장 또는 종목 데이터 누락이 커서 비교할 수 없습니다.")
    folds = list(folds_for(len(dates)))
    if len(folds) < 3:
        raise ValueError("독립적인 시간순 평가 구간이 세 개 미만입니다.")
    print(f"입력 {dates[0]}~{dates[-1]} · {len(dates)}거래일 · {len(dataset.stocks):,}종목", flush=True)
    horizon = args.hold_days
    learners = ("ridge",) if args.ridge_only else LEARNERS
    days = list(daily_signals(dataset, dates, horizon))
    rows, fold_audit = [], []
    combined = defaultdict(list)
    aggregate_scores = defaultdict(dict)
    for fund in folds:
        name = str(dates[fund.start])
        start_signal, stop_signal = fund.start - 1, fund.stop - horizon
        models, fit_info = model_bundle(days, dates, start_signal, horizon, learners)
        scores = predictions_at(days, models, start_signal, stop_signal)
        fold_audit.append({"start": dates[fund.start], "end": dates[fund.stop - 1],
                           "first_test_signal": dates[start_signal], "fit": fit_info})
        print(f"순차 평가 {dates[fund.start]} ~ {dates[fund.stop - 1]}", flush=True)
        for label, cost in COSTS.items():
            reference = None
            for strategy, values in scores.items():
                result = evaluate(dataset, dates, fund, values, cost, strategy, horizon)
                combined[label, strategy].append(result)
                metrics, daily = summarize([result], days, dates)
                if reference is None:
                    reference = daily
                _, low, high, _ = paired_month_range(reference, daily)
                ranking = {} if strategy == BENCH else rank_statistics(days, values, baseline=strategy == BASE, horizon=horizon)
                rows.append({"fold": name, "start": dates[fund.start], "end": dates[fund.stop - 1],
                             "cost": label, "model": strategy, **metrics, **ranking,
                             "paired_daily_low": low, "paired_daily_high": high})
        for strategy, values in scores.items():
            aggregate_scores[strategy].update(values)
    for label in COSTS:
        reference = None
        for strategy, values in aggregate_scores.items():
            metrics, daily = summarize(combined[label, strategy], days, dates)
            if reference is None:
                reference = daily
            _, low, high, _ = paired_month_range(reference, daily)
            ranking = {} if strategy == BENCH else rank_statistics(days, values, baseline=strategy == BASE, horizon=horizon)
            rows.append({"fold": "전체", "start": dates[folds[0].start], "end": dates[folds[-1].stop - 1],
                         "cost": label, "model": strategy, **metrics, **ranking,
                         "paired_daily_low": low, "paired_daily_high": high})
            print(f"{label} | {strategy} | 순수익 {metrics['net_return']:+.2%} | "
                  f"낙폭 {metrics['max_drawdown']:.2%} | 거래 {metrics['trades']} | "
                  f"Rank IC {ranking.get('rank_ic')}")
    checks = choose(rows, learners)
    risk = {market: index_risk(series, dates[0], dates[-1]) for market, series in dataset.indices.items()}
    audit = {"code": version(), "source_sha256": hashlib.sha256(
        b"".join(Path(__file__).with_name(name).read_bytes()
                 for name in ("multifactor_features.py", "multifactor_model.py", "multifactor_validation.py"))
    ).hexdigest(), "quality": dataset.quality, "data_start": dates[0], "data_end": dates[-1], "fold_count": len(folds),
             "folds": fold_audit, "embargo": EMBARGO, "horizon": horizon, "market_risk": risk,
             "portfolio_slots": 5, "costs": {key: vars(value) for key, value in COSTS.items()}, "passes": checks}
    record(rows, risk, audit, checks, args.output)
    if args.export_model:
        models, _ = model_bundle(days, dates, len(dates), horizon, learners)
        for name in ("ridge", "lightgbm", "lightgbm-adaptive"):
            if name in models:
                models[name].export(args.output / f"{name}.json")
    print(f"채택 기준 {checks} · 보고서 {args.output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".validation-cache"))
    parser.add_argument("--output", type=Path, default=Path("reports/multifactor-validation"))
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--hold-days", type=int, choices=HOLD_HORIZONS, default=HORIZON)
    parser.add_argument("--ridge-only", action="store_true", help="기준 전략과 Ridge만 비교")
    parser.add_argument("--export-model", action="store_true", help="비교와 별도로 최신 모델 JSON 생성")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"멀티팩터 검증 실패: {error}\n")


if __name__ == "__main__":
    main()
