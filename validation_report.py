"""CSV audit trail and a self-contained Korean report."""
import csv
import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median, quantiles
from tempfile import mkdtemp

from validation_engine import INITIAL_CASH, metrics

TRADE_COLUMNS = ("code", "name", "score", "signal_day", "entry_day", "exit_day", "entry", "exit",
                 "shares", "initial_stop", "exit_stop", "target", "trailing_atr", "buy_fee", "sell_fee",
                 "sell_tax", "slippage", "net_pnl", "net_return", "reason", "ambiguous", "sessions")
DAILY_COLUMNS = ("day", "cash", "equity", "investment", "exposure", "drawdown", "open_positions",
                 "stale_positions")
PENDING_COLUMNS = ("code", "name", "entry_day", "entry", "shares", "last_price", "marked_value",
                   "at_cost", "ambiguous", "reason")
DATA_LABELS = {
    "listed": "조회 시점 목록 종목 수",
    "usable": "유효 일봉 보유 종목 수",
    "duplicate_listings": "시장 간 중복 목록 제외",
    "zero_volume_valid": "유효 OHLC가 있는 거래량 0 일봉",
    "zero_no_ohlc": "거래량 0·OHLC 불충분",
    "missing_after_first": "첫 관측 이후 원본 일봉이 없는 종목·거래일",
    "invalid_rows": "잘못된 날짜·OHLCV",
    "duplicate_rows": "중복 일봉",
    "conflicting_rows": "중복 중 가격 불일치로 제외한 관측",
    "outside_calendar": "지수 거래일에서 확인되지 않은 범위 내 일봉",
    "suspect_discontinuities": "35% 초과 가격 단절로 격리한 종목·거래일",
}


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rows_for(results, attribute):
    for result in results:
        for record in getattr(result, attribute):
            yield {"window": result.window.name, "strategy": result.setup.name, **record}


def monthly_rows(result):
    previous = INITIAL_CASH
    endpoints = {}
    for day in result.daily:
        endpoints[day["day"].strftime("%Y-%m")] = day["equity"]
    for month, equity in endpoints.items():
        yield {"month": month, "net_return": equity / previous - 1, "end_equity": equity}
        previous = equity


def contributions(result):
    net, count = Counter(), Counter()
    for trade in result.trades:
        net[trade["code"]] += trade["net_pnl"]
        count[trade["code"]] += 1
    total = sum(abs(value) for value in net.values())
    for code in sorted(net, key=lambda item: (-abs(net[item]), item)):
        yield {"code": code, "net_pnl": net[code], "trades": count[code],
               "share_of_abs_symbol_pnl": abs(net[code]) / total if total else 0}


def benchmark(series, sessions, window):
    dates = sessions[window.start-1:window.stop]
    if any(day not in series for day in dates):
        return None
    start = peak = series[dates[0]]
    drawdown = 0
    for day in dates:
        price = series[day]
        peak = max(peak, price)
        drawdown = max(drawdown, 1 - price / peak)
    return series[dates[-1]] / start - 1, drawdown


def percent(value, sign=False):
    return "—" if value is None else format(value, "+.2%" if sign else ".2%")


def won(value):
    return "—" if value is None else f"{value:,.0f}원"


def table(headings, rows):
    header = "".join(f'<th scope="col">{escape(str(label))}</th>' for label in headings)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def write_results(output, dataset, sessions, ranks, results, folds, settings, version):
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=f"{sessions[-1]}-", dir=output))
    key = ("window", "strategy")
    for filename, columns, attribute in (
        ("trades.csv", TRADE_COLUMNS, "trades"),
        ("daily.csv", DAILY_COLUMNS, "daily"),
        ("unresolved.csv", PENDING_COLUMNS, "unresolved"),
    ):
        write_csv(folder / filename, (*key, *columns), rows_for(results, attribute))

    scores = {}
    for index, plans in enumerate(ranks):
        values = [plan.score for plan in plans]
        deciles = quantiles(values, n=10, method="inclusive") if len(values) > 1 else None
        scores[index] = {
            "candidates": len(values), "score_median": median(values) if values else None,
            "score_p10": deciles[0] if deciles else None, "score_p90": deciles[-1] if deciles else None,
            "score_max": values[0] if values else None,
        }
    write_csv(folder / "signals.csv", ("day", "candidates", "score_median", "score_p10", "score_p90", "score_max"),
              ({"day": sessions[index], **item} for index, item in scores.items()))
    summary = []
    for result in results:
        summary.append({
            "window": result.window.name, "strategy": result.setup.name,
            "start": sessions[result.window.start], "end": sessions[result.window.stop-1],
            **metrics(result),
        })
    write_csv(folder / "summary.csv", tuple(summary[0]), summary)
    for filename, headers, record_fn in (
        ("months.csv", ("month", "net_return", "end_equity"), monthly_rows),
        ("contributions.csv", ("code", "net_pnl", "trades", "share_of_abs_symbol_pnl"), contributions),
        ("orders.csv", ("reason", "count"),
         lambda result: ({"reason": label, "count": count} for label, count in result.orders.items())),
    ):
        write_csv(folder / filename, (*key, *headers), (
            {"window": result.window.name, "strategy": result.setup.name, **row}
            for result in results for row in record_fn(result)
        ))
    metadata = {"settings": settings, "version": version, "quality": dataset.quality, "folds": folds}
    (folder / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
                                     encoding="utf-8")
    page = report_page(dataset, sessions, scores, results, summary, folds, settings, version)
    path = folder / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


def report_page(dataset, sessions, scores, results, summary, folds, settings, version):
    windows = {result.window.name: result.window for result in results}
    test = windows["미사용 평가"]
    development = windows.get("개발")
    oos = [row for row in summary if row["window"] == test.name]
    baseline = oos[0]
    scenarios = ("비용↑", "순서 민감도")
    principal = [row for row in oos if not row["strategy"].endswith(scenarios)]
    def comparison(rows):
        return table(("전략", "순수익률", "최대낙폭", "완료"),
                     ((row["strategy"], percent(row["net_return"], True),
                       percent(row["max_drawdown"]), row["trades"]) for row in rows))

    test_count = test.stop - test.start
    short = test_count < settings["min_evaluation_sessions"]
    sample = "표본 부족" if short else f"{test_count}거래일"
    quality = dataset.quality
    data_rows = [(label, f"{quality.get(key, 0):,}") for key, label in DATA_LABELS.items()]
    data_rows.extend((
        ("수집 실패 종목", len(quality["failed_symbols"])),
        ("유효 행 없음", len(quality["excluded_symbols"])),
        ("KOSPI/KOSDAQ 지수 거래일", " / ".join(str(v) for v in quality["index_day_counts"].values())),
    ))

    benchmarks = []
    for market, series in dataset.indices.items():
        for window in (development, test):
            if window:
                values = benchmark(series, sessions, window)
                benchmarks.append((window.name, market, percent(values[0], True) if values else "자료 부족",
                                   percent(values[1]) if values else "—"))
    fold_rows = []
    for fold in folds:
        rows = [row for row in summary if row["window"] == fold["window"]]
        fold_rows.append((f'{rows[0]["start"]} ~ {rows[0]["end"]}',
                          fold["selected"] if fold["selection_available"] else "A 기본값 · 선택 표본 부족",
                          percent(rows[0]["net_return"], True), percent(rows[1]["net_return"], True)))

    diagnostics = []
    for result in results:
        if result.window.name != test.name or result.setup.name not in {row["strategy"] for row in principal}:
            continue
        attribution = list(contributions(result))
        concentration = sum(item["share_of_abs_symbol_pnl"] for item in attribution[:5])
        score_values = [trade["score"] for trade in result.trades]
        diagnostics.append((result.setup.name, len(attribution),
                            percent(concentration) if attribution else "—",
                            f"{median(score_values):.2f}" if score_values else "—"))
    median_scores = [scores[index]["score_median"] for index in range(test.start-1, test.stop-1)
                     if scores[index]["score_median"] is not None]
    median_text = f"{median(median_scores):.2f}" if median_scores else "—"

    differences = []
    for row in principal[1:]:
        delta = 100 * (row["net_return"] - baseline["net_return"])
        qualified = not short and row["trades"] >= settings["min_completed_trades"] and not (
            row["unresolved"] or baseline["unresolved"] or baseline["trades"] < settings["min_completed_trades"]
        )
        if not qualified:
            label = "판정 보류"
        elif delta <= 0:
            label = "개선 없음"
        elif row["net_return"] < 0:
            label = "손실 감소"
        else:
            label = "수익률 개선"
        differences.append((row["strategy"], f"{delta:+.2f}%p", percent(row["average_exposure"]), label))

    dev_line = (f'{sessions[development.start]} ~ {sessions[development.stop-1]} · '
                f'{development.stop - development.start}거래일') if development else "표본 부족"
    snapshots = (
        ("코드 버전", version["git_head"]),
        ("실행 코드 SHA-256", version["source_sha256"]),
        ("입력 캐시 SHA-256", quality["input_sha256"]),
        ("Python", version["python"]),
        ("생성시각", settings["generated_at"]),
    )
    setup_rows = (
        (cfg["name"], cfg["hold"], cfg["trailing"] or "고정 익절", percent(cfg["risk"]) if cfg["risk"] else "동일 금액",
         "사용" if cfg["market_filter"] else "기본",
         " / ".join(percent(cfg["costs"][key]) for key in ("buy_fee", "sell_fee", "tax", "slip")))
        for cfg in settings["configurations"]
    )
    detail_rows = (
        (row["window"], row["strategy"], percent(row["win_rate"]), won(row["average_gain"]),
         won(row["average_loss"]), won(row["expectancy"]),
         f'{row["profit_factor"]:.2f}' if row["profit_factor"] is not None else "—",
         f'{row["average_hold"]:.1f}' if row["average_hold"] is not None else "—",
         percent(row["average_exposure"]), row["ambiguous_trades"], row["unresolved"],
         "표본 부족" if row["trades"] < settings["min_completed_trades"] else "")
        for row in summary
    )

    return f"""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>퀀트 전략 수익성 검증</title>
<style>
body{{font:1rem/1.55 -apple-system,BlinkMacSystemFont,sans-serif;color:#18283e;background:#f1f5f9;margin:0}}
main{{max-width:54rem;margin:auto;padding:1rem}}h1{{font-size:1.7rem}}h2{{font-size:1.23rem}}
section,details{{background:white;border:1px solid #dbe4ef;border-radius:.7rem;padding:.8rem;margin:1rem 0}}
summary{{cursor:pointer;font-weight:700}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;margin:.45rem 0}}
td,th{{text-align:left;padding:.43rem .34rem;border-bottom:1px solid #e3e9ef;font-size:.88rem}}
th{{color:#43556d}}td:not(:first-child){{white-space:nowrap}}code{{overflow-wrap:anywhere}}a{{color:#14577a}}
</style>
<main>
<h1>퀀트 전략 수익성 검증</h1>
<p><strong>수익성 판단 불가</strong> · 당시 종목 구성과 기업행동 조정의 완전성을 검증할 수 없습니다.</p>
<p>원본 기간 {sessions[0]} ~ {sessions[-1]} · {len(sessions)}거래일 · {len(dataset.stocks):,}종목</p>
<p>지표 준비 {sessions[0]} ~ {sessions[settings["warmup_sessions"]-1]} · 개발 {dev_line}<br>
미사용 평가 {sessions[test.start]} ~ {sessions[test.stop-1]} · {sample}</p>
<section><h2>미사용 평가 결과</h2>{comparison(principal)}
<p>A~C는 기존 진입·비중을 공유합니다. B는 최대 10일 보유, C는 5일과 초기 손절을 유지하며 고정 익절만 ATR 추적 손절로 바꿉니다.
사용한 추적 배수는 {settings["configurations"][2]["trailing"]} ATR입니다.
기본값 1.5 ATR은 기존 초기 손절과 같은 규모로 비교하기 위한 사전 가정입니다.
A 위험비중은 청산을 유지하고 주문당 예정 손실을 계좌의 {percent(settings["configurations"][3]["risk"])} 이내로 제한합니다.</p>
<p>A 시장 필터는 종목이 속한 시장 지수가 신호일 종가 기준 {settings["market_filter_sessions"]}거래일 평균 위에 있을 때만 신규 주문을 허용합니다.
지수 자료가 부족하면 해당 시장 신규 주문을 보류합니다. 청산과 비중은 A와 같습니다. 이전에 확인한 표본에서 비교한 탐색 결과입니다.</p>
{table(("변경", "A 대비 수익률 차이", "평균 투자 비중", "결과"), differences)}
<p>A의 일평균 투자 비중 {percent(baseline["average_exposure"])}. 투자 비중은 종가 평가액 기준입니다.</p></section>
<details><summary>개발 구간과 비용·체결 순서 민감도</summary>
{comparison([row for row in summary if row["window"] == "개발" and "순서 민감도" not in row["strategy"]]) if development else "<p>개발 표본이 부족합니다.</p>"}
<h2>미사용 구간 민감도</h2>{comparison([row for row in oos if row["strategy"].endswith(scenarios)])}
<p>비용↑는 매수·매도 수수료 각각 +0.05%p, 슬리피지 양방향 각각 +0.10%p입니다. 기준값은 매수 0.05%, 매도 합계 0.25%입니다.
순서 민감도는 불명확한 손절은 진입 전에 발생했고, 손절과 익절이 모두 가능하면 익절이 먼저였다고 가정한 별도 실행입니다.</p></details>
<details><summary>지수 비교와 순차 검증</summary>
{table(("구간", "지수", "가격 등락률", "최대낙폭"), benchmarks)}
<p>지수는 직전 거래일 종가를 출발점으로 계산한 배당 제외 가격 지수입니다. 전략은 현금 보유와 비용을 포함합니다.</p>
{table(("다음 평가 기간", "과거로 선택", "선택 전략", "A 기준"), fold_rows) if folds else "<p>순차 검증은 개발 126거래일과 미사용 평가 126거래일을 확보하지 못해 생략했습니다.</p>"}
<p>순차 검증은 각 구간 전에 종료된 데이터에서 30건 이상 청산하고 미해결 잔고가 없는 A~C 중 순수익률 1위를 선택합니다.
후속 구간마다 현금을 다시 초기화합니다. 첫 평가 이후의 과거 결과는 다음 선택에만 사용합니다.
2026년 11월 일부는 이전 120일 실험과 겹칩니다. 미사용 평가는 이번 설정 선택에서 분리한 구간입니다.</p></details>
<details><summary>거래 품질과 종목 집중</summary>
{table(("구간", "전략", "승률", "평균 이익", "평균 손실", "기대손익", "PF", "평균 보유일",
        "평균 투자 비중", "순서 불명확 거래", "미청산", "표본"), detail_rows)}
<p>손실 거래가 없으면 Profit Factor는 비워 둡니다. 종가 기준 낙폭은 장중 낙폭을 반영하지 않습니다.
발생한 비용을 합산하고, 마지막까지 거래 불가인 포지션은 마지막 확인 가격에서 예상 매도비용을 차감해 표시합니다.</p>
{table(("전략", "청산 종목 수", "절대 종목손익 상위 5개 비중", "청산 거래 점수 중앙값"), diagnostics)}
<p>평가 구간 일별 후보 점수 중앙값의 중앙값 {median_text}. 점수 공식은 기존 값을 공유합니다.</p></details>
<details><summary>데이터, 체결 가정 및 미해결 한계</summary>
<p>출처는 네이버 금융 일봉·지수 및 현재 코스피·코스닥 종목 목록입니다. 종목 목록 조회 {escape(quality["listing_snapshot"])}.</p>
{table(("점검", "건수"), data_rows)}
<p>현재 종목 목록으로 과거를 재현했습니다. 당시 상장·상장폐지·거래정지 이력과 액면분할 전후 가격·거래량 조정을 일괄 검증하지 못했습니다.
35%를 넘는 가격 단절은 체결에서 제외하고 관련 보유 평가를 동결했습니다. 작은 조정은 남을 수 있습니다.
평가 기간 밖인 2018년 삼성전자 50대 1 분할 사례에서 같은 공급자는 분할 전 종가를 53,000원으로 조정했지만
분할 전 거래량은 원수치인 606,216주를 반환했습니다. 가격과 거래량의 조정 단위가 다를 수 있어
거래대금 필터와 호가·수량 결과는 재현 근사치입니다.
<a href="https://stg-images.samsung.com/is/content/samsung/p5/sec/ir/2018_work_quarter03.pdf#page=328">삼성전자 공시</a> ·
<a href="https://www.etnews.com/20180504000332">분할 전 거래량 교차 확인</a>.
원본 0거래량은 날짜를 유지하고 신규·청산 체결을 막습니다. 불완전하거나 없는 일봉은 보간 없이 지표 준비를 다시 시작합니다.</p>
<p>시가가 진입가 위로 갭 상승하면 주문을 취소합니다. 손절선 아래로 갭 하락하면 시가로 청산합니다.
진입은 다음 거래일에만 가능하고 나머지 주문은 만료됩니다. 호가 잔량을 알 수 없어 가격 접촉을 체결로 가정하며,
슬리피지는 체결 호가를 바꾸는 대신 명목 체결 금액에 비례한 불리한 비용으로 반영합니다.
장중 순서가 불명확하면 손절을 우선합니다. 추적 손절은 당일 마감 후 계산해 다음 거래일부터 적용합니다.</p>
<p>세금·수수료는 고정 가정이며 과거 세율과 종목별 세제 차이를 반영하지 않습니다.
분봉이나 호가 데이터는 확보하지 않아 순서 민감도로 대체했습니다.
<a href="https://openapi.krx.co.kr/contents/OPP/INFO/OPPINFO003.jsp">한국거래소 공식 API</a>에는 가입과 인증키가 필요합니다.
일관된 과거 업종 분류를 확보하지 않아 업종 한도를 생략했습니다.
종목당 한도 20%, 최대 5종목과 현금 한도를 적용합니다. 갭 손절은 예정 위험을 초과할 수 있습니다.</p>
</details>
<details><summary>실행 설정과 파일</summary>
{table(("전략", "보유일", "추적 ATR", "위험 비율", "시장 필터", "매수·매도 수수료 / 세금 / 슬리피지"), setup_rows)}
{table(("항목", "값"), snapshots)}
<p><a href="summary.csv">전략별 지표</a> · <a href="trades.csv">개별 거래</a> ·
<a href="daily.csv">일별 계좌</a> · <a href="months.csv">월별 성과</a> ·
<a href="contributions.csv">종목별 기여</a> · <a href="unresolved.csv">미청산</a> ·
<a href="orders.csv">주문 집계</a> · <a href="signals.csv">일별 후보 점수</a> ·
<a href="run.json">입력·설정·검증 기록</a></p>
</details></main></html>"""
