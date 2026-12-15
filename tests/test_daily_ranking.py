import csv
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import date, timedelta
from email.message import Message
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import quant_valid as q


class DailyRankingTests(unittest.TestCase):
    def setUp(self):
        self.day = date(2026, 12, 1)
        self.stock = q.Stock("000001", "종목", "KOSPI", True)
        self.other = self.stock._replace(code="000002", market="KOSDAQ")
        self.plan = q.Plan(self.stock, self.day, 120, 121, 106, 151, 3.0,
                           5.0, 10.0, 2.0, 3_000_000_000, 2.0)

    def bars(self, closes):
        dates = [self.day - timedelta(days=len(closes)-i-1) for i in range(len(closes))]
        return [q.Bar(day, close, close, close, close, 1_000) for day, close in zip(dates, closes)]

    def test_cross_section_score_and_original_prices(self):
        other = replace(self.plan, stock=self.other, return20_pct=10)
        smooth = self.bars(list(range(100, 121)))
        choppy = self.bars([100, 150] * 10 + [120])
        # Future rows cannot affect the report dated self.day.
        smooth.append(q.Bar(self.day + timedelta(days=1), 9, 9, 9, 9, 1_000))
        first, second = q.rank_by_trend_efficiency([self.plan, other],
                                                   {self.stock: smooth, self.other: choppy})
        self.assertAlmostEqual(first.score, 0.3)
        self.assertAlmostEqual(second.score, 0.7)
        self.assertEqual(first.trend_efficiency, 1.0)
        self.assertLess(second.trend_efficiency, first.trend_efficiency)
        self.assertEqual((first.entry, first.stop, first.target), (121, 106, 151))
        self.assertEqual(self.plan.score, 3.0)
        self.assertAlmostEqual(first.return5_pct, (120 / 115 - 1) * 100)

        recent_first, recent_second = q.rank_by_recent_strength([first, second])
        self.assertEqual(recent_first.return5_percentile, 1)
        self.assertEqual(recent_second.return5_percentile, 0)
        self.assertAlmostEqual(recent_first.score, .8 * .3 + .2)
        self.assertAlmostEqual(recent_second.score, .8 * .7)

    def test_percentiles_with_ties_and_single_stock(self):
        self.assertEqual(q.percentiles({"a": 1, "b": 1, "c": 5}), {"a": .25, "b": .25, "c": 1})
        self.assertEqual(q.percentiles({"a": 10}), {"a": .5})
        self.assertEqual(q.rank_by_trend_efficiency([], {}), [])

    def test_provider_declared_euc_kr_for_empty_history(self):
        from validation_data import source_rows

        headers = Message()
        headers["Content-Type"] = "text/xml;charset=EUC-KR"
        with patch.object(q, "urlopen") as urlopen:
            response = urlopen.return_value.__enter__.return_value
            response.headers = headers
            response.read.return_value = "[['날짜', '시가', '고가', '저가', '종가', '거래량']]".encode("euc-kr")
            self.assertEqual(source_rows("000001", self.day, self.day), [])

    def test_default_and_baseline_report_and_csv(self):
        rising = self.bars(list(range(100, 121)))
        scored, = q.rank_by_trend_efficiency([self.plan], {self.stock: rising})
        baseline = q.Analysis(self.day, self.day, self.day, 1, 1, 1, [self.plan])
        trend = replace(baseline, picks=[scored], ranking=q.TREND_RANKING)
        recent = replace(baseline, picks=q.rank_by_recent_strength([scored]), ranking=q.RECENT_RANKING)
        with TemporaryDirectory() as directory, patch.object(
            q, "analyze", side_effect=[recent, baseline, trend]
        ) as analyze:
            output = Path(directory)
            csv_path = output / "picks.csv"
            with patch("sys.argv", ["quant_valid.py", "--report-dir", directory, "--csv", str(csv_path),
                                    "--ranking", "recent-strength"]):
                q.main()
            with patch("sys.argv", ["quant_valid.py", "--report-dir", directory, "--ranking", "baseline"]):
                q.main()
            with patch("sys.argv", ["quant_valid.py", "--report-dir", directory, "--ranking", "trend-efficiency"]):
                q.main()
            self.assertEqual([call.kwargs["ranking"] for call in analyze.call_args_list],
                             [q.RECENT_RANKING, q.BASELINE_RANKING, q.TREND_RANKING])
            primary = (output / f"quant-report-{self.day}-recent-strength.html").read_text()
            legacy = (output / f"quant-report-{self.day}-baseline.html").read_text()
            legacy_trend = (output / f"quant-report-{self.day}-trend-efficiency.html").read_text()
            self.assertIn("중기 점수 80% + 5일 수익률 백분위 20%", primary)
            self.assertIn("추세 효율 백분위", primary)
            self.assertIn("10거래일째 종가", primary)
            self.assertIn("최대 10개", primary)
            self.assertIn("모멘텀 70% + 추세 효율 30%", legacy_trend)
            self.assertIn("기존 모멘텀 ÷ ATR", legacy)
            self.assertIn("121원", primary)
            with csv_path.open(encoding="utf-8-sig", newline="") as source:
                row, = csv.DictReader(source)
                self.assertEqual(row["ranking"], q.RECENT_RANKING)
                self.assertEqual(float(row["trend_efficiency"]), 1)
                self.assertEqual(float(row["return5_percentile"]), .5)
                self.assertEqual(float(row["score"]), .5)

    def test_cli_uses_bundled_kospi_ridge(self):
        plan = replace(self.plan, score=.000032, forecast_net=.0031, forecast_return=.0067,
                       forecast_downside=.0307, execution_policy="fixed", regime="하락·고변동")
        report = q.Analysis(self.day, self.day, self.day, 1, 1, 1, [plan],
                            ranking=q.MULTIFACTOR_RANKING, hold_days=20, model_kind="ridge")
        stdout = StringIO()
        with (TemporaryDirectory() as directory, redirect_stdout(stdout),
              patch.object(q, "analyze", return_value=report) as analyze):
            with patch("sys.argv", ["quant_valid.py", "--report-dir", directory,
                                    "--ranking", "multifactor"]):
                q.main()
            options = analyze.call_args.kwargs
            self.assertEqual(options["ranking"], q.MULTIFACTOR_RANKING)
            self.assertEqual(options.get("markets", q.DEFAULT_MARKETS), ("KOSPI",))
            self.assertEqual(options["model"].horizon, 20)
            self.assertEqual(options["model"].order.kind, "ridge")
            html = (Path(directory) / f"quant-report-{self.day}.html").read_text()
            self.assertIn("Ridge", html)
            self.assertIn("20거래일째 종가", html)
            self.assertIn("위험 반영 점수 +0.0032%", html)
            self.assertIn("+0.0032%", stdout.getvalue())

    def test_volatility_breakout_add_and_default_report(self):
        bars = [q.Bar(self.day - timedelta(days=69 - i), close - 1, close + 2,
                      close - 2, close, 1_000 + i)
                for i, close in enumerate(range(100, 170))]
        plan = replace(self.plan, day=self.day, close=169, trend_ok=True,
                       turnover20_krw=6_000_000_000)
        ranked, = q.rank_by_volatility_breakout([plan], {self.stock: bars})
        self.assertEqual(ranked.breakout_add, 2)
        self.assertEqual(ranked.previous_range, 4)
        self.assertEqual((ranked.entry, ranked.stop, ranked.target), (171, 0, 0))
        self.assertIsNotNone(ranked.past_breakout_return_pct)

        report = q.Analysis(self.day, self.day, self.day, 1, 1, 1, [ranked],
                            market_states={"KOSPI": False},
                            ranking=q.VOLATILITY_BREAKOUT_RANKING, hold_days=1)
        stdout = StringIO()
        with (TemporaryDirectory() as directory, redirect_stdout(stdout),
              patch.object(q, "analyze", return_value=report) as analyze):
            with patch("sys.argv", ["quant_valid.py", "--report-dir", directory]):
                q.main()
            self.assertEqual(analyze.call_args.kwargs["ranking"],
                             q.VOLATILITY_BREAKOUT_RANKING)
            html = (Path(directory) / f"quant-report-{self.day}.html").read_text()
            self.assertIn("시가에 더할 값", html)
            self.assertIn("+2원", html)
            self.assertIn("진입 보류", html)
            self.assertIn("최대 5개", html)
            self.assertIn("다음 거래일 시가", html)
            self.assertIn("+2", stdout.getvalue())

    def test_volatility_breakout_analysis_returns_at_most_five(self):
        stocks = [self.stock._replace(code=f"{i:06d}") for i in range(1, 9)]
        bars = self.bars(list(range(100, 170)))
        with patch.object(q, "listed_stocks", return_value=stocks), \
             patch.object(q, "history", return_value=bars), \
             patch.object(q, "kospi_above_sma20", return_value=True), \
             patch.object(q, "screen", side_effect=lambda stock, *_, **__: replace(
                 self.plan, stock=stock, score=int(stock.code), trend_ok=True,
                 close=100_001 if stock.code == "000008" else 100_000,
                 turnover20_krw=6_000_000_000, breakout_add=2)), \
             patch.object(q, "rank_by_volatility_breakout", side_effect=lambda plans, _: plans):
            report = q.analyze(self.day, workers=2, ranking=q.VOLATILITY_BREAKOUT_RANKING)
        self.assertEqual(len(report.picks), 5)
        self.assertTrue(all(plan.close <= 100_000 for plan in report.picks))
        self.assertNotIn("000008", [plan.stock.code for plan in report.picks])
        self.assertEqual(report.hold_days, 1)
        self.assertEqual(report.market_states, {"KOSPI": True})

    def test_analysis_returns_at_most_ten_ranked_candidates(self):
        stocks = [self.stock._replace(code=f"{i:06d}", market=q.MARKETS[i % 2])
                  for i in range(1, 13)]
        bars = self.bars(list(range(100, 161)))
        with patch.object(q, "listed_stocks", side_effect=lambda market: [s for s in stocks if s.market == market]), \
             patch.object(q, "history", return_value=bars), \
             patch.object(q, "screen", side_effect=lambda stock, *_: replace(
                 self.plan, stock=stock, return20_pct=int(stock.code))):
            report = q.analyze(self.day, workers=2, markets=q.MARKETS)
        self.assertEqual(report.ranking, q.RECENT_RANKING)
        self.assertEqual(report.eligible, 12)
        self.assertEqual(len(report.picks), 10)
        self.assertEqual([p.stock.code for p in report.picks], [f"{i:06d}" for i in range(12, 2, -1)])

    def test_default_universe_only_loads_kospi(self):
        with patch.object(q, "listed_stocks", return_value=[self.stock]) as listings, \
             patch.object(q, "history", return_value=self.bars(list(range(100, 161)))):
            report = q.analyze(self.day, workers=2)
        listings.assert_called_once_with("KOSPI")
        self.assertEqual(report.markets, ("KOSPI",))
        self.assertEqual(report.hold_days, 20)


if __name__ == "__main__":
    unittest.main()
