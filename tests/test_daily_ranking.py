import csv
import unittest
from dataclasses import replace
from datetime import date, timedelta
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

    def test_percentiles_with_ties_and_single_stock(self):
        self.assertEqual(q.percentiles({"a": 1, "b": 1, "c": 5}), {"a": .25, "b": .25, "c": 1})
        self.assertEqual(q.percentiles({"a": 10}), {"a": .5})
        self.assertEqual(q.rank_by_trend_efficiency([], {}), [])

    def test_default_and_baseline_report_and_csv(self):
        rising = self.bars(list(range(100, 121)))
        scored, = q.rank_by_trend_efficiency([self.plan], {self.stock: rising})
        baseline = q.Analysis(self.day, self.day, self.day, 1, 1, 1, [self.plan])
        trend = replace(baseline, picks=[scored], ranking=q.TREND_RANKING)
        with TemporaryDirectory() as directory, patch.object(q, "analyze", side_effect=[trend, baseline]) as analyze:
            output = Path(directory)
            csv_path = output / "picks.csv"
            with patch("sys.argv", ["quant_valid.py", "--report-dir", directory, "--csv", str(csv_path)]):
                q.main()
            with patch("sys.argv", ["quant_valid.py", "--report-dir", directory, "--ranking", "baseline"]):
                q.main()
            self.assertEqual([call.kwargs["ranking"] for call in analyze.call_args_list],
                             [q.TREND_RANKING, q.BASELINE_RANKING])
            primary = (output / f"quant-report-{self.day}.html").read_text()
            legacy = (output / f"quant-report-{self.day}-baseline.html").read_text()
            self.assertIn("모멘텀 70% + 추세 효율 30%", primary)
            self.assertIn("추세 효율 백분위", primary)
            self.assertIn("기존 모멘텀 ÷ ATR", legacy)
            self.assertIn("121원", primary)
            with csv_path.open(encoding="utf-8-sig", newline="") as source:
                row, = csv.DictReader(source)
                self.assertEqual(row["ranking"], q.TREND_RANKING)
                self.assertEqual(float(row["trend_efficiency"]), 1)
                self.assertEqual(float(row["score"]), .5)


if __name__ == "__main__":
    unittest.main()
