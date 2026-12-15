import unittest
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from expected_net import FACTORS, Market, Model, candidate, markets_at, rank_candidates
from quant_valid import Analysis, Bar, EXPECTED_RANKING, Plan, Stock, save_report
from datetime import datetime
from validate_expected import HOLD, order_outcome
from validation_data import Dataset
from validation_engine import Setup, Window, entry_decision, run_window


class ExpectedNetTests(unittest.TestCase):
    def setUp(self):
        self.day = date(2026, 1, 2)
        self.stock = Stock("000001", "종목", "KOSPI", True)
        self.plan = Plan(self.stock, self.day, 1000, 1020, 980, 1100, 0,
                         5, 10, 2, 3_000_000_000, 2, max_entry=1040)

    def test_trigger_gap_cap_and_fills_at_open(self):
        def decision(opening, high, volume=100):
            return entry_decision(self.plan, Bar(self.day, opening, high, 990, 1020, volume))

        self.assertEqual(decision(1030, 1050), (1030, None))
        self.assertEqual(decision(1040, 1050), (1040, None))
        self.assertEqual(decision(1041, 1050), (None, "gap_up"))
        self.assertEqual(decision(1010, 1030), (1020, None))
        self.assertEqual(decision(1010, 1019), (None, "not_reached"))
        self.assertEqual(decision(1030, 1050, 0), (None, "no_tradable_bar"))

    def test_portfolio_and_label_share_executed_price_and_cost(self):
        day1 = self.day + timedelta(days=1)
        dates = [self.day, day1]
        quotes = {self.day: {}, day1: {self.stock.code: Bar(day1, 1030, 1110, 975, 1100, 100)}}
        dataset = Dataset({self.stock.code: self.stock}, quotes, {}, {}, {})
        setup = Setup("test", hold=HOLD)
        result = run_window(dataset, dates, [[self.plan], []], Window("test", 1, 2), setup)
        trade, = result.trades
        label, filled = order_outcome(dataset, dates, self.plan, 1, 2, setup)
        self.assertEqual((trade["entry"], trade["exit"], filled), (1030, 980, 1))
        self.assertTrue(trade["ambiguous"])
        self.assertEqual(trade["shares"], int(2_000_000 / (1040 * (1 + setup.costs.buy_rate))))
        self.assertAlmostEqual(trade["net_return"], label)
        dataset.blocked[day1] = {self.stock.code}
        quotes[day1].clear()
        self.assertEqual(order_outcome(dataset, dates, self.plan, 1, 2, setup), (0, 0))

    def test_incomplete_future_quote_and_unresolved_label(self):
        dates = [self.day + timedelta(days=i) for i in range(3)]
        code = self.stock.code
        quotes = {dates[0]: {}, dates[1]: {code: Bar(dates[1], 1030, 1040, 1000, 1035, 100)}, dates[2]: {}}
        dataset = Dataset({code: self.stock}, quotes, {dates[2]: {code}}, {}, {})
        self.assertEqual(order_outcome(dataset, dates, self.plan, 1, 3, Setup("test", hold=HOLD)), (None, 1))

    def test_market_uses_only_supplied_signal_dates_and_changes_plan(self):
        dates = [self.day - timedelta(days=60 - i) for i in range(61)]
        index = {day: 100 + i for i, day in enumerate(dates)}
        market = markets_at({"KOSPI": index}, dates)["KOSPI"]
        index[self.day + timedelta(days=1)] = 1
        self.assertEqual(markets_at({"KOSPI": index}, dates)["KOSPI"], market)
        bars = [Bar(day, 990, 1010, 975, 1000, 50_000) for day in dates]
        ordinary, _ = candidate(self.plan, bars, market, "rank-only")
        trend, _ = candidate(self.plan, bars, Market(.1, .1, .8), "adaptive")
        defensive, _ = candidate(self.plan, bars, Market(.1, -.1, 1.3), "adaptive")
        self.assertEqual((ordinary.entry, ordinary.max_entry), (1020, 1020))
        self.assertLess(trend.stop, trend.entry)
        self.assertLess(trend.max_entry, trend.target)
        self.assertGreater(trend.max_entry, defensive.max_entry)

    def test_cash_gate_and_mobile_report(self):
        ones = (1.,) * len(FACTORS)
        zero = (0.,) * len(FACTORS)
        model = Model("rank-only", self.day - timedelta(days=1), zero, ones,
                      (.002, *zero), (.4, *zero))
        self.assertEqual(rank_candidates([(self.plan, zero)], replace(model, net=(-.01, *zero)), 10), [])
        pick, = rank_candidates([(self.plan, zero)], model, 10)
        report = Analysis(self.day, self.day, self.day, 1, 1, 1, [pick], ranking=EXPECTED_RANKING)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.html"
            save_report(path, report, datetime(2026, 1, 2))
            html = path.read_text(encoding="utf-8")
            for label in ("진입 트리거", "최대 매수가", "+0.20%", "40%", "viewport"):
                self.assertIn(label, html)
