import unittest
from collections import Counter
from dataclasses import replace
from datetime import date, timedelta

from market_filter import MARKET_SMA, market_trends
from quant_valid import Bar, Plan, Stock, screen
from validation_data import Dataset, clean_stock
from validation_engine import (
    INITIAL_CASH, Costs, Position, Setup, Window, exit_decision, metrics,
    order_quantity, ranked_days, run_window,
)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.days = [date(2024, 1, 1) + timedelta(days=i) for i in range(70)]
        self.stock = Stock("000001", "테스트", "KOSPI", True)
        self.plan = Plan(self.stock, self.days[60], 1000, 1000, 900, 1200, 1.0, 6, 10, 2,
                         3_000_000_000, 2.0)
        self.a = Setup("A")

    def bar(self, index, opening=980, high=1050, low=950, close=1020, volume=100):
        return Bar(self.days[index], opening, high, low, close, volume)

    def dataset(self, observations, blocked=None):
        return Dataset(
            {self.stock.code: self.stock},
            {day: {self.stock.code: observations[i]} if i in observations else {}
             for i, day in enumerate(self.days)},
            blocked or {}, {}, {},
        )

    def run_positions(self, observations, last, setup=None, ranks=None, blocked=None):
        dataset = self.dataset(observations, blocked)
        if ranks is None:
            ranks = [[] for _ in self.days]
            ranks[60] = [self.plan]
        return run_window(dataset, self.days, ranks, Window("평가", 61, last + 1), setup or self.a)

    def test_future_data_cannot_change_existing_signal_and_matches_baseline(self):
        bars = {
            i: self.bar(i, 10_000 + 30 * i, 10_200 + 30 * i, 9_800 + 30 * i,
                        10_000 + 30 * i, 400_000)
            for i in range(70)
        }
        dataset = self.dataset(bars)
        ranks = list(ranked_days(dataset, self.days))
        expected = screen(self.stock, [bars[i] for i in range(61)], self.days[60])
        self.assertIsNotNone(expected)
        self.assertEqual(ranks[60], [expected])
        dataset.quotes[self.days[65]].clear()
        updated = list(ranked_days(dataset, self.days))
        self.assertEqual(ranks[:65], updated[:65])
        self.assertFalse(updated[66])

    def test_next_day_only_and_no_gap_up_fill(self):
        result = self.run_positions({
            60: self.bar(60), 61: self.bar(61, opening=1010),
            62: self.bar(62),
        }, 62)
        self.assertEqual(result.orders["gap_up"], 1)
        self.assertEqual(result.orders["filled"], 0)

    def test_gap_down_stop_for_open_position(self):
        result = self.run_positions({61: self.bar(61),
                                     62: self.bar(62, 840, 910, 820, 890)}, 62)
        self.assertEqual(result.trades[0]["exit"], 840)
        self.assertEqual(result.trades[0]["reason"], "갭 손절")

    def test_ambiguous_order_and_open_entry_known_time(self):
        position = Position(self.plan, 61, 2, 2001, 1000, 900, 1000)
        both = self.bar(61, 980, 1220, 850, 1030)
        self.assertEqual(exit_decision(position, both, 61, False, self.a), (900, "손절", True))
        favorable = replace(self.a, favorable_order=True)
        self.assertEqual(exit_decision(position, both, 61, False, favorable), (1200, "익절", True))
        known = self.bar(61, 1000, 1080, 850, 1030)
        self.assertEqual(exit_decision(position, known, 61, False, favorable), (900, "손절", False))

    def test_cost_and_integer_risk_quantity(self):
        setup = Setup("위험", risk=0.005, costs=Costs(0.001, 0.001, 0.002, 0.001))
        self.assertEqual(order_quantity(self.plan, INITIAL_CASH, 2500, setup), 2)
        self.assertEqual(order_quantity(self.plan, INITIAL_CASH, 1000, setup), 0)
        expected = int(50_000 / (1000 * 1.002 - 900 * 0.996))
        self.assertEqual(order_quantity(self.plan, INITIAL_CASH, INITIAL_CASH, setup), expected)
        trades = self.run_positions({61: self.bar(61), 62: self.bar(62)}, 62, setup).trades
        trade, = trades
        gross = (trade["exit"] - trade["entry"]) * trade["shares"]
        costs = sum(trade[key] for key in ("buy_fee", "sell_fee", "sell_tax", "slippage"))
        self.assertAlmostEqual(trade["net_pnl"], gross - costs)

    def test_ten_position_budget(self):
        setup = replace(self.a, slots=10)
        self.assertEqual(order_quantity(self.plan, INITIAL_CASH, INITIAL_CASH, setup), 999)
        self.assertEqual(order_quantity(self.plan, INITIAL_CASH, INITIAL_CASH, self.a), 1999)

    def test_no_duplicate_holding(self):
        ranks = [[] for _ in self.days]
        ranks[60] = [self.plan]
        ranks[61] = [replace(self.plan, day=self.days[61])]
        result = self.run_positions({61: self.bar(61), 62: self.bar(62)}, 62, ranks=ranks)
        self.assertEqual(result.orders["filled"], 1)
        self.assertEqual(len(result.trades), 1)

    def test_zero_volume_no_fill_and_unresolved_kept(self):
        halted = self.bar(62, volume=0)
        result = self.run_positions({61: self.bar(61, volume=0)}, 61)
        self.assertEqual(result.orders["no_tradable_bar"], 1)
        self.assertFalse(result.trades)
        result = self.run_positions({61: self.bar(61), 62: halted}, 63)
        self.assertFalse(result.trades)
        self.assertEqual(result.unresolved[0]["last_price"], 1020)
        self.assertEqual(metrics(result)["unresolved"], 1)
        self.assertEqual(result.daily[-1]["stale_positions"], 1)

    def test_suspect_holding_stays_unresolved(self):
        result = self.run_positions({61: self.bar(61), 63: self.bar(63)}, 63,
                                    blocked={self.days[62]: {self.stock.code}})
        self.assertFalse(result.trades)
        self.assertEqual(result.unresolved[0]["reason"], "가격 단절 이후 동결")

    def test_trailing_uses_completed_bar_for_next_day_only(self):
        setup = replace(self.a, trailing=1.5)
        bars = {i: self.bar(i, 1000, 1010, 990, 1000) for i in range(47, 63)}
        bars[61] = self.bar(61, 990, 1100, 940, 1090)
        bars[62] = self.bar(62, 1030, 1050, 1020, 1040)
        result = self.run_positions(bars, 62, setup)
        trade, = result.trades
        self.assertEqual(trade["exit_day"], self.days[62])
        self.assertGreater(trade["exit_stop"], 1030)
        self.assertEqual(trade["exit"], 1030)

    def test_market_filter_missing_day_resets_only_affected_market(self):
        kospi = {day: 1000 + i for i, day in enumerate(self.days)}
        kosdaq = {day: 1000 - i for i, day in enumerate(self.days)}
        del kospi[self.days[MARKET_SMA]]
        states = list(market_trends({"KOSPI": kospi, "KOSDAQ": kosdaq}, self.days))
        self.assertEqual(states[MARKET_SMA - 1], {"KOSPI": True, "KOSDAQ": False})
        self.assertEqual(states[MARKET_SMA], {"KOSPI": None, "KOSDAQ": False})
        self.assertIsNone(states[MARKET_SMA + 1]["KOSPI"])

    def test_market_filter_uses_signal_day_and_leaves_positions_open(self):
        dataset = self.dataset({61: self.bar(61), 62: self.bar(62),
                                63: self.bar(63, 1050, 1210, 1000, 1190)})
        dataset.indices["KOSPI"] = {
            day: 1000 + i if i <= 60 else 800 for i, day in enumerate(self.days)
        }
        ranks = [[] for _ in self.days]
        ranks[60] = [self.plan]
        result = run_window(dataset, self.days, ranks, Window("평가", 61, 64),
                            replace(self.a, market_filter=True))
        trade, = result.trades
        self.assertEqual(trade["entry_day"], self.days[61])
        self.assertEqual(trade["reason"], "익절")
        self.assertEqual(trade["exit_day"], self.days[63])

    def test_market_filter_pauses_entries_and_keeps_baseline(self):
        dataset = self.dataset({61: self.bar(61)})
        ranks = [[] for _ in self.days]
        ranks[60] = [self.plan]
        window = Window("평가", 61, 62)
        alternate = replace(self.a, market_filter=True)
        missing = run_window(dataset, self.days, ranks, window, alternate)
        self.assertEqual(missing.orders["index_unavailable"], 1)
        dataset.indices["KOSPI"] = {day: 1000 for day in self.days}
        paused = run_window(dataset, self.days, ranks, window, alternate)
        self.assertEqual(paused.orders["market_filter_paused"], 1)
        self.assertEqual(paused.orders["filled"], 0)
        self.assertEqual(run_window(dataset, self.days, ranks, window, self.a).orders["filled"], 1)

    def test_cleaning_retains_zero_intervals_and_quarantines(self):
        quality = Counter()
        days = self.days[:6]
        rows = [
            ["20240101", 1000, 1000, 1000, 1000, 0],
            ["20240102", 1000, 1020, 1000, 1010, 1],
            ["20240102", 1000, 1020, 1000, 1010, 1],
            ["20240102", 1000, 1050, 1000, 1040, 1],
            ["20240103", 0, 0, 0, 1000, 0],
            ["20240104", 500, 520, 480, 510, 1],
            ["20240106", 510, 530, 490, 520, 1],
        ]
        clean, blocked = clean_stock(rows, days, quality)
        self.assertEqual(clean[days[0]].volume, 0)
        self.assertIsNone(clean.get(days[1]))
        self.assertIsNone(clean.get(days[2]))
        self.assertIn(days[3], blocked)
        self.assertEqual(quality["missing_after_first"], 1)
        self.assertEqual(quality["duplicate_rows"], 2)
        self.assertEqual(quality["conflicting_rows"], 1)
        self.assertEqual(quality["zero_no_ohlc"], 1)


if __name__ == "__main__":
    unittest.main()
