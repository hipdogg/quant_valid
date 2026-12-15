import unittest
from dataclasses import replace
from datetime import date, timedelta

from ablation import individual_orders, order_statistics
from quant_valid import Bar, Plan, Stock
from validation_data import Dataset
from validation_engine import Setup, Window, run_window


class AblationTests(unittest.TestCase):
    def setUp(self):
        self.days = [date(2026, 12, 1) + timedelta(days=index) for index in range(6)]
        stock = Stock("000001", "표본", "KOSPI", True)
        self.plan = Plan(stock, self.days[0], 980, 1000, 900, 1200, 1,
                         5, 10, 2, 3_000_000_000, 2)
        self.ranks = [[self.plan], *([[]] * 5)]
        self.window = Window("구간", 1, 6)
        self.setup = Setup("기준")
        self.dataset = Dataset({stock.code: stock}, {day: {} for day in self.days}, {}, {}, {})

    def quote(self, index, opening=980, high=1090, low=950, close=1050, volume=100):
        day = self.days[index]
        self.dataset.quotes[day][self.plan.stock.code] = Bar(day, opening, high, low, close, volume)

    def result(self, setup):
        order, = individual_orders(self.dataset, self.days, self.ranks, self.window, setup)
        return order

    def test_removing_one_exit_does_not_change_entry(self):
        self.quote(1, high=1230, low=850)
        for index in range(2, 6):
            self.quote(index, opening=1040, high=1090, low=1000)
        for setup, expected_exit in (
            (self.setup, 900),
            (replace(self.setup, use_stop=False), 1200),
            (replace(self.setup, use_target=False), 900),
            (replace(self.setup, use_stop=False, use_target=False), 1050),
        ):
            order = self.result(setup)
            self.assertEqual(order[:3], (self.days[0], self.plan.stock.code, "완료"))
            expected = expected_exit * (1 - setup.costs.sell_rate) / (1000 * (1 + setup.costs.buy_rate)) - 1
            self.assertAlmostEqual(order[3], expected)

    def test_unresolved_is_not_counted_as_an_unfilled_order(self):
        self.quote(1)
        self.quote(5, volume=0)
        unresolved = self.result(self.setup)
        self.assertEqual(unresolved[2:], ("미해결", None))
        stats = order_statistics([unresolved])
        self.assertIsNone(stats["net_per_order"])
        self.assertEqual(stats["diagnostic_fill_rate"], 1)
        self.assertEqual(stats["diagnostic_unresolved"], 1)

    def test_gap_orders_stay_unfilled_in_every_variant(self):
        self.quote(1, opening=1010)
        self.assertEqual(self.result(replace(self.setup, use_stop=False))[2:], ("미체결", 0))

    def test_ten_day_limit_and_common_signal_window(self):
        for i in range(6, 11):
            day = self.days[0] + timedelta(days=i)
            self.days.append(day)
            self.dataset.quotes[day] = {}
            self.ranks.append([])
        for i in range(1, 11):
            self.quote(i, close=1040 + i)
        window = Window("구간", 1, 11)
        extended = replace(self.setup, hold=10)
        ten_day, = individual_orders(self.dataset, self.days, self.ranks, window, extended)
        five_day, = individual_orders(self.dataset, self.days, self.ranks, window,
                                      self.setup, minimum_horizon=10)
        self.assertAlmostEqual(ten_day[3], 1050 * (1 - extended.costs.sell_rate) / 1000.5 - 1)
        self.assertAlmostEqual(five_day[3], 1045 * (1 - extended.costs.sell_rate) / 1000.5 - 1)
        self.assertEqual(individual_orders(self.dataset, self.days, self.ranks, self.window,
                                           self.setup, minimum_horizon=10), [])

    def test_trailing_order_and_account_use_the_same_next_session_stop(self):
        signal = self.days[0]
        self.days = [signal + timedelta(days=i) for i in range(-14, 3)]
        self.dataset.quotes = {day: {} for day in self.days}
        self.ranks = [[] for _ in self.days]
        self.ranks[14] = [self.plan]
        for index in range(15):
            self.quote(index, opening=980, high=990, low=970, close=980)
        self.quote(15, opening=1000, high=1100, low=980, close=1090)
        self.quote(16, opening=1020, high=1030, low=995, close=1000)
        setup = replace(self.setup, hold=2, trailing=1.5, slots=10)
        window = Window("구간", 15, 17)
        order, = individual_orders(self.dataset, self.days, self.ranks, window, setup)
        trade, = run_window(self.dataset, self.days, self.ranks, window, setup).trades
        self.assertEqual(trade["exit_day"], self.days[16])
        self.assertEqual(trade["exit"], 1020)
        self.assertAlmostEqual(trade["net_return"], order[3])


if __name__ == "__main__":
    unittest.main()
