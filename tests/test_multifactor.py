import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy as np
    from multifactor_features import FEATURES, factor_rows, levels
    from multifactor_model import Model, fit_predictor, load_model, forecast
    from multifactor_validation import EMBARGO, HORIZON, order_label, training_indices
except ImportError:
    np = None

import quant_valid as q
from validation_engine import Setup


@unittest.skipIf(np is None, "requirements-multifactor.txt is optional")
class MultifactorTests(unittest.TestCase):
    def setUp(self):
        self.day = date(2026, 12, 1)
        self.stock = q.Stock("000001", "종목", "KOSPI", True)
        self.plan = q.Plan(self.stock, self.day, 1000, 1050, 950, 1250, .5,
                           10, 20, 5, 3_000_000_000, 2)
        self.bars = [q.Bar(self.day - timedelta(days=60 - i), 820 + 3*i, 860 + 3*i,
                           790 + 3*i, 820 + 3*i, 2_000_000) for i in range(61)]

    def test_purging_embargo_and_nonoverlapping_training_labels(self):
        first = 350
        for horizon in (HORIZON, 20):
            indices = list(training_indices(first, horizon))
            self.assertTrue(all(right - left == horizon for left, right in zip(indices, indices[1:])))
            self.assertLess(indices[-1] + horizon, first - EMBARGO)

    def test_price_menu_preserves_reward_risk_and_order_costs(self):
        for plan in levels(self.plan, self.bars):
            self.assertGreater(plan.entry, plan.stop)
            self.assertGreaterEqual(plan.reward_risk, 2)
        first = q.Bar(self.day + timedelta(days=1), 1050, 1260, 930, 1000, 1)
        setup = Setup("test", hold=10)
        net, reason = order_label(self.plan, [first] * 10, 1, setup)
        self.assertEqual(reason, "손절")
        self.assertAlmostEqual(net, 950 * (1 - setup.costs.sell_rate) / (1050 * (1 + setup.costs.buy_rate)) - 1)
        gap, reason = order_label(self.plan, [first._replace(open=1051)] * 10, 1, setup)
        self.assertEqual((gap, reason), (0, "갭 상승"))

    def test_future_bars_are_outside_the_live_input_and_market_scope(self):
        features, regime = factor_rows([self.plan], {self.stock.code: self.bars},
                                       list(range(2000, 2061)), .5)
        self.assertEqual(np.asarray(features).shape, (1, len(FEATURES)))
        self.assertTrue(regime.startswith("상승"))
        self.assertTrue(np.isfinite(features).all())
        with self.assertRaises(ValueError), patch.object(q, "listed_stocks") as listings:
            q.analyze(self.day, 1, ranking=q.MULTIFACTOR_RANKING, markets=q.MARKETS, model=object())
        listings.assert_not_called()

    def test_twenty_day_label_uses_twentieth_close_when_neither_barrier_is_hit(self):
        future = [q.Bar(self.day + timedelta(days=i), 1050, 1100, 1020, 1050 + i, 1)
                  for i in range(1, 21)]
        setup = Setup("test", hold=20)
        net, reason = order_label(self.plan, future, 1, setup)
        self.assertEqual(reason, "보유기간 만료")
        self.assertAlmostEqual(net, 1070 * (1 - setup.costs.sell_rate) / (1050 * (1 + setup.costs.buy_rate)) - 1)

    def test_ridge_export_and_report_from_inference(self):
        rng = np.random.default_rng(44)
        x = rng.normal(size=(250, len(FEATURES)))
        target = x[:, 0] / 100 + .015
        names = (*FEATURES, "entry_distance", "risk_distance", "is_early", "is_confirmed")
        order_x = np.column_stack((x, np.zeros((len(x), 4))))
        predictor = fit_predictor("ridge", x, target, FEATURES)
        order = fit_predictor("ridge", order_x, target, names)
        model = Model(self.day - timedelta(days=1), predictor, predictor, order, False, {}, 20)
        with TemporaryDirectory() as temporary:
            from datetime import datetime

            model_path = Path(temporary) / "model.json"
            model.export(model_path)
            restored = load_model(model_path)
            self.assertEqual(restored.horizon, 20)
            pick, = forecast(x[:1], [levels(self.plan, self.bars)], "상승·저변동", restored)
            expected = forecast(x[:1], [levels(self.plan, self.bars)], "상승·저변동", model)[0]
            self.assertAlmostEqual(expected.forecast_net, pick.forecast_net)
            report = q.Analysis(self.day, self.day, self.day, 1, 1, 1, [pick],
                                ranking=q.MULTIFACTOR_RANKING, trained_through=restored.trained_through,
                                hold_days=restored.horizon)
            path = Path(temporary) / "report.html"
            q.save_report(path, report, datetime(2026, 12, 1))
            content = path.read_text(encoding="utf-8")
            self.assertIn("주문당 예상 순수익", content)
            self.assertIn("예상 최대 하방폭", content)
            self.assertIn("기준 돌파", content)
            self.assertIn("20거래일째 종가", content)
