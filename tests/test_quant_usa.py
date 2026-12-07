import csv
import json
import unittest
from datetime import date, datetime, timedelta
from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import quant_usa as usa
from quant_valid import Analysis, Bar, RECENT_RANKING, Stock, save_report, trade_levels


class QuantUsaTests(unittest.TestCase):
    def test_directory_filters_venues_and_non_equity(self):
        title = "Symbol|Security Name|Listing Exchange|ETF|Test Issue|Financial Status|NextShares\n"
        rows = ("AAPL|Apple Common Stock|Q|N|N|N|N\n"
                "BRK.B|Berkshire Common Stock|N|N|N||N\n"
                "SPY|Some fund|N|Y|N||N\n"
                "PREF|Preferred stock|Q|N|N|N|N\n"
                "WRT|Example warrants|N|N|N||N\n"
                "TEST|Test issue|Q|N|Y|N|N\n")
        result = usa.official_stocks(title + rows)
        self.assertEqual({ticker: stock.market for ticker, stock in result.items()},
                         {"AAPL": "NASDAQ", "BRK.B": "NYSE"})

    def test_quote_parsing_keeps_subcent_prices_and_reuses_cache(self):
        day = date(2026, 12, 4)
        timestamp = int(datetime(2026, 12, 4, 9, 30, tzinfo=usa.NY).timestamp())
        raw = json.dumps({"chart": {"error": None, "result": [{
            "meta": {"currency": "USD", "instrumentType": "EQUITY"},
            "timestamp": [timestamp],
            "indicators": {"quote": [
                {"open": [100.00], "high": [101.1599], "low": [99.05],
                 "close": [100.30], "volume": [3_000_000]}]},
        }]}})
        with TemporaryDirectory() as directory, patch.object(usa, "fetch", return_value=raw) as fetch:
            cache = Path(directory)
            first = usa.history("BRK.B", day, day, cache)
            second = usa.history("BRK.B", day, day, cache)
            self.assertEqual(first, second)
            self.assertEqual(first[day].high, 1_011_599)
            self.assertEqual(first[day].day, day)
            self.assertEqual(fetch.call_count, 1)
            self.assertTrue(fetch.call_args.args[0].endswith("/BRK-B"))

    def test_rate_limit_stops_shared_provider_requests(self):
        headers = Message()
        headers["Retry-After"] = "60"
        url = "https://query1.finance.yahoo.com/test"
        denied = HTTPError(url, 429, "Too Many Requests", headers, None)
        gate = usa.Pacer(interval=0)
        with patch.object(usa, "urlopen", side_effect=denied) as request:
            for _ in range(2):
                with self.assertRaisesRegex(usa.SourceLimited, r"HTTP 429.*Retry-After 60"):
                    usa.fetch(url, pacer=gate)
            self.assertEqual(request.call_count, 1)

    def test_auto_uses_one_complete_source_after_rate_limit(self):
        day = date(2026, 12, 4)
        denied = usa.SourceLimited("query1.finance.yahoo.com", 429)
        result = (object(), 0, 0)
        with TemporaryDirectory() as directory, \
             patch.object(usa, "load_universe", return_value=([], "2026-12-06")), \
             patch.object(usa, "analyze_source", side_effect=[denied, result]) as analyze:
            self.assertEqual(usa.analyze(day, 100, 6, None, Path(directory)),
                             (*result, "nasdaq", "2026-12-06"))
            self.assertEqual([call.args[-1] for call in analyze.call_args_list], ["yahoo", "nasdaq"])

    def test_snapshot_available_on_first_run_when_screener_is_throttled(self):
        denied = usa.SourceLimited("api.nasdaq.com", 429)
        with TemporaryDirectory() as directory, patch.object(usa, "fetch", side_effect=denied):
            stocks, as_of = usa.load_universe(Path(directory), date(2026, 12, 4), 100)
        self.assertEqual(len(stocks), 200)
        self.assertEqual({market: sum(row.market == market for row in stocks)
                          for market in ("NASDAQ", "NYSE")}, {"NASDAQ": 100, "NYSE": 100})
        self.assertIsInstance(date.fromisoformat(as_of), date)

    def test_nasdaq_history_parsing_and_independent_cache(self):
        day = date(2026, 12, 4)
        row = {"date": "12/04/2026", "open": "$581.25", "high": "$585.00",
               "low": "$578.37", "close": "$581.95", "volume": "3,977,537"}
        raw = json.dumps({"status":{"rCode":200}, "data":{"tradesTable":{"rows":[row]}}})
        with TemporaryDirectory() as directory, patch.object(usa, "fetch", return_value=raw) as fetch:
            cache=Path(directory)
            bars=usa.history("BRK.B", day, day, cache, source="nasdaq")
            self.assertEqual(bars[day].close, 5_819_500)
            self.assertEqual(bars[day].volume, 3_977_537)
            self.assertIn("/quote/BRK.B/historical", fetch.call_args.args[0])
            self.assertTrue(list((cache/"nasdaq").glob("*.json.gz")))

    def test_urlopen_timeout_reports_host_after_a_single_retry(self):
        timeout = URLError(TimeoutError("timed out"))
        with patch.object(usa, "urlopen", side_effect=timeout) as request, \
             patch.object(usa.time, "sleep") as delay:
            with self.assertRaisesRegex(usa.SourceUnavailable, r"query1.finance.yahoo.com.*응답 시간 초과"):
                usa.fetch("https://query1.finance.yahoo.com/test")
        self.assertEqual(request.call_count, 2)
        self.assertTrue(all(call.kwargs["timeout"] == 20 for call in request.call_args_list))
        delay.assert_called_once_with(1)

    def test_unavailable_calendar_can_switch_providers(self):
        day = date(2026, 12, 4)
        result = (object(), 0, 0)
        with TemporaryDirectory() as directory, \
             patch.object(usa, "load_universe", return_value=([], "2026-12-06")), \
             patch.object(usa, "analyze_source", side_effect=[
                 usa.SourceUnavailable("Yahoo Finance SPY 일봉에서 최신 미국 거래일 확인 부족"),
                 result,
             ]) as collect:
            self.assertEqual(usa.analyze(day, 100, 6, None, Path(directory)),
                             (*result, "nasdaq", "2026-12-06"))
            self.assertEqual([call.args[-1] for call in collect.call_args_list], ["yahoo", "nasdaq"])

    def test_universe_timeout_can_use_bundled_list(self):
        timeout = usa.SourceUnavailable("www.nasdaqtrader.com 응답 시간 초과")
        with TemporaryDirectory() as directory, patch.object(usa, "fetch", side_effect=timeout):
            stocks, _ = usa.load_universe(Path(directory), date(2026, 12, 4), 1)
        self.assertEqual([stock.market for stock in stocks], ["NASDAQ", "NYSE"])

    def test_excessive_quote_failures_make_provider_unavailable(self):
        dates = [date(2026, 9, 1) + timedelta(days=i) for i in range(61)]
        stocks = [Stock("AAPL", "Apple", "NASDAQ", True), Stock("IBM", "IBM", "NYSE", True)]
        timeout = usa.SourceUnavailable("query1.finance.yahoo.com 응답 시간 초과")
        with TemporaryDirectory() as directory, \
             patch.object(usa, "completed_sessions", return_value=dates), \
             patch.object(usa, "history", side_effect=timeout):
            with self.assertRaisesRegex(usa.SourceUnavailable, r"일봉 수집 실패율 5% 초과.*응답 시간 초과"):
                usa.analyze_source(dates[-1], stocks, 1, None, Path(directory), "yahoo")

    def test_cent_order_levels(self):
        self.assertEqual(trade_levels(1_011_599, 10_000, usa.usd_tick),
                         (1_011_600, 996_600, 1_041_600))
        self.assertEqual(trade_levels(101_000, 1_000, usa.usd_tick)[0], 101_100)

    def test_us_dollar_liquidity_and_contiguous_history(self):
        days = [date(2026, 9, 1) + timedelta(days=i) for i in range(61)]
        stock = Stock("ACME", "Acme Common Stock", "NASDAQ", True)
        bars = {}
        for index, day in enumerate(days):
            close = 100_000 + index * 500
            bars[day] = Bar(day, close-300, close+600, close-500, close, 300_000)
        count, picks, missing, jumps = usa.screen_usa([stock], {stock: bars}, days)
        self.assertEqual((count, missing, jumps), (1, 0, 0))
        self.assertEqual(picks[0].return5_percentile, .5)
        result = Analysis(days[0], days[-1], days[-1], 1, 1, 1, picks, ranking=RECENT_RANKING)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            usa.save_pick_csv(path / "picks.csv", result)
            with (path / "picks.csv").open(encoding="utf-8-sig") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(float(row["entry"]), picks[0].entry / usa.SCALE)
            self.assertGreater(float(row["turnover20_usd"]), 2_000_000)
            self.assertNotIn("turnover20_krw", row)
            html = path / "report.html"
            save_report(html, result, datetime(2026, 12, 4, tzinfo=usa.SEOUL), usa.ReportPresentation(
                market="미국", source="Yahoo Finance", liquidity="200만 달러", price_scale=usa.SCALE,
                validation="미국 시장 수익성 미검증",
            ))
            content = html.read_text()
            self.assertIn("$13.00", content)
            self.assertIn("200만 달러", content)
            self.assertNotIn("+1.89%", content)
        sparse = dict(bars)
        del sparse[days[15]]
        self.assertEqual(usa.screen_usa([stock], {stock: sparse}, days), (0, [], 1, 0))
        thin = {day: bar._replace(volume=10_000) for day, bar in bars.items()}
        self.assertEqual(usa.screen_usa([stock], {stock: thin}, days), (0, [], 0, 0))


if __name__ == "__main__":
    unittest.main()
