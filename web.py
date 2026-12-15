"""Serve the latest quant screen and refresh it in the background."""
import argparse
import json
import logging
from dataclasses import fields
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Lock, Thread
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from quant_valid import DEFAULT_KR_HOLD_DAYS, DEFAULT_MARKETS, RECENT_RANKING, analyze

SEOUL = ZoneInfo("Asia/Seoul")
PAGE = Path(__file__).with_name("dashboard.html")


def latest_cutoff(now):
    day = now.date()
    if now.hour < 18:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def build_snapshot(end, workers):
    report = analyze(end, workers)
    result = {
        field.name: getattr(report, field.name)
        for field in fields(report) if field.name != "picks"
    }
    result["picks"] = [
        {
            "code": plan.stock.code,
            "name": plan.stock.name,
            "market": plan.stock.market,
            "entry": plan.entry,
            "stop": plan.stop,
            "target": plan.target,
        }
        for plan in report.picks
    ]
    result["updated_at"] = datetime.now(SEOUL).isoformat(timespec="seconds")
    return json.dumps(result, ensure_ascii=False, default=str)


class Dashboard:
    def __init__(self, cache, workers):
        self.cache = cache
        self.workers = workers
        self.report = None
        self.refreshing = True
        self.failed = False
        self.lock = Lock()
        self.stop = Event()
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if (isinstance(cached, dict) and cached.get("markets") == list(DEFAULT_MARKETS)
                    and cached.get("hold_days") == DEFAULT_KR_HOLD_DAYS):
                self.report = cached
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            logging.warning("저장된 결과를 읽을 수 없습니다", exc_info=True)

    def status(self):
        with self.lock:
            return {"report": self.report, "refreshing": self.refreshing, "failed": self.failed}

    def update(self):
        while not self.stop.is_set():
            end = latest_cutoff(datetime.now(SEOUL))
            with self.lock:
                self.refreshing = (not self.report or self.report.get("end") != end.isoformat()
                                   or self.report.get("ranking") != RECENT_RANKING)
            if not self.refreshing:
                self.stop.wait(30)
                continue

            try:
                snapshot = build_snapshot(end, self.workers)
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.cache.with_suffix(self.cache.suffix + ".tmp")
                temporary.write_text(snapshot, encoding="utf-8")
                temporary.replace(self.cache)
                with self.lock:
                    self.report = json.loads(snapshot)
                    self.refreshing = False
                    self.failed = False
            except Exception:
                logging.exception("웹 분석 갱신 실패")
                with self.lock:
                    self.refreshing = False
                    self.failed = True
                self.stop.wait(900)


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, dashboard):
        self.dashboard = dashboard
        self.page = PAGE.read_bytes()
        super().__init__(address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            content = self.server.page
            media_type = "text/html; charset=utf-8"
        elif path == "/api/result":
            content = json.dumps(self.server.dashboard.status(), ensure_ascii=False).encode()
            media_type = "application/json; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def log_request(self, code="-", size="-"):
        if self.path != "/api/result":
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description="코스피 후보 웹 대시보드")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12, metavar="1–32")
    parser.add_argument("--cache", type=Path, default=Path(".quant-dashboard/result.json"))
    args = parser.parse_args()
    dashboard = Dashboard(args.cache, args.workers)
    with DashboardServer((args.host, args.port), dashboard) as server:
        Thread(target=dashboard.update, daemon=True).start()
        print(f"http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            dashboard.stop.set()


if __name__ == "__main__":
    main()
