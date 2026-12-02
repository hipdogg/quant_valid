import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

struct Stock: Decodable, Sendable {
    let code: String
    let name: String
    let kind: String
    let tradingStatus: String

    var tradable: Bool { tradingStatus == "ok" }

    enum CodingKeys: String, CodingKey {
        case code = "itemCode"
        case name = "stockName"
        case kind = "stockEndType"
        case tradingStatus = "tradableStatusCode"
    }

    init(code: String, name: String, kind: String, tradingStatus: String) {
        self.code = code
        self.name = name
        self.kind = kind
        self.tradingStatus = tradingStatus
    }
}

struct Bar: Sendable {
    let day: String
    let high: Int
    let low: Int
    let close: Int
    let volume: Int
}

struct Pick: Codable, Identifiable, Sendable {
    let code: String
    let name: String
    let market: String
    let entry: Int
    let stop: Int
    let target: Int
    let score: Double

    var id: String { code }
}

struct Report: Codable, Sendable {
    let through: String
    let session: String
    let collected: Int
    let total: Int
    let eligible: Int
    let picks: [Pick]
}

struct ScanProgress: Sendable {
    let processed: Int
    let total: Int
}

enum ScanError: LocalizedError {
    case invalidResponse
    case incomplete(String)
    case stale

    var errorDescription: String? {
        switch self {
        case .invalidResponse: return "시세 응답 형식이 올바르지 않습니다."
        case .incomplete(let market): return "\(market) 데이터가 충분히 수집되지 않았습니다."
        case .stale: return "최신 거래일의 일봉을 충분히 확인할 수 없습니다."
        }
    }
}

enum TradingDays {
    static var calendar: Calendar {
        var value = Calendar(identifier: .gregorian)
        value.timeZone = TimeZone(identifier: "Asia/Seoul")!
        return value
    }

    static func cutoff(at now: Date = .now) -> Date {
        let calendar = calendar
        var day = calendar.startOfDay(for: now)
        if calendar.component(.hour, from: now) < 18 {
            day = calendar.date(byAdding: .day, value: -1, to: day)!
        }
        while calendar.isDateInWeekend(day) {
            day = calendar.date(byAdding: .day, value: -1, to: day)!
        }
        return day
    }

    static func key(_ day: Date) -> String {
        let parts = calendar.dateComponents([.year, .month, .day], from: day)
        return String(format: "%04d%02d%02d", parts.year!, parts.month!, parts.day!)
    }
}

struct Screener: Sendable {
    private struct MarketPage: Decodable {
        let stocks: [Stock]
        let totalCount: Int
        let page: Int
        let pageSize: Int
    }

    private struct History: Sendable {
        let stock: Stock
        let market: String
        let bars: [Bar]?
    }

    private static let markets = ["KOSPI", "KOSDAQ"]
    let workers: Int
    private let session: URLSession

    init(workers: Int = 12) {
        self.workers = max(1, workers)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpMaximumConnectionsPerHost = max(1, workers)
        configuration.timeoutIntervalForRequest = 12
        configuration.timeoutIntervalForResource = 20
        session = URLSession(configuration: configuration)
    }

    private func fetch(_ endpoint: String, _ query: [String: String]) async throws -> Data {
        var components = URLComponents(string: endpoint)!
        components.queryItems = query.sorted(by: { $0.key < $1.key }).map {
            URLQueryItem(name: $0.key, value: $0.value)
        }
        var request = URLRequest(url: components.url!)
        request.setValue("Mozilla/5.0", forHTTPHeaderField: "User-Agent")
        for attempt in 0..<3 {
            do {
                let (data, response) = try await session.data(for: request)
                guard let status = (response as? HTTPURLResponse)?.statusCode else {
                    throw ScanError.invalidResponse
                }
                if (200..<300).contains(status) { return data }
                if status < 500 && status != 429 && status != 408 {
                    throw ScanError.invalidResponse
                }
                if attempt == 2 { throw URLError(.badServerResponse) }
            } catch let error as URLError {
                try Task.checkCancellation()
                if attempt == 2 { throw error }
            }
            try await Task.sleep(nanoseconds: UInt64(1 << attempt) * 1_000_000_000)
        }
        throw ScanError.invalidResponse
    }

    private func page(_ number: Int, market: String) async throws -> MarketPage {
        let data = try await fetch("https://m.stock.naver.com/api/stocks/marketValue/\(market)",
                                   ["page": String(number), "pageSize": "100"])
        let result = try JSONDecoder().decode(MarketPage.self, from: data)
        guard result.page == number, result.pageSize > 0, !result.stocks.isEmpty else {
            throw ScanError.incomplete(market)
        }
        return result
    }

    func stocks(in market: String) async throws -> [Stock] {
        let first = try await page(1, market: market)
        let last = (first.totalCount + first.pageSize - 1) / first.pageSize
        var rows = Dictionary(first.stocks.map { ($0.code, $0) }, uniquingKeysWith: { old, _ in old })
        if last > 1 {
            try await withThrowingTaskGroup(of: MarketPage.self) { group in
                var remaining = (2...last).makeIterator()
                for _ in 0..<min(6, last - 1) {
                    if let index = remaining.next() {
                        group.addTask { try await page(index, market: market) }
                    }
                }
                for try await result in group {
                    for row in result.stocks where rows[row.code] == nil { rows[row.code] = row }
                    if let index = remaining.next() {
                        group.addTask { try await page(index, market: market) }
                    }
                }
            }
        }
        guard Double(rows.count) >= Double(first.totalCount) * 0.98 else {
            throw ScanError.incomplete(market)
        }
        return rows.values.filter {
            $0.kind == "stock" && $0.code.range(of: "^[0-9][0-9A-Z]{5}$", options: .regularExpression) != nil
        }.sorted { $0.code < $1.code }
    }

    func history(_ stock: Stock, start: String, end: String) async throws -> [Bar] {
        let data = try await fetch("https://api.finance.naver.com/siseJson.naver", [
            "symbol": stock.code, "requestType": "1", "timeframe": "day",
            "startTime": start, "endTime": end
        ])
        guard let response = String(data: data, encoding: .utf8) else {
            throw ScanError.invalidResponse
        }
        return try Self.parseHistory(response, start: start, end: end)
    }

    static func parseHistory(_ response: String, start: String, end: String) throws -> [Bar] {
        let text = response.trimmingCharacters(in: .whitespacesAndNewlines)
        if text == "[]" { return [] }
        // The heading contains single-quoted strings. The data rows are JSON.
        guard text.hasPrefix("[["), text.hasSuffix("]"),
              let headingEnd = text.firstIndex(of: "]"),
              text[...headingEnd].contains("날짜") else { throw ScanError.invalidResponse }
        let remaining = text[text.index(after: headingEnd)...].trimmingCharacters(in: .whitespacesAndNewlines)
        if remaining == "]" { return [] }
        guard remaining.hasPrefix(","),
              let rows = try JSONSerialization.jsonObject(with: Data(("[" + remaining.dropFirst()).utf8)) as? [[Any]] else {
            throw ScanError.invalidResponse
        }
        var byDate: [String: Bar] = [:]
        for row in rows {
            guard row.count >= 6, let day = row[0] as? String, day.count == 8,
                  let open = row[1] as? Int, let high = row[2] as? Int,
                  let low = row[3] as? Int, let close = row[4] as? Int,
                  let volume = row[5] as? Int else { throw ScanError.invalidResponse }
            if day < start || day > end || volume == 0 { continue }
            guard volume > 0, low > 0, low <= min(open, close),
                  max(open, close) <= high else { throw ScanError.invalidResponse }
            byDate[day] = Bar(day: day, high: high, low: low, close: close, volume: volume)
        }
        return byDate.values.sorted { $0.day < $1.day }
    }

    func analyze(cutoff: Date, progress: @Sendable (ScanProgress) async -> Void) async throws -> Report {
        let end = TradingDays.key(cutoff)
        let calendar = TradingDays.calendar
        let start = TradingDays.key(calendar.date(byAdding: .day, value: -119, to: cutoff)!)
        let oldest = TradingDays.key(calendar.date(byAdding: .day, value: -7, to: cutoff)!)
        async let kospi = stocks(in: "KOSPI")
        async let kosdaq = stocks(in: "KOSDAQ")
        let listings = try await [kospi, kosdaq]
        let universe = zip(Self.markets, listings).flatMap { market, stocks in
            stocks.map { (market, $0) }
        }
        let total = universe.count
        let histories = try await withThrowingTaskGroup(of: History.self) { group in
            var iterator = universe.makeIterator()
            var results: [History] = []
            func enqueue() {
                guard let (market, stock) = iterator.next() else { return }
                group.addTask {
                    let bars = try? await history(stock, start: start, end: end)
                    try Task.checkCancellation()
                    return History(stock: stock, market: market, bars: bars)
                }
            }
            await progress(ScanProgress(processed: 0, total: total))
            for _ in 0..<min(workers, total) { enqueue() }
            for try await result in group {
                results.append(result)
                enqueue()
                if results.count.isMultiple(of: 25) || results.count == total {
                    await progress(ScanProgress(processed: results.count, total: total))
                }
            }
            return results
        }

        let successful = histories.filter { $0.bars != nil }
        for (market, stocks) in zip(Self.markets, listings) {
            let count = successful.filter { $0.market == market }.count
            guard !stocks.isEmpty, Double(count) >= Double(stocks.count) * 0.95 else {
                throw ScanError.incomplete(market)
            }
        }
        var sessions: [String: Int] = [:]
        for item in successful {
            if let day = item.bars?.last?.day { sessions[day, default: 0] += 1 }
        }
        guard let latest = sessions.max(by: {
            $0.value == $1.value ? $0.key < $1.key : $0.value < $1.value
        }), latest.key >= oldest, Double(latest.value) >= Double(total) * 0.8 else {
            throw ScanError.stale
        }

        let eligible = successful.compactMap {
            Self.screen($0.stock, market: $0.market, bars: $0.bars ?? [], session: latest.key)
        }.sorted { lhs, rhs in
            lhs.score == rhs.score ? lhs.code < rhs.code : lhs.score > rhs.score
        }
        return Report(through: end, session: latest.key, collected: successful.count,
                      total: total, eligible: eligible.count, picks: Array(eligible.prefix(5)))
    }

    private static func tick(at price: Int) -> Int {
        for (ceiling, step) in [(2_000, 1), (5_000, 5), (20_000, 10),
                                (50_000, 50), (200_000, 100), (500_000, 500)] where price < ceiling {
            return step
        }
        return 1_000
    }

    static func screen(_ stock: Stock, market: String, bars: [Bar], session: String) -> Pick? {
        guard stock.tradable, bars.count >= 61, let last = bars.last, last.day == session else { return nil }
        let close = Double(last.close)
        let recent = bars.suffix(20)
        let sma20 = Double(recent.reduce(0) { $0 + $1.close }) / 20
        let sma60 = Double(bars.suffix(60).reduce(0) { $0 + $1.close }) / 60
        let momentum20 = close / Double(bars[bars.count - 21].close) - 1
        let momentum60 = close / Double(bars[bars.count - 61].close) - 1
        let turnover = recent.map { Double($0.close) * Double($0.volume) }.sorted()
        let median = (turnover[9] + turnover[10]) / 2
        let ranges = zip(bars.suffix(15).dropLast(), bars.suffix(14)).map { previous, bar in
            max(bar.high - bar.low, abs(bar.high - previous.close), abs(bar.low - previous.close))
        }
        let atr = Double(ranges.reduce(0, +)) / 14
        let volatility = atr / close
        guard close > sma20, sma20 > sma60, momentum20 > 0, momentum60 > 0,
              median >= 2_000_000_000, (0.005...0.07).contains(volatility) else { return nil }

        let entryStep = tick(at: last.high)
        let entry = (last.high / entryStep + 1) * entryStep
        let rawStop = Double(entry) - 1.5 * atr
        let stopStep = tick(at: Int(rawStop))
        let stop = Int(floor(rawStop / Double(stopStep))) * stopStep
        let rawTarget = entry + 2 * (entry - stop)
        let targetStep = tick(at: rawTarget)
        let target = ((rawTarget + targetStep - 1) / targetStep) * targetStep
        let score = (0.6 * momentum20 + 0.4 * momentum60) / volatility
        return Pick(code: stock.code, name: stock.name, market: market,
                    entry: entry, stop: stop, target: target, score: score)
    }
}
