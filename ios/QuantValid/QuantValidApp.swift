import SwiftUI

@main
struct QuantValidApp: App {
    var body: some Scene {
        WindowGroup { DashboardView() }
    }
}

@MainActor
final class DashboardModel: ObservableObject {
    @Published private(set) var report: Report?
    @Published private(set) var progress: ScanProgress?
    @Published private(set) var loading = false
    @Published private(set) var error: String?

    private let file: URL

    init() {
        let directory = URL.applicationSupportDirectory
            .appendingPathComponent("QuantValid", isDirectory: true)
        file = directory.appendingPathComponent("result.json")
        if let data = try? Data(contentsOf: file) {
            report = try? JSONDecoder().decode(Report.self, from: data)
        }
    }

    func refresh(force: Bool = false) async {
        guard !loading else { return }
        let cutoff = TradingDays.cutoff()
        guard force || report?.through != TradingDays.key(cutoff) else { return }
        loading = true
        progress = nil
        error = nil
        defer {
            loading = false
            progress = nil
        }
        do {
            let result = try await Screener().analyze(cutoff: cutoff) { [weak self] value in
                await self?.setProgress(value)
            }
            report = result
            do {
                try FileManager.default.createDirectory(at: file.deletingLastPathComponent(),
                                                        withIntermediateDirectories: true)
                try JSONEncoder().encode(result).write(to: file, options: .atomic)
            } catch {
                self.error = "최신 결과를 기기에 저장하지 못했습니다."
            }
        } catch is CancellationError {
            return
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func setProgress(_ value: ScanProgress) {
        progress = value
    }
}

struct DashboardView: View {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var model = DashboardModel()
    @State private var refreshRequest = 0

    var body: some View {
        NavigationStack {
            List {
                Section {
                    overview
                }
                if let report = model.report {
                    Section("매수 후보") {
                        if report.picks.isEmpty {
                            Text("선정 조건을 충족한 종목이 없습니다.")
                                .foregroundStyle(.secondary)
                        }
                        ForEach(report.picks.indices, id: \.self) { index in
                            PickRow(rank: index + 1, pick: report.picks[index])
                        }
                    }
                    Section {
                        Text("네이버 금융 일봉으로 계산합니다. 전략 수익률은 백테스트로 검증하지 않았습니다.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .listStyle(.insetGrouped)
            .navigationTitle("퀀트 투자 후보")
            .toolbar {
                Button {
                    refreshRequest += 1
                } label: {
                    Label("새로 분석", systemImage: "arrow.clockwise")
                }
                .disabled(model.loading)
            }
            .task(id: refreshRequest) {
                await model.refresh(force: refreshRequest > 0)
            }
            .onChange(of: scenePhase) { phase in
                guard phase == .active else { return }
                Task { await model.refresh() }
            }
        }
    }

    private var overview: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("코스피 · 코스닥")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(Color.teal)
            if let report = model.report {
                Text("기준 거래일 \(displayDate(report.session))")
                    .font(.title3.weight(.bold))
                Text("수집 \(report.collected.formatted()) / \(report.total.formatted())종목 · 조건 충족 \(report.eligible)종목")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                if report.session != report.through {
                    Text("조회 기준일 일봉 미확인 · 직전 확인 거래일 표시")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            if model.loading {
                if let progress = model.progress, progress.total > 0 {
                    ProgressView(value: Double(progress.processed), total: Double(progress.total)) {
                        Text("일봉 수집 \(progress.processed.formatted()) / \(progress.total.formatted())")
                    }
                } else {
                    ProgressView("종목 목록 확인 중")
                }
                if model.report != nil {
                    Text("갱신 중에는 마지막 성공 결과를 표시합니다.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            if let error = model.error {
                Label(error, systemImage: "exclamationmark.circle")
                    .font(.subheadline)
                    .foregroundStyle(Color.red)
            }
        }
        .padding(.vertical, 6)
    }

    private func displayDate(_ key: String) -> String {
        "\(key.prefix(4)).\(key.dropFirst(4).prefix(2)).\(key.suffix(2))"
    }
}

struct PickRow: View {
    let rank: Int
    let pick: Pick

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text("\(rank)")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityLabel("\(rank)위")
                VStack(alignment: .leading, spacing: 2) {
                    Text(pick.name).font(.headline)
                    Text("\(pick.market == "KOSPI" ? "코스피" : "코스닥") · \(pick.code)")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
            }
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .top, spacing: 16) {
                    price("진입가", pick.entry)
                    price("손절가", pick.stop, color: .red)
                    price("익절가", pick.target, color: .teal)
                }
                VStack(alignment: .leading, spacing: 8) {
                    price("진입가", pick.entry)
                    price("손절가", pick.stop, color: .red)
                    price("익절가", pick.target, color: .teal)
                }
            }
        }
        .padding(.vertical, 6)
    }

    private func price(_ title: String, _ value: Int, color: Color = .primary) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.subheadline).foregroundStyle(.secondary)
            Text("\(value.formatted())원")
                .font(.callout.weight(.semibold))
                .monospacedDigit()
                .foregroundStyle(color)
                .fixedSize(horizontal: true, vertical: false)
        }
        .accessibilityElement(children: .combine)
    }
}
