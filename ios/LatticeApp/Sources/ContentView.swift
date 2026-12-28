import SwiftUI

struct ContentView: View {
    @StateObject private var downloader = ModelDownloader()
    @StateObject private var engine = LatticeEngine()
    @State private var inputText = ""

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                statusBar
                Divider()
                if !downloader.isModelReady {
                    downloadView
                } else if !engine.isLoaded {
                    readyToLoadView
                } else {
                    chatView
                }
            }
            .navigationTitle("Lattice 26B")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    if engine.isLoaded {
                        Button("Clear") { engine.clearChat() }
                    } else if downloader.downloadedBytes > 0 && !downloader.isDownloading {
                        Button("Delete", role: .destructive) {
                            engine.unloadModel()
                            downloader.deleteModel()
                        }
                    }
                }
            }
        }
        .preferredColorScheme(.dark)
    }

    private var statusBar: some View {
        HStack(spacing: 12) {
            Label("Metal GPU", systemImage: "cpu")
                .font(.caption.bold())
                .foregroundStyle(.cyan)
            Spacer()
            if engine.wiredMB > 0 {
                Text(String(format: "%.2f GiB", engine.wiredMB / 1024.0))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            if engine.lastTokPerSec > 0 {
                Text(String(format: "%.1f tok/s", engine.lastTokPerSec))
                    .font(.caption.bold().monospacedDigit())
                    .foregroundStyle(.green)
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(Color(.secondarySystemBackground))
    }

    private var downloadView: some View {
        VStack(spacing: 20) {
            Spacer()
            Image(systemName: "arrow.down.circle.fill")
                .font(.system(size: 56))
                .foregroundStyle(.cyan)
            Text("Inkling-2-Mini v2-Mobile (26.4B)")
                .font(.title3.bold())
            Text("Downloads ~4.4 GiB directly to local iPhone storage.\nRuns 100% offline on Apple Metal GPU.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .padding(.horizontal)

            Picker("Source", selection: $downloader.mirror) {
                ForEach(ModelMirror.allCases) { m in
                    Text(m.rawValue).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .padding(.horizontal, 24)
            .disabled(downloader.isDownloading)

            VStack(spacing: 8) {
                ProgressView(value: Double(downloader.completedFiles), total: Double(max(1, downloader.totalFiles)))
                    .tint(.cyan)
                HStack {
                    Text("\(downloader.completedFiles) / \(downloader.totalFiles) files")
                    Spacer()
                    Text(String(format: "%.2f GiB", Double(downloader.downloadedBytes) / (1024.0 * 1024.0 * 1024.0)))
                }
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                if !downloader.currentFileName.isEmpty {
                    Text(downloader.currentFileName)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.tertiary)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 24)

            if let err = downloader.errorMessage {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
            }

            if downloader.isDownloading {
                Button("Pause Download", role: .destructive) {
                    downloader.cancelDownload()
                }
                .buttonStyle(.bordered)
            } else {
                Button {
                    downloader.startDownload()
                } label: {
                    Text(downloader.completedFiles > 0 ? "Resume Download" : "Download Model (~4.4 GiB)")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .padding(.horizontal, 24)
            }
            Spacer()
        }
    }

    private var readyToLoadView: some View {
        VStack(spacing: 20) {
            Spacer()
            Image(systemName: "bolt.fill")
                .font(.system(size: 52))
                .foregroundStyle(.green)
            Text("Model Downloaded")
                .font(.title3.bold())
            Text(String(format: "%.2f GiB ready in Documents/models", Double(downloader.downloadedBytes) / (1024.0 * 1024.0 * 1024.0)))
                .font(.subheadline)
                .foregroundStyle(.secondary)

            if let err = engine.loadError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal)
            }

            if engine.isLoading {
                ProgressView("Loading 24 layers into Metal GPU...")
            } else {
                Button {
                    engine.loadModel(from: ModelDownloader.modelRootURL)
                } label: {
                    Text("Load Model on Metal GPU")
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
                .padding(.horizontal, 32)
            }
            Spacer()
        }
    }

    private var chatView: some View {
        VStack(spacing: 0) {
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 12) {
                        if engine.messages.isEmpty {
                            quickPrompts
                        }
                        ForEach(engine.messages) { msg in
                            VStack(alignment: msg.isUser ? .trailing : .leading, spacing: 4) {
                                Text(msg.text.isEmpty ? "…" : msg.text)
                                    .padding(12)
                                    .background(msg.isUser ? Color.cyan.opacity(0.25) : Color(.secondarySystemBackground))
                                    .clipShape(RoundedRectangle(cornerRadius: 14))
                                if let st = msg.stats {
                                    Text(st)
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .frame(maxWidth: .infinity, alignment: msg.isUser ? .trailing : .leading)
                            .id(msg.id)
                        }
                    }
                    .padding()
                }
                .onChange(of: engine.messages.count) { _, _ in
                    if let last = engine.messages.last {
                        withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            }
            Divider()
            HStack(spacing: 8) {
                TextField("Ask 26B Inkling-2-Mini...", text: $inputText, axis: .vertical)
                    .textFieldStyle(.roundedBorder)
                    .lineLimit(1...4)
                    .disabled(engine.isGenerating)
                Button {
                    let q = inputText
                    inputText = ""
                    engine.sendPrompt(q)
                } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 30))
                        .foregroundStyle(engine.isGenerating ? .gray : .cyan)
                }
                .disabled(engine.isGenerating || inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(12)
        }
    }

    private var quickPrompts: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Quick test prompts:")
                .font(.caption)
                .foregroundStyle(.secondary)
            ForEach([
                "Hi! Explain Apple Silicon Unified Memory in 2 sentences.",
                "What is 17 * 23? Show steps.",
                "Write a Python function to compute Fibonacci(n).",
            ], id: \.self) { p in
                Button(p) {
                    engine.sendPrompt(p)
                }
                .font(.caption)
                .buttonStyle(.bordered)
            }
        }
        .padding(.top, 20)
    }
}
