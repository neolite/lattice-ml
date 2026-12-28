import Foundation

struct ChatMessage: Identifiable {
    let id = UUID()
    let isUser: Bool
    var text: String
    var stats: String?
}

@MainActor
final class LatticeEngine: ObservableObject {
    @Published var isLoaded = false
    @Published var isLoading = false
    @Published var isGenerating = false
    @Published var wiredMB: Double = 0
    @Published var lastTokPerSec: Double = 0
    @Published var loadError: String?
    @Published var messages: [ChatMessage] = []

    nonisolated(unsafe) private var handle: OpaquePointer?

    func loadModel(from modelDir: URL) {
        guard !isLoading, !isLoaded else { return }
        isLoading = true
        loadError = nil
        let dirPath = modelDir.path
        let loraPath = modelDir.appendingPathComponent("lora").path
        let hasLora = FileManager.default.fileExists(atPath: loraPath + "/adapter_model.safetensors")

        Task.detached(priority: .userInitiated) { [weak self] in
            let h = dirPath.withCString { cDir in
                if hasLora {
                    return loraPath.withCString { cLora in
                        lattice_init(cDir, cLora, 2048, 1)
                    }
                } else {
                    return lattice_init(cDir, nil, 2048, 1)
                }
            }
            let wired = (h != nil) ? lattice_wired_mb(h) : 0.0
            await MainActor.run {
                guard let self else { return }
                self.handle = h
                self.wiredMB = wired
                self.isLoaded = (h != nil)
                self.isLoading = false
                if h == nil {
                    self.loadError = "Failed to initialize Metal engine (check available RAM / files)."
                }
            }
        }
    }

    func unloadModel() {
        if let h = handle {
            lattice_free(h)
            handle = nil
        }
        isLoaded = false
        wiredMB = 0
    }

    func sendPrompt(_ prompt: String, maxTokens: UInt32 = 192) {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let h = handle, !isGenerating else { return }

        messages.append(ChatMessage(isUser: true, text: trimmed))
        let botIdx = messages.count
        messages.append(ChatMessage(isUser: false, text: ""))
        isGenerating = true

        final class StreamBox: @unchecked Sendable {
            let onPiece: (String) -> Void
            init(_ onPiece: @escaping (String) -> Void) { self.onPiece = onPiece }
        }

        let box = StreamBox { [weak self] piece in
            Task { @MainActor in
                guard let self, botIdx < self.messages.count else { return }
                self.messages[botIdx].text += piece
            }
        }

        Task.detached(priority: .userInitiated) { [weak self] in
            let ctx = Unmanaged.passRetained(box).toOpaque()
            var tokS: Double = 0
            var wired: Double = 0
            let emitted = trimmed.withCString { cPrompt in
                lattice_generate_stream(
                    h, cPrompt, maxTokens, 0,
                    { cPiece, rawCtx in
                        guard let cPiece, let rawCtx else { return }
                        let s = String(cString: cPiece)
                        let b = Unmanaged<StreamBox>.fromOpaque(rawCtx).takeUnretainedValue()
                        b.onPiece(s)
                    },
                    ctx, &tokS, &wired
                )
            }
            Unmanaged<StreamBox>.fromOpaque(ctx).release()
            await MainActor.run {
                guard let self else { return }
                self.lastTokPerSec = tokS
                self.wiredMB = wired
                if botIdx < self.messages.count {
                    self.messages[botIdx].stats = String(format: "%d tok • %.1f tok/s • %.2f GiB", emitted, tokS, wired / 1024.0)
                }
                self.isGenerating = false
            }
        }
    }

    func clearChat() {
        messages.removeAll()
        if let h = handle {
            lattice_reset(h)
        }
    }
}
