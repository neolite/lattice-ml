import Foundation

enum ModelMirror: String, CaseIterable, Identifiable {
    case modelscope = "ModelScope AI"
    case huggingface = "Hugging Face"
    case hfMirror = "HF Mirror"

    var id: String { rawValue }

    func url(for relativePath: String, repo: String = "ufadev/Inkling-2-Mini-VQ4D-v2-Mobile") -> URL {
        switch self {
        case .modelscope:
            return URL(string: "https://www.modelscope.ai/models/\(repo)/resolve/master/\(relativePath)")!
        case .huggingface:
            return URL(string: "https://huggingface.co/\(repo)/resolve/main/\(relativePath)")!
        case .hfMirror:
            return URL(string: "https://hf-mirror.com/\(repo)/resolve/main/\(relativePath)")!
        }
    }
}

@MainActor
final class ModelDownloader: ObservableObject {
    @Published var mirror: ModelMirror = .modelscope
    @Published var isDownloading = false
    @Published var completedFiles = 0
    @Published var totalFiles = 0
    @Published var downloadedBytes: Int64 = 0
    @Published var currentFileName = ""
    @Published var errorMessage: String?
    @Published var isModelReady = false

    private var downloadTask: Task<Void, Never>?

    nonisolated static var modelRootURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("models/Inkling-2-Mini-VQ4D-v2-Mobile", isDirectory: true)
    }

    nonisolated static var allRelativePaths: [String] {
        var paths = [
            "config.json",
            "tokenizer.json",
            "extras.safetensors",
            "packed/experts/codebook.safetensors",
            "packed/head/unembed.safetensors",
            "packed/ne/attn.safetensors",
            "packed/ne/embed.safetensors",
            "packed/ne/spine.safetensors",
            "lora/adapter_config.json",
            "lora/adapter_model.safetensors",
        ]
        for layer in 0..<24 {
            let tag = String(format: "L%02d", layer)
            paths.append("vq4d/\(tag).vq4d")
            paths.append("vq4d/\(tag).signs")
        }
        return paths
    }

    init() {
        totalFiles = Self.allRelativePaths.count
        refreshLocalStatus()
    }

    func refreshLocalStatus() {
        let fm = FileManager.default
        let root = Self.modelRootURL
        var done = 0
        var bytes: Int64 = 0
        for rel in Self.allRelativePaths {
            let dst = root.appendingPathComponent(rel)
            if let attrs = try? fm.attributesOfItem(atPath: dst.path),
               let sz = attrs[.size] as? Int64, sz > 0 {
                done += 1
                bytes += sz
            }
        }
        completedFiles = done
        downloadedBytes = bytes
        isModelReady = (done == totalFiles)
    }

    func startDownload() {
        guard !isDownloading else { return }
        errorMessage = nil
        isDownloading = true
        let chosenMirror = mirror

        downloadTask = Task.detached(priority: .userInitiated) { [weak self] in
            guard let self else { return }
            let fm = FileManager.default
            let root = Self.modelRootURL
            let config = URLSessionConfiguration.default
            config.timeoutIntervalForRequest = 60
            config.timeoutIntervalForResource = 3600
            let session = URLSession(configuration: config)

            let paths = Self.allRelativePaths
            for rel in paths {
                if Task.isCancelled { break }
                let dst = root.appendingPathComponent(rel)
                if let attrs = try? fm.attributesOfItem(atPath: dst.path),
                   let sz = attrs[.size] as? Int64, sz > 0 {
                    continue
                }
                await MainActor.run {
                    self.currentFileName = rel
                }
                do {
                    try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                    let url = chosenMirror.url(for: rel)
                    let (tmpURL, response) = try await session.download(from: url)
                    if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                        throw NSError(domain: "LatticeDownload", code: http.statusCode,
                                      userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) for \(rel)"])
                    }
                    if fm.fileExists(atPath: dst.path) {
                        try fm.removeItem(at: dst)
                    }
                    try fm.moveItem(at: tmpURL, to: dst)
                    await MainActor.run {
                        self.refreshLocalStatus()
                    }
                } catch {
                    await MainActor.run {
                        self.errorMessage = "Failed \(rel): \(error.localizedDescription)"
                        self.isDownloading = false
                    }
                    return
                }
            }
            await MainActor.run {
                self.currentFileName = ""
                self.refreshLocalStatus()
                self.isDownloading = false
            }
        }
    }

    func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        isDownloading = false
        currentFileName = ""
    }

    func deleteModel() {
        cancelDownload()
        try? FileManager.default.removeItem(at: Self.modelRootURL)
        refreshLocalStatus()
    }
}
