import Foundation
import InkServerCore

public struct InkServerError: Error, LocalizedError, Sendable {
    public let message: String
    public var errorDescription: String? { message }
}

public struct InkSuffixStats: Sendable, Codable {
    public let filesIndexed: Int
    public let filesSkipped: Int
    public let tokensAdded: Int
    public let totalTokens: Int
    public let capacity: Int

    init(_ c: ink_suffix_stats) {
        self.filesIndexed = Int(c.files_indexed)
        self.filesSkipped = Int(c.files_skipped)
        self.tokensAdded = Int(c.tokens_added)
        self.totalTokens = Int(c.total_tokens)
        self.capacity = Int(c.capacity)
    }
}

/// Keeps the Mac from sleeping by itself while `body` runs. The display may still turn off.
public func keepingAwake<T>(_ body: () async throws -> T) async rethrows -> T {
    ink_keep_awake_begin()
    defer { ink_keep_awake_end() }
    return try await body()
}

/// Embeddable OpenAI-compatible Inkling 2 Mini HTTP server.
///
/// Hosts one shared Metal model with up to 16 concurrent continuous-batching slots,
/// multi-slot speculative decoding (`--suffix` / DSpark), dynamic `Q8 t32` LoRA adapters,
/// and prefix KV caching. Pass `port: 0` to bind an ephemeral localhost port.
public final class InkServer: @unchecked Sendable {
    public struct Configuration: Sendable {
        public var modelPath: String
        /// A larger compression of the same model, for requests that ask for it. Only one of the two is in memory.
        public var helperPath: String?
        public var host: String
        public var port: Int
        public var contextLength: Int
        public var slots: Int
        public var modelName: String
        public var dsparkPath: String?
        public var spec: Int
        public var suffix: Bool
        public var denseBits: Int
        public var autoPack: Bool
        public var kvSparseK: Int
        public var reasoningEffort: String?
        public var checkpoints: Int
        public var cacheDir: String?
        public var cacheMaxBytes: UInt64
        public var cacheMinTokens: Int
        public var suffixFile: String?
        public var seedDirs: [String]
        public var loraSpecs: [String]
        public var verbose: Bool
        public var suppressRequestLog = false

        public init(
            modelPath: String,
            host: String = "127.0.0.1",
            port: Int = 0,
            contextLength: Int = 32768,
            slots: Int = 4,
            modelName: String = "inkling-2-mini",
            dsparkPath: String? = nil,
            spec: Int = 0,
            suffix: Bool = true,
            denseBits: Int = 0,
            autoPack: Bool = false,
            kvSparseK: Int = 0,
            reasoningEffort: String? = nil,
            checkpoints: Int = 4,
            cacheDir: String? = nil,
            cacheMaxBytes: UInt64 = 20 << 30,
            cacheMinTokens: Int = 512,
            suffixFile: String? = nil,
            seedDirs: [String] = [],
            loraSpecs: [String] = [],
            verbose: Bool = false,
            helperPath: String? = nil
        ) {
            self.modelPath = modelPath
            self.helperPath = helperPath
            self.host = host
            self.port = port
            self.contextLength = contextLength
            self.slots = slots
            self.modelName = modelName
            self.dsparkPath = dsparkPath
            self.spec = spec
            self.suffix = suffix
            self.denseBits = denseBits
            self.autoPack = autoPack
            self.kvSparseK = kvSparseK
            self.reasoningEffort = reasoningEffort
            self.checkpoints = checkpoints
            self.cacheDir = cacheDir
            self.cacheMaxBytes = cacheMaxBytes
            self.cacheMinTokens = cacheMinTokens
            self.suffixFile = suffixFile
            self.seedDirs = seedDirs
            self.loraSpecs = loraSpecs
            self.verbose = verbose
        }
    }

    private var handle: OpaquePointer?
    private let lock = NSLock()

    public let host: String
    public let port: Int
    public var baseURL: URL { URL(string: "http://\(host):\(port)")! }

    public init(configuration: Configuration) throws {
        var c = ink_server_config()
        ink_server_config_default(&c)
        c.port = Int32(configuration.port)
        c.ctx = Int32(configuration.contextLength)
        c.slots = Int32(configuration.slots)
        c.spec = Int32(configuration.spec)
        c.suffix = configuration.suffix ? 1 : 0
        c.dense_bits = Int32(configuration.denseBits)
        c.auto_pack = configuration.autoPack ? 1 : 0
        c.kv_sparse_k = Int32(configuration.kvSparseK)
        c.checkpoints = Int32(configuration.checkpoints)
        c.cache_max_bytes = configuration.cacheMaxBytes
        c.cache_min_tokens = Int32(configuration.cacheMinTokens)
        c.verbose = configuration.verbose ? 1 : 0
        c.suppress_request_log = configuration.suppressRequestLog ? 1 : 0

        let cModel = strdup(configuration.modelPath)
        let cHelper = configuration.helperPath.map { strdup($0) }
        let cHost = strdup(configuration.host)
        let cName = strdup(configuration.modelName)
        let cDspark = configuration.dsparkPath.map { strdup($0) }
        let cEffort = configuration.reasoningEffort.map { strdup($0) }
        let cCache = configuration.cacheDir.map { strdup($0) }
        let cSuffix = configuration.suffixFile.map { strdup($0) }
        let cSeeds = configuration.seedDirs.map { UnsafePointer<CChar>(strdup($0)) }
        let cLoras = configuration.loraSpecs.map { UnsafePointer<CChar>(strdup($0)) }

        defer {
            free(cModel); free(cHost); free(cName)
            if let p = cDspark { free(p) }
            if let p = cHelper { free(p) }
            if let p = cEffort { free(p) }
            if let p = cCache { free(p) }
            if let p = cSuffix { free(p) }
            for p in cSeeds { free(UnsafeMutablePointer(mutating: p)) }
            for p in cLoras { free(UnsafeMutablePointer(mutating: p)) }
        }

        c.model_path = UnsafePointer(cModel)
        c.helper_path = cHelper.flatMap { UnsafePointer($0) }
        c.host = UnsafePointer(cHost)
        c.name = UnsafePointer(cName)
        c.dspark_path = cDspark.flatMap { UnsafePointer($0) }
        c.reasoning_effort = cEffort.flatMap { UnsafePointer($0) }
        c.cache_dir = cCache.flatMap { UnsafePointer($0) }
        c.suffix_file = cSuffix.flatMap { UnsafePointer($0) }

        var errBuf = [CChar](repeating: 0, count: 512)
        let srv: OpaquePointer? = cSeeds.withUnsafeBufferPointer { sb in
            cLoras.withUnsafeBufferPointer { lb in
                c.seed_dirs = sb.baseAddress
                c.n_seed_dirs = Int32(sb.count)
                c.lora_specs = lb.baseAddress
                c.n_lora_specs = Int32(lb.count)
                return ink_server_start(&c, &errBuf, errBuf.count)
            }
        }
        guard let srv else {
            let msg = String(decoding: errBuf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw InkServerError(message: msg.isEmpty ? "failed to start ink server" : msg)
        }
        self.handle = srv
        self.host = String(cString: ink_server_host(srv))
        self.port = Int(ink_server_port(srv))
    }

    deinit {
        stop()
    }

    @discardableResult
    public func seed(path: String) throws -> InkSuffixStats {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { throw InkServerError(message: "server is stopped") }
        var st = ink_suffix_stats()
        let rc = path.withCString { ink_server_seed_dir(h, $0, &st) }
        if rc < 0 { throw InkServerError(message: "failed to seed suffix cache from \(path)") }
        return InkSuffixStats(st)
    }

    @discardableResult
    public func seed(text: String) -> Int {
        lock.lock()
        defer { lock.unlock() }
        guard let h = handle else { return 0 }
        let bytes = Array(text.utf8)
        return Int(bytes.withUnsafeBytes { raw -> Int32 in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: CChar.self) else { return 0 }
            return ink_server_seed_text(h, base, bytes.count)
        })
    }

    public func suffixStats() -> InkSuffixStats {
        lock.lock()
        defer { lock.unlock() }
        var st = ink_suffix_stats()
        if let h = handle { ink_server_suffix_stats(h, &st) }
        return InkSuffixStats(st)
    }

    public func stop() {
        lock.lock()
        let h = handle
        handle = nil
        lock.unlock()
        if let h { ink_server_stop(h) }
    }
}
