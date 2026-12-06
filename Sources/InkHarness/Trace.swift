import Foundation

public struct HarnessTransportMetadata: Sendable, Codable {
    public let model: String
    public let lora: String?
    public let loraScale: Double
    public let temperature: Double
    public let seed: Int?
    public let maxTokens: Int
    public let reasoningEffort: String?
    public let contextLimit: Int

    enum CodingKeys: String, CodingKey {
        case model
        case lora
        case loraScale = "lora_scale"
        case temperature
        case seed
        case maxTokens = "max_tokens"
        case reasoningEffort = "reasoning_effort"
        case contextLimit = "context_limit"
    }

    public init(
        model: String,
        lora: String? = nil,
        loraScale: Double = 1.0,
        temperature: Double = 0.0,
        seed: Int? = nil,
        maxTokens: Int = 4096,
        reasoningEffort: String? = nil,
        contextLimit: Int = 32768
    ) {
        self.model = model
        self.lora = lora
        self.loraScale = loraScale
        self.temperature = temperature
        self.seed = seed
        self.maxTokens = maxTokens
        self.reasoningEffort = reasoningEffort
        self.contextLimit = contextLimit
    }
}

public struct TraceToolCall: Sendable, Codable {
    public let id: String
    public let type: String
    public let function: TraceToolFunction

    public struct TraceToolFunction: Sendable, Codable {
        public let name: String
        public let arguments: String
    }

    public init(from tc: ChatToolCall) {
        self.id = tc.id
        self.type = "function"
        self.function = TraceToolFunction(name: tc.name, arguments: tc.arguments)
    }
}

/// OpenAI-compatible message entry preserved verbatim in traces for SFT / RL export.
public struct TraceMessage: Sendable, Codable {
    public let role: String
    public let content: String?
    public let reasoningContent: String?
    public let toolCalls: [TraceToolCall]?
    public let toolCallId: String?
    public let name: String?

    enum CodingKeys: String, CodingKey {
        case role
        case content
        case reasoningContent = "reasoning_content"
        case toolCalls = "tool_calls"
        case toolCallId = "tool_call_id"
        case name
    }

    public init(from msg: ChatMessage) {
        self.role = msg.role
        self.content = msg.content
        self.reasoningContent = msg.reasoning
        self.toolCalls = msg.toolCalls?.map(TraceToolCall.init(from:))
        self.toolCallId = msg.toolCallId
        self.name = msg.name
    }
}

public struct HarnessToolTrace: Sendable, Codable {
    public let toolCallId: String
    public let name: String
    public let code: String
    public let stdout: String
    public let value: String
    public let error: String?
    public let elapsedSeconds: Double
    public let truncated: Bool
    public let meter: String

    enum CodingKeys: String, CodingKey {
        case toolCallId = "tool_call_id"
        case name
        case code
        case stdout
        case value
        case error
        case elapsedSeconds = "elapsed_seconds"
        case truncated
        case meter
    }
}

public struct HarnessTurnTrace: Sendable, Codable {
    public let turn: Int
    public let promptTokens: Int
    public let cachedTokens: Int
    public let completionTokens: Int
    public let elapsedSeconds: Double
    public let tokensPerSecond: Double
    public let finishReason: String
    public let reasoning: String?
    public let content: String?
    public let toolResults: [HarnessToolTrace]

    enum CodingKeys: String, CodingKey {
        case turn
        case promptTokens = "prompt_tokens"
        case cachedTokens = "cached_tokens"
        case completionTokens = "completion_tokens"
        case elapsedSeconds = "elapsed_seconds"
        case tokensPerSecond = "tokens_per_second"
        case finishReason = "finish_reason"
        case reasoning
        case content
        case toolResults = "tool_results"
    }
}

public struct HarnessTraceSummary: Sendable, Codable {
    public let totalTurns: Int
    public let totalPromptTokens: Int
    public let totalCachedTokens: Int
    public let totalCompletionTokens: Int
    public let peakContextTokens: Int
    public let meanTokensPerSecond: Double
    public let toolCallsCount: Int
    public let toolErrorsCount: Int
    public let transcriptOpsCount: Int
    public let suffixSeedCount: Int
    public let shellCallsCount: Int
    public let elapsedSeconds: Double
    public let exitReason: String

    enum CodingKeys: String, CodingKey {
        case totalTurns = "total_turns"
        case totalPromptTokens = "total_prompt_tokens"
        case totalCachedTokens = "total_cached_tokens"
        case totalCompletionTokens = "total_completion_tokens"
        case peakContextTokens = "peak_context_tokens"
        case meanTokensPerSecond = "mean_tokens_per_second"
        case toolCallsCount = "tool_calls_count"
        case toolErrorsCount = "tool_errors_count"
        case transcriptOpsCount = "transcript_ops_count"
        case suffixSeedCount = "suffix_seed_count"
        case shellCallsCount = "shell_calls_count"
        case elapsedSeconds = "elapsed_seconds"
        case exitReason = "exit_reason"
    }
}

public struct HarnessTrace: Sendable, Codable {
    public let schemaVersion: Int
    public let taskId: String?
    public let suite: String?
    public let startedAt: String
    public let workspaceRoot: String
    public let shellBackend: String
    public let transport: HarnessTransportMetadata
    public let prompt: String
    public let finalAnswer: String
    public let error: String?
    public let summary: HarnessTraceSummary
    public let turns: [HarnessTurnTrace]
    /// Active transcript at episode end (after any self-pruning).
    public let messages: [TraceMessage]
    /// Complete unpruned conversation history for SFT / RL replay and post-mortem analysis.
    public let fullMessages: [TraceMessage]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case taskId = "task_id"
        case suite
        case startedAt = "started_at"
        case workspaceRoot = "workspace_root"
        case shellBackend = "shell_backend"
        case transport
        case prompt
        case finalAnswer = "final_answer"
        case error
        case summary
        case turns
        case messages
        case fullMessages = "full_messages"
    }

    public func writeJSON(to url: URL, pretty: Bool = true) throws {
        let enc = JSONEncoder()
        if pretty {
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        } else {
            enc.outputFormatting = [.sortedKeys]
        }
        let data = try enc.encode(self)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    public func appendJSONL(to url: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        var data = try enc.encode(self)
        data.append(0x0A)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: url.path) {
            try data.write(to: url, options: .atomic)
            return
        }
        let fh = try FileHandle(forWritingTo: url)
        defer { try? fh.close() }
        try fh.seekToEnd()
        try fh.write(contentsOf: data)
    }
}
