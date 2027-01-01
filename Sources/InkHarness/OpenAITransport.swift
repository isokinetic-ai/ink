import Foundation
import InkServer

public struct ChatToolCall: Sendable, Codable {
    public let id: String
    public let name: String
    public let arguments: String
}

public struct ChatMessage: Sendable {
    public var role: String
    public var content: String?
    public var reasoning: String?
    public var toolCalls: [ChatToolCall]?
    public var toolCallId: String?
    public var name: String?

    public init(
        role: String,
        content: String? = nil,
        reasoning: String? = nil,
        toolCalls: [ChatToolCall]? = nil,
        toolCallId: String? = nil,
        name: String? = nil
    ) {
        self.role = role
        self.content = content
        self.reasoning = reasoning
        self.toolCalls = toolCalls
        self.toolCallId = toolCallId
        self.name = name
    }

    func toJSON() -> [String: Any] {
        var obj: [String: Any] = ["role": role]
        if let content { obj["content"] = content }
        // The model's template keeps earlier thinking. Without it the server's cached copy of the reply stops matching
        // at the thinking, and the whole tool call is read again on the next turn.
        if let reasoning, !reasoning.isEmpty { obj["reasoning_content"] = reasoning }
        if let toolCallId { obj["tool_call_id"] = toolCallId }
        if let name { obj["name"] = name }
        if let toolCalls, !toolCalls.isEmpty {
            obj["tool_calls"] = toolCalls.map { tc -> [String: Any] in
                [
                    "id": tc.id,
                    "type": "function",
                    "function": ["name": tc.name, "arguments": tc.arguments]
                ]
            }
        }
        return obj
    }
}

public struct CompletionMetrics: Sendable {
    public let promptTokens: Int
    public let cachedTokens: Int
    public let reasoningBoosts: Int?
    public let reasoningPenalties: Int?
    public let reasoningRewinds: Int?
    public let rewoundTokens: Int?
    public let boostedTokens: Int?
    public let toolTemperatureTokens: Int?
    public let completionTokens: Int
    public let elapsedSeconds: Double
    /// Time spent writing the reply, without reading the prompt. Only ink-server reports it.
    public var replySeconds: Double?
    /// Tokens at which the model had no clear choice. Only ink-server reports it.
    public var unsureTokens: Int?
    public var tokensPerSecond: Double {
        elapsedSeconds > 0.001 ? Double(completionTokens) / elapsedSeconds : 0
    }
}

public struct CompletionResponse: Sendable {
    public let content: String
    public var reasoning: String
    public let toolCalls: [ChatToolCall]
    public let finishReason: String
    public let metrics: CompletionMetrics
}

/// Which part of a turn to write.
public enum TurnPart: Sendable {
    case whole
    /// Only the thought. The finish reason is then "thought".
    case thought
    /// The whole turn, unless a thought had this many unsure tokens. The finish reason is then "thought".
    case untilUnsure(Int)
    /// What follows this thought.
    case after(String)
}

public protocol InkHarnessTransport: Sendable {
    var contextLimit: Int { get }
    var transportMetadata: HarnessTransportMetadata { get }
    func complete(
        messages: [ChatMessage],
        tools: [[String: Any]],
        onTextDelta: (@Sendable (String) -> Void)?,
        onReasoningDelta: (@Sendable (String) -> Void)?
    ) async throws -> CompletionResponse
    func complete(
        _ part: TurnPart,
        messages: [ChatMessage],
        tools: [[String: Any]],
        onTextDelta: (@Sendable (String) -> Void)?,
        onReasoningDelta: (@Sendable (String) -> Void)?
    ) async throws -> CompletionResponse
    /// Asks for the facts a task still needs. The last message is the question.
    func notes(messages: [ChatMessage], tools: [[String: Any]]) async throws -> HistoryNotes?
    /// The larger version of the model on the same server, if it has one.
    func helper() async -> InkHarnessTransport?
}

public struct HistoryNotes: Sendable {
    public let facts: [String]
    public let left: String
    public let text: String
    public let metrics: CompletionMetrics
}

public extension InkHarnessTransport {
    /// Only ink-server can write parts of a turn.
    func complete(
        _ part: TurnPart,
        messages: [ChatMessage],
        tools: [[String: Any]],
        onTextDelta: (@Sendable (String) -> Void)?,
        onReasoningDelta: (@Sendable (String) -> Void)?
    ) async throws -> CompletionResponse {
        try await complete(messages: messages, tools: tools, onTextDelta: onTextDelta, onReasoningDelta: onReasoningDelta)
    }
    var transportMetadata: HarnessTransportMetadata {
        HarnessTransportMetadata(model: "unknown", contextLimit: contextLimit)
    }
    func notes(messages: [ChatMessage], tools: [[String: Any]]) async throws -> HistoryNotes? { nil }
    func helper() async -> InkHarnessTransport? { nil }
}

public struct HarnessTransportError: Error, LocalizedError, Sendable {
    public let message: String
    public var errorDescription: String? { message }
}

/// OpenAI-compatible HTTP/SSE transport connecting to an external (or embedded) `ink-server`.
public final class OpenAIHTTPTransport: InkHarnessTransport, @unchecked Sendable {
    public let baseURL: URL
    public let model: String
    public let lora: String?
    public let loraScale: Double
    public let temperature: Double
    public let sampling: SamplingOptions?
    public let seed: Int?
    public let maxTokens: Int
    private let effortLock = NSLock()
    private var effort: String?
    public var reasoningEffort: String? {
        get { effortLock.withLock { effort } }
        set { effortLock.withLock { effort = newValue } }
    }
    public let contextLimit: Int
    /// Asks a server started with --helper for its larger model.
    public var asksHelper = false
    private let session: URLSession
    private let embeddedServer: InkServer?

    public var transportMetadata: HarnessTransportMetadata {
        HarnessTransportMetadata(
            model: model,
            lora: lora,
            loraScale: loraScale,
            temperature: temperature,
            sampling: sampling,
            seed: seed,
            maxTokens: maxTokens,
            reasoningEffort: reasoningEffort,
            contextLimit: contextLimit
        )
    }

    public init(
        baseURL: URL,
        model: String = "inkling-2-mini",
        lora: String? = nil,
        loraScale: Double = 1.0,
        temperature: Double = 0.0,
        sampling: SamplingOptions? = nil,
        seed: Int? = nil,
        maxTokens: Int = 4096,
        reasoningEffort: String? = "low",
        contextLimit: Int = 32768,
        embeddedServer: InkServer? = nil
    ) {
        self.baseURL = baseURL
        self.model = model
        self.lora = lora
        self.loraScale = loraScale
        self.temperature = temperature
        self.sampling = sampling
        self.seed = seed
        self.maxTokens = maxTokens
        self.effort = reasoningEffort
        self.contextLimit = contextLimit
        self.embeddedServer = embeddedServer
        let cfg = URLSessionConfiguration.default
        // A tool call arrives only once it is complete, so a long one on a busy machine means minutes of silence.
        cfg.timeoutIntervalForRequest = 1800
        cfg.timeoutIntervalForResource = 3600
        self.session = URLSession(configuration: cfg)
    }

    public convenience init(
        server: InkServer,
        model: String = "inkling-2-mini",
        lora: String? = nil,
        loraScale: Double = 1.0,
        temperature: Double = 0.0,
        sampling: SamplingOptions? = nil,
        seed: Int? = nil,
        maxTokens: Int = 4096,
        reasoningEffort: String? = "low",
        contextLimit: Int = 32768
    ) {
        self.init(
            baseURL: server.baseURL,
            model: model,
            lora: lora,
            loraScale: loraScale,
            temperature: temperature,
            sampling: sampling,
            seed: seed,
            maxTokens: maxTokens,
            reasoningEffort: reasoningEffort,
            contextLimit: contextLimit,
            embeddedServer: server
        )
    }

    func explorationSummary(messages: [ChatMessage], tools: [[String: Any]]) async throws -> CompletionResponse {
        try await send(messages: messages, tools: tools, changes: ["response_only": true],
                       onTextDelta: nil, onReasoningDelta: nil)
    }

    public func complete(
        messages: [ChatMessage],
        tools: [[String: Any]],
        onTextDelta: (@Sendable (String) -> Void)?,
        onReasoningDelta: (@Sendable (String) -> Void)?
    ) async throws -> CompletionResponse {
        try await send(messages: messages, tools: tools, changes: [:], onTextDelta: onTextDelta, onReasoningDelta: onReasoningDelta)
    }

    public func complete(
        _ part: TurnPart,
        messages: [ChatMessage],
        tools: [[String: Any]],
        onTextDelta: (@Sendable (String) -> Void)?,
        onReasoningDelta: (@Sendable (String) -> Void)?
    ) async throws -> CompletionResponse {
        var messages = messages, changes: [String: Any] = [:]
        switch part {
        case .whole: break
        case .thought: changes["stop_after_thought"] = true
        case .untilUnsure(let tokens): changes["stop_after_thought"] = tokens
        case .after(let thought):
            messages.append(ChatMessage(role: "assistant", content: nil, reasoning: thought))
            changes["continue_thought"] = true
        }
        return try await send(messages: messages, tools: tools, changes: changes, onTextDelta: onTextDelta, onReasoningDelta: onReasoningDelta)
    }

    public func helper() async -> InkHarnessTransport? {
        struct Health: Decodable { let helper: Bool? }
        var request = URLRequest(url: baseURL.appendingPathComponent("health"))
        request.timeoutInterval = 5
        guard lora == nil, let (data, _) = try? await session.data(for: request),
              (try? JSONDecoder().decode(Health.self, from: data))?.helper == true else { return nil }
        let larger = OpenAIHTTPTransport(baseURL: baseURL, model: model, temperature: temperature, sampling: sampling, seed: seed, maxTokens: maxTokens,
                                         reasoningEffort: reasoningEffort, contextLimit: contextLimit, embeddedServer: embeddedServer)
        larger.asksHelper = true
        return larger
    }

    /// The reply is restricted to a list of facts. Free-form notes hold the same facts in over three times the tokens.
    public func notes(messages: [ChatMessage], tools: [[String: Any]]) async throws -> HistoryNotes? {
        let schema: [String: Any] = [
            "type": "object", "additionalProperties": false, "required": ["facts", "left_to_do"],
            "properties": ["facts": ["type": "array", "items": ["type": "string"]], "left_to_do": ["type": "string"]] as [String: Any]
        ]
        let reply = try await send(messages: messages, tools: tools, changes: [
            "response_format": ["type": "json_schema", "json_schema": ["name": "notes", "schema": schema] as [String: Any]] as [String: Any],
            "response_only": true, "reasoning_rewind": false, "max_tokens": min(maxTokens, 1024)
        ], onTextDelta: nil, onReasoningDelta: nil)
        struct Notes: Decodable { let facts: [String]; let left_to_do: String }
        let text = reply.content.trimmingCharacters(in: .whitespacesAndNewlines)
        if let notes = try? JSONDecoder().decode(Notes.self, from: Data(text.utf8)) {
            return HistoryNotes(facts: notes.facts, left: notes.left_to_do, text: text, metrics: reply.metrics)
        }
        // Cut off at the limit: the finished strings are still good.
        let strings = text.matches(of: /"(?:[^"\\]|\\.)*"/).compactMap { try? JSONDecoder().decode(String.self, from: Data($0.output.utf8)) }
        guard text.hasPrefix("{"), strings.first == "facts", strings.count > 1 else { return nil }
        return HistoryNotes(facts: Array(strings.dropFirst()), left: "", text: text, metrics: reply.metrics)
    }

    private func send(
        messages: [ChatMessage],
        tools: [[String: Any]],
        changes: [String: Any],
        onTextDelta: (@Sendable (String) -> Void)?,
        onReasoningDelta: (@Sendable (String) -> Void)?
    ) async throws -> CompletionResponse {
        var body: [String: Any] = [
            "model": model,
            "messages": messages.map { $0.toJSON() },
            "temperature": temperature,
            "max_tokens": maxTokens,
            "stream": true,
            "stream_options": ["include_usage": true]
        ]
        if let sampling {
            body["top_k"] = sampling.topK
            body["top_p"] = sampling.topP
            body["min_p"] = sampling.minP
            body["tool_temperature"] = sampling.toolTemperature
            body["reasoning_repeat_margin"] = sampling.reasoningRepeatMargin
            body["reasoning_rewind"] = sampling.reasoningRewind
            body["reasoning_loop_temperature"] = sampling.reasoningLoopTemperature
            body["presence_penalty"] = sampling.presencePenalty
            body["frequency_penalty"] = sampling.frequencyPenalty
        }
        if let seed { body["seed"] = seed }
        if asksHelper { body["helper"] = true }
        if !tools.isEmpty { body["tools"] = tools }
        if let lora, !lora.isEmpty {
            body["lora"] = lora
            body["lora_scale"] = loraScale
        }
        let reasoningEffort = self.reasoningEffort
        if let effort = reasoningEffort, !effort.isEmpty {
            body["reasoning_effort"] = effort
        }
        // At low effort, a thought this long almost never ends by itself. The model goes back and forth until max_tokens.
        let budget = sampling?.reasoningBudget ?? (reasoningEffort == "low" ? 1500 : 0)
        if budget > 0 { body["reasoning_budget"] = budget }

        body.merge(changes) { $1 }

        let url = baseURL.appendingPathComponent("v1/chat/completions")
        var req = URLRequest(url: url)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try JSONSerialization.data(withJSONObject: body)

        let t0 = CFAbsoluteTimeGetCurrent()
        let (bytes, response) = try await session.bytes(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw HarnessTransportError(message: "invalid HTTP response")
        }
        if http.statusCode != 200 {
            var errData = Data()
            for try await b in bytes { errData.append(b) }
            let msg = String(data: errData, encoding: .utf8) ?? "HTTP \(http.statusCode)"
            throw HarnessTransportError(message: "server HTTP \(http.statusCode): \(msg)")
        }

        var content = ""
        var reasoning = ""
        var finish = "stop"
        var promptTokens = 0
        var cachedTokens = 0
        var reasoningBoosts, boostedTokens, reasoningPenalties, reasoningRewinds, rewoundTokens, toolTemperatureTokens: Int?
        var completionTokens = 0
        var replySeconds: Double?
        var unsureTokens: Int?
        var toolAcc: [Int: (id: String, name: String, args: String)] = [:]

        for try await line in bytes.lines {
            guard line.hasPrefix("data:") else { continue }
            let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let data = payload.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }

            if let errObj = obj["error"] as? [String: Any], let msg = errObj["message"] as? String {
                throw HarnessTransportError(message: msg)
            }
            if let usage = obj["usage"] as? [String: Any] {
                promptTokens = (usage["prompt_tokens"] as? Int) ?? promptTokens
                completionTokens = (usage["completion_tokens"] as? Int) ?? completionTokens
                unsureTokens = usage["unsure_tokens"] as? Int ?? unsureTokens
                replySeconds = usage["completion_seconds"] as? Double ?? replySeconds
                reasoningBoosts = usage["reasoning_boosts"] as? Int ?? reasoningBoosts
                reasoningPenalties = usage["reasoning_penalties"] as? Int ?? reasoningPenalties
                reasoningRewinds = usage["reasoning_rewinds"] as? Int ?? reasoningRewinds
                rewoundTokens = usage["rewound_tokens"] as? Int ?? rewoundTokens
                boostedTokens = usage["boosted_tokens"] as? Int ?? boostedTokens
                toolTemperatureTokens = usage["tool_temperature_tokens"] as? Int ?? toolTemperatureTokens
                if let details = usage["prompt_tokens_details"] as? [String: Any] {
                    cachedTokens = (details["cached_tokens"] as? Int) ?? cachedTokens
                }
            }
            guard let choices = obj["choices"] as? [[String: Any]], let c0 = choices.first else { continue }
            if let fr = c0["finish_reason"] as? String { finish = fr }
            guard let delta = c0["delta"] as? [String: Any] else { continue }
            if let rc = delta["reasoning_content"] as? String, !rc.isEmpty {
                reasoning += rc
                onReasoningDelta?(rc)
            }
            if let txt = delta["content"] as? String, !txt.isEmpty {
                content += txt
                onTextDelta?(txt)
            }
            if let tcs = delta["tool_calls"] as? [[String: Any]] {
                for tc in tcs {
                    let idx = (tc["index"] as? Int) ?? 0
                    var cur = toolAcc[idx] ?? (id: "call_\(idx)", name: "", args: "")
                    if let id = tc["id"] as? String, !id.isEmpty { cur.id = id }
                    if let fn = tc["function"] as? [String: Any] {
                        if let nm = fn["name"] as? String { cur.name += nm }
                        if let ar = fn["arguments"] as? String { cur.args += ar }
                    }
                    toolAcc[idx] = cur
                }
            }
        }

        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        let sortedCalls = toolAcc.keys.sorted().compactMap { k -> ChatToolCall? in
            guard let tc = toolAcc[k], !tc.name.isEmpty else { return nil }
            return ChatToolCall(id: tc.id, name: tc.name, arguments: tc.args)
        }
        return CompletionResponse(
            content: content,
            reasoning: reasoning,
            toolCalls: sortedCalls,
            finishReason: finish,
            metrics: CompletionMetrics(
                promptTokens: promptTokens,
                cachedTokens: cachedTokens,
                reasoningBoosts: reasoningBoosts,
                reasoningPenalties: reasoningPenalties,
                reasoningRewinds: reasoningRewinds,
                rewoundTokens: rewoundTokens,
                boostedTokens: boostedTokens,
                toolTemperatureTokens: toolTemperatureTokens,
                completionTokens: completionTokens,
                elapsedSeconds: elapsed,
                replySeconds: replySeconds,
                unsureTokens: unsureTokens
            )
        )
    }
}
