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
    public var tokensPerSecond: Double {
        elapsedSeconds > 0.001 ? Double(completionTokens) / elapsedSeconds : 0
    }
}

public struct CompletionResponse: Sendable {
    public let content: String
    public let reasoning: String
    public let toolCalls: [ChatToolCall]
    public let finishReason: String
    public let metrics: CompletionMetrics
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
    /// Asks for the facts a task still needs. The last message is the question.
    func notes(messages: [ChatMessage], tools: [[String: Any]]) async throws -> HistoryNotes?
    func makeSuffixBackend() -> SuffixBackend
}

public struct HistoryNotes: Sendable {
    public let facts: [String]
    public let left: String
    public let text: String
    public let metrics: CompletionMetrics
}

public extension InkHarnessTransport {
    var transportMetadata: HarnessTransportMetadata {
        HarnessTransportMetadata(model: "unknown", contextLimit: contextLimit)
    }
    func notes(messages: [ChatMessage], tools: [[String: Any]]) async throws -> HistoryNotes? { nil }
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
    public let reasoningEffort: String?
    public let contextLimit: Int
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
        self.reasoningEffort = reasoningEffort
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

    public func complete(
        messages: [ChatMessage],
        tools: [[String: Any]],
        onTextDelta: (@Sendable (String) -> Void)?,
        onReasoningDelta: (@Sendable (String) -> Void)?
    ) async throws -> CompletionResponse {
        try await send(messages: messages, tools: tools, changes: [:], onTextDelta: onTextDelta, onReasoningDelta: onReasoningDelta)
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
        if !tools.isEmpty { body["tools"] = tools }
        if let lora, !lora.isEmpty {
            body["lora"] = lora
            body["lora_scale"] = loraScale
        }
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
                replySeconds: replySeconds
            )
        )
    }

    public func makeSuffixBackend() -> SuffixBackend {
        if let srv = embeddedServer {
            return InProcessSuffixBackend(server: srv)
        }
        return HTTPSuffixBackend(baseURL: baseURL)
    }
}

private final class InProcessSuffixBackend: SuffixBackend {
    let server: InkServer
    init(server: InkServer) { self.server = server }
    func seed(paths: [String], text: String?) -> [String: Any] {
        var files = 0, skipped = 0, added = 0
        for p in paths {
            if let st = try? server.seed(path: p) {
                files += st.filesIndexed; skipped += st.filesSkipped; added += st.tokensAdded
            } else { skipped += 1 }
        }
        if let t = text, !t.isEmpty { added += server.seed(text: t) }
        let cur = server.suffixStats()
        return [
            "files_indexed": files, "files_skipped": skipped, "tokens_added": added,
            "total_tokens": cur.totalTokens, "capacity": cur.capacity
        ]
    }
    func stats() -> [String: Any] {
        let cur = server.suffixStats()
        return ["enabled": cur.capacity > 0, "tokens": cur.totalTokens, "capacity": cur.capacity]
    }
}

private final class HTTPSuffixBackend: SuffixBackend {
    let baseURL: URL
    init(baseURL: URL) { self.baseURL = baseURL }

    func seed(paths: [String], text: String?) -> [String: Any] {
        var payload: [String: Any] = [:]
        if !paths.isEmpty { payload["paths"] = paths }
        if let text, !text.isEmpty { payload["text"] = text }
        guard let body = try? JSONSerialization.data(withJSONObject: payload) else { return [:] }
        return syncRequest(path: "v1/suffix/seed", method: "POST", body: body)
    }

    func stats() -> [String: Any] {
        syncRequest(path: "v1/suffix/stats", method: "GET", body: nil)
    }

    private final class SyncBox: @unchecked Sendable {
        var value: [String: Any] = [:]
    }

    private func syncRequest(path: String, method: String, body: Data?) -> [String: Any] {
        var req = URLRequest(url: baseURL.appendingPathComponent(path))
        req.httpMethod = method
        req.timeoutInterval = 15
        if let body {
            req.httpBody = body
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        let sem = DispatchSemaphore(value: 0)
        let box = SyncBox()
        URLSession.shared.dataTask(with: req) { data, _, _ in
            if let data, let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                box.value = obj
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + 15)
        return box.value
    }
}
