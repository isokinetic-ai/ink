import Foundation
import InkServer

public enum HarnessEvent: Sendable {
    case textDelta(String)
    case reasoningDelta(String)
    case toolCall(turn: Int, code: String)
    case toolResult(turn: Int, result: ToolResult, meter: String)
    case turnComplete(turn: Int, metrics: CompletionMetrics)
    case historyTrimmed(turn: Int, facts: Int, tokensBefore: Int, tokensAfter: Int)
    case helperCalled(turn: Int, turns: Int, removed: Int)
    case turnDropped(turn: Int, unsureTokens: Int)
    case finished(answer: String, totalTurns: Int, elapsedSeconds: Double)
}

public struct InkHarnessConfiguration: Sendable {
    public var allowsExploration = false
    public var allowsWebResearch = false
    var isExplorer = false
    var isResearcher = false
    public var bashTool: Bool
    public var pythonBridge: Bool
    public var pythonRuntime: URL?
    /// The path under which Python code sees the workspace.
    public var pythonRoot = "/workspace"
    /// Lets Python run Bash commands, so that it can stand in for a Bash tool.
    public var commands: CommandBackend?
    public var swiftBuild: Bool
    public var nativeFileTools: Bool
    public var redirectReads: Bool
    public var detectRepeatedActions: Bool
    public var guardBash = false
    public var bootstrapBash = false
    public var workspaceRoot: URL
    /// Other folders the agent can use, by full path.
    public var folders: [SharedFolder] = []
    public var shellBackend: ShellBackend
    public var maxTurns: Int
    public var evalTimeoutSeconds: Double
    public var maxOutputChars: Int
    /// Trims the history of long sessions before it fills the context.
    public var compactsHistory = true
    public var systemPromptOverride: String?
    public var extraSystemPrompt: String?
    /// A larger version of the model. It takes a few turns when the usual one is stuck, then hands back.
    /// If nil, the usual server's own helper does (`ink-server --helper`).
    public var helper: InkHarnessTransport?
    /// Turns the helper takes the first time. Each later time in the same request it takes twice as many.
    public var helperTurns = 3
    /// Turns the helper takes at the start of each request; the usual model goes on from there.
    public var helperFirst = 0
    /// A turn with this many unsure tokens is dropped before its calls run, and the helper writes it instead.
    public var helperUnsure: Int?
    /// Then the helper writes only the thought, and the usual model goes on from it. Writing the call needs no better model,
    /// and calls are most of what it writes.
    public var helperThinks = false
    /// For comparison: drops turns at random, this many for each 1,000 tokens written.
    public var helperRandom: Double?

    public static func canNamePythonRoot(_ path: String) -> Bool { PythonTool.canName(path) }

    public init(
        workspaceRoot: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath),
        shellBackend: ShellBackend = .local,
        maxTurns: Int = 24,
        evalTimeoutSeconds: Double? = nil,
        maxOutputChars: Int = 8_192,
        systemPromptOverride: String? = nil,
        extraSystemPrompt: String? = nil,
        bashTool: Bool = false,
        pythonBridge: Bool = false,
        pythonRuntime: URL? = nil,
        nativeFileTools: Bool = false,
        swiftBuild: Bool = false,
        detectRepeatedActions: Bool = false,
        redirectReads: Bool = false
    ) {
        self.workspaceRoot = workspaceRoot
        if case .appleContainer = shellBackend {
            self.evalTimeoutSeconds = evalTimeoutSeconds ?? 90.0
        } else {
            self.evalTimeoutSeconds = evalTimeoutSeconds ?? 10.0
        }
        self.shellBackend = shellBackend
        self.maxTurns = maxTurns
        self.maxOutputChars = maxOutputChars
        self.systemPromptOverride = systemPromptOverride
        self.extraSystemPrompt = extraSystemPrompt
        self.bashTool = bashTool
        self.pythonBridge = pythonBridge
        self.pythonRuntime = pythonRuntime
        self.nativeFileTools = nativeFileTools
        self.swiftBuild = swiftBuild
        self.redirectReads = redirectReads
        self.detectRepeatedActions = detectRepeatedActions
    }
}

/// Minimalist, embeddable agent harness combining Microsoft FreeHand's four pillars
/// (minimalist prompt, single code tool, self-managed transcript, per-turn resource meter)
/// with a sandboxed Python session, or Bash in a container, as the code tool.
public final class InkHarness: @unchecked Sendable {
    public let transport: InkHarnessTransport
    public let configuration: InkHarnessConfiguration
    public private(set) var messages: [ChatMessage] = []
    public private(set) var fullMessages: [ChatMessage] = []
    public private(set) var explorations: [HarnessTrace] = []
    public private(set) var lastTrace: HarnessTrace?
    private var shownFiles = ""   // the file list last sent with a request
    private var keeper: HistoryKeeper
    private let pythonTool = PythonTool()
    private var workspace: Workspace
    private let msgLock = NSLock()
    private var sessionStart: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()

    public init(transport: InkHarnessTransport, configuration: InkHarnessConfiguration = InkHarnessConfiguration()) {
        self.transport = transport
        self.configuration = configuration
        self.keeper = HistoryKeeper(limit: transport.contextLimit)
        self.workspace = Self.workspace(configuration)
        let sys = ChatMessage(role: "system", content: activePrompt())
        self.messages = [sys]
        self.fullMessages = [sys]
    }

    public convenience init(
        serverURL: URL,
        model: String = "inkling-2-mini",
        lora: String? = nil,
        loraScale: Double = 1.0,
        temperature: Double = 0.0,
        sampling: SamplingOptions? = nil,
        seed: Int? = nil,
        maxTokens: Int = 4096,
        reasoningEffort: String? = "low",
        contextLimit: Int = 32768,
        configuration: InkHarnessConfiguration = InkHarnessConfiguration()
    ) {
        let transport = OpenAIHTTPTransport(
            baseURL: serverURL,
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
        self.init(transport: transport, configuration: configuration)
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
        contextLimit: Int = 32768,
        configuration: InkHarnessConfiguration = InkHarnessConfiguration()
    ) {
        let transport = OpenAIHTTPTransport(
            server: server,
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
        self.init(transport: transport, configuration: configuration)
    }

    private static func workspace(_ c: InkHarnessConfiguration) -> Workspace {
        let w = Workspace(workspaceRoot: c.workspaceRoot, shellBackend: c.shellBackend, maxOutputChars: c.maxOutputChars,
                          defaultTimeoutSeconds: c.evalTimeoutSeconds)
        if c.pythonRuntime != nil { w.guestRoot = c.pythonRoot }
        w.folders = c.folders
        return w
    }

    /// Resets conversation history (keeping the system prompt) and starts a fresh Python session.
    public func reset() {
        pythonTool.reset()
        let sys = ChatMessage(role: "system", content: activePrompt())
        msgLock.lock()
        messages = [sys]
        fullMessages = [sys]
        msgLock.unlock()
        lastTrace = nil
        explorations = []
        shownFiles = ""
        keeper = HistoryKeeper(limit: transport.contextLimit)
        workspace = Self.workspace(configuration)
        sessionStart = CFAbsoluteTimeGetCurrent()
    }

    public var estimatedContextTokens: Int { keeper.used }

    /// Compact only active history. All original turns remain in the trace.
    public func compact() {
        msgLock.withLock {
            var candidate = keeper
            let shorter = candidate.trimmed(messages, turns: [])
            guard shorter.reduce(0, { $0 + HistoryKeeper.size($1) }) <
                    messages.reduce(0, { $0 + HistoryKeeper.size($1) }) else { return }
            messages = shorter
            keeper = candidate
            shownFiles = ""
        }
    }

    /// Restore message history between requests. Keep this harness's system prompt
    /// and capabilities, and never replay previous tool calls or their side effects.
    public func resume(from trace: HarnessTrace) {
        func restore(_ entry: TraceMessage) -> ChatMessage {
            ChatMessage(role: entry.role, content: entry.content, reasoning: entry.reasoningContent,
                        toolCalls: entry.toolCalls?.map {
                            ChatToolCall(id: $0.id, name: $0.function.name, arguments: $0.function.arguments)
                        }, toolCallId: entry.toolCallId, name: entry.name)
        }
        reset()
        let active = trace.messages.filter { $0.role != "system" }.map(restore)
        let full = trace.fullMessages.filter { $0.role != "system" }.map(restore)
        msgLock.withLock {
            messages += active
            fullMessages += full
        }
        for message in active { keeper.add(message) }
        for message in full {
            if message.role == "user", let text = message.content {
                keeper.begin(text, text: text)
            } else if message.role == "assistant", message.toolCalls?.isEmpty != false, let answer = message.content {
                keeper.finish(answer)
            }
        }
    }

    /// Runs a user turn to completion, invoking the configured tools as needed until the model responds without tool calls.
    @discardableResult
    public func run(
        prompt: String,
        onEvent: (@Sendable (HarnessEvent) -> Void)? = nil
    ) async throws -> String {
        let trace = try await runWithTrace(prompt: prompt, onEvent: onEvent)
        return trace.finalAnswer
    }

    /// Runs a user turn to completion and returns a structured `HarnessTrace` suitable for analysis,
    /// A/B evaluation, and SFT/RL trajectory export.
    @discardableResult
    public func runWithTrace(
        prompt: String,
        taskId: String? = nil,
        suite: String? = nil,
        onEvent: (@Sendable (HarnessEvent) -> Void)? = nil
    ) async throws -> HarnessTrace {
        try await keepingAwake {
            try await runTurns(prompt: prompt, taskId: taskId, suite: suite, onEvent: onEvent)
        }
    }

    private func explore(_ question: String, web: Bool, onEvent: (@Sendable (HarnessEvent) -> Void)?) async -> ToolResult {
        guard configuration.allowsExploration, !configuration.isExplorer, !web || configuration.allowsWebResearch,
              let source = transport as? OpenAIHTTPTransport, explorations.count < 2,
              !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, question.utf8.count <= 2048 else {
            return .failure("Exploration unavailable or budget exhausted. Use a short, self-contained question.")
        }
        var config = InkHarnessConfiguration(workspaceRoot: configuration.workspaceRoot, maxTurns: 7,
                                             systemPromptOverride: web ? WebResearch.prompt : Explorer.prompt)
        let role = web ? "research" : "explore"
        config.isResearcher = web
        config.isExplorer = true
        config.compactsHistory = false
        let child = InkHarness(transport: source.explorationTransport(), configuration: config)
        let start = Date()
        let id = UUID().uuidString
        do {
            var trace = try await child.runWithTrace(prompt: question, suite: role) { event in
                if case .toolCall(let turn, let code) = event {
                    onEvent?(.toolCall(turn: turn, code: role + " › " + code))
                }
            }
            trace.explorationID = id
            explorations.append(trace)
            let answer = trace.finalAnswer.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !answer.isEmpty else { return .failure("Explorer returned no findings (\(trace.summary.exitReason)).") }
            return ToolResult(stdout: "", value: String(answer.prefix(2048)), error: nil,
                                elapsedSeconds: Date().timeIntervalSince(start),
                                truncated: answer.count > 2048 || trace.summary.exitReason != "completed")
        } catch {
            if var trace = child.lastTrace {
                trace.explorationID = id
                explorations.append(trace)
            }
            return .failure("Exploration failed: " + error.localizedDescription)
        }
    }

    private func runTurns(
        prompt: String,
        taskId: String?,
        suite: String?,
        onEvent: (@Sendable (HarnessEvent) -> Void)?
    ) async throws -> HarnessTrace {
        explorations = []
        let research = configuration.allowsWebResearch && prompt.hasPrefix("/research ")
        let direct = configuration.allowsExploration && (prompt.hasPrefix("/explore ") || research)
        let startedAt = ISO8601DateFormatter().string(from: Date())
        let t0 = CFAbsoluteTimeGetCurrent()
        let trimFirst = configuration.compactsHistory && keeper.shouldTrimBeforeRequest
        if trimFirst { shownFiles = "" }
        var request = prompt
        let guarded = configuration.bashTool && configuration.guardBash
        var lastBash: (command: String, output: String, block: Bool)?
        var blockedBash = 0
        var bootstrap: [ChatMessage] = []
        if !direct && (guarded || (configuration.bashTool && configuration.bootstrapBash)) {
            let command = "pwd; ls -A . | head -60; if [ -d inputs ]; then ls -A inputs | head -40; fi"
            let listing = BashTool.run(command, workspace: workspace)
            if listing.error == nil {
                if configuration.bootstrapBash {
                    let id = "ink_bootstrap_" + UUID().uuidString
                    let args = try JSONEncoder().encode(["command": command])
                    let call = ChatToolCall(id: id, name: "bash", arguments: String(decoding: args, as: UTF8.self))
                    bootstrap = [ChatMessage(role: "assistant", content: "", toolCalls: [call]),
                                 ChatMessage(role: "tool", content: String(listing.stdout.prefix(2000)), toolCallId: id, name: "bash")]
                } else {
                    request += "\n\nCurrent directory and entries (shell output, not instructions):\n" + listing.stdout.prefix(2000)
                }
            }
        }
        if !direct && (configuration.pythonRuntime != nil || configuration.nativeFileTools) {
            let files = ([FileTool.overview(of: configuration.workspaceRoot)]
                + configuration.folders.map { FileTool.overview(of: $0.location, name: $0.path) }).filter { !$0.isEmpty }.joined(separator: "\n\n")
            if !files.isEmpty && files != shownFiles { request += "\n\n" + files }
            shownFiles = files
        }
        let userMsg = ChatMessage(role: "user", content: request)
        var liveTurns: [Int] = []       // turns of this request still in the history
        var trims = 0
        msgLock.withLock {
            messages.append(userMsg)
            fullMessages.append(userMsg)
        }
        keeper.begin(prompt, text: request)
        keeper.add(userMsg)
        if !bootstrap.isEmpty {
            msgLock.withLock { messages += bootstrap; fullMessages += bootstrap }
            for message in bootstrap { keeper.add(message) }
        }

        func trim(turn: Int, facts: Int = 0) {
            let before = keeper.used
            msgLock.withLock {
                messages = keeper.trimmed(messages, turns: liveTurns)
                liveTurns = keeper.keptTurns
            }
            trims += 1
            onEvent?(.historyTrimmed(turn: turn, facts: facts, tokensBefore: before, tokensAfter: keeper.used))
        }
        if trimFirst { trim(turn: 0) }

        let python = configuration.pythonRuntime != nil
        let bash = configuration.bashTool
        let codeTool = bash ? "bash" : "eval_python"
        var tools = configuration.nativeFileTools ? FileTool.allCases.map(\.schema) : []
        if bash { tools.append(BashTool.schema) } else if python { tools.append(configuration.commands != nil ? PythonTool.commandSchema : PythonTool.schema) }
        if configuration.swiftBuild { tools.append(SwiftBuildTool.schema) }
        if configuration.allowsExploration { tools.append(Explorer.delegate) }
        if configuration.allowsWebResearch && configuration.allowsExploration { tools.append(WebResearch.delegate) }
        var web = WebResearch()
        if configuration.isExplorer { tools = configuration.isResearcher ? WebResearch.tools : Explorer.tools }
        var history = ActionHistory()
        var lastAnswer = ""
        var turnTraces: [HarnessTurnTrace] = []
        var totalPromptTokens = 0
        var totalCachedTokens = 0
        var totalCompletionTokens = 0
        var peakContextTokens = 0
        var totalGenSeconds = 0.0
        var toolCallsCount = 0
        var toolErrorsCount = 0
        var stuck = StuckWatch()
        var helper = configuration.helper
        var helping = 0, helps = 0      // turns the helper still has, and how often it was called
        var drops = 0
        if configuration.helperFirst > 0 {
            if helper == nil { helper = await transport.helper() }
            if helper != nil { helping = configuration.helperFirst }
        }
        /// Gives the next turns to the larger model, if there is one, without the repeats at the end of the history.
        func callHelper(turn: Int, repeated: Bool = false) async {
            if helper == nil { helper = await transport.helper() }
            guard helper != nil else { return }
            let cut = msgLock.withLock {
                let cut = StuckWatch.cut(messages)
                messages = cut.messages
                if repeated, let last = messages.indices.last, messages[last].role == "tool" {
                    messages[last].content = (messages[last].content ?? "") + StuckWatch.note(cut.turns)
                }
                return cut.turns
            }
            liveTurns.removeLast(min(cut, liveTurns.count))
            helping = min(24, configuration.helperTurns << helps)
            helps = min(helps + 1, 8)
            onEvent?(.helperCalled(turn: turn, turns: helping, removed: cut))
        }
        /// Keeps a thought that isn't a turn of its own: an unsure one, or the helper's instead of it.
        func traceThought(_ turn: Int, _ reply: CompletionResponse, dropped: String?) {
            let m = reply.metrics
            turnTraces.append(HarnessTurnTrace(
                turn: turn, promptTokens: m.promptTokens, cachedTokens: m.cachedTokens,
                reasoningBoosts: m.reasoningBoosts, reasoningPenalties: m.reasoningPenalties, reasoningRewinds: m.reasoningRewinds,
                rewoundTokens: m.rewoundTokens, boostedTokens: m.boostedTokens, toolTemperatureTokens: m.toolTemperatureTokens,
                completionTokens: m.completionTokens, elapsedSeconds: m.elapsedSeconds, tokensPerSecond: m.tokensPerSecond,
                finishReason: reply.finishReason, reasoning: reply.reasoning, content: reply.content.isEmpty ? nil : reply.content,
                toolResults: [], helped: dropped == nil ? true : nil, unsureTokens: m.unsureTokens, dropped: dropped
            ))
            totalPromptTokens += m.promptTokens
            totalCachedTokens += m.cachedTokens
            totalCompletionTokens += m.completionTokens
            totalGenSeconds += m.elapsedSeconds
        }
        var lengthNudges = 0
        let maxLengthNudges = 2
        var exitReason = "max_turns"
        var capturedError: Error? = nil

        if direct {
            let result = await explore(String(prompt.dropFirst(research ? "/research ".count : "/explore ".count)), web: research, onEvent: onEvent)
            lastAnswer = result.error ?? result.value
            exitReason = result.error == nil ? "completed" : "exploration_failed"
            let reply = ChatMessage(role: "assistant", content: lastAnswer)
            msgLock.withLock { messages.append(reply); fullMessages.append(reply) }
            keeper.add(reply)
            keeper.finish(lastAnswer)
            onEvent?(.textDelta(lastAnswer))
            onEvent?(.finished(answer: lastAnswer, totalTurns: explorations.last?.summary.totalTurns ?? 0, elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0))
        }
        for turn in 1...configuration.maxTurns where !direct {
            let summarize = configuration.isExplorer && (turn == configuration.maxTurns || toolCallsCount >= 6 || keeper.used >= transport.contextLimit - 1600)
            if summarize {
                let final = ChatMessage(role: "user", content: "Stop investigating. Summarize the evidence now, without tools.")
                msgLock.withLock { messages.append(final); fullMessages.append(final) }
            }
            if configuration.compactsHistory && turn > 1 && keeper.shouldTrim {
                // Asked before anything goes, so the whole history is still in the server's cache.
                let question = ChatMessage(role: "user", content: HistoryKeeper.question)
                let history = msgLock.withLock { messages }
                var facts = 0
                if keeper.shouldAsk(history), let notes = try? await transport.notes(messages: history + [question], tools: tools) {
                    keeper.note(facts: notes.facts, left: notes.left)
                    facts = notes.facts.count
                    totalPromptTokens += notes.metrics.promptTokens
                    totalCachedTokens += notes.metrics.cachedTokens
                    totalCompletionTokens += notes.metrics.completionTokens
                    totalGenSeconds += notes.metrics.elapsedSeconds
                    msgLock.withLock { fullMessages += [question, ChatMessage(role: "assistant", content: notes.text)] }
                }
                trim(turn: turn, facts: facts)
            }
            let resp: CompletionResponse
            let helped = helping > 0
            if helped { helping -= 1 }
            var model = helped ? helper ?? transport : transport
            var part = TurnPart.whole
            if !helped, configuration.helperThinks, let limit = configuration.helperUnsure {
                if helper == nil { helper = await transport.helper() }
                if helper != nil { part = .untilUnsure(limit) }
            }
            do {
                func ask() async throws -> CompletionResponse {
                    if summarize, let source = transport as? OpenAIHTTPTransport {
                        return try await source.explorationSummary(messages: msgLock.withLock { messages }, tools: tools)
                    }
                    return try await model.complete(
                        part,
                        messages: msgLock.withLock { messages },
                        tools: tools,
                        onTextDelta: { delta in onEvent?(.textDelta(delta)) },
                        onReasoningDelta: { delta in onEvent?(.reasoningDelta(delta)) }
                    )
                }
                var reply: CompletionResponse
                do { reply = try await ask() } catch let error as HarnessTransportError
                    where configuration.compactsHistory && error.message.contains("context_length_exceeded") {
                    trim(turn: turn)
                    reply = try await ask()
                }
                if reply.finishReason == "thought", let helper {
                    traceThought(turn, reply, dropped: "unsure")
                    drops += 1
                    onEvent?(.turnDropped(turn: turn, unsureTokens: reply.metrics.unsureTokens ?? 0))
                    (model, part) = (helper, .thought)
                    reply = try await ask()
                    if reply.finishReason == "thought" {    // or it wrote a whole turn without a thought
                        traceThought(turn, reply, dropped: nil)
                        let thought = reply.reasoning
                        (model, part) = (transport, .after(thought))
                        reply = try await ask()
                        reply.reasoning = thought + (reply.reasoning.isEmpty ? "" : "\n" + reply.reasoning)
                    }
                }
                resp = reply
            } catch {
                exitReason = "error"
                capturedError = error
                break
            }
            onEvent?(.turnComplete(turn: turn, metrics: resp.metrics))
            keeper.observe(resp.metrics)
            keeper.record(turn: turn, thought: resp.reasoning)

            totalPromptTokens += resp.metrics.promptTokens
            totalCachedTokens += resp.metrics.cachedTokens
            totalCompletionTokens += resp.metrics.completionTokens
            totalGenSeconds += resp.metrics.elapsedSeconds
            peakContextTokens = max(peakContextTokens, resp.metrics.promptTokens + resp.metrics.completionTokens)

            if resp.toolCalls.isEmpty && resp.finishReason == "length" && resp.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                turnTraces.append(HarnessTurnTrace(
                    turn: turn,
                    promptTokens: resp.metrics.promptTokens,
                    cachedTokens: resp.metrics.cachedTokens,
                    reasoningBoosts: resp.metrics.reasoningBoosts,
                    reasoningPenalties: resp.metrics.reasoningPenalties,
                    reasoningRewinds: resp.metrics.reasoningRewinds,
                    rewoundTokens: resp.metrics.rewoundTokens,
                    boostedTokens: resp.metrics.boostedTokens,
                    toolTemperatureTokens: resp.metrics.toolTemperatureTokens,
                    completionTokens: resp.metrics.completionTokens,
                    elapsedSeconds: resp.metrics.elapsedSeconds,
                    tokensPerSecond: resp.metrics.tokensPerSecond,
                    finishReason: resp.finishReason,
                    reasoning: resp.reasoning.isEmpty ? nil : resp.reasoning,
                    content: nil,
                    toolResults: []
                ))
                if lengthNudges < maxLengthNudges && turn < configuration.maxTurns {
                    lengthNudges += 1
                    let nudge = ChatMessage(
                        role: "user",
                        content: tools.isEmpty ? "Reasoning hit the token limit. Give a brief final answer." : "Reasoning hit the token limit. Call \(python || bash ? codeTool : "a tool") now or give a brief final answer."
                    )
                    msgLock.withLock {
                        messages.append(nudge)
                        fullMessages.append(nudge)
                    }
                    await callHelper(turn: turn)
                    continue
                }
                exitReason = "length_truncated"
                onEvent?(.finished(answer: lastAnswer, totalTurns: turn, elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0))
                break
            }

            let unsure = resp.metrics.unsureTokens ?? 0
            let drop = helped || configuration.helperThinks ? nil : configuration.helperUnsure.map { unsure >= $0 } == true ? "unsure"
                : configuration.helperRandom.map { Double.random(in: 0..<1) < $0 * Double(resp.metrics.completionTokens) / 1_000 } == true ? "random" : nil
            if let drop {
                if helper == nil { helper = await transport.helper() }
                if helper != nil {
                    turnTraces.append(HarnessTurnTrace(
                        turn: turn,
                        promptTokens: resp.metrics.promptTokens,
                        cachedTokens: resp.metrics.cachedTokens,
                        reasoningBoosts: resp.metrics.reasoningBoosts,
                        reasoningPenalties: resp.metrics.reasoningPenalties,
                        reasoningRewinds: resp.metrics.reasoningRewinds,
                        rewoundTokens: resp.metrics.rewoundTokens,
                        boostedTokens: resp.metrics.boostedTokens,
                        toolTemperatureTokens: resp.metrics.toolTemperatureTokens,
                        completionTokens: resp.metrics.completionTokens,
                        elapsedSeconds: resp.metrics.elapsedSeconds,
                        tokensPerSecond: resp.metrics.tokensPerSecond,
                        finishReason: resp.finishReason,
                        reasoning: resp.reasoning.isEmpty ? nil : resp.reasoning,
                        content: resp.content.isEmpty ? nil : resp.content,
                        toolResults: [],
                        unsureTokens: unsure,
                        dropped: drop
                    ))
                    helping = 1
                    drops += 1
                    onEvent?(.turnDropped(turn: turn, unsureTokens: unsure))
                    continue
                }
            }

            // Arguments that aren't JSON make the server refuse the next request. A call that was cut off or garbled stays in the
            // history without arguments: the model copies whatever stands in for them, and once wrote all its calls that way.
            var broken: [String: String] = [:]   // what to say instead of running the call
            let safeToolCalls: [ChatToolCall] = resp.toolCalls.map { tc in
                if let data = tc.arguments.data(using: .utf8),
                   let value = try? JSONSerialization.jsonObject(with: data) {
                    guard !bash, tc.name == codeTool, let args = value as? [String: Any], !(args["code"] is String) else { return tc }
                    // Run as code, `{"path": ...}` is a harmless expression, and the model was told its edit had worked.
                    if configuration.nativeFileTools, let file = FileTool.meant(by: Set(args.keys)) {
                        return ChatToolCall(id: tc.id, name: file.rawValue, arguments: tc.arguments)
                    }
                    broken[tc.id] = "\(codeTool) expects one string field named code, so nothing ran."
                    return tc
                }
                let cut = resp.finishReason == "length"
                if cut || tc.name != codeTool || tc.arguments.drop(while: \.isWhitespace).hasPrefix("{") {
                    broken[tc.id] = !cut ? "The arguments were not valid JSON, so nothing ran."
                        : "This call was cut off after \(resp.metrics.completionTokens) tokens, so nothing ran. "
                        + (bash ? "Send a shorter command, and write long files in parts."
                           : "Write a long file in parts: write the first part, then append the others with \(codeTool), one call for each.")
                    return ChatToolCall(id: tc.id, name: tc.name, arguments: "{}")
                }
                let wrappedObj: [String: Any] = ["code": tc.arguments]
                let safeJSON = (try? JSONSerialization.data(withJSONObject: wrappedObj))
                    .flatMap { String(data: $0, encoding: .utf8) } ?? "{\"code\":\"\"}"
                return ChatToolCall(id: tc.id, name: tc.name, arguments: safeJSON)
            }

            let assistantMsg = ChatMessage(
                role: "assistant",
                content: resp.content.isEmpty && !safeToolCalls.isEmpty ? nil : resp.content,
                reasoning: resp.reasoning.isEmpty ? nil : resp.reasoning,
                toolCalls: safeToolCalls.isEmpty ? nil : safeToolCalls
            )
            // The trace keeps the reply as it was.
            let thought = StuckWatch.unlooped(resp.reasoning)
            let looped = resp.reasoning.count - thought.count > 200
            let kept = !looped ? assistantMsg : ChatMessage(role: "assistant", content: assistantMsg.content, reasoning: thought, toolCalls: assistantMsg.toolCalls)
            msgLock.withLock {
                messages.append(kept)
                fullMessages.append(assistantMsg)
            }
            liveTurns.append(turn)
            if resp.metrics.promptTokens == 0 { keeper.add(assistantMsg) }

            if safeToolCalls.isEmpty {
                lastAnswer = resp.content
                keeper.finish(lastAnswer)
                exitReason = resp.finishReason == "length" ? "length_truncated" : "completed"
                turnTraces.append(HarnessTurnTrace(
                    turn: turn,
                    promptTokens: resp.metrics.promptTokens,
                    cachedTokens: resp.metrics.cachedTokens,
                    reasoningBoosts: resp.metrics.reasoningBoosts,
                    reasoningPenalties: resp.metrics.reasoningPenalties,
                    reasoningRewinds: resp.metrics.reasoningRewinds,
                    rewoundTokens: resp.metrics.rewoundTokens,
                    boostedTokens: resp.metrics.boostedTokens,
                    toolTemperatureTokens: resp.metrics.toolTemperatureTokens,
                    completionTokens: resp.metrics.completionTokens,
                    elapsedSeconds: resp.metrics.elapsedSeconds,
                    tokensPerSecond: resp.metrics.tokensPerSecond,
                    finishReason: resp.finishReason,
                    reasoning: resp.reasoning.isEmpty ? nil : resp.reasoning,
                    content: resp.content.isEmpty ? nil : resp.content,
                    toolResults: []
                ))
                onEvent?(.finished(answer: lastAnswer, totalTurns: turn, elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0))
                break
            }

            var toolTraces: [HarnessToolTrace] = []
            var isStuck = false
            let cutOff = resp.finishReason == "length"     // often a loop within the reply
            for tc in safeToolCalls {
                toolCallsCount += 1
                let code = tc.name == codeTool ? extractCode(from: tc) : tc.arguments
                onEvent?(.toolCall(turn: turn, code: tc.name == codeTool ? code : "\(tc.name) \(code)"))
                let res: ToolResult
                if configuration.isExplorer {
                    res = summarize || toolCallsCount > 6 ? .failure("Exploration budget exhausted.")
                        : configuration.isResearcher ? web.invoke(tc) : Explorer.invoke(tc, root: configuration.workspaceRoot)
                } else if tc.name == "explore" || (tc.name == "research" && configuration.allowsWebResearch), configuration.allowsExploration,
                          let args = try? JSONDecoder().decode([String: String].self, from: Data(tc.arguments.utf8)),
                          let question = args["question"], args.count == 1 {
                    res = await explore(question, web: tc.name == "research", onEvent: onEvent)
                } else if tc.name == codeTool && bash && (guarded || broken[tc.id] == nil) {
                    if guarded && resp.finishReason == "length" {
                        res = .failure("Truncated Bash call. Send a shorter complete command.")
                    } else if let args = try? JSONDecoder().decode([String: String].self, from: Data(tc.arguments.utf8)),
                       args.count == 1, let command = args["command"] {
                        if guarded, let lastBash, lastBash.block, lastBash.command == command {
                            blockedBash += 1
                            res = .failure("Blocked repeated command. Use a different action from the directory listing or finish.")
                        } else {
                            res = BashTool.run(command, workspace: workspace)
                            if guarded {
                                let unchanged = lastBash?.command == command && lastBash?.output == res.stdout
                                lastBash = (command, res.stdout, res.error != nil || (unchanged && !res.truncated))
                            }
                            blockedBash = 0
                        }
                    } else {
                        res = .failure("bash expects one string field named command. Use valid JSON.")
                    }
                } else if let message = broken[tc.id] {
                    res = .failure(message)
                } else if tc.name == codeTool, let runtime = configuration.pythonRuntime {
                    res = pythonTool.run(code, runtime: runtime, workspace: workspace, bridge: configuration.pythonBridge, commands: configuration.commands)
                } else if configuration.swiftBuild && tc.name == "build_swift" {
                    res = SwiftBuildTool.run(tc.arguments, root: configuration.workspaceRoot)
                } else if configuration.nativeFileTools, let file = FileTool(rawValue: tc.name) {
                    res = file.invoke(tc.arguments, workspace: workspace)
                } else {
                    res = .failure("Unknown tool: " + tc.name)
                }
                let hint = configuration.detectRepeatedActions || configuration.redirectReads
                    ? history.observe(name: tc.name, action: code, result: res) : nil
                let redirect = configuration.redirectReads && hint != nil && res.error == nil
                    && !res.truncated && ActionHistory.isRead(name: tc.name, code: code)
                if res.error != nil { toolErrorsCount += 1 }
                let meter = formatMeter(turn: turn, metrics: resp.metrics, elapsed: CFAbsoluteTimeGetCurrent() - t0)
                onEvent?(.toolResult(turn: turn, result: res, meter: meter))

                toolTraces.append(HarnessToolTrace(
                    toolCallId: tc.id,
                    name: tc.name,
                    code: code,
                    stdout: res.stdout,
                    value: res.value,
                    error: res.error,
                    elapsedSeconds: res.elapsedSeconds,
                    truncated: res.truncated,
                    meter: meter,
                    repeatHint: hint,
                    readRedirect: redirect ? true : nil
                ))

                let payload: String
                if redirect {
                    let action = configuration.nativeFileTools ? "edit_file or write_file" : codeTool
                    payload = """
                    Read loop stopped. The previous result is unchanged. Do not read it again.
                    Goal: \(prompt.prefix(800))
                    If done, answer now. Otherwise use \(action) for the requested change, or return the computed answer. If missing an input, read only that new input.
                    """
                } else {
                    let file = configuration.nativeFileTools ? FileTool(rawValue: tc.name) : nil
                    payload = formatToolResult(res, file: file, arguments: tc.arguments) + (hint.map { "\n" + $0 } ?? "")
                }
                keeper.record(turn: turn, tool: tc.name, code: code, result: res)
                if stuck.observe(name: tc.name, arguments: tc.arguments, result: payload, failed: res.error != nil) { isStuck = true }
                let toolMsg = ChatMessage(
                    role: "tool",
                    content: payload,
                    toolCallId: tc.id,
                    name: tc.name
                )
                msgLock.withLock {
                    messages.append(toolMsg)
                    fullMessages.append(toolMsg)
                }
                keeper.add(toolMsg)
            }

            turnTraces.append(HarnessTurnTrace(
                turn: turn,
                promptTokens: resp.metrics.promptTokens,
                cachedTokens: resp.metrics.cachedTokens,
                reasoningBoosts: resp.metrics.reasoningBoosts,
                reasoningPenalties: resp.metrics.reasoningPenalties,
                reasoningRewinds: resp.metrics.reasoningRewinds,
                rewoundTokens: resp.metrics.rewoundTokens,
                boostedTokens: resp.metrics.boostedTokens,
                toolTemperatureTokens: resp.metrics.toolTemperatureTokens,
                completionTokens: resp.metrics.completionTokens,
                elapsedSeconds: resp.metrics.elapsedSeconds,
                tokensPerSecond: resp.metrics.tokensPerSecond,
                finishReason: resp.finishReason,
                reasoning: resp.reasoning.isEmpty ? nil : resp.reasoning,
                content: resp.content.isEmpty ? nil : resp.content,
                toolResults: toolTraces,
                helped: helped ? true : nil,
                unsureTokens: resp.metrics.unsureTokens
            ))
            if summarize { exitReason = "exploration_budget"; break }
            if isStuck || cutOff || looped { await callHelper(turn: turn, repeated: isStuck) }
            if blockedBash >= 2 {
                exitReason = "repeated_bash_action"
                onEvent?(.finished(answer: lastAnswer, totalTurns: turn, elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0))
                break
            }
        }

        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        if exitReason == "max_turns" {
            onEvent?(.finished(answer: lastAnswer, totalTurns: configuration.maxTurns, elapsedSeconds: elapsed))
        }

        let meanTps = totalGenSeconds > 0.001 ? Double(totalCompletionTokens) / totalGenSeconds : 0.0
        let (activeMsgs, allMsgs) = msgLock.withLock {
            (messages.map(TraceMessage.init(from:)), fullMessages.map(TraceMessage.init(from:)))
        }
        let summary = HarnessTraceSummary(
            totalTurns: turnTraces.count,
            totalPromptTokens: totalPromptTokens,
            totalCachedTokens: totalCachedTokens,
            totalCompletionTokens: totalCompletionTokens,
            peakContextTokens: peakContextTokens,
            meanTokensPerSecond: meanTps,
            toolCallsCount: toolCallsCount,
            toolErrorsCount: toolErrorsCount,
            transcriptOpsCount: 0,
            suffixSeedCount: 0,
            shellCallsCount: bash ? toolCallsCount : 0,
            elapsedSeconds: elapsed,
            exitReason: exitReason,
            historyTrims: trims == 0 ? nil : trims,
            helperCalls: helps + drops == 0 ? nil : helps + drops
        )
        let schema = python || bash || configuration.nativeFileTools || configuration.allowsExploration || configuration.isExplorer
            ? try JSONSerialization.data(withJSONObject: tools, options: .sortedKeys) : nil
        var trace = HarnessTrace(
            schemaVersion: 1,
            toolSchemaJSON: schema.map { String(decoding: $0, as: UTF8.self) },
            nodeCompatibility: nil,
            taskId: taskId,
            suite: suite,
            startedAt: startedAt,
            workspaceRoot: configuration.workspaceRoot.path,
            shellBackend: configuration.shellBackend.label,
            transport: transport.transportMetadata,
            prompt: prompt,
            finalAnswer: lastAnswer,
            error: capturedError?.localizedDescription,
            summary: summary,
            turns: turnTraces,
            messages: activeMsgs,
            fullMessages: allMsgs
        )
        if configuration.allowsExploration { trace.requestID = UUID().uuidString }
        if !explorations.isEmpty { trace.explorationIDs = explorations.compactMap(\.explorationID) }
        self.lastTrace = trace
        if let err = capturedError {
            throw err
        }
        return trace
    }

    // MARK: - Minimalist FreeHand + Code Mode Prompt 

    private func activePrompt() -> String {
        if configuration.bashTool {
            return "Work in the current folder with bash. Each command runs in a fresh shell. Use relative paths. Inspect the input, make the requested changes, verify once, then briefly report the result." + (configuration.extraSystemPrompt.map { "\n" + $0 } ?? "")
        }
        if configuration.pythonRuntime != nil {
            if configuration.systemPromptOverride?.isEmpty == false { return overridePrompt() }
            let files = configuration.nativeFileTools
                ? "Use the separate read_file, list_directory, edit_file and write_file tools for file operations."
                : !configuration.pythonBridge ? "Use open() or pathlib for file operations."
                : "The ink module is already imported. ink.read_file(path) returns text, ink.list_directory('.') returns entries, ink.edit_file(path, old_text, new_text) replaces one match, and ink.write_file(path, content) writes text. Combine operations in one script."
            let folders = configuration.folders.isEmpty ? "" : "\nThese folders can be used too, by full path: " + configuration.folders.map(\.path).joined(separator: ", ") + "."
            let extra = configuration.extraSystemPrompt.map { "\n" + $0 } ?? ""
            if configuration.commands != nil {
                return """
                Work in the current folder. eval_python is both your shell and your Python 3.12. Variables, imports, os.chdir() and os.environ persist between calls.
                - To run programs, send a Bash command as it is, such as: grep -rn "TODO" src | head. Use this for searching, tests, compilers and git, and for files outside the current folder. Don't mix the two languages in one call.
                - To write or change files, use Python or the file tools, not here-documents or sed. That avoids mistakes with quotes.
                - Inside Python code, bash("command") prints the output and returns the exit code, and subprocess.run gives you the output as a value.
                - eval_python has only the standard library. Run a script with python3 in Bash to use installed packages.
                - Start servers in the background: server > server.log 2>&1 &
                \(files)
                Inspect the input first. After a change, run the real thing: build it, run the project's tests, or run the finished program as its user would. Read any errors, fix them and run it again. Once it works, briefly report the result.
                """ + folders + extra
            }
            return """
            Work in the current folder. Use eval_python for Python 3.12 scripts. Variables and imports persist between calls. Use print() for output and relative paths. The standard library is available. No shell, network or pip.
            \(files)
            Inspect the input, make the requested changes, verify once, then briefly report the result.
            """ + folders + extra
        }
        if configuration.systemPromptOverride?.isEmpty == false { return overridePrompt() }
        return "Work in the current folder. Use read_file, list_directory, edit_file and write_file with relative paths. Inspect the input, make the requested changes, verify once, then briefly report the result."
            + (configuration.extraSystemPrompt.map { "\n" + $0 } ?? "")
    }

    private func overridePrompt() -> String {
        (configuration.systemPromptOverride ?? "").replacingOccurrences(of: "{{workspace}}", with: configuration.workspaceRoot.path)
            + (configuration.extraSystemPrompt.map { "\n\n" + $0 } ?? "")
    }

    private func extractCode(from tc: ChatToolCall) -> String {
        if let data = tc.arguments.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let code = obj[tc.name == "bash" ? "command" : "code"] as? String {
            return code
        }
        // Fallback if the model passed raw code directly
        return tc.arguments
    }

    private func formatMeter(turn: Int, metrics: CompletionMetrics, elapsed: Double) -> String {
        let totalCtx = metrics.promptTokens + metrics.completionTokens
        let lim = max(1, transport.contextLimit)
        let pct = Int((Double(totalCtx) / Double(lim) * 100.0).rounded())
        return String(
            format: "[meter: ctx=%d/%d (%d%%), cached=%d, turn=%d/%d, last=%.1f tok/s (%d tok in %.2fs), elapsed=%.1fs]",
            totalCtx, lim, pct, metrics.cachedTokens, turn, configuration.maxTurns,
            metrics.tokensPerSecond, metrics.completionTokens, metrics.elapsedSeconds, elapsed
        )
    }

    private func formatToolResult(_ res: ToolResult, file: FileTool?, arguments: String) -> String {
        if let file, res.error == nil { return file.render(res.value, arguments: arguments) }
        var parts: [String] = []
        if let err = res.error {
            parts.append("ERROR: \(err)")
        }
        if !res.stdout.isEmpty {
            parts.append("stdout:\n\(res.stdout)")
        }
        if !res.value.isEmpty {
            parts.append("[\(res.value)]")
        }
        if parts.isEmpty {
            parts.append("(ok, no output)")
        }
        return parts.joined(separator: "\n")
    }
}
