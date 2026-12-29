import Foundation
import InkServer

public enum HarnessEvent: Sendable {
    case textDelta(String)
    case reasoningDelta(String)
    case toolCall(turn: Int, code: String)
    case toolResult(turn: Int, result: JSEvalResult, meter: String)
    case turnComplete(turn: Int, metrics: CompletionMetrics)
    case historyTrimmed(turn: Int, facts: Int, tokensBefore: Int, tokensAfter: Int)
    case finished(answer: String, totalTurns: Int, elapsedSeconds: Double)
}

public struct InkHarnessConfiguration: Sendable {
    /// Compact file-tool profile for Neo. Pass as systemPromptOverride.
    public static let neoFilePrompt = String(decoding: PackageResources.neo_prompt_txt, as: UTF8.self)

    public var nodeCompatibility: Bool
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
    public var allowExec: Bool
    public var shellBackend: ShellBackend
    public var maxTurns: Int
    public var evalTimeoutSeconds: Double
    public var maxOutputChars: Int
    /// Trims the history of long sessions before it fills the context.
    public var compactsHistory = true
    public var systemPromptOverride: String?
    public var extraSystemPrompt: String?
    public var customCapabilities: [InkCapability]

    public static func canNamePythonRoot(_ path: String) -> Bool { PythonTool.canName(path) }

    public init(
        workspaceRoot: URL = URL(fileURLWithPath: FileManager.default.currentDirectoryPath),
        allowExec: Bool = false,
        shellBackend: ShellBackend = .local,
        maxTurns: Int = 24,
        evalTimeoutSeconds: Double? = nil,
        maxOutputChars: Int = 8_192,
        systemPromptOverride: String? = nil,
        extraSystemPrompt: String? = nil,
        customCapabilities: [InkCapability] = [],
        nodeCompatibility: Bool = false,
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
            self.allowExec = true
            self.evalTimeoutSeconds = evalTimeoutSeconds ?? 90.0
        } else {
            self.allowExec = allowExec
            self.evalTimeoutSeconds = evalTimeoutSeconds ?? 10.0
        }
        self.shellBackend = shellBackend
        self.maxTurns = maxTurns
        self.maxOutputChars = maxOutputChars
        self.systemPromptOverride = systemPromptOverride
        self.extraSystemPrompt = extraSystemPrompt
        self.customCapabilities = customCapabilities
        self.nodeCompatibility = nodeCompatibility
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
/// with locked-down macOS JavaScriptCore Code Mode and live Suffix Tree seeding.
public final class InkHarness: TranscriptBackend, @unchecked Sendable {
    public let transport: InkHarnessTransport
    public let configuration: InkHarnessConfiguration
    public private(set) var messages: [ChatMessage] = []
    public private(set) var fullMessages: [ChatMessage] = []
    public private(set) var lastTrace: HarnessTrace?
    private var shownFiles = ""   // the file list last sent with a request
    private var keeper: HistoryKeeper
    private let pythonTool = PythonTool()
    private var sandbox: JSSandbox!
    private let msgLock = NSLock()
    private var sessionStart: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()

    public init(transport: InkHarnessTransport, configuration: InkHarnessConfiguration = InkHarnessConfiguration()) {
        self.transport = transport
        self.configuration = configuration
        self.keeper = HistoryKeeper(limit: transport.contextLimit)
        self.sandbox = JSSandbox(
            workspaceRoot: configuration.workspaceRoot,
            allowExec: configuration.allowExec,
            shellBackend: configuration.shellBackend,
            maxOutputChars: configuration.maxOutputChars,
            defaultTimeoutSeconds: configuration.evalTimeoutSeconds,
            transcript: self,
            suffix: transport.makeSuffixBackend(),
            nodeCompatibility: configuration.nodeCompatibility,
            customCapabilities: configuration.customCapabilities
        )
        if configuration.pythonRuntime != nil { sandbox.guestRoot = configuration.pythonRoot }
        sandbox.folders = configuration.folders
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

    /// Resets conversation history (keeping the system prompt and a fresh JS sandbox).
    public func reset() {
        pythonTool.reset()
        let sys = ChatMessage(role: "system", content: activePrompt())
        msgLock.lock()
        messages = [sys]
        fullMessages = [sys]
        msgLock.unlock()
        lastTrace = nil
        shownFiles = ""
        keeper = HistoryKeeper(limit: transport.contextLimit)
        sandbox = JSSandbox(
            workspaceRoot: configuration.workspaceRoot,
            allowExec: configuration.allowExec,
            shellBackend: configuration.shellBackend,
            maxOutputChars: configuration.maxOutputChars,
            defaultTimeoutSeconds: configuration.evalTimeoutSeconds,
            transcript: self,
            suffix: transport.makeSuffixBackend(),
            nodeCompatibility: configuration.nodeCompatibility,
            customCapabilities: configuration.customCapabilities
        )
        if configuration.pythonRuntime != nil { sandbox.guestRoot = configuration.pythonRoot }
        sandbox.folders = configuration.folders
        sessionStart = CFAbsoluteTimeGetCurrent()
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

    private func runTurns(
        prompt: String,
        taskId: String?,
        suite: String?,
        onEvent: (@Sendable (HarnessEvent) -> Void)?
    ) async throws -> HarnessTrace {
        let startedAt = ISO8601DateFormatter().string(from: Date())
        let t0 = CFAbsoluteTimeGetCurrent()
        let trimFirst = configuration.compactsHistory && keeper.shouldTrimBeforeRequest
        if trimFirst { shownFiles = "" }
        var request = prompt
        let guarded = configuration.bashTool && configuration.guardBash
        var lastBash: (command: String, output: String, block: Bool)?
        var blockedBash = 0
        var bootstrap: [ChatMessage] = []
        if guarded || (configuration.bashTool && configuration.bootstrapBash) {
            let command = "pwd; ls -A . | head -60; if [ -d inputs ]; then ls -A inputs | head -40; fi"
            let listing = BashTool.run(command, sandbox: sandbox)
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
        if configuration.pythonRuntime != nil || configuration.nativeFileTools {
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
        let codeTool = bash ? "bash" : python ? "eval_python" : "eval_js"
        var tools = (configuration.nativeFileTools ? FileTool.allCases.map { $0.schema } : []) + [bash ? BashTool.schema : python ? (configuration.commands != nil ? PythonTool.commandSchema : PythonTool.schema) : Self.evalJSToolSchema()]
        if configuration.swiftBuild { tools.append(SwiftBuildTool.schema) }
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
        var lengthNudges = 0
        let maxLengthNudges = 2
        var exitReason = "max_turns"
        var capturedError: Error? = nil

        for turn in 1...configuration.maxTurns {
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
            do {
                func ask() async throws -> CompletionResponse {
                    try await transport.complete(
                        messages: msgLock.withLock { messages },
                        tools: tools,
                        onTextDelta: { delta in onEvent?(.textDelta(delta)) },
                        onReasoningDelta: { delta in onEvent?(.reasoningDelta(delta)) }
                    )
                }
                do { resp = try await ask() } catch let error as HarnessTransportError
                    where configuration.compactsHistory && error.message.contains("context_length_exceeded") {
                    trim(turn: turn)
                    resp = try await ask()
                }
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
                        content: (python || bash) ? "Reasoning hit the token limit. Call \(codeTool) now or give a brief final answer." : "Your previous response hit the token limit during reasoning before calling `eval_js` or answering. Keep reasoning very brief, prune stale turns via `transcript.replace`/`transcript.prune` if context is high, and immediately emit your next `eval_js` tool call or final answer."
                    )
                    msgLock.withLock {
                        messages.append(nudge)
                        fullMessages.append(nudge)
                    }
                    continue
                }
                exitReason = "length_truncated"
                onEvent?(.finished(answer: lastAnswer, totalTurns: turn, elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0))
                break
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
            msgLock.withLock {
                messages.append(assistantMsg)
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
            for tc in safeToolCalls {
                toolCallsCount += 1
                let code = tc.name == codeTool ? extractCode(from: tc) : tc.arguments
                onEvent?(.toolCall(turn: turn, code: tc.name == codeTool ? code : "\(tc.name) \(code)"))
                let res: JSEvalResult
                if tc.name == codeTool && bash && (guarded || broken[tc.id] == nil) {
                    if guarded && resp.finishReason == "length" {
                        res = .failure("Truncated Bash call. Send a shorter complete command.")
                    } else if let args = try? JSONDecoder().decode([String: String].self, from: Data(tc.arguments.utf8)),
                       args.count == 1, let command = args["command"] {
                        if guarded, let lastBash, lastBash.block, lastBash.command == command {
                            blockedBash += 1
                            res = .failure("Blocked repeated command. Use a different action from the directory listing or finish.")
                        } else {
                            res = BashTool.run(command, sandbox: sandbox)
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
                    res = pythonTool.run(code, runtime: runtime, sandbox: sandbox, bridge: configuration.pythonBridge, commands: configuration.commands)
                } else if tc.name == codeTool {
                    res = sandbox.evaluate(code)
                } else if configuration.swiftBuild && tc.name == "build_swift" {
                    res = SwiftBuildTool.run(tc.arguments, root: configuration.workspaceRoot)
                } else if configuration.nativeFileTools, let file = FileTool(rawValue: tc.name) {
                    res = file.invoke(tc.arguments, sandbox: sandbox)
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
                    let action = configuration.nativeFileTools ? "edit_file or write_file" : "fs.edit or fs.write"
                    payload = """
                    Read loop stopped. The previous result is unchanged. Do not read it again.
                    Goal: \(prompt.prefix(800))
                    If done, answer now. Otherwise use \(action) for the requested change, or return the computed answer. If missing an input, read only that new input. \(python ? "" : "Only the first JavaScript return runs.")
                    """ + (showsMeter ? "\n" + meter : "")
                } else {
                    let file = configuration.nativeFileTools ? FileTool(rawValue: tc.name) : nil
                    payload = formatToolResult(res, meter: meter, file: file, arguments: tc.arguments) + (hint.map { "\n" + $0 } ?? "")
                }
                keeper.record(turn: turn, tool: tc.name, code: code, result: res)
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
                toolResults: toolTraces
            ))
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

        let telem = sandbox.telemetrySnapshot()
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
            transcriptOpsCount: telem.transcriptOpsCount,
            suffixSeedCount: telem.suffixSeedCount,
            shellCallsCount: telem.shellCallsCount,
            elapsedSeconds: elapsed,
            exitReason: exitReason,
            historyTrims: trims == 0 ? nil : trims
        )
        let schema = python || bash || configuration.nativeFileTools
            ? try JSONSerialization.data(withJSONObject: tools, options: .sortedKeys) : nil
        let trace = HarnessTrace(
            schemaVersion: 1,
            toolSchemaJSON: schema.map { String(decoding: $0, as: UTF8.self) },
            nodeCompatibility: configuration.nodeCompatibility,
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
        self.lastTrace = trace
        if let err = capturedError {
            throw err
        }
        return trace
    }

    // MARK: - Minimalist FreeHand + Code Mode Prompt (~175 words, autoresearch-optimized)

    private func activePrompt() -> String {
        if configuration.bashTool {
            return "Work in the current folder with bash. Each command runs in a fresh shell. Use relative paths. Inspect the input, make the requested changes, verify once, then briefly report the result." + (configuration.extraSystemPrompt.map { "\n" + $0 } ?? "")
        }
        if configuration.pythonRuntime != nil {
            if let override = configuration.systemPromptOverride, override != InkHarnessConfiguration.neoFilePrompt {
                return buildSystemPrompt()
            }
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
        guard configuration.nativeFileTools else { return buildSystemPrompt() }
        let instructions = "Prefer read_file, list_directory, edit_file and write_file for file operations. Use eval_js for computation. Use relative paths. Verify changes once, then finish."
        if let override = configuration.systemPromptOverride {
            // Keep the working JavaScript examples when offering direct tools.
            guard override == InkHarnessConfiguration.neoFilePrompt else { return buildSystemPrompt() }
            let mixed = override.replacingOccurrences(of: "with eval_js,", with: "with the available tools,")
            return mixed + "\n" + instructions + (configuration.extraSystemPrompt.map { "\n" + $0 } ?? "")
        }
        return buildSystemPrompt() + "\n" + instructions
    }

    private func buildSystemPrompt() -> String {
        if let override = configuration.systemPromptOverride, !override.isEmpty {
            let expanded = override
                .replacingOccurrences(of: "{{workspace}}", with: configuration.workspaceRoot.path)
            if let extra = configuration.extraSystemPrompt, !extra.isEmpty {
                return expanded + "\n\n" + extra
            }
            return expanded
        }
        var lines: [String] = [
            "You are a coding and automation assistant in workspace: \(configuration.workspaceRoot.path).",
            "Tool: `eval_js({ code })` — runs synchronous JavaScript in a sandboxed JavaScriptCore VM (all globals are synchronous; do not use `.then`/Promises).",
            "Batch related searches, reads, or edits in one call and return only concise slices. Always use JS backtick template literals (`...`) for multiline strings or shell commands—never put raw newlines inside `'...'` or `\"...\"`. Store cross-turn data on `state`.",
            "",
            "Globals:",
            "- `fs`: `read(path, startLine?, endLine?) -> {content, totalLines}`, `write(path, content)`, `edit(path, oldText, newText, replaceAll?)`, `list(dir?)`, `stat(path)`, `remove(path)` (jailed to workspace).",
            "- `search`: `glob(pattern) -> string[]`, `grep(pattern, pathOrGlob?, maxResults?) -> [{file, line, text}]`.",
            "- `transcript`: `list()`, `get(i)`, `replace(i, summary)`, `prune(indices)` — compress stale outputs when `ctx` grows (indices 0–1 are protected).",
            "- `suffix`: `seed(pathsOrText)`, `stats()` — index key files you are editing.",
            "- `state`, `console`."
        ]
        if configuration.allowExec {
            switch configuration.shellBackend {
            case .local:
                lines.append("- `sh`: `run(command, timeoutSec?) -> {exitCode, stdout, stderr}` (workspace shell).")
            case .appleContainer(_, let workdir, _, _, _):
                lines.append("- `sh`: `run(command, timeoutSec?) -> {exitCode, stdout, stderr}` (Linux container at `\(workdir)`; `fs`/`search` map `\(workdir)` to workspace).")
            }
        }
        for cap in configuration.customCapabilities {
            lines.append("- `\(cap.name)`: \(cap.summary)")
        }
        lines.append("")
        lines.append("Keep reasoning brief and move quickly from reading to editing and running tests. After each tool result, `[meter: ...]` reports `ctx` and `tok/s`.")
        if let extra = configuration.extraSystemPrompt, !extra.isEmpty {
            lines.append("")
            lines.append(extra)
        }
        return lines.joined(separator: "\n")
    }

    private static func evalJSToolSchema() -> [String: Any] {
        [
            "type": "function",
            "function": [
                "name": "eval_js",
                "description": "Execute JavaScript in the persistent workspace sandbox with fs, search, transcript, and suffix globals. Return a value or use console.log.",
                "parameters": [
                    "type": "object",
                    "properties": [
                        "code": [
                            "type": "string",
                            "description": "JavaScript code to execute. Top-level `return` is supported."
                        ]
                    ],
                    "required": ["code"]
                ]
            ]
        ]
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

    /// Only the JavaScript prompt tells the model to watch `ctx`. Elsewhere the line would just be 50 more tokens to read.
    private var showsMeter: Bool {
        configuration.pythonRuntime == nil && !configuration.bashTool && !configuration.nativeFileTools
    }

    private func formatToolResult(_ res: JSEvalResult, meter: String, file: FileTool?, arguments: String) -> String {
        if let file, res.error == nil { return file.render(res.value, arguments: arguments) }
        var parts: [String] = []
        if let err = res.error {
            parts.append("ERROR: \(err)")
        }
        if !res.stdout.isEmpty {
            parts.append("stdout:\n\(res.stdout)")
        }
        if !res.value.isEmpty {
            parts.append(configuration.pythonRuntime == nil ? "return:\n\(res.value)" : "[\(res.value)]")
        }
        if parts.isEmpty {
            parts.append(configuration.pythonRuntime == nil && !configuration.bashTool ? "(ok, undefined)" : "(ok, no output)")
        }
        if showsMeter { parts.append(meter) }
        return parts.joined(separator: "\n")
    }

    // MARK: - TranscriptBackend (FreeHand self-managed memory)

    public func listEntries() -> [[String: Any]] {
        msgLock.lock()
        defer { msgLock.unlock() }
        return messages.enumerated().map { idx, m in
            let txt = m.content ?? (m.toolCalls?.map { "\($0.name)(\($0.arguments.prefix(80)))" }.joined(separator: ", ") ?? "")
            let preview = String(txt.prefix(120)).replacingOccurrences(of: "\n", with: " ")
            return ["index": idx, "role": m.role, "chars": txt.count, "preview": preview]
        }
    }

    public func getEntry(index: Int) -> [String: Any] {
        msgLock.lock()
        defer { msgLock.unlock() }
        guard index >= 0 && index < messages.count else { return ["error": "index out of range"] }
        let m = messages[index]
        return ["index": index, "role": m.role, "content": m.content ?? ""]
    }

    public func replaceEntry(index: Int, summary: String) -> [String: Any] {
        msgLock.lock()
        defer { msgLock.unlock() }
        // Protect index 0 (system prompt) and index 1 (initial user task prompt) from accidental loss.
        guard index > 1 && index < messages.count else {
            return ["ok": false, "error": "cannot replace system prompt, initial task prompt (index 0–1), or out-of-range index"]
        }
        let oldLen = messages[index].content?.count ?? 0
        messages[index].content = summary
        return ["ok": true, "savedChars": oldLen - summary.count]
    }

    public func pruneEntries(indices: [Int]) -> [String: Any] {
        msgLock.lock()
        defer { msgLock.unlock() }
        let unique = Set(indices.filter { $0 > 1 && $0 < messages.count })
        if unique.isEmpty { return ["pruned": 0] }
        messages = messages.enumerated().compactMap { unique.contains($0.offset) ? nil : $0.element }
        return ["pruned": unique.count, "remaining": messages.count]
    }
}
