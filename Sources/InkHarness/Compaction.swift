import Foundation

/// Decides when a session's history should shrink, and what replaces the removed part.
///
/// Rewriting history makes the server read everything after the change again, so trims are rare and deep. They happen once the
/// context is nearly full or replies have slowed down. Until then the model hears nothing about it.
///
/// Just before old tool results go, the model is asked for the facts it still needs. Its own thoughts hold few of them, and
/// it doesn't trim by itself when told to (0 of 24 times in a tool result, 4 of 12 as a message).
struct HistoryKeeper {
    static let question = "Older tool results will now be cleared to save space. Write down every fact from them that this task still needs, one short line each, and what is left to do."
    static let resume = "Older tool results are cleared. Continue the task."

    /// Text sizes are only needed until the server reports real token counts. Code is about 3.3 characters a token.
    static func tokens(_ characters: Int) -> Int { characters / 3 }

    static func size(_ m: ChatMessage) -> Int {
        (m.content?.count ?? 0) + (m.reasoning?.count ?? 0)
            + (m.toolCalls ?? []).reduce(0) { $0 + $1.name.count + $1.arguments.count + 20 }
    }

    // MARK: When

    let limit: Int
    private(set) var used = 0               // tokens in the context, as far as known
    private var notesInHistory: String?
    private(set) var keptTurns: [Int] = []  // turn numbers of the assistant messages the last trim kept
    private var speeds: [Double] = []       // reply speeds, tok/s: the session's first three, then those since the last trim
    private var slowSpeed: Double?          // speed at the last trim for slow replies
    /// Off when several sessions share a server: then replies are slow because of the others.
    private let watchesSpeed = ProcessInfo.processInfo.environment["INK_TRIM_SLOW"] != "0"

    init(limit: Int) { self.limit = max(512, limit) }

    /// Past this there may be no room for the next tool result and reply.
    var isFull: Bool { used >= limit - min(max(limit * 15 / 100, 2048), limit / 3) }

    /// Replies slow down as the history grows: on a MacBook Neo, 21 tok/s at 600 tokens and 13 at 16,000.
    var isSlow: Bool {
        guard watchesSpeed, used >= 6000, speeds.count >= 6 else { return false }
        // If the last such trim didn't help, something else is slowing the replies, and another trim would only cost more.
        if let slowSpeed, Self.mean(speeds[3..<6]) < 1.25 * slowSpeed { return false }
        return Self.mean(speeds.suffix(3)) < 0.65 * Self.mean(speeds.prefix(3))
    }
    private static func mean(_ s: ArraySlice<Double>) -> Double { s.reduce(0, +) / Double(s.count) }

    var shouldTrim: Bool { isFull || isSlow }

    /// Between requests nothing is in progress, so trimming loses less than it would soon after. It still costs about 20 s of
    /// reading on a MacBook Neo, so not much earlier.
    var shouldTrimBeforeRequest: Bool { used >= min(limit * 7 / 10, limit - 4096) || isSlow }

    mutating func observe(_ m: CompletionMetrics) {
        // Some servers don't report usage. Then the estimates from `add` have to do.
        if m.promptTokens > 0 { used = m.promptTokens + m.completionTokens }
        if m.completionTokens >= 24, let s = m.replySeconds, s > 0 { speeds.append(Double(m.completionTokens) / s) }
    }

    mutating func add(_ m: ChatMessage) { used += Self.tokens(Self.size(m)) }

    // MARK: What

    private struct Request {
        let prompt: String      // what the user wrote
        let text: String        // with the file list
        var answer: String?
        var steps: [Step] = []
        var facts: [String] = []
        var left = ""
        /// The notes as the model's own message.
        var notes: String { (facts.map { "- " + $0 } + (left.isEmpty ? [] : ["Left to do: " + left])).joined(separator: "\n") }
    }
    private struct Step {
        let turn: Int
        let line: String
        var thought = ""
    }
    private var requests: [Request] = []

    private static func short(_ s: String, _ n: Int) -> String {
        let flat = s.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return flat.count <= n ? flat : flat.prefix(n) + "..."
    }

    mutating func begin(_ prompt: String, text: String) { requests.append(Request(prompt: prompt, text: text)) }
    mutating func finish(_ answer: String) { if !requests.isEmpty { requests[requests.count - 1].answer = answer } }

    mutating func record(turn: Int, thought: String) {
        guard thought.count > 12, !requests.isEmpty else { return }
        // A thought is mostly about the result just seen. Kept apart from that step, the model credits it to the next one.
        let r = requests.count - 1, thought = Self.short(thought, 400)
        let seen = requests[r].steps.lastIndex { $0.turn == turn - 1 }
        if let seen { requests[r].steps[seen].thought = thought }
        else { requests[r].steps.append(Step(turn: turn, line: "Thought", thought: thought)) }
    }

    mutating func record(turn: Int, tool: String, code: String, result: JSEvalResult) {
        let path = (try? JSONDecoder().decode([String: String].self, from: Data(code.utf8)))?["path"] ?? ""
        let failed = result.error.map { " failed: " + Self.short($0, 160) }
        switch FileTool(rawValue: tool) {
        case .list: return
        case .read: append(turn, "Read \(path)" + (failed ?? ""))
        case .edit: append(turn, "Edited \(path)" + (failed ?? ""))
        case .write: append(turn, "Wrote \(path)" + (failed ?? ""))
        case nil:
            append(turn, "Ran `\(Self.short(code, 120))`" + (failed ?? ""))
        }
    }

    private mutating func append(_ turn: Int, _ line: String) {
        guard !requests.isEmpty else { return }
        if requests[requests.count - 1].steps.last?.line != line { requests[requests.count - 1].steps.append(Step(turn: turn, line: line)) }
    }

    /// A shorter history. Earlier steps of the current request stay as calls with the thoughts about them, without their
    /// results. The oldest become a list if they don't fit. Of earlier requests, only the question and the answer stay.
    /// `turns` are the turn numbers of the assistant messages after the current request.
    mutating func trimmed(_ messages: [ChatMessage], turns: [Int]) -> [ChatMessage] {
        guard let system = messages.first, let text = requests.last?.text, let at = start(messages) else { return messages }
        if isSlow { slowSpeed = Self.mean(speeds.suffix(3)) }

        var groups: [Group] = []
        let steps = messages[(at + 1)...].filter { !isNote($0) }
        let unknown = steps.count { $0.role == "assistant" } - turns.count
        for m in steps {
            if m.role == "assistant" {
                let i = groups.count - unknown          // counted from the end
                groups.append(Group(turn: turns.indices.contains(i) ? turns[i] : 0))
            }
            if !groups.isEmpty { groups[groups.count - 1].messages.append(m) }
        }

        // The latest turns stay whole, always including the last one, whose results the model hasn't seen yet.
        let recent = min(limit * 15 / 100, 1500)
        var kept: [Group] = [], size = 0
        while let last = groups.last, kept.isEmpty || size + last.tokens <= recent {
            var group = last
            if kept.isEmpty && group.tokens > recent * 3 / 2 {
                let results = group.messages.count { $0.role == "tool" }
                group.shorten(results: 4 * recent / max(1, results), marker: "\n... [cut to save space]")
            }
            kept.insert(group, at: 0)
            size += group.tokens
            groups.removeLast()
        }

        var notes: [ChatMessage] = []
        if let current = requests.last, !current.notes.isEmpty {
            notes = [ChatMessage(role: "user", content: Self.question), ChatMessage(role: "assistant", content: current.notes),
                     ChatMessage(role: "user", content: Self.resume)]
        }
        // Before them, turns without their results, as far as there is room. Less than half the context is filled again, or the
        // next trim would follow a step or two later.
        let fixed = 600 + Self.tokens(([system, messages[at]] + notes).reduce(0) { $0 + Self.size($1) }) + size
        var room = max(limit / 12, min(limit / 4, 4000, limit * 45 / 100 - fixed))
        let reserved = requests.count > 1 ? room / 3 : 0
        var cleared = 0
        while var group = groups.last {
            group.clear()
            if room - group.tokens < reserved { break }
            room -= group.tokens
            kept.insert(group, at: 0)
            cleared += 1
            groups.removeLast()
        }
        // Earlier requests go in one message that says they are done. As separate questions and answers, without the steps
        // between, the model took one of them for the current request 14 times in 92.
        var past: [ChatMessage] = []
        if requests.count > 1 {
            let space = room * 3, share = max(80, min(1400, space / (requests.count - 1) - 14))   // the same for each
            let lines = requests.dropLast().map { r in
                let asked = Self.short(r.prompt, share * 2 / 5)
                return asked + "\n  Answer: " + (r.answer.map { Self.short($0, share - asked.count) } ?? "not finished")
            }
            past = [ChatMessage(role: "user", content: "Here is what we did so far. Everything in it is finished.\n" + Self.fit(lines, space).joined(separator: "\n")),
                    ChatMessage(role: "assistant", content: "Understood. What is next?")]
        }

        var request = messages[at]
        request.content = text + summary(before: kept.first?.turn ?? Int.max)
        // The notes come right before the latest turns, where the model looks first.
        let result = [system] + past + [request] + kept.prefix(cleared).flatMap(\.messages) + notes + kept.dropFirst(cleared).flatMap(\.messages)
        notesInHistory = notes.isEmpty ? nil : notes[1].content
        used = 600 + Self.tokens(result.reduce(0) { $0 + Self.size($1) })   // 600: tool definitions
        keptTurns = kept.map(\.turn)
        speeds = Array(speeds.prefix(3))
        return result
    }

    /// Where the current request is. Found by its text, since JavaScript code can remove messages itself.
    private func start(_ messages: [ChatMessage]) -> Int? {
        guard let text = requests.last?.text else { return nil }
        return messages.lastIndex { $0.role == "user" && $0.content?.hasPrefix(text) == true }
    }

    private func isNote(_ m: ChatMessage) -> Bool {
        m.content == Self.question || m.content == Self.resume || (m.role == "assistant" && notesInHistory != nil && m.content == notesInHistory)
    }

    /// Whether a trim would clear results that the model may still need.
    func shouldAsk(_ messages: [ChatMessage]) -> Bool {
        guard let at = start(messages) else { return false }
        return messages[(at + 1)...].count { $0.role == "tool" && ($0.content?.count ?? 0) > 200 } > 1
    }

    /// Adds the model's notes to those of earlier trims.
    mutating func note(facts: [String], left: String) {
        guard !requests.isEmpty else { return }
        let r = requests.count - 1
        // Facts often read "file: what it says". A new one replaces the older one about the same thing.
        func topic(_ fact: String) -> Substring { fact.prefix { $0 != ":" } }
        let facts = facts.map { Self.short($0, 300) }.filter { !$0.isEmpty }
        let topics = Set(facts.map(topic))
        requests[r].facts.removeAll { topics.contains(topic($0)) }
        requests[r].facts += facts
        requests[r].left = Self.short(left, 500)
        var room = min(limit / 2, 8000)
        requests[r].facts = requests[r].facts.reversed().prefix { room -= $0.count + 3; return room >= 0 }.reversed()
    }

    private struct Group {
        let turn: Int
        var messages: [ChatMessage] = []
        var tokens: Int { HistoryKeeper.tokens(messages.reduce(0) { $0 + HistoryKeeper.size($1) + 30 }) }

        mutating func shorten(results limit: Int, marker: String) {
            for i in messages.indices where messages[i].role == "tool" {
                if let text = messages[i].content, text.count > limit { messages[i].content = text.prefix(limit) + marker }
            }
        }

        /// Keeps the call and the thought.
        mutating func clear() {
            for i in messages.indices {
                if let text = messages[i].content, messages[i].role == "tool", text.count > 200 { messages[i].content = HistoryKeeper.clearedResult }
                if let thought = messages[i].reasoning, thought.count > 600 { messages[i].reasoning = thought.prefix(200) + " ... " + thought.suffix(300) }
                messages[i].toolCalls = messages[i].toolCalls?.map { call in
                    guard call.arguments.count > 700,
                          var args = try? JSONSerialization.jsonObject(with: Data(call.arguments.utf8)) as? [String: Any] else { return call }
                    for (key, value) in args { if let s = value as? String, s.count > 500 { args[key] = s.prefix(500) + "\n... [shortened]" } }
                    guard let data = try? JSONSerialization.data(withJSONObject: args, options: .sortedKeys) else { return call }
                    return ChatToolCall(id: call.id, name: call.name, arguments: String(decoding: data, as: UTF8.self))
                }
            }
        }
    }
    static let clearedResult = "[Result cleared to save space.]"

    /// The latest lines that fit, oldest first.
    private static func fit(_ all: [String], _ space: Int) -> [String] {
        var room = space, kept: [String] = []
        for line in all.reversed() {
            room -= line.count
            if room < 0 { kept.append("- (older ones left out)"); break }
            kept.append("- " + line)
        }
        return kept.reversed()
    }

    /// Lists the turns of this request that are no longer in the history.
    private func summary(before turn: Int) -> String {
        guard let steps = requests.last?.steps.filter({ $0.turn < turn }), !steps.isEmpty else { return "" }
        let space = min(limit / 4, 4000), share = max(80, space / steps.count - 40)
        let lines = steps.map { $0.line + ($0.thought.isEmpty ? "" : ". You noted: " + Self.short($0.thought, share)) }
        return "\n\n[Your first steps for this request, shortened. Files and variables are unchanged.\n" + Self.fit(lines, space).joined(separator: "\n") + "]"
    }
}
