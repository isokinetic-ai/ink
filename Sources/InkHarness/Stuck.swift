import Foundation

/// Notices when a session has stopped getting anywhere, and removes the part of the history that shows it.
///
/// A compressed model can call the same tool with the same arguments for hundreds of turns. Each copy in the history makes the
/// next more likely, for a larger model too, so the copies go before anything else is tried. What is left is a prefix of the
/// history, which the server still has in its cache.
struct StuckWatch {
    /// The same call with the same result this often among the latest calls, or the same error from any calls.
    static let window = 8, repeats = 3, errors = 4

    private struct Action: Equatable { let call, result: String; let failed: Bool }
    private var recent: [Action] = []

    /// Returns true when stuck. Then starts over, so that the next few calls get a fresh chance.
    mutating func observe(name: String, arguments: String, result: String, failed: Bool) -> Bool {
        let action = Action(call: name + "\n" + Self.key(arguments), result: Self.steady(result), failed: failed)
        recent.append(action)
        if recent.count > Self.window { recent.removeFirst() }
        let same = recent.count { $0 == action } >= Self.repeats
        let failing = failed && recent.count { $0.failed && $0.result == action.result } >= Self.errors
        if same || failing { recent = [] }
        return same || failing
    }

    /// The text with lines, or groups of up to 20 lines, that follow each other three or more times written once. A loop that stays
    /// in the history is copied into every later thought, by a larger model too.
    static func unlooped(_ text: String) -> String {
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        var out: [Substring] = []
        var i = 0
        scan: while i < lines.count {
            for size in 1...20 where i + 3 * size <= lines.count {
                let group = lines[i..<(i + size)]
                guard group.contains(where: { !$0.allSatisfy(\.isWhitespace) }) else { continue }
                var times = 1
                while i + (times + 1) * size <= lines.count, lines[(i + times * size)..<(i + (times + 1) * size)].elementsEqual(group) { times += 1 }
                if times >= 3 {
                    out += group
                    i += times * size
                    continue scan
                }
            }
            out.append(lines[i])
            i += 1
        }
        return out.count == lines.count ? text : out.joined(separator: "\n")
    }

    /// Arguments with their keys in a fixed order.
    static func key(_ arguments: String) -> String {
        guard let args = try? JSONSerialization.jsonObject(with: Data(arguments.utf8)),
              let data = try? JSONSerialization.data(withJSONObject: args, options: [.sortedKeys, .fragmentsAllowed]) else { return arguments }
        return String(decoding: data, as: UTF8.self)
    }

    /// The same test run takes a different time each time.
    static func steady(_ text: String) -> String {
        text.replacing(/\d+(\.\d+)? ?(ms|s|sec|seconds)\b/, with: "#s").replacing(/\d\d:\d\d:\d\d(\.\d+)?/, with: "#")
    }

    /// Goes with the last result. Without the copies nothing else shows that the call was already tried again, and the larger model
    /// then repeated it 5 times out of 6. With this note it never did in 12.
    static func note(_ removed: Int) -> String {
        removed > 0 ? "\n[You already made this call \(removed + 1) times, and the result was the same each time. Don't make it again. Do something different.]"
            : "\n[Several calls gave this same result. Do something different.]"
    }

    /// The history without its last turns, as far as their calls and results are all copies of earlier ones, and how many turns went.
    static func cut(_ messages: [ChatMessage]) -> (messages: [ChatMessage], turns: Int) {
        var seen: [(at: Int, actions: Set<String>)] = []
        for (i, m) in messages.enumerated() where m.role == "assistant" {
            let results = Dictionary(messages[(i + 1)...].prefix { $0.role == "tool" }.map { ($0.toolCallId ?? "", steady($0.content ?? "")) }) { a, _ in a }
            seen.append((i, Set((m.toolCalls ?? []).map { $0.name + "\n" + key($0.arguments) + "\n" + (results[$0.id] ?? "") })))
        }
        var end = messages.count, turns = 0
        while let last = seen.popLast(), !last.actions.isEmpty,
              last.actions.isSubset(of: seen.reduce(into: Set()) { $0.formUnion($1.actions) }),
              !messages[last.at..<end].contains(where: { $0.role == "user" }) {
            end = last.at
            turns += 1
        }
        return (Array(messages[..<end]), turns)
    }
}
