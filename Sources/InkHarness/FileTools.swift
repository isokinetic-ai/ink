import Foundation

/// Fixed capability list. Native arguments are data, never JavaScript source.
enum FileTool: String, CaseIterable {
    case read = "read_file", list = "list_directory", edit = "edit_file", write = "write_file"

    private var spec: (description: String, keys: [String]) {
        switch self {
        case .read: return ("Return text of a workspace file.", ["path"])
        case .list: return ("List a workspace directory. Use . for the root.", ["path"])
        case .edit: return ("Replace one unique exact text match in an existing file.", ["path", "old_text", "new_text"])
        case .write: return ("Create or overwrite a workspace file with the full content.", ["path", "content"])
        }
    }

    var schema: [String: Any] {
        let properties = Dictionary(uniqueKeysWithValues: spec.keys.map { ($0, ["type": "string"]) })
        let parameters: [String: Any] = ["type": "object", "properties": properties,
                                         "required": spec.keys, "additionalProperties": false]
        let function: [String: Any] = ["name": rawValue, "description": spec.description, "parameters": parameters]
        return ["type": "function", "function": function]
    }

    func invoke(_ arguments: String, sandbox: JSSandbox) -> JSEvalResult {
        guard let args = try? JSONDecoder().decode([String: String].self, from: Data(arguments.utf8)),
              Set(args.keys) == Set(spec.keys), let path = args["path"],
              !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !path.contains("\0") else {
            return .failure("\(rawValue) expects string fields: \(spec.keys.joined(separator: ", "))")
        }
        return sandbox.invokeFile(self, arguments: spec.keys.compactMap { args[$0] })
    }
}

extension JSEvalResult {
    static func failure(_ message: String) -> Self {
        Self(stdout: "", value: "", error: message, elapsedSeconds: 0, truncated: false)
    }
}

/// Per-request history. Observe results after execution so reads following an
/// edit and calls that advance persistent JS state can still return new data.
struct ActionHistory {
    private struct Entry: Equatable {
        let name, action, stdout, value: String
        let error: String?
    }
    private var recent: [Entry] = []

    mutating func observe(name: String, action: String, result: JSEvalResult) -> String? {
        var key = action.trimmingCharacters(in: .whitespacesAndNewlines)
        if name == "eval_js" {
            if key.last == ";" { key.removeLast() }
        } else if let args = try? JSONSerialization.jsonObject(with: Data(key.utf8)) as? [String: Any],
                  let data = try? JSONSerialization.data(withJSONObject: args, options: .sortedKeys) {
            key = String(decoding: data, as: UTF8.self)
        }
        // Directory metadata can arrive in a different dictionary key order.
        var value = result.value
        if name == "list_directory", let listing = try? JSONSerialization.jsonObject(with: Data(value.utf8)),
           let sorted = try? JSONSerialization.data(withJSONObject: listing, options: .sortedKeys) {
            value = String(decoding: sorted, as: UTF8.self)
        }
        let entry = Entry(name: name, action: key, stdout: result.stdout, value: value, error: result.error)
        recent.append(entry)
        if recent.count > 4 { recent.removeFirst() }
        let duplicate = recent.dropLast().last == entry
        let cycle = recent.count == 4 && recent.prefix(2).elementsEqual(recent.suffix(2))
        guard duplicate || cycle else { return nil }
        if result.error != nil {
            return "Repeated error. Change the failing operation or arguments before retrying."
        }
        return "Repeated action with unchanged output. Use the data above to make the requested change now, or finish if verified." + (name == "eval_js" ? " In JavaScript, only the first return runs." : "")
    }
}

extension ActionHistory {
    // Only recognize direct, literal reads. A JS computation that happens to
    // read a file may also change state or produce valuable derived output.
    static func isRead(name: String, code: String) -> Bool {
        if name == FileTool.read.rawValue || name == FileTool.list.rawValue { return true }
        guard name == "eval_js" else { return false }
        let pattern = #"^\s*(?:(?:const|let|var)\s+fs\s*=\s*require\(['"](?:node:)?fs['"]\)\s*;\s*)?(?:(?:return\s+)?(?:await\s+)?fs\.(?:read|list|readFileSync|readFile|readdirSync)\(\s*(?:'[^'\\]*'|"[^"\\]*")\s*(?:,\s*['"]utf-?8['"]\s*)?\)(?:\.content)?\s*;?\s*)+$"#
        return code.range(of: pattern, options: .regularExpression) != nil
    }
}
