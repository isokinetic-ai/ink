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

    /// The tool whose fields these are, for a call sent to the wrong tool. Reading and listing take the same field, so neither is guessed.
    static func meant(by keys: Set<String>) -> FileTool? { [edit, write].first { Set($0.spec.keys) == keys } }

    func invoke(_ arguments: String, sandbox: JSSandbox) -> JSEvalResult {
        guard let args = try? JSONDecoder().decode([String: String].self, from: Data(arguments.utf8)),
              Set(args.keys) == Set(spec.keys), let path = args["path"],
              !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !path.contains("\0") else {
            return .failure("\(rawValue) expects string fields: \(spec.keys.joined(separator: ", "))")
        }
        return sandbox.invokeFile(self, arguments: spec.keys.compactMap { args[$0] })
    }
}

extension FileTool {
    /// What the model sees of a successful result. Names the file, because results of parallel calls arrive together.
    func render(_ value: String, arguments: String) -> String {
        let path = (try? JSONDecoder().decode([String: String].self, from: Data(arguments.utf8)))?["path"] ?? "file"
        switch self {
        case .read: return value.isEmpty ? "\(path) is empty" : "\(path):\n\(value)"
        case .edit: return "edited \(path)"
        case .write: return "wrote \(path)"
        case .list:
            guard let entries = try? JSONSerialization.jsonObject(with: Data(value.utf8)) as? [[String: Any]] else { return value }
            let names = entries.map { entry -> String in
                let name = entry["name"] as? String ?? "", size = entry["size"] as? Int ?? 0
                if entry["isDir"] as? Bool == true { return name + "/" }
                return size >= 100_000 ? "\(name) (\(size / 1000) KB)" : name
            }
            return names.isEmpty ? "\(path) is empty" : names.sorted().joined(separator: "\n")
        }
    }

    /// Files to show with a request, so the model needn't spend a turn listing them: all of a small folder, else its top level.
    static func overview(of root: URL, name: String = "the current folder", limit: Int = 40) -> String {
        let fm = FileManager.default, skipped: Set = ["node_modules", "__pycache__", "venv"]
        let keys: [URLResourceKey] = [.isDirectoryKey]
        func isDir(_ url: URL) -> Bool { (try? url.resourceValues(forKeys: Set(keys)))?.isDirectory == true }
        guard let top = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: keys, options: .skipsHiddenFiles) else { return "" }
        if top.isEmpty { return (name.hasPrefix("/") ? name : "The current folder") + " is empty." }

        var files: [String] = [], complete = true
        func walk(_ entries: [URL], _ prefix: String) {
            for url in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                guard files.count < limit else { complete = false; return }
                let name = prefix + url.lastPathComponent
                guard isDir(url) else { files.append(name); continue }
                let inner = skipped.contains(url.lastPathComponent) ? nil
                    : try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: keys, options: .skipsHiddenFiles)
                if let inner, !inner.isEmpty { walk(inner, name + "/") } else { files.append(name + "/") }
            }
        }
        walk(top, "")
        if !complete {
            let names = top.map { $0.lastPathComponent + (isDir($0) ? "/" : "") }.sorted()
            files = Array(names.prefix(limit)) + (names.count > limit ? ["... and \(names.count - limit) more"] : [])
        }
        return (complete ? "Files in \(name):\n" : "Top level of \(name):\n") + files.joined(separator: "\n")
    }
}

extension JSSandbox {
    /// After an edit whose text isn't in the file: what the file has there instead.
    static func nearMiss(_ old: String, in text: String) -> String {
        func trim(_ s: String) -> String { s.trimmingCharacters(in: .whitespacesAndNewlines) }
        let core = trim(old)
        guard !core.isEmpty, text.utf8.count < 1_000_000 else { return "" }
        let matches = text.components(separatedBy: core).count - 1
        let spaces = matches == 0 ? "" : " It is there without the spaces or line breaks at the start or end of oldText."
        let lines = text.components(separatedBy: "\n"), wanted = core.components(separatedBy: "\n").map(trim)
        var best = (score: 0, at: 0)
        for i in lines.indices {
            var score = 0
            for (j, w) in wanted.enumerated() where !w.isEmpty && i + j < lines.count {
                let line = trim(lines[i + j])
                score += line == w ? 2 * w.count : line.contains(w) ? w.count : 0
            }
            if score > best.score { best = (score, i) }
        }
        if best.score * 3 >= core.count {   // more than a stray brace
            let block = lines[best.at..<min(best.at + wanted.count, lines.count)].joined(separator: "\n")
            if block.count <= 1500 { return "." + spaces + " The file has:\n" + block }
        }
        if text.count <= 1500 { return "." + spaces + " The whole file is:\n" + text }
        return "." + (spaces.isEmpty ? " Read the file and copy the text exactly." : spaces)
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
