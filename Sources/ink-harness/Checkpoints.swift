import Foundation
import CryptoKit
import InkHarness

/// The store lives outside the workspace. Identical file contents share a blob,
/// including across requests and sessions. Never stage or modify the Git index.
final class Checkpoints {
    typealias Problem = Transcripts.Problem
    struct Entry: Codable, Equatable {
        let sha256: String
        let mode: Int
    }
    typealias Tree = [String: Entry]
    struct Snapshot: Codable {
        var files: Tree = [:]
        var directories: Set<String> = []
    }
    struct Step: Codable {
        // Store only changed entries per request. The baseline is shared by the range.
        let before, after: Tree
        let createdDirectories: Set<String>
        let removedDirectories: Set<String>?
        let outsideChanges: Bool
        let prompt: String
        let requestID: String?
        let model: String
        let transport: HarnessTransportMetadata
        let outcome: String
        var changes: [String] { Checkpoints.changed(before, after) }
    }
    struct History: Codable {
        var baseline: Snapshot?
        var steps: [Step] = []

        func finalFiles() -> Tree {
            var files = baseline?.files ?? [:]
            for step in steps {
                for path in step.before.keys { files[path] = nil }
                files.merge(step.after) { _, new in new }
            }
            return files
        }
    }

    private let fm = FileManager.default
    private let root, store: URL
    private let trace: URL?
    private let excluded: Set<String>
    private var history = History()
    private var pending: Snapshot?
    private let temporary: Bool
    private let state: URL
    private var loaded = false

    private static func canonical(_ url: URL) -> URL {
        // Foundation may shorten /private/var to /var only once a file exists.
        if let path = realpath(url.path, nil) {
            defer { free(path) }
            return URL(fileURLWithPath: String(cString: path))
        }
        guard url.path != "/" else { return url }
        return canonical(url.deletingLastPathComponent()).appendingPathComponent(url.lastPathComponent)
    }

    init(root: URL, transcript: String?, json: String?, session: String, conversation: Int) {
        self.root = Self.canonical(root)
        trace = transcript.map { Self.canonical(URL(fileURLWithPath: $0)) }
        excluded = Set([transcript, json].compactMap { $0 }.map { Self.canonical(URL(fileURLWithPath: $0)).path })
        temporary = transcript == nil
        let base = ProcessInfo.processInfo.environment["INK_CHECKPOINT_DIR"].map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".ink/checkpoints")
        store = Self.canonical(temporary ? FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString) : base)
        let key = [self.root.path, trace?.path ?? "", session, String(conversation)].joined(separator: "\0")
        state = store.appendingPathComponent(Self.digest(Data(key.utf8)) + ".json")
    }

    deinit { if temporary { try? fm.removeItem(at: store) } }

    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func load() throws {
        if loaded { return }
        guard !store.path.hasPrefix(root.path + "/"), store.path != root.path, root.path != "/" else {
            throw Problem("Checkpoint storage must be outside the workspace.")
        }
        try fm.createDirectory(at: store, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        if fm.fileExists(atPath: state.path) {
            history = try JSONDecoder().decode(History.self, from: Data(contentsOf: state))
        }
        loaded = true
    }

    private func save(_ next: History) throws {
        try JSONEncoder().encode(next).write(to: state, options: .atomic)
        history = next
    }

    private static let skipped: Set<String> = [
        ".git", ".hg", ".svn", ".build", ".swiftpm", ".ink", ".venv", "venv", "node_modules",
        "__pycache__", ".DS_Store", "DerivedData", "eval_runs", "training_data", ".ssh", ".aws",
        ".gnupg", ".netrc", ".npmrc", ".pypirc", "id_rsa", "id_ed25519"
    ]

    private func capture() throws -> Snapshot {
        try load()
        var snapshot = Snapshot()
        var bytes = 0
        func visit(_ directory: URL, prefix: String) throws {
            for file in try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
                let name = file.lastPathComponent
                let path = prefix + name
                if Self.skipped.contains(name) || name == ".env" || name.hasPrefix(".env.")
                    || ["gguf", "inkx", "inkr", "inkkv", "inkp", "f32", "pem", "p12", "key"].contains(file.pathExtension.lowercased())
                    || excluded.contains(file.path) || file.path == trace?.path.appending(".agents")
                    || file.path == trace?.path.appending(".feedback.jsonl") { continue }
                let attrs = try fm.attributesOfItem(atPath: file.path)
                switch attrs[.type] as? FileAttributeType {
                case .typeDirectory:
                    snapshot.directories.insert(path)
                    try visit(file, prefix: path + "/")
                case .typeRegular:
                    let size = (attrs[.size] as? NSNumber)?.intValue ?? 0
                    if size > 8 * 1024 * 1024 { continue }
                    bytes += size
                    guard bytes <= 128 * 1024 * 1024, snapshot.files.count < 20000 else {
                        throw Problem("Checkpoint exceeds 128 MiB or 20,000 files. Use a smaller --dir.")
                    }
                    let data = try Data(contentsOf: file)
                    let hash = Self.digest(data)
                    let blob = store.appendingPathComponent(hash)
                    if !fm.fileExists(atPath: blob.path) { try data.write(to: blob, options: .atomic) }
                    snapshot.files[path] = Entry(sha256: hash, mode: (attrs[.posixPermissions] as? Int ?? 420) & 0o777)
                default: continue // Never follow symbolic links, devices or sockets.
                }
            }
        }
        try visit(root, prefix: "")
        return snapshot
    }

    private static func changed(_ a: Tree, _ b: Tree) -> [String] {
        Set(a.keys).union(b.keys).filter { a[$0] != b[$0] }.sorted()
    }

    func begin() throws {
        pending = nil
        pending = try capture()
    }

    func finish(_ trace: HarnessTrace) throws -> Int {
        guard let before = pending else { return 0 }
        pending = nil
        let after = try capture()
        let paths = Set(Self.changed(before.files, after.files))
        let step = Step(before: before.files.filter { paths.contains($0.key) },
                        after: after.files.filter { paths.contains($0.key) },
                        createdDirectories: after.directories.subtracting(before.directories),
                        removedDirectories: before.directories.subtracting(after.directories),
                        outsideChanges: history.baseline != nil && before.files != history.finalFiles(),
                        prompt: trace.prompt, requestID: trace.requestID,
                        model: trace.modelPath ?? trace.transport.model, transport: trace.transport,
                        outcome: trace.summary.exitReason)
        var next = history
        if next.baseline == nil { next.baseline = before }
        next.steps.append(step)
        try save(next)
        return step.changes.count
    }

    func mark() throws -> Int {
        let snapshot = try capture()
        try save(History(baseline: snapshot))
        return snapshot.files.count
    }

    func diff() throws -> String {
        try load()
        guard let base = history.baseline else { throw Problem("No checkpoint in this conversation.") }
        let now = try capture()
        let paths = Self.changed(base.files, now.files)
        return paths.isEmpty ? "No tracked changes." : paths.map {
            (base.files[$0] == nil ? "+ " : now.files[$0] == nil ? "- " : "~ ") + $0
        }.joined(separator: "\n")
    }

    private func content(_ entry: Entry) throws -> Data {
        guard entry.sha256.count == 64, entry.sha256.allSatisfy({ $0.isHexDigit }) else { throw Problem("Invalid blob ID.") }
        let data = try Data(contentsOf: store.appendingPathComponent(entry.sha256))
        guard Self.digest(data) == entry.sha256 else { throw Problem("Damaged checkpoint data.") }
        return data
    }

    private func destination(_ path: String, in directory: URL) throws -> URL {
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !path.contains("\0"), !parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." || $0 == ".git" }) else {
            throw Problem("Invalid checkpoint path.")
        }
        var url = directory
        for part in parts {
            url.appendPathComponent(String(part))
            if (try? fm.destinationOfSymbolicLink(atPath: url.path)) != nil { throw Problem("Symbolic link at \(path).") }
        }
        return url
    }

    private func write(_ data: Data, mode: Int, to file: URL) throws {
        try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        let temp = file.deletingLastPathComponent().appendingPathComponent(".ink-restore-" + UUID().uuidString)
        try data.write(to: temp, options: .withoutOverwriting)
        defer { _ = unlink(temp.path) }
        try fm.setAttributes([.posixPermissions: mode & 0o777], ofItemAtPath: temp.path)
        guard rename(temp.path, file.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    }

    func undo() throws -> String {
        try load()
        guard let index = history.steps.lastIndex(where: { !$0.changes.isEmpty }) else {
            throw Problem("No recorded file changes to undo.")
        }
        let step = history.steps[index], now = try capture()
        let paths = step.changes
        // Validate the entire request before changing any file. A skipped file
        // (large, special or symlink) must never be mistaken for a deletion.
        for path in paths {
            let file = try destination(path, in: root)
            guard now.files[path] == step.after[path],
                  now.files[path] != nil || !fm.fileExists(atPath: file.path) else {
                throw Problem("Undo stopped. Later change at \(path). No files changed.")
            }
            if let old = step.before[path] { _ = try content(old) }
            if let new = step.after[path] { _ = try content(new) }
        }
        func apply(_ path: String, _ entry: Entry?) throws {
            let file = try destination(path, in: root)
            if let entry { try write(content(entry), mode: entry.mode, to: file) }
            else if unlink(file.path) != 0 { throw Problem("Cannot remove \(path).") }
        }
        var applied = [String]()
        do {
            for path in paths {
                try apply(path, step.before[path])
                applied.append(path)
            }
            var next = history
            next.steps.removeSubrange(index...)
            try save(next)
        } catch {
            for path in applied.reversed() { try apply(path, step.after[path]) }
            throw error
        }
        for path in step.createdDirectories.sorted(by: >) where paths.contains(where: { $0.hasPrefix(path + "/") }) {
            if let dir = try? destination(path, in: root) { _ = rmdir(dir.path) }
        }
        return "Undid \(paths.count) file change(s) · " + step.prompt.prefix(80)
    }
}

extension Checkpoints {
    private func validateTest(task: URL, workspace: URL, final: Tree, report: (String) -> Void) throws {
        let finished = task.appendingPathComponent("reference-" + UUID().uuidString)
        try fm.createDirectory(at: finished, withIntermediateDirectories: false)
        var directories = history.baseline?.directories ?? []
        for step in history.steps {
            directories.subtract(step.removedDirectories ?? [])
            directories.formUnion(step.createdDirectories)
        }
        for directory in directories where final[directory] == nil {
            try fm.createDirectory(at: destination(directory, in: finished), withIntermediateDirectories: true)
        }
        for (path, entry) in final {
            try write(content(entry), mode: entry.mode, to: destination(path, in: finished))
        }
        let process = Process(), output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-I", "-B", task.appendingPathComponent("verify.py").path, workspace.path, finished.path]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = output
        process.standardError = output
        try process.run()
        let text = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw Problem("Export stopped. " + text) }
        try fm.removeItem(at: finished)
        report(text)
    }

    /// Read tests from disk at export time, never from the recorded solution.
    /// The result maps workspace-relative destinations to their frozen digests.
    private func freezeHidden(_ specs: [String], in task: URL, baseline: Tree) throws -> [String: String] {
        var hashes = [String: String]()
        var total = 0
        let folder = task.appendingPathComponent("hidden")
        for spec in specs {
            let fields = spec.components(separatedBy: "::")
            let path = (fields[0] as NSString).expandingTildeInPath
            guard fields.count <= 2, !path.isEmpty, !path.contains("\0") else { throw Problem("Invalid hidden test path.") }
            let source = path.hasPrefix("/") ? URL(fileURLWithPath: path) : root.appendingPathComponent(path)
            let attrs = try fm.attributesOfItem(atPath: source.path)
            let directory = attrs[.type] as? FileAttributeType == .typeDirectory
            let physical = Self.canonical(source)
            let local = physical.path.hasPrefix(root.path + "/")
            let relative = String(physical.path.dropFirst(root.path.count + 1))
            let target = fields.count == 2 ? fields[1] : local ? relative : directory ? "" : source.lastPathComponent
            guard physical.path != root.path, !task.path.hasPrefix(physical.path + "/"),
                  fields.count == 1 || !target.isEmpty else { throw Problem("Choose a specific test file or test folder.") }
            let previous = hashes.count
            func collect(_ url: URL, _ name: String) throws {
                let info = try fm.attributesOfItem(atPath: url.path)
                switch info[.type] as? FileAttributeType {
                case .typeDirectory:
                    for child in try fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil) {
                        if Self.skipped.contains(child.lastPathComponent) || child.lastPathComponent.hasPrefix(".env") { continue }
                        try collect(child, name.isEmpty ? child.lastPathComponent : name + "/" + child.lastPathComponent)
                    }
                case .typeRegular:
                    let file = try destination(name, in: folder)
                    guard !fm.fileExists(atPath: file.path) else { throw Problem("Duplicate hidden destination: " + name) }
                    let size = (info[.size] as? NSNumber)?.intValue ?? 0
                    total += size
                    guard total <= 16 * 1024 * 1024, hashes.count < 512 else { throw Problem("Hidden tests exceed 16 MiB or 512 files.") }
                    let data = try Data(contentsOf: url)
                    let digest = Self.digest(data)
                    if baseline.contains(where: { $0.key != name && $0.value.sha256 == digest && !data.isEmpty }) {
                        throw Problem("A copy of hidden test " + name + " is visible in the starting workspace.")
                    }
                    try write(data, mode: (info[.posixPermissions] as? Int ?? 420) & 0o755, to: file)
                    hashes[name] = digest
                default: throw Problem("Hidden tests must be regular files or folders, without symlinks.")
                }
            }
            try collect(source, target)
            guard hashes.count > previous else { throw Problem("No hidden files found in " + path) }
        }
        return hashes
    }

    func export(to argument: String, test: String?, hidden: [String], report: (String) -> Void) throws -> URL {
        try load()
        guard let base = history.baseline, !history.steps.isEmpty else {
            throw Problem("No coding requests since the last checkpoint.")
        }
        guard !history.steps.contains(where: { $0.outsideChanges }) else {
            throw Problem("Workspace changed between requests. Start a new range with /checkpoint.")
        }
        let final = history.finalFiles()
        let paths = Self.changed(base.files, final)
        guard !paths.isEmpty else { throw Problem("No file changes to grade.") }
        let id = "ink_" + UUID().uuidString.lowercased().prefix(12)
        let pack = argument.isEmpty
            ? fm.homeDirectoryForCurrentUser.appendingPathComponent(".ink/evals/" + id)
            : URL(fileURLWithPath: (argument as NSString).expandingTildeInPath)
        guard Self.canonical(pack).path != root.path, !Self.canonical(pack).path.hasPrefix(root.path + "/") else {
            throw Problem("Choose an export directory outside the workspace, or use /export-eval without a path.")
        }
        let parent = pack.deletingLastPathComponent()
        try fm.createDirectory(at: parent, withIntermediateDirectories: true)
        guard !fm.fileExists(atPath: pack.path) else { throw Problem("Choose a new export directory.") }
        let staging = parent.appendingPathComponent(".ink-export-" + UUID().uuidString)
        try fm.createDirectory(at: staging, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: staging) }
        let task = staging.appendingPathComponent(id)
        let workspace = task.appendingPathComponent("workspace")
        let hashes = try freezeHidden(hidden, in: task, baseline: base.files)
        try fm.createDirectory(at: workspace, withIntermediateDirectories: true)
        for directory in base.directories {
            try fm.createDirectory(at: destination(directory, in: workspace), withIntermediateDirectories: true)
        }
        for (path, entry) in base.files where hashes[path] == nil {
            try write(content(entry), mode: entry.mode, to: destination(path, in: workspace))
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        func json<T: Encodable>(_ item: T, _ name: String) throws {
            try encoder.encode(item).write(to: task.appendingPathComponent(name))
        }
        struct Task: Encodable {
            let id, prompt: String
            let category = "interactive_coding"
            let conversation: [String]
            let hidden_tests: Bool?
        }
        struct Record: Encodable {
            let request_id: String?
            let model, outcome: String
            let transport: HarnessTransportMetadata
        }
        struct Expected: Encodable {
            let files: Tree
            let deleted: [String]
            let changed: [String]
        }
        let prompts = history.steps.map(\.prompt)
        try json(Task(id: id, prompt: prompts.joined(separator: "\n\n"), conversation: prompts, hidden_tests: hashes.isEmpty ? nil : true), "task.json")
        try json(history.steps.map { Record(request_id: $0.requestID, model: $0.model, outcome: $0.outcome, transport: $0.transport) }, "session.json")
        let verifier = task.appendingPathComponent("verify.py")
        if let test {
            struct Behavior: Encodable {
                let command: String
                let hidden: [String: String]?
            }
            try json(Behavior(command: test, hidden: hashes.isEmpty ? nil : hashes), "behavioral.json")
            try Data(PackageResources.behavioral_py).write(to: verifier)
            try validateTest(task: task, workspace: workspace, final: final.filter { hashes[$0.key] == nil }, report: report)
        } else {
            try json(Expected(files: final, deleted: paths.filter { final[$0] == nil }, changed: paths), "expected.json")
            try Self.verifier.write(to: verifier, atomically: true, encoding: .utf8)
        }
        try fm.moveItem(at: staging, to: pack)
        return pack
    }

    // Fixed source, with filenames and expected values kept as JSON data.
    private static let verifier = #"""
    """Exact recorded file outcomes. Replace with behavioral tests when appropriate."""
    import hashlib
    import json
    import os
    from pathlib import Path

    def grade(workspace, trace, answer):
        root = Path(workspace).resolve()
        spec = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
        changed = set(spec["changed"])

        def matches(name):
            path = root / name
            try:
                if path.resolve() != path or root not in path.parents:
                    return False
                entry = spec["files"].get(name)
                if entry is None:
                    return not os.path.lexists(path)
                if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
                    return False
                return ((path.stat().st_mode & 0o777) == entry["mode"]
                        and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"])
            except (OSError, RuntimeError):
                return False

        checks = [(name, matches(name)) for name in sorted(changed)]
        unchanged = [name for name in spec["files"] if name not in changed and not matches(name)]
        criteria = [{"name": name, "passed": ok, "score": float(ok), "weight": 1 / len(checks)}
                    for name, ok in checks]
        if unchanged:
            criteria.append({"name": "preserve other inputs", "passed": False, "score": 0.0,
                             "weight": 0, "detail": ", ".join(unchanged[:10])})
        score = 0.0 if unchanged else sum(ok for _, ok in checks) / len(checks)
        return {"resolved": score == 1, "score": score, "criteria": criteria}
    """#
}
