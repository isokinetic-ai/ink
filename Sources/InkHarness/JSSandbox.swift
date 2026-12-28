import Foundation
import JavaScriptCore

public struct JSEvalResult: Sendable {
    public let stdout: String
    public let value: String
    public let error: String?
    public let elapsedSeconds: Double
    public let truncated: Bool
}

public protocol SuffixBackend: Sendable {
    func seed(paths: [String], text: String?) -> [String: Any]
    func stats() -> [String: Any]
}

public protocol TranscriptBackend: AnyObject {
    func listEntries() -> [[String: Any]]
    func getEntry(index: Int) -> [String: Any]
    func replaceEntry(index: Int, summary: String) -> [String: Any]
    func pruneEntries(indices: [Int]) -> [String: Any]
}

public struct SandboxTelemetry: Sendable {
    public let transcriptOpsCount: Int
    public let suffixSeedCount: Int
    public let shellCallsCount: Int
}

public enum ShellBackend: Sendable, Equatable {
    case local
    /// Execute commands inside a running Apple Containerization Linux microVM via `container exec`.
    case appleContainer(
        name: String,
        workdir: String = "/testbed",
        binary: String = "container",
        shell: String = "/bin/bash",
        setupCommand: String? = nil
    )

    public var label: String {
        switch self {
        case .local: return "local"
        case .appleContainer(let name, let workdir, _, _, _):
            return "apple-container:\(name)@\(workdir)"
        }
    }
}

public struct InkCapability: @unchecked Sendable {
    public let name: String
    public let summary: String
    public let install: (JSContext) -> Void

    public init(name: String, summary: String, install: @escaping (JSContext) -> Void) {
        self.name = name
        self.summary = summary
        self.install = install
    }
}

/// Locked-down macOS JavaScriptCore Code Mode sandbox.
/// Provides zero ambient host access; injects workspace-jailed `fs`, `search`, `transcript`,
/// `suffix`, optional opt-in `sh` (local or Apple Containerization microVM), persistent `state`,
/// and any host-app custom capabilities.
public final class JSSandbox: @unchecked Sendable {
    public let workspaceRoot: URL
    public let allowExec: Bool
    public let shellBackend: ShellBackend
    public let maxOutputChars: Int
    public let defaultTimeoutSeconds: Double

    private let vm: JSVirtualMachine
    private let ctx: JSContext
    private let fm = FileManager.default
    private var settlePromise: JSValue?
    private var fileFunctions: [FileTool: JSValue] = [:]
    private var logLines: [String] = []
    private let queue = DispatchQueue(label: "ink.harness.jsc", qos: .userInitiated)
    private let telemetryLock = NSLock()
    private var _transcriptOpsCount = 0
    private var _suffixSeedCount = 0
    private var _shellCallsCount = 0
    private weak var transcript: TranscriptBackend?
    private let suffix: SuffixBackend?

    public init(
        workspaceRoot: URL,
        allowExec: Bool = false,
        shellBackend: ShellBackend = .local,
        maxOutputChars: Int = 16_384,
        defaultTimeoutSeconds: Double = 10.0,
        transcript: TranscriptBackend? = nil,
        suffix: SuffixBackend? = nil,
        nodeCompatibility: Bool = false,
        customCapabilities: [InkCapability] = []
    ) {
        self.workspaceRoot = workspaceRoot.standardizedFileURL.resolvingSymlinksInPath()
        self.allowExec = allowExec
        self.shellBackend = shellBackend
        self.maxOutputChars = maxOutputChars
        self.defaultTimeoutSeconds = defaultTimeoutSeconds
        self.transcript = transcript
        self.suffix = suffix
        self.vm = JSVirtualMachine()
        self.ctx = JSContext(virtualMachine: vm)

        _ = ctx.evaluateScript("var state = {};")
        installConsole()
        installFS()
        if nodeCompatibility {
            settlePromise = ctx.evaluateScript(String(decoding: PackageResources.node_compat_js, as: UTF8.self))
        }
        installSearch()
        installTranscript()
        installSuffix()
        if allowExec { installShell() }
        for cap in customCapabilities {
            cap.install(ctx)
        }
    }

    public func telemetrySnapshot() -> SandboxTelemetry {
        telemetryLock.lock()
        defer { telemetryLock.unlock() }
        return SandboxTelemetry(
            transcriptOpsCount: _transcriptOpsCount,
            suffixSeedCount: _suffixSeedCount,
            shellCallsCount: _shellCallsCount
        )
    }

    private final class Box<T>: @unchecked Sendable {
        var value: T
        init(_ value: T) { self.value = value }
    }

    /// Evaluates a JavaScript snippet inside the persistent sandbox context.
    /// Wraps code in an IIFE so `return ...` works directly as well as expression statements.
    public func evaluate(_ code: String, timeoutSeconds: Double? = nil) -> JSEvalResult {
        execute(code, timeoutSeconds: timeoutSeconds)
    }

    func invokeFile(_ tool: FileTool, arguments: [String]) -> JSEvalResult {
        execute("", timeoutSeconds: nil, tool: tool, arguments: arguments)
    }

    private func execute(_ code: String, timeoutSeconds: Double?, tool: FileTool? = nil,
                         arguments: [String] = []) -> JSEvalResult {
        let limit = timeoutSeconds ?? defaultTimeoutSeconds
        let t0 = CFAbsoluteTimeGetCurrent()
        let sem = DispatchSemaphore(value: 0)
        let box = Box<JSEvalResult?>(nil)

        queue.async { [self] in
            self.logLines.removeAll(keepingCapacity: true)
            var jsErr: String?
            self.ctx.exception = nil
            self.ctx.exceptionHandler = { _, exc in
                jsErr = exc?.toString() ?? "JavaScript error"
            }

            // Evaluate JS cleanly inside an isolated function scope so `const`/`let` don't collide
            // across turns, while still returning the value of single expressions (e.g. `sh.run(...)`
            // or `search.grep(...)`) when the caller omits an explicit `return`.
            let hasExplicitReturn = code.range(of: #"\breturn\b"#, options: .regularExpression) != nil
            let prefix = settlePromise != nil && code.contains("await") ? "async " : ""
            var val: JSValue? = nil
            if let tool {
                // Use the original native blocks even if eval_js reassigns fs.
                val = self.fileFunctions[tool]?.call(withArguments: arguments)
                if tool == .read, jsErr == nil {
                    val = val?.objectForKeyedSubscript("content")
                }
            } else if !hasExplicitReturn {
                var exprCandidate = code.trimmingCharacters(in: .whitespacesAndNewlines)
                while exprCandidate.hasSuffix(";") {
                    exprCandidate = String(exprCandidate.dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
                }
                let exprWrapped = "(\(prefix)function(){\nreturn (\n\(exprCandidate)\n);\n})"
                // Compile before invoking. Retrying a runtime error as a statement
                // can repeat writes or shell commands that already succeeded.
                let expression = self.ctx.evaluateScript(exprWrapped)
                if jsErr != nil {
                    jsErr = nil
                    self.ctx.exception = nil
                    let stmtWrapped = "(\(prefix)function(){\n\(code)\n})()"
                    val = self.ctx.evaluateScript(stmtWrapped)
                } else {
                    val = expression?.call(withArguments: [])
                }
            } else {
                let wrapped = "(\(prefix)function(){\n\(code)\n})()"
                val = self.ctx.evaluateScript(wrapped)
            }

            if tool == nil, jsErr == nil, let value = val,
               let settled = settlePromise?.call(withArguments: [value]), !settled.isNull {
                if settled.forProperty("done")?.toBool() != true {
                    jsErr = "Pending promise: no event loop in eval_js"
                } else if let error = settled.forProperty("error"), !error.isUndefined {
                    jsErr = error.toString()
                } else {
                    val = settled.forProperty("value")
                }
            }
            let rawStdout = self.logLines.joined(separator: "\n")
            var rawVal = ""
            if jsErr == nil, let v = val, !v.isUndefined {
                if v.isString {
                    rawVal = v.toString() ?? ""
                } else if let jsonStr = self.stringify(v) {
                    rawVal = jsonStr
                } else {
                    rawVal = v.toString() ?? ""
                }
            }

            let elapsed = CFAbsoluteTimeGetCurrent() - t0
            let (outTrim, trunc1) = self.truncate(rawStdout)
            let (valTrim, trunc2) = self.truncate(rawVal)
            box.value = JSEvalResult(
                stdout: outTrim,
                value: valTrim,
                error: jsErr,
                elapsedSeconds: elapsed,
                truncated: trunc1 || trunc2
            )
            sem.signal()
        }

        if sem.wait(timeout: .now() + limit) == .timedOut {
            return JSEvalResult(
                stdout: "",
                value: "",
                error: "eval_js timed out after \(String(format: "%.1f", limit))s",
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                truncated: false
            )
        }
        return box.value ?? JSEvalResult(stdout: "", value: "", error: "internal sandbox error", elapsedSeconds: 0, truncated: false)
    }

    // MARK: - Helpers

    private func stringify(_ value: JSValue) -> String? {
        guard let json = ctx.objectForKeyedSubscript("JSON"),
              let fn = json.objectForKeyedSubscript("stringify"),
              let res = fn.call(withArguments: [value, NSNull(), 2]),
              !res.isUndefined, !res.isNull else {
            return nil
        }
        return res.toString()
    }

    private func truncate(_ s: String) -> (String, Bool) {
        if s.count <= maxOutputChars { return (s, false) }
        let idx = s.index(s.startIndex, offsetBy: maxOutputChars)
        return (String(s[..<idx]) + "\n... [truncated \(s.count - maxOutputChars) chars]", true)
    }

    /// The workspace's path as Python code sees it, which the model may pass to the file tools too.
    var guestRoot: String?
    /// Other folders the agent can use, by the path it knows them under.
    var folders: [SharedFolder] = []

    /// Resolves `relPath` strictly inside `workspaceRoot`, preventing traversal or symlink escapes.
    /// When running with an Apple container shell backend, maps the container workdir prefix
    /// (e.g. `/testbed/...`) transparently onto `workspaceRoot`.
    private func resolveInWorkspace(_ relPath: String, mustExist: Bool = false) -> URL? {
        var cleaned = relPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if case .appleContainer(_, let workdir, _, _, _) = shellBackend {
            let wd = workdir.hasSuffix("/") ? String(workdir.dropLast()) : workdir
            if cleaned == wd {
                cleaned = "."
            } else if cleaned.hasPrefix(wd + "/") {
                cleaned = String(cleaned.dropFirst(wd.count + 1))
            }
        }
        var top = workspaceRoot
        let candidate: URL
        // As in Python, the longest matching name wins when one folder is inside another.
        func covers(_ name: String) -> Bool { cleaned == name || cleaned.hasPrefix(name + "/") }
        let guest = guestRoot.flatMap { covers($0) ? $0 : nil }
        let shared = folders.filter { covers($0.path) }.max { $0.path.count < $1.path.count }
        if let shared, shared.path.count > guest?.count ?? 0 {
            top = shared.location
            candidate = top.appendingPathComponent("." + cleaned.dropFirst(shared.path.count)).standardizedFileURL
        } else if cleaned.isEmpty || cleaned == "." {
            candidate = workspaceRoot
        } else if let guest {
            candidate = workspaceRoot.appendingPathComponent("." + cleaned.dropFirst(guest.count)).standardizedFileURL
        } else if cleaned.hasPrefix("/") {
            candidate = URL(fileURLWithPath: cleaned).standardizedFileURL
        } else {
            candidate = workspaceRoot.appendingPathComponent(cleaned).standardizedFileURL
        }
        // A new file may have several missing parent directories. Resolve the
        // deepest existing ancestor and refuse dangling links on the way up.
        var ancestor = candidate
        var missing: [String] = []
        while !fm.fileExists(atPath: ancestor.path) {
            guard !mustExist, ancestor.path != "/",
                  (try? fm.destinationOfSymbolicLink(atPath: ancestor.path)) == nil else { return nil }
            missing.append(ancestor.lastPathComponent)
            ancestor.deleteLastPathComponent()
        }
        var resolved = ancestor.resolvingSymlinksInPath()
        for component in missing.reversed() {
            resolved.appendPathComponent(component)
        }
        let rootPath = top.path
        let resPath = resolved.path
        guard resPath == rootPath || resPath.hasPrefix(rootPath + "/") else {
            return nil
        }
        if mustExist && !fm.fileExists(atPath: resPath) { return nil }
        return resolved
    }

    private func relativePath(of url: URL) -> String {
        let root = workspaceRoot.path
        let p = url.resolvingSymlinksInPath().path
        if p == root { return "." }
        if p.hasPrefix(root + "/") { return String(p.dropFirst(root.count + 1)) }
        for f in folders where p == f.location.path || p.hasPrefix(f.location.path + "/") {
            return f.path + p.dropFirst(f.location.path.count)
        }
        return p
    }

    /// Says which it is, and what the folder has instead. After "not found or outside workspace" the model often looked for a
    /// wrong working directory rather than a wrong name.
    private func notFound(_ path: String) -> String {
        guard let url = resolveInWorkspace(path) else { return "path outside workspace: \(path)" }
        var dir = url.deletingLastPathComponent(), isDir: ObjCBool = false
        while !fm.fileExists(atPath: dir.path, isDirectory: &isDir) || !isDir.boolValue { dir.deleteLastPathComponent() }
        guard let entries = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey], options: .skipsHiddenFiles) else {
            return "there is no \(path)"
        }
        let names = entries.map { $0.lastPathComponent + ((try? $0.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true ? "/" : "") }.sorted()
        let place = relativePath(of: dir)
        return "there is no \(path). " + (place == "." ? "The current folder" : place)
            + (names.isEmpty ? " is empty." : " has: " + names.prefix(30).joined(separator: ", ") + (names.count > 30 ? ", ..." : ""))
    }

    private func setError(_ msg: String) {
        ctx.exception = JSValue(newErrorFromMessage: msg, in: ctx)
    }

    // MARK: - Console

    private func installConsole() {
        let obj = JSValue(newObjectIn: ctx)!
        let append: @convention(block) (String) -> Void = { [weak self] level in
            guard let self, let args = JSContext.currentArguments() as? [JSValue] else { return }
            let parts = args.dropFirst().map { v -> String in
                if v.isString { return v.toString() ?? "" }
                return self.stringify(v) ?? (v.toString() ?? "")
            }
            let prefix = level == "log" ? "" : "[\(level)] "
            self.logLines.append(prefix + parts.joined(separator: " "))
        }
        ctx.setObject(append, forKeyedSubscript: "__ink_log" as NSString)
        _ = ctx.evaluateScript("""
            var console = {
                log:   function() { __ink_log.apply(null, ['log'].concat(Array.prototype.slice.call(arguments))); },
                warn:  function() { __ink_log.apply(null, ['warn'].concat(Array.prototype.slice.call(arguments))); },
                error: function() { __ink_log.apply(null, ['error'].concat(Array.prototype.slice.call(arguments))); }
            };
        """)
        _ = obj
    }

    // MARK: - fs capability

    private func installFS() {
        let fs = JSValue(newObjectIn: ctx)!

        let readFn: @convention(block) (String, JSValue, JSValue) -> Any = { [weak self] path, startVal, endVal in
            guard let self else { return [:] }
            guard let url = self.resolveInWorkspace(path, mustExist: true) else {
                self.setError("fs.read: " + self.notFound(path))
                return [:]
            }
            guard let text = try? String(contentsOf: url, encoding: .utf8) else {
                self.setError("fs.read: cannot read UTF-8 file: \(path)")
                return [:]
            }
            let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
            let total = lines.count
            let sLine = (!startVal.isUndefined && !startVal.isNull) ? max(1, Int(startVal.toInt32())) : 1
            let eLine = (!endVal.isUndefined && !endVal.isNull) ? min(total, Int(endVal.toInt32())) : total
            let slice: String
            if sLine > eLine || total == 0 {
                slice = ""
            } else {
                slice = lines[(sLine - 1)..<eLine].joined(separator: "\n")
            }
            return [
                "path": self.relativePath(of: url),
                "content": slice,
                "startLine": sLine,
                "endLine": eLine,
                "totalLines": total
            ]
        }

        let writeFn: @convention(block) (String, String) -> Any = { [weak self] path, content in
            guard let self else { return [:] }
            guard let url = self.resolveInWorkspace(path, mustExist: false) else {
                self.setError("fs.write: path outside workspace: \(path)")
                return [:]
            }
            do {
                try self.fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                // Write in-place (atomically: false) so Virtiofs-mounted Linux microVMs keep the
                // same inode and never hit a transient stale-dentry ENOENT right after an edit.
                try content.write(to: url, atomically: false, encoding: .utf8)
                return ["path": self.relativePath(of: url), "bytes": content.utf8.count]
            } catch {
                self.setError("fs.write failed: \(error.localizedDescription)")
                return [:]
            }
        }

        let editFn: @convention(block) (String, String, String, JSValue) -> Any = { [weak self] path, oldStr, newStr, allVal in
            guard let self else { return [:] }
            guard let url = self.resolveInWorkspace(path, mustExist: true) else {
                self.setError("fs.edit: " + self.notFound(path))
                return [:]
            }
            guard !oldStr.isEmpty else {
                self.setError("fs.edit: oldText must not be empty")
                return [:]
            }
            guard let text = try? String(contentsOf: url, encoding: .utf8) else {
                self.setError("fs.edit: cannot read file: \(path)")
                return [:]
            }
            let replaceAll = (!allVal.isUndefined && !allVal.isNull) ? allVal.toBool() : false
            let comps = text.components(separatedBy: oldStr)
            let occurrences = comps.count - 1
            if occurrences == 0 {
                self.setError("fs.edit: oldText not found in \(path)" + Self.nearMiss(oldStr, in: text))
                return ["replacements": 0]
            }
            if !replaceAll && occurrences > 1 {
                self.setError("fs.edit: oldText matched \(occurrences) times in \(path); provide more surrounding context or pass replaceAll=true")
                return ["replacements": 0, "matches": occurrences]
            }
            let count: Int
            let updated: String
            if replaceAll {
                count = occurrences
                updated = comps.joined(separator: newStr)
            } else if let range = text.range(of: oldStr) {
                count = 1
                updated = text.replacingCharacters(in: range, with: newStr)
            } else {
                count = 0
                updated = text
            }
            do {
                try updated.write(to: url, atomically: false, encoding: .utf8)
                return ["path": self.relativePath(of: url), "replacements": count]
            } catch {
                self.setError("fs.edit: write failed: \(error.localizedDescription)")
                return [:]
            }
        }

        let listFn: @convention(block) (JSValue) -> Any = { [weak self] dirVal in
            guard let self else { return [] }
            let rel = (!dirVal.isUndefined && !dirVal.isNull) ? (dirVal.toString() ?? ".") : "."
            guard let url = self.resolveInWorkspace(rel, mustExist: true) else {
                self.setError("fs.list: " + self.notFound(rel))
                return []
            }
            guard let items = try? self.fm.contentsOfDirectory(
                at: url,
                includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey],
                options: [.skipsHiddenFiles]
            ) else {
                self.setError("fs.list: cannot list directory: \(rel)")
                return []
            }
            return items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }).map { item -> [String: Any] in
                let vals = try? item.resourceValues(forKeys: [.isDirectoryKey, .fileSizeKey])
                return [
                    "name": item.lastPathComponent,
                    "path": self.relativePath(of: item),
                    "isDir": vals?.isDirectory ?? false,
                    "size": vals?.fileSize ?? 0
                ]
            }
        }

        let statFn: @convention(block) (String) -> Any = { [weak self] path in
            guard let self else { return [:] }
            guard let url = self.resolveInWorkspace(path, mustExist: false) else {
                return ["exists": false, "outsideWorkspace": true]
            }
            var isDir: ObjCBool = false
            let exists = self.fm.fileExists(atPath: url.path, isDirectory: &isDir)
            let size = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return ["exists": exists, "isDir": isDir.boolValue, "size": size, "path": self.relativePath(of: url)]
        }

        let removeFn: @convention(block) (String) -> Any = { [weak self] path in
            guard let self else { return [:] }
            guard let url = self.resolveInWorkspace(path, mustExist: true), url != self.workspaceRoot,
                  !self.folders.contains(where: { $0.location == url }) else {
                self.setError("fs.remove: invalid path: \(path)")
                return ["removed": false]
            }
            do {
                try self.fm.removeItem(at: url)
                return ["removed": true]
            } catch {
                self.setError("fs.remove failed: \(error.localizedDescription)")
                return ["removed": false]
            }
        }

        fs.setObject(readFn, forKeyedSubscript: "read" as NSString)
        fs.setObject(writeFn, forKeyedSubscript: "write" as NSString)
        fs.setObject(editFn, forKeyedSubscript: "edit" as NSString)
        fs.setObject(listFn, forKeyedSubscript: "list" as NSString)
        fs.setObject(statFn, forKeyedSubscript: "stat" as NSString)
        fs.setObject(removeFn, forKeyedSubscript: "remove" as NSString)
        for (tool, key) in [(FileTool.read, "read"), (.list, "list"), (.edit, "edit"), (.write, "write")] {
            fileFunctions[tool] = fs.objectForKeyedSubscript(key)
        }
        ctx.setObject(fs, forKeyedSubscript: "fs" as NSString)
    }

    // MARK: - search capability

    private static let skipDirs: Set<String> = [
        ".git", ".build", ".swiftpm", "node_modules", "build", "dist", "target", "__pycache__", ".venv", "venv", "Pods", "DerivedData"
    ]

    private func walkWorkspaceFiles(under root: URL, maxFiles: Int = 5000) -> [URL] {
        var out: [URL] = []
        guard let en = fm.enumerator(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey, .isRegularFileKey, .fileSizeKey],
            options: [.skipsPackageDescendants]
        ) else { return out }
        while let url = en.nextObject() as? URL {
            let name = url.lastPathComponent
            if name.hasPrefix(".") || Self.skipDirs.contains(name) {
                en.skipDescendants()
                continue
            }
            let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            if vals?.isRegularFile == true, (vals?.fileSize ?? 0) <= 512 * 1024 {
                out.append(url)
                if out.count >= maxFiles { break }
            }
        }
        return out
    }

    private func globMatches(pattern: String, path: String) -> Bool {
        // Convert simple glob (`**`, `*`, `?`) to regex.
        var rx = "^"
        var i = pattern.startIndex
        while i < pattern.endIndex {
            let ch = pattern[i]
            if ch == "*" {
                let next = pattern.index(after: i)
                if next < pattern.endIndex && pattern[next] == "*" {
                    rx += ".*"
                    i = pattern.index(after: next)
                    if i < pattern.endIndex && pattern[i] == "/" { i = pattern.index(after: i) }
                    continue
                } else {
                    rx += "[^/]*"
                }
            } else if ch == "?" {
                rx += "[^/]"
            } else if ".+^$()[]{}|\\".contains(ch) {
                rx += "\\\(ch)"
            } else {
                rx.append(ch)
            }
            i = pattern.index(after: i)
        }
        rx += "$"
        return path.range(of: rx, options: .regularExpression) != nil
    }

    private func installSearch() {
        let search = JSValue(newObjectIn: ctx)!

        let globFn: @convention(block) (String) -> Any = { [weak self] pattern in
            guard let self else { return [] }
            var normPattern = pattern.trimmingCharacters(in: .whitespacesAndNewlines)
            if case .appleContainer(_, let workdir, _, _, _) = self.shellBackend {
                let wd = workdir.hasSuffix("/") ? String(workdir.dropLast()) : workdir
                if normPattern == wd {
                    normPattern = "*"
                } else if normPattern.hasPrefix(wd + "/") {
                    normPattern = String(normPattern.dropFirst(wd.count + 1))
                }
            }
            if normPattern.hasPrefix("./") {
                normPattern = String(normPattern.dropFirst(2))
            }
            let files = self.walkWorkspaceFiles(under: self.workspaceRoot)
            var matches: [String] = []
            for f in files {
                let rel = self.relativePath(of: f)
                if self.globMatches(pattern: normPattern, path: rel) || self.globMatches(pattern: normPattern, path: f.lastPathComponent) {
                    matches.append(rel)
                }
            }
            return matches.sorted()
        }

        let grepFn: @convention(block) (String, JSValue, JSValue) -> Any = { [weak self] pattern, scopeVal, maxVal in
            guard let self else { return [] }
            guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
                self.setError("search.grep: invalid regex: \(pattern)")
                return []
            }
            let maxResults = (!maxVal.isUndefined && !maxVal.isNull) ? max(1, Int(maxVal.toInt32())) : 100
            let scope = (!scopeVal.isUndefined && !scopeVal.isNull) ? (scopeVal.toString() ?? "") : ""
            var root = self.workspaceRoot
            var globFilter: String? = nil
            if !scope.isEmpty {
                if scope.contains("*") || scope.contains("?") {
                    globFilter = scope
                } else if let u = self.resolveInWorkspace(scope, mustExist: true) {
                    root = u
                }
            }
            var isDir: ObjCBool = false
            let files: [URL]
            if self.fm.fileExists(atPath: root.path, isDirectory: &isDir), !isDir.boolValue {
                files = [root]
            } else {
                files = self.walkWorkspaceFiles(under: root)
            }
            var hits: [[String: Any]] = []
            for f in files {
                let rel = self.relativePath(of: f)
                if let gf = globFilter, !self.globMatches(pattern: gf, path: rel) && !self.globMatches(pattern: gf, path: f.lastPathComponent) {
                    continue
                }
                guard let text = try? String(contentsOf: f, encoding: .utf8) else { continue }
                let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
                for (idx, lineSub) in lines.enumerated() {
                    let line = String(lineSub)
                    let range = NSRange(line.startIndex..<line.endIndex, in: line)
                    if regex.firstMatch(in: line, options: [], range: range) != nil {
                        hits.append(["file": rel, "line": idx + 1, "text": line])
                        if hits.count >= maxResults { return hits }
                    }
                }
            }
            return hits
        }

        search.setObject(globFn, forKeyedSubscript: "glob" as NSString)
        search.setObject(grepFn, forKeyedSubscript: "grep" as NSString)
        ctx.setObject(search, forKeyedSubscript: "search" as NSString)
    }

    // MARK: - transcript capability (FreeHand self-managed memory)

    private func installTranscript() {
        let tr = JSValue(newObjectIn: ctx)!
        let listFn: @convention(block) () -> Any = { [weak self] in
            self?.transcript?.listEntries() ?? []
        }
        let getFn: @convention(block) (Int) -> Any = { [weak self] idx in
            self?.transcript?.getEntry(index: idx) ?? [:]
        }
        let replaceFn: @convention(block) (Int, String) -> Any = { [weak self] idx, summary in
            guard let self else { return ["ok": false] }
            self.telemetryLock.withLock { self._transcriptOpsCount += 1 }
            return self.transcript?.replaceEntry(index: idx, summary: summary) ?? ["ok": false]
        }
        let pruneFn: @convention(block) (JSValue) -> Any = { [weak self] arrVal in
            guard let self, let arr = arrVal.toArray() as? [NSNumber] else { return ["pruned": 0] }
            let idxs = arr.map { $0.intValue }
            self.telemetryLock.withLock { self._transcriptOpsCount += 1 }
            return self.transcript?.pruneEntries(indices: idxs) ?? ["pruned": 0]
        }
        tr.setObject(listFn, forKeyedSubscript: "list" as NSString)
        tr.setObject(getFn, forKeyedSubscript: "get" as NSString)
        tr.setObject(replaceFn, forKeyedSubscript: "replace" as NSString)
        tr.setObject(pruneFn, forKeyedSubscript: "prune" as NSString)
        ctx.setObject(tr, forKeyedSubscript: "transcript" as NSString)
    }

    // MARK: - suffix capability (live suffix tree seeding guided by tok/s meter)

    private func installSuffix() {
        let sx = JSValue(newObjectIn: ctx)!
        let seedFn: @convention(block) (JSValue) -> Any = { [weak self] arg in
            guard let self, let backend = self.suffix else { return ["enabled": false] }
            self.telemetryLock.withLock { self._suffixSeedCount += 1 }
            var resolvedPaths: [String] = []
            var rawText: String? = nil
            if arg.isString, let s = arg.toString() {
                if let u = self.resolveInWorkspace(s, mustExist: true) {
                    resolvedPaths.append(u.path)
                } else {
                    rawText = s
                }
            } else if arg.isArray, let arr = arg.toArray() as? [String] {
                for p in arr {
                    if let u = self.resolveInWorkspace(p, mustExist: true) {
                        resolvedPaths.append(u.path)
                    }
                }
            } else if arg.isObject, let dict = arg.toDictionary() {
                if let arr = dict["paths"] as? [String] {
                    for p in arr {
                        if let u = self.resolveInWorkspace(p, mustExist: true) {
                            resolvedPaths.append(u.path)
                        }
                    }
                }
                if let t = dict["text"] as? String { rawText = t }
            }
            return backend.seed(paths: resolvedPaths, text: rawText)
        }
        let statsFn: @convention(block) () -> Any = { [weak self] in
            self?.suffix?.stats() ?? ["enabled": false]
        }
        sx.setObject(seedFn, forKeyedSubscript: "seed" as NSString)
        sx.setObject(statsFn, forKeyedSubscript: "stats" as NSString)
        ctx.setObject(sx, forKeyedSubscript: "suffix" as NSString)
    }

    // MARK: - opt-in sh capability (local or Apple Containerization microVM)

    private static func resolveExecutable(_ binary: String) -> (URL, [String]) {
        if binary.hasPrefix("/") {
            return (URL(fileURLWithPath: binary), [])
        }
        let candidates = [
            "/usr/local/bin/\(binary)",
            "/opt/homebrew/bin/\(binary)",
            "/usr/bin/\(binary)",
            "\(NSHomeDirectory())/.local/bin/\(binary)"
        ]
        for path in candidates {
            if FileManager.default.isExecutableFile(atPath: path) {
                return (URL(fileURLWithPath: path), [])
            }
        }
        return (URL(fileURLWithPath: "/usr/bin/env"), [binary])
    }

    private func installShell() {
        let sh = JSValue(newObjectIn: ctx)!
        let runFn: @convention(block) (String, JSValue) -> Any = { [weak self] command, timeoutVal in
            guard let self else { return [:] }
            self.telemetryLock.withLock { self._shellCallsCount += 1 }
            let defaultShellTimeout: Double
            switch self.shellBackend {
            case .local: defaultShellTimeout = 15.0
            case .appleContainer: defaultShellTimeout = 60.0
            }
            let limit = (!timeoutVal.isUndefined && !timeoutVal.isNull) ? max(1.0, timeoutVal.toDouble()) : defaultShellTimeout
            let proc = Process()
            switch self.shellBackend {
            case .local:
                proc.executableURL = URL(fileURLWithPath: "/bin/zsh")
                proc.arguments = ["-lc", command]
                proc.currentDirectoryURL = self.workspaceRoot
            case .appleContainer(let name, let workdir, let binary, let shell, let setupCommand):
                let (execURL, prefixArgs) = Self.resolveExecutable(binary)
                proc.executableURL = execURL
                let fullCmd: String
                if let setup = setupCommand, !setup.isEmpty {
                    fullCmd = "\(setup)\n\(command)"
                } else {
                    fullCmd = command
                }
                proc.arguments = prefixArgs + ["exec", "-w", workdir, name, shell, "-lc", fullCmd]
            }
            let outPipe = Pipe()
            let errPipe = Pipe()
            proc.standardOutput = outPipe
            proc.standardError = errPipe
            do {
                try proc.run()
            } catch {
                return ["exitCode": -1, "stdout": "", "stderr": error.localizedDescription]
            }
            let outBox = Box<Data>(Data())
            let errBox = Box<Data>(Data())
            let readGroup = DispatchGroup()
            readGroup.enter()
            DispatchQueue.global(qos: .utility).async {
                outBox.value = outPipe.fileHandleForReading.readDataToEndOfFile()
                readGroup.leave()
            }
            readGroup.enter()
            DispatchQueue.global(qos: .utility).async {
                errBox.value = errPipe.fileHandleForReading.readDataToEndOfFile()
                readGroup.leave()
            }
            let done = DispatchSemaphore(value: 0)
            proc.terminationHandler = { _ in done.signal() }
            var timedOut = false
            if done.wait(timeout: .now() + limit) == .timedOut {
                timedOut = true
                proc.terminate()
                _ = done.wait(timeout: .now() + 1.0)
            }
            _ = readGroup.wait(timeout: .now() + 2.0)
            let outStr = String(data: outBox.value, encoding: .utf8) ?? ""
            let errStr = String(data: errBox.value, encoding: .utf8) ?? ""
            return [
                "exitCode": timedOut ? -1 : Int(proc.terminationStatus),
                "timedOut": timedOut,
                "stdout": self.truncate(outStr).0,
                "stderr": self.truncate(errStr).0
            ]
        }
        sh.setObject(runFn, forKeyedSubscript: "run" as NSString)
        ctx.setObject(sh, forKeyedSubscript: "sh" as NSString)
    }
}
