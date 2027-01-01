import Foundation

/// What a tool call produced, before it is worded for the model.
public struct ToolResult: Sendable {
    public let stdout: String
    public let value: String
    public let error: String?
    public let elapsedSeconds: Double
    public let truncated: Bool
}
public typealias JSEvalResult = ToolResult   // the old name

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

/// The folders the agent may read and change, and the limits its tools share. Paths can't leave these folders, also not through links.
public final class Workspace: @unchecked Sendable {
    public let workspaceRoot: URL
    public let shellBackend: ShellBackend
    public let maxOutputChars: Int
    public let defaultTimeoutSeconds: Double
    private let fm = FileManager.default

    public init(workspaceRoot: URL, shellBackend: ShellBackend = .local, maxOutputChars: Int = 16_384, defaultTimeoutSeconds: Double = 10.0) {
        self.workspaceRoot = workspaceRoot.standardizedFileURL.resolvingSymlinksInPath()
        self.shellBackend = shellBackend
        self.maxOutputChars = maxOutputChars
        self.defaultTimeoutSeconds = defaultTimeoutSeconds
    }

    private struct Problem: Error { let text: String }

    /// Runs a file tool. `arguments` are in the order of the tool's fields.
    func invokeFile(_ tool: FileTool, arguments: [String]) -> ToolResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        do {
            let value: String
            switch tool {
            case .read: value = try text(of: arguments[0]).text
            case .list: value = try list(arguments[0])
            case .edit: value = try edit(arguments[0], old: arguments[1], new: arguments[2])
            case .write: value = try write(arguments[0], arguments[1])
            }
            let clipped = value.count > maxOutputChars
            return ToolResult(stdout: "", value: clipped ? value.prefix(maxOutputChars) + "\n... [truncated \(value.count - maxOutputChars) chars]" : value,
                              error: nil, elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0, truncated: clipped)
        } catch {
            return .failure((error as? Problem)?.text ?? error.localizedDescription)
        }
    }

    // MARK: - File tools

    private func text(of path: String) throws -> (url: URL, text: String) {
        guard let url = resolveInWorkspace(path, mustExist: true) else { throw Problem(text: notFound(path)) }
        var isDir: ObjCBool = false
        if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue { throw Problem(text: "\(path) is a folder, not a file") }
        // Reading a pipe or device could wait forever.
        guard isRegular(url), let text = try? String(contentsOf: url, encoding: .utf8) else { throw Problem(text: "cannot read \(path) as UTF-8 text") }
        return (url, text)
    }

    private func isRegular(_ url: URL) -> Bool { (try? url.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile == true }

    private func json(_ value: Any) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]), as: UTF8.self)
    }

    private func write(_ path: String, _ content: String) throws -> String {
        guard let url = resolveInWorkspace(path) else { throw Problem(text: "path outside workspace: \(path)") }
        guard !fm.fileExists(atPath: url.path) || isRegular(url) else { throw Problem(text: "\(path) is not a file, so it can't be written") }
        do {
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            // Written in place, so a folder shared with a Linux container keeps the same inode.
            try content.write(to: url, atomically: false, encoding: .utf8)
        } catch { throw Problem(text: "writing \(path) failed: \(error.localizedDescription)") }
        return try json(["path": relativePath(of: url), "bytes": content.utf8.count] as [String: Any])
    }

    private func edit(_ path: String, old: String, new: String) throws -> String {
        guard !old.isEmpty else { throw Problem(text: "old_text must not be empty") }
        let (url, text) = try text(of: path)
        let matches = text.components(separatedBy: old).count - 1
        guard matches > 0, let range = text.range(of: old) else { throw Problem(text: "old_text not found in \(path)" + Self.nearMiss(old, in: text)) }
        guard matches == 1 else { throw Problem(text: "old_text matched \(matches) times in \(path); include more of the text around it") }
        do { try text.replacingCharacters(in: range, with: new).write(to: url, atomically: false, encoding: .utf8) }
        catch { throw Problem(text: "writing \(path) failed: \(error.localizedDescription)") }
        return try json(["path": relativePath(of: url), "replacements": 1] as [String: Any])
    }

    private func list(_ path: String) throws -> String {
        guard let url = resolveInWorkspace(path, mustExist: true) else { throw Problem(text: notFound(path)) }
        let keys: Set<URLResourceKey> = [.isDirectoryKey, .fileSizeKey]
        guard let items = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: Array(keys), options: .skipsHiddenFiles) else {
            throw Problem(text: "cannot list \(path)")
        }
        return try json(items.sorted { $0.lastPathComponent < $1.lastPathComponent }.map { item -> [String: Any] in
            let v = try? item.resourceValues(forKeys: keys)
            return ["name": item.lastPathComponent, "path": relativePath(of: item), "isDir": v?.isDirectory ?? false, "size": v?.fileSize ?? 0]
        })
    }

    // MARK: - Paths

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
}
