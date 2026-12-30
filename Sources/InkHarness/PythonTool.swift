import Foundation

/// A folder besides the workspace that the agent can read and change.
public struct SharedFolder: Equatable, Sendable {
    /// The path the agent uses for it.
    public let path: String
    /// Where it is.
    public let location: URL

    /// From `FOLDER` or `FOLDER::PATH`. Nil when the folder doesn't exist or the path can't be used.
    public init?(_ argument: String) {
        let parts = argument.components(separatedBy: "::")
        let url = URL(fileURLWithPath: (parts[0] as NSString).expandingTildeInPath).standardizedFileURL
        var isDir: ObjCBool = false
        guard parts.count <= 2, !parts[0].isEmpty, FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else { return nil }
        path = parts.count == 2 ? parts[1] : url.path
        location = url.resolvingSymlinksInPath()
        guard PythonTool.canName(path), !location.path.contains("::") else { return nil }
    }
}

final class PythonTool {
    static var schema: [String: Any] {
        ["type": "function", "function": [
            "name": "eval_python",
            "description": "Execute Python 3.12 in the workspace. Variables and imports persist between calls. Use print() for output.",
            "parameters": ["type": "object", "properties": ["code": ["type": "string"]],
                           "required": ["code"]]
        ] as [String: Any]]
    }

    static var commandSchema: [String: Any] {
        ["type": "function", "function": [
            "name": "eval_python",
            "description": "Your shell and your Python 3.12. Send Python code, or a Bash command as it is. In Python, bash(\"command\") also runs one, prints its output and returns the exit code. Variables, imports, os.chdir() and os.environ persist between calls. Use print() for Python output.",
            "parameters": ["type": "object", "properties": ["code": ["type": "string"]],
                           "required": ["code"]]
        ] as [String: Any]]
    }

    /// Where Python sees the workspace. When it was "/", the model often took that for a wrong working directory.
    static let workspace = "/workspace"

    /// A path that can stand for the workspace. Python keeps its own files in /lib.
    static func canName(_ path: String) -> Bool {
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        return path.hasPrefix("/") && parts.count > 1 && !path.contains(":") && parts[1] != "lib"
            && !parts.dropFirst().contains { $0.isEmpty || $0 == "." || $0 == ".." }
    }

    // Treat the guest as untrusted. Accept only the same fixed file operations
    // and argument shapes that the direct native tools accept.
    private static func reply(_ frame: Data, workspace: Workspace) -> Data {
        var response: [String: Any] = ["error": "Invalid Ink file request"]
        if let parts = try? JSONSerialization.jsonObject(with: frame) as? [Any],
           parts.count == 2, let name = parts[0] as? String, let tool = FileTool(rawValue: name),
           let args = parts[1] as? [String: String], let json = try? JSONEncoder().encode(args) {
            let result = tool.invoke(String(decoding: json, as: UTF8.self), workspace: workspace)
            if let error = result.error {
                response = ["error": error]
            } else if tool == .read && !result.truncated {
                response = ["value": result.value]
            } else if !result.truncated, let value = try? JSONSerialization.jsonObject(with: Data(result.value.utf8)) {
                response = ["value": value]
            } else {
                response = ["error": "File result too large. Use Python open() to process it locally."]
            }
        }
        return (try! JSONSerialization.data(withJSONObject: response)) + Data([10])
    }

    private let lock = NSLock()
    private var session: Session?

    func reset() { lock.withLock { session = nil } }

    func run(_ code: String, runtime: URL, workspace: Workspace, bridge: Bool, commands: CommandBackend? = nil) -> ToolResult {
        lock.withLock {
            let start = Date()
            do {
                let active = try session ?? Session(runtime: runtime, workspace: workspace, bridge: bridge, commands: commands)
                let result = try active.execute(code, workspace: workspace, start: start)
                session = active.broken ? nil : active
                return result
            } catch {
                session = nil
                return .failure("Python session reset: " + error.localizedDescription)
            }
        }
    }

    private final class Session {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let process = Process()
        let marker = "\u{1e}" + UUID().uuidString
        let input = Pipe(), output = Pipe()
        let bridge: Bool
        let commands: CommandTool?
        var broken = false

        init(runtime: URL, workspace: Workspace, bridge: Bool, commands: CommandBackend?) throws {
            self.bridge = bridge
            self.commands = commands.map { CommandTool($0, workspace: workspace) }
            let fm = FileManager.default
            do {
                let root = workspace.guestRoot ?? PythonTool.workspace
                let lib = scratch.appendingPathComponent("python3.12")
                try fm.createDirectory(at: lib.appendingPathComponent("lib-dynload"), withIntermediateDirectories: true)
                try fm.copyItem(at: runtime.appendingPathComponent("python312.zip"), to: scratch.appendingPathComponent("python312.zip"))
                if bridge { try Data(PackageResources.ink_py).write(to: lib.appendingPathComponent("ink.py")) }
                if commands != nil { try Data(PackageResources.ink_commands_py).write(to: lib.appendingPathComponent("ink_commands.py")) }
                process.executableURL = runtime.appendingPathComponent("wasmtime")
                process.currentDirectoryURL = workspace.workspaceRoot
                // The compiled module loads in milliseconds. It is as trusted as the wasmtime binary beside it.
                let compiled = runtime.appendingPathComponent("python.cwasm")
                let ready = fm.isReadableFile(atPath: compiled.path)
                let shared = workspace.folders.flatMap { ["--dir", $0.location.path + "::" + $0.path] }
                let names = ([root] + workspace.folders.map(\.path)).joined(separator: ":")
                process.arguments = ["run", "-C", "cache=n", "-W", "max-memory-size=268435456"]
                    + (ready ? ["--allow-precompiled"] : [])
                    + shared
                    + ["--dir", scratch.path + "::/lib", "--dir", ".::" + root,
                                     (ready ? compiled : runtime.appendingPathComponent("python.wasm")).path,
                                     "-I", "-B", "-u", "-c", String(decoding: PackageResources.python_session_py, as: UTF8.self), names]
                    + (commands != nil ? ["commands", marker] : bridge ? [marker] : [])
                process.standardInput = input
                process.standardOutput = output
                process.standardError = output
                try process.run()
            } catch {
                try? fm.removeItem(at: scratch)
                throw error
            }
        }

        deinit {
            if process.isRunning {
                kill(process.processIdentifier, SIGKILL)
                process.waitUntilExit()
            }
            try? FileManager.default.removeItem(at: scratch)
        }

        func execute(_ code: String, workspace: Workspace, start: Date) throws -> ToolResult {
            let token = UUID().uuidString
            let end = Data(("\u{1e}" + token).utf8)
            var pending = try JSONEncoder().encode([token, code])
            pending.append(10)
            let limit = workspace.defaultTimeoutSeconds
            let reader = output.fileHandleForReading.fileDescriptor
            let writer = input.fileHandleForWriting.fileDescriptor
            _ = fcntl(writer, F_SETNOSIGPIPE, 1)
            _ = fcntl(writer, F_SETFL, O_NONBLOCK)
            _ = fcntl(reader, F_SETFL, O_NONBLOCK)
            var deadline = DispatchTime.now() + limit
            let cap = min(max(1, workspace.maxOutputChars), 16_777_216)
            var bytes = Data(), frame = Data()
            var chunk = [UInt8](repeating: 0, count: 8192)
            var failure: String?
            let prefix = Data(marker.utf8)
            // User output and RPC share stdout. Only a marked, complete line is a request.
            var completed = false, wrote = ""
            receive: while DispatchTime.now() < deadline {
                if !pending.isEmpty {
                    let n = pending.withUnsafeBytes { write(writer, $0.baseAddress, $0.count) }
                    if n > 0 { pending.removeFirst(n) }
                    else if errno != EAGAIN && errno != EINTR { failure = "Python bridge closed"; break }
                }
                let n = read(reader, &chunk, chunk.count)
                if n <= 0 {
                    if !process.isRunning { failure = "Python process exited"; break }
                    usleep(1000)
                    continue
                }
                for byte in chunk.prefix(n) {
                    if byte == 30 && !frame.isEmpty {
                        bytes.append(frame.prefix(max(0, cap * 4 + 1 - bytes.count)))
                        frame.removeAll(keepingCapacity: true)
                    }
                    if byte == 30 || !frame.isEmpty {
                        frame.append(byte)
                        if frame.count > 1_048_576 { failure = "Python request too large"; break }
                        if byte == 10 {
                            if frame.starts(with: end) {
                                completed = true
                                let rest = frame.dropFirst(end.count)
                                if !rest.starts(with: Data("ok".utf8)) { failure = "Python exception" }
                                if let quote = rest.firstIndex(of: UInt8(ascii: "\"")) {
                                    wrote = (try? JSONDecoder().decode(String.self, from: Data(rest[quote...]))) ?? ""
                                }
                                frame.removeAll()
                                break receive
                            }
                            if let commands, frame.starts(with: prefix), pending.isEmpty {
                                // Python waits meanwhile, so the time doesn't count against its own limit.
                                let began = DispatchTime.now().uptimeNanoseconds
                                let parts = try? JSONSerialization.jsonObject(with: Data(frame.dropFirst(prefix.count))) as? [Any]
                                let request = parts?.count == 2 && parts?[0] as? String == "exec" ? parts?[1] as? [String: Any] : nil
                                let answer = request.map(commands.reply) ?? ["error": "Invalid command request"]
                                pending = try JSONSerialization.data(withJSONObject: answer) + Data([10])
                                deadline = deadline + .nanoseconds(Int(DispatchTime.now().uptimeNanoseconds - began))
                            } else if bridge && frame.starts(with: prefix) && pending.isEmpty {
                                pending = PythonTool.reply(Data(frame.dropFirst(prefix.count)), workspace: workspace)
                            } else {
                                bytes.append(frame.prefix(max(0, cap * 4 + 1 - bytes.count)))
                            }
                            frame.removeAll(keepingCapacity: true)
                        }
                    } else if bytes.count <= cap * 4 { bytes.append(byte) }
                }
                if failure != nil { break }
            }
            if !completed {
                broken = true
                failure = (failure ?? "Python timed out") + ". Session reset. Variables and imports were cleared."
            }
            bytes.append(frame.prefix(max(0, cap * 4 + 1 - bytes.count)))
            let text = String(decoding: bytes, as: UTF8.self)
            let clipped = text.count > cap || bytes.count > cap * 4
            return ToolResult(stdout: String(text.prefix(cap)) + (clipped ? "\n... [truncated]" : ""),
                                value: wrote, error: failure, elapsedSeconds: Date().timeIntervalSince(start), truncated: clipped)
        }
    }
}
