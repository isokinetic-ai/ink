import Foundation

/// Where Bash commands started from Python run. Python itself stays in its WASI workspace.
public enum CommandBackend: Equatable, Sendable {
    /// On this Mac, in Apple's workspace: it can change only the shared folders and temporary files.
    case local(network: Bool)
    /// Through a program that gets one JSON request on standard input and prints one JSON reply. Used to reach a container.
    case runner(String)
}

/// Runs the commands. Requests come from the guest, so check every field.
final class CommandTool {
    static let longest = 600.0, outputLimit = 4_000_000
    private let backend: CommandBackend, workspace: Workspace
    private var background: [pid_t] = []

    init(_ backend: CommandBackend, workspace: Workspace) { self.backend = backend; self.workspace = workspace }

    deinit {
        for pid in background { kill(-pid, SIGKILL) }   // servers and the like that Python left running
    }

    /// {"command", "cwd", "env", "stdin" (base64), "timeout", "background"} -> {"code", "out", "err" (base64), "timed_out"} or {"error"}
    func reply(_ request: [String: Any]) -> [String: Any] {
        guard let command = request["command"] as? String, !command.utf8.contains(0),
              let cwd = request["cwd"] as? String, let env = request["env"] as? [String: String],
              let wanted = request["timeout"] as? Double, wanted > 0,
              !env.contains(where: { $0.key.isEmpty || $0.key.contains("=") || ($0.key + $0.value).utf8.contains(0) }) else {
            return ["error": "Invalid command request"]
        }
        let timeout = min(wanted, Self.longest)
        switch backend {
        case .local(let network):
            let folders = [workspace.workspaceRoot.path] + workspace.folders.map(\.location.path)
            guard folders.contains(where: { cwd == $0 || cwd.hasPrefix($0 + "/") }) else { return ["error": "\(cwd) can't be used as the current folder"] }
            var all = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("INK_") }
            all.merge(env) { $1 }
            let input = (request["stdin"] as? String).flatMap { Data(base64Encoded: $0) }
            let out = Self.launch("/usr/bin/sandbox-exec", ["-p", Self.profile(folders, network: network), "/bin/bash", "-c", command],
                                  cwd: cwd, env: all, input: input, timeout: timeout)
            if request["background"] as? Bool == true, let pid = pid_t(String(decoding: out.out, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)), pid > 1 {
                background.append(pid)
            }
            if let failure = out.failure { return ["error": failure] }
            return ["code": out.code, "out": out.out.base64EncodedString(), "err": out.err.base64EncodedString(), "timed_out": out.timedOut]
        case .runner(let program):
            guard var body = try? JSONSerialization.data(withJSONObject: request.merging(["timeout": timeout]) { $1 }) else { return ["error": "Invalid command request"] }
            body.append(10)
            // The runner enforces the time limit itself. Copying files takes a little longer.
            let out = Self.launch(program, [], cwd: nil, env: nil, input: body, timeout: timeout + 120, limit: 4 * Self.outputLimit)
            guard let value = try? JSONSerialization.jsonObject(with: out.out) as? [String: Any] else {
                return ["error": out.failure ?? "The command runner failed: " + String(decoding: out.err.suffix(300), as: UTF8.self)]
            }
            return value
        }
    }

    static func profile(_ folders: [String], network: Bool) -> String {
        func quoted(_ s: String) -> String { "\"" + s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\"" }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let temporary = ["/private/tmp", "/private/var/tmp", "/private/var/folders", "/dev"]
        let secret = [".ssh", ".aws", ".gnupg", ".netrc", ".config/gh", ".docker", ".kube", "Library/Keychains", "Library/Cookies", "Library/Messages", "Library/Mail"]
        var rules = "(version 1)(allow default)(deny file-write* (require-not (require-any "
            + (folders + temporary).map { "(subpath \(quoted($0)))" }.joined() + ")))"
            + "(deny file-read* " + secret.map { "(subpath \(quoted(home + "/" + $0)))" }.joined() + ")"
        // Programs may still talk to each other on this Mac, as a test does with its own server.
        if !network { rules += "(deny network-outbound (remote ip))(allow network-outbound (remote ip \"localhost:*\"))" }
        return rules
    }

    struct Output { var code = -1, out = Data(), err = Data(), timedOut = false, failure: String? }

    static func launch(_ program: String, _ arguments: [String], cwd: String?, env: [String: String]?, input: Data?, timeout: Double, limit: Int = outputLimit) -> Output {
        let process = Process(), outPipe = Pipe(), errPipe = Pipe(), inPipe = Pipe()
        process.executableURL = URL(fileURLWithPath: program)
        process.arguments = arguments
        if let cwd { process.currentDirectoryURL = URL(fileURLWithPath: cwd) }
        if let env { process.environment = env }
        process.standardInput = input == nil ? FileHandle.nullDevice : inPipe
        process.standardOutput = outPipe
        process.standardError = errPipe
        var result = Output()
        do { try process.run() } catch { result.failure = error.localizedDescription; return result }
        let writer = inPipe.fileHandleForWriting.fileDescriptor
        let readers = [outPipe.fileHandleForReading.fileDescriptor, errPipe.fileHandleForReading.fileDescriptor]
        _ = fcntl(writer, F_SETNOSIGPIPE, 1)
        for fd in readers + [writer] { _ = fcntl(fd, F_SETFL, O_NONBLOCK) }
        var pending = input ?? Data(), open = input != nil
        var chunk = [UInt8](repeating: 0, count: 65536)
        var kept = [Data(), Data()]
        let deadline = DispatchTime.now() + timeout
        while true {
            let running = process.isRunning   // look before reading, or the last output could be missed
            var busy = false
            if open {
                if pending.isEmpty { try? inPipe.fileHandleForWriting.close(); open = false }
                else {
                    let n = pending.prefix(65536).withUnsafeBytes { write(writer, $0.baseAddress, $0.count) }
                    if n > 0 { pending = pending.dropFirst(n); busy = true }
                    else if errno != EAGAIN && errno != EINTR { pending = Data() }
                }
            }
            for (i, fd) in readers.enumerated() {
                let n = read(fd, &chunk, chunk.count)
                if n > 0 { kept[i].append(contentsOf: chunk.prefix(min(n, max(0, limit - kept[i].count)))); busy = true }
            }
            // Something left in the background may hold the pipes open, so don't wait for their end.
            if !running && !busy { break }
            if running && DispatchTime.now() > deadline {
                result.timedOut = true
                kill(-process.processIdentifier, SIGKILL)
                kill(process.processIdentifier, SIGKILL)
                process.waitUntilExit()
                break
            }
            if !busy { usleep(1000) }
        }
        process.waitUntilExit()
        result.out = kept[0]
        result.err = kept[1]
        result.code = Int(process.terminationStatus)
        if process.terminationReason == .uncaughtSignal { result.code = -result.code }
        return result
    }
}
